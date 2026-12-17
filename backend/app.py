"""FastAPI REST + WebSocket backend unifying real-time signals, T+0 ledger, and Walk-Forward training."""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.collectors import (
    MarketDataCollector,
    build_cached_commodities,
    build_synced_sector_series,
    get_market_session_info,
)
from backend.config import (
    COPPER_10,
    DB_PATH,
    FRONTEND_DIR,
    GOLD_10,
    HS300_ASSET,
    MACRO_ETFS,
    TARGET_ASSET,
    AccountCostConfig,
    T0StrategyParams,
)
from backend.signal_engine import (
    build_setup_radar,
    compute_daily_regime_map,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    precompute_intraday_context,
    round_trip_cost_rate,
)
from backend.storage import QuantStorage
from backend.t0_simulator import calc_leg_fee_rmb, simulate_t0_portfolio
from backend.trainer import build_oos_block_cone, run_walk_forward_training

logger = logging.getLogger(__name__)


class BackfillRequest(BaseModel):
    months: int = Field(default=0, ge=0, le=120)
    include_sector_5m: bool = True


class TrainRequest(BaseModel):
    timeframe: str = Field(default="5m", pattern="^(1m|5m)$")
    lookback_days: int = Field(default=0, ge=0, le=3000)
    n_folds: int = Field(default=5, ge=2, le=10)
    purge_days: int = Field(default=1, ge=0, le=5)


class ConfigUpdateRequest(BaseModel):
    strategy: Optional[Dict[str, Any]] = None
    account: Optional[Dict[str, Any]] = None


class DeployRequest(BaseModel):
    run_id: str
    rank: int = Field(default=1, ge=1, le=5)


class LedgerOpenRequest(BaseModel):
    trade_date: Optional[str] = None
    direction: str = Field(..., pattern="^(LONG_T|SHORT_T)$")
    shares: int = Field(..., ge=100)
    open_time: str
    open_price: float = Field(..., gt=0)
    model_signal_price: Optional[float] = None
    notes: str = ""


class LedgerCloseRequest(BaseModel):
    close_time: str
    close_price: float = Field(..., gt=0)


def _build_action_ladder(
    anchor: float,
    last_price: float,
    atr: float,
    rt_rate: float,
    eval_params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    lot_shares: int,
) -> Dict[str, Any]:
    """Generate 3-tier limit order execution ladders for both SHORT_T (sell high) & LONG_T (buy dip)."""
    ref = max(anchor, 0.01)
    slip = cost_cfg.slippage_ticks * cost_cfg.tick_size
    base_step = max(0.0055, min(0.022, max(atr * 1.4 / max(last_price, 0.01), rt_rate * 2.5)))
    specs = [
        (0.75, "浅T快进", False, "易成交"),
        (1.00, "标准核心", True, "主力建议档"),
        (1.35, "深水极限", False, "极端插针位"),
    ]

    long_rows: List[Dict[str, Any]] = []
    short_rows: List[Dict[str, Any]] = []
    for mult, label, rec, tag in specs:
        dist_pct = round(base_step * mult * 100.0, 2)
        scale_tp = 0.65 if mult < 1.0 else (0.85 if mult == 1.0 else 1.0)

        # Positive-T (Buy dip -> Sell rebound)
        b_px = round(max(0.01, ref * (1.0 - base_step * mult)), 2)
        b_be = round(b_px * (1.0 + rt_rate), 3)
        l_gain = max(rt_rate * 2.8, (eval_params.tp_long_pct / 100.0) * scale_tp)
        b_tp = round(max(b_be + 0.02, b_px * (1.0 + l_gain)), 2)
        b_sl = round(max(0.01, b_px * (1.0 - eval_params.sl_pct / 100.0)), 2)
        b_fee = calc_leg_fee_rmb(lot_shares * b_px, False, cost_cfg) + calc_leg_fee_rmb(lot_shares * b_tp, True, cost_cfg) + 2.0 * slip * lot_shares
        b_net = round((b_tp - b_px) * lot_shares - b_fee, 0)
        long_rows.append(
            {
                "label": label,
                "tag": tag,
                "recommended": rec,
                "dist_pct": dist_pct,
                "entry_price": b_px,
                "breakeven_price": b_be,
                "tp_price": b_tp,
                "sl_price": b_sl,
                "est_net_rmb": int(b_net),
                "gap_to_last_rmb": round(b_px - last_price, 2),
            }
        )

        # Reverse-T (Sell spike from base shares -> Buy back lower)
        s_px = round(ref * (1.0 + base_step * mult), 2)
        s_be = round(max(0.01, s_px * (1.0 - rt_rate)), 3)
        s_gain = max(rt_rate * 2.8, (eval_params.tp_short_pct / 100.0) * scale_tp)
        s_tp = round(max(0.01, min(s_be - 0.02, s_px * (1.0 - s_gain))), 2)
        s_sl = round(s_px * (1.0 + eval_params.sl_pct / 100.0), 2)
        s_fee = calc_leg_fee_rmb(lot_shares * s_px, True, cost_cfg) + calc_leg_fee_rmb(lot_shares * s_tp, False, cost_cfg) + 2.0 * slip * lot_shares
        s_net = round((s_px - s_tp) * lot_shares - s_fee, 0)
        short_rows.append(
            {
                "label": label,
                "tag": tag,
                "recommended": rec,
                "dist_pct": dist_pct,
                "entry_price": s_px,
                "breakeven_price": s_be,
                "tp_price": s_tp,
                "sl_price": s_sl,
                "est_net_rmb": int(s_net),
                "gap_to_last_rmb": round(s_px - last_price, 2),
            }
        )

    return {"anchor_ref": round(ref, 3), "base_step_pct": round(base_step * 100.0, 2), "long_t": long_rows, "short_t": short_rows}


class AppContext:
    """Shared server state & helper orchestrations."""

    def __init__(self, db_path: Path = DB_PATH, collector: Optional[MarketDataCollector] = None) -> None:
        self.storage = QuantStorage(db_path)
        self.collector = collector or MarketDataCollector(self.storage)
        self.ws_clients: Set[WebSocket] = set()
        self.backfill_state: Dict[str, Any] = {
            "running": False,
            "message": "空闲",
            "step": 0,
            "total": 0,
            "last_summary": None,
            "error": None,
        }
        self.train_state: Dict[str, Any] = {
            "running": False,
            "message": "空闲",
            "step": 0,
            "total": 0,
            "last_run_id": None,
            "error": None,
        }
        self._lock = threading.Lock()

    def build_live_snapshot(self, timeframe: str = "1m", days: int = 3) -> Dict[str, Any]:
        """Compute full unified live/recent snapshot using exact active strategy & cost config."""
        cfg_bundle = self.storage.get_active_config()
        strat = T0StrategyParams.from_dict(cfg_bundle["strategy"])
        cost_cfg = AccountCostConfig.from_dict(cfg_bundle["account"])
        session = get_market_session_info()
        snaps = self.storage.get_asset_snapshots()

        # Load sufficient trailing history (at least 12 days) for accurate 10-day ToD volume baseline
        compute_days = max(int(days), 12)
        active_tf = timeframe
        df = self.storage.load_bars(TARGET_ASSET.secid, active_tf, limit_days=compute_days)
        fallback_used = False
        if df.empty and active_tf == "1m":
            df = self.storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=compute_days)
            if not df.empty:
                active_tf = "5m"
                fallback_used = True

        daily_df = self.storage.load_bars(TARGET_ASSET.secid, "1d")
        daily_regime = compute_daily_regime_map(daily_df)
        target_dates = df["trade_date"].astype(str).tolist() if not df.empty else [session["today"]]
        daily_regime = extend_regime_map_for_intraday(daily_df, target_dates, daily_regime)

        if df.empty:
            return {
                "has_data": False,
                "requested_timeframe": timeframe,
                "active_timeframe": active_tf,
                "fallback_used": fallback_used,
                "session": session,
                "config": cfg_bundle,
                "coverage": self.storage.get_coverage_stats(TARGET_ASSET.secid),
                "latest_quote": snaps.get(TARGET_ASSET.secid),
                "daily_regime": daily_regime.get(session["today"])
                or (list(daily_regime.values())[-1] if daily_regime else {"score": 0.0, "label": "暂无日线", "rsi14": 50.0, "bias_pct": 0.0}),
                "bars": [],
                "signals": [],
                "execution_card": None,
                "recent_sim_summary": None,
            }

        # Scale bar-duration parameters cleanly when viewing 1m candles with 5m-calibrated strategy
        eval_params = T0StrategyParams.from_dict(strat.to_dict())
        if active_tf == "1m" and strat.timeframe == "5m":
            eval_params.cooldown_bars = int(strat.cooldown_bars) * 5
            eval_params.max_hold_bars = int(strat.max_hold_bars) * 5
            eval_params.max_hold_short_bars = int(strat.max_hold_short_bars) * 5
        eval_params.timeframe = active_tf

        fallback_5m_df = (
            self.storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
            if active_tf == "1m"
            else None
        )
        sector_df = build_synced_sector_series(self.storage, df, active_tf, gold_weight=eval_params.gold_weight)
        ctx = precompute_intraday_context(
            df,
            eval_params,
            cost_cfg,
            sector_df=sector_df,
            daily_regime_map=daily_regime,
            fallback_5m_df=fallback_5m_df,
        )
        unique_loaded_days = sorted(df["trade_date"].astype(str).unique().tolist())
        display_start_date = unique_loaded_days[-max(1, int(days)):][0]
        slice_start_idx = next((idx for idx, d in enumerate(ctx.trade_date) if d >= display_start_date), 0)

        sig = evaluate_signals_from_context(ctx, eval_params, start_idx=slice_start_idx, include_records=True)
        sim = simulate_t0_portfolio(sig, eval_params, cost_cfg)
        setup_radar = build_setup_radar(ctx, eval_params)

        last_rec = sig.bar_records[-1]
        last_price = float(last_rec["close"])
        last_anchor = float(last_rec["anchor"])
        last_atr = float(last_rec["atr"])
        rt_rate = round_trip_cost_rate(last_price, cost_cfg)
        lot_shares = max(100, (int(cost_cfg.t_shares_per_trade) // 100) * 100)
        slip = cost_cfg.slippage_ticks * cost_cfg.tick_size
        est_buy_fee = calc_leg_fee_rmb(lot_shares * last_price, is_sell=False, cfg=cost_cfg)
        est_sell_fee = calc_leg_fee_rmb(lot_shares * last_price, is_sell=True, cfg=cost_cfg)
        est_total_friction_rmb = est_buy_fee + est_sell_fee + (2.0 * slip * lot_shares)

        last_day = last_rec["trade_date"]
        reg_info = daily_regime.get(last_day) or (
            list(daily_regime.values())[-1]
            if daily_regime
            else {"score": 0.0, "label": "震荡均衡", "rsi14": 50.0, "bias_pct": 0.0, "ma60_bias_pct": 0.0, "ma60_shield": False}
        )

        # Cross-market commodities + macro ETFs from SQLite snapshot cache
        commodities = build_cached_commodities(snaps, gold_weight=eval_params.gold_weight)
        cmd_comp = commodities.get("cmdty_comp")
        commodities["cmdty_spread"] = round(float(last_rec["zijin_ret"]) - 1.15 * float(cmd_comp), 2) if cmd_comp is not None else None
        etf_quotes = {
            e.code: {
                "name": e.name,
                "price": (snaps.get(e.secid) or {}).get("last_price"),
                "pct": (snaps.get(e.secid) or {}).get("day_chg_pct"),
            }
            for e in MACRO_ETFS
        }

        last_setup = str(last_rec.get("setup_type") or "")
        last_tp_pct = float(last_rec.get("tp_pct") or 0.0)
        last_sl_pct = float(last_rec.get("sl_pct") or 0.0)
        if last_rec["action"] == "BUY" and last_tp_pct > 0:
            suggested_tp = last_price * (1.0 + last_tp_pct / 100.0)
        elif last_rec["action"] == "SELL" and last_tp_pct > 0:
            suggested_tp = last_price * (1.0 - last_tp_pct / 100.0)
        else:
            suggested_tp = last_anchor

        long_stop_p = last_price * (1.0 - (last_sl_pct / 100.0 if last_sl_pct > 0 else eval_params.sl_pct / 100.0))
        short_stop_p = last_price * (1.0 + (last_sl_pct / 100.0 if last_sl_pct > 0 else eval_params.sl_pct / 100.0))
        action_ladder = _build_action_ladder(last_anchor, last_price, last_atr, rt_rate, eval_params, cost_cfg, lot_shares)
        recommended_side = (
            "LONG_T"
            if last_rec["action"] == "BUY" or (last_rec["action"] != "SELL" and float(last_rec["comp_z"]) <= -0.35)
            else "SHORT_T"
        )
        cmdty_shield = (
            "WARN" if (cmd_comp is not None and float(cmd_comp) <= -0.85)
            else ("BOOST" if (cmd_comp is not None and float(cmd_comp) >= 0.60) else "OK")
        )
        ma60_shield = "WARN" if reg_info.get("ma60_shield") else "OK"

        # Actionable execution ladder + macro telemetry for trader
        exec_card = {
            "ts": last_rec["ts"],
            "trade_date": last_day,
            "is_today_live": last_day == session["today"],
            "pre_close": round(float(reg_info.get("prev_close") or 0.0), 2) if reg_info.get("prev_close") == reg_info.get("prev_close") else None,
            "last_price": last_price,
            "vwap": last_rec["vwap"],
            "anchor": last_anchor,
            "upper": last_rec["upper"],
            "lower": last_rec["lower"],
            "comp_z": last_rec["comp_z"],
            "buy_thresh": last_rec["buy_thresh"],
            "sell_thresh": last_rec["sell_thresh"],
            "vol_ratio": last_rec["vol_ratio"],
            "zijin_ret_pct": last_rec["zijin_ret"],
            "sector_ret_pct": last_rec["sector_ret"],
            "sector_spread_pct": round(last_rec["sector_ret"] - last_rec["zijin_ret"], 3),
            "action": last_rec["action"],
            "reason": last_rec["reason"],
            "setup_type": last_setup,
            "recommended_side": recommended_side,
            "cmdty_shield": cmdty_shield,
            "ma60_shield": ma60_shield,
            "long_t_breakeven_price": round(last_price * (1.0 + rt_rate), 3),
            "short_t_breakeven_price": round(last_price * (1.0 - rt_rate), 3),
            "suggested_tp_price": round(suggested_tp, 3),
            "long_t_stop_price": round(max(0.01, long_stop_p), 3),
            "short_t_stop_price": round(short_stop_p, 3),
            "rt_cost_pct": round(rt_rate * 100.0, 3),
            "min_required_edge_pct": round(eval_params.min_edge_mult * rt_rate * 100.0, 3),
            "current_edge_pct": last_rec["expected_edge_pct"],
            "est_friction_rmb": round(est_total_friction_rmb, 2),
            "lot_shares": lot_shares,
        }

        open_ledger = [r for r in self.storage.list_ledger_trades(limit=20) if r["status"] == "OPEN"]

        # Filter notable signal/block events for right sidebar stream
        signal_events = [
            r
            for r in sig.bar_records
            if r["action"] in ("BUY", "SELL") or r["reason"] in ("KNIFE_BLOCKED", "SECTOR_CRASH_LOCK", "BREAKOUT_LOCKED")
        ]

        return {
            "has_data": True,
            "requested_timeframe": timeframe,
            "active_timeframe": active_tf,
            "fallback_used": fallback_used,
            "session": session,
            "config": cfg_bundle,
            "coverage": self.storage.get_coverage_stats(TARGET_ASSET.secid),
            "latest_quote": snaps.get(TARGET_ASSET.secid),
            "daily_regime": reg_info,
            "commodities": commodities,
            "etfs": etf_quotes,
            "action_ladder": action_ladder,
            "open_ledger_trades": open_ledger,
            "bars": sig.bar_records[-780:],  # Up to ~3 full days of 1m bars or 16 days of 5m bars
            "signals": signal_events[-60:],
            "execution_card": exec_card,
            "setup_radar": setup_radar,
            "recent_sim_summary": sim["summary"],
            "recent_sim_trades": sim["trades"][-20:],
        }

    def build_matrix_snapshot(self) -> Dict[str, Any]:
        """Compute Gold10 x Copper10 x HS300 20-day real DB return matrix & live quotes."""
        snaps = self.storage.get_asset_snapshots()
        cfg = self.storage.get_active_config()
        gold_w = float(cfg["strategy"].get("gold_weight", 0.45))

        def _asset_stats(asset) -> Dict[str, Any]:
            df = self.storage.load_bars(asset.secid, "1d", limit_days=23)
            snap = snaps.get(asset.secid) or {}
            mcap = float(snap.get("mcap_yi") or asset.default_mcap)
            if not df.empty:
                closes = df["close"].astype(float).tolist()
                dates = df["trade_date"].tolist()
                c0 = closes[0]
                c_last = float(snap.get("last_price") or closes[-1])
                c_prev = closes[-2] if len(closes) >= 2 else c_last
                day_chg = snap.get("day_chg_pct")
                if day_chg is None:
                    day_chg = ((c_last / c_prev) - 1.0) * 100.0 if c_prev > 0 else 0.0
                ret_20 = ((c_last / c0) - 1.0) * 100.0 if c0 > 0 else 0.0
                series = [round((c / c0) * 100.0, 3) for c in closes]
            else:
                c_last = float(snap.get("last_price") or 0.0)
                day_chg = float(snap.get("day_chg_pct") or 0.0)
                ret_20 = 0.0
                dates = []
                series = []
            return {
                "secid": asset.secid,
                "code": asset.code,
                "name": asset.name,
                "group": asset.group,
                "mcap_yi": round(mcap, 1),
                "last_price": round(c_last, 2) if c_last else None,
                "day_chg_pct": round(float(day_chg), 2),
                "ret_20_pct": round(float(ret_20), 2),
                "vol_ratio": snap.get("vol_ratio"),
                "dates": dates,
                "norm_series": series,
            }

        zijin_stat = _asset_stats(TARGET_ASSET)
        hs_stat = _asset_stats(HS300_ASSET)
        gold_rows = [_asset_stats(a) for a in GOLD_10]
        copper_rows = [_asset_stats(a) for a in COPPER_10]

        def _weighted_group_ret(rows: List[Dict[str, Any]]) -> float:
            tot_m = sum(r["mcap_yi"] for r in rows)
            if tot_m <= 0:
                return 0.0
            return round(sum((r["mcap_yi"] / tot_m) * r["ret_20_pct"] for r in rows), 2)

        gold_20 = _weighted_group_ret(gold_rows)
        copper_20 = _weighted_group_ret(copper_rows)
        blend_20 = round(gold_w * gold_20 + (1.0 - gold_w) * copper_20, 2)

        return {
            "zijin": zijin_stat,
            "hs300": hs_stat,
            "gold_10": gold_rows,
            "copper_10": copper_rows,
            "gold_20_pct": gold_20,
            "copper_20_pct": copper_20,
            "blend_20_pct": blend_20,
            "gold_total_mcap_yi": round(sum(r["mcap_yi"] for r in gold_rows), 1),
            "copper_total_mcap_yi": round(sum(r["mcap_yi"] for r in copper_rows), 1),
            "gold_weight": gold_w,
        }


def create_app(db_path: Path = DB_PATH, collector: Optional[MarketDataCollector] = None) -> FastAPI:
    """Create FastAPI application bound to the specified SQLite path and collector."""
    app = FastAPI(title="紫金矿业 601899.SH 机构级 T+0 量化终端", version="2.1.0")
    ctx = AppContext(db_path=db_path, collector=collector)
    app.state.ctx = ctx

    @app.middleware("http")
    async def no_cache_frontend(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(str(index_file))

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "session": get_market_session_info()}

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return {
            "session": get_market_session_info(),
            "coverage": ctx.storage.get_coverage_stats(TARGET_ASSET.secid),
            "config": ctx.storage.get_active_config(),
            "backfill": ctx.backfill_state,
            "train": ctx.train_state,
            "recent_runs": ctx.storage.list_train_runs(limit=8),
        }

    @app.post("/api/data/backfill")
    def start_backfill(req: BackfillRequest) -> Dict[str, Any]:
        with ctx._lock:
            if ctx.backfill_state["running"]:
                return {"started": False, "message": "回补任务已在运行中", "state": ctx.backfill_state}
            ctx.backfill_state = {
                "running": True,
                "message": "正在初始化历史回补...",
                "step": 0,
                "total": 1,
                "last_summary": ctx.backfill_state.get("last_summary"),
                "error": None,
            }

        def _worker() -> None:
            def _prog(msg: str, cur: int, tot: int) -> None:
                ctx.backfill_state["message"] = msg
                ctx.backfill_state["step"] = cur
                ctx.backfill_state["total"] = tot

            try:
                summary = ctx.collector.backfill_history(
                    months=req.months,
                    include_sector_5m=req.include_sector_5m,
                    progress_cb=_prog,
                )
                ctx.backfill_state["last_summary"] = summary
                ctx.backfill_state["message"] = "回补完成"
            except Exception as exc:
                logger.exception("Backfill failed")
                ctx.backfill_state["error"] = str(exc)
                ctx.backfill_state["message"] = f"回补失败: {exc}"
            finally:
                ctx.backfill_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "state": ctx.backfill_state}

    @app.post("/api/live/sync")
    async def live_sync(
        timeframe: str = Query(default="1m", pattern="^(1m|5m)$"),
        days: int = Query(default=3, ge=1, le=20),
    ) -> Dict[str, Any]:
        sync_res = await asyncio.to_thread(ctx.collector.sync_live_tick)
        snapshot = ctx.build_live_snapshot(timeframe=timeframe, days=days)
        snapshot["sync_meta"] = sync_res
        await _broadcast_ws(ctx, {"type": "snapshot", "data": snapshot})
        return snapshot

    @app.get("/api/live/snapshot")
    def live_snapshot(
        timeframe: str = Query(default="1m", pattern="^(1m|5m)$"),
        days: int = Query(default=3, ge=1, le=20),
    ) -> Dict[str, Any]:
        return ctx.build_live_snapshot(timeframe=timeframe, days=days)

    @app.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return ctx.storage.get_active_config()

    @app.post("/api/config")
    async def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
        # Validate fields strictly via dataclasses before persisting
        cur = ctx.storage.get_active_config()
        if req.strategy is not None:
            merged_s = {**cur["strategy"], **req.strategy}
            T0StrategyParams.from_dict(merged_s)
        if req.account is not None:
            merged_a = {**cur["account"], **req.account}
            AccountCostConfig.from_dict(merged_a)
        updated = ctx.storage.save_active_config(strategy=req.strategy, account=req.account)
        snap = ctx.build_live_snapshot(timeframe=updated["strategy"].get("timeframe", "1m"))
        await _broadcast_ws(ctx, {"type": "snapshot", "data": snap})
        return {"config": updated, "snapshot": snap}

    @app.post("/api/train/run")
    def start_training(req: TrainRequest) -> Dict[str, Any]:
        with ctx._lock:
            if ctx.train_state["running"]:
                return {"started": False, "message": "Walk-Forward 训练已在运行中", "state": ctx.train_state}
            ctx.train_state = {
                "running": True,
                "message": "准备 Walk-Forward 训练切片...",
                "step": 0,
                "total": req.n_folds + 2,
                "last_run_id": ctx.train_state.get("last_run_id"),
                "error": None,
            }

        def _worker() -> None:
            def _prog(msg: str, cur: int, tot: int) -> None:
                ctx.train_state["message"] = msg
                ctx.train_state["step"] = cur
                ctx.train_state["total"] = tot

            try:
                cfg_bundle = ctx.storage.get_active_config()
                base_p = T0StrategyParams.from_dict(cfg_bundle["strategy"])
                cost_c = AccountCostConfig.from_dict(cfg_bundle["account"])
                res = run_walk_forward_training(
                    ctx.storage,
                    timeframe=req.timeframe,
                    lookback_days=req.lookback_days,
                    n_folds=req.n_folds,
                    purge_days=req.purge_days,
                    base_params=base_p,
                    cost_cfg=cost_c,
                    progress_cb=_prog,
                )
                ctx.train_state["last_run_id"] = res["run_id"]
                ctx.train_state["message"] = f"训练完成 ({res['run_id']})"
            except Exception as exc:
                logger.exception("Walk-Forward training failed")
                ctx.train_state["error"] = str(exc)
                ctx.train_state["message"] = f"训练失败: {exc}"
            finally:
                ctx.train_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "state": ctx.train_state}

    @app.get("/api/train/runs")
    def list_train_runs() -> Dict[str, Any]:
        return {"runs": ctx.storage.list_train_runs(limit=15), "state": ctx.train_state}

    @app.get("/api/train/run/{run_id}")
    def get_train_run(run_id: str) -> Dict[str, Any]:
        run = ctx.storage.get_train_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Train run {run_id} not found")
        stress = run.get("stress_test")
        if isinstance(stress, dict) and stress.get("future_cone") is None and run.get("oos_daily_curve"):
            acct = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
            lot_sh = max(100, (int(acct.t_shares_per_trade) // 100) * 100)
            stress["future_cone"] = build_oos_block_cone(run["oos_daily_curve"], sleeve_cap=max(1.0, lot_sh * 20.0))
        return run

    @app.post("/api/train/deploy")
    async def deploy_train_params(req: DeployRequest) -> Dict[str, Any]:
        run = ctx.storage.get_train_run(req.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Train run {req.run_id} not found")
        plateaus = run.get("top_plateaus") or []
        chosen = next((p["params"] for p in plateaus if p["rank"] == req.rank), run.get("best_params"))
        if not chosen:
            raise HTTPException(status_code=400, detail="No deployable parameters found in train run")
        updated = ctx.storage.save_active_config(strategy=chosen, source_run_id=req.run_id)
        snap = ctx.build_live_snapshot(timeframe=chosen.get("timeframe", "5m"))
        await _broadcast_ws(ctx, {"type": "snapshot", "data": snap})
        return {"deployed": True, "config": updated, "snapshot": snap}

    @app.get("/api/matrix")
    def matrix_snapshot() -> Dict[str, Any]:
        return ctx.build_matrix_snapshot()

    @app.get("/api/ledger")
    def list_ledger() -> Dict[str, Any]:
        rows = ctx.storage.list_ledger_trades(limit=200)
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        closed = [r for r in rows if r["status"] == "CLOSED" and r["net_pnl_rmb"] is not None]
        total_pnl = sum(float(r["net_pnl_rmb"]) for r in closed)
        total_fees = sum(float(r["fee_rmb"]) for r in closed)
        wins = sum(1 for r in closed if float(r["net_pnl_rmb"]) > 0)
        base_sh = max(100, int(cfg.base_shares))
        base_init = float(cfg.base_cost_price or 20.0)
        wool_per_sh = total_pnl / base_sh
        diluted = max(0.01, base_init - wool_per_sh)
        return {
            "trades": rows,
            "summary": {
                "total_closed": len(closed),
                "open_count": sum(1 for r in rows if r["status"] == "OPEN"),
                "win_rate_pct": round((wins / len(closed)) * 100.0, 1) if closed else 0.0,
                "net_pnl_rmb": round(total_pnl, 2),
                "total_fees_rmb": round(total_fees, 2),
                "base_shares": base_sh,
                "base_cost_price": round(base_init, 3),
                "cum_wool_per_share": round(wool_per_sh, 4),
                "diluted_cost_price": round(diluted, 4),
            },
        }

    @app.get("/api/ledger/export")
    def export_ledger_csv() -> Response:
        rows = ctx.storage.list_ledger_trades(limit=500)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ID", "交易日期", "方向", "股数", "开仓时间", "开仓价", "平仓时间", "平仓价", "税费(元)", "净盈亏(元)", "收益率(%)", "状态", "备注"])
        for r in rows:
            writer.writerow([
                r["id"], r["trade_date"], r["direction"], r["shares"],
                r["open_time"], r["open_price"], r.get("close_time") or "",
                r.get("close_price") or "", r.get("fee_rmb") or 0.0,
                r.get("net_pnl_rmb") or "", r.get("net_pnl_pct") or "",
                r["status"], r.get("notes") or "",
            ])
        csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="zijin_t0_ledger.csv"'},
        )

    @app.post("/api/ledger/open")
    def open_ledger_trade(req: LedgerOpenRequest) -> Dict[str, Any]:
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        t_date = req.trade_date or get_market_session_info()["today"]
        is_sell_open = req.direction == "SHORT_T"
        open_fee = calc_leg_fee_rmb(req.shares * req.open_price, is_sell=is_sell_open, cfg=cfg)
        tid = ctx.storage.add_ledger_trade(
            {
                "trade_date": t_date,
                "direction": req.direction,
                "shares": req.shares,
                "open_time": req.open_time,
                "open_price": req.open_price,
                "model_signal_price": req.model_signal_price,
                "fee_rmb": round(open_fee, 2),
                "status": "OPEN",
                "notes": req.notes,
            }
        )
        return {"id": tid, "open_fee_rmb": round(open_fee, 2)}

    @app.post("/api/ledger/close/{trade_id}")
    def close_ledger_trade(trade_id: int, req: LedgerCloseRequest) -> Dict[str, Any]:
        row = ctx.storage.get_ledger_trade(trade_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Trade not found")
        if row["status"] == "CLOSED":
            raise HTTPException(status_code=400, detail="Trade already closed")
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        shares = int(row["shares"])
        open_p = float(row["open_price"])
        open_fee = float(row["fee_rmb"] or 0.0)
        is_sell_close = row["direction"] == "LONG_T"
        close_fee = calc_leg_fee_rmb(shares * req.close_price, is_sell=is_sell_close, cfg=cfg)
        total_fee = open_fee + close_fee
        gross = (req.close_price - open_p) * shares if row["direction"] == "LONG_T" else (open_p - req.close_price) * shares
        net_pnl = gross - total_fee
        net_pct = (net_pnl / (shares * open_p)) * 100.0
        ctx.storage.close_ledger_trade(
            trade_id,
            req.close_time,
            req.close_price,
            round(total_fee, 2),
            round(net_pnl, 2),
            round(net_pct, 4),
        )
        return {"id": trade_id, "net_pnl_rmb": round(net_pnl, 2), "net_pnl_pct": round(net_pct, 4), "total_fee_rmb": round(total_fee, 2)}

    @app.delete("/api/ledger/{trade_id}")
    def delete_ledger_trade(trade_id: int) -> Dict[str, Any]:
        ok = ctx.storage.delete_ledger_trade(trade_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Trade not found")
        return {"deleted": True}

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        ctx.ws_clients.add(websocket)
        client_tf = "1m"
        client_interval = 3
        try:
            # Send immediate initial snapshot
            await websocket.send_json({"type": "snapshot", "data": ctx.build_live_snapshot(timeframe=client_tf)})

            async def _recv_loop() -> None:
                nonlocal client_tf, client_interval
                try:
                    while True:
                        msg = await websocket.receive_json()
                        mtype = msg.get("type")
                        if mtype == "configure":
                            tf = msg.get("timeframe")
                            if tf in ("1m", "5m"):
                                client_tf = tf
                            sec = msg.get("interval")
                            if isinstance(sec, (int, float)) and 1 <= int(sec) <= 60:
                                client_interval = int(sec)
                            await websocket.send_json({"type": "snapshot", "data": ctx.build_live_snapshot(timeframe=client_tf)})
                        elif mtype == "sync_now":
                            sync_res = await asyncio.to_thread(ctx.collector.sync_live_tick)
                            snap = ctx.build_live_snapshot(timeframe=client_tf)
                            snap["sync_meta"] = sync_res
                            await websocket.send_json({"type": "snapshot", "data": snap})
                except (WebSocketDisconnect, asyncio.CancelledError):
                    return

            async def _push_loop() -> None:
                try:
                    while True:
                        await asyncio.sleep(client_interval)
                        sess = get_market_session_info()
                        if sess["is_live_market"]:
                            sync_res = await asyncio.to_thread(ctx.collector.sync_live_tick)
                            snap = ctx.build_live_snapshot(timeframe=client_tf)
                            snap["sync_meta"] = sync_res
                            await websocket.send_json({"type": "snapshot", "data": snap})
                except (WebSocketDisconnect, asyncio.CancelledError):
                    return

            recv_task = asyncio.create_task(_recv_loop())
            push_task = asyncio.create_task(_push_loop())
            done, pending = await asyncio.wait([recv_task, push_task], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if not t.cancelled():
                    t.exception()
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except WebSocketDisconnect:
            pass
        finally:
            ctx.ws_clients.discard(websocket)

    return app


async def _broadcast_ws(ctx: AppContext, payload: Dict[str, Any]) -> None:
    dead: List[WebSocket] = []
    for ws in list(ctx.ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        ctx.ws_clients.discard(ws)


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8765, reload=False)
