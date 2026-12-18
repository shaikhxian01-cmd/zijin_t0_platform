"""FastAPI REST + WebSocket backend unifying real-time signals, T+0 ledger, and Walk-Forward training."""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.collectors import (
    SHANGHAI_TZ,
    MarketDataCollector,
    build_cached_commodities,
    build_synced_sector_series,
    get_market_session_info,
    is_bar_closed,
)
from backend.config import (
    COPPER_10,
    DB_PATH,
    FRONTEND_DIR,
    GOLD_10,
    HS300_ASSET,
    MACRO_ETFS,
    PARAMETER_ROLES,
    TARGET_ASSET,
    AccountCostConfig,
    T0StrategyParams,
    validate_config,
)
from backend.execution_sim import estimate_live_setup_fill_prob, is_valid_tick_price, quantize_order_price
from backend.research import extract_signal_feature_vector, score_tp_first_probability
from backend.signal_engine import (
    build_setup_radar,
    compute_daily_regime_map,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    normalize_params_for_timeframe,
    precompute_intraday_context,
    round_trip_cost_rate,
    summarize_hs300_filter_status,
)
from backend.storage import QuantStorage, validate_exec_receipt_consistency
from backend.t0_simulator import calc_leg_fee_rmb, simulate_t0_portfolio
from backend.target_probability import build_target_probability_router
from backend.conditional_entry import build_conditional_entry_router
from backend.profitable_event_filter import build_profitable_event_filter_router
from backend.shadow_strategies import build_shadow_strategies_router, evaluate_shadow_watchlist_on_bars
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
    selection_mode: str = Field(default="deterministic", pattern="^(deterministic|realistic_two_stage)$")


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


class ExecReceiptRequest(BaseModel):
    trade_date: Optional[str] = None
    signal_ts: Optional[str] = None
    setup_type: str = Field(default="EXHAUST_L")
    direction: str = Field(..., pattern="^(LONG_T|SHORT_T)$")
    submitted_limit_px: float = Field(..., gt=0)
    model_signal_price: Optional[float] = None
    ordered_shares: int = Field(..., ge=100)
    filled_shares: int = Field(default=0, ge=0)
    avg_fill_px: Optional[float] = None
    exec_status: str = Field(..., pattern="^(FILLED|PARTIAL_FILL|UNFILLED_CANCELLED)$")
    model_p_fill_forecast_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    submit_ts: Optional[str] = None
    fill_ts: Optional[str] = None
    exec_latency_ms: Optional[int] = Field(default=None, ge=0, le=86400000)
    cancel_replace_cnt: int = Field(default=0, ge=0, le=100)
    bid1_px: Optional[float] = Field(default=None, gt=0)
    ask1_px: Optional[float] = Field(default=None, gt=0)
    l1_imbalance: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    notes: str = ""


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
    tick = max(1e-4, float(cost_cfg.tick_size))
    slip = cost_cfg.slippage_ticks * tick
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

        # Positive-T (Buy dip -> Sell rebound), quantized onto A-share tick grid
        b_px = quantize_order_price(max(tick, ref * (1.0 - base_step * mult)), "BUY", tick, mode="limit")
        b_be = round(b_px * (1.0 + rt_rate), 3)
        b_be_tick = quantize_order_price(b_be, "SELL", tick, mode="limit")
        l_gain = max(rt_rate * 2.8, (eval_params.tp_long_pct / 100.0) * scale_tp)
        b_tp = quantize_order_price(max(b_be + 0.02, b_px * (1.0 + l_gain)), "SELL", tick, mode="limit")
        b_sl = quantize_order_price(max(tick, b_px * (1.0 - eval_params.sl_long_pct / 100.0)), "SELL", tick, mode="limit")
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
                "breakeven_tick_price": b_be_tick,
                "breakeven_is_theoretical_ref": True,
                "tp_price": b_tp,
                "sl_price": b_sl,
                "est_net_rmb": int(b_net),
                "gap_to_last_rmb": round(b_px - last_price, 2),
            }
        )

        # Reverse-T (Sell spike from base shares -> Buy back lower), quantized onto A-share tick grid
        s_px = quantize_order_price(ref * (1.0 + base_step * mult), "SELL", tick, mode="limit")
        s_be = round(max(tick, s_px * (1.0 - rt_rate)), 3)
        s_be_tick = quantize_order_price(s_be, "BUY", tick, mode="limit")
        s_gain = max(rt_rate * 2.8, (eval_params.tp_short_pct / 100.0) * scale_tp)
        s_tp = quantize_order_price(max(tick, min(s_be - 0.02, s_px * (1.0 - s_gain))), "BUY", tick, mode="limit")
        s_sl = quantize_order_price(s_px * (1.0 + eval_params.sl_pct / 100.0), "BUY", tick, mode="limit")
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
                "breakeven_tick_price": s_be_tick,
                "breakeven_is_theoretical_ref": True,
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
        self.ws_clients: Dict[WebSocket, Dict[str, Any]] = {}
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
        self._sync_lock = threading.Lock()
        self._last_sync_mono: float = 0.0
        self._last_sync_res: Optional[Dict[str, Any]] = None
        self._ws_poller_task: Optional[asyncio.Task] = None

    def sync_live_once(self, min_cooldown_sec: float = 2.0, force: bool = False) -> Dict[str, Any]:
        """Deduplicated single-flight live sync across concurrent WS/HTTP callers (P2-07)."""
        with self._sync_lock:
            now_mono = time.monotonic()
            if not force and self._last_sync_res is not None and (now_mono - self._last_sync_mono) < min_cooldown_sec:
                return {**self._last_sync_res, "cached": True}
            res = self.collector.sync_live_tick()
            if res.get("l1_microstructure") is not None:
                self.last_l1_microstructure = res["l1_microstructure"]
            self._last_sync_res = res
            self._last_sync_mono = time.monotonic()
            return {**res, "cached": False}

    def build_live_snapshot(self, timeframe: str = "1m", days: int = 3) -> Dict[str, Any]:
        """Compute full unified live/recent snapshot using exact active strategy & cost config."""
        cfg_bundle = self.storage.get_active_config()
        strat = T0StrategyParams.from_dict(cfg_bundle["strategy"])
        cost_cfg = AccountCostConfig.from_dict(cfg_bundle["account"])
        session = get_market_session_info(
            observe_end_hhmm=strat.observe_end_hhmm,
            no_new_entry_hhmm=strat.no_new_entry_hhmm,
            flatten_hhmm=strat.flatten_hhmm,
        )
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
                "shadow_watchlist": None,
                "recent_sim_summary": None,
            }

        eval_params = normalize_params_for_timeframe(strat, active_tf)

        fallback_5m_df = (
            self.storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
            if active_tf == "1m"
            else None
        )
        sector_df = build_synced_sector_series(self.storage, df, active_tf, gold_weight=eval_params.gold_weight)
        sector_meta = sector_df.attrs.get("sector_meta", {})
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
        sim = simulate_t0_portfolio(
            sig, eval_params, cost_cfg, apply_circuit_breaker=bool(eval_params.circuit_breaker_enabled)
        )
        sim_lifecycle = sim.get("lifecycle") or {}

        # Gate formal decision strictly on closed bars (P1-02)
        raw_last_rec = sig.bar_records[-1]
        latest_raw_closed = is_bar_closed(raw_last_rec["trade_date"], raw_last_rec["hhmm"], active_tf, session)
        closed_indices = [
            idx
            for idx, r in enumerate(sig.bar_records)
            if is_bar_closed(r["trade_date"], r["hhmm"], active_tf, session)
        ]
        today_str = session["today"]
        closed_today_indices = [idx for idx in closed_indices if sig.bar_records[idx]["trade_date"] == today_str]
        today_has_unclosed = any(
            r["trade_date"] == today_str and not is_bar_closed(r["trade_date"], r["hhmm"], active_tf, session)
            for r in sig.bar_records
        )

        if closed_indices:
            decision_bar_idx = closed_indices[-1]
            decision_rec = sig.bar_records[decision_bar_idx]
            decision_closed = True
        else:
            decision_bar_idx = len(sig.bar_records) - 1
            decision_rec = raw_last_rec
            decision_closed = False

        setup_radar = build_setup_radar(ctx, eval_params, idx=slice_start_idx + decision_bar_idx)

        last_price = float(raw_last_rec["close"])
        dec_price = float(decision_rec["close"])
        last_anchor = float(decision_rec["anchor"])
        last_atr = float(decision_rec["atr"])
        rt_rate = round_trip_cost_rate(dec_price, cost_cfg)
        lot_shares = max(100, (int(cost_cfg.t_shares_per_trade) // 100) * 100)
        slip = cost_cfg.slippage_ticks * cost_cfg.tick_size
        est_buy_fee = calc_leg_fee_rmb(lot_shares * dec_price, is_sell=False, cfg=cost_cfg)
        est_sell_fee = calc_leg_fee_rmb(lot_shares * dec_price, is_sell=True, cfg=cost_cfg)
        est_total_friction_rmb = est_buy_fee + est_sell_fee + (2.0 * slip * lot_shares)

        last_day = decision_rec["trade_date"]
        reg_info = daily_regime.get(last_day) or (
            list(daily_regime.values())[-1]
            if daily_regime
            else {"score": 0.0, "label": "震荡均衡", "rsi14": 50.0, "bias_pct": 0.0, "ma60_bias_pct": 0.0, "ma60_shield": False}
        )

        # Freshness & Closed-Bar Validity Audit (P1-02, P1-05)
        data_asof = str(decision_rec["ts"])
        try:
            now_dt = datetime.fromisoformat(str(session["now_iso"]))
            asof_dt = datetime.strptime(data_asof, "%Y-%m-%d %H:%M").replace(tzinfo=SHANGHAI_TZ)
            data_age_sec = max(0, int((now_dt - asof_dt).total_seconds()))
        except Exception:
            data_age_sec = 999999
        max_fresh_sec = 180 if active_tf == "1m" else 420

        is_today_live = last_day == today_str
        if not decision_closed or (not closed_today_indices and today_has_unclosed):
            bar_closed = False
            signal_valid = False
            invalid_reason = "BAR_UNCLOSED"
        elif not session["is_live_market"]:
            bar_closed = latest_raw_closed
            signal_valid = False
            invalid_reason = "LUNCH_BREAK" if session["phase"] == "LUNCH_BREAK" else "MARKET_CLOSED"
        elif not is_today_live:
            bar_closed = latest_raw_closed
            signal_valid = False
            invalid_reason = "NO_TODAY_BAR"
        elif data_age_sec > max_fresh_sec:
            bar_closed = latest_raw_closed
            signal_valid = False
            invalid_reason = "DATA_STALE"
        elif not session["can_open_t"]:
            bar_closed = latest_raw_closed
            signal_valid = False
            invalid_reason = str(session["phase"])
        else:
            bar_closed = True
            signal_valid = True
            invalid_reason = ""

        # Commodities & macro ETFs strictly advisory (P1-07)
        commodities = build_cached_commodities(snaps, gold_weight=eval_params.gold_weight)
        cmd_comp = commodities.get("cmdty_comp")
        commodities["cmdty_spread"] = round(float(decision_rec["zijin_ret"]) - 1.15 * float(cmd_comp), 2) if cmd_comp is not None else None
        commodities["advisory_only"] = True
        commodities["advisory_note"] = "仅作盘中实时情绪参考，未参与历史回测与硬拦截"
        etf_quotes = {
            e.code: {
                "name": e.name,
                "price": (snaps.get(e.secid) or {}).get("last_price"),
                "pct": (snaps.get(e.secid) or {}).get("day_chg_pct"),
            }
            for e in MACRO_ETFS
        }

        raw_action = str(decision_rec["action"])
        raw_reason = str(decision_rec["reason"])
        exec_action = raw_action if signal_valid else "HOLD"
        exec_reason = raw_reason if signal_valid else invalid_reason
        last_setup = str(decision_rec.get("setup_type") or "") if signal_valid else ""
        last_tp_pct = float(decision_rec.get("tp_pct") or 0.0)
        last_sl_pct = float(decision_rec.get("sl_pct") or 0.0)

        # Conditional TP-first & expected payoff estimate from Walk-Forward logistic baseline
        tp_model = None
        src_run_id = cfg_bundle.get("source_run_id")
        if src_run_id:
            run_rec = self.storage.get_train_run(str(src_run_id))
            if run_rec:
                tp_model = run_rec.get("tp_model")
        if tp_model is None:
            recent_r = self.storage.list_train_runs(limit=1)
            if recent_r:
                run_rec = self.storage.get_train_run(recent_r[0]["run_id"])
                if run_rec:
                    tp_model = run_rec.get("tp_model")

        score_setup = str(decision_rec.get("setup_type") or "") or (
            "GAPFADE_S" if float(decision_rec.get("gap_pct", 0.0) if "gap_pct" in decision_rec else ctx.gap_pct[slice_start_idx + decision_bar_idx]) >= eval_params.gap_fade_pct
            else ("EXHAUST_L" if float(decision_rec["comp_z"]) <= 0 else "SURGE_S")
        )
        fvec_long = extract_signal_feature_vector(ctx, slice_start_idx + decision_bar_idx, "EXHAUST_L")
        fvec_short = extract_signal_feature_vector(
            ctx,
            slice_start_idx + decision_bar_idx,
            "GAPFADE_S" if float(ctx.gap_pct[slice_start_idx + decision_bar_idx]) >= eval_params.gap_fade_pct else "SURGE_S",
        )
        prob_long = score_tp_first_probability(tp_model, fvec_long, "EXHAUST_L", direction="LONG_T")
        prob_short = score_tp_first_probability(tp_model, fvec_short, "SURGE_S", direction="SHORT_T")
        fvec_gap = extract_signal_feature_vector(ctx, slice_start_idx + decision_bar_idx, "GAPFADE_S")
        prob_gap = score_tp_first_probability(tp_model, fvec_gap, "GAPFADE_S", direction="SHORT_T")
        fvec = extract_signal_feature_vector(ctx, slice_start_idx + decision_bar_idx, score_setup)
        prob_eval = score_tp_first_probability(tp_model, fvec, score_setup)
        prob_eval["long_eval"] = prob_long
        prob_eval["short_eval"] = prob_short
        prob_eval["experimental"] = True
        prob_eval["status_note"] = (tp_model or {}).get("status_note") or "实验性预测模型｜尚未击败常数基线｜仅作研究积累不参与拦截"
        prob_eval["chosen_ev_thresholds"] = (tp_model or {}).get("chosen_ev_thresholds") or {"LONG_T": 0.0, "SHORT_T": 0.0}

        if (
            eval_params.ev_gate_enabled
            and signal_valid
            and exec_action in ("BUY", "SELL")
            and prob_eval.get("available")
        ):
            dk = "LONG_T" if exec_action == "BUY" else "SHORT_T"
            th_nested = float((prob_eval["chosen_ev_thresholds"] or {}).get(dk, 0.0))
            eff_ev_th = max(float(eval_params.ev_min_rmb), th_nested)
            if float(prob_eval.get("expected_pnl_rmb") or 0.0) < eff_ev_th:
                exec_action = "HOLD"
                exec_reason = "EV_GATE_LOW"
                signal_valid = False
                invalid_reason = "EV_GATE_LOW"

        if (
            eval_params.prob_gate_min > 0.0
            and signal_valid
            and exec_action in ("BUY", "SELL")
            and prob_eval.get("available")
            and float(prob_eval["p_win"] or 0.0) < eval_params.prob_gate_min * 100.0
        ):
            exec_action = "HOLD"
            exec_reason = "PROB_GATE_LOW"
            signal_valid = False
            invalid_reason = "PROB_GATE_LOW"

        # Independent LONG_T / SHORT_T live circuit-breaker gate on active direction
        if eval_params.circuit_breaker_enabled and signal_valid and exec_action in ("BUY", "SELL"):
            dk = "LONG_T" if exec_action == "BUY" else "SHORT_T"
            if (sim_lifecycle.get(dk) or {}).get("status") == "PAUSED_SHADOW":
                exec_action = "HOLD"
                exec_reason = f"CB_PAUSED_{dk}"
                signal_valid = False
                invalid_reason = f"CB_PAUSED_{dk}"

        tick_cfg = max(1e-4, float(cost_cfg.tick_size))
        if exec_action == "BUY" and last_tp_pct > 0:
            suggested_tp = quantize_order_price(dec_price * (1.0 + last_tp_pct / 100.0), "SELL", tick_cfg, mode="limit")
        elif exec_action == "SELL" and last_tp_pct > 0:
            suggested_tp = quantize_order_price(dec_price * (1.0 - last_tp_pct / 100.0), "BUY", tick_cfg, mode="limit")
        elif last_anchor >= dec_price:
            suggested_tp = quantize_order_price(last_anchor, "SELL", tick_cfg, mode="limit")
        else:
            suggested_tp = quantize_order_price(last_anchor, "BUY", tick_cfg, mode="limit")

        long_stop_p = quantize_order_price(
            dec_price * (1.0 - (last_sl_pct / 100.0 if (last_sl_pct > 0 and exec_action == "BUY") else eval_params.sl_long_pct / 100.0)),
            "SELL",
            tick_cfg,
            mode="limit",
        )
        short_stop_p = quantize_order_price(
            dec_price * (1.0 + (last_sl_pct / 100.0 if (last_sl_pct > 0 and exec_action == "SELL") else eval_params.sl_pct / 100.0)),
            "BUY",
            tick_cfg,
            mode="limit",
        )

        # Strictly tri-state recommended_side: WAIT | LONG_T | SHORT_T (P1-05)
        if signal_valid and exec_action == "BUY":
            recommended_side = "LONG_T"
        elif signal_valid and exec_action == "SELL":
            recommended_side = "SHORT_T"
        else:
            recommended_side = "WAIT"

        comp_z_val = float(decision_rec["comp_z"])
        z_bias = "LONG_BIAS" if comp_z_val <= -0.35 else ("SHORT_BIAS" if comp_z_val >= 0.35 else "NEUTRAL")

        action_ladder = _build_action_ladder(last_anchor, last_price, last_atr, rt_rate, eval_params, cost_cfg, lot_shares)
        action_ladder["signal_valid"] = signal_valid
        action_ladder["recommended_side"] = recommended_side
        action_ladder["z_bias"] = z_bias

        cmdty_shield = (
            "ADVISORY_WEAK" if (cmd_comp is not None and float(cmd_comp) <= -0.85)
            else ("ADVISORY_BOOST" if (cmd_comp is not None and float(cmd_comp) >= 0.60) else "ADVISORY_NEUTRAL")
        )
        ma60_shield = "LOCK" if reg_info.get("ma60_shield") else "OK"

        long_be_ref = round(dec_price * (1.0 + rt_rate), 3)
        short_be_ref = round(max(tick_cfg, dec_price * (1.0 - rt_rate)), 3)
        exec_card = {
            "ts": str(raw_last_rec["ts"]),
            "bar_end_ts": data_asof,
            "data_asof": data_asof,
            "data_age_sec": data_age_sec,
            "bar_closed": bar_closed,
            "forming_bar_ts": str(raw_last_rec["ts"]) if not latest_raw_closed else None,
            "signal_valid": signal_valid,
            "invalid_reason": invalid_reason,
            "trade_date": last_day,
            "is_today_live": is_today_live,
            "pre_close": round(float(reg_info.get("prev_close") or 0.0), 2) if reg_info.get("prev_close") == reg_info.get("prev_close") else None,
            "last_price": last_price,
            "signal_bar_close": dec_price,
            "vwap": decision_rec["vwap"],
            "anchor": last_anchor,
            "upper": decision_rec["upper"],
            "lower": decision_rec["lower"],
            "comp_z": comp_z_val,
            "buy_thresh": decision_rec["buy_thresh"],
            "sell_thresh": decision_rec["sell_thresh"],
            "vol_ratio": decision_rec["vol_ratio"],
            "zijin_ret_pct": decision_rec["zijin_ret"],
            "sector_ret_pct": decision_rec["sector_ret"],
            "hs300_ret_pct": decision_rec.get("hs300_ret", 0.0),
            "zijin_vs_hs300_pct": decision_rec.get("zijin_vs_hs300", 0.0),
            "zijin_vs_sector_pct": decision_rec.get("zijin_vs_sector", 0.0),
            "sector_spread_pct": round(decision_rec["sector_ret"] - decision_rec["zijin_ret"], 3),
            "prob_model": prob_eval,
            "lifecycle": sim_lifecycle,
            "base_shares": int(cost_cfg.base_shares),
            "action": exec_action,
            "reason": exec_reason,
            "raw_bar_action": raw_action,
            "raw_bar_reason": raw_reason,
            "setup_type": last_setup,
            "recommended_side": recommended_side,
            "z_bias": z_bias,
            "cmdty_shield": cmdty_shield,
            "cmdty_advisory_only": True,
            "ma60_shield": ma60_shield,
            "observe_end_hhmm": eval_params.observe_end_hhmm,
            "no_new_entry_hhmm": eval_params.no_new_entry_hhmm,
            "flatten_hhmm": eval_params.flatten_hhmm,
            "long_t_breakeven_price": long_be_ref,
            "short_t_breakeven_price": short_be_ref,
            "long_t_breakeven_tick_price": quantize_order_price(long_be_ref, "SELL", tick_cfg, mode="limit"),
            "short_t_breakeven_tick_price": quantize_order_price(short_be_ref, "BUY", tick_cfg, mode="limit"),
            "breakeven_is_theoretical_ref": True,
            "suggested_tp_price": suggested_tp,
            "long_t_stop_price": long_stop_p,
            "short_t_stop_price": short_stop_p,
            "rt_cost_pct": round(rt_rate * 100.0, 3),
            "min_required_edge_pct": round(eval_params.min_edge_mult * rt_rate * 100.0, 3),
            "current_edge_pct": decision_rec["expected_edge_pct"],
            "est_friction_rmb": round(est_total_friction_rmb, 2),
            "lot_shares": lot_shares,
        }

        open_ledger = [r for r in self.storage.list_ledger_trades(limit=50) if r["status"] == "OPEN"]
        ledger_sum = self.storage.get_ledger_summary(
            base_shares=int(cost_cfg.base_shares),
            base_cost_price=float(cost_cfg.base_cost_price),
        )
        open_float_rmb = 0.0
        open_shares_long = 0
        open_shares_short = 0
        for row_o in open_ledger:
            sh_o = int(row_o.get("shares") or 0)
            op_o = float(row_o.get("open_price") or last_price)
            if row_o.get("direction") == "LONG_T":
                open_float_rmb += (last_price - op_o) * sh_o
                open_shares_long += sh_o
            else:
                open_float_rmb += (op_o - last_price) * sh_o
                open_shares_short += sh_o

        base_sh_cfg = max(1, int(cost_cfg.base_shares))
        realized_net_ledger = float(ledger_sum.get("net_pnl_rmb") or 0.0)
        base_cost_ledger = {
            "base_shares": base_sh_cfg,
            "base_cost_price": float(cost_cfg.base_cost_price),
            "effective_cost_price": round(float(ledger_sum.get("effective_cost_price") or cost_cfg.base_cost_price), 4),
            "realized_net_rmb": round(realized_net_ledger, 2),
            "realized_ct_rmb_per_share": round(realized_net_ledger / base_sh_cfg, 5),
            "floating_pnl_rmb": round(open_float_rmb, 2),
            "floating_ct_rmb_per_share": round(open_float_rmb / base_sh_cfg, 5),
            "total_ct_rmb_per_share": round((realized_net_ledger + open_float_rmb) / base_sh_cfg, 5),
            "open_shares_long": open_shares_long,
            "open_shares_short": open_shares_short,
            "open_inventory_util_pct": round(((open_shares_long + open_shares_short) / base_sh_cfg) * 100.0, 2),
            "objective_formula": "max E[C_T^Filled]",
        }

        fill_est = estimate_live_setup_fill_prob(float(decision_rec["vol_ratio"]), last_atr, cost_cfg)
        receipt_cal = self.storage.get_exec_receipt_calibration(tick_size=tick_cfg)
        cal_by_setup = receipt_cal.get("per_setup") or {}
        hs300_filter_status = summarize_hs300_filter_status(ctx, eval_params, start_idx=slice_start_idx)
        radar_by_setup = {str(it.get("key") or it.get("setup") or ""): it for it in setup_radar}
        setup_decision_cards = []
        for st_code, st_title, dir_code, tp_cfg, sl_cfg, p_obj in (
            ("EXHAUST_L", "连跌修复正T", "LONG_T", eval_params.tp_long_pct, eval_params.sl_long_pct, prob_long),
            ("GAPFADE_S", "假高开破VWAP反T", "SHORT_T", eval_params.tp_short_pct, eval_params.sl_pct, prob_gap),
            ("SURGE_S", "暴涨冲高回落反T", "SHORT_T", eval_params.tp_surge_pct, eval_params.sl_pct, prob_short),
        ):
            r_it = radar_by_setup.get(st_code) or {}
            lc_d = sim_lifecycle.get(dir_code) or {"status": "ACTIVE", "trip_reason": "", "shadow_trades": 0}
            rec_st = cal_by_setup.get(st_code) or {}
            ev_v = float(p_obj.get("expected_pnl_rmb") or 0.0) if p_obj.get("available") else 0.0
            pf_prob = float(fill_est["p_fill_pct"]) / 100.0
            ev_filled_v = ev_v * pf_prob - (est_total_friction_rmb * (1.0 - pf_prob) * 0.25)
            setup_decision_cards.append(
                {
                    "setup_type": st_code,
                    "name": st_title,
                    "direction": dir_code,
                    "armed": bool(r_it.get("armed", False)),
                    "status_text": str(r_it.get("status") or "--"),
                    "lifecycle_status": str(lc_d.get("status") or "ACTIVE"),
                    "cb_trip_reason": str(lc_d.get("trip_reason") or ""),
                    "shadow_trades": int(lc_d.get("shadow_trades") or 0),
                    "ev_available": bool(p_obj.get("available")),
                    "ev_experimental": True,
                    "ev_rmb": round(ev_v, 0) if p_obj.get("available") else None,
                    "ev_per_share_rmb": round(ev_v / base_sh_cfg, 5) if p_obj.get("available") else None,
                    "ev_filled_est_rmb": round(ev_filled_v, 0) if p_obj.get("available") else None,
                    "ev_filled_per_share_rmb": round(ev_filled_v / base_sh_cfg, 5) if p_obj.get("available") else None,
                    "fill_prob_pct": fill_est["p_fill_pct"],
                    "fill_prob_range_pct": fill_est["p_fill_range_pct"],
                    "fill_provenance": fill_est["provenance"],
                    "empirical_live_fill_rate_pct": rec_st.get("empirical_live_fill_rate_pct"),
                    "empirical_live_n_receipts": int(rec_st.get("n_receipts") or 0),
                    "tp_pct": round(float(tp_cfg), 2),
                    "sl_pct": round(float(sl_cfg), 2),
                    "prior_mfe_med_pct": p_obj.get("prior_mfe_med_pct"),
                    "prior_mae_med_pct": p_obj.get("prior_mae_med_pct"),
                }
            )

        signal_events = [
            r
            for r in sig.bar_records
            if r["action"] in ("BUY", "SELL")
            or r["reason"] in (
                "KNIFE_BLOCKED",
                "SECTOR_CRASH_LOCK",
                "BREAKOUT_LOCKED",
                "MA60_BEAR_LOCK",
                "HS300_RS_LOCK",
                "GAP_TREND_LOCK",
            )
        ]

        shadow_5m_df = (
            df
            if active_tf == "5m"
            else (
                fallback_5m_df
                if fallback_5m_df is not None and not fallback_5m_df.empty
                else self.storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
            )
        )
        shadow_watchlist = evaluate_shadow_watchlist_on_bars(
            self.storage,
            shadow_5m_df,
            strat,
            cost_cfg,
            session=session,
            daily_df=daily_df,
            sector_df=(sector_df if active_tf == "5m" else None),
            record_recent_days=3,
            persist_signals=True,
            capture_mode="LIVE_STREAM",
            now_dt=datetime.now(SHANGHAI_TZ),
        )

        return {
            "has_data": True,
            "requested_timeframe": timeframe,
            "active_timeframe": active_tf,
            "fallback_used": fallback_used,
            "session": session,
            "config": cfg_bundle,
            "parameter_roles": PARAMETER_ROLES,
            "coverage": self.storage.get_coverage_stats(TARGET_ASSET.secid),
            "coverage_audit": self.storage.get_coverage_audit(TARGET_ASSET.secid),
            "sector_meta": sector_meta,
            "latest_quote": snaps.get(TARGET_ASSET.secid),
            "daily_regime": reg_info,
            "commodities": commodities,
            "etfs": etf_quotes,
            "action_ladder": action_ladder,
            "open_ledger_trades": open_ledger,
            "bars": sig.bar_records[-780:],
            "signals": signal_events[-60:],
            "execution_card": exec_card,
            "setup_radar": setup_radar,
            "setup_decision_cards": setup_decision_cards,
            "shadow_watchlist": shadow_watchlist,
            "live_receipt_calibration": receipt_cal,
            "hs300_filter_status": hs300_filter_status,
            "microstructure_telemetry": {
                "provenance": "FORWARD_LIVE_L1_ONLY_NO_HISTORICAL_L2",
                "last_tick_quote": getattr(self, "last_l1_microstructure", None),
            },
            "base_cost_ledger": base_cost_ledger,
            "lifecycle": sim_lifecycle,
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
                raise HTTPException(status_code=409, detail="历史数据回补任务已在运行中")
            if ctx.train_state["running"]:
                raise HTTPException(status_code=409, detail="Walk-Forward 训练运行中，暂禁止同时执行历史回补")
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
        sync_res = await asyncio.to_thread(ctx.sync_live_once, force=True)
        snapshot = ctx.build_live_snapshot(timeframe=timeframe, days=days)
        snapshot["sync_meta"] = sync_res
        await _broadcast_ws(ctx, snapshot_override_factory=lambda meta: ctx.build_live_snapshot(timeframe=meta["tf"], days=meta["days"]), sync_meta=sync_res)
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
        cur = ctx.storage.get_active_config()
        try:
            merged_s = T0StrategyParams.from_dict({**cur["strategy"], **(req.strategy or {})})
            merged_a = AccountCostConfig.from_dict({**cur["account"], **(req.account or {})})
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"参数格式错误: {exc}") from exc

        errors = validate_config(merged_s, merged_a)
        if errors:
            raise HTTPException(status_code=422, detail="; ".join(errors))

        updated = ctx.storage.save_active_config(strategy=req.strategy, account=req.account)
        snap = ctx.build_live_snapshot(timeframe=updated["strategy"].get("timeframe", "1m"))
        await _broadcast_ws(ctx, payload={"type": "snapshot", "data": snap})
        return {"config": updated, "snapshot": snap}

    @app.post("/api/train/run")
    def start_training(req: TrainRequest) -> Dict[str, Any]:
        with ctx._lock:
            if ctx.train_state["running"]:
                raise HTTPException(status_code=409, detail="Walk-Forward 训练已在运行中")
            if ctx.backfill_state["running"]:
                raise HTTPException(status_code=409, detail="历史回补运行中，暂禁止同时启动 Walk-Forward 训练")
            ctx.train_state = {
                "running": True,
                "message": "准备 Walk-Forward 训练切片...",
                "step": 0,
                "total": req.n_folds + 3,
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
                    selection_mode=req.selection_mode,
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
    def list_ledger(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        base_sh = max(100, int(cfg.base_shares))
        base_init = float(cfg.base_cost_price or 20.0)
        summary = ctx.storage.get_ledger_summary(base_shares=base_sh, base_cost_price=base_init)
        rows = ctx.storage.list_ledger_trades(limit=limit, offset=offset)
        total_count = int(summary["total_count"])
        return {
            "trades": rows,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total_count": total_count,
                "has_more": (offset + len(rows)) < total_count,
            },
            "summary": {
                **summary,
                "base_shares": base_sh,
                "base_cost_price": round(base_init, 3),
                "diluted_cost_price": round(max(0.01, summary["diluted_cost_price"]), 4),
            },
        }

    @app.get("/api/ledger/export")
    def export_ledger_csv() -> Response:
        rows = ctx.storage.list_ledger_trades(limit=None)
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

    @app.get("/api/receipts")
    def list_exec_receipts(limit: int = Query(default=100, ge=1, le=500)) -> Dict[str, Any]:
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        return {
            "receipts": ctx.storage.list_exec_receipts(limit=limit),
            "calibration": ctx.storage.get_exec_receipt_calibration(tick_size=float(cfg.tick_size)),
        }

    @app.post("/api/receipts")
    def add_exec_receipt(req: ExecReceiptRequest) -> Dict[str, Any]:
        cfg = AccountCostConfig.from_dict(ctx.storage.get_active_config()["account"])
        tick = max(1e-4, float(cfg.tick_size))
        if not is_valid_tick_price(req.submitted_limit_px, tick):
            raise HTTPException(status_code=422, detail=f"申报限价 {req.submitted_limit_px} 非 {tick} 元最小变动单位整数倍")
        try:
            validate_exec_receipt_consistency(
                req.exec_status,
                int(req.ordered_shares),
                int(req.filled_shares),
                req.avg_fill_px,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        sess = get_market_session_info()
        t_date = req.trade_date or sess["today"]
        sig_ts = req.signal_ts or sess["now_time"][:5]
        model_pf = req.model_p_fill_forecast_pct
        if model_pf is None:
            df_l = ctx.storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=2)
            vr_v = 1.0
            atr_v = max(tick * 3.0, float(req.submitted_limit_px) * 0.005)
            if not df_l.empty and len(df_l) >= 5:
                tr = (df_l["high"].astype(float) - df_l["low"].astype(float)).tail(12)
                atr_v = max(tick, float(tr.mean()))
            model_pf = estimate_live_setup_fill_prob(vr_v, atr_v, cfg)["p_fill_pct"]

        rid = ctx.storage.add_exec_receipt(
            {
                "trade_date": t_date,
                "signal_ts": sig_ts,
                "setup_type": req.setup_type,
                "direction": req.direction,
                "submitted_limit_px": req.submitted_limit_px,
                "model_signal_price": req.model_signal_price,
                "ordered_shares": int(req.ordered_shares),
                "filled_shares": int(req.filled_shares),
                "avg_fill_px": req.avg_fill_px,
                "exec_status": req.exec_status,
                "model_p_fill_forecast_pct": float(model_pf),
                "submit_ts": req.submit_ts,
                "fill_ts": req.fill_ts,
                "exec_latency_ms": req.exec_latency_ms,
                "cancel_replace_cnt": int(req.cancel_replace_cnt or 0),
                "bid1_px": req.bid1_px,
                "ask1_px": req.ask1_px,
                "l1_imbalance": req.l1_imbalance,
                "notes": req.notes,
            }
        )
        cal = ctx.storage.get_exec_receipt_calibration(tick_size=tick)
        return {"id": rid, "calibration": cal}

    @app.delete("/api/receipts/{receipt_id}")
    def delete_exec_receipt(receipt_id: int) -> Dict[str, Any]:
        if not ctx.storage.delete_exec_receipt(receipt_id):
            raise HTTPException(status_code=404, detail="Receipt not found")
        return {"deleted": True}

    async def _shared_ws_poller() -> None:
        """Single background live-sync scheduler serving all connected WS clients (P2-07)."""
        try:
            while ctx.ws_clients:
                await asyncio.sleep(0.5)
                if not ctx.ws_clients:
                    break
                now_m = time.monotonic()
                due_clients = [
                    (ws, meta)
                    for ws, meta in list(ctx.ws_clients.items())
                    if (now_m - meta.get("last_sent", 0.0)) >= max(1.0, float(meta.get("interval", 3)))
                ]
                if not due_clients:
                    continue
                cfg_s = T0StrategyParams.from_dict(ctx.storage.get_active_config()["strategy"])
                sess = get_market_session_info(
                    observe_end_hhmm=cfg_s.observe_end_hhmm,
                    no_new_entry_hhmm=cfg_s.no_new_entry_hhmm,
                    flatten_hhmm=cfg_s.flatten_hhmm,
                )
                if not sess["is_live_market"]:
                    continue

                min_cd = max(1.0, min(float(m.get("interval", 3)) for _, m in due_clients) * 0.8)
                sync_res = await asyncio.to_thread(ctx.sync_live_once, min_cd, False)
                snap_cache: Dict[tuple[str, int], Dict[str, Any]] = {}
                dead: List[WebSocket] = []
                for ws, meta in due_clients:
                    key = (str(meta.get("tf", "1m")), int(meta.get("days", 3)))
                    if key not in snap_cache:
                        s = ctx.build_live_snapshot(timeframe=key[0], days=key[1])
                        s["sync_meta"] = sync_res
                        snap_cache[key] = s
                    try:
                        await ws.send_json({"type": "snapshot", "data": snap_cache[key]})
                        meta["last_sent"] = time.monotonic()
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    ctx.ws_clients.pop(ws, None)
        except asyncio.CancelledError:
            return

    def _ensure_shared_ws_poller() -> None:
        if ctx._ws_poller_task is None or ctx._ws_poller_task.done():
            ctx._ws_poller_task = asyncio.create_task(_shared_ws_poller())

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        client_meta: Dict[str, Any] = {"tf": "1m", "days": 3, "interval": 3, "last_sent": time.monotonic()}
        ctx.ws_clients[websocket] = client_meta
        _ensure_shared_ws_poller()
        try:
            await websocket.send_json({"type": "snapshot", "data": ctx.build_live_snapshot(timeframe="1m", days=3)})
            while True:
                msg = await websocket.receive_json()
                mtype = msg.get("type")
                if mtype == "configure":
                    tf = msg.get("timeframe")
                    if tf in ("1m", "5m"):
                        client_meta["tf"] = tf
                    days_v = msg.get("days")
                    if isinstance(days_v, (int, float)) and 1 <= int(days_v) <= 20:
                        client_meta["days"] = int(days_v)
                    sec = msg.get("interval")
                    if isinstance(sec, (int, float)) and 1 <= int(sec) <= 60:
                        client_meta["interval"] = int(sec)
                    await websocket.send_json(
                        {
                            "type": "snapshot",
                            "data": ctx.build_live_snapshot(timeframe=client_meta["tf"], days=client_meta["days"]),
                        }
                    )
                    client_meta["last_sent"] = time.monotonic()
                elif mtype == "sync_now":
                    sync_res = await asyncio.to_thread(ctx.sync_live_once, 0.5, True)
                    snap = ctx.build_live_snapshot(timeframe=client_meta["tf"], days=client_meta["days"])
                    snap["sync_meta"] = sync_res
                    await websocket.send_json({"type": "snapshot", "data": snap})
                    client_meta["last_sent"] = time.monotonic()
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            ctx.ws_clients.pop(websocket, None)
            if not ctx.ws_clients and ctx._ws_poller_task is not None and not ctx._ws_poller_task.done():
                ctx._ws_poller_task.cancel()

    app.include_router(build_target_probability_router(ctx.storage))
    app.include_router(build_conditional_entry_router(ctx.storage))
    app.include_router(build_profitable_event_filter_router(ctx.storage))
    app.include_router(build_shadow_strategies_router(ctx.storage))
    return app


async def _broadcast_ws(
    ctx: AppContext,
    payload: Optional[Dict[str, Any]] = None,
    snapshot_override_factory: Optional[Any] = None,
    sync_meta: Optional[Dict[str, Any]] = None,
) -> None:
    dead: List[WebSocket] = []
    for ws, meta in list(ctx.ws_clients.items()):
        try:
            if payload is not None:
                await ws.send_json(payload)
            elif snapshot_override_factory is not None:
                s = snapshot_override_factory(meta)
                if sync_meta is not None:
                    s["sync_meta"] = sync_meta
                await ws.send_json({"type": "snapshot", "data": s})
        except Exception:
            dead.append(ws)
    for ws in dead:
        ctx.ws_clients.pop(ws, None)


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8765, reload=False)
