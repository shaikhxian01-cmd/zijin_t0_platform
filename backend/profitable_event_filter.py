"""V4.2 Event-Filtered Conditional Execution Benchmark (V3.3 Signal Sources + V1.2 Execution & Path Backtest).

Tests strictly separated existing V3.3 candidate event sources under the fixed V1.2 configuration:
    - Direction: REVERSE_T (fixed)
    - Entry Mode: VWAP_LIMIT (fixed passive limit at/above VWAP)
    - Fill Realism: CONSERVATIVE_PENETRATION (fixed)
    - Target / Stop: 0.8% net / 0.5% net, entry_ttl_bars = 2 (fixed, no wide grid search)
    - Evaluation: Strictly out-of-sample (< UNBLINDED_HOLDOUT_START) sequential non-overlapping account path,
      comparing V3.3 event groups directly against V1.2 All-Bar VWAP_LIMIT Control.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.collectors import build_synced_sector_series
from backend.conditional_entry import (
    _fit_two_stage_bundle,
    _score_candidates_with_bundle,
    backtest_non_overlapping_account_path,
    build_conditional_candidate_dataset,
)
from backend.config import AccountCostConfig, T0StrategyParams, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.signal_engine import (
    compute_daily_regime_map,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    normalize_params_for_timeframe,
    precompute_intraday_context,
)
from backend.storage import QuantStorage
from backend.target_probability import DIRECTION_REVERSE_T, build_feature_frame

logger = logging.getLogger(__name__)

V42_EVENT_GROUPS: Tuple[str, ...] = (
    "ALL_BAR_VWAP_CONTROL",
    "V33_GAPFADE_S",
    "V33_GAPFADE_S_FB",
    "V33_SURGE_S",
    "V33_SECTOR_DIV_SHORT",
    "V33_RS_OVEREXTEND_SHORT",
)


class EventFilterEvaluateRequest(BaseModel):
    asset_secid: str = Field(default=TARGET_ASSET.secid)
    target_net_pct: float = Field(default=0.8, gt=0.05, le=3.0)
    stop_loss_pct: float = Field(default=0.5, gt=0.05, le=3.0)
    entry_ttl_bars: int = Field(default=2, ge=1, le=6)
    horizon_end_hhmm: str = Field(default="14:50")
    fill_realism: Literal["CONSERVATIVE_PENETRATION", "LIMIT_TOUCH"] = Field(default="CONSERVATIVE_PENETRATION")
    lookback_days: int = Field(default=0, ge=0, le=3000)
    isolate_unblinded_holdout: bool = Field(default=True)


def extract_v33_candidate_event_sets(
    storage: QuantStorage,
    bars_5m: pd.DataFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    sector_df: pd.DataFrame,
) -> Dict[str, Set[str]]:
    """Extract strictly causal timestamp sets for each separated existing V3.3 candidate group."""
    df = bars_5m.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")
    unique_days = df["trade_date"].astype(str).unique().tolist()
    daily_regime = (
        extend_regime_map_for_intraday(daily_df, unique_days, compute_daily_regime_map(daily_df))
        if daily_df is not None and not daily_df.empty
        else {}
    )

    p_legacy = normalize_params_for_timeframe(T0StrategyParams(**{**params.to_dict(), "gapfade_mode": "legacy"}), "5m")
    ctx = precompute_intraday_context(df, p_legacy, cost_cfg, sector_df=sector_df, daily_regime_map=daily_regime)
    if ctx is None:
        return {k: set() for k in V42_EVENT_GROUPS[1:]}

    sig_legacy = evaluate_signals_from_context(ctx, p_legacy, include_records=False)

    p_fb = T0StrategyParams(**{**p_legacy.to_dict(), "gapfade_mode": "failed_bounce"})
    sig_fb = evaluate_signals_from_context(ctx, p_fb, include_records=False)

    ts_arr = np.asarray(sig_legacy.ts, dtype=object)
    stp_leg = np.asarray(sig_legacy.setup_type, dtype=object)
    stp_fb = np.asarray(sig_fb.setup_type, dtype=object)

    gapfade_ts = set(ts_arr[stp_leg == "GAPFADE_S"].tolist())
    gapfade_fb_ts = set(ts_arr[stp_fb == "GAPFADE_S"].tolist())
    surge_ts = set(ts_arr[stp_leg == "SURGE_S"].tolist())

    # Existing V3.3 sector-divergence & relative-strength short conditions directly from IntradaySignalContext
    sec_div_mask = (
        ctx.in_entry_window
        & (ctx.day_bar_cnt >= 3)
        & (~ctx.breakout_block)
        & ctx.sector_avail
        & (ctx.sector_div_z >= ctx.sell_thresh)
        & (ctx.zijin_vs_sector > 0.0)
        & ctx.edge_ok
    )
    rs_short_mask = (
        ctx.in_entry_window
        & (ctx.day_bar_cnt >= 3)
        & (~ctx.breakout_block)
        & (ctx.comp_z >= ctx.sell_thresh)
        & (
            (ctx.sector_avail & (ctx.zijin_vs_sector > 0.0))
            | (ctx.hs300_avail & (ctx.zijin_vs_hs300 > 0.0))
        )
        & ctx.edge_ok
    )

    return {
        "V33_GAPFADE_S": gapfade_ts,
        "V33_GAPFADE_S_FB": gapfade_fb_ts,
        "V33_SURGE_S": surge_ts,
        "V33_SECTOR_DIV_SHORT": set(ts_arr[sec_div_mask].tolist()),
        "V33_RS_OVEREXTEND_SHORT": set(ts_arr[rs_short_mask].tolist()),
    }


def _compute_concentration_and_gate(
    rows: Sequence[Dict[str, Any]],
    path_summary: Dict[str, Any],
    bundle: Dict[str, Any],
    cost_cfg: AccountCostConfig,
    direction: str = DIRECTION_REVERSE_T,
    min_ev_filled_pct: Optional[float] = None,
    min_p_fill: float = 0.0,
) -> Dict[str, Any]:
    """Attach single-day concentration check & pass/fail research gate to account path summary."""
    p_fill_all, _, ev_f_all, _ = _score_candidates_with_bundle(bundle, rows)
    t_shares = min(max(100, int(cost_cfg.base_shares)), max(100, int(cost_cfg.t_shares_per_trade)))
    by_day: Dict[str, Dict[int, int]] = {}
    for idx, r in enumerate(rows):
        by_day.setdefault(str(r["trade_date"]), {})[int(r["decision_li"])] = idx

    day_rmbs: List[float] = []
    for td in sorted(by_day.keys()):
        free_li = -1
        d_rmb = 0.0
        for li in sorted(by_day[td].keys()):
            if li < free_li:
                continue
            idx = by_day[td][li]
            if float(p_fill_all[idx]) < min_p_fill:
                continue
            if min_ev_filled_pct is not None and float(ev_f_all[idx]) < min_ev_filled_pct:
                continue
            rec = rows[idx]
            if rec["filled"]:
                fill_nom = float(rec["fill_px"]) * float(rec.get("nominal_ratio", 1.0))
                d_rmb += (float(rec["realized_net_pct"]) / 100.0) * (fill_nom * t_shares)
            free_li = int(rec["exit_bar"])
        day_rmbs.append(d_rmb)

    net_rmb = float(path_summary["net_pnl_rmb"])
    best_day = max(day_rmbs) if day_rmbs else 0.0
    best_day_share_pct = ((best_day / net_rmb) * 100.0) if (net_rmb > 1e-6 and best_day > 0.0) else None
    n_filled = int(path_summary["n_filled"])
    pf = float(path_summary["profit_factor"])
    trimmed_pf = float(path_summary["top5pct_trimmed_pf"])

    not_single_day_driven = (best_day_share_pct is not None and best_day_share_pct < 50.0 and trimmed_pf > 1.0)
    passes_gate = bool(net_rmb > 0.0 and pf > 1.0 and n_filled >= 25 and not_single_day_driven)

    return {
        "n_orders_submitted": path_summary["n_orders_submitted"],
        "n_filled": n_filled,
        "fill_rate_pct": path_summary["fill_rate_pct"],
        "tp_first_win_pct": path_summary["tp_first_win_pct"],
        "net_pnl_rmb": path_summary["net_pnl_rmb"],
        "c_t_rmb_per_share": path_summary["c_t_rmb_per_share"],
        "profit_factor": pf,
        "top5pct_trimmed_pf": trimmed_pf,
        "max_drawdown_rmb": path_summary["max_drawdown_rmb"],
        "max_drawdown_pct": path_summary["max_drawdown_pct"],
        "best_day_rmb": round(best_day, 2),
        "best_day_share_of_net_pct": round(best_day_share_pct, 1) if best_day_share_pct is not None else None,
        "pct_boot_positive_rmb": path_summary["pct_boot_positive_rmb"],
        "passes_research_gate": passes_gate,
    }


def _evaluate_group_path(
    group_rows: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
    cost_cfg: AccountCostConfig,
    cal_ev_filled_med: float,
) -> Dict[str, Any]:
    """Compare raw event execution vs V1.2 conditional screening within a candidate group."""
    if not group_rows:
        empty = {
            "n_orders_submitted": 0,
            "n_filled": 0,
            "fill_rate_pct": 0.0,
            "tp_first_win_pct": 0.0,
            "net_pnl_rmb": 0.0,
            "c_t_rmb_per_share": 0.0,
            "profit_factor": 0.0,
            "top5pct_trimmed_pf": 0.0,
            "max_drawdown_rmb": 0.0,
            "max_drawdown_pct": 0.0,
            "best_day_rmb": 0.0,
            "best_day_share_of_net_pct": None,
            "pct_boot_positive_rmb": 0.0,
            "passes_research_gate": False,
        }
        return {"raw_vwap_limit": empty, "v12_screened_ev": empty}

    raw_path = backtest_non_overlapping_account_path(
        group_rows,
        bundle,
        mode_filter="VWAP_LIMIT",
        cost_cfg=cost_cfg,
        direction=DIRECTION_REVERSE_T,
    )
    raw_report = _compute_concentration_and_gate(group_rows, raw_path, bundle, cost_cfg)

    scr_path = backtest_non_overlapping_account_path(
        group_rows,
        bundle,
        mode_filter="VWAP_LIMIT",
        min_ev_filled_pct=float(cal_ev_filled_med),
        min_p_fill=0.20,
        rank_by="ev_filled",
        cost_cfg=cost_cfg,
        direction=DIRECTION_REVERSE_T,
    )
    scr_report = _compute_concentration_and_gate(
        group_rows, scr_path, bundle, cost_cfg, min_ev_filled_pct=float(cal_ev_filled_med), min_p_fill=0.20
    )
    return {"raw_vwap_limit": raw_report, "v12_screened_ev": scr_report}


def evaluate_v33_events_with_v12(
    storage: QuantStorage,
    req: EventFilterEvaluateRequest,
) -> Dict[str, Any]:
    """Run strictly separated OOS backtest comparing V1.2 All-Bar Control vs individual V3.3 event groups."""
    bars = storage.load_bars(req.asset_secid, "5m", limit_days=req.lookback_days or None)
    if bars.empty:
        raise HTTPException(status_code=404, detail="数据库中缺少目标 5m 行情数据")
    bars_1m = storage.load_bars(req.asset_secid, "1m")

    active_cfg = storage.get_active_config()
    params = T0StrategyParams.from_dict(active_cfg["strategy"])
    cost_cfg = AccountCostConfig.from_dict(active_cfg["account"])
    sector = build_synced_sector_series(storage, bars, "5m", gold_weight=params.gold_weight)
    base_feat = build_feature_frame(bars, sector, req.horizon_end_hhmm)

    # Generate canonical V1.2 VWAP_LIMIT candidates strictly using fixed REVERSE_T + 0.8%/0.5% + CONSERVATIVE_PENETRATION
    records, cand_summary = build_conditional_candidate_dataset(
        bars,
        base_feat,
        direction=DIRECTION_REVERSE_T,
        target_net_pct=req.target_net_pct,
        stop_loss_pct=req.stop_loss_pct,
        entry_ttl_bars=req.entry_ttl_bars,
        horizon_end_hhmm=req.horizon_end_hhmm,
        fill_realism=req.fill_realism,
        cost_cfg=cost_cfg,
        bars_1m=bars_1m,
        entry_modes=("VWAP_LIMIT",),
    )

    event_sets = extract_v33_candidate_event_sets(storage, bars, params, cost_cfg, sector)

    all_days = sorted({str(r["trade_date"]) for r in records})
    pre_days = [d for d in all_days if d < UNBLINDED_HOLDOUT_START]
    hold_days = [d for d in all_days if d >= UNBLINDED_HOLDOUT_START]
    use_iso = bool(req.isolate_unblinded_holdout and len(pre_days) >= 30 and len(hold_days) > 0)
    dev_days = pre_days if use_iso else all_days
    dev_set = set(dev_days)
    dev_rows = [r for r in records if r["trade_date"] in dev_set]
    unb_rows = [r for r in records if r["trade_date"] >= UNBLINDED_HOLDOUT_START] if use_iso else []

    if len(dev_days) < 10:
        raise ValueError("开发区间交易日不足 (至少需要 10 个交易日)")

    tr_end = max(5, int(len(dev_days) * 0.60))
    cal_end = max(tr_end + 2, int(len(dev_days) * 0.80))
    tr_rows = [r for r in dev_rows if r["trade_date"] in set(dev_days[:tr_end])]
    cal_rows = [r for r in dev_rows if r["trade_date"] in set(dev_days[tr_end:cal_end])]
    oos_rows = [r for r in dev_rows if r["trade_date"] in set(dev_days[cal_end:])]

    bundle = _fit_two_stage_bundle(tr_rows, cal_rows)
    cal_pf, _, cal_ev_f, _ = _score_candidates_with_bundle(bundle, cal_rows)
    cal_fillable = cal_ev_f[cal_pf >= 0.20]
    cal_ev_med = float(np.median(cal_fillable)) if len(cal_fillable) > 0 else 0.0

    def _run_groups(split_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ALL_BAR_VWAP_CONTROL": _evaluate_group_path(split_rows, bundle, cost_cfg, cal_ev_med)
        }
        for grp_name, ts_set in event_sets.items():
            sub = [r for r in split_rows if r["decision_ts"] in ts_set]
            out[grp_name] = {
                "event_trigger_bars": len(sub),
                **_evaluate_group_path(sub, bundle, cost_cfg, cal_ev_med),
            }
        return out

    dev_oos_groups = _run_groups(oos_rows)
    unblinded_groups = _run_groups(unb_rows) if len(unb_rows) >= 20 else None

    return {
        "fixed_config": {
            "direction": DIRECTION_REVERSE_T,
            "entry_mode": "VWAP_LIMIT",
            "fill_realism": req.fill_realism,
            "target_net_pct": req.target_net_pct,
            "stop_loss_pct": req.stop_loss_pct,
            "entry_ttl_bars": req.entry_ttl_bars,
            "horizon_end_hhmm": req.horizon_end_hhmm,
            "cal_ev_filled_median_gate_pct": round(cal_ev_med, 4),
        },
        "validation_governance": {
            "unblinded_holdout_start": UNBLINDED_HOLDOUT_START,
            "holdout_isolated": use_iso,
            "dev_oos_range": [oos_rows[0]["trade_date"], oos_rows[-1]["trade_date"]] if oos_rows else None,
            "dev_oos_days": len({r["trade_date"] for r in oos_rows}),
            "unblinded_range": [hold_days[0], hold_days[-1]] if use_iso else None,
        },
        "candidate_summary": cand_summary,
        "dev_oos_groups": dev_oos_groups,
        "unblinded_diagnostic_groups": unblinded_groups,
    }


def build_profitable_event_filter_router(storage: QuantStorage) -> APIRouter:
    """Expose fixed-spec V4.2 V3.3-event + V1.2-execution evaluation route."""
    router = APIRouter(prefix="/api/event-filter", tags=["event-filter-v4.2"])

    @router.post("/evaluate")
    def evaluate_event_filter(req: EventFilterEvaluateRequest) -> Dict[str, Any]:
        if req.asset_secid != TARGET_ASSET.secid:
            raise HTTPException(status_code=422, detail=f"V4.2 暂只支持主标的 {TARGET_ASSET.secid}")
        try:
            return evaluate_v33_events_with_v12(storage, req)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("V4.2 event-filter evaluation failed")
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return router
