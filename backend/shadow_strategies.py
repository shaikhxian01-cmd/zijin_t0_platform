"""V4.3 SHADOW_ONLY Strategy Registry, Closed-Bar Point-in-Time Evaluator, and Settlement Ledger.

Strict research governance rules enforced by this module:
1. All strategies are permanently locked to `status="SHADOW_ONLY"` with `auto_trade_allowed=False`.
2. Shadow evaluation NEVER mutates `execution_card["action"]`, `action_ladder`, or `setup_radar`.
3. All limit entry, take-profit, and stop-loss prices are tick-aligned via the same nominal/QFQ
   helpers (`quantize_order_price`, `_compute_exit_barriers_for_entry`) used by V1.2/V4.2.
4. Forward observation strictly separates bars with `trade_date > "2026-12-17"` (`is_post_20261217_forward=1`)
   from earlier unblinded/development history, and flags the N=400,000 multiple-testing DSR=0% caveat.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from backend.collectors import SHANGHAI_TZ, build_synced_sector_series, get_market_session_info, is_bar_closed
from backend.conditional_entry import (
    InvalidCostConfigurationError,
    _compute_candidate_limit_price,
    _compute_exit_barriers_for_entry,
    _queue_trial_passed,
    calc_conditional_net_pct,
    compute_daily_nominal_ratio_map,
)
from backend.config import AccountCostConfig, T0StrategyParams, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.execution_sim import FILL_MODEL_PROVENANCE, _bar_volume_lot_cap, is_valid_tick_price
from backend.signal_engine import (
    IntradaySignalContext,
    compute_daily_regime_map,
    extend_regime_map_for_intraday,
    normalize_params_for_timeframe,
    precompute_intraday_context,
)
from backend.storage import QuantStorage

logger = logging.getLogger(__name__)

FORWARD_VALIDATION_CUTOFF_DATE = "2026-12-17"
SIM_ENGINE_VERSION = "v4.3.1-ohlcv-shadow"
SHADOW_MAX_VOL_PART_RATE = 0.20
LIVE_CAPTURE_MAX_LAG_SEC = 360.0


@dataclass(frozen=True)
class ShadowHypothesis:
    """Immutable specification of a Monte-Carlo plateau-verified SHADOW_ONLY strategy."""

    strategy_id: str
    source_experiment: str
    trial_id: int
    display_name: str
    direction: str
    event_rule: str
    entry_mode: str
    barrier_mode: str  # "FIXED_PCT" | "ATR_MULT"
    target_param: float
    stop_param: float
    offset_param: float
    entry_ttl_bars: int
    horizon_end_hhmm: str
    max_hold_bars: int
    window_start: str
    window_end: str
    th1: float
    th2: float
    th3: float
    win_bars: int
    vwap_weight: float
    vol_break: float
    sector_weight: float
    gold_weight: float
    use_guard: bool
    regime_filter: int
    status: str
    auto_trade_allowed: bool
    shadow_tier: str  # "PRIMARY_WATCH" | "SECONDARY_CANDIDATE" | "LEGACY_BASELINE" | "NEGATIVE_CONTROL"
    shadow_tier_label: str
    display_rank: int
    unblinded_regime_warning: Optional[str]
    research_summary: Dict[str, Any]


SHADOW_EXPERIMENT_400K_SUMMARY: Dict[str, Any] = {
    "artifact_tag": "V4.3_MC_4X100K_LAB",
    "total_trials": 400000,
    "total_cost_valid": 387048,
    "total_train_gate_pass": 2187,
    "distinct_train_families_count": 151,
    "plateau_survivors_count": 5,
    "long_t_plateau_survivors": 0,
    "tier_governance": {
        "PRIMARY_WATCH": [56727, 206816, 79964],
        "SECONDARY_CANDIDATE": [204950],
        "LEGACY_BASELINE": [57312],
        "NEGATIVE_CONTROL": [209251],
    },
    "dev_train_range": "2019-07-16 ~ 2024-09-25",
    "dev_oos_range": "2024-09-26 ~ 2025-12-03",
    "unblinded_range": f"{UNBLINDED_HOLDOUT_START} ~ {FORWARD_VALIDATION_CUTOFF_DATE}",
    "forward_validation_start": "2026-12-18",
    "dsr_multiple_testing_caveat": (
        "All 5 400k survivors scored OOS DSR(N=387,048)=0.0%~0.5% under Bailey-Lopez de Prado multiple-testing "
        "adjustment. Strict post-2026-12-17 forward SHADOW_ONLY observation is mandatory before considering live use."
    ),
    "experiments": {
        "EXP1_CROSS_FACTOR_FIXED": {
            "n_sampled": 100000,
            "n_valid": 93522,
            "pct_raw_pos": 22.06,
            "n_train_gate_pass": 580,
            "long_t_pass": 35,
            "reverse_t_pass": 545,
        },
        "EXP2_SHORT_TIMESTOP": {
            "n_sampled": 100000,
            "n_valid": 96734,
            "pct_raw_pos": 22.00,
            "n_train_gate_pass": 384,
            "long_t_pass": 13,
            "reverse_t_pass": 371,
        },
        "EXP3_ATR_ADAPTIVE": {
            "n_sampled": 100000,
            "n_valid": 100000,
            "pct_raw_pos": 29.68,
            "n_train_gate_pass": 910,
            "long_t_pass": 35,
            "reverse_t_pass": 875,
        },
        "EXP4_TREND_ASYMMETRIC": {
            "n_sampled": 100000,
            "n_valid": 96792,
            "pct_raw_pos": 23.98,
            "n_train_gate_pass": 313,
            "long_t_pass": 45,
            "reverse_t_pass": 268,
        },
    },
    "equal_weight_portfolio_5_survivors": {
        "dev_train": {"net_rmb": 40587.50, "max_dd_rmb": -3427.35, "sharpe_ann": 1.838},
        "dev_oos": {"net_rmb": 20432.27, "max_dd_rmb": -4417.33, "sharpe_ann": 2.151},
        "unblinded": {"net_rmb": 24032.10, "max_dd_rmb": -4352.25, "sharpe_ann": 1.979},
    },
}


SHADOW_HYPOTHESES: Tuple[ShadowHypothesis, ...] = (
    ShadowHypothesis(
        strategy_id="MC400K_RUNUP3D_SECTOR_DIV_LOCAL_PCT_56727",
        source_experiment="EXP1_CROSS_FACTOR_FIXED",
        trial_id=56727,
        display_name="3日连涨+板块负背离 前高挂单反T (#56727)",
        direction="REVERSE_T",
        event_rule="RUNUP3D_SECTOR_DIV_S",
        entry_mode="LOCAL_EXTREME_LIMIT",
        barrier_mode="FIXED_PCT",
        target_param=1.30,
        stop_param=2.20,
        offset_param=0.20,
        entry_ttl_bars=1,
        horizon_end_hhmm="14:30",
        max_hold_bars=0,
        window_start="09:40",
        window_end="14:20",
        th1=3.36,
        th2=1.06,
        th3=0.33,
        win_bars=16,
        vwap_weight=0.67,
        vol_break=2.48,
        sector_weight=0.59,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="PRIMARY_WATCH",
        shadow_tier_label="主要观察对象",
        display_rank=1,
        unblinded_regime_warning=None,
        research_summary={
            "train_1t": {"n_filled": 108, "net_rmb": 31577.42, "pf": 1.784, "trim_pf": 1.477},
            "oos_1t": {"n_filled": 22, "net_rmb": 27084.73, "pf": 3.473, "trim_pf": 2.690, "sharpe": 2.463},
            "oos_15t": {"net_rmb": 26329.18, "pf": 3.350},
            "oos_2t": {"net_rmb": 26279.19, "pf": 3.307},
            "unblinded_1t": {"n_filled": 25, "net_rmb": 46014.51, "pf": 3.083, "trim_pf": 2.574},
            "plateau_81": {"all3_pos": "81/81", "all3_trim_gt1": "81/81", "oos_med_net": 26684.57},
            "dsr_pct": 0.5,
        },
    ),
    ShadowHypothesis(
        strategy_id="MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816",
        source_experiment="EXP3_ATR_ADAPTIVE",
        trial_id=206816,
        display_name="3日连涨+上影疲态 VWAP/ATR反T (#206816)",
        direction="REVERSE_T",
        event_rule="RUNUP3D_UPPER_WICK_S",
        entry_mode="VWAP_LIMIT",
        barrier_mode="ATR_MULT",
        target_param=4.00,
        stop_param=5.45,
        offset_param=1.90,
        entry_ttl_bars=4,
        horizon_end_hhmm="14:40",
        max_hold_bars=0,
        window_start="10:00",
        window_end="13:30",
        th1=2.88,
        th2=0.67,
        th3=0.0,
        win_bars=20,
        vwap_weight=0.48,
        vol_break=1.62,
        sector_weight=0.16,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="PRIMARY_WATCH",
        shadow_tier_label="主要观察对象",
        display_rank=2,
        unblinded_regime_warning=None,
        research_summary={
            "train_1t": {"n_filled": 85, "net_rmb": 55344.92, "pf": 2.759, "trim_pf": 2.094},
            "oos_1t": {"n_filled": 24, "net_rmb": 23551.13, "pf": 2.080, "trim_pf": 1.284, "sharpe": 1.181},
            "oos_15t": {"net_rmb": 22551.13, "pf": 2.020},
            "oos_2t": {"net_rmb": 21651.14, "pf": 1.969},
            "unblinded_1t": {"n_filled": 22, "net_rmb": 29279.26, "pf": 1.901, "trim_pf": 1.187},
            "plateau_81": {"all3_pos": "81/81", "all3_trim_gt1": "81/81", "oos_med_net": 21687.57},
            "dsr_pct": 0.0,
        },
    ),
    ShadowHypothesis(
        strategy_id="MC400K_MULTI_DAY_RUNUP_VWAP_PCT_79964",
        source_experiment="EXP1_CROSS_FACTOR_FIXED",
        trial_id=79964,
        display_name="3日连涨稳健扩展固定止盈VWAP反T (#79964)",
        direction="REVERSE_T",
        event_rule="MULTI_DAY_RUNUP_S",
        entry_mode="VWAP_LIMIT",
        barrier_mode="FIXED_PCT",
        target_param=2.20,
        stop_param=2.05,
        offset_param=0.35,
        entry_ttl_bars=4,
        horizon_end_hhmm="14:30",
        max_hold_bars=0,
        window_start="10:00",
        window_end="14:20",
        th1=3.17,
        th2=1.68,
        th3=0.0,
        win_bars=8,
        vwap_weight=0.71,
        vol_break=1.45,
        sector_weight=0.56,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="PRIMARY_WATCH",
        shadow_tier_label="主要观察对象",
        display_rank=3,
        unblinded_regime_warning=None,
        research_summary={
            "train_1t": {"n_filled": 114, "net_rmb": 50219.21, "pf": 2.504, "trim_pf": 1.969},
            "oos_1t": {"n_filled": 23, "net_rmb": 19244.41, "pf": 2.520, "trim_pf": 1.408, "sharpe": 1.513},
            "oos_15t": {"net_rmb": 18444.41, "pf": 2.417},
            "oos_2t": {"net_rmb": 17644.41, "pf": 2.310},
            "unblinded_1t": {"n_filled": 16, "net_rmb": 40291.17, "pf": 4.429, "trim_pf": 3.623},
            "plateau_81": {"all3_pos": "81/81", "all3_trim_gt1": "81/81", "oos_med_net": 20180.22},
            "dsr_pct": 0.0,
        },
    ),
    ShadowHypothesis(
        strategy_id="MC400K_RUNUP3D_UPPER_WICK_OFFSET_ATR_204950",
        source_experiment="EXP3_ATR_ADAPTIVE",
        trial_id=204950,
        display_name="3日连涨+上影疲态 上方偏移挂单/ATR (#204950)",
        direction="REVERSE_T",
        event_rule="RUNUP3D_UPPER_WICK_S",
        entry_mode="OFFSET_LIMIT",
        barrier_mode="ATR_MULT",
        target_param=3.75,
        stop_param=5.45,
        offset_param=0.70,
        entry_ttl_bars=4,
        horizon_end_hhmm="14:40",
        max_hold_bars=0,
        window_start="09:35",
        window_end="14:35",
        th1=3.98,
        th2=0.23,
        th3=0.0,
        win_bars=10,
        vwap_weight=0.54,
        vol_break=1.73,
        sector_weight=0.22,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="SECONDARY_CANDIDATE",
        shadow_tier_label="次级候选",
        display_rank=4,
        unblinded_regime_warning=None,
        research_summary={
            "train_1t": {"n_filled": 72, "net_rmb": 29745.90, "pf": 2.215, "trim_pf": 1.592},
            "oos_1t": {"n_filled": 20, "net_rmb": 17801.47, "pf": 2.796, "trim_pf": 2.136, "sharpe": 1.440},
            "oos_15t": {"net_rmb": 17001.48, "pf": 2.641},
            "oos_2t": {"net_rmb": 16201.48, "pf": 2.499},
            "unblinded_1t": {"n_filled": 13, "net_rmb": 29174.03, "pf": 6.635, "trim_pf": 4.565},
            "plateau_81": {"all3_pos": "78/81", "all3_trim_gt1": "45/81", "oos_med_net": 13519.34},
            "dsr_pct": 0.0,
        },
    ),
    ShadowHypothesis(
        strategy_id="MC100K_MULTI_DAY_RUNUP_57312",
        source_experiment="MC100K_V4_2_BASELINE",
        trial_id=57312,
        display_name="3日连涨冲高VWAP限价反T (旧基准 #57312)",
        direction="REVERSE_T",
        event_rule="MULTI_DAY_RUNUP_S",
        entry_mode="VWAP_LIMIT",
        barrier_mode="FIXED_PCT",
        target_param=0.80,
        stop_param=2.40,
        offset_param=0.05,
        entry_ttl_bars=2,
        horizon_end_hhmm="14:30",
        max_hold_bars=0,
        window_start="10:00",
        window_end="14:40",
        th1=3.10,
        th2=1.66,
        th3=0.0,
        win_bars=8,
        vwap_weight=0.79,
        vol_break=2.22,
        sector_weight=0.60,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="LEGACY_BASELINE",
        shadow_tier_label="旧基准",
        display_rank=5,
        unblinded_regime_warning=None,
        research_summary={
            "train_1t": {"n_filled": 129, "net_rmb": 25585.66, "pf": 1.670, "trim_pf": 1.414},
            "oos_1t": {"n_filled": 27, "net_rmb": 16320.57, "pf": 2.395, "trim_pf": 1.944, "sharpe": 1.718},
            "oos_15t": {"net_rmb": 16120.58, "pf": 2.343},
            "unblinded_1t": {"n_filled": 19, "net_rmb": 27282.25, "pf": 3.254, "trim_pf": 2.958},
            "dsr_pct": 0.0,
        },
    ),
    ShadowHypothesis(
        strategy_id="MC400K_SECTOR_DIV_OFFSET_ATR_209251",
        source_experiment="EXP3_ATR_ADAPTIVE",
        trial_id=209251,
        display_name="纯板块正背离 早盘偏移挂单/ATR (负面参照 #209251)",
        direction="REVERSE_T",
        event_rule="SECTOR_DIV",
        entry_mode="OFFSET_LIMIT",
        barrier_mode="ATR_MULT",
        target_param=3.25,
        stop_param=4.45,
        offset_param=0.85,
        entry_ttl_bars=1,
        horizon_end_hhmm="14:40",
        max_hold_bars=0,
        window_start="09:45",
        window_end="11:25",
        th1=1.14,
        th2=0.44,
        th3=0.0,
        win_bars=16,
        vwap_weight=0.88,
        vol_break=2.09,
        sector_weight=0.23,
        gold_weight=0.45,
        use_guard=False,
        regime_filter=0,
        status="SHADOW_ONLY",
        auto_trade_allowed=False,
        shadow_tier="NEGATIVE_CONTROL",
        shadow_tier_label="负面参照",
        display_rank=6,
        unblinded_regime_warning="UNBLINDED_2025_12_TO_2026_12_NEGATIVE_NET_-24598_PF_0.406",
        research_summary={
            "train_1t": {"n_filled": 103, "net_rmb": 36050.06, "pf": 1.785, "trim_pf": 1.329},
            "oos_1t": {"n_filled": 22, "net_rmb": 14479.61, "pf": 2.178, "trim_pf": 1.528, "sharpe": 1.315},
            "oos_15t": {"net_rmb": 13529.61, "pf": 2.058},
            "oos_2t": {"net_rmb": 12479.61, "pf": 1.939},
            "unblinded_1t": {"n_filled": 15, "net_rmb": -24598.48, "pf": 0.406, "trim_pf": 0.212},
            "plateau_81": {"oos_pos": "81/81", "oos15_pos": "81/81", "unb_pos": "23/81", "oos_med_net": 14927.60},
            "oos_corr_vs_runup_cluster": 0.085,
            "dsr_pct": 0.0,
        },
    ),
)

SHADOW_HYPOTHESES_BY_ID: Dict[str, ShadowHypothesis] = {h.strategy_id: h for h in SHADOW_HYPOTHESES}


class ShadowReconcileRequest(BaseModel):
    asset_secid: str = Field(default=TARGET_ASSET.secid)
    lookback_days: int = Field(default=5, ge=1, le=30)


def _shadow_nom_ratio(raw_ratio: float) -> float:
    """Snap live unadjusted days near 1.0 to 1.0 so broker limit prices remain exact 0.01 ticks."""
    r = float(raw_ratio) if math.isfinite(float(raw_ratio)) else 1.0
    if abs(r - 1.0) <= 0.025:
        return 1.0
    return max(0.5, r)


def compute_shadow_effective_barriers(hyp: ShadowHypothesis, atr_pct: float) -> Tuple[float, float, float]:
    """Resolve effective TP%, SL%, and offset% matching the C99 400k kernel barrier rules."""
    if hyp.barrier_mode == "FIXED_PCT":
        return float(hyp.target_param), float(hyp.stop_param), float(hyp.offset_param)
    a_p = float(atr_pct) if (math.isfinite(float(atr_pct)) and float(atr_pct) >= 0.05) else 0.25
    tp_eff = float(np.clip(float(hyp.target_param) * a_p, 0.30, 3.00))
    sl_eff = float(np.clip(float(hyp.stop_param) * a_p, 0.35, 3.20))
    off_eff = float(np.clip(float(hyp.offset_param) * a_p, 0.05, 1.20))
    return tp_eff, sl_eff, off_eff


def _build_params_for_hypothesis(base_params: T0StrategyParams, hyp: ShadowHypothesis) -> T0StrategyParams:
    return normalize_params_for_timeframe(
        T0StrategyParams(
            **{
                **base_params.to_dict(),
                "timeframe": "5m",
                "win_bars": int(hyp.win_bars),
                "vwap_weight": float(hyp.vwap_weight),
                "vol_break": float(hyp.vol_break),
                "sector_weight": float(hyp.sector_weight),
                "gold_weight": float(hyp.gold_weight),
            }
        ),
        "5m",
    )


def check_shadow_trigger_at_index(
    ctx: IntradaySignalContext,
    hyp: ShadowHypothesis,
    idx: int,
) -> Tuple[bool, str]:
    """Strictly causal point-in-time trigger check matching the C99 search definitions."""
    if idx < 0 or idx >= len(ctx.ts):
        return False, "OUT_OF_RANGE"
    if int(ctx.day_bar_cnt[idx]) < 3:
        return False, "WARMUP_BARS"
    hm = str(ctx.hhmm[idx])
    if hm < hyp.window_start or hm >= hyp.window_end or hm >= hyp.horizon_end_hhmm:
        return False, "OUTSIDE_WINDOW"

    p3 = float(ctx.prev_ret_3[idx])
    comp_z = float(ctx.comp_z[idx])
    vw_dist = float(ctx.vwap_dist[idx])
    clv_v = float(ctx.clv[idx])
    ret1 = float(ctx.impulse_ret[idx])
    sec_ok = bool(ctx.sector_avail[idx])
    sec_div = float(ctx.sector_div_z[idx])
    zj_vs_sec = float(ctx.zijin_vs_sector[idx])

    rule = hyp.event_rule
    if rule == "MULTI_DAY_RUNUP_S":
        if not math.isfinite(p3) or p3 < hyp.th1 or comp_z < hyp.th2:
            return False, f"WAIT(p3={p3:.2f}%/{hyp.th1:.2f}%, Z={comp_z:.2f}/{hyp.th2:.2f})"
        return True, f"prev_ret_3={p3:.2f}%>={hyp.th1:.2f}% & comp_z={comp_z:.2f}>={hyp.th2:.2f}"

    if rule == "RUNUP3D_UPPER_WICK_S":
        ok = math.isfinite(p3) and p3 >= hyp.th1 and vw_dist >= hyp.th2 and clv_v <= 0.40 and ret1 < 0.0
        if not ok:
            return False, f"WAIT(p3={p3:.2f}%, vw={vw_dist:.2f}%, clv={clv_v:.2f})"
        return (
            True,
            f"prev_ret_3={p3:.2f}%>={hyp.th1:.2f}% & vwap_dist={vw_dist:.2f}%>={hyp.th2:.2f}% & upper_wick(clv={clv_v:.2f}, ret1={ret1:.2f}%)",
        )

    if rule == "RUNUP3D_SECTOR_DIV_S":
        ok = math.isfinite(p3) and p3 >= hyp.th1 and sec_ok and sec_div >= hyp.th2 and zj_vs_sec > hyp.th3
        if not ok:
            return False, f"WAIT(p3={p3:.2f}%, sec_div={sec_div:.2f}, zj-sec={zj_vs_sec:.2f}%)"
        return (
            True,
            f"prev_ret_3={p3:.2f}%>={hyp.th1:.2f}% & sec_div_z={sec_div:.2f}>={hyp.th2:.2f} & rel={zj_vs_sec:.2f}%>{hyp.th3:.2f}%",
        )

    if rule == "SECTOR_DIV":
        ok = sec_ok and sec_div >= hyp.th1 and zj_vs_sec >= hyp.th2
        if not ok:
            return False, f"WAIT(sec_ok={sec_ok}, sec_div={sec_div:.2f}/{hyp.th1:.2f}, zj-sec={zj_vs_sec:.2f}%/{hyp.th2:.2f}%)"
        return True, f"sec_div_z={sec_div:.2f}>={hyp.th1:.2f} & rel={zj_vs_sec:.2f}%>={hyp.th2:.2f}%"

    return False, f"UNKNOWN_RULE:{rule}"


def _rolling_high_12_at(ctx: IntradaySignalContext, idx: int) -> float:
    td = ctx.trade_date[idx]
    st = max(0, idx - 11)
    best = float(ctx.high[idx])
    for j in range(st, idx + 1):
        if ctx.trade_date[j] == td:
            v = float(ctx.high[j])
            if v > best:
                best = v
    return best


def _rolling_low_12_at(ctx: IntradaySignalContext, idx: int) -> float:
    td = ctx.trade_date[idx]
    st = max(0, idx - 11)
    best = float(ctx.low[idx])
    for j in range(st, idx + 1):
        if ctx.trade_date[j] == td:
            v = float(ctx.low[j])
            if v < best:
                best = v
    return best


def compute_shadow_order_levels(
    ctx: IntradaySignalContext,
    hyp: ShadowHypothesis,
    idx: int,
    cost_cfg: AccountCostConfig,
    nominal_ratio: float = 1.0,
) -> Dict[str, Any]:
    """Compute strictly tick-valid limit entry, TP, and SL prices at closed bar `idx`."""
    c_t = float(ctx.close[idx])
    vw_t = float(ctx.vwap[idx])
    atr_pct = ((float(ctx.atr[idx]) / c_t) * 100.0) if c_t > 0.0 else 0.25
    tp_eff, sl_eff, off_eff = compute_shadow_effective_barriers(hyp, atr_pct)
    nom_r = _shadow_nom_ratio(nominal_ratio)
    tick = max(1e-4, float(cost_cfg.tick_size))
    roll_hi = _rolling_high_12_at(ctx, idx)
    roll_lo = _rolling_low_12_at(ctx, idx)

    limit_px = _compute_candidate_limit_price(
        entry_mode=hyp.entry_mode,
        direction=hyp.direction,
        close_t=c_t,
        vwap_t=vw_t,
        roll_low_12=roll_lo,
        roll_high_12=roll_hi,
        offset_pct=off_eff,
        tick_size=tick,
        nominal_ratio=nom_r,
    )
    try:
        barriers = _compute_exit_barriers_for_entry(
            entry_qfq=limit_px,
            target_net_pct=tp_eff,
            stop_loss_pct=sl_eff,
            direction=hyp.direction,
            cost_cfg=cost_cfg,
            nominal_ratio=nom_r,
            is_passive_entry=True,
        )
        return {
            "cost_valid": True,
            "close_px": round(c_t, 4),
            "limit_entry_px": float(limit_px),
            "tp_px": float(barriers["tp_px"]),
            "sl_px": float(barriers["sl_px"]),
            "tp_eff_pct": round(tp_eff, 4),
            "sl_eff_pct": round(sl_eff, 4),
            "off_eff_pct": round(off_eff, 4),
            "nominal_ratio": nom_r,
        }
    except InvalidCostConfigurationError:
        return {
            "cost_valid": False,
            "close_px": round(c_t, 4),
            "limit_entry_px": float(limit_px),
            "tp_px": 0.0,
            "sl_px": 0.0,
            "tp_eff_pct": round(tp_eff, 4),
            "sl_eff_pct": round(sl_eff, 4),
            "off_eff_pct": round(off_eff, 4),
            "nominal_ratio": nom_r,
        }


def _resolve_row_cost_and_ratio(
    row: Dict[str, Any],
    fallback_cost_cfg: AccountCostConfig,
    nom_ratio_map: Dict[str, float],
) -> Tuple[AccountCostConfig, float]:
    """Load the signal's creation-time frozen AccountCostConfig and nominal ratio."""
    td = str(row["trade_date"])
    raw_snap = row.get("cost_snapshot_json")
    row_cfg = fallback_cost_cfg
    if raw_snap:
        try:
            parsed = json.loads(raw_snap) if isinstance(raw_snap, str) else dict(raw_snap)
            if isinstance(parsed, dict) and parsed:
                row_cfg = AccountCostConfig.from_dict(parsed)
        except Exception:
            row_cfg = fallback_cost_cfg
    raw_nr = row.get("nominal_ratio")
    if raw_nr is not None and math.isfinite(float(raw_nr)) and float(raw_nr) > 0.5:
        nom_r = float(raw_nr)
    else:
        nom_r = _shadow_nom_ratio(nom_ratio_map.get(td, 1.0))
    return row_cfg, nom_r


def _classify_observation_mode(
    bar_td: str,
    bar_hhmm: str,
    *,
    is_latest_closed_bar: bool,
    capture_mode: str,
    obs_dt: datetime,
    data_source: str,
) -> str:
    """Strictly separate real-time captured forward signals from historical catch-up replays."""
    if bar_td <= FORWARD_VALIDATION_CUTOFF_DATE:
        return "PRE_CUTOFF_HISTORICAL"
    if str(capture_mode).upper() != "LIVE_STREAM" or not is_latest_closed_bar:
        return "POST_CUTOFF_REPLAY"
    if str(data_source or "").lower().startswith("backfill"):
        return "POST_CUTOFF_REPLAY"
    try:
        bar_close_dt = datetime.strptime(f"{bar_td} {bar_hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=SHANGHAI_TZ)
        lag_sec = (obs_dt - bar_close_dt).total_seconds()
    except Exception:
        return "POST_CUTOFF_REPLAY"
    if 0.0 <= lag_sec <= LIVE_CAPTURE_MAX_LAG_SEC:
        return "LIVE_FORWARD_CAPTURED"
    return "POST_CUTOFF_REPLAY"


def _reconcile_one_signal_row(
    row: Dict[str, Any],
    day_bars: List[Dict[str, Any]],
    latest_closed_trade_date: str,
    fallback_cost_cfg: AccountCostConfig,
    nom_ratio_map: Dict[str, float],
) -> Optional[Dict[str, Any]]:
    """Advance an unsettled shadow signal strictly across subsequent closed 5m OHLCV bars."""
    sig_ts = str(row["signal_ts"])
    td = str(row["trade_date"])
    direction = str(row["direction"])
    entry_mode = str(row["entry_mode"])
    horizon_hhmm = str(row["horizon_end_hhmm"])
    ttl_bars = max(1, int(row["entry_ttl_bars"]))
    max_hold = max(0, int(row.get("max_hold_bars") or 0))
    tp_eff = float(row["tp_eff_pct"])
    sl_eff = float(row["sl_eff_pct"])
    limit_px = float(row["limit_entry_px"])

    row_cost_cfg, nom_r = _resolve_row_cost_and_ratio(row, fallback_cost_cfg, nom_ratio_map)
    ordered_shares = max(100, int(row.get("ordered_shares") or row.get("shares") or row_cost_cfg.t_shares_per_trade))
    filled_shares = max(0, int(row.get("filled_shares") or 0))
    remaining_shares = (
        max(0, int(row["remaining_shares"]))
        if row.get("remaining_shares") is not None
        else max(0, ordered_shares - filled_shares)
    )
    try:
        fill_slices: List[Any] = json.loads(row.get("fill_slices_json") or "[]")
        if not isinstance(fill_slices, list):
            fill_slices = []
    except Exception:
        fill_slices = []

    tick = max(1e-4, float(row_cost_cfg.tick_size))
    eff_tick = tick / nom_r
    pen_req = eff_tick

    orig_status = str(row["status"])
    status = orig_status
    orig_filled_shares = filled_shares
    fill_ts: Optional[str] = row.get("fill_ts")
    fill_px: Optional[float] = float(row["fill_px"]) if row.get("fill_px") is not None else None
    fill_status = str(row.get("fill_status") or ("FULL_FILL" if (filled_shares > 0 and remaining_shares == 0) else ("PARTIAL_FILL" if filled_shares > 0 else "PENDING")))
    tp_px = float(row["tp_px"])
    sl_px = float(row["sl_px"])

    if not day_bars:
        if latest_closed_trade_date and latest_closed_trade_date > td and status == "PENDING_ENTRY":
            return {
                "status": "EXPIRED_UNFILLED",
                "tp_px": round(tp_px, 4),
                "sl_px": round(sl_px, 4),
                "fill_ts": None,
                "fill_px": None,
                "filled_shares": 0,
                "remaining_shares": ordered_shares,
                "fill_status": "UNFILLED",
                "fill_slices_json": "[]",
                "exit_ts": None,
                "exit_px": None,
                "exit_reason": "SESSION_ENDED_BEFORE_FILL",
                "net_pnl_pct": 0.0,
                "net_pnl_rmb": 0.0,
            }
        return None

    ts_to_pos = {str(b["ts"]): idx for idx, b in enumerate(day_bars)}
    sig_pos = ts_to_pos.get(sig_ts)
    if sig_pos is None:
        sub_after = [idx for idx, b in enumerate(day_bars) if str(b["ts"]) > sig_ts]
        sig_pos = (sub_after[0] - 1) if sub_after else (len(day_bars) - 1)

    eligible_horizon_positions = [idx for idx, b in enumerate(day_bars) if str(b["hhmm"]) <= horizon_hhmm]
    if eligible_horizon_positions:
        horizon_pos = eligible_horizon_positions[-1]
        horizon_reached = str(day_bars[-1]["hhmm"]) >= horizon_hhmm or (latest_closed_trade_date > td)
    else:
        horizon_pos = len(day_bars) - 1
        horizon_reached = latest_closed_trade_date > td

    max_wait_pos = min(horizon_pos, sig_pos + ttl_bars)
    fill_pos: Optional[int] = ts_to_pos.get(fill_ts) if fill_ts else None
    saw_zero_vol_touch = False

    def _try_fill_on_bar(bar_idx: int) -> Tuple[bool, bool]:
        """Try passive limit slice fill on closed OHLCV bar. Returns `(filled_any, zero_vol_rejected)`."""
        nonlocal fill_ts, fill_px, fill_pos, filled_shares, remaining_shares, fill_status, status, tp_px, sl_px
        if remaining_shares <= 0:
            return False, False
        b = day_bars[bar_idx]
        op_k = float(b["open"])
        hi_k = float(b["high"])
        lo_k = float(b["low"])
        vol_k = b.get("volume_hands")
        q_ok = _queue_trial_passed(sig_ts, entry_mode, bar_idx - sig_pos, prob=0.58)

        cand_px: Optional[float] = None
        overshoot = 0.0
        if direction == "LONG_T":
            if op_k <= limit_px:
                cand_px = op_k
                overshoot = max(eff_tick, op_k - lo_k)
            elif lo_k <= limit_px - pen_req or (lo_k <= limit_px and q_ok):
                cand_px = limit_px
                overshoot = limit_px - lo_k
        else:
            if op_k >= limit_px:
                cand_px = op_k
                overshoot = max(eff_tick, hi_k - op_k)
            elif hi_k >= limit_px + pen_req or (hi_k >= limit_px and q_ok):
                cand_px = limit_px
                overshoot = hi_k - limit_px

        if cand_px is None:
            return False, False

        cap_sh = _bar_volume_lot_cap(
            overshoot=overshoot,
            high_p=hi_k,
            low_p=lo_k,
            bar_vol_hands=vol_k,
            tick_size=eff_tick,
            max_part_rate=SHADOW_MAX_VOL_PART_RATE,
            rem_shares=remaining_shares,
        )
        if cap_sh <= 0:
            return False, True

        add_sh = min(remaining_shares, int(cap_sh))
        fill_slices.append([str(b["ts"]), int(add_sh), round(float(cand_px), 4)])
        filled_shares += add_sh
        remaining_shares -= add_sh
        tot_notional = sum(float(sl[1]) * float(sl[2]) for sl in fill_slices)
        fill_px = round(tot_notional / float(filled_shares), 4)
        if fill_ts is None:
            fill_ts = str(b["ts"])
            fill_pos = bar_idx
        fill_status = "FULL_FILL" if remaining_shares == 0 else "PARTIAL_FILL"
        status = "OPEN_FILLED"
        return True, False

    if status == "PENDING_ENTRY":
        for k in range(sig_pos + 1, min(len(day_bars), max_wait_pos + 1)):
            did_fill, zero_rej = _try_fill_on_bar(k)
            if zero_rej:
                saw_zero_vol_touch = True
            if not did_fill:
                continue

            try:
                b_fill = _compute_exit_barriers_for_entry(
                    entry_qfq=float(fill_px),
                    target_net_pct=tp_eff,
                    stop_loss_pct=sl_eff,
                    direction=direction,
                    cost_cfg=row_cost_cfg,
                    nominal_ratio=nom_r,
                    is_passive_entry=True,
                )
                tp_px = float(b_fill["tp_px"])
                sl_px = float(b_fill["sl_px"])
            except InvalidCostConfigurationError:
                return {
                    "status": "COST_INVALID",
                    "tp_px": round(tp_px, 4),
                    "sl_px": round(sl_px, 4),
                    "fill_ts": fill_ts,
                    "fill_px": fill_px,
                    "filled_shares": filled_shares,
                    "remaining_shares": remaining_shares,
                    "fill_status": "COST_INVALID",
                    "fill_slices_json": json.dumps(fill_slices),
                    "exit_ts": fill_ts,
                    "exit_px": fill_px,
                    "exit_reason": "COST_INVALID",
                    "net_pnl_pct": 0.0,
                    "net_pnl_rmb": 0.0,
                }

            # Immediate adverse SL check on first fill bar
            fb = day_bars[fill_pos]
            if (direction == "LONG_T" and float(fb["low"]) <= sl_px) or (
                direction != "LONG_T" and float(fb["high"]) >= sl_px
            ):
                net_pct = calc_conditional_net_pct(
                    float(fill_px),
                    sl_px,
                    direction,
                    row_cost_cfg,
                    nominal_ratio=nom_r,
                    entry_slippage=False,
                    exit_slippage=True,
                )
                net_rmb = (net_pct / 100.0) * (float(fill_px) * nom_r * filled_shares)
                return {
                    "status": "CLOSED_SL",
                    "tp_px": round(tp_px, 4),
                    "sl_px": round(sl_px, 4),
                    "fill_ts": fill_ts,
                    "fill_px": round(float(fill_px), 4),
                    "filled_shares": filled_shares,
                    "remaining_shares": remaining_shares,
                    "fill_status": fill_status,
                    "fill_slices_json": json.dumps(fill_slices),
                    "exit_ts": fill_ts,
                    "exit_px": round(sl_px, 4),
                    "exit_reason": "SL_SAME_FILL_BAR",
                    "net_pnl_pct": round(net_pct, 4),
                    "net_pnl_rmb": round(net_rmb, 2),
                }
            break

        if status == "PENDING_ENTRY":
            last_closed_pos = len(day_bars) - 1
            if last_closed_pos >= sig_pos + ttl_bars or horizon_reached:
                return {
                    "status": "EXPIRED_UNFILLED",
                    "tp_px": round(tp_px, 4),
                    "sl_px": round(sl_px, 4),
                    "fill_ts": None,
                    "fill_px": None,
                    "filled_shares": 0,
                    "remaining_shares": ordered_shares,
                    "fill_status": "REJECTED_ZERO_VOL" if saw_zero_vol_touch else "UNFILLED",
                    "fill_slices_json": "[]",
                    "exit_ts": str(day_bars[min(last_closed_pos, max_wait_pos)]["ts"]),
                    "exit_px": None,
                    "exit_reason": "ZERO_VOLUME_REJECTED" if saw_zero_vol_touch else "TTL_UNFILLED_CONSERVATIVE",
                    "net_pnl_pct": 0.0,
                    "net_pnl_rmb": 0.0,
                }
            return None

    if status == "OPEN_FILLED" and fill_pos is not None and fill_px is not None and filled_shares > 0:
        # Resolve subsequent slice start so an incremental OPEN_FILLED continues cleanly
        last_slice_pos = fill_pos
        if fill_slices:
            last_sl_ts = str(fill_slices[-1][0])
            if last_sl_ts in ts_to_pos:
                last_slice_pos = max(fill_pos, ts_to_pos[last_sl_ts])
        scan_start_pos = (fill_pos + 1) if orig_status == "PENDING_ENTRY" else (last_slice_pos + 1)

        trade_cut_pos = horizon_pos
        if max_hold > 0 and (fill_pos + max_hold) < trade_cut_pos:
            trade_cut_pos = fill_pos + max_hold
        trade_cut_reached = (len(day_bars) - 1 >= trade_cut_pos and (trade_cut_pos < horizon_pos or horizon_reached)) or (
            latest_closed_trade_date > td
        )

        last_avail = min(len(day_bars) - 1, trade_cut_pos)
        for b_idx in range(scan_start_pos, last_avail + 1):
            bar = day_bars[b_idx]
            hit_tp = (
                (float(bar["high"]) >= tp_px + pen_req)
                if direction == "LONG_T"
                else (float(bar["low"]) <= tp_px - pen_req)
            )
            hit_sl = (float(bar["low"]) <= sl_px) if direction == "LONG_T" else (float(bar["high"]) >= sl_px)
            if hit_sl and hit_tp:
                ex_px = sl_px
                ex_status = "CLOSED_SL"
                ex_reason = "SL_TIE_SAME_BAR"
                ex_slip = True
            elif hit_sl:
                op_b = float(bar["open"])
                ex_px = min(op_b, sl_px) if direction == "LONG_T" else max(op_b, sl_px)
                ex_status = "CLOSED_SL"
                ex_reason = "SL_HIT"
                ex_slip = True
            elif hit_tp:
                ex_px = tp_px
                ex_status = "CLOSED_TP"
                ex_reason = "TP_HIT"
                ex_slip = False
            else:
                # If partial fill still rests within TTL, check remaining slice fill
                if remaining_shares > 0 and b_idx <= max_wait_pos:
                    did_more, _ = _try_fill_on_bar(b_idx)
                    if did_more:
                        try:
                            b_upd = _compute_exit_barriers_for_entry(
                                entry_qfq=float(fill_px),
                                target_net_pct=tp_eff,
                                stop_loss_pct=sl_eff,
                                direction=direction,
                                cost_cfg=row_cost_cfg,
                                nominal_ratio=nom_r,
                                is_passive_entry=True,
                            )
                            tp_px = float(b_upd["tp_px"])
                            sl_px = float(b_upd["sl_px"])
                        except InvalidCostConfigurationError:
                            pass
                        if (direction == "LONG_T" and float(bar["low"]) <= sl_px) or (
                            direction != "LONG_T" and float(bar["high"]) >= sl_px
                        ):
                            net_pct = calc_conditional_net_pct(
                                float(fill_px),
                                sl_px,
                                direction,
                                row_cost_cfg,
                                nominal_ratio=nom_r,
                                entry_slippage=False,
                                exit_slippage=True,
                            )
                            net_rmb = (net_pct / 100.0) * (float(fill_px) * nom_r * filled_shares)
                            return {
                                "status": "CLOSED_SL",
                                "tp_px": round(tp_px, 4),
                                "sl_px": round(sl_px, 4),
                                "fill_ts": fill_ts,
                                "fill_px": round(float(fill_px), 4),
                                "filled_shares": filled_shares,
                                "remaining_shares": remaining_shares,
                                "fill_status": fill_status,
                                "fill_slices_json": json.dumps(fill_slices),
                                "exit_ts": str(bar["ts"]),
                                "exit_px": round(sl_px, 4),
                                "exit_reason": "SL_SAME_ADDFILL_BAR",
                                "net_pnl_pct": round(net_pct, 4),
                                "net_pnl_rmb": round(net_rmb, 2),
                            }
                continue

            net_pct = calc_conditional_net_pct(
                float(fill_px),
                ex_px,
                direction,
                row_cost_cfg,
                nominal_ratio=nom_r,
                entry_slippage=False,
                exit_slippage=ex_slip,
            )
            net_rmb = (net_pct / 100.0) * (float(fill_px) * nom_r * filled_shares)
            return {
                "status": ex_status,
                "tp_px": round(tp_px, 4),
                "sl_px": round(sl_px, 4),
                "fill_ts": fill_ts,
                "fill_px": round(float(fill_px), 4),
                "filled_shares": filled_shares,
                "remaining_shares": remaining_shares,
                "fill_status": fill_status,
                "fill_slices_json": json.dumps(fill_slices),
                "exit_ts": str(bar["ts"]),
                "exit_px": round(float(ex_px), 4),
                "exit_reason": ex_reason,
                "net_pnl_pct": round(net_pct, 4),
                "net_pnl_rmb": round(net_rmb, 2),
            }

        if trade_cut_reached:
            cut_bar = day_bars[last_avail]
            ex_px = float(cut_bar["close"])
            net_pct = calc_conditional_net_pct(
                float(fill_px),
                ex_px,
                direction,
                row_cost_cfg,
                nominal_ratio=nom_r,
                entry_slippage=False,
                exit_slippage=True,
            )
            net_rmb = (net_pct / 100.0) * (float(fill_px) * nom_r * filled_shares)
            return {
                "status": "CLOSED_TIME",
                "tp_px": round(tp_px, 4),
                "sl_px": round(sl_px, 4),
                "fill_ts": fill_ts,
                "fill_px": round(float(fill_px), 4),
                "filled_shares": filled_shares,
                "remaining_shares": remaining_shares,
                "fill_status": fill_status,
                "fill_slices_json": json.dumps(fill_slices),
                "exit_ts": str(cut_bar["ts"]),
                "exit_px": round(ex_px, 4),
                "exit_reason": f"TIME_EXIT_{horizon_hhmm}",
                "net_pnl_pct": round(net_pct, 4),
                "net_pnl_rmb": round(net_rmb, 2),
            }

        if orig_status == "PENDING_ENTRY" or filled_shares > orig_filled_shares:
            # Persist newly computed/recalculated fill price & actual TP/SL barriers!
            return {
                "status": "OPEN_FILLED",
                "tp_px": round(tp_px, 4),
                "sl_px": round(sl_px, 4),
                "fill_ts": fill_ts,
                "fill_px": round(float(fill_px), 4),
                "filled_shares": filled_shares,
                "remaining_shares": remaining_shares,
                "fill_status": fill_status,
                "fill_slices_json": json.dumps(fill_slices),
                "exit_ts": None,
                "exit_px": None,
                "exit_reason": "AWAITING_EXIT",
                "net_pnl_pct": None,
                "net_pnl_rmb": None,
            }

    return None


def reconcile_shadow_signals(
    storage: QuantStorage,
    bars_5m: pd.DataFrame,
    session: Dict[str, Any],
    cost_cfg: AccountCostConfig,
) -> Dict[str, Any]:
    """Settle unsettled shadow signals against strictly closed 5m bars."""
    unsettled = storage.list_unsettled_shadow_signals()
    if not unsettled or bars_5m is None or bars_5m.empty:
        return {"checked": len(unsettled), "updated": 0}

    df = bars_5m.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    closed_rows: List[Dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        if is_bar_closed(str(rec["trade_date"]), str(rec["hhmm"]), "5m", session):
            closed_rows.append(rec)
    if not closed_rows:
        return {"checked": len(unsettled), "updated": 0}

    closed_by_day: Dict[str, List[Dict[str, Any]]] = {}
    for rec in closed_rows:
        closed_by_day.setdefault(str(rec["trade_date"]), []).append(rec)
    latest_closed_td = str(closed_rows[-1]["trade_date"])
    nom_ratio_map = compute_daily_nominal_ratio_map(df)

    updated = 0
    for row in unsettled:
        td = str(row["trade_date"])
        day_bars = closed_by_day.get(td, [])
        upd = _reconcile_one_signal_row(row, day_bars, latest_closed_td, cost_cfg, nom_ratio_map)
        if upd is not None:
            storage.update_shadow_signal_settlement(int(row["id"]), upd)
            updated += 1
    return {"checked": len(unsettled), "updated": updated}


def evaluate_shadow_watchlist_on_bars(
    storage: QuantStorage,
    bars_5m: pd.DataFrame,
    base_params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    session: Dict[str, Any],
    daily_df: Optional[pd.DataFrame] = None,
    sector_df: Optional[pd.DataFrame] = None,
    record_recent_days: int = 3,
    persist_signals: bool = True,
    capture_mode: str = "REPLAY",
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate all frozen SHADOW_ONLY hypotheses strictly on closed 5m OHLCV bars."""
    base_shares = max(100, int(getattr(cost_cfg, "base_shares", 50000)))
    lot_shares = max(100, (int(getattr(cost_cfg, "t_shares_per_trade", 10000)) // 100) * 100)
    obs_dt = now_dt.astimezone(SHANGHAI_TZ) if now_dt is not None else datetime.now(SHANGHAI_TZ)
    cost_snapshot = dict(cost_cfg.to_dict())
    if bars_5m is None or bars_5m.empty:
        return {
            "status": "SHADOW_ONLY",
            "auto_trade_allowed": False,
            "fill_model_provenance": FILL_MODEL_PROVENANCE,
            "sim_engine_version": SIM_ENGINE_VERSION,
            "has_closed_5m_bar": False,
            "decision_ts": None,
            "triggered_count": 0,
            "strategies": [],
            "recent_signals": storage.list_shadow_signals(limit=30),
            "summary": storage.get_shadow_summary(base_shares=base_shares),
            "mc_400k_summary": SHADOW_EXPERIMENT_400K_SUMMARY,
        }

    df = bars_5m.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    closed_mask = [
        is_bar_closed(str(td), str(hm), "5m", session)
        for td, hm in zip(df["trade_date"].astype(str), df["hhmm"].astype(str))
    ]
    closed_indices = [idx for idx, ok in enumerate(closed_mask) if ok]
    if not closed_indices:
        return {
            "status": "SHADOW_ONLY",
            "auto_trade_allowed": False,
            "fill_model_provenance": FILL_MODEL_PROVENANCE,
            "sim_engine_version": SIM_ENGINE_VERSION,
            "has_closed_5m_bar": False,
            "decision_ts": None,
            "triggered_count": 0,
            "strategies": [],
            "recent_signals": storage.list_shadow_signals(limit=30),
            "summary": storage.get_shadow_summary(base_shares=base_shares),
            "mc_400k_summary": SHADOW_EXPERIMENT_400K_SUMMARY,
        }

    dec_idx = closed_indices[-1]
    dec_td = str(df["trade_date"].iloc[dec_idx])
    dec_ts = str(df["ts"].iloc[dec_idx])

    if daily_df is None:
        daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")
    daily_regime = (
        extend_regime_map_for_intraday(daily_df, df["trade_date"].astype(str).unique().tolist(), compute_daily_regime_map(daily_df))
        if daily_df is not None and not daily_df.empty
        else {}
    )
    if sector_df is None:
        sector_df = build_synced_sector_series(storage, df, "5m", gold_weight=float(base_params.gold_weight))

    if persist_signals:
        reconcile_shadow_signals(storage, df, session, cost_cfg)

    nom_ratio_map = compute_daily_nominal_ratio_map(df)
    closed_days_sorted = sorted({str(df["trade_date"].iloc[i]) for i in closed_indices})
    scan_days = set(closed_days_sorted[-max(1, int(record_recent_days)) :]) if record_recent_days > 0 else set()
    scan_closed_indices = [i for i in closed_indices if str(df["trade_date"].iloc[i]) in scan_days]

    closed_by_day: Dict[str, List[Dict[str, Any]]] = {}
    has_vol_col = "volume_hands" in df.columns
    has_src_col = "source" in df.columns
    src_by_ts: Dict[str, str] = {}
    for c_rec_idx in closed_indices:
        row_d = df.iloc[c_rec_idx]
        ts_val = str(row_d["ts"])
        src_val = str(row_d["source"]) if (has_src_col and pd.notna(row_d["source"])) else ""
        src_by_ts[ts_val] = src_val
        vh_val = float(row_d["volume_hands"]) if (has_vol_col and pd.notna(row_d["volume_hands"])) else 0.0
        closed_by_day.setdefault(str(row_d["trade_date"]), []).append(
            {
                "ts": ts_val,
                "trade_date": str(row_d["trade_date"]),
                "hhmm": str(row_d["hhmm"]),
                "open": float(row_d["open"]),
                "high": float(row_d["high"]),
                "low": float(row_d["low"]),
                "close": float(row_d["close"]),
                "volume_hands": vh_val,
            }
        )

    # Query open intervals only for current scan days without arbitrary row limits
    existing_rows = storage.list_shadow_signals(limit=5000)
    existing_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for r in existing_rows:
        existing_by_sid.setdefault(str(r["strategy_id"]), []).append(r)

    def _overlaps_existing(sid: str, td_s: str, bar_ts: str) -> bool:
        for er in existing_by_sid.get(sid, []):
            if str(er["trade_date"]) != td_s:
                continue
            st_s = str(er["signal_ts"])
            if st_s == bar_ts:
                return True
            ex_s = er.get("exit_ts")
            if er.get("status") in ("PENDING_ENTRY", "OPEN_FILLED"):
                if st_s <= bar_ts:
                    return True
            elif ex_s and st_s <= bar_ts < str(ex_s):
                return True
        return False

    strategy_cards: List[Dict[str, Any]] = []
    tick_sz = max(1e-4, float(cost_cfg.tick_size))
    obs_iso = obs_dt.isoformat(timespec="seconds")

    for hyp in SHADOW_HYPOTHESES:
        p_hyp = _build_params_for_hypothesis(base_params, hyp)
        ctx_h = precompute_intraday_context(df, p_hyp, cost_cfg, sector_df=sector_df, daily_regime_map=daily_regime)
        if ctx_h is None:
            continue

        if persist_signals and scan_closed_indices:
            for c_idx in scan_closed_indices:
                bar_td = ctx_h.trade_date[c_idx]
                bar_hm = ctx_h.hhmm[c_idx]
                bar_ts = ctx_h.ts[c_idx]
                if _overlaps_existing(hyp.strategy_id, bar_td, bar_ts):
                    continue
                trig_c, reason_c = check_shadow_trigger_at_index(ctx_h, hyp, c_idx)
                if not trig_c:
                    continue
                lvl_c = compute_shadow_order_levels(ctx_h, hyp, c_idx, cost_cfg, nominal_ratio=nom_ratio_map.get(bar_td, 1.0))
                if not lvl_c["cost_valid"]:
                    continue
                data_src = src_by_ts.get(bar_ts, "")
                obs_mode = _classify_observation_mode(
                    bar_td,
                    bar_hm,
                    is_latest_closed_bar=(c_idx == dec_idx),
                    capture_mode=capture_mode,
                    obs_dt=obs_dt,
                    data_source=data_src,
                )
                inserted_row = storage.upsert_shadow_signal(
                    {
                        "strategy_id": hyp.strategy_id,
                        "event_rule": hyp.event_rule,
                        "direction": hyp.direction,
                        "trade_date": bar_td,
                        "signal_ts": bar_ts,
                        "signal_hhmm": bar_hm,
                        "entry_mode": hyp.entry_mode,
                        "barrier_mode": hyp.barrier_mode,
                        "signal_close_px": lvl_c["close_px"],
                        "limit_entry_px": lvl_c["limit_entry_px"],
                        "tp_px": lvl_c["tp_px"],
                        "sl_px": lvl_c["sl_px"],
                        "entry_ttl_bars": hyp.entry_ttl_bars,
                        "horizon_end_hhmm": hyp.horizon_end_hhmm,
                        "max_hold_bars": hyp.max_hold_bars,
                        "tp_eff_pct": lvl_c["tp_eff_pct"],
                        "sl_eff_pct": lvl_c["sl_eff_pct"],
                        "trigger_reason": reason_c,
                        "status": "PENDING_ENTRY",
                        "shares": lot_shares,
                        "ordered_shares": lot_shares,
                        "filled_shares": 0,
                        "remaining_shares": lot_shares,
                        "fill_status": "PENDING",
                        "fill_slices": [],
                        "cost_snapshot": cost_snapshot,
                        "nominal_ratio": lvl_c["nominal_ratio"],
                        "sim_engine_version": SIM_ENGINE_VERSION,
                        "observation_mode": obs_mode,
                        "observed_at": obs_iso,
                        "bar_close_ts": bar_ts,
                        "data_source": data_src,
                        "fill_realism": "CONSERVATIVE_PENETRATION_VOL_CAPPED",
                        "fee_mode": str(getattr(cost_cfg, "fees_mode", "ZERO_COMM_STATUTORY_TAX")),
                    }
                )
                if inserted_row.get("status") in ("PENDING_ENTRY", "OPEN_FILLED"):
                    upd_now = _reconcile_one_signal_row(
                        inserted_row,
                        closed_by_day.get(bar_td, []),
                        dec_td,
                        cost_cfg,
                        nom_ratio_map,
                    )
                    if upd_now is not None:
                        storage.update_shadow_signal_settlement(int(inserted_row["id"]), upd_now)
                        inserted_row.update(upd_now)
                existing_by_sid.setdefault(hyp.strategy_id, []).append(inserted_row)

        trig_now, reason_now = check_shadow_trigger_at_index(ctx_h, hyp, dec_idx)
        lvl_now = compute_shadow_order_levels(ctx_h, hyp, dec_idx, cost_cfg, nominal_ratio=nom_ratio_map.get(dec_td, 1.0))
        strategy_cards.append(
            {
                "strategy_id": hyp.strategy_id,
                "source_experiment": hyp.source_experiment,
                "trial_id": hyp.trial_id,
                "display_name": hyp.display_name,
                "direction": hyp.direction,
                "event_rule": hyp.event_rule,
                "entry_mode": hyp.entry_mode,
                "barrier_mode": hyp.barrier_mode,
                "window": f"{hyp.window_start}~{hyp.window_end}",
                "horizon_end_hhmm": hyp.horizon_end_hhmm,
                "entry_ttl_bars": hyp.entry_ttl_bars,
                "status": "SHADOW_ONLY",
                "auto_trade_allowed": False,
                "shadow_tier": hyp.shadow_tier,
                "shadow_tier_label": hyp.shadow_tier_label,
                "display_rank": hyp.display_rank,
                "triggered_on_closed_bar": bool(trig_now and lvl_now["cost_valid"]),
                "trigger_reason": reason_now,
                "decision_ts": dec_ts,
                "reference_levels": {
                    "close_px": lvl_now["close_px"],
                    "limit_entry_px": lvl_now["limit_entry_px"],
                    "tp_px": lvl_now["tp_px"],
                    "sl_px": lvl_now["sl_px"],
                    "tp_eff_pct": lvl_now["tp_eff_pct"],
                    "sl_eff_pct": lvl_now["sl_eff_pct"],
                    "limit_entry_tick_valid": is_valid_tick_price(lvl_now["limit_entry_px"], tick_sz)
                    if lvl_now["nominal_ratio"] == 1.0
                    else True,
                },
                "unblinded_regime_warning": hyp.unblinded_regime_warning,
                "research_summary": hyp.research_summary,
            }
        )

    return {
        "status": "SHADOW_ONLY",
        "auto_trade_allowed": False,
        "fill_model_provenance": FILL_MODEL_PROVENANCE,
        "sim_engine_version": SIM_ENGINE_VERSION,
        "has_closed_5m_bar": True,
        "decision_ts": dec_ts,
        "is_post_20261217_forward": dec_td > FORWARD_VALIDATION_CUTOFF_DATE,
        "triggered_count": sum(1 for c in strategy_cards if c["triggered_on_closed_bar"]),
        "strategies": strategy_cards,
        "recent_signals": storage.list_shadow_signals(limit=30),
        "summary": storage.get_shadow_summary(base_shares=base_shares),
        "mc_400k_summary": SHADOW_EXPERIMENT_400K_SUMMARY,
    }


def build_shadow_strategies_router(storage: QuantStorage) -> APIRouter:
    """FastAPI endpoints for inspecting SHADOW_ONLY strategies and settling forward triggers."""
    router = APIRouter(prefix="/api/shadow", tags=["shadow-strategies"])

    @router.get("/strategies")
    async def get_shadow_strategies(forward_only: bool = Query(default=False)) -> Dict[str, Any]:
        cfg = storage.get_active_config()
        cost_cfg = AccountCostConfig.from_dict(cfg["account"])
        summary = storage.get_shadow_summary(forward_only=forward_only, base_shares=cost_cfg.base_shares)
        per_sid = summary.get("per_strategy") or {}
        items = []
        for h in SHADOW_HYPOTHESES:
            items.append(
                {
                    "strategy_id": h.strategy_id,
                    "source_experiment": h.source_experiment,
                    "trial_id": h.trial_id,
                    "display_name": h.display_name,
                    "direction": h.direction,
                    "event_rule": h.event_rule,
                    "entry_mode": h.entry_mode,
                    "barrier_mode": h.barrier_mode,
                    "target_param": h.target_param,
                    "stop_param": h.stop_param,
                    "offset_param": h.offset_param,
                    "entry_ttl_bars": h.entry_ttl_bars,
                    "horizon_end_hhmm": h.horizon_end_hhmm,
                    "window": f"{h.window_start}~{h.window_end}",
                    "th1": h.th1,
                    "th2": h.th2,
                    "th3": h.th3,
                    "ctx_params": {
                        "win_bars": h.win_bars,
                        "vwap_weight": h.vwap_weight,
                        "vol_break": h.vol_break,
                        "sector_weight": h.sector_weight,
                    },
                    "status": h.status,
                    "auto_trade_allowed": h.auto_trade_allowed,
                    "shadow_tier": h.shadow_tier,
                    "shadow_tier_label": h.shadow_tier_label,
                    "display_rank": h.display_rank,
                    "unblinded_regime_warning": h.unblinded_regime_warning,
                    "research_summary": h.research_summary,
                    "live_shadow_stats": per_sid.get(h.strategy_id),
                }
            )
        return {
            "status": "SHADOW_ONLY",
            "auto_trade_allowed": False,
            "forward_cutoff_date": FORWARD_VALIDATION_CUTOFF_DATE,
            "mc_400k_summary": SHADOW_EXPERIMENT_400K_SUMMARY,
            "summary": summary,
            "strategies": items,
        }

    @router.get("/signals")
    async def get_shadow_signals(
        strategy_id: Optional[str] = Query(default=None),
        status: Optional[str] = Query(default=None),
        forward_only: bool = Query(default=False),
        observation_mode: Optional[str] = Query(default=None),
        recent_days: Optional[int] = Query(default=None, ge=1, le=60),
        limit: int = Query(default=200, ge=1, le=5000),
    ) -> Dict[str, Any]:
        cfg = storage.get_active_config()
        cost_cfg = AccountCostConfig.from_dict(cfg["account"])
        rows = storage.list_shadow_signals(
            strategy_id=strategy_id,
            status=status,
            forward_only=forward_only,
            observation_mode=observation_mode,
            recent_days=recent_days,
            limit=limit,
        )
        return {
            "status": "SHADOW_ONLY",
            "auto_trade_allowed": False,
            "fill_model_provenance": FILL_MODEL_PROVENANCE,
            "sim_engine_version": SIM_ENGINE_VERSION,
            "forward_cutoff_date": FORWARD_VALIDATION_CUTOFF_DATE,
            "summary": storage.get_shadow_summary(forward_only=forward_only, observation_mode=observation_mode, base_shares=cost_cfg.base_shares),
            "signals": rows,
        }

    @router.post("/reconcile")
    async def post_shadow_reconcile(req: ShadowReconcileRequest) -> Dict[str, Any]:
        cfg = storage.get_active_config()
        strat = T0StrategyParams.from_dict(cfg["strategy"])
        cost_cfg = AccountCostConfig.from_dict(cfg["account"])
        bars_5m = storage.load_bars(req.asset_secid, "5m", limit_days=max(int(req.lookback_days), 15))
        daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")
        session = get_market_session_info(
            observe_end_hhmm=strat.observe_end_hhmm,
            no_new_entry_hhmm=strat.no_new_entry_hhmm,
            flatten_hhmm=strat.flatten_hhmm,
        )
        eval_res = evaluate_shadow_watchlist_on_bars(
            storage,
            bars_5m,
            strat,
            cost_cfg,
            session=session,
            daily_df=daily_df,
            record_recent_days=int(req.lookback_days),
            persist_signals=True,
            capture_mode="REPLAY",
        )
        return {
            "status": "SHADOW_ONLY",
            "auto_trade_allowed": False,
            "fill_model_provenance": FILL_MODEL_PROVENANCE,
            "sim_engine_version": SIM_ENGINE_VERSION,
            "reconciled_snapshot": eval_res,
        }

    return router
