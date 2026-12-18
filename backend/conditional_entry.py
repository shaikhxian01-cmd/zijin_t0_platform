"""V1.2 Two-Stage Conditional Entry, Fill Probability & Account-Path Engine (SHADOW_ONLY).

Architecture:
    Candidate Entry Price (4 fixed modes: MARKET_REF / VWAP_LIMIT / LOCAL_EXTREME_LIMIT / OFFSET_LIMIT)
        -> Stage 1: Fill Probability P(Fill) over entry_ttl_bars
        -> Stage 2: Conditional Post-Fill Outcomes P(TP_FIRST, SL_FIRST, AMBIGUOUS, NEITHER | Fill)
        -> Expected Value: EV = P(Fill) * EV_filled
        -> Sequential Non-Overlapping Position-Constrained Path Backtester

Includes nominal unadjusted historical price reconstruction (`amount / volume_hands`)
for historical A-share 0.01 tick parity vs QFQ scale, conservative penetration fill proxy,
and strict UNBLINDED_HOLDOUT_START isolation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from scipy.optimize import minimize

from backend.collectors import get_market_session_info, is_bar_closed
from backend.config import AccountCostConfig, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.execution_sim import is_valid_tick_price, quantize_order_price
from backend.storage import QuantStorage
from backend.t0_simulator import calc_leg_fee_rmb
from backend.target_probability import (
    DIRECTION_LONG_T,
    DIRECTION_REVERSE_T,
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    InvalidCostConfigurationError,
    OUTCOME_NAMES,
    _HORIZON_PATTERN,
    _apply_calibration,
    _disambiguate_same_bar_1m,
    _fit_calibration,
    _fit_neither_payoff_model,
    _fit_ovr_logistic,
    _hhmm_minutes,
    _index_sub_1m_bars,
    _load_sector_context,
    _multiclass_log_loss,
    _predict_logits,
    _predict_neither_payoff,
    _validate_horizon_boundary,
    build_feature_frame,
    normalize_direction,
)

logger = logging.getLogger(__name__)

V12_VERSION = "conditional_entry_v1_2"
ENTRY_MODES: Tuple[str, ...] = (
    "MARKET_REF",
    "VWAP_LIMIT",
    "LOCAL_EXTREME_LIMIT",
    "OFFSET_LIMIT",
)
FILL_REALISMS: Tuple[str, ...] = ("LIMIT_TOUCH", "CONSERVATIVE_PENETRATION")

V12_FEATURE_NAMES: Tuple[str, ...] = BASE_FEATURE_NAMES + (
    "passive_discount_pct",
    "passive_discount_atr",
    "is_passive_limit",
    "local_range_pos",
)


class ConditionalEntryEvaluateRequest(BaseModel):
    asset_secid: str = Field(default=TARGET_ASSET.secid)
    direction: Literal["LONG_T", "REVERSE_T"] = Field(default=DIRECTION_REVERSE_T)
    timeframe: Literal["5m"] = Field(default="5m")
    target_net_pct: float = Field(default=0.5, gt=0.02, le=3.0)
    stop_loss_pct: float = Field(default=0.5, gt=0.02, le=3.0)
    offset_pct: float = Field(default=0.25, gt=0.02, le=1.5)
    entry_ttl_bars: int = Field(default=2, ge=1, le=6)
    horizon_end_hhmm: str = Field(default="14:50", pattern=_HORIZON_PATTERN)
    fill_realism: Literal["LIMIT_TOUCH", "CONSERVATIVE_PENETRATION"] = Field(default="CONSERVATIVE_PENETRATION")
    lookback_days: int = Field(default=0, ge=0, le=3000)
    isolate_unblinded_holdout: bool = Field(default=True)


def compute_daily_nominal_ratio_map(bars: pd.DataFrame) -> Dict[str, float]:
    """Reconstruct unadjusted-to-QFQ price ratio per trading day via median(amount / (volume * 100) / close).

    Falls back to 1.0 when `amount` or `volume_hands` are unavailable (e.g., synthetic bars).
    """
    if bars is None or bars.empty:
        return {}
    if "amount" not in bars.columns or "volume_hands" not in bars.columns:
        return {str(td): 1.0 for td in bars["trade_date"].astype(str).unique()}

    out: Dict[str, float] = {}
    closes = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=np.float64)
    vols = pd.to_numeric(bars["volume_hands"], errors="coerce").to_numpy(dtype=np.float64)
    amts = pd.to_numeric(bars["amount"], errors="coerce").to_numpy(dtype=np.float64)
    tds = bars["trade_date"].astype(str).to_numpy()

    valid = np.isfinite(closes) & (closes > 0) & np.isfinite(vols) & (vols > 0) & np.isfinite(amts) & (amts > 0)
    nom_px = np.full_like(closes, np.nan)
    np.divide(amts, vols * 100.0, out=nom_px, where=valid)
    ratios = np.full_like(closes, np.nan)
    np.divide(nom_px, closes, out=ratios, where=valid)

    for td in np.unique(tds):
        m = (tds == td) & np.isfinite(ratios)
        if np.any(m):
            med = float(np.median(ratios[m]))
            # Sanity clamp protects against single corrupted bar amount fields
            out[str(td)] = float(np.clip(med, 0.80, 2.20)) if math.isfinite(med) else 1.0
        else:
            out[str(td)] = 1.0
    return out


def compute_leg_cost_rate_nominal(
    qfq_price: float,
    is_sell: bool,
    cost_cfg: AccountCostConfig,
    nominal_ratio: float = 1.0,
    apply_slippage: bool = True,
) -> float:
    """Single-leg A-share friction rate using nominal historical share price for tick slippage."""
    px = float(qfq_price)
    if not math.isfinite(px) or px <= 0.0:
        return 0.0
    nom_px = px * max(0.5, float(nominal_ratio))
    slip_rate = ((float(cost_cfg.slippage_ticks) * float(cost_cfg.tick_size)) / nom_px) if apply_slippage else 0.0
    if str(getattr(cost_cfg, "fees_mode", "ZERO_COMM_STATUTORY_TAX")) == "IGNORE_ALL":
        return slip_rate
    shares = max(100.0, float(cost_cfg.t_shares_per_trade))
    notional = nom_px * shares
    fee_rmb = calc_leg_fee_rmb(notional, is_sell=is_sell, cfg=cost_cfg)
    return (fee_rmb / notional) + slip_rate


def calc_conditional_net_pct(
    entry_qfq: float,
    exit_qfq: float,
    direction: str,
    cost_cfg: AccountCostConfig,
    nominal_ratio: float = 1.0,
    entry_slippage: bool = True,
    exit_slippage: bool = True,
) -> float:
    """Exact two-leg net return (%) normalized by entry notional with nominal-scale slippage & taxes."""
    d = normalize_direction(direction)
    e = float(entry_qfq)
    x = float(exit_qfq)
    if e <= 0.0 or x <= 0.0:
        return 0.0
    if d == DIRECTION_LONG_T:
        c_in = compute_leg_cost_rate_nominal(e, is_sell=False, cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=entry_slippage) * e
        c_out = compute_leg_cost_rate_nominal(x, is_sell=True, cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=exit_slippage) * x
        gross = x - e
    else:
        c_in = compute_leg_cost_rate_nominal(e, is_sell=True, cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=entry_slippage) * e
        c_out = compute_leg_cost_rate_nominal(x, is_sell=False, cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=exit_slippage) * x
        gross = e - x
    return ((gross - c_in - c_out) / e) * 100.0


def _quantize_in_qfq_space(raw_qfq: float, side: str, tick_size: float, nominal_ratio: float, mode: str) -> float:
    """Quantize a QFQ price so its nominal unadjusted equivalent aligns to an exact `tick_size` step."""
    ratio = max(0.5, float(nominal_ratio))
    nom_q = quantize_order_price(float(raw_qfq) * ratio, side=side, tick_size=tick_size, mode=mode)
    return nom_q / ratio


def _compute_exit_barriers_for_entry(
    entry_qfq: float,
    target_net_pct: float,
    stop_loss_pct: float,
    direction: str,
    cost_cfg: AccountCostConfig,
    nominal_ratio: float = 1.0,
    is_passive_entry: bool = True,
) -> Dict[str, float]:
    """Compute validated tick-aligned TP & SL prices for a filled entry at `entry_qfq`."""
    d = normalize_direction(direction)
    e = float(entry_qfq)
    tick = max(1e-4, float(cost_cfg.tick_size))
    # Passive limit fill incurs 0 entry tick slip; exit assumes limit TP (0 or slip) + market/stop slip
    rt_rate = compute_leg_cost_rate_nominal(
        e, is_sell=(d == DIRECTION_REVERSE_T), cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=(not is_passive_entry)
    ) + compute_leg_cost_rate_nominal(
        e, is_sell=(d == DIRECTION_LONG_T), cost_cfg=cost_cfg, nominal_ratio=nominal_ratio, apply_slippage=True
    )
    if (float(stop_loss_pct) / 100.0) <= rt_rate + 1e-9:
        raise InvalidCostConfigurationError(
            f"INVALID_COST_CONFIGURATION: 止损幅度 ({stop_loss_pct:.3f}%) <= 双边名义成本 ({rt_rate*100.0:.3f}%)"
        )

    eff_tick_qfq = tick / max(0.5, float(nominal_ratio))
    if d == DIRECTION_LONG_T:
        raw_tp = e * (1.0 + target_net_pct / 100.0 + rt_rate)
        raw_sl = e * (1.0 - stop_loss_pct / 100.0 + rt_rate)
        tp_px = _quantize_in_qfq_space(raw_tp, side="SELL", tick_size=tick, nominal_ratio=nominal_ratio, mode="limit")
        sl_px = _quantize_in_qfq_space(raw_sl, side="SELL", tick_size=tick, nominal_ratio=nominal_ratio, mode="adverse_fill")
        if tp_px <= e + 0.25 * eff_tick_qfq or sl_px >= e - 0.25 * eff_tick_qfq:
            raise InvalidCostConfigurationError("INVALID_COST_CONFIGURATION: 取整后止盈/止损价失真")
    else:
        raw_tp = e * (1.0 - target_net_pct / 100.0 - rt_rate)
        raw_sl = e * (1.0 + stop_loss_pct / 100.0 - rt_rate)
        tp_px = _quantize_in_qfq_space(raw_tp, side="BUY", tick_size=tick, nominal_ratio=nominal_ratio, mode="limit")
        sl_px = _quantize_in_qfq_space(raw_sl, side="BUY", tick_size=tick, nominal_ratio=nominal_ratio, mode="adverse_fill")
        if tp_px >= e - 0.25 * eff_tick_qfq or sl_px <= e + 0.25 * eff_tick_qfq or tp_px <= eff_tick_qfq:
            raise InvalidCostConfigurationError("INVALID_COST_CONFIGURATION: 取整后反 T 止盈/止损价失真")

    return {"tp_px": tp_px, "sl_px": sl_px, "rt_cost_pct": rt_rate * 100.0, "eff_tick_qfq": eff_tick_qfq}


def _queue_trial_passed(decision_ts: str, entry_mode: str, bar_idx: int, prob: float) -> bool:
    """Deterministic seeded Bernoulli draw (explicitly non-L2 OHLCV queue proxy) when bar barely touches limit."""
    token = f"{decision_ts}|{entry_mode}|{bar_idx}".encode("utf-8")
    u = int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "big") / float(2**64)
    return u < float(prob)


def _compute_candidate_limit_price(
    entry_mode: str,
    direction: str,
    close_t: float,
    vwap_t: float,
    roll_low_12: float,
    roll_high_12: float,
    offset_pct: float,
    tick_size: float,
    nominal_ratio: float,
) -> float:
    """Compute strictly point-in-time resting limit price at bar `t` close for candidate mode."""
    d = normalize_direction(direction)
    side = "BUY" if d == DIRECTION_LONG_T else "SELL"
    if entry_mode == "MARKET_REF":
        return _quantize_in_qfq_space(close_t, side=side, tick_size=tick_size, nominal_ratio=nominal_ratio, mode="adverse_fill")
    if entry_mode == "VWAP_LIMIT":
        raw = min(close_t, vwap_t) if d == DIRECTION_LONG_T else max(close_t, vwap_t)
        return _quantize_in_qfq_space(raw, side=side, tick_size=tick_size, nominal_ratio=nominal_ratio, mode="limit")
    if entry_mode == "LOCAL_EXTREME_LIMIT":
        raw = roll_low_12 if d == DIRECTION_LONG_T else roll_high_12
        return _quantize_in_qfq_space(raw, side=side, tick_size=tick_size, nominal_ratio=nominal_ratio, mode="limit")
    if entry_mode == "OFFSET_LIMIT":
        raw = close_t * (1.0 - float(offset_pct) / 100.0) if d == DIRECTION_LONG_T else close_t * (1.0 + float(offset_pct) / 100.0)
        return _quantize_in_qfq_space(raw, side=side, tick_size=tick_size, nominal_ratio=nominal_ratio, mode="limit")
    raise ValueError(f"不支持的候选入场模式: {entry_mode!r}")


def _simulate_single_candidate_path(
    *,
    decision_li: int,
    cut_pos: int,
    entry_mode: str,
    limit_px: float,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    hms: np.ndarray,
    decision_ts: str,
    direction: str,
    target_net_pct: float,
    stop_loss_pct: float,
    entry_ttl_bars: int,
    fill_realism: str,
    cost_cfg: AccountCostConfig,
    nominal_ratio: float,
    day_1m: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Optional[Dict[str, Any]]:
    """Simulate a single candidate entry from submission (`decision_li`) through exit or cutoff."""
    d = normalize_direction(direction)
    eff_tick = max(1e-4, float(cost_cfg.tick_size)) / max(0.5, float(nominal_ratio))
    q_fill = float(getattr(cost_cfg, "queue_base_fill", 0.58))
    pen_req = eff_tick if fill_realism == "CONSERVATIVE_PENETRATION" else 0.0

    filled = False
    fill_bar = -1
    fill_px = 0.0
    is_passive = entry_mode != "MARKET_REF"

    if entry_mode == "MARKET_REF":
        f_idx = decision_li + 1
        if f_idx >= cut_pos:
            return None
        op = float(opens[f_idx])
        slip_amt = float(cost_cfg.slippage_ticks) * eff_tick
        fill_px = (op + slip_amt) if d == DIRECTION_LONG_T else max(eff_tick, op - slip_amt)
        fill_bar = f_idx
        filled = True
    else:
        max_wait = min(cut_pos - 1, decision_li + int(entry_ttl_bars))
        for k in range(decision_li + 1, max_wait + 1):
            op_k = float(opens[k])
            hi_k = float(highs[k])
            lo_k = float(lows[k])
            if d == DIRECTION_LONG_T:
                if op_k <= limit_px:
                    fill_px = op_k
                    fill_bar = k
                    filled = True
                    break
                if lo_k <= limit_px - pen_req:
                    fill_px = limit_px
                    fill_bar = k
                    filled = True
                    break
                if fill_realism == "CONSERVATIVE_PENETRATION" and lo_k <= limit_px and _queue_trial_passed(decision_ts, entry_mode, k, q_fill):
                    fill_px = limit_px
                    fill_bar = k
                    filled = True
                    break
            else:
                if op_k >= limit_px:
                    fill_px = op_k
                    fill_bar = k
                    filled = True
                    break
                if hi_k >= limit_px + pen_req:
                    fill_px = limit_px
                    fill_bar = k
                    filled = True
                    break
                if fill_realism == "CONSERVATIVE_PENETRATION" and hi_k >= limit_px and _queue_trial_passed(decision_ts, entry_mode, k, q_fill):
                    fill_px = limit_px
                    fill_bar = k
                    filled = True
                    break

    if not filled:
        return {
            "filled": False,
            "fill_bar": -1,
            "exit_bar": min(cut_pos, decision_li + int(entry_ttl_bars)),
            "fill_px": None,
            "tp_px": None,
            "sl_px": None,
            "exit_px": None,
            "outcome": "UNFILLED",
            "realized_net_pct": 0.0,
            "disambiguated_by_1m": False,
        }

    barriers = _compute_exit_barriers_for_entry(
        fill_px, target_net_pct, stop_loss_pct, d, cost_cfg, nominal_ratio=nominal_ratio, is_passive_entry=is_passive
    )
    tp_px = barriers["tp_px"]
    sl_px = barriers["sl_px"]
    term_px = float(closes[cut_pos])

    # Check post-fill bars conservatively:
    # - On the fill bar itself (`f`): only adverse SL can trigger on OHLC (no phantom same-bar dip->TP unless passive doesn't chase);
    # - Starting `f+1` for passive fills (or `f` for open MARKET_REF): full first-touch race!
    start_tp_bar = fill_bar if entry_mode == "MARKET_REF" else min(cut_pos, fill_bar + 1)

    if entry_mode != "MARKET_REF":
        # Check same-fill-bar adverse stop breach on `fill_bar`
        sl_on_fill = (lows[fill_bar] <= sl_px) if d == DIRECTION_LONG_T else (highs[fill_bar] >= sl_px)
        if sl_on_fill:
            return {
                "filled": True,
                "fill_bar": fill_bar,
                "exit_bar": fill_bar,
                "fill_px": fill_px,
                "tp_px": tp_px,
                "sl_px": sl_px,
                "exit_px": sl_px,
                "outcome": "SL_FIRST",
                "realized_net_pct": calc_conditional_net_pct(
                    fill_px, sl_px, d, cost_cfg, nominal_ratio=nominal_ratio, entry_slippage=False, exit_slippage=True
                ),
                "disambiguated_by_1m": False,
            }

    if start_tp_bar > cut_pos:
        return {
            "filled": True,
            "fill_bar": fill_bar,
            "exit_bar": cut_pos,
            "fill_px": fill_px,
            "tp_px": tp_px,
            "sl_px": sl_px,
            "exit_px": term_px,
            "outcome": "NEITHER",
            "realized_net_pct": calc_conditional_net_pct(
                fill_px, term_px, d, cost_cfg, nominal_ratio=nominal_ratio, entry_slippage=(not is_passive), exit_slippage=True
            ),
            "disambiguated_by_1m": False,
        }

    fut_hi = highs[start_tp_bar : cut_pos + 1]
    fut_lo = lows[start_tp_bar : cut_pos + 1]
    fut_op = opens[start_tp_bar : cut_pos + 1]

    if d == DIRECTION_LONG_T:
        tp_mask = fut_hi >= (tp_px + pen_req)
        sl_mask = fut_lo <= sl_px
    else:
        tp_mask = fut_lo <= (tp_px - pen_req)
        sl_mask = fut_hi >= sl_px

    has_tp = bool(np.any(tp_mask))
    has_sl = bool(np.any(sl_mask))
    disamb_1m = False

    if has_tp and not has_sl:
        t_idx = int(np.argmax(tp_mask))
        exit_bar = start_tp_bar + t_idx
        outcome = "TP_FIRST"
        exit_px = tp_px
        exit_slip = False
    elif has_sl and not has_tp:
        s_idx = int(np.argmax(sl_mask))
        exit_bar = start_tp_bar + s_idx
        outcome = "SL_FIRST"
        exit_px = min(float(fut_op[s_idx]), sl_px) if d == DIRECTION_LONG_T else max(float(fut_op[s_idx]), sl_px)
        exit_slip = True
    elif has_tp and has_sl:
        t_idx = int(np.argmax(tp_mask))
        s_idx = int(np.argmax(sl_mask))
        if t_idx < s_idx:
            exit_bar = start_tp_bar + t_idx
            outcome = "TP_FIRST"
            exit_px = tp_px
            exit_slip = False
        elif s_idx < t_idx:
            exit_bar = start_tp_bar + s_idx
            outcome = "SL_FIRST"
            exit_px = min(float(fut_op[s_idx]), sl_px) if d == DIRECTION_LONG_T else max(float(fut_op[s_idx]), sl_px)
            exit_slip = True
        else:
            exit_bar = start_tp_bar + t_idx
            resolved = _disambiguate_same_bar_1m(day_1m, str(hms[exit_bar]), tp_px, sl_px, d)
            if resolved == "TP_FIRST":
                outcome = "TP_FIRST"
                exit_px = tp_px
                exit_slip = False
                disamb_1m = True
            elif resolved == "SL_FIRST":
                outcome = "SL_FIRST"
                exit_px = sl_px
                exit_slip = True
                disamb_1m = True
            else:
                outcome = "AMBIGUOUS"
                exit_px = sl_px
                exit_slip = True
    else:
        exit_bar = cut_pos
        outcome = "NEITHER"
        exit_px = term_px
        exit_slip = True

    net_pct = calc_conditional_net_pct(
        fill_px,
        exit_px,
        d,
        cost_cfg,
        nominal_ratio=nominal_ratio,
        entry_slippage=(not is_passive),
        exit_slippage=exit_slip,
    )
    return {
        "filled": True,
        "fill_bar": fill_bar,
        "exit_bar": exit_bar,
        "fill_px": fill_px,
        "tp_px": tp_px,
        "sl_px": sl_px,
        "exit_px": exit_px,
        "outcome": outcome,
        "realized_net_pct": net_pct,
        "disambiguated_by_1m": disamb_1m,
    }


def build_conditional_candidate_dataset(
    target_bars: pd.DataFrame,
    base_features: pd.DataFrame,
    *,
    direction: str,
    target_net_pct: float,
    stop_loss_pct: float,
    offset_pct: float = 0.25,
    entry_ttl_bars: int = 2,
    horizon_end_hhmm: str = "14:50",
    fill_realism: str = "CONSERVATIVE_PENETRATION",
    cost_cfg: Optional[AccountCostConfig] = None,
    bars_1m: Optional[pd.DataFrame] = None,
    entry_modes: Sequence[str] = ENTRY_MODES,
    min_decision_hhmm: str = "09:45",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build unified candidate-entry dataset across specified entry modes for Two-Stage V1.2 modeling."""
    d = normalize_direction(direction)
    cfg = cost_cfg or AccountCostConfig()
    df = target_bars.copy().sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    if len(df) != len(base_features):
        raise ValueError("特征矩阵与分钟线行数不一致")

    nom_ratios = compute_daily_nominal_ratio_map(df)
    latest_td = str(df["trade_date"].iloc[-1])
    latest_px = float(pd.to_numeric(df["close"], errors="coerce").iloc[-1])
    _ = _compute_exit_barriers_for_entry(
        latest_px, target_net_pct, stop_loss_pct, d, cfg, nominal_ratio=nom_ratios.get(latest_td, 1.0), is_passive_entry=True
    )

    feat_np = base_features.to_numpy(dtype=np.float64)
    feat_finite = np.all(np.isfinite(feat_np), axis=1)
    vol_col_idx = BASE_FEATURE_NAMES.index("volatility_12_pct")
    map_1m = _index_sub_1m_bars(bars_1m)
    use_1m = False
    if map_1m and len(df) > 1:
        same_day = df[df["trade_date"] == df["trade_date"].iloc[0]]
        if len(same_day) >= 2 and (_hhmm_minutes(str(same_day["hhmm"].iloc[1])) - _hhmm_minutes(str(same_day["hhmm"].iloc[0]))) >= 5:
            use_1m = True

    records: List[Dict[str, Any]] = []
    excluded_cost = 0
    ambiguous_cnt = 0
    disamb_1m_cnt = 0
    has_1m_days = len(map_1m)

    # Precompute point-in-time cumulative TP-VWAP & rolling 12-bar local high/low strictly within each day
    for td, day in df.groupby("trade_date", sort=True):
        td_str = str(td)
        hms = day["hhmm"].astype(str).to_numpy()
        valid_cut = np.where(hms <= horizon_end_hhmm)[0]
        if len(valid_cut) == 0 or hms[valid_cut[-1]] < horizon_end_hhmm:
            continue
        cut_pos = int(valid_cut[-1])
        nom_ratio = nom_ratios.get(td_str, 1.0)

        orig_idx = day.index.to_numpy()
        opens = pd.to_numeric(day["open"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        highs = pd.to_numeric(day["high"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        lows = pd.to_numeric(day["low"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        closes = pd.to_numeric(day["close"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        vols = np.clip(pd.to_numeric(day["volume_hands"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[: cut_pos + 1], 0.0, None)
        ts_arr = day["ts"].astype(str).to_numpy()[: cut_pos + 1]
        hms_c = hms[: cut_pos + 1]

        tps = (highs + lows + closes) / 3.0
        cum_v = np.cumsum(vols)
        cum_pv = np.cumsum(tps * vols)
        vwaps = np.where(cum_v > 0.0, cum_pv / np.where(cum_v > 0.0, cum_v, 1.0), closes)

        day_open = float(opens[0]) if opens[0] > 0 else float(closes[0])
        day_ret_pct = ((float(closes[-1]) / day_open) - 1.0) * 100.0 if day_open > 0 else 0.0
        day_1m = map_1m.get(td_str) if use_1m else None

        for li in range(cut_pos - 1):
            hm = hms_c[li]
            if hm < min_decision_hhmm or hm >= horizon_end_hhmm:
                continue
            src_idx = int(orig_idx[li])
            if not feat_finite[src_idx]:
                continue
            c_t = float(closes[li])
            vwap_t = float(vwaps[li])
            lo_win = lows[max(0, li - 11) : li + 1]
            hi_win = highs[max(0, li - 11) : li + 1]
            roll_lo = float(np.min(lo_win))
            roll_hi = float(np.max(hi_win))
            rng_12 = max(1e-4, roll_hi - roll_lo)
            vol_12 = max(0.05, float(feat_np[src_idx, vol_col_idx]))

            for mode in entry_modes:
                limit_px = _compute_candidate_limit_price(
                    mode, d, c_t, vwap_t, roll_lo, roll_hi, offset_pct, cfg.tick_size, nom_ratio
                )
                try:
                    sim = _simulate_single_candidate_path(
                        decision_li=li,
                        cut_pos=cut_pos,
                        entry_mode=mode,
                        limit_px=limit_px,
                        opens=opens,
                        highs=highs,
                        lows=lows,
                        closes=closes,
                        hms=hms_c,
                        decision_ts=str(ts_arr[li]),
                        direction=d,
                        target_net_pct=target_net_pct,
                        stop_loss_pct=stop_loss_pct,
                        entry_ttl_bars=entry_ttl_bars,
                        fill_realism=fill_realism,
                        cost_cfg=cfg,
                        nominal_ratio=nom_ratio,
                        day_1m=day_1m,
                    )
                except InvalidCostConfigurationError:
                    excluded_cost += 1
                    continue
                if sim is None:
                    continue

                if sim["outcome"] == "AMBIGUOUS":
                    ambiguous_cnt += 1
                if sim.get("disambiguated_by_1m"):
                    disamb_1m_cnt += 1

                if d == DIRECTION_LONG_T:
                    p_disc = ((c_t - limit_px) / c_t) * 100.0
                    rng_pos = (limit_px - roll_lo) / rng_12
                else:
                    p_disc = ((limit_px - c_t) / c_t) * 100.0
                    rng_pos = (roll_hi - limit_px) / rng_12

                x_v12 = np.concatenate(
                    [
                        feat_np[src_idx],
                        np.asarray(
                            [
                                p_disc,
                                p_disc / vol_12,
                                0.0 if mode == "MARKET_REF" else 1.0,
                                float(np.clip(rng_pos, -1.0, 2.0)),
                            ],
                            dtype=np.float64,
                        ),
                    ]
                )

                records.append(
                    {
                        "trade_date": td_str,
                        "hhmm": hm,
                        "decision_li": li,
                        "decision_ts": str(ts_arr[li]),
                        "entry_mode": mode,
                        "limit_px": limit_px,
                        "ref_close": c_t,
                        "nominal_ratio": nom_ratio,
                        "filled": bool(sim["filled"]),
                        "fill_bar": int(sim["fill_bar"]),
                        "exit_bar": int(sim["exit_bar"]),
                        "fill_px": sim["fill_px"],
                        "tp_px": sim["tp_px"],
                        "sl_px": sim["sl_px"],
                        "exit_px": sim["exit_px"],
                        "outcome": sim["outcome"],
                        "realized_net_pct": float(sim["realized_net_pct"]),
                        # Post-hoc EOD regime label strictly for OOS regime stratification (never in x)
                        "day_return_eod_pct": round(day_ret_pct, 4),
                        "x": x_v12.tolist(),
                    }
                )

    records.sort(key=lambda r: (r["trade_date"], r["decision_li"], ENTRY_MODES.index(r["entry_mode"])))
    summary = {
        "n_candidates": len(records),
        "n_days": len({r["trade_date"] for r in records}),
        "n_filled": sum(1 for r in records if r["filled"]),
        "excluded_cost_invalid_candidates": excluded_cost,
        "ambiguous_same_bar_samples": ambiguous_cnt,
        "disambiguated_by_1m_samples": disamb_1m_cnt,
        "available_1m_days_in_db": has_1m_days,
        "nominal_ratio_range": [round(min(nom_ratios.values()), 4), round(max(nom_ratios.values()), 4)] if nom_ratios else [1.0, 1.0],
        "fill_realism": fill_realism,
    }
    return records, summary


def _fit_binary_fill_model(X: np.ndarray, y_fill: np.ndarray) -> Dict[str, Any]:
    """Fit L2-regularized binary logistic model for limit fill probability P(Fill)."""
    mean = np.mean(X, axis=0)
    std = np.where(np.std(X, axis=0) > 1e-8, np.std(X, axis=0), 1.0)
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    n, d = Xs.shape
    prior = float(np.mean(y_fill)) if n > 0 else 0.5
    p_clip = float(np.clip(prior, 1e-4, 1.0 - 1e-4))
    b0 = math.log(p_clip / (1.0 - p_clip))
    if prior < 1e-4 or prior > 1.0 - 1e-4:
        return {"feature_mean": mean.tolist(), "feature_std": std.tolist(), "weights": [0.0] * d, "bias": b0, "prior": prior}

    l2 = max(40.0, 0.002 * float(n))

    def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = np.clip(Xs @ w + b, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(-np.mean(y_fill * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_fill) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
        loss += 0.5 * (l2 / float(n)) * float(np.sum(w * w))
        diff = (p - y_fill) / float(n)
        return loss, np.concatenate([Xs.T @ diff + (l2 / float(n)) * w, [float(np.sum(diff))]])

    opt = minimize(_obj, np.concatenate([np.zeros(d, dtype=np.float64), [b0]]), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return {
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "weights": opt.x[:d].tolist(),
        "bias": float(opt.x[d]),
        "prior": prior,
    }


def _score_binary_fill(fill_model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.asarray(fill_model["feature_mean"], dtype=np.float64)
    std = np.asarray(fill_model["feature_std"], dtype=np.float64)
    w = np.asarray(fill_model["weights"], dtype=np.float64)
    b = float(fill_model["bias"])
    Xs = np.clip((X - mean) / np.where(std > 1e-8, std, 1.0), -8.0, 8.0)
    z = np.clip(Xs @ w + b, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_two_stage_bundle(train_rows: Sequence[Dict[str, Any]], cal_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit Stage 1 (Fill Probability) + Stage 2 (Conditional Post-Fill Outcomes & NEITHER payoff)."""
    X_tr = np.asarray([r["x"] for r in train_rows], dtype=np.float64)
    y_fill_tr = np.asarray([1.0 if r["filled"] else 0.0 for r in train_rows], dtype=np.float64)
    fill_model = _fit_binary_fill_model(X_tr, y_fill_tr)

    # Time-of-Day + Entry-Mode empirical baseline for Fill probability
    fill_tod_counts: Dict[str, List[float]] = {}
    for r in train_rows:
        key = f"{r['entry_mode']}|{r['hhmm']}"
        pair = fill_tod_counts.setdefault(key, [1.0, 1.0])  # Laplace prior
        pair[1 if r["filled"] else 0] += 1.0
    fill_tod_map = {k: v[1] / (v[0] + v[1]) for k, v in fill_tod_counts.items()}

    # Stage 2 on FILLED train/cal samples only
    filled_tr = [r for r in train_rows if r["filled"]]
    filled_cal = [r for r in cal_rows if r["filled"]]
    if len(filled_tr) < 30 or len(filled_cal) < 10:
        raise ValueError("已成交样本数量不足，无法训练条件收益模型")

    X_f_tr = np.asarray([r["x"] for r in filled_tr], dtype=np.float64)
    y_f_tr = np.asarray([OUTCOME_NAMES.index(r["outcome"]) for r in filled_tr], dtype=np.int64)
    X_f_cal = np.asarray([r["x"] for r in filled_cal], dtype=np.float64)
    y_f_cal = np.asarray([OUTCOME_NAMES.index(r["outcome"]) for r in filled_cal], dtype=np.int64)

    cond_model = _fit_ovr_logistic(X_f_tr, y_f_tr)
    cal_p = _fit_calibration(_predict_logits(cond_model, X_f_cal), y_f_cal)
    cond_model.update(cal_p)

    # Conditional ToD+EntryMode baseline on filled train set
    cond_tod_counts: Dict[str, np.ndarray] = {}
    for r, yi in zip(filled_tr, y_f_tr):
        key = f"{r['entry_mode']}|{r['hhmm']}"
        arr = cond_tod_counts.setdefault(key, np.ones(len(OUTCOME_NAMES), dtype=np.float64))
        arr[int(yi)] += 1.0
    cond_glob_cnt = np.bincount(y_f_tr, minlength=len(OUTCOME_NAMES)).astype(np.float64) + 1.0
    cond_glob_prior = (cond_glob_cnt / float(np.sum(cond_glob_cnt))).tolist()
    cond_tod_map = {k: (arr / float(np.sum(arr))).tolist() for k, arr in cond_tod_counts.items()}

    class_payoffs = {
        name: float(np.mean([r["realized_net_pct"] for r in filled_tr if r["outcome"] == name]))
        if any(r["outcome"] == name for r in filled_tr)
        else 0.0
        for name in OUTCOME_NAMES
    }
    neither_model = _fit_neither_payoff_model(filled_tr)

    return {
        "fill_model": fill_model,
        "fill_tod_map": fill_tod_map,
        "fill_global_prior": float(np.mean(y_fill_tr)),
        "cond_model": cond_model,
        "cond_tod_map": cond_tod_map,
        "cond_glob_prior": cond_glob_prior,
        "class_payoffs": class_payoffs,
        "neither_model": neither_model,
    }


def _score_candidates_with_bundle(bundle: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(p_fill, probs_cond, ev_filled, ev_total)` vectors aligned with `rows`."""
    X = np.asarray([r["x"] for r in rows], dtype=np.float64)
    p_fill = _score_binary_fill(bundle["fill_model"], X)
    # MARKET_REF always fills at next bar open by definition
    is_mkt = np.asarray([r["entry_mode"] == "MARKET_REF" for r in rows], dtype=bool)
    p_fill = np.where(is_mkt, 1.0, p_fill)

    probs_cond = _apply_calibration(bundle["cond_model"], _predict_logits(bundle["cond_model"], X))
    cp = bundle["class_payoffs"]
    pred_neither = _predict_neither_payoff(bundle["neither_model"], X)
    ev_filled = (
        probs_cond[:, 0] * float(cp["TP_FIRST"])
        + probs_cond[:, 1] * float(cp["SL_FIRST"])
        + probs_cond[:, 2] * float(cp["AMBIGUOUS"])
        + probs_cond[:, 3] * pred_neither
    )
    ev_total = p_fill * ev_filled
    return p_fill, probs_cond, ev_filled, ev_total


def backtest_non_overlapping_account_path(
    rows: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
    *,
    mode_filter: Optional[str] = None,
    min_ev_total_pct: Optional[float] = None,
    min_ev_filled_pct: Optional[float] = None,
    min_p_fill: float = 0.0,
    top_p_tp_min: Optional[float] = None,
    rank_by: Literal["ev_total", "ev_filled"] = "ev_total",
    cost_cfg: AccountCostConfig,
    direction: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute strict position-constrained non-overlapping T+0 backtest (max 1 active sleeve per moment).

    No overlapping bars can open until a pending order cancels at TTL or a filled trade exits.
    """
    d = normalize_direction(direction)
    p_fill_all, probs_all, ev_f_all, ev_t_all = _score_candidates_with_bundle(bundle, rows)
    base_shares = max(100, int(cost_cfg.base_shares))
    t_shares = min(base_shares, max(100, int(cost_cfg.t_shares_per_trade)))

    # Index rows by (trade_date, decision_li) preserving pre-computed predictions
    by_day: Dict[str, Dict[int, List[int]]] = {}
    for idx, r in enumerate(rows):
        if mode_filter is not None and r["entry_mode"] != mode_filter:
            continue
        by_day.setdefault(str(r["trade_date"]), {}).setdefault(int(r["decision_li"]), []).append(idx)

    days_sorted = sorted({str(r["trade_date"]) for r in rows})
    daily_pnl_rmb: List[float] = []
    trades_net_pct: List[float] = []
    trades_net_rmb: List[float] = []
    n_submitted = 0
    n_filled = 0
    n_unfilled = 0
    counts = {k: 0 for k in OUTCOME_NAMES}

    for td in days_sorted:
        bar_map = by_day.get(td, {})
        day_rmb = 0.0
        # Busy until exit_bar: next entry decision can only happen at decision_li >= free_li
        free_li = -1
        for li in sorted(bar_map.keys()):
            if li < free_li:
                continue
            cands = bar_map[li]
            best_idx = None
            best_score = -1e9
            for idx in cands:
                pf_i = float(p_fill_all[idx])
                ev_f = float(ev_f_all[idx])
                ev_t = float(ev_t_all[idx])
                p_tp_c = float(probs_all[idx, 0])
                if pf_i < min_p_fill:
                    continue
                if min_ev_total_pct is not None and ev_t < min_ev_total_pct:
                    continue
                if min_ev_filled_pct is not None and ev_f < min_ev_filled_pct:
                    continue
                if top_p_tp_min is not None and p_tp_c < top_p_tp_min:
                    continue
                cand_score = ev_f if rank_by == "ev_filled" else ev_t
                if cand_score > best_score:
                    best_score = cand_score
                    best_idx = idx
            if best_idx is None:
                continue

            rec = rows[best_idx]
            n_submitted += 1
            if rec["filled"]:
                n_filled += 1
                counts[rec["outcome"]] += 1
                fill_px_nom = float(rec["fill_px"]) * float(rec.get("nominal_ratio", 1.0))
                trade_rmb = (float(rec["realized_net_pct"]) / 100.0) * (fill_px_nom * t_shares)
                day_rmb += trade_rmb
                trades_net_pct.append(float(rec["realized_net_pct"]))
                trades_net_rmb.append(trade_rmb)
                free_li = int(rec["exit_bar"])
            else:
                n_unfilled += 1
                free_li = int(rec["exit_bar"])

        daily_pnl_rmb.append(day_rmb)

    pnl_arr = np.asarray(daily_pnl_rmb, dtype=np.float64)
    tr_rmb = np.asarray(trades_net_rmb, dtype=np.float64)
    net_rmb = float(np.sum(tr_rmb))
    c_t_rmb = net_rmb / float(base_shares)
    gross_win = float(np.sum(tr_rmb[tr_rmb > 0])) if len(tr_rmb) else 0.0
    gross_loss = float(abs(np.sum(tr_rmb[tr_rmb < 0]))) if len(tr_rmb) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

    # Top 5% trimmed PF
    trimmed_pf = 0.0
    if len(tr_rmb) >= 10:
        n_trim = max(1, int(round(len(tr_rmb) * 0.05)))
        sorted_tr = np.sort(tr_rmb)[:-n_trim]
        gw = float(np.sum(sorted_tr[sorted_tr > 0]))
        gl = float(abs(np.sum(sorted_tr[sorted_tr < 0])))
        trimmed_pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    # Equity curve MaxDD relative to reference T+0 notional (`base_shares * median_nom_px`)
    med_nom = float(np.median([float(r["ref_close"]) * float(r.get("nominal_ratio", 1.0)) for r in rows]))
    ref_cap = max(1.0, base_shares * med_nom)
    cum = np.cumsum(pnl_arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd_rmb = float(np.min(cum - peak)) if len(cum) else 0.0
    dd_pct = (dd_rmb / ref_cap) * 100.0
    sharpe = (float(np.mean(pnl_arr)) / float(np.std(pnl_arr, ddof=1)) * math.sqrt(252.0)) if (len(pnl_arr) > 2 and np.std(pnl_arr, ddof=1) > 1e-9) else 0.0

    # Day-level block bootstrap CI on realized non-overlapping daily RMB
    boot_p05, boot_p50, boot_p95, pct_pos = 0.0, 0.0, 0.0, 0.0
    if len(pnl_arr) >= 10:
        rng = np.random.default_rng(seed)
        boots = np.sum(pnl_arr[rng.integers(0, len(pnl_arr), size=(500, len(pnl_arr)))], axis=1)
        boot_p05 = float(np.quantile(boots, 0.05))
        boot_p50 = float(np.quantile(boots, 0.50))
        boot_p95 = float(np.quantile(boots, 0.95))
        pct_pos = float(np.mean(boots > 0.0) * 100.0)

    return {
        "policy": mode_filter or "BEST_ELIGIBLE_MODE",
        "direction": d,
        "inventory_cap_shares": base_shares,
        "shares_per_trade": t_shares,
        "n_days": len(days_sorted),
        "n_orders_submitted": n_submitted,
        "n_filled": n_filled,
        "n_unfilled_cancelled": n_unfilled,
        "fill_rate_pct": round((n_filled / max(1, n_submitted)) * 100.0, 2),
        "outcome_counts": counts,
        "tp_first_win_pct": round((counts["TP_FIRST"] / max(1, n_filled)) * 100.0, 2),
        "realized_mean_net_pct": round(float(np.mean(trades_net_pct)) if trades_net_pct else 0.0, 4),
        "net_pnl_rmb": round(net_rmb, 2),
        "c_t_rmb_per_share": round(c_t_rmb, 5),
        "profit_factor": round(pf, 3),
        "top5pct_trimmed_pf": round(trimmed_pf, 3),
        "sharpe_daily": round(sharpe, 2),
        "max_drawdown_rmb": round(dd_rmb, 2),
        "max_drawdown_pct": round(dd_pct, 3),
        "day_boot_net_rmb_p05": round(boot_p05, 2),
        "day_boot_net_rmb_p50": round(boot_p50, 2),
        "day_boot_net_rmb_p95": round(boot_p95, 2),
        "pct_boot_positive_rmb": round(pct_pos, 1),
    }


def _evaluate_v12_split(
    rows: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
    cost_cfg: AccountCostConfig,
    direction: str,
    cal_ev_filled_q80_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate Stage-1 P(Fill), Stage-2 Conditional P(Outcome|Fill), EV tails, and path backtests."""
    p_fill, probs_cond, ev_filled, ev_total = _score_candidates_with_bundle(bundle, rows)
    y_fill = np.asarray([1.0 if r["filled"] else 0.0 for r in rows], dtype=np.float64)
    p_fill_tod = np.asarray([bundle["fill_tod_map"].get(f"{r['entry_mode']}|{r['hhmm']}", bundle["fill_global_prior"]) for r in rows], dtype=np.float64)

    # Evaluate Stage-1 Fill on passive limit orders only (exclude trivial MARKET_REF P=1.0)
    passive_mask = np.asarray([r["entry_mode"] != "MARKET_REF" for r in rows], dtype=bool)
    fill_metrics: Dict[str, Any] = {}
    if np.any(passive_mask):
        pf_p = p_fill[passive_mask]
        yf_p = y_fill[passive_mask]
        pft_p = p_fill_tod[passive_mask]
        b_f = float(np.mean((pf_p - yf_p) ** 2))
        bt_f = float(np.mean((pft_p - yf_p) ** 2))
        ll_f = float(-np.mean(yf_p * np.log(np.clip(pf_p, 1e-12, 1.0)) + (1.0 - yf_p) * np.log(np.clip(1.0 - pf_p, 1e-12, 1.0))))
        llt_f = float(-np.mean(yf_p * np.log(np.clip(pft_p, 1e-12, 1.0)) + (1.0 - yf_p) * np.log(np.clip(1.0 - pft_p, 1e-12, 1.0))))
        fill_metrics = {
            "n_passive_orders": int(np.sum(passive_mask)),
            "empirical_fill_rate_pct": round(float(np.mean(yf_p) * 100.0), 2),
            "mean_pred_p_fill_pct": round(float(np.mean(pf_p) * 100.0), 2),
            "fill_brier": round(b_f, 6),
            "fill_brier_skill_vs_tod_pct": round((1.0 - b_f / bt_f) * 100.0 if bt_f > 0 else 0.0, 2),
            "fill_logloss_skill_vs_tod_pct": round((1.0 - ll_f / llt_f) * 100.0 if llt_f > 0 else 0.0, 2),
        }

    # Evaluate Stage-2 Conditional Outcome on FILLED entries
    filled_mask = np.asarray([bool(r["filled"]) for r in rows], dtype=bool)
    cond_metrics: Dict[str, Any] = {}
    if np.sum(filled_mask) >= 20:
        f_rows = [r for r, m in zip(rows, filled_mask) if m]
        y_f = np.asarray([OUTCOME_NAMES.index(r["outcome"]) for r in f_rows], dtype=np.int64)
        y_oh = np.eye(len(OUTCOME_NAMES), dtype=np.float64)[y_f]
        pc = probs_cond[filled_mask]
        ptod = np.asarray([bundle["cond_tod_map"].get(f"{r['entry_mode']}|{r['hhmm']}", bundle["cond_glob_prior"]) for r in f_rows], dtype=np.float64)
        bc = float(np.mean(np.sum((pc - y_oh) ** 2, axis=1)))
        btc = float(np.mean(np.sum((ptod - y_oh) ** 2, axis=1)))
        llc = _multiclass_log_loss(pc, y_f)
        lltc = _multiclass_log_loss(ptod, y_f)
        nets_f = np.asarray([float(r["realized_net_pct"]) for r in f_rows], dtype=np.float64)

        by_mode = {}
        for m in ENTRY_MODES:
            mm = np.asarray([r["entry_mode"] == m for r in rows], dtype=bool)
            if np.any(mm):
                mf = mm & filled_mask
                m_nets = np.asarray([float(r["realized_net_pct"]) for r, k in zip(rows, mf) if k], dtype=np.float64)
                by_mode[m] = {
                    "n_candidates": int(np.sum(mm)),
                    "fill_rate_pct": round(float(np.sum(mf) / max(1, np.sum(mm)) * 100.0), 2),
                    "filled_tp_first_pct": round(float(np.mean([r["outcome"] == "TP_FIRST" for r, k in zip(rows, mf) if k]) * 100.0), 2) if np.any(mf) else 0.0,
                    "filled_sl_first_pct": round(float(np.mean([r["outcome"] == "SL_FIRST" for r, k in zip(rows, mf) if k]) * 100.0), 2) if np.any(mf) else 0.0,
                    "filled_mean_net_pct": round(float(np.mean(m_nets)), 4) if len(m_nets) else 0.0,
                    "ev_total_gt_0_cnt": int(np.sum(mm & (ev_total > 0.0))),
                }

        cond_metrics = {
            "n_filled": int(np.sum(filled_mask)),
            "cond_brier": round(bc, 6),
            "cond_brier_skill_vs_tod_mode_pct": round((1.0 - bc / btc) * 100.0 if btc > 0 else 0.0, 2),
            "cond_logloss_skill_vs_tod_mode_pct": round((1.0 - llc / lltc) * 100.0 if lltc > 0 else 0.0, 2),
            "filled_mean_net_pct": round(float(np.mean(nets_f)), 4),
            "ev_filled_gt_0_pct": round(float(np.mean(ev_filled[filled_mask] > 0.0) * 100.0), 2),
            "by_entry_mode": by_mode,
        }

    # Sequential Non-Overlapping Position-Constrained Account Backtests across all modes + positive-EV policy
    path_backtests = {
        mode: backtest_non_overlapping_account_path(rows, bundle, mode_filter=mode, cost_cfg=cost_cfg, direction=direction)
        for mode in ENTRY_MODES
        if any(r["entry_mode"] == mode for r in rows)
    }
    path_backtests["EV_GT_0_POLICY"] = backtest_non_overlapping_account_path(
        rows,
        bundle,
        mode_filter=None,
        min_ev_total_pct=0.0,
        min_ev_filled_pct=0.0,
        min_p_fill=0.20,
        rank_by="ev_total",
        cost_cfg=cost_cfg,
        direction=direction,
    )
    # Require minimum fill liquidity (P(Fill) >= 20%) and rank by EV_filled so negative EV * tiny P(Fill) never masquerades as best!
    path_backtests["CAL_TOP20_EV_FILLED_POLICY"] = backtest_non_overlapping_account_path(
        rows,
        bundle,
        mode_filter=None,
        min_ev_filled_pct=float(cal_ev_filled_q80_threshold),
        min_p_fill=0.20,
        rank_by="ev_filled",
        cost_cfg=cost_cfg,
        direction=direction,
    )

    return {
        "n_candidates": len(rows),
        "n_days": len({r["trade_date"] for r in rows}),
        "start_date": min(r["trade_date"] for r in rows),
        "end_date": max(r["trade_date"] for r in rows),
        "stage1_fill": fill_metrics,
        "stage2_conditional_outcome": cond_metrics,
        "account_path_backtests": path_backtests,
    }


def evaluate_conditional_entry_v12(
    storage: QuantStorage,
    req: ConditionalEntryEvaluateRequest,
) -> Dict[str, Any]:
    """Run complete isolated V1.2 conditional-entry evaluation and store shadow artifacts."""
    d = normalize_direction(req.direction)
    _validate_horizon_boundary(req.timeframe, req.horizon_end_hhmm)

    bars = storage.load_bars(req.asset_secid, req.timeframe, limit_days=req.lookback_days or None)
    if bars.empty:
        raise HTTPException(status_code=404, detail="数据库中缺少目标标的分钟数据")
    bars_1m = storage.load_bars(req.asset_secid, "1m")
    sector, sector_error = _load_sector_context(storage, bars, req.timeframe)
    base_feat = build_feature_frame(bars, sector, req.horizon_end_hhmm)
    cost_cfg = AccountCostConfig.from_dict(storage.get_active_config()["account"])

    records, summary = build_conditional_candidate_dataset(
        bars,
        base_feat,
        direction=d,
        target_net_pct=req.target_net_pct,
        stop_loss_pct=req.stop_loss_pct,
        offset_pct=req.offset_pct,
        entry_ttl_bars=req.entry_ttl_bars,
        horizon_end_hhmm=req.horizon_end_hhmm,
        fill_realism=req.fill_realism,
        cost_cfg=cost_cfg,
        bars_1m=bars_1m,
    )

    all_days = sorted({str(r["trade_date"]) for r in records})
    pre_days = [day for day in all_days if day < UNBLINDED_HOLDOUT_START]
    hold_days = [day for day in all_days if day >= UNBLINDED_HOLDOUT_START]
    use_iso = bool(req.isolate_unblinded_holdout and len(pre_days) >= 30 and len(hold_days) > 0)
    dev_days = pre_days if use_iso else all_days
    dev_set = set(dev_days)
    dev_rows = [r for r in records if r["trade_date"] in dev_set]
    unb_rows = [r for r in records if r["trade_date"] >= UNBLINDED_HOLDOUT_START] if use_iso else []

    if len(dev_days) < 10:
        raise ValueError("开发区间交易日不足 (至少 10 天)")

    tr_end = max(5, int(len(dev_days) * 0.60))
    cal_end = max(tr_end + 2, int(len(dev_days) * 0.80))
    tr_set = set(dev_days[:tr_end])
    cal_set = set(dev_days[tr_end:cal_end])
    oos_set = set(dev_days[cal_end:])

    tr_rows = [r for r in dev_rows if r["trade_date"] in tr_set]
    cal_rows = [r for r in dev_rows if r["trade_date"] in cal_set]
    oos_rows = [r for r in dev_rows if r["trade_date"] in oos_set]
    if not tr_rows or not cal_rows or not oos_rows:
        raise ValueError("训练/校准/开发OOS切分存在空集")

    bundle = _fit_two_stage_bundle(tr_rows, cal_rows)
    cal_p_fill, _, cal_ev_f, _ = _score_candidates_with_bundle(bundle, cal_rows)
    cal_fillable = cal_ev_f[cal_p_fill >= 0.20]
    cal_ev_q80 = float(np.quantile(cal_fillable, 0.80)) if len(cal_fillable) > 0 else 0.0
    dev_oos_eval = _evaluate_v12_split(oos_rows, bundle, cost_cfg, d, cal_ev_filled_q80_threshold=cal_ev_q80)

    # Expanding-window rolling OOS stability check strictly inside < UNBLINDED_HOLDOUT_START
    rolling_folds: List[Dict[str, Any]] = []
    if len(dev_days) >= 40:
        n_f = 3
        init_tr = max(20, int(len(dev_days) * 0.45))
        cal_span = max(8, int(len(dev_days) * 0.12))
        test_span = max(10, (len(dev_days) - init_tr - cal_span) // n_f)
        for fk in range(n_f):
            f_tr_end = init_tr + fk * test_span
            f_cal_end = f_tr_end + cal_span
            f_te_end = min(len(dev_days), f_cal_end + test_span)
            if f_te_end - f_cal_end < 6:
                break
            f_tr = [r for r in dev_rows if r["trade_date"] in set(dev_days[:f_tr_end])]
            f_cal = [r for r in dev_rows if r["trade_date"] in set(dev_days[f_tr_end:f_cal_end])]
            f_te = [r for r in dev_rows if r["trade_date"] in set(dev_days[f_cal_end:f_te_end])]
            if len([r for r in f_tr if r["filled"]]) < 30 or len([r for r in f_cal if r["filled"]]) < 10 or not f_te:
                continue
            f_bundle = _fit_two_stage_bundle(f_tr, f_cal)
            fp_cal, _, fev_f_cal, _ = _score_candidates_with_bundle(f_bundle, f_cal)
            f_fillable = fev_f_cal[fp_cal >= 0.20]
            f_q80 = float(np.quantile(f_fillable, 0.80)) if len(f_fillable) > 0 else 0.0
            f_eval = _evaluate_v12_split(f_te, f_bundle, cost_cfg, d, cal_ev_filled_q80_threshold=f_q80)
            rolling_folds.append({"fold": fk + 1, **f_eval})

    unb_eval = None
    if len(unb_rows) >= 40:
        unb_eval = {
            "evaluation_role": "UNBLINDED_HISTORICAL_DIAGNOSTIC_ONLY",
            **_evaluate_v12_split(unb_rows, bundle, cost_cfg, d, cal_ev_filled_q80_threshold=cal_ev_q80),
        }

    # Persist lightweight V1.2 shadow bundle for /api/conditional-entry/estimate inspection
    asset_tok = "".join(ch if ch.isalnum() else "_" for ch in req.asset_secid)
    mid = f"{asset_tok}_{d}_{req.timeframe}_tp{int(round(req.target_net_pct*100))}bp_sl{int(round(req.stop_loss_pct*100))}bp_{req.horizon_end_hhmm.replace(':', '')}_{req.fill_realism.lower()}"
    model_path = Path(storage.db_path).parent / "conditional_entry_models" / f"{mid}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_version": V12_VERSION,
        "model_id": mid,
        "direction": d,
        "asset_secid": req.asset_secid,
        "timeframe": req.timeframe,
        "target_net_pct": float(req.target_net_pct),
        "stop_loss_pct": float(req.stop_loss_pct),
        "offset_pct": float(req.offset_pct),
        "entry_ttl_bars": int(req.entry_ttl_bars),
        "horizon_end_hhmm": req.horizon_end_hhmm,
        "fill_realism": req.fill_realism,
        "feature_names": list(V12_FEATURE_NAMES),
        "bundle": bundle,
        "dev_oos": dev_oos_eval,
        "unblinded_diagnostic": unb_eval,
        "sample_summary": summary,
        "deployment_status": "SHADOW_ONLY",
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    tmp = model_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(model_path)

    warnings = [
        f"历史 1m 分钟线覆盖 {summary['available_1m_days_in_db']} 天；同棒消歧仅作用于可用时段，历史绝大多数样本以保守 AMBIGUOUS 计损。",
        "历史 0.01 Tick 成本与滑点已通过成交额/成交量按日还原未复权名义价格口径校准。",
        f"回测采用严格非重叠单笔持仓路径模拟 (fills={req.fill_realism})；模型固定 SHADOW_ONLY。",
    ]
    if sector_error:
        warnings.append(f"板块/沪深300上下文不可用: {sector_error}")

    return {
        "model_version": V12_VERSION,
        "model_id": mid,
        "model_path": str(model_path),
        "direction": d,
        "deployment_status": "SHADOW_ONLY",
        "validation_governance": {
            "unblinded_holdout_start": UNBLINDED_HOLDOUT_START,
            "holdout_isolated": use_iso,
            "development_range": [dev_days[0], dev_days[-1]],
            "unblinded_diagnostic_range": [hold_days[0], hold_days[-1]] if use_iso else None,
        },
        "sample_summary": summary,
        "dev_oos": dev_oos_eval,
        "rolling_dev_oos_folds": rolling_folds,
        "unblinded_diagnostic": unb_eval,
        "warnings": warnings,
    }


def build_conditional_entry_router(storage: QuantStorage) -> APIRouter:
    """Create FastAPI endpoints for V1.2 conditional entry, P(Fill), and account-path evaluation."""
    router = APIRouter(prefix="/api/conditional-entry", tags=["conditional-entry-v1.2"])
    sector_cache: Dict[Tuple[Any, ...], Tuple[Optional[pd.DataFrame], Optional[str], float]] = {}

    @router.post("/evaluate")
    def evaluate_endpoint(req: ConditionalEntryEvaluateRequest) -> Dict[str, Any]:
        if req.asset_secid != TARGET_ASSET.secid:
            raise HTTPException(status_code=422, detail=f"V1.2 暂只支持主标的 {TARGET_ASSET.secid}")
        try:
            return evaluate_conditional_entry_v12(storage, req)
        except InvalidCostConfigurationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("V1.2 conditional entry evaluation failed")
            raise HTTPException(status_code=500, detail=f"V1.2 评估失败: {exc}") from exc

    @router.get("/estimate")
    def estimate_candidates_endpoint(
        direction: Literal["LONG_T", "REVERSE_T"] = Query(default=DIRECTION_REVERSE_T),
        target_net_pct: float = Query(default=0.5, gt=0.02, le=3.0),
        stop_loss_pct: float = Query(default=0.5, gt=0.02, le=3.0),
        horizon_end_hhmm: str = Query(default="14:50", pattern=_HORIZON_PATTERN),
        fill_realism: Literal["LIMIT_TOUCH", "CONSERVATIVE_PENETRATION"] = Query(default="CONSERVATIVE_PENETRATION"),
    ) -> Dict[str, Any]:
        d = normalize_direction(direction)
        _validate_horizon_boundary("5m", horizon_end_hhmm)
        asset_tok = "".join(ch if ch.isalnum() else "_" for ch in TARGET_ASSET.secid)
        mid = f"{asset_tok}_{d}_5m_tp{int(round(target_net_pct*100))}bp_sl{int(round(stop_loss_pct*100))}bp_{horizon_end_hhmm.replace(':', '')}_{fill_realism.lower()}"
        path = Path(storage.db_path).parent / "conditional_entry_models" / f"{mid}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"未找到 V1.2 模型 ({mid})，请先调用 POST /api/conditional-entry/evaluate")

        art = json.loads(path.read_text(encoding="utf-8"))
        bars = storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=30)
        if bars.empty:
            raise HTTPException(status_code=404, detail="缺少分钟行情数据")

        session = get_market_session_info()
        closed_mask = [is_bar_closed(str(row.trade_date), str(row.hhmm), "5m", session) for row in bars.itertuples(index=False)]
        closed_bars = bars.loc[closed_mask].copy().reset_index(drop=True)
        if closed_bars.empty:
            raise HTTPException(status_code=409, detail="当前尚无已收盘分钟线")

        last_row = closed_bars.iloc[-1]
        as_of_date = str(last_row["trade_date"])
        as_of_hhmm = str(last_row["hhmm"])
        as_of_ts = str(last_row["ts"])
        c_t = float(last_row["close"])
        cost_cfg = AccountCostConfig.from_dict(storage.get_active_config()["account"])

        try:
            _ = _compute_exit_barriers_for_entry(c_t, target_net_pct, stop_loss_pct, d, cost_cfg, nominal_ratio=1.0, is_passive_entry=True)
        except InvalidCostConfigurationError as exc:
            return {"direction": d, "status": "INVALID_COST_CONFIGURATION", "as_of_bar_ts": as_of_ts, "candidates": [], "warnings": [str(exc)]}

        if as_of_hhmm >= horizon_end_hhmm or (as_of_date == str(session.get("today") or "") and str(session.get("hhmm") or "00:00") >= horizon_end_hhmm):
            return {"direction": d, "status": "EXPIRED", "as_of_bar_ts": as_of_ts, "horizon_end_hhmm": horizon_end_hhmm, "candidates": [], "warnings": ["预测截止时点已过，返回 EXPIRED"]}

        sector, _ = _load_sector_context(storage, closed_bars, "5m", cache=sector_cache)
        base_feat = build_feature_frame(closed_bars, sector, horizon_end_hhmm)
        last_base = base_feat.iloc[-1].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(last_base)):
            raise HTTPException(status_code=422, detail="最新分钟线前置滚动特征尚不足")

        day_bars = closed_bars[closed_bars["trade_date"] == as_of_date]
        hi_s = pd.to_numeric(day_bars["high"], errors="coerce")
        lo_s = pd.to_numeric(day_bars["low"], errors="coerce")
        cl_s = pd.to_numeric(day_bars["close"], errors="coerce")
        vo_s = pd.to_numeric(day_bars["volume_hands"], errors="coerce").fillna(0.0).clip(lower=0.0)
        vwap_t = float((((hi_s + lo_s + cl_s) / 3.0) * vo_s).sum() / vo_s.sum()) if float(vo_s.sum()) > 0 else c_t
        roll_lo = float(lo_s.tail(12).min())
        roll_hi = float(hi_s.tail(12).max())
        rng_12 = max(1e-4, roll_hi - roll_lo)
        vol_12 = max(0.05, float(last_base[BASE_FEATURE_NAMES.index("volatility_12_pct")]))
        offset_pct = float(art.get("offset_pct", 0.25))

        cand_rows = []
        for mode in ENTRY_MODES:
            lim_px = _compute_candidate_limit_price(mode, d, c_t, vwap_t, roll_lo, roll_hi, offset_pct, cost_cfg.tick_size, 1.0)
            barriers = _compute_exit_barriers_for_entry(lim_px, target_net_pct, stop_loss_pct, d, cost_cfg, nominal_ratio=1.0, is_passive_entry=(mode != "MARKET_REF"))
            if d == DIRECTION_LONG_T:
                p_disc = ((c_t - lim_px) / c_t) * 100.0
                rng_pos = (lim_px - roll_lo) / rng_12
            else:
                p_disc = ((lim_px - c_t) / c_t) * 100.0
                rng_pos = (roll_hi - lim_px) / rng_12
            x_v12 = np.concatenate([last_base, [p_disc, p_disc / vol_12, 0.0 if mode == "MARKET_REF" else 1.0, float(np.clip(rng_pos, -1.0, 2.0))]])
            cand_rows.append({"entry_mode": mode, "limit_px": lim_px, "barriers": barriers, "x": x_v12.tolist()})

        p_fill, probs_cond, ev_f, ev_t = _score_candidates_with_bundle(art["bundle"], cand_rows)
        out_cands = []
        for idx, cr in enumerate(cand_rows):
            out_cands.append(
                {
                    "entry_mode": cr["entry_mode"],
                    "entry_price": round(cr["limit_px"], 4),
                    "target_price": round(cr["barriers"]["tp_px"], 4),
                    "stop_price": round(cr["barriers"]["sl_px"], 4),
                    "p_fill": round(float(p_fill[idx]), 4),
                    "p_tp_first_given_fill": round(float(probs_cond[idx, 0]), 4),
                    "p_sl_first_given_fill": round(float(probs_cond[idx, 1]), 4),
                    "p_ambiguous_given_fill": round(float(probs_cond[idx, 2]), 4),
                    "p_neither_given_fill": round(float(probs_cond[idx, 3]), 4),
                    "ev_filled_pct": round(float(ev_f[idx]), 4),
                    "ev_total_pct": round(float(ev_t[idx]), 4),
                    "tick_valid": bool(
                        is_valid_tick_price(cr["barriers"]["tp_px"], cost_cfg.tick_size)
                        and is_valid_tick_price(cr["barriers"]["sl_px"], cost_cfg.tick_size)
                    ),
                }
            )

        return {
            "model_version": V12_VERSION,
            "model_id": mid,
            "direction": d,
            "as_of_bar_ts": as_of_ts,
            "horizon_end_hhmm": horizon_end_hhmm,
            "fill_realism": fill_realism,
            "status": "SHADOW_ONLY",
            "candidates": out_cands,
        }

    return router
