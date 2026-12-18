"""Dual-direction intraday target/stop first-touch probability engine (V1.1 · SHADOW_ONLY).

Strictly point-in-time / causal shadow research module for LONG_T (buy low -> sell
high) and REVERSE_T (sell existing base holding high -> buy back lower).
Labels use chronological next-bar-open entry and first-touch ordering
(`TP_FIRST`, `SL_FIRST`, `AMBIGUOUS`, `NEITHER`) with optional 1m sub-bar
disambiguation when both barriers trigger inside the same 5m bar.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from scipy.optimize import minimize

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.collectors import build_synced_sector_series, get_market_session_info, is_bar_closed
from backend.config import AccountCostConfig, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.execution_sim import is_valid_tick_price, quantize_order_price
from backend.storage import QuantStorage
from backend.t0_simulator import calc_leg_fee_rmb

logger = logging.getLogger(__name__)

MODEL_VERSION = "target_probability_v1_1"
DIRECTION_LONG_T = "LONG_T"
DIRECTION_REVERSE_T = "REVERSE_T"
VALID_DIRECTIONS = (DIRECTION_LONG_T, DIRECTION_REVERSE_T)
OUTCOME_NAMES: Tuple[str, ...] = ("TP_FIRST", "SL_FIRST", "AMBIGUOUS", "NEITHER")

FEATURE_NAMES: Tuple[str, ...] = (
    "ret_1_pct",
    "ret_3_pct",
    "ret_6_pct",
    "ret_12_pct",
    "volatility_12_pct",
    "day_return_pct",
    "range_pct",
    "body_pct",
    "volume_ratio_12",
    "vwap_distance_pct",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "close_location_value",
    "sector_return_pct",
    "hs300_return_pct",
    "relative_to_sector_pct",
    "sector_available",
    "hs300_available",
    "session_elapsed_norm",
    "minutes_to_horizon_norm",
)

_HORIZON_PATTERN = r"^(?:09:(?:4[5-9]|5[0-9])|(?:10|13|14):[0-5][0-9]|11:(?:[0-2][0-9]|30)|15:00)$"
_SECTOR_CACHE_TTL_SEC = 4.0


class InvalidCostConfigurationError(ValueError):
    """Raised when stop_loss_pct cannot strictly exceed round-trip friction cost or violates tick geometry."""


class TargetProbabilityTrainRequest(BaseModel):
    asset_secid: str = Field(default=TARGET_ASSET.secid)
    direction: Literal["LONG_T", "REVERSE_T"] = Field(default=DIRECTION_LONG_T)
    timeframe: Literal["1m", "5m"] = Field(default="5m")
    target_net_pct: float = Field(default=0.5, gt=0.02, le=3.0)
    stop_loss_pct: float = Field(default=0.5, gt=0.02, le=3.0)
    horizon_end_hhmm: str = Field(default="14:50", pattern=_HORIZON_PATTERN)
    lookback_days: int = Field(default=0, ge=0, le=3000)
    isolate_unblinded_holdout: bool = Field(default=True)


def normalize_direction(direction: str) -> str:
    d = str(direction or "").strip().upper()
    if d == "SHORT_T":
        d = DIRECTION_REVERSE_T
    if d not in VALID_DIRECTIONS:
        raise ValueError(f"不支持的做 T 方向: {direction!r}，仅支持 LONG_T 或 REVERSE_T")
    return d


def _hhmm_minutes(value: str) -> int:
    hh, mm = value.split(":", 1)
    return int(hh) * 60 + int(mm)


def _trading_minutes_between(start_hhmm: str, end_hhmm: str) -> int:
    """Count A-share continuous-trading minutes between HH:MM timestamps (excluding 11:30..13:00 lunch)."""
    a = _hhmm_minutes(start_hhmm)
    b = _hhmm_minutes(end_hhmm)
    if b <= a:
        return 0
    lunch_start = 11 * 60 + 30
    lunch_end = 13 * 60
    overlap = max(0, min(b, lunch_end) - max(a, lunch_start))
    return max(0, (b - a) - overlap)


def _prev_5m_boundary(hhmm: str) -> str:
    """Return lower exclusive 1m bound for a 5m bar (`13:05` -> `13:00`, `09:35` -> `09:29`)."""
    mins = _hhmm_minutes(hhmm)
    if hhmm == "09:35":
        return "09:29"
    if hhmm == "13:05":
        return "13:00"
    pm = mins - 5
    return f"{pm // 60:02d}:{pm % 60:02d}"


def compute_leg_cost_rate(price: float, is_sell: bool, cost_cfg: AccountCostConfig) -> float:
    """Exact single-leg friction rate (taxes/fees when active + conservative slippage)."""
    px = float(price)
    if not math.isfinite(px) or px <= 0.0:
        return 0.0
    slip_rate = (float(cost_cfg.slippage_ticks) * float(cost_cfg.tick_size)) / px
    if str(getattr(cost_cfg, "fees_mode", "ZERO_COMM_STATUTORY_TAX")) == "IGNORE_ALL":
        return slip_rate
    shares = max(100.0, float(cost_cfg.t_shares_per_trade))
    notional = px * shares
    fee_rmb = calc_leg_fee_rmb(notional, is_sell=is_sell, cfg=cost_cfg)
    return (fee_rmb / notional) + slip_rate


def compute_round_trip_cost_rate_at_ref(entry_px: float, cost_cfg: AccountCostConfig) -> float:
    """Approximate round-trip friction rate around `entry_px` respecting `fees_mode`."""
    return compute_leg_cost_rate(entry_px, is_sell=False, cost_cfg=cost_cfg) + compute_leg_cost_rate(
        entry_px, is_sell=True, cost_cfg=cost_cfg
    )


def calc_realized_net_pct(
    entry_px: float,
    exit_px: float,
    direction: str,
    cost_cfg: AccountCostConfig,
) -> float:
    """Exact two-leg net return (%) normalized by initial leg notional."""
    d = normalize_direction(direction)
    e = float(entry_px)
    x = float(exit_px)
    if e <= 0.0 or x <= 0.0:
        return 0.0
    if d == DIRECTION_LONG_T:
        c_in = compute_leg_cost_rate(e, is_sell=False, cost_cfg=cost_cfg) * e
        c_out = compute_leg_cost_rate(x, is_sell=True, cost_cfg=cost_cfg) * x
        gross_pnl = x - e
    else:
        c_in = compute_leg_cost_rate(e, is_sell=True, cost_cfg=cost_cfg) * e
        c_out = compute_leg_cost_rate(x, is_sell=False, cost_cfg=cost_cfg) * x
        gross_pnl = e - x
    return ((gross_pnl - c_in - c_out) / e) * 100.0


def compute_direction_barriers(
    entry_px: float,
    target_net_pct: float,
    stop_loss_pct: float,
    direction: str,
    cost_cfg: AccountCostConfig,
) -> Dict[str, Any]:
    """Compute validated, tick-quantized TP/SL barrier prices for `LONG_T` or `REVERSE_T`."""
    d = normalize_direction(direction)
    e = float(entry_px)
    tick = max(1e-4, float(cost_cfg.tick_size))
    if not math.isfinite(e) or e < tick:
        raise InvalidCostConfigurationError("INVALID_COST_CONFIGURATION: 参考入场价格无效")
    if target_net_pct <= 0.0 or stop_loss_pct <= 0.0:
        raise InvalidCostConfigurationError("INVALID_COST_CONFIGURATION: 止盈与止损幅度必须大于 0")

    rt_rate = compute_round_trip_cost_rate_at_ref(e, cost_cfg)
    rt_cost_pct = rt_rate * 100.0
    if (float(stop_loss_pct) / 100.0) <= rt_rate + 1e-9:
        raise InvalidCostConfigurationError(
            f"INVALID_COST_CONFIGURATION: 止损幅度 ({stop_loss_pct:.3f}%) 小于或等于双边交易成本 ({rt_cost_pct:.3f}%)"
        )

    if d == DIRECTION_LONG_T:
        raw_tp = e * (1.0 + float(target_net_pct) / 100.0 + rt_rate)
        raw_sl = e * (1.0 - float(stop_loss_pct) / 100.0 + rt_rate)
        tp_px = quantize_order_price(raw_tp, side="SELL", tick_size=tick, mode="limit")
        sl_px = quantize_order_price(raw_sl, side="SELL", tick_size=tick, mode="adverse_fill")
        if tp_px <= e + 1e-9 or sl_px >= e - 1e-9:
            raise InvalidCostConfigurationError(
                f"INVALID_COST_CONFIGURATION: Tick 取整后止盈/止损线失真 (entry={e:.2f}, tp={tp_px:.2f}, sl={sl_px:.2f})"
            )
    else:
        raw_tp = e * (1.0 - float(target_net_pct) / 100.0 - rt_rate)
        raw_sl = e * (1.0 + float(stop_loss_pct) / 100.0 - rt_rate)
        tp_px = quantize_order_price(raw_tp, side="BUY", tick_size=tick, mode="limit")
        sl_px = quantize_order_price(raw_sl, side="BUY", tick_size=tick, mode="adverse_fill")
        if tp_px >= e - 1e-9 or sl_px <= e + 1e-9 or tp_px < tick:
            raise InvalidCostConfigurationError(
                f"INVALID_COST_CONFIGURATION: Tick 取整后反 T 止盈/止损线失真 (entry={e:.2f}, tp={tp_px:.2f}, sl={sl_px:.2f})"
            )

    return {
        "entry_price": round(quantize_order_price(e, side="BUY" if d == DIRECTION_LONG_T else "SELL", tick_size=tick, mode="limit"), 4),
        "raw_entry_price": e,
        "target_price": tp_px,
        "stop_price": sl_px,
        "round_trip_cost_pct": round(rt_cost_pct, 4),
    }


def build_feature_frame(
    target_bars: pd.DataFrame,
    sector_bars: Optional[pd.DataFrame] = None,
    horizon_end_hhmm: str = "14:50",
) -> pd.DataFrame:
    """Build strictly point-in-time causal features shared by both LONG_T and REVERSE_T."""
    required = {"ts", "trade_date", "hhmm", "open", "high", "low", "close", "volume_hands"}
    if target_bars is None or target_bars.empty:
        return pd.DataFrame(columns=list(FEATURE_NAMES))
    missing = required.difference(target_bars.columns)
    if missing:
        raise ValueError(f"目标分钟数据缺少字段: {', '.join(sorted(missing))}")

    df = target_bars.copy().sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume_hands"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    if df[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("目标分钟数据存在无效 OHLC 价格")
    if (df["close"] <= 0).any():
        raise ValueError("目标分钟数据存在非正收盘价")

    by_day = df.groupby("trade_date", sort=False)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_px = df["open"].astype(float)
    volume = df["volume_hands"].fillna(0.0).clip(lower=0.0).astype(float)

    feat = pd.DataFrame(index=df.index)
    for lag in (1, 3, 6, 12):
        prior = by_day["close"].shift(lag).astype(float)
        feat[f"ret_{lag}_pct"] = ((close / prior.replace(0.0, np.nan)) - 1.0) * 100.0

    feat["volatility_12_pct"] = feat["ret_1_pct"].groupby(df["trade_date"], sort=False).transform(
        lambda values: values.rolling(12, min_periods=3).std()
    )
    day_open = by_day["open"].transform("first").astype(float)
    feat["day_return_pct"] = ((close / day_open.replace(0.0, np.nan)) - 1.0) * 100.0
    feat["range_pct"] = ((high - low) / close.replace(0.0, np.nan)) * 100.0
    feat["body_pct"] = ((close / open_px.replace(0.0, np.nan)) - 1.0) * 100.0

    prior_volume_mean = by_day["volume_hands"].transform(
        lambda values: values.shift(1).rolling(12, min_periods=3).mean()
    )
    feat["volume_ratio_12"] = volume / prior_volume_mean.where(prior_volume_mean > 0.0)

    typical_price = (high + low + close) / 3.0
    cumulative_value = (typical_price * volume).groupby(df["trade_date"], sort=False).cumsum()
    cumulative_volume = volume.groupby(df["trade_date"], sort=False).cumsum()
    calculated_vwap = cumulative_value / cumulative_volume.where(cumulative_volume > 0.0)
    feat["vwap_distance_pct"] = ((close / calculated_vwap.replace(0.0, np.nan)) - 1.0) * 100.0

    day_high = high.groupby(df["trade_date"], sort=False).cummax()
    day_low = low.groupby(df["trade_date"], sort=False).cummin()
    feat["distance_from_day_high_pct"] = ((close / day_high.replace(0.0, np.nan)) - 1.0) * 100.0
    feat["distance_from_day_low_pct"] = ((close / day_low.replace(0.0, np.nan)) - 1.0) * 100.0
    feat["close_location_value"] = np.where(
        (high - low) > 0.0,
        ((close - low) - (high - close)) / (high - low),
        0.0,
    )

    cross = pd.DataFrame({"ts": df["ts"].astype(str)})
    if sector_bars is not None and not sector_bars.empty:
        sb = sector_bars.copy().reset_index(drop=True)
        if "ts" in sb.columns:
            cols = [c for c in ("ts", "sector_ret", "hs300_ret", "sector_available", "hs300_available") if c in sb.columns]
            cross = cross.merge(sb[cols], on="ts", how="left", sort=False)
        elif len(sb) == len(df):
            for col in ("sector_ret", "hs300_ret", "sector_available", "hs300_available"):
                if col in sb.columns:
                    cross[col] = sb[col].to_numpy()

    for col in ("sector_ret", "hs300_ret"):
        if col not in cross.columns:
            cross[col] = np.nan
        cross[col] = pd.to_numeric(cross[col], errors="coerce")
    if "sector_available" not in cross.columns:
        cross["sector_available"] = cross["sector_ret"].notna()
    if "hs300_available" not in cross.columns:
        cross["hs300_available"] = cross["hs300_ret"].notna()

    sector_available = cross["sector_available"].fillna(False).astype(bool)
    hs300_available = cross["hs300_available"].fillna(False).astype(bool)
    feat["sector_return_pct"] = cross["sector_ret"].where(sector_available, 0.0).fillna(0.0)
    feat["hs300_return_pct"] = cross["hs300_ret"].where(hs300_available, 0.0).fillna(0.0)
    feat["relative_to_sector_pct"] = feat["day_return_pct"] - feat["sector_return_pct"]
    feat["sector_available"] = sector_available.astype(float)
    feat["hs300_available"] = hs300_available.astype(float)

    hhmm_series = df["hhmm"].astype(str)
    unique_hms = hhmm_series.unique()
    elapsed_map = {hm: _trading_minutes_between("09:30", hm) / 240.0 for hm in unique_hms}
    rem_map = {hm: _trading_minutes_between(hm, horizon_end_hhmm) / 240.0 for hm in unique_hms}
    feat["session_elapsed_norm"] = hhmm_series.map(elapsed_map).astype(float)
    feat["minutes_to_horizon_norm"] = hhmm_series.map(rem_map).astype(float)

    return feat[list(FEATURE_NAMES)].replace([np.inf, -np.inf], np.nan)


def _index_sub_1m_bars(bars_1m: Optional[pd.DataFrame]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-index optional 1m OHLC arrays by trade_date for fast O(1) intrabar disambiguation."""
    if bars_1m is None or bars_1m.empty:
        return {}
    df1 = bars_1m.copy().sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for td, grp in df1.groupby("trade_date", sort=False):
        out[str(td)] = (
            grp["hhmm"].astype(str).to_numpy(),
            pd.to_numeric(grp["high"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(grp["low"], errors="coerce").to_numpy(dtype=np.float64),
        )
    return out


def _disambiguate_same_bar_1m(
    day_1m: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    touch_5m_hhmm: str,
    tp_px: float,
    sl_px: float,
    direction: str,
) -> Optional[str]:
    """Attempt to resolve a single 5m ambiguous bar using finer 1m bars if both barriers appear clearly."""
    if day_1m is None:
        return None
    hms_1m, highs_1m, lows_1m = day_1m
    lo_bound = _prev_5m_boundary(touch_5m_hhmm)
    mask = (hms_1m > lo_bound) & (hms_1m <= touch_5m_hhmm)
    idx = np.where(mask)[0]
    if len(idx) < 2:
        return None
    hi_sub = highs_1m[idx]
    lo_sub = lows_1m[idx]
    if direction == DIRECTION_LONG_T:
        tp_hits = np.where(hi_sub >= tp_px)[0]
        sl_hits = np.where(lo_sub <= sl_px)[0]
    else:
        tp_hits = np.where(lo_sub <= tp_px)[0]
        sl_hits = np.where(hi_sub >= sl_px)[0]
    if len(tp_hits) == 0 or len(sl_hits) == 0:
        return None
    t_first = int(tp_hits[0])
    s_first = int(sl_hits[0])
    if t_first < s_first:
        return "TP_FIRST"
    if s_first < t_first:
        return "SL_FIRST"
    return None


def build_labeled_samples(
    target_bars: pd.DataFrame,
    feature_frame: pd.DataFrame,
    target_net_pct: float,
    stop_loss_pct: float,
    horizon_end_hhmm: str,
    cost_cfg: AccountCostConfig,
    direction: str = DIRECTION_LONG_T,
    bars_1m: Optional[pd.DataFrame] = None,
    min_decision_hhmm: str = "09:45",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Create vectorized, chronologically ordered first-touch labels (`TP_FIRST`, `SL_FIRST`, `AMBIGUOUS`, `NEITHER`)."""
    d = normalize_direction(direction)
    if target_bars is None or target_bars.empty:
        return [], {
            "n_samples": 0,
            "n_days": 0,
            "outcome_counts": {k: 0 for k in OUTCOME_NAMES},
            "excluded_incomplete_days": 0,
            "ambiguous_same_bar_samples": 0,
            "disambiguated_by_1m_samples": 0,
            "label_source": "OHLCV_NEXT_BAR_OPEN_FIRST_TOUCH_PROXY",
        }

    df = target_bars.copy().sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    if len(df) != len(feature_frame):
        raise ValueError("特征矩阵与分钟线行数不一致")

    # Pre-validate cost configuration against the current/latest price regime
    latest_px = float(pd.to_numeric(df["close"], errors="coerce").iloc[-1])
    _ = compute_direction_barriers(latest_px, target_net_pct, stop_loss_pct, d, cost_cfg)

    feat_np = feature_frame.to_numpy(dtype=np.float64)
    feat_finite = np.all(np.isfinite(feat_np), axis=1)
    map_1m = _index_sub_1m_bars(bars_1m)
    use_1m_disamb = False
    if map_1m and len(df) > 1:
        # Only attempt 1m intrabar disambiguation when target bars are coarser than 1m (e.g. 5m)
        same_day = df[df["trade_date"] == df["trade_date"].iloc[0]]
        if len(same_day) >= 2:
            dt_min = _hhmm_minutes(str(same_day["hhmm"].iloc[1])) - _hhmm_minutes(str(same_day["hhmm"].iloc[0]))
            use_1m_disamb = dt_min >= 5

    samples: List[Dict[str, Any]] = []
    excluded_incomplete_days = 0
    excluded_cost_invalid_samples = 0
    ambiguous_same_bar_count = 0
    disambiguated_by_1m_count = 0

    for trade_date, day in df.groupby("trade_date", sort=True):
        td_str = str(trade_date)
        hms = day["hhmm"].astype(str).to_numpy()
        if not np.any(hms >= horizon_end_hhmm):
            excluded_incomplete_days += 1
            continue
        valid_cut = np.where(hms <= horizon_end_hhmm)[0]
        if len(valid_cut) == 0 or hms[valid_cut[-1]] < horizon_end_hhmm:
            excluded_incomplete_days += 1
            continue
        cut_pos = int(valid_cut[-1])

        orig_idx = day.index.to_numpy()
        opens = pd.to_numeric(day["open"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        highs = pd.to_numeric(day["high"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        lows = pd.to_numeric(day["low"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        closes = pd.to_numeric(day["close"], errors="coerce").to_numpy(dtype=np.float64)[: cut_pos + 1]
        ts_arr = day["ts"].astype(str).to_numpy()[: cut_pos + 1]
        hms_c = hms[: cut_pos + 1]

        day_open_px = float(opens[0]) if np.isfinite(opens[0]) and opens[0] > 0 else float(closes[0])
        day_close_px = float(closes[-1])
        day_ret_pct = ((day_close_px / day_open_px) - 1.0) * 100.0 if day_open_px > 0 else 0.0
        day_1m = map_1m.get(td_str) if use_1m_disamb else None
        term_px = float(closes[cut_pos])

        for li in range(cut_pos):
            decision_hm = hms_c[li]
            if decision_hm < min_decision_hhmm or decision_hm >= horizon_end_hhmm:
                continue
            src_idx = int(orig_idx[li])
            if not feat_finite[src_idx]:
                continue
            entry_px = float(opens[li + 1])
            if not math.isfinite(entry_px) or entry_px <= 0.0:
                continue

            try:
                barriers = compute_direction_barriers(entry_px, target_net_pct, stop_loss_pct, d, cost_cfg)
            except InvalidCostConfigurationError:
                excluded_cost_invalid_samples += 1
                continue
            tp_px = float(barriers["target_price"])
            sl_px = float(barriers["stop_price"])

            fut_hi = highs[li + 1 :]
            fut_lo = lows[li + 1 :]
            fut_op = opens[li + 1 :]
            if d == DIRECTION_LONG_T:
                tp_mask = fut_hi >= tp_px
                sl_mask = fut_lo <= sl_px
            else:
                tp_mask = fut_lo <= tp_px
                sl_mask = fut_hi >= sl_px

            has_tp = bool(np.any(tp_mask))
            has_sl = bool(np.any(sl_mask))

            if has_tp and not has_sl:
                outcome = "TP_FIRST"
                realized_net = calc_realized_net_pct(entry_px, tp_px, d, cost_cfg)
            elif has_sl and not has_tp:
                outcome = "SL_FIRST"
                s_idx = int(np.argmax(sl_mask))
                sl_fill = min(float(fut_op[s_idx]), sl_px) if d == DIRECTION_LONG_T else max(float(fut_op[s_idx]), sl_px)
                realized_net = calc_realized_net_pct(entry_px, sl_fill, d, cost_cfg)
            elif has_tp and has_sl:
                t_idx = int(np.argmax(tp_mask))
                s_idx = int(np.argmax(sl_mask))
                if t_idx < s_idx:
                    outcome = "TP_FIRST"
                    realized_net = calc_realized_net_pct(entry_px, tp_px, d, cost_cfg)
                elif s_idx < t_idx:
                    outcome = "SL_FIRST"
                    sl_fill = min(float(fut_op[s_idx]), sl_px) if d == DIRECTION_LONG_T else max(float(fut_op[s_idx]), sl_px)
                    realized_net = calc_realized_net_pct(entry_px, sl_fill, d, cost_cfg)
                else:
                    resolved = _disambiguate_same_bar_1m(day_1m, hms_c[li + 1 + t_idx], tp_px, sl_px, d)
                    if resolved == "TP_FIRST":
                        outcome = "TP_FIRST"
                        realized_net = calc_realized_net_pct(entry_px, tp_px, d, cost_cfg)
                        disambiguated_by_1m_count += 1
                    elif resolved == "SL_FIRST":
                        outcome = "SL_FIRST"
                        realized_net = calc_realized_net_pct(entry_px, sl_px, d, cost_cfg)
                        disambiguated_by_1m_count += 1
                    else:
                        outcome = "AMBIGUOUS"
                        realized_net = calc_realized_net_pct(entry_px, sl_px, d, cost_cfg)
                        ambiguous_same_bar_count += 1
            else:
                outcome = "NEITHER"
                realized_net = calc_realized_net_pct(entry_px, term_px, d, cost_cfg)

            samples.append(
                {
                    "trade_date": td_str,
                    "hhmm": decision_hm,
                    "decision_ts": ts_arr[li],
                    "entry_proxy_ts": ts_arr[li + 1],
                    "entry_proxy_price": round(entry_px, 6),
                    "target_price": tp_px,
                    "stop_price": sl_px,
                    # Post-hoc EOD regime label stored solely for OOS regime slicing (never fed to features `x`)
                    "day_return_eod_pct": round(day_ret_pct, 4),
                    "outcome": outcome,
                    "realized_net_pct": float(realized_net),
                    "x": feat_np[src_idx].tolist(),
                }
            )

    if not samples and excluded_cost_invalid_samples > 0:
        raise InvalidCostConfigurationError(
            f"INVALID_COST_CONFIGURATION: 当前止损 ({stop_loss_pct:.3f}%) 在全部历史区间均无法覆盖交易成本与最小 Tick"
        )

    samples.sort(key=lambda row: (row["trade_date"], row["decision_ts"]))
    summary = {
        "n_samples": len(samples),
        "n_days": len({s["trade_date"] for s in samples}),
        "outcome_counts": {name: sum(s["outcome"] == name for s in samples) for name in OUTCOME_NAMES},
        "excluded_incomplete_days": excluded_incomplete_days,
        "excluded_cost_invalid_samples": excluded_cost_invalid_samples,
        "ambiguous_same_bar_samples": ambiguous_same_bar_count,
        "disambiguated_by_1m_samples": disambiguated_by_1m_count,
        "label_source": "OHLCV_NEXT_BAR_OPEN_FIRST_TOUCH_PROXY",
    }
    return samples, summary


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 0.1)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _fit_ovr_logistic(X: np.ndarray, y_idx: np.ndarray) -> Dict[str, Any]:
    """Fit L2-regularized true multinomial softmax regression via L-BFGS-B (unweighted proper scoring)."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    Xs = np.clip((X - mean) / std, -8.0, 8.0)

    n_samples, n_features = Xs.shape
    n_classes = len(OUTCOME_NAMES)
    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    prior = counts / max(1.0, float(n_samples))
    b0 = np.log((counts + 1.0) / (float(n_samples) + n_classes))
    y_oh = np.eye(n_classes, dtype=np.float64)[y_idx]
    l2_alpha = max(50.0, 0.0025 * float(n_samples))

    def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        W = theta[: n_classes * n_features].reshape(n_classes, n_features)
        b = theta[n_classes * n_features :]
        logits = Xs @ W.T + b[None, :]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(n_samples), y_idx], 1e-12, 1.0))))
        reg_w = 0.5 * (l2_alpha / float(n_samples)) * float(np.sum(W * W))
        reg_b = 0.5 * 1e-4 * float(np.sum((b - b0) ** 2))
        diff = (probs - y_oh) / float(n_samples)
        grad_w = diff.T @ Xs + (l2_alpha / float(n_samples)) * W
        grad_b = np.sum(diff, axis=0) + 1e-4 * (b - b0)
        return nll + reg_w + reg_b, np.concatenate([grad_w.ravel(), grad_b])

    theta0 = np.concatenate([np.zeros(n_classes * n_features, dtype=np.float64), b0])
    opt = minimize(_loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-9})
    weights = opt.x[: n_classes * n_features].reshape(n_classes, n_features)
    bias = opt.x[n_classes * n_features :]

    return {
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "class_priors": prior.tolist(),
        "class_counts": {name: int(counts[idx]) for idx, name in enumerate(OUTCOME_NAMES)},
    }


def _predict_logits(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.asarray(model["feature_mean"], dtype=np.float64)
    std = np.asarray(model["feature_std"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = np.asarray(model["bias"], dtype=np.float64)
    Xs = np.clip((X - mean) / np.where(std > 1e-8, std, 1.0), -8.0, 8.0)
    return Xs @ weights.T + bias[None, :]


def _multiclass_log_loss(probabilities: np.ndarray, y_idx: np.ndarray) -> float:
    clipped = np.clip(probabilities, 1e-12, 1.0)
    return float(-np.mean(np.log(clipped[np.arange(len(y_idx)), y_idx])))


def _fit_calibration(logits: np.ndarray, y_idx: np.ndarray) -> Dict[str, Any]:
    """Fit post-hoc temperature scaling on calibration split (conservatively bounded T >= 0.8)."""
    best_temp = 1.0
    best_loss = float("inf")
    for temp in np.linspace(0.8, 3.0, 45):
        loss = _multiclass_log_loss(_softmax(logits, float(temp)), y_idx)
        if loss < best_loss:
            best_loss = loss
            best_temp = float(temp)

    return {
        "temperature": round(best_temp, 4),
        "cal_logit_bias": [0.0] * len(OUTCOME_NAMES),
    }


def _apply_calibration(model: Dict[str, Any], logits: np.ndarray) -> np.ndarray:
    temp = float(model.get("temperature", 1.0) or 1.0)
    cal_bias = np.asarray(model.get("cal_logit_bias") or [0.0] * len(OUTCOME_NAMES), dtype=np.float64)
    return _softmax(logits / max(temp, 0.1) + cal_bias[None, :], 1.0)


def _calibration_ece_tp(probabilities: np.ndarray, y_idx: np.ndarray, bins: int = 8) -> float:
    """ECE specifically on TP_FIRST probability (`index 0`)."""
    p_tp = probabilities[:, 0]
    y_tp = (y_idx == 0).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = max(1, len(y_tp))
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_tp >= lo) & (p_tp < hi if i < bins - 1 else p_tp <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(p_tp[mask]) - np.mean(y_tp[mask])))
    return float(ece)


def _build_tod_prior_map(rows: Sequence[Dict[str, Any]], y_idx: np.ndarray) -> Tuple[Dict[str, List[float]], List[float]]:
    counts: Dict[str, np.ndarray] = {}
    for row, yi in zip(rows, y_idx):
        hm = str(row["hhmm"])
        arr = counts.setdefault(hm, np.ones(len(OUTCOME_NAMES), dtype=np.float64))
        arr[int(yi)] += 1.0
    global_cnt = np.bincount(y_idx, minlength=len(OUTCOME_NAMES)).astype(np.float64) + 1.0
    global_prior = (global_cnt / float(np.sum(global_cnt))).tolist()
    tod_map = {hm: (arr / float(np.sum(arr))).tolist() for hm, arr in counts.items()}
    return tod_map, global_prior


def _fit_neither_payoff_model(train_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit linear conditional net-payoff estimator for NEITHER outcomes using causal state features."""
    neither_rows = [r for r in train_rows if r["outcome"] == "NEITHER"]
    if len(neither_rows) < 25:
        mean_val = float(np.mean([r["realized_net_pct"] for r in neither_rows])) if neither_rows else 0.0
        return {"intercept": mean_val, "coef": [0.0] * len(FEATURE_NAMES), "mean": mean_val, "n": len(neither_rows)}
    Xn = np.asarray([r["x"] for r in neither_rows], dtype=np.float64)
    yn = np.asarray([r["realized_net_pct"] for r in neither_rows], dtype=np.float64)
    mean = np.mean(Xn, axis=0)
    std = np.where(np.std(Xn, axis=0) > 1e-8, np.std(Xn, axis=0), 1.0)
    Xs = np.clip((Xn - mean) / std, -6.0, 6.0)
    X_aug = np.hstack([np.ones((len(Xs), 1), dtype=np.float64), Xs])
    reg = np.diag([0.0] + [100.0] * Xs.shape[1])
    beta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ yn)
    return {
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "intercept": float(beta[0]),
        "coef": beta[1:].tolist(),
        "mean": float(np.mean(yn)),
        "n": len(neither_rows),
    }


def _predict_neither_payoff(neither_model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    if "feature_mean" not in neither_model:
        return np.full(len(X), float(neither_model.get("mean", 0.0)), dtype=np.float64)
    mean = np.asarray(neither_model["feature_mean"], dtype=np.float64)
    std = np.asarray(neither_model["feature_std"], dtype=np.float64)
    coef = np.asarray(neither_model["coef"], dtype=np.float64)
    Xs = np.clip((X - mean) / np.where(std > 1e-8, std, 1.0), -6.0, 6.0)
    raw = float(neither_model["intercept"]) + Xs @ coef
    return np.clip(raw, -5.0, 5.0)


def _evaluate_split_predictions(
    rows: Sequence[Dict[str, Any]],
    probs: np.ndarray,
    tod_map: Dict[str, List[float]],
    global_prior: Sequence[float],
    class_payoffs: Dict[str, float],
    neither_model: Optional[Dict[str, Any]] = None,
    bootstrap_iters: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate OOS probabilities against global + ToD priors, active deciles, regime splits, and day-level bootstrap."""
    y_idx = np.asarray([OUTCOME_NAMES.index(r["outcome"]) for r in rows], dtype=np.int64)
    y_oh = np.eye(len(OUTCOME_NAMES), dtype=np.float64)[y_idx]
    nets = np.asarray([float(r["realized_net_pct"]) for r in rows], dtype=np.float64)
    hms = np.asarray([str(r["hhmm"]) for r in rows])
    days = np.asarray([str(r["trade_date"]) for r in rows])
    day_rets = np.asarray([float(r.get("day_return_eod_pct", 0.0) or 0.0) for r in rows], dtype=np.float64)

    g_mat = np.tile(np.asarray(global_prior, dtype=np.float64), (len(rows), 1))
    tod_mat = np.asarray([tod_map.get(str(hm), list(global_prior)) for hm in hms], dtype=np.float64)

    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    brier_glob = float(np.mean(np.sum((g_mat - y_oh) ** 2, axis=1)))
    brier_tod = float(np.mean(np.sum((tod_mat - y_oh) ** 2, axis=1)))

    ll = _multiclass_log_loss(probs, y_idx)
    ll_glob = _multiclass_log_loss(g_mat, y_idx)
    ll_tod = _multiclass_log_loss(tod_mat, y_idx)

    # Active-hour quantile evaluation (09:45..14:00) using P(TP_FIRST) vs EV
    active = (hms >= "09:45") & (hms <= "14:00")
    p_tp = probs[:, 0]
    active_quantiles: Dict[str, Any] = {}
    if np.sum(active) >= 20:
        p_act = p_tp[active]
        y_act = y_idx[active]
        n_act = nets[active]
        q80 = float(np.quantile(p_act, 0.80))
        q90 = float(np.quantile(p_act, 0.90))
        for label, mask in [
            ("all_active", np.ones(len(p_act), dtype=bool)),
            ("top20_p_tp_first", p_act >= q80),
            ("top10_p_tp_first", p_act >= q90),
        ]:
            cnt = int(np.sum(mask))
            if cnt > 0:
                active_quantiles[label] = {
                    "n_samples": cnt,
                    "tp_first_rate_pct": round(float(np.mean(y_act[mask] == 0) * 100.0), 2),
                    "sl_first_rate_pct": round(float(np.mean(y_act[mask] == 1) * 100.0), 2),
                    "ambiguous_rate_pct": round(float(np.mean(y_act[mask] == 2) * 100.0), 2),
                    "neither_rate_pct": round(float(np.mean(y_act[mask] == 3) * 100.0), 2),
                    "realized_mean_net_pct": round(float(np.mean(n_act[mask])), 4),
                    "mean_pred_p_tp_first_pct": round(float(np.mean(p_act[mask]) * 100.0), 2),
                }

    # Diagnostic conditional EV ranking check (offline only; live /estimate still keeps expected_net_pct=null in Phase 1)
    if neither_model is not None:
        X_rows = np.asarray([r["x"] for r in rows], dtype=np.float64)
        pred_neither = _predict_neither_payoff(neither_model, X_rows)
        diag_ev = (
            probs[:, 0] * float(class_payoffs.get("TP_FIRST", 0.0))
            + probs[:, 1] * float(class_payoffs.get("SL_FIRST", 0.0))
            + probs[:, 2] * float(class_payoffs.get("AMBIGUOUS", 0.0))
            + probs[:, 3] * pred_neither
        )
        if np.sum(active) >= 20:
            ev_act = diag_ev[active]
            q90_ev = float(np.quantile(ev_act, 0.90))
            m_ev = ev_act >= q90_ev
            active_quantiles["top10_diag_ev"] = {
                "n_samples": int(np.sum(m_ev)),
                "tp_first_rate_pct": round(float(np.mean(y_idx[active][m_ev] == 0) * 100.0), 2),
                "realized_mean_net_pct": round(float(np.mean(nets[active][m_ev])), 4),
                "mean_diag_ev_pct": round(float(np.mean(ev_act[m_ev])), 4),
            }

    # Regime breakdown (Up > +1%, Chop [-1%, +1%], Down < -1%)
    regimes: Dict[str, Any] = {}
    for r_name, r_mask in [
        ("UP_GT_1PCT", day_rets > 1.0),
        ("CHOP_ABS_LE_1PCT", (day_rets >= -1.0) & (day_rets <= 1.0)),
        ("DOWN_LT_MINUS_1PCT", day_rets < -1.0),
    ]:
        if np.sum(r_mask) >= 10:
            y_r = y_oh[r_mask]
            b_r = float(np.mean(np.sum((probs[r_mask] - y_r) ** 2, axis=1)))
            bt_r = float(np.mean(np.sum((tod_mat[r_mask] - y_r) ** 2, axis=1)))
            regimes[r_name] = {
                "n_samples": int(np.sum(r_mask)),
                "brier_skill_vs_tod_pct": round((1.0 - b_r / bt_r) * 100.0 if bt_r > 0 else 0.0, 2),
                "tp_first_rate_pct": round(float(np.mean(y_idx[r_mask] == 0) * 100.0), 2),
                "realized_mean_net_pct": round(float(np.mean(nets[r_mask])), 4),
            }

    # Day-level block bootstrap CI across OOS days
    unique_oos_days = sorted({str(d) for d in days})
    bootstrap_summary: Dict[str, Any] = {"n_days": len(unique_oos_days), "n_boot": 0}
    if len(unique_oos_days) >= 10 and bootstrap_iters > 0:
        day_to_idx = [np.where(days == ud)[0] for ud in unique_oos_days]
        rng = np.random.default_rng(seed)
        bs_skills: List[float] = []
        bs_ll_skills: List[float] = []
        for _ in range(bootstrap_iters):
            pick = rng.integers(0, len(day_to_idx), size=len(day_to_idx))
            idx = np.concatenate([day_to_idx[p] for p in pick])
            bf = float(np.mean(np.sum((probs[idx] - y_oh[idx]) ** 2, axis=1)))
            bt = float(np.mean(np.sum((tod_mat[idx] - y_oh[idx]) ** 2, axis=1)))
            lf = _multiclass_log_loss(probs[idx], y_idx[idx])
            lt = _multiclass_log_loss(tod_mat[idx], y_idx[idx])
            bs_skills.append((1.0 - bf / bt) * 100.0 if bt > 0 else 0.0)
            bs_ll_skills.append((1.0 - lf / lt) * 100.0 if lt > 0 else 0.0)
        bootstrap_summary = {
            "n_days": len(unique_oos_days),
            "n_boot": bootstrap_iters,
            "brier_skill_vs_tod_p05": round(float(np.quantile(bs_skills, 0.05)), 2),
            "brier_skill_vs_tod_p50": round(float(np.quantile(bs_skills, 0.50)), 2),
            "brier_skill_vs_tod_p95": round(float(np.quantile(bs_skills, 0.95)), 2),
            "pct_boot_positive_brier_vs_tod": round(float(np.mean(np.asarray(bs_skills) > 0.0) * 100.0), 1),
            "logloss_skill_vs_tod_p05": round(float(np.quantile(bs_ll_skills, 0.05)), 2),
            "logloss_skill_vs_tod_p50": round(float(np.quantile(bs_ll_skills, 0.50)), 2),
            "logloss_skill_vs_tod_p95": round(float(np.quantile(bs_ll_skills, 0.95)), 2),
        }

    return {
        "n_samples": len(rows),
        "n_days": len(unique_oos_days),
        "start_date": min(unique_oos_days),
        "end_date": max(unique_oos_days),
        "class_counts": {name: int(np.sum(y_idx == idx)) for idx, name in enumerate(OUTCOME_NAMES)},
        "multiclass_brier": round(brier, 6),
        "multiclass_brier_prior": round(brier_glob, 6),
        "multiclass_brier_tod_prior": round(brier_tod, 6),
        "brier_skill_pct_vs_train_prior": round((1.0 - brier / brier_glob) * 100.0 if brier_glob > 0 else 0.0, 2),
        "brier_skill_pct_vs_tod_prior": round((1.0 - brier / brier_tod) * 100.0 if brier_tod > 0 else 0.0, 2),
        "multiclass_log_loss": round(ll, 6),
        "multiclass_log_loss_prior": round(ll_glob, 6),
        "multiclass_log_loss_tod_prior": round(ll_tod, 6),
        "log_loss_skill_pct_vs_train_prior": round((1.0 - ll / ll_glob) * 100.0 if ll_glob > 0 else 0.0, 2),
        "log_loss_skill_pct_vs_tod_prior": round((1.0 - ll / ll_tod) * 100.0 if ll_tod > 0 else 0.0, 2),
        "tp_first_ece_pct": round(_calibration_ece_tp(probs, y_idx) * 100.0, 2),
        "active_window_quantiles": active_quantiles,
        "regime_breakdown": regimes,
        "day_block_bootstrap": bootstrap_summary,
    }


def _run_rolling_dev_folds(
    dev_samples: Sequence[Dict[str, Any]],
    dev_days: Sequence[str],
    n_folds: int = 4,
) -> List[Dict[str, Any]]:
    """Chronological expanding-window WF OOS stability check strictly inside development days."""
    n_days = len(dev_days)
    if n_days < 40:
        return []
    init_tr = max(20, int(n_days * 0.45))
    cal_span = max(8, int(n_days * 0.12))
    rem = n_days - init_tr - cal_span
    test_span = max(10, rem // max(1, n_folds))
    if test_span < 8:
        return []

    folds: List[Dict[str, Any]] = []
    for k in range(n_folds):
        tr_end = init_tr + k * test_span
        cal_end = tr_end + cal_span
        te_end = min(n_days, cal_end + test_span)
        if te_end - cal_end < 6:
            break
        tr_d = set(dev_days[:tr_end])
        cal_d = set(dev_days[tr_end:cal_end])
        te_d = set(dev_days[cal_end:te_end])
        tr = [s for s in dev_samples if s["trade_date"] in tr_d]
        cal = [s for s in dev_samples if s["trade_date"] in cal_d]
        te = [s for s in dev_samples if s["trade_date"] in te_d]
        if len(tr) < 40 or len(cal) < 20 or len(te) < 20:
            continue

        X_tr = np.asarray([s["x"] for s in tr], dtype=np.float64)
        y_tr = np.asarray([OUTCOME_NAMES.index(s["outcome"]) for s in tr], dtype=np.int64)
        X_cal = np.asarray([s["x"] for s in cal], dtype=np.float64)
        y_cal = np.asarray([OUTCOME_NAMES.index(s["outcome"]) for s in cal], dtype=np.int64)
        X_te = np.asarray([s["x"] for s in te], dtype=np.float64)

        fitted = _fit_ovr_logistic(X_tr, y_tr)
        cal_params = _fit_calibration(_predict_logits(fitted, X_cal), y_cal)
        fitted.update(cal_params)
        p_te = _apply_calibration(fitted, _predict_logits(fitted, X_te))
        tod_map, glob_p = _build_tod_prior_map(tr, y_tr)
        class_payoffs = {
            name: float(np.mean([s["realized_net_pct"] for s in tr if s["outcome"] == name]))
            if any(s["outcome"] == name for s in tr)
            else 0.0
            for name in OUTCOME_NAMES
        }
        fold_metrics = _evaluate_split_predictions(te, p_te, tod_map, glob_p, class_payoffs, bootstrap_iters=0)
        folds.append({"fold": k + 1, **fold_metrics})
    return folds


def train_probability_model(
    samples: Sequence[Dict[str, Any]],
    *,
    asset_secid: str,
    direction: str,
    timeframe: str,
    target_net_pct: float,
    stop_loss_pct: float,
    horizon_end_hhmm: str,
    sample_summary: Optional[Dict[str, Any]] = None,
    isolate_unblinded_holdout: bool = True,
) -> Dict[str, Any]:
    """Fit and validate separate LONG_T / REVERSE_T target-probability model with holdout isolation."""
    d = normalize_direction(direction)
    if len(samples) < 120:
        raise ValueError(f"可用训练样本不足 ({len(samples)} < 120)，请扩大回补周期")

    ordered = sorted(samples, key=lambda row: (row["trade_date"], row["decision_ts"]))
    all_days = sorted({str(row["trade_date"]) for row in ordered})
    pre_holdout_days = [day for day in all_days if day < UNBLINDED_HOLDOUT_START]
    holdout_days = [day for day in all_days if day >= UNBLINDED_HOLDOUT_START]

    use_isolated = bool(isolate_unblinded_holdout and len(pre_holdout_days) >= 30 and len(holdout_days) > 0)
    dev_days = pre_holdout_days if use_isolated else all_days
    dev_day_set = set(dev_days)
    dev_samples = [s for s in ordered if s["trade_date"] in dev_day_set]
    unblinded_samples = [s for s in ordered if s["trade_date"] >= UNBLINDED_HOLDOUT_START] if use_isolated else []

    if len(dev_days) < 10:
        raise ValueError("开发集交易日不足 (至少需要 10 个完整交易日)")

    train_end = max(5, int(len(dev_days) * 0.60))
    cal_end = max(train_end + 2, int(len(dev_days) * 0.80))
    if cal_end >= len(dev_days):
        raise ValueError("校准后样本不足，无法形成独立开发样本外测试集")

    train_days = set(dev_days[:train_end])
    cal_days = set(dev_days[train_end:cal_end])
    test_days = set(dev_days[cal_end:])

    train_rows = [s for s in dev_samples if s["trade_date"] in train_days]
    cal_rows = [s for s in dev_samples if s["trade_date"] in cal_days]
    test_rows = [s for s in dev_samples if s["trade_date"] in test_days]
    if not train_rows or not cal_rows or not test_rows:
        raise ValueError("训练/校准/开发OOS切分存在空分组")

    X_train = np.asarray([s["x"] for s in train_rows], dtype=np.float64)
    y_train = np.asarray([OUTCOME_NAMES.index(s["outcome"]) for s in train_rows], dtype=np.int64)
    X_cal = np.asarray([s["x"] for s in cal_rows], dtype=np.float64)
    y_cal = np.asarray([OUTCOME_NAMES.index(s["outcome"]) for s in cal_rows], dtype=np.int64)
    X_test = np.asarray([s["x"] for s in test_rows], dtype=np.float64)

    fitted = _fit_ovr_logistic(X_train, y_train)
    cal_logits = _predict_logits(fitted, X_cal)
    cal_params = _fit_calibration(cal_logits, y_cal)
    fitted.update(cal_params)
    cal_prob = _apply_calibration(fitted, cal_logits)

    tod_map, global_prior = _build_tod_prior_map(train_rows, y_train)
    class_payoffs: Dict[str, float] = {}
    for name in OUTCOME_NAMES:
        vals = [float(s["realized_net_pct"]) for s in train_rows if s["outcome"] == name]
        class_payoffs[name] = float(np.mean(vals)) if vals else 0.0
    neither_model = _fit_neither_payoff_model(train_rows)

    test_prob = _apply_calibration(fitted, _predict_logits(fitted, X_test))
    test_metrics = _evaluate_split_predictions(
        test_rows,
        test_prob,
        tod_map,
        global_prior,
        class_payoffs,
        neither_model=neither_model,
        bootstrap_iters=400,
    )
    rolling_folds = _run_rolling_dev_folds(dev_samples, dev_days, n_folds=4)

    unblinded_diagnostic: Optional[Dict[str, Any]] = None
    if len(unblinded_samples) >= 30:
        X_unb = np.asarray([s["x"] for s in unblinded_samples], dtype=np.float64)
        p_unb = _apply_calibration(fitted, _predict_logits(fitted, X_unb))
        unblinded_diagnostic = {
            "evaluation_role": "UNBLINDED_HISTORICAL_DIAGNOSTIC_ONLY",
            **_evaluate_split_predictions(
                unblinded_samples,
                p_unb,
                tod_map,
                global_prior,
                class_payoffs,
                neither_model=neither_model,
                bootstrap_iters=400,
            ),
        }

    return {
        "model_version": MODEL_VERSION,
        "model_name": "LONG_T_MODEL" if d == DIRECTION_LONG_T else "REVERSE_T_MODEL",
        "model_type": "four_outcome_multinomial_softmax_temp_scaled",
        "asset_secid": asset_secid,
        "direction": d,
        "timeframe": timeframe,
        "target_net_pct": float(target_net_pct),
        "stop_loss_pct": float(stop_loss_pct),
        "horizon_end_hhmm": horizon_end_hhmm,
        "feature_names": list(FEATURE_NAMES),
        "outcome_names": list(OUTCOME_NAMES),
        **fitted,
        "class_payoff_mean_pct": class_payoffs,
        "neither_payoff_model": neither_model,
        "tod_prior_map": tod_map,
        "global_prior": global_prior,
        "validation_governance": {
            "unblinded_holdout_start": UNBLINDED_HOLDOUT_START,
            "holdout_isolated": use_isolated,
            "development_range": [dev_days[0], dev_days[-1]],
            "unblinded_diagnostic_range": [holdout_days[0], holdout_days[-1]] if use_isolated else None,
            "forward_observation_status": "READY_SHADOW_ONLY",
        },
        "train": {
            "n_samples": len(train_rows),
            "n_days": len(train_days),
            "start_date": min(train_days),
            "end_date": max(train_days),
            "class_counts": fitted["class_counts"],
        },
        "calibration": {
            "n_samples": len(cal_rows),
            "n_days": len(cal_days),
            "start_date": min(cal_days),
            "end_date": max(cal_days),
            "temperature": fitted["temperature"],
            "cal_logit_bias": fitted["cal_logit_bias"],
            "multiclass_log_loss": round(_multiclass_log_loss(cal_prob, y_cal), 6),
        },
        "test_metrics": test_metrics,
        "rolling_dev_oos_folds": rolling_folds,
        "unblinded_diagnostic": unblinded_diagnostic,
        "sample_summary": sample_summary or {},
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "label_source": "OHLCV_NEXT_BAR_OPEN_FIRST_TOUCH_PROXY",
        "deployment_status": "SHADOW_ONLY",
        "note": "Probability estimates OHLCV first-touch proxy only; not L2 queue fill probability and never triggers auto-orders.",
    }


def score_probability_model(model: Dict[str, Any], feature_vector: Sequence[float]) -> Dict[str, Any]:
    """Score one causal feature vector into 0..1 outcome probabilities (Phase 1 keeps expected_net_pct=null)."""
    x = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
    if x.shape[1] != len(FEATURE_NAMES) or not np.all(np.isfinite(x)):
        raise ValueError("实时特征向量维度或数值无效")
    logits = _predict_logits(model, x)
    probs = _apply_calibration(model, logits)[0]
    p_map = {name: float(probs[idx]) for idx, name in enumerate(OUTCOME_NAMES)}

    neither_model = model.get("neither_payoff_model")
    class_payoffs = model.get("class_payoff_mean_pct") or {}
    if neither_model is not None:
        pred_neither = float(_predict_neither_payoff(neither_model, x)[0])
    else:
        pred_neither = float(class_payoffs.get("NEITHER", 0.0))
    diag_ev = (
        p_map["TP_FIRST"] * float(class_payoffs.get("TP_FIRST", 0.0))
        + p_map["SL_FIRST"] * float(class_payoffs.get("SL_FIRST", 0.0))
        + p_map["AMBIGUOUS"] * float(class_payoffs.get("AMBIGUOUS", 0.0))
        + p_map["NEITHER"] * pred_neither
    )

    return {
        "p_tp_first": round(p_map["TP_FIRST"], 4),
        "p_sl_first": round(p_map["SL_FIRST"], 4),
        "p_ambiguous": round(p_map["AMBIGUOUS"], 4),
        "p_neither": round(p_map["NEITHER"], 4),
        # Explicitly nulled per V1.1 Phase-1 safety decision until EV calibration earns positive out-of-sample rank lift
        "expected_net_pct": None,
        "diagnostic_ev_pct": round(float(diag_ev), 4),
    }


def _model_id(
    asset_secid: str,
    direction: str,
    timeframe: str,
    target_net_pct: float,
    stop_loss_pct: float,
    horizon_end_hhmm: str,
) -> str:
    asset = "".join(ch if ch.isalnum() else "_" for ch in asset_secid)
    d = normalize_direction(direction)
    tp_bps = int(round(float(target_net_pct) * 100.0))
    sl_bps = int(round(float(stop_loss_pct) * 100.0))
    cutoff = horizon_end_hhmm.replace(":", "")
    return f"{asset}_{d}_{timeframe}_tp{tp_bps}bp_sl{sl_bps}bp_{cutoff}"


def _model_path(storage: QuantStorage, model_id: str) -> Path:
    root = Path(storage.db_path).parent / "target_probability_models"
    return root / f"{model_id}.json"


def _load_sector_context(
    storage: QuantStorage,
    bars: pd.DataFrame,
    timeframe: str,
    cache: Optional[Dict[Tuple[Any, ...], Tuple[Optional[pd.DataFrame], Optional[str], float]]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load existing blended Gold/Copper and HS300 context without fabricating missing history."""
    try:
        cfg = storage.get_active_config()
        gold_weight = float(cfg.get("strategy", {}).get("gold_weight", 0.45))
        last_ts = str(bars["ts"].iloc[-1]) if not bars.empty else ""
        cache_key = (str(storage.db_path), timeframe, len(bars), last_ts, round(gold_weight, 4))
        if cache is not None and cache_key in cache:
            sec_cached, err_cached, ts_cached = cache[cache_key]
            if (time.monotonic() - ts_cached) <= _SECTOR_CACHE_TTL_SEC:
                return sec_cached, err_cached
        sector = build_synced_sector_series(storage, bars, timeframe, gold_weight=gold_weight)
        if cache is not None:
            cache.clear()
            cache[cache_key] = (sector, None, time.monotonic())
        return sector, None
    except Exception as exc:
        logger.warning("Target-probability cross-market context unavailable: %s", exc)
        return None, str(exc)


def _validate_horizon_boundary(timeframe: str, horizon_end_hhmm: str) -> None:
    if timeframe == "5m" and _hhmm_minutes(horizon_end_hhmm) % 5 != 0:
        raise HTTPException(status_code=422, detail="5m 周期的 horizon_end_hhmm 必须落在 5 分钟边界")
    hm = _hhmm_minutes(horizon_end_hhmm)
    if (11 * 60 + 30) < hm < (13 * 60):
        raise HTTPException(status_code=422, detail="horizon_end_hhmm 不可落在午休时段 (11:31~12:59)")


def build_target_probability_router(storage: QuantStorage) -> APIRouter:
    """Create API routes bound to QuantStorage (V1.1 dual-direction · SHADOW_ONLY)."""
    router = APIRouter(prefix="/api/target-probability", tags=["target-probability"])
    sector_cache: Dict[Tuple[Any, ...], Tuple[Optional[pd.DataFrame], Optional[str], float]] = {}

    @router.post("/train")
    def train_target_probability(req: TargetProbabilityTrainRequest) -> Dict[str, Any]:
        if req.asset_secid != TARGET_ASSET.secid:
            raise HTTPException(status_code=422, detail=f"V1.1 暂只支持主标的 {TARGET_ASSET.secid}")
        _validate_horizon_boundary(req.timeframe, req.horizon_end_hhmm)

        bars = storage.load_bars(req.asset_secid, req.timeframe, limit_days=req.lookback_days or None)
        if bars.empty:
            raise HTTPException(status_code=404, detail="数据库中没有该标的的分钟线，请先执行历史数据回补")
        bars_1m = storage.load_bars(req.asset_secid, "1m") if req.timeframe == "5m" else None

        sector, sector_error = _load_sector_context(storage, bars, req.timeframe)
        try:
            features = build_feature_frame(bars, sector, req.horizon_end_hhmm)
            cost_cfg = AccountCostConfig.from_dict(storage.get_active_config()["account"])
            samples, summary = build_labeled_samples(
                bars,
                features,
                req.target_net_pct,
                req.stop_loss_pct,
                req.horizon_end_hhmm,
                cost_cfg,
                direction=req.direction,
                bars_1m=bars_1m,
            )
            if sector is not None and not sector.empty:
                summary["feature_coverage_pct"] = {
                    "sector": round(float(sector.get("sector_available", pd.Series(dtype=bool)).astype(bool).mean() * 100.0), 2),
                    "hs300": round(float(sector.get("hs300_available", pd.Series(dtype=bool)).astype(bool).mean() * 100.0), 2),
                }
            else:
                summary["feature_coverage_pct"] = {"sector": 0.0, "hs300": 0.0}

            model = train_probability_model(
                samples,
                asset_secid=req.asset_secid,
                direction=req.direction,
                timeframe=req.timeframe,
                target_net_pct=req.target_net_pct,
                stop_loss_pct=req.stop_loss_pct,
                horizon_end_hhmm=req.horizon_end_hhmm,
                sample_summary=summary,
                isolate_unblinded_holdout=req.isolate_unblinded_holdout,
            )
        except InvalidCostConfigurationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Target-probability V1.1 training failed")
            raise HTTPException(status_code=500, detail=f"训练失败: {exc}") from exc

        mid = _model_id(
            req.asset_secid,
            req.direction,
            req.timeframe,
            req.target_net_pct,
            req.stop_loss_pct,
            req.horizon_end_hhmm,
        )
        path = _model_path(storage, mid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)

        warnings = [
            "历史标签采用 OHLCV 次根开盘入场与同K线优先次序代理（含1m消歧），非真实 L2 盘口排队成交概率。",
            "商品期货历史分钟序列尚未接入模型；实时快照不能替代历史多折验证。",
            "当前阶段模型固定 SHADOW_ONLY 且实时 expected_net_pct 默认留空，不产生自动下单指令。",
        ]
        if sector_error:
            warnings.append(f"板块/沪深300上下文不可用，本次以缺失标志训练: {sector_error}")

        return {
            "model_id": path.stem,
            "model_name": model["model_name"],
            "model_path": str(path),
            "direction": model["direction"],
            "deployment_status": model["deployment_status"],
            "validation_governance": model["validation_governance"],
            "train": model["train"],
            "calibration": model["calibration"],
            "test_metrics": model["test_metrics"],
            "rolling_dev_oos_folds": model["rolling_dev_oos_folds"],
            "unblinded_diagnostic": model["unblinded_diagnostic"],
            "sample_summary": summary,
            "warnings": warnings,
        }

    @router.get("/estimate")
    def estimate_target_probability(
        direction: Literal["LONG_T", "REVERSE_T"] = Query(default=DIRECTION_LONG_T),
        target_net_pct: float = Query(default=0.5, gt=0.02, le=3.0),
        stop_loss_pct: float = Query(default=0.5, gt=0.02, le=3.0),
        horizon_end_hhmm: str = Query(default="14:50", pattern=_HORIZON_PATTERN),
        timeframe: str = Query(default="5m", pattern=r"^(1m|5m)$"),
        entry_price: Optional[float] = Query(default=None, gt=0.0),
    ) -> Dict[str, Any]:
        d = normalize_direction(direction)
        _validate_horizon_boundary(timeframe, horizon_end_hhmm)
        mid = _model_id(TARGET_ASSET.secid, d, timeframe, target_net_pct, stop_loss_pct, horizon_end_hhmm)
        path = _model_path(storage, mid)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"未找到对应 {d} 参数的已训练模型 ({mid})，请先调用 /train")

        try:
            model = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail=f"模型文件读取失败: {exc}") from exc

        bars = storage.load_bars(TARGET_ASSET.secid, timeframe, limit_days=30)
        if bars.empty:
            raise HTTPException(status_code=404, detail="没有可用于实时估计的分钟数据")
        session = get_market_session_info()
        closed_mask = [
            is_bar_closed(str(row.trade_date), str(row.hhmm), timeframe, session)
            for row in bars.itertuples(index=False)
        ]
        closed_bars = bars.loc[closed_mask].copy().reset_index(drop=True)
        if closed_bars.empty:
            raise HTTPException(status_code=409, detail="当前尚无已收盘分钟线，暂不能形成有效预测")

        last_row = closed_bars.iloc[-1]
        as_of_date = str(last_row["trade_date"])
        as_of_hhmm = str(last_row["hhmm"])
        as_of_ts = str(last_row["ts"])

        snapshots = storage.get_asset_snapshots()
        snap = snapshots.get(TARGET_ASSET.secid) or {}
        if entry_price is not None:
            ref_price = float(entry_price)
            price_source = "request_entry_price"
        elif snap.get("last_price") is not None and float(snap["last_price"]) > 0:
            ref_price = float(snap["last_price"])
            price_source = "latest_quote_last_price_proxy"
        else:
            ref_price = float(last_row["close"])
            price_source = "latest_closed_bar_close"

        cost_cfg = AccountCostConfig.from_dict(storage.get_active_config()["account"])

        try:
            barriers = compute_direction_barriers(ref_price, target_net_pct, stop_loss_pct, d, cost_cfg)
        except InvalidCostConfigurationError as exc:
            return {
                "direction": d,
                "entry_price": round(ref_price, 4),
                "target_price": None,
                "stop_price": None,
                "p_tp_first": None,
                "p_sl_first": None,
                "p_ambiguous": None,
                "p_neither": None,
                "expected_net_pct": None,
                "status": "INVALID_COST_CONFIGURATION",
                "asset_secid": TARGET_ASSET.secid,
                "model_id": mid,
                "as_of_bar_ts": as_of_ts,
                "horizon_end_hhmm": horizon_end_hhmm,
                "warnings": [str(exc)],
            }

        # Cutoff expiration check: latest closed bar reached/passed horizon OR live session clock passed horizon
        session_today = str(session.get("today") or "")
        session_hm = str(session.get("hhmm") or "00:00")
        is_expired = (as_of_hhmm >= horizon_end_hhmm) or (
            as_of_date == session_today and session_hm >= horizon_end_hhmm
        )
        if is_expired:
            return {
                "direction": d,
                "entry_price": barriers["entry_price"],
                "target_price": None,
                "stop_price": None,
                "p_tp_first": None,
                "p_sl_first": None,
                "p_ambiguous": None,
                "p_neither": None,
                "expected_net_pct": None,
                "status": "EXPIRED",
                "asset_secid": TARGET_ASSET.secid,
                "model_id": mid,
                "as_of_bar_ts": as_of_ts,
                "horizon_end_hhmm": horizon_end_hhmm,
                "warnings": [f"当前观察时点 ({as_of_hhmm}) 已到达或超过预测截止时间 ({horizon_end_hhmm})，返回 EXPIRED 且概率置空。"],
            }

        sector, sector_error = _load_sector_context(storage, closed_bars, timeframe, cache=sector_cache)
        try:
            features = build_feature_frame(closed_bars, sector, horizon_end_hhmm)
            feature_vector = features.iloc[-1].to_numpy(dtype=np.float64)
            score = score_probability_model(model, feature_vector)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        test_metrics = model.get("test_metrics") or {}
        tod_skill = float(test_metrics.get("brier_skill_pct_vs_tod_prior", 0.0) or 0.0)
        train_counts = model.get("class_counts") or {}
        test_counts = test_metrics.get("class_counts") or {}
        class_coverage_ok = all(int(train_counts.get(name, 0)) >= 5 and int(test_counts.get(name, 0)) >= 5 for name in OUTCOME_NAMES)
        reliability = (
            "TEST_BETTER_THAN_TOD_PRIOR"
            if tod_skill > 0.0 and int(test_metrics.get("n_samples", 0)) >= 100 and class_coverage_ok
            else "NOT_ESTABLISHED"
        )

        return {
            "direction": d,
            "entry_price": barriers["entry_price"],
            "target_price": barriers["target_price"],
            "stop_price": barriers["stop_price"],
            "p_tp_first": score["p_tp_first"],
            "p_sl_first": score["p_sl_first"],
            "p_ambiguous": score["p_ambiguous"],
            "p_neither": score["p_neither"],
            "expected_net_pct": score["expected_net_pct"],
            "status": "SHADOW_ONLY",
            "model_id": mid,
            "model_name": model.get("model_name"),
            "asset_secid": TARGET_ASSET.secid,
            "as_of_bar_ts": as_of_ts,
            "entry_price_source": price_source,
            "target_net_pct": target_net_pct,
            "stop_loss_pct": stop_loss_pct,
            "round_trip_cost_pct": barriers["round_trip_cost_pct"],
            "horizon_end_hhmm": horizon_end_hhmm,
            "tick_valid": bool(
                is_valid_tick_price(barriers["target_price"], cost_cfg.tick_size)
                and is_valid_tick_price(barriers["stop_price"], cost_cfg.tick_size)
            ),
            "reliability_status": reliability,
            "test_metrics": test_metrics,
            "validation_governance": model.get("validation_governance"),
            "label_source": model.get("label_source"),
            "warnings": [
                "entry_price 若来自快照/收盘价，不代表真实盘口可立即成交价。",
                "概率仅反映历史 OHLCV 首触次序代理，未包含盘口深度与排队成交不确定性。",
                "AMBIGUOUS 表示同根 K 线同时触及止盈止损且无更细 1m 消歧，不可视作止盈。",
            ] + ([f"板块/沪深300上下文不可用: {sector_error}"] if sector_error else []),
        }

    @router.get("/models")
    def list_target_probability_models() -> Dict[str, Any]:
        root = Path(storage.db_path).parent / "target_probability_models"
        if not root.exists():
            return {"models": []}
        rows = []
        for file in sorted(root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                meta = json.loads(file.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "model_id": file.stem,
                        "model_name": meta.get("model_name"),
                        "asset_secid": meta.get("asset_secid"),
                        "direction": meta.get("direction"),
                        "timeframe": meta.get("timeframe"),
                        "target_net_pct": meta.get("target_net_pct"),
                        "stop_loss_pct": meta.get("stop_loss_pct"),
                        "horizon_end_hhmm": meta.get("horizon_end_hhmm"),
                        "trained_at": meta.get("trained_at"),
                        "test_metrics": meta.get("test_metrics"),
                        "validation_governance": meta.get("validation_governance"),
                        "deployment_status": meta.get("deployment_status"),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue
        return {"models": rows}

    return router
