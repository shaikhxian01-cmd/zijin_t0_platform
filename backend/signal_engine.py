"""Unified T+0 signal engine shared identically by live monitor, simulator, and Walk-Forward trainer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.config import AccountCostConfig, T0StrategyParams


def normalize_params_for_timeframe(params: T0StrategyParams, target_tf: str) -> T0StrategyParams:
    """Return a strategy param copy bound to `target_tf` while preserving canonical 5m bar units."""
    tf = "1m" if str(target_tf) == "1m" else "5m"
    if params.timeframe == tf:
        return params
    return T0StrategyParams(**{**params.to_dict(), "timeframe": tf})


def round_trip_cost_rate(price: float, cost_cfg: AccountCostConfig) -> float:
    """Exact round-trip friction rate: commissions + sell stamp duty + transfer + two-way slippage."""
    if price <= 0:
        return 0.002
    slip_rate = (2.0 * cost_cfg.slippage_ticks * cost_cfg.tick_size) / price
    min_comm_rate = max(0.0, (2.0 * cost_cfg.min_commission_rmb) / max(1.0, cost_cfg.t_shares_per_trade * price))
    comm_rate = max((2.0 * cost_cfg.commission_bps) / 10000.0, min_comm_rate)
    other_rate = (cost_cfg.stamp_duty_bps + 2.0 * cost_cfg.transfer_fee_bps) / 10000.0
    return comm_rate + other_rate + slip_rate


def _build_regime_entry(
    cp: Any,
    m5: Any,
    m20: Any,
    m60: Any,
    rsi: float,
    r1: float,
    r3: float,
) -> Dict[str, Any]:
    """Construct a single daily trend regime entry from strictly lagged metrics."""
    if pd.isna(cp) or pd.isna(m20) or float(m20) <= 0:
        return {
            "score": 0.0,
            "label": "震荡均衡",
            "rsi14": 50.0,
            "bias_pct": 0.0,
            "ma60_bias_pct": 0.0,
            "ma60_shield": False,
            "prev_close": float(cp) if pd.notna(cp) else np.nan,
            "prev_ret_1": r1,
            "prev_ret_3": r3,
        }
    bias20 = (float(cp) / float(m20) - 1.0) * 100.0
    ma60_bias = ((float(cp) / float(m60) - 1.0) * 100.0) if (pd.notna(m60) and float(m60) > 0) else 0.0
    ma60_shield = bool((ma60_bias < -8.0 and bias20 < -4.0) or (ma60_bias > 28.0 and bias20 < 0.0))
    trend_dir = 1.0 if (pd.notna(m5) and float(m5) > float(m20)) else -1.0
    raw_score = float(np.clip(bias20 / 4.0 + 0.35 * trend_dir + (rsi - 50.0) / 40.0, -1.0, 1.0))
    label = "多头偏正T" if raw_score >= 0.30 else ("空头偏反T" if raw_score <= -0.30 else "震荡均衡")
    return {
        "score": round(raw_score, 3),
        "label": label,
        "rsi14": round(rsi, 1),
        "bias_pct": round(float(bias20), 2),
        "ma60_bias_pct": round(float(ma60_bias), 2),
        "ma60_shield": ma60_shield,
        "prev_close": float(cp),
        "prev_ret_1": r1,
        "prev_ret_3": r3,
    }


def _prepare_daily_regime_series(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    df = daily_df.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).copy()
    closes = df["close"].astype(float)
    ma5 = closes.rolling(5, min_periods=2).mean()
    ma20 = closes.rolling(20, min_periods=5).mean()
    ma60 = closes.rolling(60, min_periods=20).mean()
    ret1 = closes.pct_change() * 100.0
    ret3 = closes.pct_change(3) * 100.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=5).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=5).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)
    return df, closes, ma5, ma20, ma60, rsi14, ret1, ret3


def compute_daily_regime_map(daily_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Compute strictly T-1 lagged daily trend regime & prior multi-day returns (zero lookahead)."""
    if daily_df is None or daily_df.empty:
        return {}
    df, closes, ma5, ma20, ma60, rsi14, ret1, ret3 = _prepare_daily_regime_series(daily_df)

    c_prev = closes.shift(1)
    ma5_prev = ma5.shift(1)
    ma20_prev = ma20.shift(1)
    ma60_prev = ma60.shift(1)
    rsi_prev = rsi14.shift(1).fillna(50.0)
    ret1_prev = ret1.shift(1)
    ret3_prev = ret3.shift(1)

    out: Dict[str, Dict[str, Any]] = {}
    for i, d in enumerate(df["trade_date"].tolist()):
        r1 = float(ret1_prev.iloc[i]) if pd.notna(ret1_prev.iloc[i]) else np.nan
        r3 = float(ret3_prev.iloc[i]) if pd.notna(ret3_prev.iloc[i]) else np.nan
        out[d] = _build_regime_entry(c_prev.iloc[i], ma5_prev.iloc[i], ma20_prev.iloc[i], ma60_prev.iloc[i], float(rsi_prev.iloc[i]), r1, r3)
    return out


def extend_regime_map_for_intraday(
    daily_df: pd.DataFrame,
    target_dates: List[str],
    base_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Bridge live intraday dates not yet archived in `1d` using the latest closed daily bar as strict T-1."""
    out = dict(base_map) if base_map is not None else compute_daily_regime_map(daily_df)
    if daily_df is None or daily_df.empty or not target_dates:
        return out
    df, closes, ma5, ma20, ma60, rsi14, ret1, ret3 = _prepare_daily_regime_series(daily_df)
    last_daily_date = str(df["trade_date"].iloc[-1])
    live_entry = _build_regime_entry(
        closes.iloc[-1],
        ma5.iloc[-1],
        ma20.iloc[-1],
        ma60.iloc[-1],
        float(rsi14.iloc[-1]),
        float(ret1.iloc[-1]) if pd.notna(ret1.iloc[-1]) else np.nan,
        float(ret3.iloc[-1]) if pd.notna(ret3.iloc[-1]) else np.nan,
    )
    for d in set(str(x) for x in target_dates):
        if d not in out and d > last_daily_date:
            out[d] = dict(live_entry)
    return out


def _hhmm_to_5m_bucket(hhmm: str) -> str:
    """Map an A-share 1m HH:MM timestamp to its containing 5m bucket (09:30/09:31..09:35 -> 09:35)."""
    try:
        hh, mm = int(hhmm[:2]), int(hhmm[3:5])
    except Exception:
        return hhmm
    mins = hh * 60 + mm
    if mins == 9 * 60 + 30:
        bmin = 9 * 60 + 35
    elif mins == 13 * 60:
        bmin = 13 * 60 + 5
    else:
        bmin = ((mins + 4) // 5) * 5
    return f"{bmin // 60:02d}:{bmin % 60:02d}"


def compute_tod_volume_baseline(
    df: pd.DataFrame,
    lookback_days: int = 10,
    fallback_5m_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """
    Compute Time-of-Day normalized volume baseline per bar:
    - Excludes 09:30 call-auction spike from intraday fallback averages.
    - Uses trailing `lookback_days` mean at exact same `hhmm` (strictly shifted by 1 day).
    - When 1m archive lacks trailing days, falls back to historical 5m ToD baseline / 5.0.
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64)

    vols = df["volume_hands"].to_numpy(dtype=np.float64)
    dates = df["trade_date"].to_numpy()
    hhmms = df["hhmm"].to_numpy()

    temp = pd.DataFrame({"trade_date": dates, "hhmm": hhmms, "vol": vols})
    temp["tod_ma"] = (
        temp.groupby("hhmm")["vol"]
        .transform(lambda s: s.shift(1).rolling(lookback_days, min_periods=2).mean())
    )
    tod_arr = temp["tod_ma"].to_numpy(dtype=np.float64)

    # Build strict < trade_date 5m bucket baseline map when 1m history is shallow
    fb_lookup: Dict[tuple[str, str], float] = {}
    if fallback_5m_df is not None and not fallback_5m_df.empty:
        f5 = fallback_5m_df[["trade_date", "hhmm", "volume_hands"]].sort_values(["trade_date", "hhmm"]).copy()
        target_dates_sorted = sorted(set(str(d) for d in dates))
        for td in target_dates_sorted:
            hist = f5[f5["trade_date"] < td]
            if hist.empty:
                continue
            recent_days = sorted(hist["trade_date"].unique())[-lookback_days:]
            sub = hist[hist["trade_date"].isin(recent_days)]
            grp = sub.groupby("hhmm")["volume_hands"].mean()
            for b_hhmm, avg_v in grp.items():
                if float(avg_v) > 0:
                    fb_lookup[(td, str(b_hhmm))] = float(avg_v) / 5.0

    baseline = np.empty(n, dtype=np.float64)
    cur_day = None
    non_auction_hist: List[float] = []
    for i in range(n):
        if dates[i] != cur_day:
            cur_day = dates[i]
            non_auction_hist = []
        v = vols[i]
        hm = str(hhmms[i])
        is_auction_bar = hm == "09:30"
        if not np.isnan(tod_arr[i]) and tod_arr[i] > 0:
            baseline[i] = tod_arr[i]
        elif not is_auction_bar and fb_lookup and (str(dates[i]), _hhmm_to_5m_bucket(hm)) in fb_lookup:
            baseline[i] = fb_lookup[(str(dates[i]), _hhmm_to_5m_bucket(hm))]
        elif non_auction_hist:
            tail = non_auction_hist[-15:]
            baseline[i] = max(1e-6, float(np.mean(tail)))
        else:
            baseline[i] = max(1.0, v)

        if not is_auction_bar and v > 0:
            non_auction_hist.append(v)

    return baseline


@dataclass
class IntradaySignalContext:
    """Precomputed continuous bar features enabling instant multi-year Walk-Forward grid evaluation."""

    ts: List[str]
    trade_date: List[str]
    hhmm: List[str]
    hhmm_arr: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume_hands: np.ndarray
    vwap: np.ndarray
    local_ema: np.ndarray
    anchor: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    atr: np.ndarray
    vol_ratio: np.ndarray
    price_z: np.ndarray
    sector_ret: np.ndarray
    sector_avail: np.ndarray
    hs300_ret: np.ndarray
    hs300_avail: np.ndarray
    zijin_ret: np.ndarray
    zijin_vs_hs300: np.ndarray
    zijin_vs_sector: np.ndarray
    sector_vs_hs300: np.ndarray
    sector_div_z: np.ndarray
    comp_z: np.ndarray
    buy_thresh: np.ndarray
    sell_thresh: np.ndarray
    rt_cost_rate: np.ndarray
    expected_edge_rate: np.ndarray
    regime_score: np.ndarray
    day_bar_cnt: np.ndarray
    from_open: np.ndarray
    ret_1: np.ndarray
    impulse_ret: np.ndarray
    vwap_dist: np.ndarray
    vwap_slope_6: np.ndarray
    vwap_from_open: np.ndarray
    gap_pct: np.ndarray
    prev_ret_1: np.ndarray
    prev_ret_3: np.ndarray
    sec_chg_4: np.ndarray
    knife_block: np.ndarray
    sector_crash_lock: np.ndarray
    breakout_block: np.ndarray
    ma60_shield: np.ndarray
    in_entry_window: np.ndarray
    edge_ok: np.ndarray
    clv: np.ndarray
    higher_low_struct: np.ndarray
    vwap_reclaim_hold: np.ndarray
    rs_turn_pos: np.ndarray
    down_vol_exhaust: np.ndarray
    gapfade_failed_bounce: np.ndarray
    gapfade_orderflow_proxy: np.ndarray


@dataclass
class ComputedSignalFrame:
    """Vectorized features + signals aligned 1-to-1 with target intraday bars."""

    ts: List[str]
    trade_date: List[str]
    hhmm: List[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume_hands: np.ndarray
    vwap: np.ndarray
    local_ema: np.ndarray
    anchor: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    atr: np.ndarray
    vol_ratio: np.ndarray
    price_z: np.ndarray
    sector_ret: np.ndarray
    zijin_ret: np.ndarray
    sector_div_z: np.ndarray
    comp_z: np.ndarray
    buy_thresh: np.ndarray
    sell_thresh: np.ndarray
    rt_cost_rate: np.ndarray
    expected_edge_rate: np.ndarray
    regime_score: np.ndarray
    action: List[str]
    reason: List[str]
    setup_type: List[str]
    tp_pct: np.ndarray
    sl_pct: np.ndarray
    max_hold: np.ndarray
    bar_records: List[Dict[str, Any]]
    event_ids: Optional[List[str]] = None
    fold_tags: Optional[List[int]] = None


def precompute_intraday_context(
    target_df: pd.DataFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    sector_df: Optional[pd.DataFrame] = None,
    daily_regime_map: Optional[Dict[str, Dict[str, Any]]] = None,
    precomputed_vol_base: Optional[np.ndarray] = None,
    fallback_5m_df: Optional[pd.DataFrame] = None,
) -> Optional[IntradaySignalContext]:
    """Compute all continuous intraday features once per dataset (zero overnight contamination)."""
    if target_df is None or target_df.empty:
        return None

    df = target_df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    n = len(df)

    ts_list = df["ts"].astype(str).tolist()
    date_list = df["trade_date"].astype(str).tolist()
    hhmm_list = df["hhmm"].astype(str).tolist()
    hhmm_arr = np.asarray(hhmm_list)

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    vols = df["volume_hands"].to_numpy(dtype=np.float64)
    stored_vwap = (
        pd.to_numeric(df["vwap"], errors="coerce").to_numpy(dtype=np.float64)
        if "vwap" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    if sector_df is not None and not sector_df.empty and len(sector_df) == n:
        sec_ret = sector_df["sector_ret"].to_numpy(dtype=np.float64)
        sec_avail = sector_df["sector_available"].to_numpy(dtype=bool)
        if "hs300_ret" in sector_df.columns:
            hs_ret = sector_df["hs300_ret"].to_numpy(dtype=np.float64)
            hs_avail_raw = (
                sector_df["hs300_available"].to_numpy(dtype=bool)
                if "hs300_available" in sector_df.columns
                else np.isfinite(hs_ret)
            )
            hs_avail = hs_avail_raw & np.isfinite(hs_ret)
        else:
            hs_ret = np.full(n, np.nan, dtype=np.float64)
            hs_avail = np.zeros(n, dtype=bool)
    else:
        sec_ret = np.zeros(n, dtype=np.float64)
        sec_avail = np.zeros(n, dtype=bool)
        hs_ret = np.zeros(n, dtype=np.float64)
        hs_avail = np.zeros(n, dtype=bool)

    vol_base = (
        precomputed_vol_base
        if (precomputed_vol_base is not None and len(precomputed_vol_base) == n)
        else compute_tod_volume_baseline(df, lookback_days=10, fallback_5m_df=fallback_5m_df)
    )
    vol_ratio = np.where(vol_base > 0, vols / vol_base, 1.0)

    vwap_arr = np.empty(n, dtype=np.float64)
    ema_arr = np.empty(n, dtype=np.float64)
    anchor_arr = np.empty(n, dtype=np.float64)
    upper_arr = np.empty(n, dtype=np.float64)
    lower_arr = np.empty(n, dtype=np.float64)
    atr_arr = np.empty(n, dtype=np.float64)
    price_z_arr = np.zeros(n, dtype=np.float64)
    zijin_ret_arr = np.zeros(n, dtype=np.float64)
    zj_vs_hs_arr = np.zeros(n, dtype=np.float64)
    zj_vs_sec_arr = np.zeros(n, dtype=np.float64)
    sec_vs_hs_arr = np.zeros(n, dtype=np.float64)
    sec_div_z_arr = np.zeros(n, dtype=np.float64)
    comp_z_arr = np.zeros(n, dtype=np.float64)
    buy_th_arr = np.empty(n, dtype=np.float64)
    sell_th_arr = np.empty(n, dtype=np.float64)
    rt_cost_arr = np.empty(n, dtype=np.float64)
    edge_arr = np.zeros(n, dtype=np.float64)
    reg_score_arr = np.zeros(n, dtype=np.float64)

    day_bar_cnt_arr = np.empty(n, dtype=np.int32)
    from_open_arr = np.zeros(n, dtype=np.float64)
    ret_1_arr = np.zeros(n, dtype=np.float64)
    impulse_ret_arr = np.zeros(n, dtype=np.float64)
    vwap_dist_arr = np.zeros(n, dtype=np.float64)
    vwap_slope_6_arr = np.zeros(n, dtype=np.float64)
    vwap_from_open_arr = np.zeros(n, dtype=np.float64)
    gap_pct_arr = np.zeros(n, dtype=np.float64)
    prev_ret_1_arr = np.full(n, np.nan, dtype=np.float64)
    prev_ret_3_arr = np.full(n, np.nan, dtype=np.float64)
    sec_chg_4_arr = np.zeros(n, dtype=np.float64)
    knife_arr = np.zeros(n, dtype=bool)
    sec_lock_arr = np.zeros(n, dtype=bool)
    breakout_arr = np.zeros(n, dtype=bool)
    ma60_shield_arr = np.zeros(n, dtype=bool)
    edge_ok_arr = np.zeros(n, dtype=bool)
    clv_arr = np.zeros(n, dtype=np.float64)
    higher_low_arr = np.zeros(n, dtype=bool)
    vwap_reclaim_arr = np.zeros(n, dtype=bool)
    rs_turn_arr = np.zeros(n, dtype=bool)
    down_vol_exhaust_arr = np.zeros(n, dtype=bool)
    gap_failed_bounce_arr = np.zeros(n, dtype=bool)
    gap_orderflow_proxy_arr = np.zeros(n, dtype=bool)

    # Align physical minutes between 5m baseline calibration and 1m execution view
    tf_scale = 5 if params.timeframe == "1m" else 1
    win = max(4, int(params.win_bars) * tf_scale)
    slope_look = 6 * tf_scale
    sec_look = 4 * tf_scale
    impulse_look = tf_scale
    consec_req = max(2, int(params.consec_bear_limit) * (2 if tf_scale == 5 else 1))
    alpha_ema = 2.0 / (win + 1.0)
    alpha_atr = 2.0 / (max(6, win) + 1.0)
    regime_map = daily_regime_map or {}

    cur_day = None
    day_start = 0
    day_cum_tp_vol = 0.0
    day_cum_vol = 0.0
    day_cum_close = 0.0
    day_bar_cnt = 0
    day_open_ref = opens[0]
    day_first_close = closes[0]
    ema_val = closes[0]
    atr_val = max(0.01, highs[0] - lows[0])
    consec_bear = 0
    consec_bull = 0
    dev_q: Deque[float] = deque()
    dev_sum = 0.0
    dev_sq = 0.0
    sp_q: Deque[float] = deque()
    sp_sum = 0.0
    sp_sq = 0.0
    reg_score = 0.0
    buy_th = params.z_thresh
    sell_th = params.z_thresh
    prev_ret_1 = math.nan
    prev_ret_3 = math.nan
    gap_pct = 0.0
    ma60_shield_day = False
    day_trough_px = math.inf
    trough_bar = 0
    rebound_hi_after_trough = 0.0
    second_low_px = math.inf
    seen_below_vwap = False
    peak_down_vr = 0.0
    prev_down_vr = math.nan
    day_peak_px = 0.0
    seen_below_vwap_gap = False
    bounce_vr_since_break = 0.0
    peak_morning_vr = 0.0

    ignore_all_fees = str(getattr(cost_cfg, "fees_mode", "ZERO_COMM_STATUTORY_TAX")) == "IGNORE_ALL"
    fee_other_rate = 0.0 if ignore_all_fees else ((cost_cfg.stamp_duty_bps + 2.0 * cost_cfg.transfer_fee_bps) / 10000.0)
    comm_bps_rate = 0.0 if ignore_all_fees else ((2.0 * cost_cfg.commission_bps) / 10000.0)
    two_min_comm = 0.0 if ignore_all_fees else (2.0 * cost_cfg.min_commission_rmb)
    lot_sh = max(1.0, float(cost_cfg.t_shares_per_trade))
    two_slip_amt = 2.0 * cost_cfg.slippage_ticks * cost_cfg.tick_size

    for i in range(n):
        d = date_list[i]
        o, hi, lo, c = opens[i], highs[i], lows[i], closes[i]

        if d != cur_day:
            cur_day = d
            day_start = i
            day_cum_tp_vol = 0.0
            day_cum_vol = 0.0
            day_cum_close = 0.0
            day_bar_cnt = 0
            day_open_ref = o
            day_first_close = c
            ema_val = c
            atr_val = max(0.01, hi - lo)
            consec_bear = 0
            consec_bull = 0
            dev_q.clear()
            dev_sum = 0.0
            dev_sq = 0.0
            sp_q.clear()
            sp_sum = 0.0
            sp_sq = 0.0
            reg_info = regime_map.get(d) or {}
            reg_score = float(reg_info.get("score", 0.0))
            buy_th = params.z_thresh * (1.0 - params.regime_tilt * reg_score)
            sell_th = params.z_thresh * (1.0 + params.regime_tilt * reg_score)
            prev_close = float(reg_info.get("prev_close", math.nan))
            prev_ret_1 = float(reg_info.get("prev_ret_1", math.nan))
            prev_ret_3 = float(reg_info.get("prev_ret_3", math.nan))
            ma60_shield_day = bool(reg_info.get("ma60_shield", False))
            gap_pct = ((day_open_ref / prev_close) - 1.0) * 100.0 if (not math.isnan(prev_close) and prev_close > 0) else 0.0
            day_trough_px = lo
            trough_bar = 1
            rebound_hi_after_trough = hi
            second_low_px = math.inf
            seen_below_vwap = False
            peak_down_vr = 0.0
            prev_down_vr = math.nan
            day_peak_px = hi
            seen_below_vwap_gap = False
            bounce_vr_since_break = 0.0
            peak_morning_vr = float(vol_ratio[i])

        day_bar_cnt += 1
        day_bar_cnt_arr[i] = day_bar_cnt
        gap_pct_arr[i] = gap_pct
        prev_ret_1_arr[i] = prev_ret_1
        prev_ret_3_arr[i] = prev_ret_3
        ma60_shield_arr[i] = ma60_shield_day

        day_cum_close += c
        tp_i = (hi + lo + c) / 3.0
        if vols[i] > 0:
            day_cum_tp_vol += tp_i * vols[i]
            day_cum_vol += vols[i]

        tp_vwap = (day_cum_tp_vol / day_cum_vol) if day_cum_vol > 0 else (day_cum_close / day_bar_cnt)
        sv = stored_vwap[i]
        if sv > 0 and abs(sv / (tp_vwap if tp_vwap > 1e-6 else 1e-6) - 1.0) <= 0.004:
            vwap_i = sv
        else:
            vwap_i = tp_vwap
        vwap_arr[i] = vwap_i

        if day_bar_cnt == 1:
            ema_val = c
            atr_val = max(0.01, hi - lo)
        else:
            ema_val = alpha_ema * c + (1.0 - alpha_ema) * ema_val
            prev_c = closes[i - 1]
            tr = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
            atr_val = alpha_atr * tr + (1.0 - alpha_atr) * atr_val

        ema_arr[i] = ema_val
        atr_arr[i] = atr_val

        anchor_i = params.vwap_weight * vwap_i + (1.0 - params.vwap_weight) * ema_val
        anchor_arr[i] = anchor_i

        dev_i = c - anchor_i
        dev_q.append(dev_i)
        dev_sum += dev_i
        dev_sq += dev_i * dev_i
        if len(dev_q) > win:
            old_d = dev_q.popleft()
            dev_sum -= old_d
            dev_sq -= old_d * old_d

        cnt_d = len(dev_q)
        if cnt_d >= 3:
            m_d = dev_sum / cnt_d
            var_d = max(0.0, (dev_sq / cnt_d) - m_d * m_d)
            local_std = var_d ** 0.5
        else:
            local_std = 0.0
        eff_std = max(local_std, atr_val * 0.85, c * 0.0012)
        upper_arr[i] = anchor_i + params.k_band * eff_std
        lower_arr[i] = anchor_i - params.k_band * eff_std

        # Intuitive sign convention: >0 overbought (sell zone), <0 oversold (buy zone)
        pz = 0.0 if day_bar_cnt < 3 else (dev_i / eff_std)
        price_z_arr[i] = pz

        zj_ret = (c / day_first_close - 1.0) * 100.0 if day_first_close > 0 else 0.0
        from_open = (c / day_open_ref - 1.0) * 100.0 if day_open_ref > 0 else 0.0
        zijin_ret_arr[i] = zj_ret
        from_open_arr[i] = from_open
        zj_vs_hs_arr[i] = (zj_ret - hs_ret[i]) if hs_avail[i] else 0.0
        zj_vs_sec_arr[i] = (zj_ret - sec_ret[i]) if sec_avail[i] else 0.0
        sec_vs_hs_arr[i] = (sec_ret[i] - hs_ret[i]) if (sec_avail[i] and hs_avail[i]) else 0.0

        # SMF-P1-04 #6: Never push missing-sector 0.0 into rolling spread deque sp_q
        if sec_avail[i]:
            spread_i = zj_ret - sec_ret[i]
            sp_q.append(spread_i)
            sp_sum += spread_i
            sp_sq += spread_i * spread_i
            if len(sp_q) > win:
                old_s = sp_q.popleft()
                sp_sum -= old_s
                sp_sq -= old_s * old_s
            cnt_s = len(sp_q)
            if day_bar_cnt >= 3 and cnt_s >= 3:
                sp_mean = sp_sum / cnt_s
                sp_var = max(0.0, (sp_sq / cnt_s) - sp_mean * sp_mean)
                sp_std = max(sp_var ** 0.5, 0.25)
                raw_div = 0.0 if abs(spread_i - sp_mean) < 1e-6 else (spread_i - sp_mean) / sp_std
                s_div_z = 2.5 if raw_div > 2.5 else (-2.5 if raw_div < -2.5 else raw_div)
            else:
                s_div_z = 0.0
        else:
            s_div_z = 0.0
        sec_div_z_arr[i] = s_div_z

        eff_sec_w = params.sector_weight if sec_avail[i] else 0.0
        base_comp_z = (1.0 - eff_sec_w) * pz + eff_sec_w * s_div_z

        if c < o:
            consec_bear += 1
            consec_bull = 0
        elif c > o:
            consec_bull += 1
            consec_bear = 0
        else:
            consec_bear = 0
            consec_bull = 0

        rng = max(1e-6, hi - lo)
        close_pos = (c - lo) / rng
        lower_wick = min(o, c) - lo
        upper_wick = hi - max(o, c)
        body = abs(c - o)
        vr_i = float(vol_ratio[i])

        knife_block = False
        sector_crash_lock = False
        breakout_block = False
        sec_chg_4 = 0.0

        ret_1_val = ((c / closes[i - 1]) - 1.0) * 100.0 if day_bar_cnt >= 2 and closes[i - 1] > 0 else 0.0
        imp_ref_idx = max(day_start, i - impulse_look)
        imp_val = ((c / closes[imp_ref_idx]) - 1.0) * 100.0 if day_bar_cnt >= 2 and closes[imp_ref_idx] > 0 else 0.0
        ret_1_arr[i] = ret_1_val
        impulse_ret_arr[i] = imp_val

        if day_bar_cnt >= 3:
            if vr_i >= params.vol_break and c < o and close_pos < 0.30:
                knife_block = True
            elif consec_bear >= consec_req and vr_i >= 1.10 and c < closes[i - 1]:
                knife_block = True

            if sec_avail[i]:
                look_idx = max(day_start, i - sec_look)
                sec_chg_4 = sec_ret[i] - sec_ret[look_idx]
                if sec_chg_4 <= -params.sector_crash_pct:
                    sector_crash_lock = True
                elif sec_chg_4 >= params.sector_crash_pct:
                    breakout_block = True

            if vr_i >= params.vol_break and c > o and close_pos > 0.70:
                breakout_block = True
            elif consec_bull >= consec_req and vr_i >= 1.10 and c > closes[i - 1]:
                breakout_block = True
            elif tf_scale == 5 and day_bar_cnt > 5 and imp_val >= 0.35 and vr_i >= 1.25:
                breakout_block = True
            elif tf_scale == 5 and day_bar_cnt > 5 and imp_val <= -0.35 and vr_i >= 1.25:
                knife_block = True

        knife_arr[i] = knife_block
        sec_lock_arr[i] = sector_crash_lock
        breakout_arr[i] = breakout_block
        sec_chg_4_arr[i] = sec_chg_4

        vol_adj = 0.0
        if day_bar_cnt >= 3:
            if base_comp_z < -0.50 and not knife_block and not sector_crash_lock:
                if lower_wick > body * 1.10 or vr_i < 0.85:
                    vol_adj = -0.20
            elif base_comp_z > 0.50 and not breakout_block:
                if upper_wick > body * 1.10 or vr_i < 0.85:
                    vol_adj = 0.20

        comp_z_arr[i] = base_comp_z + vol_adj
        reg_score_arr[i] = reg_score
        buy_th_arr[i] = buy_th
        sell_th_arr[i] = sell_th

        rt_cost = (max(comm_bps_rate, two_min_comm / (lot_sh * c)) + fee_other_rate + (two_slip_amt / c)) if c > 0 else 0.002
        rt_cost_arr[i] = rt_cost
        expected_edge = abs(anchor_i - c) / c if c > 0 else 0.0
        edge_arr[i] = expected_edge
        edge_ok_arr[i] = expected_edge >= params.min_edge_mult * rt_cost

        vwap_dist_arr[i] = ((c / vwap_i) - 1.0) * 100.0 if vwap_i > 0 else 0.0
        vwap_slope_6_arr[i] = (
            ((vwap_i / vwap_arr[i - slope_look]) - 1.0) * 100.0
            if day_bar_cnt > slope_look and vwap_arr[i - slope_look] > 0
            else 0.0
        )
        vwap_from_open_arr[i] = ((vwap_i / day_open_ref) - 1.0) * 100.0 if day_open_ref > 0 else 0.0
        clv_arr[i] = close_pos

        # Strictly causal intraday structure & OHLCV microstructure flags (V3.3 experiments B & C)
        prior_day_peak = day_peak_px
        day_peak_px = max(day_peak_px, hi)
        if day_bar_cnt <= 6:
            peak_morning_vr = max(peak_morning_vr, vr_i)

        # Long reversal causal tracking: higher low, VWAP reclaim & hold, RS turn, declining down volume
        if lo < day_trough_px:
            day_trough_px = lo
            trough_bar = day_bar_cnt
            rebound_hi_after_trough = hi
            second_low_px = math.inf
        elif day_bar_cnt > trough_bar:
            rebound_hi_after_trough = max(rebound_hi_after_trough, hi)
            if lo < second_low_px and c >= day_trough_px * 1.0005:
                second_low_px = lo

        has_hl = bool(
            day_bar_cnt >= max(4, trough_bar + 2)
            and (
                (math.isfinite(second_low_px) and second_low_px > day_trough_px * 1.0005 and c > o and c >= closes[i - 1])
                or (c > rebound_hi_after_trough * 0.9999 and lo > day_trough_px)
            )
        )
        higher_low_arr[i] = has_hl

        was_below_vwap = seen_below_vwap
        if c < vwap_i * 0.9992:
            seen_below_vwap = True
        prev_above = (day_bar_cnt >= 2 and closes[i - 1] >= vwap_arr[i - 1] * 0.9995)
        vwap_reclaim_arr[i] = bool(
            was_below_vwap
            and c >= vwap_i * 0.9995
            and (prev_above or close_pos >= 0.55)
            and lo >= vwap_i * 0.9975
        )

        rs_look_idx = max(day_start, i - (3 * tf_scale))
        delta_sec_rs = zj_vs_sec_arr[i] - zj_vs_sec_arr[rs_look_idx]
        delta_hs_rs = zj_vs_hs_arr[i] - zj_vs_hs_arr[rs_look_idx]
        sec_ok_turn = (not sec_avail[i]) or (zj_vs_sec_arr[i] >= -0.05) or (delta_sec_rs > 0.08)
        hs_ok_turn = (not hs_avail[i]) or (zj_vs_hs_arr[i] >= -0.05) or (delta_hs_rs > 0.08)
        rs_turn_arr[i] = bool(sec_ok_turn and hs_ok_turn)

        if c < o:
            if vr_i > peak_down_vr:
                peak_down_vr = vr_i
            down_shrunk = (peak_down_vr > 0.0 and vr_i <= peak_down_vr * 0.85) or (
                not math.isnan(prev_down_vr) and vr_i < prev_down_vr
            )
            prev_down_vr = vr_i
            down_vol_exhaust_arr[i] = bool(down_shrunk)
        else:
            down_vol_exhaust_arr[i] = bool(
                (peak_down_vr > 0.0 and (math.isnan(prev_down_vr) or prev_down_vr <= peak_down_vr * 0.90))
                or vr_i <= 1.25
            )

        # GAPFADE_S Version B (failed VWAP bounce / lower high) & Version C (OHLCV buying-exhaustion proxy)
        was_below_gap = seen_below_vwap_gap
        if day_bar_cnt >= 2 and c < vwap_i * 0.9985:
            seen_below_vwap_gap = True
        if was_below_gap:
            if (day_bar_cnt >= 2 and closes[i - 1] > opens[i - 1]) or highs[i] >= vwap_i * 0.9980:
                bounce_vr_since_break = max(bounce_vr_since_break, vr_i)
            attempted_bounce = (
                hi >= vwap_i * 0.9980
                or (day_bar_cnt >= 2 and highs[i - 1] >= vwap_arr[i - 1] * 0.9980)
                or (day_bar_cnt >= 2 and ret_1_arr[i - 1] > 0.02)
            )
            failed_reclaim = (
                day_bar_cnt >= 4
                and attempted_bounce
                and c < vwap_i * 0.9995
                and hi < prior_day_peak * 0.9998
                and (ret_1_val < -0.02 or c < o)
                and close_pos <= 0.45
            )
            gap_failed_bounce_arr[i] = bool(failed_reclaim)
            weak_oflow = bool(
                failed_reclaim
                and close_pos <= 0.38
                and (
                    (bounce_vr_since_break <= max(1.15, peak_morning_vr * 0.90))
                    or (day_bar_cnt >= 2 and float(vol_ratio[i - 1]) <= 1.15)
                )
            )
            gap_orderflow_proxy_arr[i] = weak_oflow

    in_entry_window = (hhmm_arr >= params.observe_end_hhmm) & (hhmm_arr < params.no_new_entry_hhmm)

    return IntradaySignalContext(
        ts=ts_list,
        trade_date=date_list,
        hhmm=hhmm_list,
        hhmm_arr=hhmm_arr,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume_hands=vols,
        vwap=vwap_arr,
        local_ema=ema_arr,
        anchor=anchor_arr,
        upper=upper_arr,
        lower=lower_arr,
        atr=atr_arr,
        vol_ratio=vol_ratio,
        price_z=price_z_arr,
        sector_ret=sec_ret,
        sector_avail=sec_avail,
        hs300_ret=hs_ret,
        hs300_avail=hs_avail,
        zijin_ret=zijin_ret_arr,
        zijin_vs_hs300=zj_vs_hs_arr,
        zijin_vs_sector=zj_vs_sec_arr,
        sector_vs_hs300=sec_vs_hs_arr,
        sector_div_z=sec_div_z_arr,
        comp_z=comp_z_arr,
        buy_thresh=buy_th_arr,
        sell_thresh=sell_th_arr,
        rt_cost_rate=rt_cost_arr,
        expected_edge_rate=edge_arr,
        regime_score=reg_score_arr,
        day_bar_cnt=day_bar_cnt_arr,
        from_open=from_open_arr,
        ret_1=ret_1_arr,
        impulse_ret=impulse_ret_arr,
        vwap_dist=vwap_dist_arr,
        vwap_slope_6=vwap_slope_6_arr,
        vwap_from_open=vwap_from_open_arr,
        gap_pct=gap_pct_arr,
        prev_ret_1=prev_ret_1_arr,
        prev_ret_3=prev_ret_3_arr,
        sec_chg_4=sec_chg_4_arr,
        knife_block=knife_arr,
        sector_crash_lock=sec_lock_arr,
        breakout_block=breakout_arr,
        ma60_shield=ma60_shield_arr,
        in_entry_window=in_entry_window,
        edge_ok=edge_ok_arr,
        clv=clv_arr,
        higher_low_struct=higher_low_arr,
        vwap_reclaim_hold=vwap_reclaim_arr,
        rs_turn_pos=rs_turn_arr,
        down_vol_exhaust=down_vol_exhaust_arr,
        gapfade_failed_bounce=gap_failed_bounce_arr,
        gapfade_orderflow_proxy=gap_orderflow_proxy_arr,
    )


def summarize_hs300_filter_status(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """Report honest HS300 relative-strength filter availability so silent missing-data bypasses are never misreported as active."""
    s0 = max(0, start_idx)
    e0 = len(ctx.ts) if end_idx is None else min(len(ctx.ts), end_idx)
    sl = slice(s0, e0)
    m = max(0, e0 - s0)
    if m == 0:
        return {"status": "EMPTY_WINDOW", "coverage_pct": 0.0, "covered_bars": 0, "total_bars": 0}
    avail = ctx.hs300_avail[sl]
    cov_bars = int(np.sum(avail))
    cov_pct = round((cov_bars / m) * 100.0, 2)
    dates = ctx.trade_date[sl]
    tot_days = len(set(dates))
    cov_days = len({dates[k] for k in range(m) if bool(avail[k])})
    if not params.use_hs300_rs_filter:
        status = "DISABLED_BY_CONFIG"
    elif cov_bars == 0:
        status = "DATA_UNAVAILABLE_DISABLED"
    elif cov_pct < 80.0:
        status = "PARTIAL_PROXY_COVERAGE"
    else:
        status = "ACTIVE"
    return {
        "status": status,
        "use_hs300_rs_filter_config": bool(params.use_hs300_rs_filter),
        "coverage_pct": cov_pct,
        "covered_bars": cov_bars,
        "total_bars": m,
        "covered_days": cov_days,
        "total_days": tot_days,
        "missing_days": max(0, tot_days - cov_days),
    }


def evaluate_signals_from_context(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    include_records: bool = True,
) -> ComputedSignalFrame:
    """Apply structural + optional flat-MR rules vectorized over ctx[start_idx:end_idx]."""
    s0 = max(0, start_idx)
    e0 = len(ctx.ts) if end_idx is None else min(len(ctx.ts), end_idx)
    sl = slice(s0, e0)
    m = e0 - s0

    day_bar_cnt = ctx.day_bar_cnt[sl]
    hhmm_arr = ctx.hhmm_arr[sl]
    prev_ret_3 = ctx.prev_ret_3[sl]
    prev_ret_1 = ctx.prev_ret_1[sl]
    from_open = ctx.from_open[sl]
    ret_1 = ctx.impulse_ret[sl]
    reg_score = ctx.regime_score[sl]
    sec_avail = ctx.sector_avail[sl]
    hs_avail = ctx.hs300_avail[sl]
    zj_vs_hs = ctx.zijin_vs_hs300[sl]
    zj_vs_sec = ctx.zijin_vs_sector[sl]
    sec_chg_4 = ctx.sec_chg_4[sl]
    sec_ret = ctx.sector_ret[sl]
    gap_pct = ctx.gap_pct[sl]
    vwap_dist = ctx.vwap_dist[sl]
    vwap_slope_6 = ctx.vwap_slope_6[sl]
    vwap_from_open = ctx.vwap_from_open[sl]
    comp_z = ctx.comp_z[sl]
    buy_th = ctx.buy_thresh[sl]
    sell_th = ctx.sell_thresh[sl]
    in_win = ctx.in_entry_window[sl]
    knife = ctx.knife_block[sl]
    sec_lock = ctx.sector_crash_lock[sl]
    brk_lock = ctx.breakout_block[sl]
    ma60_lock = ctx.ma60_shield[sl] if params.ma60_lock_enabled else np.zeros(m, dtype=bool)
    edge_ok = ctx.edge_ok[sl]
    tf_scale = 5 if params.timeframe == "1m" else 1

    active = day_bar_cnt >= 3

    # Relative-strength & pre-market trend guards calibrated strictly on Pre-Holdout study
    exh_hs_ok = (
        np.ones(m, dtype=bool)
        if not params.use_hs300_rs_filter
        else ((~hs_avail) | (zj_vs_hs >= 0.0))
    )
    gap_rs_ok = (
        np.ones(m, dtype=bool)
        if not params.use_gap_sector_filter
        else (((~sec_avail) & (reg_score <= 0.20)) | (sec_avail & (zj_vs_sec >= 0.0)) | (reg_score <= 0.20))
    )

    # 1) EXHAUST_L (legacy | paused_shadow | v3_3_reversal with modular sub-ablation flags)
    lt_mode = str(getattr(params, "long_t_mode", "legacy_exhaust"))
    c_exh_legacy = (
        active
        & (~np.isnan(prev_ret_3))
        & (prev_ret_3 <= -params.exhaust_drop_3d_pct)
        & (from_open < -0.45)
        & (ret_1 > 0.08)
        & ((~sec_avail) | (sec_chg_4 > -0.35))
    )
    if lt_mode == "paused_shadow":
        c_exh = np.zeros(m, dtype=bool)
    elif lt_mode == "v3_3_reversal":
        c_exh = (
            active
            & (~np.isnan(prev_ret_3))
            & (prev_ret_3 <= -params.exhaust_drop_3d_pct)
            & (from_open < -0.35)
            & (ret_1 > 0.03)
            & ((~sec_avail) | (sec_chg_4 > -0.35))
        )
        if getattr(params, "long_rev_higher_low", True):
            c_exh = c_exh & ctx.higher_low_struct[sl]
        if getattr(params, "long_rev_vwap_reclaim", True):
            c_exh = c_exh & ctx.vwap_reclaim_hold[sl]
        if getattr(params, "long_rev_rs_turn", True):
            c_exh = c_exh & ctx.rs_turn_pos[sl]
        if getattr(params, "long_rev_vol_exhaust", True):
            c_exh = c_exh & ctx.down_vol_exhaust[sl]
    else:
        c_exh = c_exh_legacy

    # 2) SURGE_S
    c_surge = (
        active
        & (~c_exh)
        & (hhmm_arr <= "11:25")
        & (~np.isnan(prev_ret_1))
        & (prev_ret_1 >= params.surge_up_1d_pct)
        & (from_open > 0.75)
        & (ret_1 < -0.10)
        & ((~sec_avail) | (sec_chg_4 < 0.25))
    )
    # 3) GAPFADE_S (Version A legacy | Version B failed_bounce | Version C orderflow_proxy)
    gf_mode = str(getattr(params, "gapfade_mode", "legacy"))
    if gf_mode == "failed_bounce":
        c_gap = (
            active
            & (~c_exh)
            & (~c_surge)
            & (hhmm_arr <= "11:25")
            & (gap_pct >= params.gap_fade_pct)
            & ctx.gapfade_failed_bounce[sl]
        )
    elif gf_mode == "orderflow_proxy":
        c_gap = (
            active
            & (~c_exh)
            & (~c_surge)
            & (hhmm_arr <= "11:25")
            & (gap_pct >= params.gap_fade_pct)
            & ctx.gapfade_orderflow_proxy[sl]
        )
    else:
        c_gap = (
            active
            & (~c_exh)
            & (~c_surge)
            & (hhmm_arr <= "11:25")
            & (gap_pct >= params.gap_fade_pct)
            & (vwap_dist < -0.15)
            & (ret_1 < -0.08)
        )
    # 4) Optional Flat-Regime MR (strictly guarded against trending days)
    if params.enable_flat_mr:
        c_mr_base = (
            active
            & (~c_exh)
            & (~c_surge)
            & (~c_gap)
            & (np.abs(vwap_slope_6) <= params.mr_flat_slope_max)
            & (np.abs(vwap_from_open) <= 0.45)
            & (np.abs(from_open) <= 1.15)
            & (np.abs(gap_pct) < params.gap_fade_pct)
            & ((~sec_avail) | (np.abs(sec_ret) < 1.0))
        )
        c_mr_l = c_mr_base & (comp_z <= -buy_th) & (ret_1 > 0.08) & (~((from_open <= -0.90) & (reg_score <= -0.25)))
        c_mr_s = c_mr_base & (~c_mr_l) & (comp_z >= sell_th) & (ret_1 < -0.08) & (~((from_open >= 0.90) & (reg_score >= 0.25)))
    else:
        c_mr_l = np.zeros(m, dtype=bool)
        c_mr_s = np.zeros(m, dtype=bool)

    exh_ok = c_exh & in_win & (~sec_lock) & (~knife) & (~ma60_lock) & exh_hs_ok
    surge_ok = c_surge & in_win & (~brk_lock)
    gap_ok = c_gap & in_win & (~brk_lock) & gap_rs_ok
    mrl_ok = c_mr_l & in_win & (~sec_lock) & (~knife) & (~ma60_lock) & edge_ok
    mrs_ok = c_mr_s & in_win & (~brk_lock) & edge_ok

    act_arr = np.full(m, "HOLD", dtype=object)
    rsn_arr = np.full(m, "NONE", dtype=object)
    stp_arr = np.full(m, "", dtype=object)
    tp_pct_arr = np.zeros(m, dtype=np.float64)
    sl_pct_arr = np.zeros(m, dtype=np.float64)
    mh_arr = np.zeros(m, dtype=np.int32)

    # Blocked reasons on matching setups
    if lt_mode == "paused_shadow" and np.any(c_exh_legacy):
        rsn_arr[c_exh_legacy] = "LONG_T_PAUSED_SHADOW"

    exh_blk = c_exh & (~exh_ok)
    if np.any(exh_blk):
        rsn_arr[exh_blk & (~in_win)] = "TIME_GUARD"
        rsn_arr[exh_blk & in_win & sec_lock] = "SECTOR_CRASH_LOCK"
        rsn_arr[exh_blk & in_win & (~sec_lock) & knife] = "KNIFE_BLOCKED"
        rsn_arr[exh_blk & in_win & (~sec_lock) & (~knife) & ma60_lock] = "MA60_BEAR_LOCK"
        rsn_arr[exh_blk & in_win & (~sec_lock) & (~knife) & (~ma60_lock) & (~exh_hs_ok)] = "HS300_RS_LOCK"

    sh_blk = (c_surge | c_gap) & (~(surge_ok | gap_ok))
    if np.any(sh_blk):
        rsn_arr[sh_blk & (~in_win)] = "TIME_GUARD"
        rsn_arr[sh_blk & in_win & brk_lock] = "BREAKOUT_LOCKED"
        rsn_arr[sh_blk & in_win & (~brk_lock) & c_gap & (~gap_rs_ok)] = "GAP_TREND_LOCK"

    if params.enable_flat_mr:
        mrl_blk = c_mr_l & (~mrl_ok)
        if np.any(mrl_blk):
            rsn_arr[mrl_blk & (~in_win)] = "TIME_GUARD"
            rsn_arr[mrl_blk & in_win & sec_lock] = "SECTOR_CRASH_LOCK"
            rsn_arr[mrl_blk & in_win & (~sec_lock) & knife] = "KNIFE_BLOCKED"
            rsn_arr[mrl_blk & in_win & (~sec_lock) & (~knife) & ma60_lock] = "MA60_BEAR_LOCK"
            rsn_arr[mrl_blk & in_win & (~sec_lock) & (~knife) & (~ma60_lock) & (~edge_ok)] = "LOW_EDGE"
        mrs_blk = c_mr_s & (~mrs_ok)
        if np.any(mrs_blk):
            rsn_arr[mrs_blk & (~in_win)] = "TIME_GUARD"
            rsn_arr[mrs_blk & in_win & brk_lock] = "BREAKOUT_LOCKED"
            rsn_arr[mrs_blk & in_win & (~brk_lock) & (~edge_ok)] = "LOW_EDGE"

    # Diagnostic blocks on extreme Z bars that didn't trigger setups
    none_mask = active & (rsn_arr == "NONE")
    diag_buy = none_mask & (comp_z <= -buy_th)
    if np.any(diag_buy):
        rsn_arr[diag_buy & sec_lock] = "SECTOR_CRASH_LOCK"
        rsn_arr[diag_buy & (~sec_lock) & knife] = "KNIFE_BLOCKED"
        rsn_arr[diag_buy & (~sec_lock) & (~knife) & ma60_lock] = "MA60_BEAR_LOCK"
        rsn_arr[diag_buy & (~sec_lock) & (~knife) & (~ma60_lock) & (~edge_ok)] = "LOW_EDGE"
    diag_sell = none_mask & (comp_z >= sell_th)
    if np.any(diag_sell):
        rsn_arr[diag_sell & brk_lock] = "BREAKOUT_LOCKED"
        rsn_arr[diag_sell & (~brk_lock) & (~edge_ok)] = "LOW_EDGE"

    # Positive triggers (physical minutes & asymmetric MFE-aligned TP/SL)
    if np.any(exh_ok):
        act_arr[exh_ok] = "BUY"
        rsn_arr[exh_ok] = "SIGNAL"
        stp_arr[exh_ok] = "EXHAUST_L"
        tp_pct_arr[exh_ok] = params.tp_long_pct
        sl_pct_arr[exh_ok] = params.sl_long_pct
        mh_arr[exh_ok] = 99 * tf_scale
    if np.any(surge_ok):
        act_arr[surge_ok] = "SELL"
        rsn_arr[surge_ok] = "SIGNAL"
        stp_arr[surge_ok] = "SURGE_S"
        tp_pct_arr[surge_ok] = params.tp_surge_pct
        sl_pct_arr[surge_ok] = params.sl_pct
        mh_arr[surge_ok] = int(params.max_hold_short_bars) * tf_scale
    if np.any(gap_ok):
        act_arr[gap_ok] = "SELL"
        rsn_arr[gap_ok] = "SIGNAL"
        stp_arr[gap_ok] = "GAPFADE_S"
        tp_pct_arr[gap_ok] = params.tp_short_pct
        sl_pct_arr[gap_ok] = params.sl_pct
        mh_arr[gap_ok] = int(params.max_hold_short_bars) * tf_scale
    if np.any(mrl_ok):
        act_arr[mrl_ok] = "BUY"
        rsn_arr[mrl_ok] = "SIGNAL"
        stp_arr[mrl_ok] = "MR_L"
        mh_arr[mrl_ok] = int(params.max_hold_bars) * tf_scale
    if np.any(mrs_ok):
        act_arr[mrs_ok] = "SELL"
        rsn_arr[mrs_ok] = "SIGNAL"
        stp_arr[mrs_ok] = "MR_S"
        mh_arr[mrs_ok] = int(params.max_hold_bars) * tf_scale

    actions = act_arr.tolist()
    reasons = rsn_arr.tolist()
    setups = stp_arr.tolist()

    ts_list = ctx.ts[sl]
    date_list = ctx.trade_date[sl]
    hhmm_list = ctx.hhmm[sl]
    opens = ctx.open[sl]
    highs = ctx.high[sl]
    lows = ctx.low[sl]
    closes = ctx.close[sl]
    vols = ctx.volume_hands[sl]
    vwap_arr = ctx.vwap[sl]
    ema_arr = ctx.local_ema[sl]
    anchor_arr = ctx.anchor[sl]
    upper_arr = ctx.upper[sl]
    lower_arr = ctx.lower[sl]
    atr_arr = ctx.atr[sl]
    vol_ratio = ctx.vol_ratio[sl]
    price_z_arr = ctx.price_z[sl]
    sec_ret_sl = ctx.sector_ret[sl]
    hs_ret_sl = ctx.hs300_ret[sl]
    zj_vs_hs_sl = ctx.zijin_vs_hs300[sl]
    zj_vs_sec_sl = ctx.zijin_vs_sector[sl]
    zijin_ret_arr = ctx.zijin_ret[sl]
    sec_div_z_arr = ctx.sector_div_z[sl]
    comp_z_arr = ctx.comp_z[sl]
    buy_th_arr = ctx.buy_thresh[sl]
    sell_th_arr = ctx.sell_thresh[sl]
    rt_cost_arr = ctx.rt_cost_rate[sl]
    edge_arr = ctx.expected_edge_rate[sl]
    reg_score_arr = ctx.regime_score[sl]

    bar_records: List[Dict[str, Any]] = []
    if include_records:
        for i in range(m):
            rs_tag = float(reg_score_arr[i])
            bar_records.append(
                {
                    "ts": ts_list[i],
                    "trade_date": date_list[i],
                    "hhmm": hhmm_list[i],
                    "open": round(float(opens[i]), 3),
                    "high": round(float(highs[i]), 3),
                    "low": round(float(lows[i]), 3),
                    "close": round(float(closes[i]), 3),
                    "volume_hands": round(float(vols[i]), 1),
                    "vwap": round(float(vwap_arr[i]), 4),
                    "anchor": round(float(anchor_arr[i]), 4),
                    "upper": round(float(upper_arr[i]), 4),
                    "lower": round(float(lower_arr[i]), 4),
                    "atr": round(float(atr_arr[i]), 4),
                    "vol_ratio": round(float(vol_ratio[i]), 2),
                    "price_z": round(float(price_z_arr[i]), 3),
                    "sector_ret": round(float(sec_ret_sl[i]), 3),
                    "hs300_ret": round(float(hs_ret_sl[i]), 3) if (ctx.hs300_avail[start_idx + i] and np.isfinite(hs_ret_sl[i])) else None,
                    "hs300_available": bool(ctx.hs300_avail[start_idx + i]),
                    "zijin_ret": round(float(zijin_ret_arr[i]), 3),
                    "zijin_vs_hs300": round(float(zj_vs_hs_sl[i]), 3),
                    "zijin_vs_sector": round(float(zj_vs_sec_sl[i]), 3),
                    "sector_div_z": round(float(sec_div_z_arr[i]), 3),
                    "comp_z": round(float(comp_z_arr[i]), 3),
                    "buy_thresh": round(float(buy_th_arr[i]), 3),
                    "sell_thresh": round(float(sell_th_arr[i]), 3),
                    "rt_cost_pct": round(float(rt_cost_arr[i]) * 100.0, 3),
                    "expected_edge_pct": round(float(edge_arr[i]) * 100.0, 3),
                    "regime_score": round(rs_tag, 3),
                    "pre_regime": "BULL" if rs_tag >= 0.30 else ("BEAR" if rs_tag <= -0.30 else "RANGE"),
                    "ma60_shield": bool(ma60_lock[i]),
                    "action": actions[i],
                    "reason": reasons[i],
                    "setup_type": setups[i],
                    "tp_pct": round(float(tp_pct_arr[i]), 2),
                    "sl_pct": round(float(sl_pct_arr[i]), 2),
                }
            )

    return ComputedSignalFrame(
        ts=ts_list,
        trade_date=date_list,
        hhmm=hhmm_list,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        volume_hands=vols,
        vwap=vwap_arr,
        local_ema=ema_arr,
        anchor=anchor_arr,
        upper=upper_arr,
        lower=lower_arr,
        atr=atr_arr,
        vol_ratio=vol_ratio,
        price_z=price_z_arr,
        sector_ret=sec_ret_sl,
        zijin_ret=zijin_ret_arr,
        sector_div_z=sec_div_z_arr,
        comp_z=comp_z_arr,
        buy_thresh=buy_th_arr,
        sell_thresh=sell_th_arr,
        rt_cost_rate=rt_cost_arr,
        expected_edge_rate=edge_arr,
        regime_score=reg_score_arr,
        action=actions,
        reason=reasons,
        setup_type=setups,
        tp_pct=tp_pct_arr,
        sl_pct=sl_pct_arr,
        max_hold=mh_arr,
        bar_records=bar_records,
    )


def compute_intraday_signals(
    target_df: pd.DataFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    sector_df: Optional[pd.DataFrame] = None,
    daily_regime_map: Optional[Dict[str, Dict[str, Any]]] = None,
    precomputed_vol_base: Optional[np.ndarray] = None,
    include_records: bool = True,
) -> ComputedSignalFrame:
    """Single Source of Truth T+0 signal computation."""
    ctx = precompute_intraday_context(
        target_df, params, cost_cfg,
        sector_df=sector_df,
        daily_regime_map=daily_regime_map,
        precomputed_vol_base=precomputed_vol_base,
    )
    if ctx is None:
        empty_f = np.array([], dtype=np.float64)
        empty_i = np.array([], dtype=np.int32)
        return ComputedSignalFrame(
            ts=[], trade_date=[], hhmm=[],
            open=empty_f, high=empty_f, low=empty_f, close=empty_f, volume_hands=empty_f,
            vwap=empty_f, local_ema=empty_f, anchor=empty_f, upper=empty_f, lower=empty_f,
            atr=empty_f, vol_ratio=empty_f, price_z=empty_f, sector_ret=empty_f,
            zijin_ret=empty_f, sector_div_z=empty_f, comp_z=empty_f,
            buy_thresh=empty_f, sell_thresh=empty_f, rt_cost_rate=empty_f,
            expected_edge_rate=empty_f, regime_score=empty_f,
            action=[], reason=[], setup_type=[], tp_pct=empty_f, sl_pct=empty_f,
            max_hold=empty_i, bar_records=[],
        )
    return evaluate_signals_from_context(ctx, params, include_records=include_records)


def build_setup_radar(ctx: IntradaySignalContext, params: T0StrategyParams, idx: int = -1) -> List[Dict[str, Any]]:
    """Build real-time status diagnostics for each of the 4 T+0 engines on bar `idx`."""
    if not ctx.ts:
        return []
    i = idx if idx >= 0 else (len(ctx.ts) - 1)
    pr3 = float(ctx.prev_ret_3[i])
    pr1 = float(ctx.prev_ret_1[i])
    gap = float(ctx.gap_pct[i])
    fo = float(ctx.from_open[i])
    vd = float(ctx.vwap_dist[i])
    vs = float(ctx.vwap_slope_6[i])
    vfo = float(ctx.vwap_from_open[i])
    r1 = float(ctx.impulse_ret[i])
    cz = float(ctx.comp_z[i])
    bth = float(ctx.buy_thresh[i])
    sth = float(ctx.sell_thresh[i])
    hhmm = ctx.hhmm[i]

    exh_armed = (not math.isnan(pr3)) and pr3 <= -params.exhaust_drop_3d_pct
    surge_armed = (not math.isnan(pr1)) and pr1 >= params.surge_up_1d_pct
    gap_armed = gap >= params.gap_fade_pct
    mr_flat = abs(vs) <= params.mr_flat_slope_max and abs(vfo) <= 0.45 and abs(fo) <= 1.15 and abs(gap) < params.gap_fade_pct

    zj_hs = float(ctx.zijin_vs_hs300[i]) if bool(ctx.hs300_avail[i]) else None
    zj_sec = float(ctx.zijin_vs_sector[i]) if bool(ctx.sector_avail[i]) else None
    hs_tag = f" · 强弱HS300 {zj_hs:+.2f}%" if zj_hs is not None else ""
    sec_tag = f" · 相对板块 {zj_sec:+.2f}%" if zj_sec is not None else ""

    lt_mode = str(getattr(params, "long_t_mode", "legacy_exhaust"))
    gf_mode = str(getattr(params, "gapfade_mode", "legacy"))
    return [
        {
            "key": "EXHAUST_L",
            "name": "连跌修复正T" if lt_mode != "v3_3_reversal" else "V3.3 结构反转正T",
            "armed": (
                False
                if lt_mode == "paused_shadow"
                else (exh_armed and (zj_hs is None or not params.use_hs300_rs_filter or zj_hs >= 0.0))
            ),
            "status": (
                f"旧多头已暂停观察 (shadow={lt_mode}) · 前3日 {pr3:+.2f}%"
                if lt_mode == "paused_shadow"
                else (
                    f"[{lt_mode}] 前3日 {pr3:+.2f}% (≤-{params.exhaust_drop_3d_pct}%) · 日内 {fo:+.2f}%{hs_tag}"
                    if not math.isnan(pr3)
                    else "缺前3日日线"
                )
            ),
        },
        {
            "key": "GAPFADE_S",
            "name": "假高开破VWAP反T" if gf_mode == "legacy" else f"反抽VWAP失败反T ({gf_mode})",
            "armed": gap_armed and hhmm <= "11:25",
            "status": f"[{gf_mode}] 缺口 {gap:+.2f}% (≥+{params.gap_fade_pct}%) · 距VWAP {vd:+.2f}%{sec_tag}",
        },
        {
            "key": "SURGE_S",
            "name": "暴涨冲高回落反T",
            "armed": surge_armed and hhmm <= "11:25",
            "status": (
                f"昨日 {pr1:+.2f}% (≥+{params.surge_up_1d_pct}%) · 日内 {fo:+.2f}% · 止盈{params.tp_surge_pct}%"
                if not math.isnan(pr1) else "缺昨日日线"
            ),
        },
        {
            "key": "FLAT_MR",
            "name": "平盘回归MR (默认仅诊断)",
            "armed": bool(params.enable_flat_mr) and mr_flat,
            "status": (
                "已关闭（仅展示Z/锚，不参与主结构下单）"
                if not params.enable_flat_mr
                else (
                    f"单边趋势锁 (VWAP偏移 {vfo:+.2f}% · 日内 {fo:+.2f}%)"
                    if not mr_flat
                    else f"VWAP斜率 {vs:+.2f}% · Z={cz:+.2f}σ (正T≤-{bth:.2f}/反T≥+{sth:.2f})"
                )
            ),
        },
    ]
