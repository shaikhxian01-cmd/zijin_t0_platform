"""Unit tests for unified T+0 signal engine (zero overnight leak, auction stripping, knife & cost gates)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.config import AccountCostConfig, T0StrategyParams
from backend.signal_engine import (
    build_setup_radar,
    compute_daily_regime_map,
    compute_intraday_signals,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    precompute_intraday_context,
    round_trip_cost_rate,
)


def _make_day_bars(date_str: str, base_price: float, offsets: list[float], auction_vol: float = 500.0) -> pd.DataFrame:
    times = [
        "09:30", "09:35", "09:40", "09:45", "09:50", "09:55",
        "10:00", "10:05", "10:10", "10:15", "10:20", "10:25",
    ]
    rows = []
    for idx, hhmm in enumerate(times):
        off = offsets[idx] if idx < len(offsets) else offsets[-1]
        c = base_price + off
        o = c + 0.01 if idx == 0 else (base_price + (offsets[idx - 1] if idx - 1 < len(offsets) else offsets[-1]))
        hi = max(o, c) + 0.03
        lo = min(o, c) - 0.03
        vol = auction_vol if hhmm == "09:30" else 800.0
        rows.append(
            {
                "ts": f"{date_str} {hhmm}",
                "trade_date": date_str,
                "hhmm": hhmm,
                "open": o,
                "high": hi,
                "low": lo,
                "close": c,
                "volume_hands": vol,
                "amount": vol * 100.0 * c,
                "vwap": None,
            }
        )
    return pd.DataFrame(rows)


def test_overnight_gap_does_not_corrupt_next_day_atr_or_ema() -> None:
    day1 = _make_day_bars("2026-12-14", 24.0, [0.0] * 12)
    # Huge +15% overnight gap on day2
    day2 = _make_day_bars("2026-12-15", 27.60, [0.0, 0.01, -0.01, 0.0, 0.01, -0.01, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0])
    df = pd.concat([day1, day2], ignore_index=True)

    params = T0StrategyParams(timeframe="5m", win_bars=6)
    cfg = AccountCostConfig()
    sig = compute_intraday_signals(df, params, cfg)

    # First bar of day2 (index 12) must reset ATR to intraday range (~0.07), NOT include 3.60 overnight gap!
    day2_first_atr = sig.atr[12]
    assert day2_first_atr < 0.20, f"ATR leaked overnight gap: {day2_first_atr}"
    assert abs(sig.local_ema[12] - 27.60) < 0.05, f"EMA leaked prior day price: {sig.local_ema[12]}"


def test_auction_volume_spike_is_excluded_from_intraday_baseline() -> None:
    # 09:30 has huge 50,000 hands auction volume; normal bars have 800 hands
    df = _make_day_bars("2026-12-15", 25.0, [0.0] * 12, auction_vol=50000.0)
    params = T0StrategyParams(timeframe="5m", win_bars=6)
    cfg = AccountCostConfig()
    sig = compute_intraday_signals(df, params, cfg)

    # Bar at 09:45 (idx 3) has vol=800; baseline should be ~800 (vol_ratio ~ 1.0), NOT crushed to 0.05 by 50,000!
    assert 0.7 <= sig.vol_ratio[3] <= 1.4, f"Auction spike contaminated baseline: vr={sig.vol_ratio[3]}"


def test_cost_coverage_gate_blocks_tiny_low_edge_oscillations() -> None:
    # Tight 0.005 hi/lo range so ATR is tiny (~0.015) and -0.055 drop triggers comp_z >= 0.8
    # Yet 0.05 / 25.00 (~0.20%) < 2.5 * 0.162% (~0.405%), so LOW_EDGE gate must block entry!
    times = [
        "09:30", "09:35", "09:40", "09:45", "09:50", "09:55",
        "10:00", "10:05", "10:10", "10:15", "10:20", "10:25",
    ]
    offsets = [0.0, 0.005, 0.005, 0.0, -0.005, -0.055, -0.055, -0.055, -0.055, -0.055, -0.055, -0.055]
    rows = []
    for idx, hhmm in enumerate(times):
        c = 25.0 + offsets[idx]
        o = c + 0.002
        rows.append(
            {
                "ts": f"2026-12-15 {hhmm}",
                "trade_date": "2026-12-15",
                "hhmm": hhmm,
                "open": o,
                "high": o + 0.003,
                "low": c - 0.003,
                "close": c,
                "volume_hands": 800.0,
                "amount": 800.0 * 100.0 * c,
                "vwap": None,
            }
        )
    df = pd.DataFrame(rows)
    params = T0StrategyParams(
        timeframe="5m", win_bars=5, z_thresh=0.8, min_edge_mult=2.5, vol_break=3.0, enable_flat_mr=True
    )
    cfg = AccountCostConfig()
    sig = compute_intraday_signals(df, params, cfg)

    assert "BUY" not in sig.action, "Tiny edge oscillation should be blocked by cost-coverage gate"
    assert "LOW_EDGE" in sig.reason


def test_corrupted_unadjusted_vwap_is_ignored_in_favor_of_qfq_tp_vwap() -> None:
    df = _make_day_bars("2026-04-15", 33.0, [0.0, 0.05, -0.05, 0.02, -0.02, 0.01, -0.01, 0.0, 0.02, -0.02, 0.01, 0.0])
    # Inject a corrupted +3.5% unadjusted VWAP (simulating Baostock pre-dividend mismatch)
    df["vwap"] = df["close"] * 1.035
    sig = compute_intraday_signals(df, T0StrategyParams(timeframe="5m"), AccountCostConfig())
    # Must fall back to scale-consistent TP-weighted VWAP (~33.0), NOT 34.15!
    assert abs(sig.vwap[-1] - 33.0) < 0.05, f"Scale-mismatched VWAP leaked through: {sig.vwap[-1]}"


def test_structural_gapfade_and_exhaust_setups() -> None:
    # GAPFADE_S: +2.0% gap above prev_close=24.0 (day_open=24.48), then drops below VWAP with negative bar
    df_gap = _make_day_bars("2026-12-16", 24.48, [0.0, 0.12, 0.10, -0.08, -0.18, -0.25, -0.20, -0.20, -0.20, -0.20, -0.20, -0.20])
    reg_gap = {"2026-12-16": {"score": 0.0, "label": "震荡均衡", "prev_close": 24.0, "prev_ret_1": 1.0, "prev_ret_3": 1.5}}
    sig_gap = compute_intraday_signals(df_gap, T0StrategyParams(timeframe="5m", gap_fade_pct=1.2), AccountCostConfig(), daily_regime_map=reg_gap)
    assert "SELL" in sig_gap.action
    assert "GAPFADE_S" in sig_gap.setup_type

    # EXHAUST_L: prev_ret_3 = -3.5%, dips below open then prints bullish hook
    df_ex = _make_day_bars("2026-12-17", 24.0, [0.0, -0.08, -0.15, -0.22, -0.16, -0.10, -0.05, 0.0, 0.02, 0.04, 0.05, 0.05])
    reg_ex = {"2026-12-17": {"score": -0.4, "label": "空头偏反T", "prev_close": 24.2, "prev_ret_1": -1.5, "prev_ret_3": -3.5}}
    sig_ex = compute_intraday_signals(df_ex, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5), AccountCostConfig(), daily_regime_map=reg_ex)
    assert "BUY" in sig_ex.action
    assert "EXHAUST_L" in sig_ex.setup_type

    # Verify precompute_intraday_context + evaluate_signals_from_context matches compute_intraday_signals identically
    ctx = precompute_intraday_context(df_ex, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5), AccountCostConfig(), daily_regime_map=reg_ex)
    assert ctx is not None
    sig_ctx = evaluate_signals_from_context(ctx, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5))
    assert sig_ctx.action == sig_ex.action
    assert sig_ctx.reason == sig_ex.reason
    assert sig_ctx.setup_type == sig_ex.setup_type
    radar = build_setup_radar(ctx, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5))
    assert len(radar) == 4 and radar[0]["armed"] is True


def test_sector_crash_lock_blocks_catching_falling_knife() -> None:
    # Zijin drops sharply at 10:00 while sector ALSO crashes -> must trigger SECTOR_CRASH_LOCK
    offsets = [0.0, 0.02, 0.01, 0.0, -0.02, -0.05, -0.25, -0.30, -0.35, -0.38, -0.40, -0.42]
    df = _make_day_bars("2026-12-15", 25.0, offsets)
    sec_df = pd.DataFrame(
        {
            "ts": df["ts"],
            "sector_ret": [0.0, 0.05, 0.02, 0.0, -0.10, -0.25, -0.90, -1.10, -1.20, -1.25, -1.30, -1.35],
            "hs300_ret": [0.0] * len(df),
            "sector_available": [True] * len(df),
        }
    )
    params = T0StrategyParams(timeframe="5m", win_bars=6, z_thresh=1.0, sector_crash_pct=0.45, min_edge_mult=1.5)
    cfg = AccountCostConfig()
    sig = compute_intraday_signals(df, params, cfg, sector_df=sec_df)

    assert "SECTOR_CRASH_LOCK" in sig.reason
    assert sig.action[6] != "BUY"


def test_daily_regime_map_uses_strict_t_minus_1_no_lookahead() -> None:
    dates = pd.date_range("2026-01-01", periods=25, freq="B").strftime("%Y-%m-%d").tolist()
    closes = [24.0 + i * 0.15 for i in range(24)] + [15.0]  # Crash on final day 25
    daily_df = pd.DataFrame({"trade_date": dates, "close": closes})
    reg = compute_daily_regime_map(daily_df)
    # Day 25 regime MUST reflect up to Day 24 (bullish), NOT Day 25's own crash!
    assert reg[dates[-1]]["score"] > 0.2
    cfg = AccountCostConfig()
    assert cfg.commission_bps == 0.0 and cfg.min_commission_rmb == 0.0
    assert 0.0012 < round_trip_cost_rate(25.0, cfg) < 0.0015


def test_live_intraday_regime_bridge_and_natural_z_and_1m_trend_guard() -> None:
    daily_dates = pd.date_range("2026-11-10", periods=25, freq="B").strftime("%Y-%m-%d").tolist()
    daily_df = pd.DataFrame({"trade_date": daily_dates, "close": [24.0 + i * 0.05 for i in range(25)]})
    base_reg = compute_daily_regime_map(daily_df)
    live_day = "2026-12-20"
    bridged = extend_regime_map_for_intraday(daily_df, [live_day], base_reg)
    assert live_day in bridged
    assert abs(bridged[live_day]["prev_close"] - daily_df["close"].iloc[-1]) < 1e-6
    assert bridged[live_day]["score"] > 0.2

    # 1m monotonic rally (+2%): Z should be positive (overbought direction) and MR_S must be trend-locked
    ts_list = pd.date_range(f"{live_day} 09:30", f"{live_day} 10:45", freq="1min").strftime("%Y-%m-%d %H:%M").tolist()
    rows = []
    for i, ts in enumerate(ts_list):
        c = 25.0 * (1.0 + 0.02 * (i / max(1, len(ts_list) - 1)))
        rows.append(
            {
                "ts": ts,
                "trade_date": live_day,
                "hhmm": ts[11:16],
                "open": c - 0.005,
                "high": c + 0.01,
                "low": c - 0.01,
                "close": c,
                "volume_hands": 300.0,
                "amount": 300.0 * 100.0 * c,
                "vwap": None,
            }
        )
    df_1m = pd.DataFrame(rows)
    params = T0StrategyParams(timeframe="1m", win_bars=12, z_thresh=1.2, enable_flat_mr=True)
    cfg = AccountCostConfig()
    sig = compute_intraday_signals(df_1m, params, cfg, daily_regime_map=bridged)
    assert sig.comp_z[-1] > 0.0, f"Expected positive comp_z on rally above anchor, got {sig.comp_z[-1]}"
    assert "SELL" not in sig.action, f"Flat MR_S should be trend-locked on +2% rally: {sig.action}"
