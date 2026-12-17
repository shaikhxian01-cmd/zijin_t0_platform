"""Integration tests for A-share T+0 simulator, Walk-Forward trainer, and Bootstrap stress test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import TARGET_ASSET, AccountCostConfig, T0StrategyParams
from backend.signal_engine import compute_intraday_signals
from backend.storage import QuantStorage
from backend.t0_simulator import simulate_t0_portfolio
from backend.trainer import build_oos_block_cone, run_walk_forward_training


def _generate_synthetic_intraday_dataset(n_days: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic 5m A-share bars across `n_days` with intraday oscillations & mean-reversion."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-09-01", periods=n_days, freq="B").strftime("%Y-%m-%d").tolist()
    am_times = [f"{h:02d}:{m:02d}" for h in range(9, 12) for m in range(0, 60, 5)
                if "09:35" <= f"{h:02d}:{m:02d}" <= "11:30"]
    pm_times = [f"{h:02d}:{m:02d}" for h in range(13, 15) for m in range(0, 60, 5)
                if "13:05" <= f"{h:02d}:{m:02d}" <= "14:55"] + ["15:00"]
    slots = am_times + pm_times

    bars_5m = []
    bars_1d = []
    day_base = 24.50

    for d_idx, d in enumerate(dates):
        # Add daily drift across days
        day_base = max(18.0, day_base * (1.0 + float(rng.normal(0.0, 0.012))))
        p = day_base
        cum_amt = 0.0
        cum_shares = 0.0
        day_open = p
        day_high = p
        day_low = p

        for s_idx, hhmm in enumerate(slots):
            # Mean-reverting intraday wave around day_base + occasional sharp dips/spikes
            reversion = -0.22 * (p - day_base)
            shock = float(rng.normal(0.0, 0.08))
            if s_idx == 10 and d_idx % 2 == 0:
                shock -= 0.30  # Sharp intraday dip -> Positive-T opportunity
            elif s_idx == 24 and d_idx % 2 == 1:
                shock += 0.30  # Sharp intraday spike -> Reverse-T opportunity

            o = p
            c = max(10.0, round(p + reversion + shock, 2))
            hi = round(max(o, c) + abs(float(rng.normal(0.02, 0.02))), 2)
            lo = round(min(o, c) - abs(float(rng.normal(0.02, 0.02))), 2)
            vol_hands = float(max(300.0, rng.normal(2500.0, 600.0)))
            amt = vol_hands * 100.0 * c
            cum_amt += amt
            cum_shares += vol_hands * 100.0
            vwap = round(cum_amt / cum_shares, 4)

            bars_5m.append(
                {
                    "ts": f"{d} {hhmm}",
                    "trade_date": d,
                    "hhmm": hhmm,
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume_hands": vol_hands,
                    "amount": amt,
                    "vwap": vwap,
                }
            )
            p = c
            day_high = max(day_high, hi)
            day_low = min(day_low, lo)

        bars_1d.append(
            {
                "ts": d,
                "trade_date": d,
                "hhmm": "15:00",
                "open": day_open,
                "high": day_high,
                "low": day_low,
                "close": p,
                "volume_hands": 500000.0,
                "amount": 500000.0 * 100.0 * p,
                "vwap": p,
            }
        )

    return pd.DataFrame(bars_5m), pd.DataFrame(bars_1d)


def test_simulator_never_holds_overnight_and_respects_next_bar_fill() -> None:
    df_5m, _ = _generate_synthetic_intraday_dataset(n_days=8)
    params = T0StrategyParams(
        timeframe="5m", win_bars=8, z_thresh=1.10, min_edge_mult=1.5, enable_flat_mr=True, mr_flat_slope_max=0.5
    )
    cfg = AccountCostConfig(base_shares=50000, t_shares_per_trade=10000)

    sig = compute_intraday_signals(df_5m, params, cfg)
    sim = simulate_t0_portfolio(sig, params, cfg)

    assert len(sim["trades"]) > 0, "Expected synthetic reverting waves to trigger T+0 trades"
    for tr in sim["trades"]:
        # Strict intraday closure: entry and exit MUST be on the exact same trade_date
        assert tr["entry_ts"][:10] == tr["trade_date"]
        assert tr["exit_ts"][:10] == tr["trade_date"]
        assert tr["exit_ts"] >= tr["entry_ts"]
        if tr["exit_ts"] == tr["entry_ts"]:
            assert tr["exit_reason"] == "HARD_STOP"
        assert tr["fee_rmb"] > 0.0  # Sell stamp duty + transfer fee (zero broker commission)


def test_walk_forward_training_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "test_wf.db"
    storage = QuantStorage(db_path)
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=22)

    storage.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    storage.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")

    res = run_walk_forward_training(
        storage,
        timeframe="5m",
        lookback_days=22,
        n_folds=3,
        purge_days=1,
        base_params=T0StrategyParams(timeframe="5m", min_edge_mult=1.8),
        cost_cfg=AccountCostConfig(),
    )

    assert res["n_days"] == 22
    assert len(res["folds"]) == 3
    assert len(res["top_plateaus"]) >= 1
    assert res["stress_test"]["iterations"] == 5000
    assert len(res["stress_test"]["slippage_stress"]) == 3

    # Verify saved in SQLite history
    runs = storage.list_train_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == res["run_id"]

    # Verify 10-day Moving-Block Bootstrap wealth fan cone
    cone_days = [{"day_pnl_rmb": float((i % 5 - 1.5) * 300)} for i in range(60)]
    cone = build_oos_block_cone(cone_days, sleeve_cap=200000.0, n_paths=200)
    assert cone is not None and len(cone["x_days"]) == 25
    assert cone["p5"][-1] <= cone["p50"][-1] <= cone["p95"][-1]
