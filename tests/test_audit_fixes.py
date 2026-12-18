"""Comprehensive regression tests for all P1 & P2 audit remediations."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.app import create_app
from backend.collectors import (
    SHANGHAI_TZ,
    MarketDataCollector,
    build_synced_sector_series,
    get_market_session_info,
    is_bar_closed,
    parse_eastmoney_trends,
    resample_1m_to_5m,
)
from backend.config import COPPER_10, GOLD_10, HS300_ASSET, TARGET_ASSET, AccountCostConfig, T0StrategyParams
from backend.signal_engine import (
    compute_daily_regime_map,
    compute_intraday_signals,
    normalize_params_for_timeframe,
)
from backend.storage import QuantStorage
from backend.t0_simulator import simulate_t0_portfolio
from backend.trainer import run_bootstrap_stress_test, run_walk_forward_training
from tests.test_api_and_ws import _asgi_request, _verify_frontend_in_v8
from tests.test_simulator_and_trainer import _generate_synthetic_intraday_dataset


def test_p1_01_resample_folds_1300_into_1305_bucket() -> None:
    lines = [
        "2026-12-17 11:29,24.50,24.52,24.55,24.48,500,1225000,24.50",
        "2026-12-17 11:30,24.52,24.54,24.56,24.51,600,1472400,24.52",
        "2026-12-17 13:00,24.54,24.55,24.57,24.53,400,982000,24.54",
        "2026-12-17 13:01,24.55,24.58,24.59,24.54,700,1720600,24.55",
        "2026-12-17 13:05,24.58,24.60,24.62,24.57,800,1968000,24.58",
    ]
    bars_1m = parse_eastmoney_trends(lines)
    bars_5m = resample_1m_to_5m(bars_1m)
    hhmms = [b["hhmm"] for b in bars_5m]
    assert "13:00" not in hhmms, f"Spurious 13:00 bucket emitted: {hhmms}"
    assert hhmms == ["11:30", "13:05"]
    b1305 = bars_5m[1]
    assert b1305["open"] == 24.54
    assert b1305["close"] == 24.60
    assert b1305["volume_hands"] == 1900.0


def test_p1_02_unclosed_5m_bucket_excluded_from_sync_and_snapshot_gates(monkeypatch, tmp_path: Path) -> None:
    session_1002 = get_market_session_info(datetime(2026, 12, 17, 10, 2, tzinfo=SHANGHAI_TZ))
    bars_1m = parse_eastmoney_trends([
        "2026-12-17 09:56,24.50,24.52,24.54,24.49,500,1225000,24.51",
        "2026-12-17 10:00,24.52,24.55,24.56,24.51,600,1473000,24.53",
        "2026-12-17 10:01,24.55,24.56,24.57,24.54,400,982400,24.55",
        "2026-12-17 10:02,24.56,24.58,24.59,24.55,400,983200,24.56",
    ])
    closed_5m = resample_1m_to_5m(bars_1m, drop_unclosed_today="2026-12-17", session=session_1002)
    assert [b["hhmm"] for b in closed_5m] == ["10:00"]

    # Check live snapshot signal validity contract
    app = create_app(db_path=tmp_path / "p1_02.db")
    ctx = app.state.ctx
    # Also test sync_live_tick never persists incomplete forming 5m bucket
    monkeypatch.setattr(ctx.collector, "fetch_live_quotes", lambda *_a, **_kw: [])
    monkeypatch.setattr(ctx.collector, "fetch_live_commodities", lambda *_a, **_kw: {})
    monkeypatch.setattr(ctx.collector, "fetch_eastmoney_trends", lambda *_a, **_kw: list(bars_1m))
    import backend.collectors as col_mod
    monkeypatch.setattr(col_mod, "get_market_session_info", lambda **kw: session_1002)
    ctx.collector.sync_live_tick()
    stored_5m = ctx.storage.load_bars(TARGET_ASSET.secid, "5m")
    assert stored_5m["hhmm"].tolist() == ["10:00"], f"Incomplete forming 5m bar persisted: {stored_5m['hhmm'].tolist()}"

    # Reset DB and seed ONLY an unclosed forming 5m bar timestamped 10:05 when current Shanghai time is 10:02
    app2 = create_app(db_path=tmp_path / "p1_02_only_unclosed.db")
    ctx2 = app2.state.ctx
    ctx2.storage.upsert_bars(
        TARGET_ASSET.secid,
        "5m",
        [
            {"ts": "2026-12-17 10:05", "trade_date": "2026-12-17", "hhmm": "10:05", "open": 24.5, "high": 24.6, "low": 24.4, "close": 24.5, "volume_hands": 1000, "amount": 2450000, "vwap": 24.5},
        ],
        source="test",
    )
    import backend.app as app_mod

    monkeypatch.setattr(app_mod, "get_market_session_info", lambda **kw: get_market_session_info(datetime(2026, 12, 17, 10, 2, tzinfo=SHANGHAI_TZ), **kw))
    snap = ctx2.build_live_snapshot(timeframe="5m", days=1)
    ec = snap["execution_card"]
    assert ec["bar_closed"] is False
    assert ec["signal_valid"] is False
    assert ec["invalid_reason"] == "BAR_UNCLOSED"
    assert ec["recommended_side"] == "WAIT"
    assert ec["action"] == "HOLD"


def test_p1_03_sector_div_z_centered_without_constant_drift_bias() -> None:
    times = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05"]
    rows = []
    for i, hhmm in enumerate(times):
        c = 25.0 + i * 0.02
        rows.append({
            "ts": f"2026-12-17 {hhmm}", "trade_date": "2026-12-17", "hhmm": hhmm,
            "open": c, "high": c + 0.02, "low": c - 0.02, "close": c,
            "volume_hands": 500.0, "amount": 1250000.0, "vwap": c,
        })
    df = pd.DataFrame(rows)
    # Zijin return from first close (25.0) = [0, 0.08, 0.16, 0.24, ...]
    zj_ret = (df["close"] / df["close"].iloc[0] - 1.0) * 100.0
    # Keep constant positive spread: zijin_ret - sector_ret == +1.0% on every bar!
    sec_df = pd.DataFrame({
        "ts": df["ts"],
        "sector_ret": (zj_ret - 1.0).values,
        "hs300_ret": np.zeros(len(df)),
        "sector_available": np.ones(len(df), dtype=bool),
    })
    sig = compute_intraday_signals(df, T0StrategyParams(timeframe="5m"), AccountCostConfig(), sector_df=sec_df)
    # Constant spread across bars must yield strictly centered 0.0 sector_div_z (previously +1.30!)
    assert abs(float(sig.sector_div_z[-1])) < 1e-6


def test_p1_04_sector_equal_weight_coverage_threshold_and_open_alignment(tmp_path: Path) -> None:
    storage = QuantStorage(tmp_path / "sec.db")
    times = ["09:35", "09:40", "09:45", "09:50", "09:55", "10:00"]
    t_rows = [
        {"ts": f"2026-12-17 {t}", "trade_date": "2026-12-17", "hhmm": t, "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 500, "amount": 10000, "vwap": 25.0}
        for t in times
    ]
    target_df = pd.DataFrame(t_rows)

    # Case 1: Only 2 of 10 gold stocks present (< 50% threshold) -> sector_available MUST be False
    for idx in range(2):
        storage.upsert_bars(GOLD_10[idx].secid, "5m", t_rows, source="test")
    sec_low = build_synced_sector_series(storage, target_df, "5m")
    assert not bool(sec_low["sector_available"].any())

    # Case 2: 5 gold stocks present (equal_weight must NOT depend on asset_meta_cache mcap)
    for idx in range(5):
        gain = 4.0 if idx == 0 else 0.0
        rows_g = [
            {"ts": f"2026-12-17 {t}", "trade_date": "2026-12-17", "hhmm": t, "open": 10.0, "high": 10.5, "low": 9.9,
             "close": 10.0 if ti == 0 else 10.0 * (1.0 + gain / 100.0), "volume_hands": 500, "amount": 10000, "vwap": 10.0}
            for ti, t in enumerate(times)
        ]
        storage.upsert_bars(GOLD_10[idx].secid, "5m", rows_g, source="test")
    # Inject skewed huge live future mcap for stock #0 vs tiny for #1..4 -> equal_weight must ignore it (= 4.0 / 5 = 0.80%)
    storage.upsert_asset_snapshots([
        {"secid": GOLD_10[0].secid, "code": GOLD_10[0].code, "name": GOLD_10[0].name, "mcap_yi": 99999.0, "last_price": 10.4, "day_chg_pct": 4.0},
        {"secid": GOLD_10[1].secid, "code": GOLD_10[1].code, "name": GOLD_10[1].name, "mcap_yi": 1.0, "last_price": 10.0, "day_chg_pct": 0.0},
    ])
    sec_ok = build_synced_sector_series(storage, target_df, "5m")
    assert bool(sec_ok["sector_available"].all())
    assert abs(float(sec_ok["sector_ret"].iloc[-1]) - 0.80) < 1e-6

    # Case 3: A 5th constituent that opens halted until 09:55 (misses 09:35..09:40 baseline) is excluded -> drops count to 4 (<5 -> False)
    storage.upsert_bars(
        GOLD_10[4].secid,
        "5m",
        [],
        source="test",
    )
    s_late = QuantStorage(tmp_path / "sec_late.db")
    for idx in range(4):
        s_late.upsert_bars(GOLD_10[idx].secid, "5m", t_rows, source="test")
    late_rows = [r for r in t_rows if r["hhmm"] >= "09:55"]
    s_late.upsert_bars(GOLD_10[4].secid, "5m", late_rows, source="test")
    sec_late = build_synced_sector_series(s_late, target_df, "5m")
    assert not bool(sec_late["sector_available"].any()), "Late-starting halted constituent must not count toward 09:35 baseline"


def test_p1_05_06_tristate_recommended_side_and_ui_wait_state(monkeypatch, tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "p1_05.db")
    ctx = app.state.ctx
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=20)
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")

    # Closed weekend clock: signals MUST strictly report WAIT & signal_valid=False
    import backend.app as app_mod
    monkeypatch.setattr(app_mod, "get_market_session_info", lambda **kw: get_market_session_info(datetime(2026, 12, 19, 14, 0, tzinfo=SHANGHAI_TZ), **kw))

    sc, snap = _asgi_request(app, "GET", "/api/live/snapshot?timeframe=5m&days=3")
    assert sc == 200
    ec = snap["execution_card"]
    assert ec["signal_valid"] is False
    assert ec["recommended_side"] == "WAIT"
    assert ec["action"] == "HOLD"
    assert ec["invalid_reason"] == "MARKET_CLOSED"
    assert snap["commodities"]["advisory_only"] is True
    assert ec["cmdty_advisory_only"] is True


def test_p1_07_ma60_bear_lock_blocks_exhaust_and_mr_long() -> None:
    # Build 70 daily bars crashing from 30 -> 22 so MA60 bias < -8% and MA20 bias < -4%, plus 3d drop > 3%
    dates = pd.date_range("2026-08-01", periods=70, freq="B").strftime("%Y-%m-%d").tolist()
    closes = [30.0] * 50 + [29.0 - i * 0.35 for i in range(20)]
    daily_df = pd.DataFrame({"trade_date": dates, "close": closes})
    reg_map = compute_daily_regime_map(daily_df)
    target_day = dates[-1]
    assert reg_map[target_day]["ma60_shield"] is True

    # Construct intraday exhaustion + hook setup on target_day
    times = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05"]
    offsets = [0.0, -0.08, -0.15, -0.22, -0.16, -0.10, -0.04, 0.0]
    rows = [
        {"ts": f"{target_day} {h}", "trade_date": target_day, "hhmm": h, "open": 22.0 + off - 0.01, "high": 22.0 + off + 0.02, "low": 22.0 + off - 0.02, "close": 22.0 + off, "volume_hands": 800, "amount": 1760000, "vwap": None}
        for h, off in zip(times, offsets)
    ]
    df_int = pd.DataFrame(rows)
    sig = compute_intraday_signals(df_int, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.0), AccountCostConfig(), daily_regime_map=reg_map)
    assert "BUY" not in sig.action
    assert "MA60_BEAR_LOCK" in sig.reason


def test_p1_08_untouched_holdout_invariance(tmp_path: Path) -> None:
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=25)

    # DB A: unmodified dataset
    s_a = QuantStorage(tmp_path / "a.db")
    s_a.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    s_a.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    res_a = run_walk_forward_training(s_a, timeframe="5m", lookback_days=25, n_folds=3, purge_days=1)

    # DB B: radically corrupt prices on final 5 holdout days
    cutoff_date = sorted(df_5m["trade_date"].unique())[-5]
    df_5m_mut = df_5m.copy()
    df_1d_mut = df_1d.copy()
    mask_5 = df_5m_mut["trade_date"] >= cutoff_date
    mask_1 = df_1d_mut["trade_date"] >= cutoff_date
    df_5m_mut.loc[mask_5, ["open", "high", "low", "close"]] *= 2.5
    df_1d_mut.loc[mask_1, ["open", "high", "low", "close"]] *= 2.5

    s_b = QuantStorage(tmp_path / "b.db")
    s_b.upsert_bars(TARGET_ASSET.secid, "5m", df_5m_mut.to_dict("records"), source="test")
    s_b.upsert_bars(TARGET_ASSET.secid, "1d", df_1d_mut.to_dict("records"), source="test")
    res_b = run_walk_forward_training(s_b, timeframe="5m", lookback_days=25, n_folds=3, purge_days=1)

    # Pre-holdout selection, WF folds, OOS summary, and deployed best_params MUST be identical!
    assert res_a["selection_range"] == res_b["selection_range"]
    assert res_a["best_params"] == res_b["best_params"]
    assert res_a["folds"] == res_b["folds"]
    assert res_a["oos_summary"] == res_b["oos_summary"]
    assert res_a["holdout_range"] == res_b["holdout_range"]
    assert res_a["holdout_range"] not in res_a["selection_range"]


def test_p1_09_ledger_sql_full_summary_pagination_and_unbounded_export(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "p1_09.db")
    storage = app.state.ctx.storage
    for i in range(650):
        storage.add_ledger_trade({
            "trade_date": "2026-12-17",
            "direction": "LONG_T",
            "shares": 1000,
            "open_time": "10:00",
            "open_price": 25.0,
            "close_time": "10:30",
            "close_price": 25.10,
            "fee_rmb": 10.0,
            "net_pnl_rmb": 90.0 if i % 2 == 0 else -10.0,
            "net_pnl_pct": 0.36 if i % 2 == 0 else -0.04,
            "status": "CLOSED",
        })

    sc, p0 = _asgi_request(app, "GET", "/api/ledger?limit=50&offset=0")
    assert sc == 200
    assert len(p0["trades"]) == 50
    assert p0["pagination"]["total_count"] == 650
    assert p0["pagination"]["has_more"] is True
    assert p0["summary"]["total_closed"] == 650
    assert p0["summary"]["win_rate_pct"] == 50.0
    assert p0["summary"]["net_pnl_rmb"] == 325 * 90.0 - 325 * 10.0  # 26000.0 exact over all 650!

    sc_csv, csv_body = _asgi_request(app, "GET", "/api/ledger/export")
    assert sc_csv == 200
    csv_lines = [ln for ln in str(csv_body).strip().splitlines() if ln.strip()]
    assert len(csv_lines) == 651  # 1 header + all 650 rows, zero 500-row truncation!


def test_p2_01_02_03_04_05_06_07_audit_regressions(monkeypatch, tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "p2.db")
    ctx = app.state.ctx

    # P2-01: Internal gap detection in chunk coverage
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=20)
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    # Insert 5m bars but remove middle 6 days!
    all_dates = sorted(df_5m["trade_date"].unique())
    drop_dates = set(all_dates[6:12])
    df_gapped = df_5m[~df_5m["trade_date"].isin(drop_dates)]
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "5m", df_gapped.to_dict("records"), source="test")
    assert not ctx.storage.is_chunk_covered(TARGET_ASSET.secid, "5m", all_dates[0], all_dates[-2])
    audit = ctx.storage.get_coverage_audit(TARGET_ASSET.secid)
    assert audit["has_internal_gaps"] is True and audit["missing_5m_dates_count"] == 6

    # P2-02: Moving-Block Bootstrap preserves block structure
    trades_seq = [{"trade_date": d, "net_pnl_rmb": 100.0 if idx % 2 == 0 else -50.0} for idx, d in enumerate(all_dates)]
    d_curve = [{"trade_date": d, "day_pnl_rmb": 100.0 if idx % 2 == 0 else -50.0} for idx, d in enumerate(all_dates)]
    stress = run_bootstrap_stress_test(trades_seq, AccountCostConfig(), 25.0, n_iter=200, daily_curve=d_curve)
    assert str(stress["bootstrap_method"]).startswith("moving_block_") and stress["block_len"] >= 2

    # P2-03: 1m & 5m timeframe normalization scales hold/cooldown bar counts identically in physical minutes
    p_5m = T0StrategyParams(timeframe="5m", cooldown_bars=3, max_hold_bars=24, max_hold_short_bars=36, exhaust_drop_3d_pct=2.0)
    p_1m = normalize_params_for_timeframe(p_5m, "1m")
    assert p_1m.timeframe == "1m" and p_1m.cooldown_bars == 3
    # Generate 1m bars matching 5m physical duration & verify max_hold scales 5x in evaluate_signals_from_context
    d_str = "2026-12-17"
    ts_1m = pd.date_range(f"{d_str} 09:30", f"{d_str} 10:30", freq="1min").strftime("%Y-%m-%d %H:%M").tolist()
    df_1m_sig = pd.DataFrame([
        {"ts": t, "trade_date": d_str, "hhmm": t[11:16], "open": 24.0 - i * 0.01, "high": 24.01, "low": 23.80, "close": 24.0 - i * 0.01 if i < 25 else 23.80 + (i - 25) * 0.02, "volume_hands": 400, "amount": 960000, "vwap": None}
        for i, t in enumerate(ts_1m)
    ])
    reg_1m = {d_str: {"score": 0.0, "label": "震荡", "prev_close": 24.5, "prev_ret_1": -1.0, "prev_ret_3": -3.5}}
    sig_1m = compute_intraday_signals(df_1m_sig, p_1m, AccountCostConfig(), daily_regime_map=reg_1m)
    buy_indices = [i for i, a in enumerate(sig_1m.action) if a == "BUY"]
    assert buy_indices and sig_1m.max_hold[buy_indices[0]] == 99 * 5

    # P2-04: Unified 14:30 cutoff
    s_1432 = get_market_session_info(datetime(2026, 12, 17, 14, 32, tzinfo=SHANGHAI_TZ))
    assert s_1432["phase"] == "NO_NEW_OPEN" and s_1432["can_open_t"] is False

    # P2-05: Config 422 validation
    sc_bad, _ = _asgi_request(app, "POST", "/api/config", {"strategy": {"observe_end_hhmm": "14:40", "no_new_entry_hhmm": "14:30"}})
    assert sc_bad == 422
    sc_bad2, _ = _asgi_request(app, "POST", "/api/config", {"account": {"base_shares": 1000, "t_shares_per_trade": 5000}})
    assert sc_bad2 == 422

    # P2-06: Mutual exclusion lock when training running
    ctx.train_state["running"] = True
    sc_conflict, _ = _asgi_request(app, "POST", "/api/data/backfill", {"months": 1})
    assert sc_conflict == 409
    ctx.train_state["running"] = False

    # P2-07: Cooldown deduplication across concurrent live sync calls
    call_counter = {"n": 0}
    def _fake_sync() -> Dict[str, Any]:
        call_counter["n"] += 1
        return {"quotes_updated": 22, "bars_1m_updated": 10, "errors": []}

    monkeypatch.setattr(ctx.collector, "sync_live_tick", _fake_sync)
    r1 = ctx.sync_live_once(min_cooldown_sec=5.0, force=False)
    r2 = ctx.sync_live_once(min_cooldown_sec=5.0, force=False)
    assert call_counter["n"] == 1 and r1["cached"] is False and r2["cached"] is True

    # V8 UI DOM check with invalidated/stale closed-market snapshot too (P1-06)
    import backend.app as app_mod
    monkeypatch.setattr(app_mod, "get_market_session_info", lambda **kw: get_market_session_info(datetime(2026, 12, 19, 14, 0, tzinfo=SHANGHAI_TZ), **kw))
    _, snap = _asgi_request(app, "GET", "/api/live/snapshot?timeframe=5m&days=3")
    assert snap["execution_card"]["signal_valid"] is False
    _, st = _asgi_request(app, "GET", "/api/status")
    _, mat = _asgi_request(app, "GET", "/api/matrix")
    _, led = _asgi_request(app, "GET", "/api/ledger")
    _verify_frontend_in_v8(snap, st, {}, mat, led)


def test_smf_factor_roles_spq_isolation_hs300_mfe_and_prob_model(tmp_path: Path) -> None:
    from backend.config import PARAMETER_ROLES
    from backend.research import compute_factor_ablation, compute_setup_event_study, evaluate_oos_prob_calibration
    from backend.signal_engine import precompute_intraday_context

    # 1. Parameter role classification covers dead-knob guard when MR=False
    assert "vwap_weight" in PARAMETER_ROLES["DIAGNOSTIC_ONLY_WHEN_MR_OFF"]["fields"]
    assert "tp_surge_pct" in PARAMETER_ROLES["TRIGGER"]["fields"]

    # 2. SMF-P1-04 #6: sec_avail=False gaps must NOT push 0.0 into sp_q
    times = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "10:10"]
    rows = [
        {"ts": f"2026-12-17 {h}", "trade_date": "2026-12-17", "hhmm": h, "open": 25.0 + i * 0.02, "high": 25.05 + i * 0.02, "low": 24.95 + i * 0.02, "close": 25.0 + i * 0.02, "volume_hands": 600, "amount": 1500000, "vwap": 25.0 + i * 0.02}
        for i, h in enumerate(times)
    ]
    df_bars = pd.DataFrame(rows)
    zj_ret = (df_bars["close"] / df_bars["close"].iloc[0] - 1.0) * 100.0
    # Bars 0..2 available (+1.0 spread), bars 3..5 MISSING sector, bars 6..8 available again (+1.0 spread)
    sec_df = pd.DataFrame({
        "ts": df_bars["ts"],
        "sector_ret": (zj_ret - 1.0).values,
        "hs300_ret": np.zeros(len(df_bars)),
        "sector_available": [True, True, True, False, False, False, True, True, True],
        "hs300_available": [True] * len(df_bars),
    })
    sig_gap = compute_intraday_signals(df_bars, T0StrategyParams(timeframe="5m"), AccountCostConfig(), sector_df=sec_df)
    assert abs(float(sig_gap.sector_div_z[-1])) < 1e-6, f"Missing sector polluted sp_q with zeros: {sig_gap.sector_div_z[-1]}"

    # 3. SMF-P2-01 HS300 RS lock on EXHAUST_L
    ex_rows = [
        {"ts": f"2026-12-17 {h}", "trade_date": "2026-12-17", "hhmm": h, "open": 24.0 + off - 0.01, "high": 24.0 + off + 0.02, "low": 24.0 + off - 0.02, "close": 24.0 + off, "volume_hands": 800, "amount": 1760000, "vwap": None}
        for h, off in zip(["09:30", "09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05"], [0.0, -0.08, -0.15, -0.22, -0.16, -0.10, -0.04, 0.0])
    ]
    df_ex = pd.DataFrame(ex_rows)
    reg_ex = {"2026-12-17": {"score": 0.1, "label": "震荡", "prev_close": 24.2, "prev_ret_1": -1.0, "prev_ret_3": -3.2}}
    # Case A: HS300 strong (+1.0%) while Zijin weak (<0%) -> HS300_RS_LOCK must block BUY
    sec_strong_hs = pd.DataFrame({
        "ts": df_ex["ts"],
        "sector_ret": [0.0] * len(df_ex),
        "hs300_ret": [1.0] * len(df_ex),
        "sector_available": [True] * len(df_ex),
        "hs300_available": [True] * len(df_ex),
    })
    sig_blk = compute_intraday_signals(df_ex, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5), AccountCostConfig(), sector_df=sec_strong_hs, daily_regime_map=reg_ex)
    assert "BUY" not in sig_blk.action and "HS300_RS_LOCK" in sig_blk.reason
    # Case B: HS300 weak (-2.0%) so Zijin beats HS300 -> BUY passes!
    sec_weak_hs = sec_strong_hs.copy()
    sec_weak_hs["hs300_ret"] = -2.0
    sig_ok = compute_intraday_signals(df_ex, T0StrategyParams(timeframe="5m", exhaust_drop_3d_pct=2.5), AccountCostConfig(), sector_df=sec_weak_hs, daily_regime_map=reg_ex)
    assert "BUY" in sig_ok.action and "EXHAUST_L" in sig_ok.setup_type

    # 4. Event study, Factor ablation, MFE/MAE, T-1 pre_regime, and OOS Logistic calibration on 25-day dataset
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=25)
    storage = QuantStorage(tmp_path / "smf.db")
    storage.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    storage.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    res_tr = run_walk_forward_training(storage, timeframe="5m", lookback_days=25, n_folds=3, purge_days=1)
    assert "event_study" in res_tr and "factor_ablation" in res_tr and "prob_calibration" in res_tr
    assert res_tr["factor_ablation"][0]["stage"].startswith("0-T")
    assert "direction_breakdown" in res_tr["oos_summary"]
    assert "pre_regime_breakdown" in res_tr["oos_summary"]


def test_p0_p1_p2_ev_gate_path_metrics_circuit_breaker_and_proxy(tmp_path: Path) -> None:
    from backend.config import HS300_PROXY_510300, UNBLINDED_HOLDOUT_START
    from backend.research import fit_tp_first_logistic_model, score_tp_first_probability
    from backend.signal_engine import ComputedSignalFrame

    # 1. P1 Path Audit, Same-Bar TP/SL Conflict, Grazing Limit-Miss Stress & Dynamic Base-Shares C_T
    ts = [f"2026-12-17 {h}" for h in ("09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "10:10", "10:15", "10:20")]
    n = len(ts)
    # Signal BUY at bar 0 -> enters bar 1 open = 20.00 (with 1.5 tick slip = 20.015), TP=1.0% (20.215), SL=1.0% (19.815)
    # Bar 2 rises modestly (pre_sl_mfe), Bar 3 hits BOTH H=20.30 (>=TP) AND L=19.70 (<=SL) -> same_bar_conflict=True, SL wins
    # Signal BUY at bar 4 -> enters bar 5 open = 20.00 (+0.01=20.01), TP=1.0% (~20.21), Bar 6 grazes H=20.21 exactly -> fills at tol=0, misses at tol=0.01
    o = np.array([20.0, 20.0, 20.05, 20.0, 20.0, 20.0, 20.1, 20.05, 20.05, 20.0], dtype=float)
    h = np.array([20.02, 20.04, 20.10, 20.35, 20.02, 20.03, 20.235, 20.25, 20.10, 20.05], dtype=float)
    l = np.array([19.98, 19.98, 19.95, 19.70, 19.98, 19.98, 20.05, 20.02, 20.00, 19.98], dtype=float)
    c = np.array([20.0, 20.05, 20.08, 19.80, 20.0, 20.02, 20.12, 20.15, 20.08, 20.02], dtype=float)
    sig_path = ComputedSignalFrame(
        ts=ts,
        trade_date=["2026-12-17"] * n,
        hhmm=[t[-5:] for t in ts],
        open=o, high=h, low=l, close=c,
        volume_hands=np.full(n, 500.0),
        vwap=c.copy(), local_ema=c.copy(), anchor=c.copy(), upper=c + 0.2, lower=c - 0.2, atr=np.full(n, 0.1),
        vol_ratio=np.ones(n), price_z=np.zeros(n), sector_ret=np.zeros(n), zijin_ret=np.zeros(n),
        sector_div_z=np.zeros(n), comp_z=np.zeros(n), buy_thresh=np.full(n, 1.5), sell_thresh=np.full(n, 1.5),
        rt_cost_rate=np.full(n, 0.001), expected_edge_rate=np.full(n, 0.005), regime_score=np.zeros(n),
        action=["BUY", "HOLD", "HOLD", "HOLD", "BUY", "HOLD", "HOLD", "HOLD", "HOLD", "HOLD"],
        reason=["SIGNAL", "NONE", "NONE", "NONE", "SIGNAL", "NONE", "NONE", "NONE", "NONE", "NONE"],
        setup_type=["MR_L" if k in (0, 4) else "" for k in range(n)],
        tp_pct=np.array([1.0 if k in (0, 4) else 0.0 for k in range(n)], dtype=float),
        sl_pct=np.array([1.0 if k in (0, 4) else 0.0 for k in range(n)], dtype=float),
        max_hold=np.array([10] * n, dtype=int),
        bar_records=[],
    )
    p_path = T0StrategyParams(timeframe="5m", cooldown_bars=1, flatten_hhmm="14:52")
    cfg_80k = AccountCostConfig(base_shares=80000, t_shares_per_trade=10000, slippage_ticks=1.0, limit_miss_tol=0.0)
    sim0 = simulate_t0_portfolio(sig_path, p_path, cfg_80k)
    assert sim0["trades"][0]["exit_reason"] == "HARD_STOP"
    assert sim0["trades"][0]["same_bar_conflict"] is True
    assert sim0["trades"][0]["tp_touched"] is True
    assert sim0["trades"][0]["pre_sl_mfe_pct"] > 0.0
    assert sim0["summary"]["base_shares"] == 80000
    assert abs(sim0["summary"]["ct_rmb_per_share"] - sim0["summary"]["net_pnl_rmb"] / 80000.0) < 1e-4
    assert sim0["summary"]["path_audit"]["same_bar_conflict_cnt"] == 1

    # Grazing limit miss tolerance + continuous 1.5 tick slippage
    cfg_miss = AccountCostConfig(base_shares=80000, t_shares_per_trade=10000, slippage_ticks=1.5, limit_miss_tol=0.02)
    sim_miss = simulate_t0_portfolio(sig_path, p_path, cfg_miss)
    assert sim_miss["summary"]["path_audit"]["tp_grazed_miss_cnt"] >= 1

    # 2. P0 Multi-Outcome Asymmetric EV Model (P >= 50% yet negative EV when TP=0.9% vs SL=1.8%)
    samples = []
    for k in range(40):
        # SURGE_S SHORT_T with 55% TP wins (+900), 40% SL losses (-1800), 5% OTHER (-100) -> E[PnL] = 0.55*900 - 0.40*1800 - 5 < 0
        if k % 20 == 0:
            er, pnl = "TIME_STOP", -100.0
        elif (k % 20) <= 11:  # 11 / 20 = 55%
            er, pnl = "TAKE_PROFIT", 900.0
        else:  # 8 / 20 = 40%
            er, pnl = "HARD_STOP", -1800.0
        samples.append(
            {
                "trade_date": f"2025-01-{(k % 28) + 1:02d}",
                "direction": "SHORT_T",
                "setup_type": "SURGE_S",
                "exit_reason": er,
                "net_pnl_rmb": pnl,
                "tp_first": er == "TAKE_PROFIT",
                "mfe_pct": 1.0,
                "mae_pct": -0.8,
                "x": [0.0, 1.0, 0.0, 0.2, 0.5, 1.5, 0.6, 0.4, 1.2, 0.3, 0.1, 0.8],
            }
        )
    ev_model = fit_tp_first_logistic_model(samples)
    assert ev_model is not None and ev_model["directions"]["SHORT_T"] is not None
    assert ev_model["directions"]["LONG_T"] is None  # Strictly separated
    sc_asym = score_tp_first_probability(ev_model, samples[0]["x"], "SURGE_S", direction="SHORT_T")
    assert sc_asym["available"] is True
    assert float(sc_asym["p_win"]) > 50.0
    assert float(sc_asym["expected_pnl_rmb"]) < 0.0  # Must detect negative EV despite >50% win rate!

    # 3. P1 Independent LONG_T / SHORT_T Circuit Breaker: 3 LONG losses pause LONG_T, SHORT_T stays ACTIVE, 2 shadow wins resume
    d_list = [f"2026-12-{10 + idx:02d}" for idx in range(6)]
    cb_rows: List[Dict[str, Any]] = []
    actions: List[str] = []
    setups: List[str] = []
    for di, td in enumerate(d_list):
        # 8 bars per day
        for bi, hh in enumerate(("09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "14:52")):
            cb_rows.append({"ts": f"{td} {hh}", "trade_date": td, "hhmm": hh})
            if bi == 0:
                actions.append("BUY")
                setups.append("MR_L")
            elif bi == 3:
                actions.append("SELL")
                setups.append("MR_S")
            else:
                actions.append("HOLD")
                setups.append("")
    # Day 0..2: BUY stops out; Day 3..4: BUY wins (shadow recovery); Day 5: BUY resumed! SELL always wins!
    m_cb = len(cb_rows)
    op = np.full(m_cb, 20.0)
    hi = np.full(m_cb, 20.05)
    lo = np.full(m_cb, 19.95)
    cl = np.full(m_cb, 20.0)
    for di in range(6):
        b = di * 8
        if di < 3:
            lo[b + 2] = 19.40  # LONG_T stops out on Days 0, 1, 2
            cl[b + 2] = 19.50
        else:
            hi[b + 2] = 20.50  # LONG_T wins as shadow on Days 3 & 4 -> recovers for Day 5!
            cl[b + 2] = 20.40
        lo[b + 5] = 19.40  # SHORT_T wins TP on every day!
        cl[b + 5] = 19.50
    sig_cb = ComputedSignalFrame(
        ts=[r["ts"] for r in cb_rows],
        trade_date=[r["trade_date"] for r in cb_rows],
        hhmm=[r["hhmm"] for r in cb_rows],
        open=op, high=hi, low=lo, close=cl,
        volume_hands=np.full(m_cb, 500.0),
        vwap=cl.copy(), local_ema=cl.copy(), anchor=cl.copy(), upper=cl + 0.2, lower=cl - 0.2, atr=np.full(m_cb, 0.1),
        vol_ratio=np.ones(m_cb), price_z=np.zeros(m_cb), sector_ret=np.zeros(m_cb), zijin_ret=np.zeros(m_cb),
        sector_div_z=np.zeros(m_cb), comp_z=np.zeros(m_cb), buy_thresh=np.full(m_cb, 1.5), sell_thresh=np.full(m_cb, 1.5),
        rt_cost_rate=np.full(m_cb, 0.001), expected_edge_rate=np.full(m_cb, 0.005), regime_score=np.zeros(m_cb),
        action=actions, reason=["SIGNAL" if a != "HOLD" else "NONE" for a in actions],
        setup_type=setups,
        tp_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in actions], dtype=float),
        sl_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in actions], dtype=float),
        max_hold=np.array([4] * m_cb, dtype=int),
        bar_records=[],
    )
    p_cb = T0StrategyParams(
        timeframe="5m", cooldown_bars=0, circuit_breaker_enabled=True,
        long_circuit_max_consec_losses=3, short_circuit_max_consec_losses=3,
        circuit_min_shadow_trades=2, circuit_recovery_shadow_wins=2,
    )
    sim_cb = simulate_t0_portfolio(sig_cb, p_cb, AccountCostConfig(slippage_ticks=1.0), apply_circuit_breaker=True)
    real_long_days = [t["trade_date"] for t in sim_cb["trades"] if t["direction"] == "LONG_T"]
    real_short_days = [t["trade_date"] for t in sim_cb["trades"] if t["direction"] == "SHORT_T"]
    shadow_long_days = [t["trade_date"] for t in sim_cb["shadow_trades"] if t["direction"] == "LONG_T"]
    assert len(real_short_days) == 6  # SHORT_T stayed active all 6 days!
    assert shadow_long_days == ["2026-12-13", "2026-12-14"]  # Paused into shadow after 3 losses!
    assert "2026-12-15" in real_long_days  # Auto-recovered after 2 consecutive shadow wins!

    # 4. P2 HS300 ETF Proxy Alignment Scale Isolation
    st_proxy = QuantStorage(tmp_path / "proxy.db")
    t_rows_p = [
        {"ts": "2026-12-16 09:35", "trade_date": "2026-12-16", "hhmm": "09:35", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-16 09:40", "trade_date": "2026-12-16", "hhmm": "09:40", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-17 09:35", "trade_date": "2026-12-17", "hhmm": "09:35", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-17 09:40", "trade_date": "2026-12-17", "hhmm": "09:40", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
    ]
    st_proxy.upsert_bars(TARGET_ASSET.secid, "5m", t_rows_p, source="test")
    # Day 1 only in 000300 (~4000 pts), Day 2 only in 510300 (~4.00 CNY, -1.0% intraday)
    st_proxy.upsert_bars(HS300_ASSET.secid, "5m", [
        {"ts": "2026-12-16 09:35", "trade_date": "2026-12-16", "hhmm": "09:35", "open": 4000.0, "high": 4005.0, "low": 3995.0, "close": 4000.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-16 09:40", "trade_date": "2026-12-16", "hhmm": "09:40", "open": 4000.0, "high": 4040.0, "low": 4000.0, "close": 4040.0, "volume_hands": 100, "amount": 1000},
    ], source="test")
    st_proxy.upsert_bars(HS300_PROXY_510300.secid, "5m", [
        {"ts": "2026-12-17 09:35", "trade_date": "2026-12-17", "hhmm": "09:35", "open": 4.00, "high": 4.01, "low": 3.99, "close": 4.00, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-17 09:40", "trade_date": "2026-12-17", "hhmm": "09:40", "open": 4.00, "high": 4.00, "low": 3.95, "close": 3.96, "volume_hands": 100, "amount": 1000},
    ], source="test")
    aligned_hs = build_synced_sector_series(st_proxy, pd.DataFrame(t_rows_p), "5m")
    assert abs(float(aligned_hs["hs300_ret"].iloc[1]) - 1.0) < 1e-4
    assert abs(float(aligned_hs["hs300_ret"].iloc[3]) - (-1.0)) < 1e-4  # Never mixes 4000 vs 4.00 scale!
    hs_audit = aligned_hs.attrs["sector_meta"]["hs300_audit"]
    assert hs_audit["index_000300_days"] == 1 and hs_audit["proxy_510300_days"] == 1

    # 5. Unblinded Holdout Lock Verification (>= 2025-12-04 permanently frozen on large spans)
    df_5m_big, df_1d_big = _generate_synthetic_intraday_dataset(n_days=200)
    shift_year = lambda s: f"{int(s[:4]) - 1}{s[4:]}"
    df_5m_big["trade_date"] = df_5m_big["trade_date"].map(shift_year)
    df_5m_big["ts"] = df_5m_big["ts"].map(shift_year)
    df_1d_big["trade_date"] = df_1d_big["trade_date"].map(shift_year)
    df_1d_big["ts"] = df_1d_big["ts"].map(shift_year)
    st_lock = QuantStorage(tmp_path / "lock.db")
    st_lock.upsert_bars(TARGET_ASSET.secid, "5m", df_5m_big.to_dict("records"), source="test")
    st_lock.upsert_bars(TARGET_ASSET.secid, "1d", df_1d_big.to_dict("records"), source="test")
    res_lock = run_walk_forward_training(st_lock, timeframe="5m", lookback_days=200, n_folds=3, purge_days=1)
    assert res_lock["holdout_status"] == "UNBLINDED_USED_HISTORICAL"
    assert res_lock["holdout_range"].startswith(UNBLINDED_HOLDOUT_START[:7])
    assert res_lock["wf_range"].split(" ~ ")[1] < UNBLINDED_HOLDOUT_START
    assert len(res_lock["stress_test"].get("execution_matrix") or []) == 8


def test_v3_zero_future_data_leakage_and_canonical_event_lineage(tmp_path: Path) -> None:
    """Automated anti-leakage test: corrupting future bars after Fold 1 OOS cannot alter Fold 1 decisions or metrics."""
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=48)
    st_clean = QuantStorage(tmp_path / "clean.db")
    st_clean.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    st_clean.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    res_clean = run_walk_forward_training(st_clean, timeframe="5m", lookback_days=48, n_folds=3, purge_days=2, embargo_days=0)

    # Verify Fold 1 exact isolation against corrupting ALL data strictly after Fold 1 train_end
    f1 = res_clean["folds"][0]
    f1_train_end = f1["train_range"].split(" ~ ")[1]
    f1_oos_end = f1["oos_range"].split(" ~ ")[1]

    df_5m_tamper = df_5m.copy()
    df_1d_tamper = df_1d.copy()
    # Corrupt everything AFTER Fold 1 OOS end (Fold 2/3 & Holdout)
    m5 = df_5m_tamper["trade_date"] > f1_oos_end
    for col in ("open", "high", "low", "close"):
        df_5m_tamper.loc[m5, col] = df_5m_tamper.loc[m5, col] * 3.5
    df_5m_tamper.loc[m5, "volume_hands"] = df_5m_tamper.loc[m5, "volume_hands"] * 25.0
    m1 = df_1d_tamper["trade_date"] > f1_oos_end
    for col in ("open", "high", "low", "close"):
        df_1d_tamper.loc[m1, col] = df_1d_tamper.loc[m1, col] * 3.5

    st_tamper = QuantStorage(tmp_path / "tamper.db")
    st_tamper.upsert_bars(TARGET_ASSET.secid, "5m", df_5m_tamper.to_dict("records"), source="test")
    st_tamper.upsert_bars(TARGET_ASSET.secid, "1d", df_1d_tamper.to_dict("records"), source="test")
    res_tamper = run_walk_forward_training(st_tamper, timeframe="5m", lookback_days=48, n_folds=3, purge_days=2, embargo_days=0)

    f1_t = res_tamper["folds"][0]
    assert f1["train_range"] == f1_t["train_range"] and f1["train_range"].split(" ~ ")[1] == f1_train_end
    assert f1["selected_params"] == f1_t["selected_params"]
    assert f1["is_summary"]["net_pnl_rmb"] == f1_t["is_summary"]["net_pnl_rmb"]
    assert f1["oos_summary"]["net_pnl_rmb"] == f1_t["oos_summary"]["net_pnl_rmb"]
    assert f1["oos_summary"]["total_trades"] == f1_t["oos_summary"]["total_trades"]

    # Verify unique canonical event_id lineage across all modules
    rm = res_clean["research_manifest"]
    univ_ids = set(res_clean["canonical_signal_universe"])
    canon_ids = {r["event_id"] for r in res_clean["canonical_event_ledger"]}
    assert rm["canonical_candidate_signals"] == len(canon_ids)
    assert all(t["event_id"] in univ_ids for t in res_clean["oos_recent_trades"])
    assert all(r["event_id"] in univ_ids for r in res_clean["realistic_event_ledger"])
    for ev_r in res_clean["prob_calibration"].get("scored_events") or []:
        eid = ev_r.get("event_id", "")
        assert eid in univ_ids or eid.startswith("warmup_")


def test_v3_realistic_execution_hysteresis_tail_multiclass_and_nan_proxy(tmp_path: Path) -> None:
    from backend.config import HS300_PROXY_510300
    from backend.execution_sim import FILL_MODEL_PROVENANCE
    from backend.research import run_nested_calibration_on_samples
    from backend.signal_engine import ComputedSignalFrame

    # 1. Conservative Realistic Limit-Order Physics (Delay, Partial Fill, Repeg Timeout, Unfilled Opp Cost)
    ts = [f"2026-12-17 {h}" for h in ("09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05", "10:10", "10:15", "10:20")]
    n = len(ts)
    # Signal 1 at bar 0: EXHAUST_L fills partially & exits via REPEG_TIMEOUT
    # Signal 2 at bar 5: MR_L with tight volume & high gap fails queue -> UNFILLED_EXPIRED
    o = np.array([20.00, 20.00, 20.08, 20.15, 20.12, 20.05, 20.30, 20.35, 20.38, 20.30], dtype=float)
    h = np.array([20.02, 20.05, 20.12, 20.225, 20.18, 20.10, 20.40, 20.42, 20.40, 20.35], dtype=float)
    l = np.array([19.98, 19.98, 20.02, 20.10, 20.08, 20.02, 20.30, 20.34, 20.34, 20.25], dtype=float)
    c = np.array([20.00, 20.02, 20.10, 20.14, 20.10, 20.08, 20.36, 20.38, 20.35, 20.28], dtype=float)
    vh_real = np.full(n, 400.0)
    vh_real[6] = 2.0  # Illiquid spike bar -> cannot fill 100-share lot within participation cap -> UNFILLED_EXPIRED
    sig_real = ComputedSignalFrame(
        ts=ts,
        trade_date=["2026-12-17"] * n,
        hhmm=[t[-5:] for t in ts],
        open=o, high=h, low=l, close=c,
        volume_hands=vh_real,
        vwap=c.copy(), local_ema=c.copy(), anchor=c.copy(), upper=c + 0.2, lower=c - 0.2, atr=np.full(n, 0.12),
        vol_ratio=np.full(n, 0.8), price_z=np.zeros(n), sector_ret=np.zeros(n), zijin_ret=np.zeros(n),
        sector_div_z=np.zeros(n), comp_z=np.zeros(n), buy_thresh=np.full(n, 1.5), sell_thresh=np.full(n, 1.5),
        rt_cost_rate=np.full(n, 0.001), expected_edge_rate=np.full(n, 0.005), regime_score=np.zeros(n),
        action=["BUY", "HOLD", "HOLD", "HOLD", "HOLD", "BUY", "HOLD", "HOLD", "HOLD", "HOLD"],
        reason=["SIGNAL", "NONE", "NONE", "NONE", "NONE", "SIGNAL", "NONE", "NONE", "NONE", "NONE"],
        setup_type=["EXHAUST_L" if k == 0 else ("MR_L" if k == 5 else "") for k in range(n)],
        tp_pct=np.array([1.0 if k in (0, 5) else 0.0 for k in range(n)], dtype=float),
        sl_pct=np.array([2.0 if k in (0, 5) else 0.0 for k in range(n)], dtype=float),
        max_hold=np.array([6] * n, dtype=int),
        bar_records=[],
    )
    p_real = T0StrategyParams(timeframe="5m", cooldown_bars=0, flatten_hhmm="14:52")
    cfg_real = AccountCostConfig(
        base_shares=50000, t_shares_per_trade=10000, exec_mode="realistic",
        submit_delay_ticks=1.0, entry_ttl_bars=1, queue_base_fill=0.45,
        partial_fill_min_ratio=0.40, max_vol_participation_rate=0.50, tp_repeg_timeout_bars=1,
        repeg_penalty_ticks=1.0, exec_seed=12,
    )
    sim_r = simulate_t0_portfolio(sig_real, p_real, cfg_real)
    ea = sim_r["summary"]["execution_audit"]
    assert ea["fill_model_provenance"] == FILL_MODEL_PROVENANCE
    assert ea["unfilled_expired_cnt"] >= 1
    assert ea["total_unfilled_delay_opp_rmb"] > 0.0
    assert ea["total_delay_cost_rmb"] > 0.0
    assert len(sim_r["event_ledger"]) >= 2

    # 2. P1 Lifecycle Anti-Chatter Hysteresis: 2 shadow wins (< min_shadow_trades=3) must NOT resume ACTIVE prematurely!
    d_list = [f"2026-12-{10 + idx:02d}" for idx in range(7)]
    cb_rows: List[Dict[str, Any]] = []
    actions: List[str] = []
    setups: List[str] = []
    for di, td in enumerate(d_list):
        for bi, hh in enumerate(("09:35", "09:40", "09:45", "14:52")):
            cb_rows.append({"ts": f"{td} {hh}", "trade_date": td, "hhmm": hh})
            actions.append("BUY" if bi == 0 else "HOLD")
            setups.append("MR_L" if bi == 0 else "")
    m_cb = len(cb_rows)
    op = np.full(m_cb, 20.0)
    hi = np.full(m_cb, 20.05)
    lo = np.full(m_cb, 19.95)
    cl = np.full(m_cb, 20.0)
    for di in range(7):
        b = di * 4
        if di < 3:
            lo[b + 2] = 19.40  # 3 losses -> trips CONSEC_LOSS
            cl[b + 2] = 19.50
        else:
            hi[b + 2] = 20.50  # shadow wins on Days 3, 4 (only 2 < min 3!), 5 (now 3 shadow trades!) -> active Day 6!
            cl[b + 2] = 20.40
    sig_hyst = ComputedSignalFrame(
        ts=[r["ts"] for r in cb_rows], trade_date=[r["trade_date"] for r in cb_rows], hhmm=[r["hhmm"] for r in cb_rows],
        open=op, high=hi, low=lo, close=cl, volume_hands=np.full(m_cb, 500.0), vwap=cl.copy(), local_ema=cl.copy(),
        anchor=cl.copy(), upper=cl + 0.2, lower=cl - 0.2, atr=np.full(m_cb, 0.1), vol_ratio=np.ones(m_cb),
        price_z=np.zeros(m_cb), sector_ret=np.zeros(m_cb), zijin_ret=np.zeros(m_cb), sector_div_z=np.zeros(m_cb),
        comp_z=np.zeros(m_cb), buy_thresh=np.full(m_cb, 1.5), sell_thresh=np.full(m_cb, 1.5), rt_cost_rate=np.full(m_cb, 0.001),
        expected_edge_rate=np.full(m_cb, 0.005), regime_score=np.zeros(m_cb), action=actions,
        reason=["SIGNAL" if a != "HOLD" else "NONE" for a in actions], setup_type=setups,
        tp_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in actions], dtype=float),
        sl_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in actions], dtype=float),
        max_hold=np.array([3] * m_cb, dtype=int), bar_records=[],
    )
    p_hyst = T0StrategyParams(
        timeframe="5m", cooldown_bars=0, circuit_breaker_enabled=True,
        long_circuit_max_consec_losses=3, circuit_min_shadow_trades=3, circuit_recovery_shadow_wins=2,
    )
    sim_h = simulate_t0_portfolio(sig_hyst, p_hyst, AccountCostConfig(slippage_ticks=1.0), apply_circuit_breaker=True)
    sh_days = [t["trade_date"] for t in sim_h["shadow_trades"]]
    assert sh_days == ["2026-12-13", "2026-12-14", "2026-12-15"]  # Held in shadow for full 3 trades!
    assert "2026-12-16" in [t["trade_date"] for t in sim_h["trades"]]
    assert sim_h["lifecycle"]["LONG_T"]["cb_opportunity_cost_rmb"] > 0.0

    # 3. Tail Concentration (Top 1%/3%/5%) & P3 Multiclass Metrics
    ta = sim_h["summary"]["tail_audit"]
    assert "top1" in ta["trimmed"] and "top3" in ta["trimmed"] and "top5" in ta["trimmed"]
    assert "pnl_skewness" in ta and "max_single_win_rmb" in ta

    samples_mc = [
        {
            "event_id": f"e{k}",
            "trade_date": f"2025-{(k // 25) + 1:02d}-{(k % 25) + 1:02d}",
            "direction": "SHORT_T",
            "setup_type": "SURGE_S",
            "exit_reason": ("TAKE_PROFIT" if k % 3 == 0 else ("HARD_STOP" if k % 3 == 1 else "TIME_STOP")),
            "net_pnl_rmb": (900.0 if k % 3 == 0 else (-1400.0 if k % 3 == 1 else -50.0)),
            "tp_first": (k % 3 == 0),
            "mfe_pct": 0.9,
            "mae_pct": -0.7,
            "x": [0.0, 1.0, 0.0, 0.1, 0.3, 1.2, 0.4, 0.2, 1.0, 0.2, 0.1, 0.7],
        }
        for k in range(70)
    ]
    mc_res = run_nested_calibration_on_samples(samples_mc, base_shares=50000, min_train_trades=25)
    assert mc_res["experimental"] is True
    assert mc_res["multiclass_brier"] is not None and mc_res["multiclass_log_loss"] is not None
    assert "TP" in mc_res["class_ece_pct"]

    # 4. P2 Missing Benchmark NaN / UNAVAILABLE Handling (no 0.0 mask)
    st_nan = QuantStorage(tmp_path / "nan_hs.db")
    t_rows = [
        {"ts": "2026-12-16 09:35", "trade_date": "2026-12-16", "hhmm": "09:35", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-16 09:40", "trade_date": "2026-12-16", "hhmm": "09:40", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-17 09:35", "trade_date": "2026-12-17", "hhmm": "09:35", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-17 09:40", "trade_date": "2026-12-17", "hhmm": "09:40", "open": 25.0, "high": 25.1, "low": 24.9, "close": 25.0, "volume_hands": 100, "amount": 1000},
    ]
    st_nan.upsert_bars(TARGET_ASSET.secid, "5m", t_rows, source="test")
    st_nan.upsert_bars(HS300_PROXY_510300.secid, "5m", [
        {"ts": "2026-12-16 09:35", "trade_date": "2026-12-16", "hhmm": "09:35", "open": 4.0, "high": 4.01, "low": 3.99, "close": 4.0, "volume_hands": 100, "amount": 1000},
        {"ts": "2026-12-16 09:40", "trade_date": "2026-12-16", "hhmm": "09:40", "open": 4.0, "high": 4.04, "low": 4.0, "close": 4.04, "volume_hands": 100, "amount": 1000},
    ], source="test")
    sec_nan = build_synced_sector_series(st_nan, pd.DataFrame(t_rows), "5m")
    assert bool(sec_nan["hs300_available"].iloc[0]) is True
    assert bool(sec_nan["hs300_available"].iloc[2]) is False
    assert np.isnan(sec_nan["hs300_ret"].iloc[2])
    assert sec_nan["hs300_source"].iloc[2] == "UNAVAILABLE"
    sig_nan = compute_intraday_signals(pd.DataFrame(t_rows), T0StrategyParams(timeframe="5m"), AccountCostConfig(), sector_df=sec_nan)
    assert sig_nan.bar_records[2]["hs300_ret"] is None and sig_nan.bar_records[2]["hs300_available"] is False


def test_v3_1_p0_p1_p2_code_review_fixes() -> None:
    """
    Regression suite validating ALL V3.1 code review fixes:
      - P0-01: Chronological first-fill inside TTL (never jumps to later higher-prob bar if earlier bar fills)
      - P0-02: Strict exchange limit semantics (BUY fill <= submitted_limit; SELL fill >= submitted_limit; TP limit protected)
      - P0-03: Entry-bar OHLC TP/SL conflict explicitly recorded in `entry_bar_intrabar_ambiguity_cnt`
      - P1-01: Causal CB risk capital prefix invariance when 2nd half OOS prices are tampered
      - P1-02: `_compute_data_snapshot_hash` covers daily_df & fallback_5m_df in addition to 5m/sector
      - P1-03: Volume-constrained partial fills + residual queueing across TTL bars
      - P2-01 & P2-02: Unfilled orders incur `delay_cost_rmb == 0.0` (moved to `unfilled_delay_opp_rmb`), and `fees_mode='IGNORE_ALL'` -> exact zero fees
    """
    from backend.execution_sim import _det_uniform, evaluate_tp_limit_slice, simulate_limit_entry
    from backend.signal_engine import ComputedSignalFrame
    from backend.trainer import _compute_data_snapshot_hash, run_execution_seed_sensitivity

    # P0-01 & P0-02 Minimal Repro: u=_det_uniform(42, 'demo', 'entry_queue') ~= 0.4183;
    # Bar 1 p=0.624 (fills chronologically on bar 1!), Bar 2 deeper dip p=0.920 -> MUST return fill_bar == 1!
    u_demo = _det_uniform(42, "demo", "entry_queue")
    assert 0.40 < u_demo < 0.45
    cfg_lim = AccountCostConfig(
        t_shares_per_trade=10000, base_shares=50000, slippage_ticks=1.0, tick_size=0.01,
        submit_delay_ticks=0.5, entry_ttl_bars=2, queue_base_fill=0.58, queue_overshoot_scale=0.35,
        partial_fill_min_ratio=0.40, max_vol_participation_rate=0.50, exec_seed=42, exec_mode="realistic",
    )
    op = np.array([20.00, 20.00, 20.00], dtype=float)
    hi = np.array([20.02, 20.02, 20.01], dtype=float)
    lo = np.array([19.99, 19.98, 19.90], dtype=float)  # Bar 1 dips past arrival drift (chronological first-fill), Bar 2 plunges deeper
    cl = np.array([20.00, 20.00, 19.92], dtype=float)
    vh = np.array([2000.0, 2000.0, 5000.0], dtype=float)
    vr = np.array([1.0, 1.0, 1.2], dtype=float)
    atr_a = np.array([0.10, 0.10, 0.10], dtype=float)

    res_buy = simulate_limit_entry(
        1, op, hi, lo, cl, 0.10, 1.0, 1, 2, 10000, cfg_lim, "demo",
        vol_hands_arr=vh, vol_ratio_arr=vr, atr_arr=atr_a,
    )
    assert res_buy["filled"] is True
    assert res_buy["fill_bar"] == 1  # Chronological FIRST fill bar (P0-01), NOT bar 2!
    assert res_buy["fill_price"] <= res_buy["submitted_limit_px"]  # Strict BUY limit protection (P0-02)!

    # SELL symmetry protection (P0-02)
    op_s = np.array([20.00, 20.00, 20.00], dtype=float)
    hi_s = np.array([20.01, 20.01, 20.10], dtype=float)
    lo_s = np.array([19.98, 19.98, 19.98], dtype=float)
    res_sell = simulate_limit_entry(
        -1, op_s, hi_s, lo_s, op_s, 0.10, 1.0, 1, 2, 10000, cfg_lim, "demo",
        vol_hands_arr=vh, vol_ratio_arr=vr, atr_arr=atr_a,
    )
    assert res_sell["filled"] is True
    assert res_sell["fill_price"] >= res_sell["submitted_limit_px"]

    # TP Limit Protection (P0-02): LONG TP sell >= entry_tp, SHORT TP buy <= entry_tp
    tp_long = evaluate_tp_limit_slice(1, 20.30, 20.40, 20.10, 20.15, 0.10, 1.2, 10000, cfg_lim, "demo", 5, bar_vol_hands=5000.0)
    assert tp_long["fill_shares"] > 0 and tp_long["exit_price"] >= 20.30
    tp_short = evaluate_tp_limit_slice(-1, 19.70, 19.90, 19.60, 19.85, 0.10, 1.2, 10000, cfg_lim, "demo", 5, bar_vol_hands=5000.0)
    assert tp_short["fill_shares"] > 0 and tp_short["exit_price"] <= 19.70

    # P1-03: Tight bar volume constrains partial fill shares & carries remainder to bar 2
    vh_tiny = np.array([1000.0, 120.0, 4000.0], dtype=float)  # Bar 1 max cap < 10,000 -> remainder fills Bar 2
    cfg_vol = AccountCostConfig(**{**cfg_lim.to_dict(), "max_vol_participation_rate": 0.15, "queue_base_fill": 0.85, "partial_fill_min_ratio": 0.80})
    res_vol = simulate_limit_entry(
        1, op, hi, lo, cl, 0.10, 1.0, 1, 2, 10000, cfg_vol, "demo",
        vol_hands_arr=vh_tiny, vol_ratio_arr=vr, atr_arr=atr_a,
    )
    assert res_vol["filled"] is True and len(res_vol["slices"]) >= 2
    assert res_vol["slices"][0][1] < 10000

    # P2-01 Unfilled order incurs ZERO cash delay_cost_rmb (illiquid 5-hand bars cannot clear 100-share min lot) & P2-02 IGNORE_ALL yields ZERO fees
    op_miss = np.array([20.00, 20.50, 20.60], dtype=float)
    lo_miss = np.array([19.99, 20.495, 20.595], dtype=float)
    vh_miss = np.array([5.0, 5.0, 5.0], dtype=float)
    res_miss = simulate_limit_entry(
        1, op_miss, op_miss + 0.1, lo_miss, op_miss, 0.10, 1.0, 1, 2, 10000, cfg_lim, "miss_evt",
        vol_hands_arr=vh_miss, vol_ratio_arr=vr, atr_arr=atr_a,
    )
    assert res_miss["filled"] is False and res_miss["delay_cost_rmb"] == 0.0 and res_miss["unfilled_delay_opp_rmb"] > 0.0

    # P0-03 & P1-01 & P2-02 in full portfolio simulation
    ts_amb = [
        "2026-12-10 09:35", "2026-12-10 09:40", "2026-12-10 09:45", "2026-12-10 14:52",
        "2026-12-11 09:35", "2026-12-11 09:40", "2026-12-11 09:45", "2026-12-11 14:52",
        "2026-12-12 09:35", "2026-12-12 09:40", "2026-12-12 09:45", "2026-12-12 14:52",
    ]
    n_amb = len(ts_amb)
    # Day 0 bar 1 (entry_idx=1) spans BOTH SL (19.50) and TP (20.40) -> MUST count entry_bar_intrabar_ambiguity!
    op_a = np.full(n_amb, 20.0)
    hi_a = np.array([20.05, 20.50, 20.05, 20.05, 20.05, 20.05, 20.05, 20.05, 20.05, 20.05, 20.05, 20.05], dtype=float)
    lo_a = np.array([19.95, 19.40, 19.95, 19.95, 19.95, 19.50, 19.95, 19.95, 19.95, 19.50, 19.95, 19.95], dtype=float)
    cl_a = np.full(n_amb, 20.0)
    act_a = ["BUY" if k in (0, 4, 8) else "HOLD" for k in range(n_amb)]
    sig_base = ComputedSignalFrame(
        ts=ts_amb, trade_date=[t[:10] for t in ts_amb], hhmm=[t[-5:] for t in ts_amb],
        open=op_a, high=hi_a, low=lo_a, close=cl_a, volume_hands=np.full(n_amb, 2000.0),
        vwap=cl_a.copy(), local_ema=cl_a.copy(), anchor=cl_a.copy(), upper=cl_a + 0.2, lower=cl_a - 0.2,
        atr=np.full(n_amb, 0.1), vol_ratio=np.ones(n_amb), price_z=np.zeros(n_amb), sector_ret=np.zeros(n_amb),
        zijin_ret=np.zeros(n_amb), sector_div_z=np.zeros(n_amb), comp_z=np.zeros(n_amb),
        buy_thresh=np.full(n_amb, 1.5), sell_thresh=np.full(n_amb, 1.5), rt_cost_rate=np.full(n_amb, 0.001),
        expected_edge_rate=np.full(n_amb, 0.005), regime_score=np.zeros(n_amb), action=act_a,
        reason=["SIGNAL" if a != "HOLD" else "NONE" for a in act_a],
        setup_type=["MR_L" if a != "HOLD" else "" for a in act_a],
        tp_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in act_a], dtype=float),
        sl_pct=np.array([1.0 if a != "HOLD" else 0.0 for a in act_a], dtype=float),
        max_hold=np.array([3] * n_amb, dtype=int), bar_records=[],
    )
    p_amb = T0StrategyParams(timeframe="5m", cooldown_bars=0, circuit_breaker_enabled=True, long_circuit_max_dd_pct=1.0, circuit_min_shadow_trades=3)
    cfg_nofee = AccountCostConfig(fees_mode="IGNORE_ALL", slippage_ticks=1.0, exec_mode="deterministic")
    sim_a = simulate_t0_portfolio(sig_base, p_amb, cfg_nofee, apply_circuit_breaker=True)
    assert sim_a["summary"]["total_fees_rmb"] == 0.0
    assert sim_a["summary"]["path_audit"]["entry_bar_intrabar_ambiguity_cnt"] == 1
    assert sim_a["summary"]["path_audit"]["ohlc_conflict_policy"] == "CONSERVATIVE_SL_FIRST_NO_TICK"

    # P1-01 Causal CB Prefix Invariance: tamper 2nd half (Day 2) prices by +500% -> Day 0..1 CB state MUST match bit-for-bit!
    hi_tamper = hi_a.copy(); lo_tamper = lo_a.copy(); cl_tamper = cl_a.copy(); op_tamper = op_a.copy()
    op_tamper[8:] *= 6.0; hi_tamper[8:] *= 6.0; lo_tamper[8:] *= 6.0; cl_tamper[8:] *= 6.0
    sig_tamper = ComputedSignalFrame(
        **{**sig_base.__dict__, "open": op_tamper, "high": hi_tamper, "low": lo_tamper, "close": cl_tamper}
    )
    sim_t = simulate_t0_portfolio(sig_tamper, p_amb, cfg_nofee, apply_circuit_breaker=True)
    pref_orig = [t for t in sim_a["event_ledger"] if t["trade_date"] <= "2026-12-11"]
    pref_tamp = [t for t in sim_t["event_ledger"] if t["trade_date"] <= "2026-12-11"]
    assert pref_orig == pref_tamp

    # P1-02 Hash covers daily_df + fallback_5m_df & P1-04 CRN Seed Sensitivity
    df_t = pd.DataFrame([{"ts": "2026-12-10 09:35", "open": 20.0, "high": 20.1, "low": 19.9, "close": 20.0, "volume_hands": 100.0, "amount": 1000.0, "vwap": 20.0, "source": "test"}])
    df_s = pd.DataFrame([{"ts": "2026-12-10 09:35", "sector_ret": 0.1, "hs300_ret": 0.0, "sector_available": True, "hs300_available": False, "hs300_source": "UNAVAILABLE"}])
    df_d1 = pd.DataFrame([{"trade_date": "2026-12-10", "open": 20.0, "high": 20.1, "low": 19.9, "close": 20.0, "volume_hands": 5000.0, "amount": 1e7, "source": "test"}])
    df_d2 = pd.DataFrame([{"trade_date": "2026-12-10", "open": 20.0, "high": 20.1, "low": 19.9, "close": 22.0, "volume_hands": 5000.0, "amount": 1e7, "source": "test"}])
    h1, c1 = _compute_data_snapshot_hash(df_t, df_d1, df_s, None)
    h2, c2 = _compute_data_snapshot_hash(df_t, df_d2, df_s, None)
    assert h1 != h2 and c1["target_bars"] == c2["target_bars"] and c1["daily_bars"] != c2["daily_bars"]

    ci_out = run_execution_seed_sensitivity(sig_base, p_amb, cfg_lim, risk_reference_capital=1000000.0, n_seeds=10)
    assert ci_out["n_seeds"] == 10 and "p50" in ci_out["conservative_cb"]["ct_rmb_per_share"]


def test_v3_2_tick_quantization_zero_volume_causal_pfill_and_slice_accounting() -> None:
    """
    Regression suite validating ALL V3.2 code review fixes:
      - P0-A: Valid A-share 0.01 CNY tick quantization across 20.00/20.01, TP%, and 0.5/1.0 delay ticks (never half-cent limits)
      - P0-B: Zero/NaN/None bar volume strictly blocks execution (`0` shares) on both entry & TP
      - P1-A: Causal `p_fill_forecast_at_submit` invariant to future TTL bar tampering vs ex-post `expost_path_fill_score`
      - P1-B: Option A uniform weighted-avg partial fills recompute tick-quantized TP/SL via cancel/replace
      - P1-C: Realized 1b/3b markouts computed per fill slice `(fill_bar, shares, fill_px)` with explicit EOD censoring
      - P2: CRN distribution carries non-live-win-prob governance tag `crn_profitable_seed_pct`
    """
    from backend.execution_sim import (
        _bar_volume_lot_cap,
        evaluate_tp_limit_slice,
        is_valid_tick_price,
        quantize_order_price,
        simulate_limit_entry,
    )
    from backend.signal_engine import ComputedSignalFrame
    from backend.trainer import run_execution_seed_sensitivity

    # 1. P0-A: Quantize boundaries & limit/adverse risk protection across 20.00, 20.01, fractional TP%
    assert quantize_order_price(20.005, "BUY", 0.01, mode="limit") == 20.00  # BUY cap floors -> never breaches 20.005
    assert quantize_order_price(19.995, "SELL", 0.01, mode="limit") == 20.00  # SELL floor ceils -> never below 19.995
    assert quantize_order_price(20.01 * 1.013, "SELL", 0.01, mode="limit") == 20.28  # 20.27013 -> 20.28
    assert quantize_order_price(20.00 * 0.987, "BUY", 0.01, mode="limit") == 19.74  # exact
    assert quantize_order_price(20.01 * 0.987, "BUY", 0.01, mode="limit") == 19.74  # 19.74987 -> floor 19.74
    for px0 in (20.00, 20.01):
        for dticks in (0.0, 0.5, 1.0):
            cfg_t = AccountCostConfig(
                submit_delay_ticks=dticks, entry_ttl_bars=2, queue_base_fill=0.90,
                partial_fill_min_ratio=0.80, max_vol_participation_rate=0.50, exec_seed=7,
            )
            op_x = np.array([px0, px0, round(px0 - 0.03, 2)], dtype=float)
            hi_x = op_x + 0.05
            lo_x = np.array([px0, round(px0 - 0.02, 2), round(px0 - 0.05, 2)], dtype=float)
            cl_x = op_x.copy()
            vh_x = np.array([5000.0, 5000.0, 5000.0], dtype=float)
            res_b = simulate_limit_entry(1, op_x, hi_x, lo_x, cl_x, 0.12, 1.2, 1, 2, 10000, cfg_t, "t_tick_b", vol_hands_arr=vh_x)
            assert is_valid_tick_price(res_b["submitted_limit_px"], 0.01)
            assert all(is_valid_tick_price(sl[2], 0.01) for sl in res_b["slices"])
            assert res_b["submitted_limit_px"] <= px0 + dticks * 0.01 + 1e-9
            res_s = simulate_limit_entry(-1, op_x, hi_x, lo_x, cl_x, 0.12, 1.2, 1, 2, 10000, cfg_t, "t_tick_s", vol_hands_arr=vh_x)
            assert is_valid_tick_price(res_s["submitted_limit_px"], 0.01)
            assert all(is_valid_tick_price(sl[2], 0.01) for sl in res_s["slices"])
            assert res_s["submitted_limit_px"] >= px0 - dticks * 0.01 - 1e-9

    # Sub-tick 0.5 delay arrival drift blocks pure open graze (open=low=20.00) on start_bar, fills on bar 2 dip
    cfg_drift = AccountCostConfig(submit_delay_ticks=0.5, entry_ttl_bars=2, queue_base_fill=0.92, max_vol_participation_rate=0.5, exec_seed=1)
    op_d = np.array([20.00, 20.00, 19.99], dtype=float)
    hi_d = np.array([20.05, 20.05, 20.02], dtype=float)
    lo_d = np.array([20.00, 20.00, 19.98], dtype=float)  # bar 1 only touches 20.00 (uncompensated 0.5-tick drift misses!), bar 2 fills at 19.99!
    res_dr = simulate_limit_entry(1, op_d, hi_d, lo_d, op_d, 0.10, 1.0, 1, 2, 10000, cfg_drift, "drift_chk", vol_hands_arr=np.full(3, 5000.0))
    assert res_dr["submitted_limit_px"] == 20.00
    assert res_dr["filled"] is True and res_dr["fill_bar"] == 2

    # 2. P0-B: Zero / negative / None / NaN bar volumes strictly block execution on BOTH entry and TP
    assert _bar_volume_lot_cap(0.05, 20.1, 19.9, 0.0, 0.01, 0.15, 10000) == 0
    assert _bar_volume_lot_cap(0.05, 20.1, 19.9, -10.0, 0.01, 0.15, 10000) == 0
    assert _bar_volume_lot_cap(0.05, 20.1, 19.9, None, 0.01, 0.15, 10000) == 0
    assert _bar_volume_lot_cap(0.05, 20.1, 19.9, float("nan"), 0.01, 0.15, 10000) == 0
    assert _bar_volume_lot_cap(0.10, 20.1, 20.0, 10.0, 0.01, 0.15, 10000) == 100  # 10 hands=1000sh * 15% = 150 -> 100 board lot
    assert _bar_volume_lot_cap(0.10, 20.1, 20.0, 5000.0, 0.01, 0.15, 10000) == 10000

    res_zvol = simulate_limit_entry(
        1, np.array([20.0, 20.0, 20.0]), np.array([20.1, 20.1, 20.1]), np.array([19.8, 19.8, 19.8]), np.array([20.0, 20.0, 20.0]),
        0.10, 1.0, 1, 2, 10000, cfg_drift, "zvol_evt", vol_hands_arr=np.array([1000.0, 0.0, float("nan")]),
    )
    assert res_zvol["filled"] is False and res_zvol["fill_miss_reason"] == "VOLUME_UNAVAILABLE"
    assert evaluate_tp_limit_slice(1, 20.20, 20.30, 20.00, 20.10, 0.10, 1.0, 10000, cfg_drift, "zvol_tp", 2, bar_vol_hands=0.0)["fill_shares"] == 0
    assert evaluate_tp_limit_slice(1, 20.20, 20.30, 20.00, 20.10, 0.10, 1.0, 10000, cfg_drift, "nan_tp", 2, bar_vol_hands=float("nan"))["miss_reason"] == "VOLUME_UNAVAILABLE"

    # 3. P1-A: Causal `p_fill_forecast_at_submit` invariant to future TTL bar tampering while `expost_path_fill_score` responds
    cfg_causal = AccountCostConfig(submit_delay_ticks=0.5, entry_ttl_bars=2, queue_base_fill=0.45, queue_overshoot_scale=0.35, max_vol_participation_rate=0.5, exec_seed=1)
    lo_base = np.array([20.00, 19.99, 19.99], dtype=float)
    lo_deep = np.array([20.00, 19.99, 19.50], dtype=float)
    res_f1 = simulate_limit_entry(1, op_d, np.array([20.02, 20.02, 20.02]), lo_base, op_d, 0.10, 1.0, 1, 2, 10000, cfg_causal, "causal_f", vol_hands_arr=np.full(3, 5000.0))
    res_f2 = simulate_limit_entry(1, op_d, np.array([20.02, 20.02, 20.02]), lo_deep, op_d, 0.10, 1.0, 1, 2, 10000, cfg_causal, "causal_f", vol_hands_arr=np.full(3, 5000.0))
    assert res_f1["p_fill_forecast_at_submit"] == res_f2["p_fill_forecast_at_submit"]
    assert res_f2["expost_path_fill_score"] > res_f1["expost_path_fill_score"]

    # Check live action ladder & audit_tick_compliance boundary (VWAP accounting cost vs order/slice ticks)
    from backend.app import _build_action_ladder
    from backend.execution_sim import audit_tick_compliance

    try:
        audit_tick_compliance([])  # type: ignore[arg-type]
        raise AssertionError("Expected TypeError when list is passed to audit_tick_compliance")
    except TypeError:
        pass

    lad = _build_action_ladder(25.003, 25.01, 0.14, 0.00052, T0StrategyParams(), AccountCostConfig(), 10000)
    for grp in (lad["long_t"], lad["short_t"]):
        for tier in grp:
            assert tier["breakeven_is_theoretical_ref"] is True
            for k in ("entry_price", "tp_price", "sl_price", "breakeven_tick_price"):
                assert is_valid_tick_price(tier[k], 0.01)

    t_live = audit_tick_compliance(
        {
            "action_ladder": lad,
            "execution_card": {
                "long_t_breakeven_price": 25.013,
                "short_t_breakeven_price": 24.997,
                "long_t_breakeven_tick_price": 25.02,
                "short_t_breakeven_tick_price": 24.99,
                "breakeven_is_theoretical_ref": True,
                "suggested_tp_price": 25.25,
                "long_t_stop_price": 24.75,
                "short_t_stop_price": 25.25,
            },
        },
        tick_size=0.01,
    )
    assert t_live["non_tick_order_slice_prices_count"] == 0
    assert t_live["coverage_breakdown"]["live_ladder_prices_checked"] == 24
    assert t_live["coverage_breakdown"]["live_card_prices_checked"] == 5

    # Ledger-only payload (mimicking WF JSON archives without `trades`): must compute VWAP directly from fill_slices
    t_ledger_only = audit_tick_compliance(
        {
            "realistic_event_ledger": [
                {"event_id": "e1", "lifecycle_status": "ACTIVE", "submitted_limit_px": 8.73, "fill_slices": [[1, 9600, 8.73], [2, 400, 8.71]]},
                {"event_id": "e2", "lifecycle_status": "PAUSED_SHADOW", "submitted_limit_px": 9.10, "fill_slices": [[3, 6000, 9.10], [4, 4000, 9.09]]},
                {"event_id": "e3", "lifecycle_status": "ACTIVE", "submitted_limit_px": 9.20, "fill_slices": [[5, 10000, 9.20]]},
                {"event_id": "e4", "lifecycle_status": "ACTIVE", "submitted_limit_px": 9.30, "fill_slices": []},
            ]
        },
        tick_size=0.01,
    )
    assert t_ledger_only["non_tick_order_slice_prices_count"] == 0
    assert t_ledger_only["accounting_vwap_rows_checked"] == 3
    assert t_ledger_only["accounting_vwap_multi_slice_rows"] == 2
    assert t_ledger_only["accounting_vwap_non_tick_rows"] == 2
    assert t_ledger_only["cb_active_vwap_rows_checked"] == 2
    assert t_ledger_only["cb_active_multi_slice_rows"] == 1
    assert t_ledger_only["cb_active_vwap_non_tick_rows"] == 1
    assert any("exit_price" in s for s in t_ledger_only["uncovered_fields"])

    t_aud = audit_tick_compliance(
        {
            "event_ledger": [
                {"event_id": "e1", "submitted_limit_px": 8.73, "fill_slices": [[1, 9600, 8.73], [2, 400, 8.71]]},
            ],
            "trades": [
                {"event_id": "e1", "entry_price": 8.7292, "exit_price": 8.85, "fill_slices_cnt": 2},
            ],
        },
        tick_size=0.01,
    )
    assert t_aud["non_tick_order_slice_prices_count"] == 0
    assert t_aud["accounting_vwap_rows_checked"] == 1
    assert t_aud["accounting_vwap_non_tick_rows"] == 1
    assert t_aud["coverage_breakdown"]["realistic_trade_exit_prices_checked"] == 1

    # 4. P1-B & P1-C: Multi-slice partial fill triggers Cancel/Replace TP/SL on updated avg cost & computes exact slice markouts + EOD censoring
    ts_m = ["2026-12-17 09:35", "2026-12-17 09:40", "2026-12-17 09:45", "2026-12-17 09:50", "2026-12-17 09:55", "2026-12-17 10:00"]
    n_m = len(ts_m)
    # Signal BUY at bar 0:
    # - bar 1 (open=20.00, low=19.95, vh=400) fills partial slice 1 at 20.00 (part cap ~5400/6000)
    # - bar 2 (open=19.90, low=19.88, vh=2000) fills remaining slice 2 at 19.90 -> new weighted avg < 20.00!
    #   Original 1.0% TP from 20.00 would be 20.20 (NOT hit by bar 3 high=20.16),
    #   while Cancel/Replace 1.0% TP from updated avg (~19.95 -> ~20.15) IS hit on bar 3!
    o_m = np.array([20.00, 20.00, 19.90, 20.05, 20.00, 20.00], dtype=float)
    h_m = np.array([20.02, 20.04, 19.95, 20.17, 20.05, 20.05], dtype=float)
    l_m = np.array([19.98, 19.94, 19.88, 20.00, 19.98, 19.98], dtype=float)
    c_m = np.array([20.00, 19.95, 19.92, 20.15, 20.02, 20.00], dtype=float)
    vh_m = np.array([2000.0, 420.0, 2000.0, 5000.0, 5000.0, 5000.0], dtype=float)
    sig_m = ComputedSignalFrame(
        ts=ts_m, trade_date=["2026-12-17"] * n_m, hhmm=[t[-5:] for t in ts_m],
        open=o_m, high=h_m, low=l_m, close=c_m, volume_hands=vh_m,
        vwap=c_m.copy(), local_ema=c_m.copy(), anchor=c_m.copy(), upper=c_m + 0.2, lower=c_m - 0.2,
        atr=np.full(n_m, 0.10), vol_ratio=np.full(n_m, 1.2), price_z=np.zeros(n_m),
        sector_ret=np.zeros(n_m), zijin_ret=np.zeros(n_m), sector_div_z=np.zeros(n_m), comp_z=np.zeros(n_m),
        buy_thresh=np.full(n_m, 1.5), sell_thresh=np.full(n_m, 1.5), rt_cost_rate=np.full(n_m, 0.001),
        expected_edge_rate=np.full(n_m, 0.005), regime_score=np.zeros(n_m),
        action=["BUY"] + ["HOLD"] * (n_m - 1), reason=["SIGNAL"] + ["NONE"] * (n_m - 1),
        setup_type=["EXHAUST_L"] + [""] * (n_m - 1), tp_pct=np.array([1.0] + [0.0] * (n_m - 1)),
        sl_pct=np.array([3.0] + [0.0] * (n_m - 1)), max_hold=np.array([5] * n_m, dtype=int), bar_records=[],
    )
    cfg_m = AccountCostConfig(
        base_shares=50000, t_shares_per_trade=10000, exec_mode="realistic",
        submit_delay_ticks=0.0, entry_ttl_bars=2, queue_base_fill=0.90,
        partial_fill_min_ratio=0.50, max_vol_participation_rate=0.15, exec_seed=1,
    )
    sim_m = simulate_t0_portfolio(sig_m, T0StrategyParams(timeframe="5m", cooldown_bars=0), cfg_m)
    tr_m = sim_m["trades"][0]
    ev_m = sim_m["event_ledger"][0]
    assert len(ev_m["fill_slices"]) == 2 and tr_m["cancel_replace_cnt"] == 1
    assert tr_m["exit_reason"] == "TAKE_PROFIT"
    assert is_valid_tick_price(tr_m["exit_price"], 0.01)
    # Exact slice-level markout verification from individual slice fill_bar + fill_px:
    exp_m1 = sum((c_m[bs + 1] - pxs) * shs for bs, shs, pxs in ev_m["fill_slices"])
    exp_m3 = sum((c_m[bs + 3] - pxs) * shs for bs, shs, pxs in ev_m["fill_slices"])
    assert abs(tr_m["markout_1b_rmb"] - round(exp_m1, 2)) < 1e-6
    assert abs(tr_m["markout_3b_rmb"] - round(exp_m3, 2)) < 1e-6
    assert tr_m["markout_1b_valid_shares"] == 10000 and tr_m["markout_3b_valid_shares"] == 10000

    # EOD-censored slice verification: trigger on bar 3 -> fill on bar 4 (only 1 bar left before end_i=6!)
    sig_eod = ComputedSignalFrame(
        **{
            **sig_m.__dict__,
            "action": ["HOLD", "HOLD", "HOLD", "BUY", "HOLD", "HOLD"],
            "setup_type": ["", "", "", "EXHAUST_L", "", ""],
            "tp_pct": np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
            "sl_pct": np.array([0.0, 0.0, 0.0, 3.0, 0.0, 0.0]),
        }
    )
    sim_eod = simulate_t0_portfolio(sig_eod, T0StrategyParams(timeframe="5m", cooldown_bars=0), cfg_m)
    tr_eod = sim_eod["trades"][0]
    assert tr_eod["markout_1b_valid_shares"] == tr_eod["shares"]
    assert tr_eod["markout_3b_censored_shares"] == tr_eod["shares"] and tr_eod["markout_3b_valid_shares"] == 0
    assert tr_eod["markout_3b_rmb"] == 0.0

    # 5. P2 CRN seed interpretation metadata & full raw simulator audit coverage
    t_sim = audit_tick_compliance(sim_m, tick_size=0.01)
    assert t_sim["non_tick_order_slice_prices_count"] == 0
    assert t_sim["coverage_breakdown"]["realistic_trade_exit_prices_checked"] >= 1
    assert t_sim["accounting_vwap_multi_slice_rows"] == 1
    ci_v32 = run_execution_seed_sensitivity(sig_m, T0StrategyParams(timeframe="5m"), cfg_m, risk_reference_capital=1000000.0, n_seeds=6)
    assert ci_v32["crn_interpretation"] == "FIXED_PATH_QUEUE_SENSITIVITY_NOT_LIVE_WIN_PROB"
    assert "crn_profitable_seed_pct" in ci_v32["conservative_cb"]


def test_v3_3_signal_rebuilds_two_stage_optimizer_pbo_dsr_and_hs300_honesty(tmp_path: Path) -> None:
    """Verify V3.3 paused_shadow, reversal EXHAUST_L, GAPFADE B/C zero-lookahead, HS300 status, 6b markout, DSR/PBO, and Stage-2 selection."""
    from backend.research import compute_deflated_sharpe_ratio, compute_pbo_cscv
    from backend.signal_engine import (
        compute_daily_regime_map,
        evaluate_signals_from_context,
        extend_regime_map_for_intraday,
        precompute_intraday_context,
        summarize_hs300_filter_status,
    )
    from backend.trainer import run_walk_forward_training
    from tests.test_simulator_and_trainer import _generate_synthetic_intraday_dataset

    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=22)
    cfg = AccountCostConfig(base_shares=50000, t_shares_per_trade=10000, exec_mode="realistic")
    p_base = T0StrategyParams(
        timeframe="5m",
        exhaust_drop_3d_pct=0.1,
        gap_fade_pct=0.1,
        surge_up_1d_pct=0.1,
        use_hs300_rs_filter=True,
    )
    reg = extend_regime_map_for_intraday(df_1d, sorted(df_5m["trade_date"].unique()), compute_daily_regime_map(df_1d))
    ctx = precompute_intraday_context(df_5m, p_base, cfg, daily_regime_map=reg)
    assert ctx is not None

    # 1. Honest HS300 status: missing benchmark data -> DATA_UNAVAILABLE_DISABLED (never claims ACTIVE)
    hs_miss = summarize_hs300_filter_status(ctx, p_base)
    assert hs_miss["status"] == "DATA_UNAVAILABLE_DISABLED" and hs_miss["coverage_pct"] == 0.0
    hs_off = summarize_hs300_filter_status(ctx, T0StrategyParams(**{**p_base.to_dict(), "use_hs300_rs_filter": False}))
    assert hs_off["status"] == "DISABLED_BY_CONFIG"

    # 2. Causal paused_shadow removes all EXHAUST_L signals cleanly while leaving short signals intact
    sig_leg = evaluate_signals_from_context(ctx, p_base, include_records=False)
    sig_paused = evaluate_signals_from_context(
        ctx, T0StrategyParams(**{**p_base.to_dict(), "long_t_mode": "paused_shadow"}), include_records=False
    )
    assert sum(1 for st in sig_paused.setup_type if st == "EXHAUST_L") == 0
    assert sum(1 for st in sig_paused.setup_type if st in ("GAPFADE_S", "SURGE_S")) == sum(
        1 for st in sig_leg.setup_type if st in ("GAPFADE_S", "SURGE_S")
    )

    # 3. Causal invariance for v3_3_reversal and GAPFADE_S B/C (tampering future day bars never changes earlier bar flags)
    cutoff = 120
    df_fut = df_5m.copy()
    df_fut.loc[cutoff + 1 :, "close"] = df_fut.loc[cutoff + 1 :, "close"] * 1.15
    df_fut.loc[cutoff + 1 :, "high"] = df_fut.loc[cutoff + 1 :, "high"] * 1.15
    ctx_fut = precompute_intraday_context(df_fut, p_base, cfg, daily_regime_map=reg)
    assert ctx_fut is not None
    for mode_kw in (
        {"long_t_mode": "v3_3_reversal"},
        {"gapfade_mode": "failed_bounce"},
        {"gapfade_mode": "orderflow_proxy"},
    ):
        pm = T0StrategyParams(**{**p_base.to_dict(), **mode_kw})
        s_a = evaluate_signals_from_context(ctx, pm, start_idx=0, end_idx=cutoff + 1, include_records=False)
        s_b = evaluate_signals_from_context(ctx_fut, pm, start_idx=0, end_idx=cutoff + 1, include_records=False)
        assert s_a.action[: cutoff + 1] == s_b.action[: cutoff + 1]
        assert s_a.setup_type[: cutoff + 1] == s_b.setup_type[: cutoff + 1]

    # 4. DSR penalizes multi-testing & CSCV PBO bounds check
    rng = np.random.default_rng(7)
    daily_pos = rng.normal(250.0, 600.0, size=120)
    dsr_1 = compute_deflated_sharpe_ratio(daily_pos, n_trials=1)
    dsr_200 = compute_deflated_sharpe_ratio(daily_pos, n_trials=200)
    assert dsr_1["available"] and dsr_200["dsr"] < dsr_1["dsr"]
    cand_mat = np.vstack([daily_pos, rng.normal(-50.0, 600.0, size=120), rng.normal(100.0, 600.0, size=120)])
    pbo_res = compute_pbo_cscv(cand_mat, n_slices=6)
    assert pbo_res["available"] and 0.0 <= pbo_res["pbo"] <= 1.0

    # 5. End-to-end WF with Stage-2 realistic execution-aware optimizer
    db_file = tmp_path / "v33_test.db"
    st = QuantStorage(db_file)
    st.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    st.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    res_wf = run_walk_forward_training(
        st,
        timeframe="5m",
        lookback_days=0,
        n_folds=3,
        purge_days=1,
        embargo_days=0,
        base_params=T0StrategyParams(timeframe="5m", long_t_mode="paused_shadow", gapfade_mode="failed_bounce"),
        cost_cfg=AccountCostConfig(fees_mode="ZERO_COMM_STATUTORY_TAX"),
        selection_mode="realistic_two_stage",
    )
    rm = res_wf["research_manifest"]
    assert rm["selection_mode"] == "realistic_two_stage"
    assert rm["long_t_mode"] == "paused_shadow"
    assert rm["gapfade_mode"] == "failed_bounce"
    assert rm["hs300_filter_status"]["status"] == "DATA_UNAVAILABLE_DISABLED"
    assert "realistic_positive_folds" in rm
    assert "deflated_sharpe_ratio" in res_wf and "pbo_cscv" in res_wf and "exit_diagnostics" in res_wf
    assert all("markout_6b_rmb" in ev for ev in res_wf["realistic_event_ledger"])
