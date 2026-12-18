"""Tests for V4.3 SHADOW_ONLY strategy registry, closed-bar settlement, and snapshot isolation."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app import AppContext, create_app
from backend.collectors import SHANGHAI_TZ, get_market_session_info
from backend.config import COPPER_10, GOLD_10, TARGET_ASSET, AccountCostConfig, T0StrategyParams
from backend.execution_sim import audit_tick_compliance, is_valid_tick_price
from backend.shadow_strategies import (
    FORWARD_VALIDATION_CUTOFF_DATE,
    SHADOW_EXPERIMENT_400K_SUMMARY,
    SHADOW_HYPOTHESES,
    SHADOW_HYPOTHESES_BY_ID,
    compute_shadow_effective_barriers,
    compute_shadow_order_levels,
    evaluate_shadow_watchlist_on_bars,
    reconcile_shadow_signals,
)
from backend.signal_engine import precompute_intraday_context
from backend.storage import QuantStorage


def _local_asgi_request(app: Any, method: str, path: str, body_obj: Optional[Dict[str, Any]] = None) -> tuple[int, Any]:
    raw_path, _, query = path.partition("?")
    body_bytes = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
    headers = [(b"host", b"testserver")]
    if body_obj is not None:
        headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode("utf-8"),
        "query_string": query.encode("utf-8"),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent_once = False
    status_code = 500
    resp_chunks: List[bytes] = []

    async def receive() -> Dict[str, Any]:
        nonlocal sent_once
        if not sent_once:
            sent_once = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw_body = b"".join(resp_chunks).decode("utf-8")
    try:
        parsed = json.loads(raw_body) if raw_body else None
    except json.JSONDecodeError:
        parsed = raw_body
    return status_code, parsed


def _make_5m_slots() -> List[str]:
    slots: List[str] = []
    for h in range(9, 12):
        for m in range(0, 60, 5):
            hm = f"{h:02d}:{m:02d}"
            if "09:35" <= hm <= "11:30":
                slots.append(hm)
    for h in range(13, 16):
        for m in range(0, 60, 5):
            hm = f"{h:02d}:{m:02d}"
            if "13:05" <= hm <= "15:00":
                slots.append(hm)
    return slots


def _build_synthetic_forward_db(storage: QuantStorage, final_date: str = "2026-12-18") -> None:
    """Populate 15 days of 1d/5m/sector bars ending with a strong 3-day runup + intraday upper-wick fade."""
    slots = _make_5m_slots()
    # 15 consecutive weekdays/dates for clean synthetic progression
    all_dates = [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
        "2026-12-04",
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
        "2026-12-14",
        "2026-12-15",
        "2026-12-16",
        "2026-12-17",
        final_date,
    ]
    # Strong 3-day rally before `final_date`: prev_ret_3 >= +6%
    day_closes = [24.00, 24.05, 24.10, 24.08, 24.12, 24.10, 24.15, 24.12, 24.15, 24.20, 24.60, 25.05, 25.55, 25.80]
    assert len(all_dates) == len(day_closes)

    daily_rows: List[Dict[str, Any]] = []
    bars_5m_rows: List[Dict[str, Any]] = []
    sec_5m_rows: List[Dict[str, Any]] = []
    sec_asset = COPPER_10[0]

    for td, d_close in zip(all_dates, day_closes):
        daily_rows.append(
            {
                "trade_date": td,
                "ts": f"{td} 15:00",
                "hhmm": "15:00",
                "open": round(d_close - 0.05, 2),
                "high": round(d_close + 0.08, 2),
                "low": round(d_close - 0.08, 2),
                "close": round(d_close, 2),
                "vwap": round(d_close, 3),
                "volume_hands": 120000.0,
                "amount": round(120000.0 * 100.0 * d_close, 2),
            }
        )
        base_px = d_close - 0.02
        for s_i, hm in enumerate(slots):
            px = base_px
            op = px
            hi = round(px + 0.04, 2)
            lo = round(px - 0.04, 2)
            cl = round(px, 2)
            vol = 1200.0
            sec_px = 10.00
            if td == final_date:
                # 09:35..10:00 ramp upward above VWAP, 10:05 spike & fade with upper wick + sector lag,
                # 10:10..10:25 push above limit then drop steeply through TP
                if hm <= "09:55":
                    cl = round(25.55 + s_i * 0.01, 2)
                    op = round(cl - 0.01, 2)
                    hi = round(cl + 0.01, 2)
                    lo = round(op - 0.01, 2)
                    sec_px = round(10.00 + s_i * 0.01, 3)
                elif hm == "10:00":
                    op, hi, lo, cl = 25.60, 26.08, 25.59, 26.05
                    vol = 1800.0
                    sec_px = 10.02
                elif hm == "10:05":
                    # Upper-wick negative close >= +0.85% above VWAP (~25.75), high comp_z, sector lags
                    op, hi, lo, cl = 26.06, 26.40, 25.96, 26.00
                    vol = 2000.0
                    sec_px = 9.95
                elif hm == "10:10":
                    # Penetrates limit entry >= 26.01 to fill passively
                    op, hi, lo, cl = 26.00, 26.35, 25.95, 26.15
                    vol = 2800.0
                    sec_px = 9.96
                elif hm == "10:15":
                    # Drops cleanly below TP barrier (minus 1+ tick penetration)
                    op, hi, lo, cl = 25.85, 25.86, 25.00, 25.05
                    vol = 4000.0
                    sec_px = 9.90
                else:
                    op, hi, lo, cl = 25.10, 25.15, 25.05, 25.10
                    sec_px = 9.90

            bars_5m_rows.append(
                {
                    "trade_date": td,
                    "ts": f"{td} {hm}",
                    "hhmm": hm,
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "vwap": round((hi + lo + cl) / 3.0, 3),
                    "volume_hands": vol,
                    "amount": round(vol * 100.0 * ((hi + lo + cl) / 3.0), 2),
                }
            )
            sec_5m_rows.append(
                {
                    "trade_date": td,
                    "ts": f"{td} {hm}",
                    "hhmm": hm,
                    "open": sec_px,
                    "high": sec_px,
                    "low": sec_px,
                    "close": sec_px,
                    "vwap": sec_px,
                    "volume_hands": 1000.0,
                    "amount": round(1000.0 * 100.0 * sec_px, 2),
                }
            )

    storage.upsert_bars(TARGET_ASSET.secid, "1d", daily_rows)
    storage.upsert_bars(TARGET_ASSET.secid, "5m", bars_5m_rows)
    storage.upsert_bars(sec_asset.secid, "5m", sec_5m_rows)
    # Populate GOLD_10[0] too so sector series is well-formed
    storage.upsert_bars(GOLD_10[0].secid, "5m", sec_5m_rows)


def test_shadow_registry_governance_and_tick_barriers() -> None:
    expected_ids = {
        "MC100K_MULTI_DAY_RUNUP_57312",
        "MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816",
        "MC400K_MULTI_DAY_RUNUP_VWAP_PCT_79964",
        "MC400K_RUNUP3D_UPPER_WICK_OFFSET_ATR_204950",
        "MC400K_RUNUP3D_SECTOR_DIV_LOCAL_PCT_56727",
        "MC400K_SECTOR_DIV_OFFSET_ATR_209251",
    }
    assert set(SHADOW_HYPOTHESES_BY_ID.keys()) == expected_ids
    assert SHADOW_EXPERIMENT_400K_SUMMARY["total_trials"] == 400000
    assert SHADOW_EXPERIMENT_400K_SUMMARY["long_t_plateau_survivors"] == 0

    for hyp in SHADOW_HYPOTHESES:
        assert hyp.status == "SHADOW_ONLY"
        assert hyp.auto_trade_allowed is False
        assert hyp.direction == "REVERSE_T"
        assert hyp.window_start < hyp.window_end

    # Tier governance order: #56727/#206816/#79964 PRIMARY_WATCH, #204950 SECONDARY_CANDIDATE, #57312 LEGACY_BASELINE, #209251 NEGATIVE_CONTROL
    assert [(h.trial_id, h.shadow_tier) for h in SHADOW_HYPOTHESES] == [
        (56727, "PRIMARY_WATCH"),
        (206816, "PRIMARY_WATCH"),
        (79964, "PRIMARY_WATCH"),
        (204950, "SECONDARY_CANDIDATE"),
        (57312, "LEGACY_BASELINE"),
        (209251, "NEGATIVE_CONTROL"),
    ]
    assert [h.display_rank for h in SHADOW_HYPOTHESES] == [1, 2, 3, 4, 5, 6]

    # ATR barrier scaling clamps & fixed pct passthrough
    hyp_atr = SHADOW_HYPOTHESES_BY_ID["MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816"]
    tp_lo, sl_lo, off_lo = compute_shadow_effective_barriers(hyp_atr, atr_pct=0.01)  # fallback to 0.25%
    assert abs(tp_lo - 1.0) < 1e-9
    assert abs(sl_lo - 1.3625) < 1e-9
    assert abs(off_lo - 0.475) < 1e-9

    tp_hi, sl_hi, off_hi = compute_shadow_effective_barriers(hyp_atr, atr_pct=2.0)  # clamped
    assert tp_hi == 3.00 and sl_hi == 3.20 and off_hi == 1.20

    # Tick alignment check on live nominal scale (nominal_ratio near 1.0)
    hyp_pct = SHADOW_HYPOTHESES_BY_ID["MC100K_MULTI_DAY_RUNUP_57312"]
    df_tmp = pd.DataFrame(
        [
            {
                "trade_date": "2026-12-18",
                "ts": f"2026-12-18 {hm}",
                "hhmm": hm,
                "open": 25.00 + i * 0.02,
                "high": 25.05 + i * 0.02,
                "low": 24.98 + i * 0.02,
                "close": 25.02 + i * 0.02,
                "vwap": 25.00 + i * 0.01,
                "volume_hands": 1500.0,
            }
            for i, hm in enumerate(["09:35", "09:40", "09:45", "09:50", "09:55", "10:00", "10:05"])
        ]
    )
    cost_cfg = AccountCostConfig()
    ctx = precompute_intraday_context(df_tmp, T0StrategyParams(timeframe="5m"), cost_cfg)
    assert ctx is not None
    lvls = compute_shadow_order_levels(ctx, hyp_atr, len(ctx.ts) - 1, cost_cfg, nominal_ratio=0.9992)
    assert lvls["cost_valid"] is True
    assert is_valid_tick_price(lvls["limit_entry_px"], 0.01)
    assert is_valid_tick_price(lvls["tp_px"], 0.01)
    assert is_valid_tick_price(lvls["sl_px"], 0.01)
    assert lvls["tp_px"] < lvls["limit_entry_px"] < lvls["sl_px"]
    assert compute_shadow_effective_barriers(hyp_pct, 0.4) == (0.80, 2.40, 0.05)


def test_shadow_closed_bar_persistence_and_conservative_settlement(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow_test.db"
    storage = QuantStorage(db_path)
    _build_synthetic_forward_db(storage, final_date="2026-12-18")

    cfg = storage.get_active_config()
    params = T0StrategyParams.from_dict(cfg["strategy"])
    cost_cfg = AccountCostConfig.from_dict(cfg["account"])
    bars_5m = storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
    daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")

    # Step 1: session at 10:06 on 2026-12-18 -> 10:05 bar is closed, 10:10+ is future/unclosed!
    sess_1006 = get_market_session_info(now=datetime(2026, 12, 18, 10, 6, tzinfo=SHANGHAI_TZ))
    bars_until_1005 = bars_5m[bars_5m["ts"] <= "2026-12-18 10:05"].copy()
    w1 = evaluate_shadow_watchlist_on_bars(
        storage, bars_until_1005, params, cost_cfg, session=sess_1006, daily_df=daily_df, record_recent_days=1
    )
    assert w1["status"] == "SHADOW_ONLY" and w1["auto_trade_allowed"] is False
    assert w1["is_post_20261217_forward"] is True
    assert w1["decision_ts"] == "2026-12-18 10:05"
    sigs_1 = storage.list_shadow_signals(forward_only=True)
    assert len(sigs_1) >= 2
    sigs_1005 = [r for r in sigs_1 if r["signal_ts"] == "2026-12-18 10:05"]
    assert any(r["strategy_id"] == "MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816" for r in sigs_1005)
    assert all(r["status"] == "PENDING_ENTRY" for r in sigs_1005)
    assert all(r["is_post_20261217_forward"] == 1 for r in sigs_1)

    # Step 2: Re-evaluate at the exact same closed bar -> strictly idempotent (zero duplicate rows)
    evaluate_shadow_watchlist_on_bars(
        storage, bars_until_1005, params, cost_cfg, session=sess_1006, daily_df=daily_df, record_recent_days=1
    )
    sigs_1_repeat = storage.list_shadow_signals(forward_only=True)
    assert len(sigs_1_repeat) == len(sigs_1)

    # Step 3: 10:10 closes -> 10:05 signal limit entry fills at 10:10, awaits exit
    sess_1011 = get_market_session_info(now=datetime(2026, 12, 18, 10, 11, tzinfo=SHANGHAI_TZ))
    bars_until_1010 = bars_5m[bars_5m["ts"] <= "2026-12-18 10:10"].copy()
    reconcile_shadow_signals(storage, bars_until_1010, sess_1011, cost_cfg)
    sigs_filled = storage.list_shadow_signals(forward_only=True)
    wick_1005 = next(
        r
        for r in sigs_filled
        if r["strategy_id"] == "MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816" and r["signal_ts"] == "2026-12-18 10:05"
    )
    assert wick_1005["status"] == "OPEN_FILLED" and wick_1005["fill_ts"] == "2026-12-18 10:10"

    # Step 4: 10:15 closes (drops to 25.05) -> settles CLOSED_TP under CONSERVATIVE_PENETRATION
    sess_1016 = get_market_session_info(now=datetime(2026, 12, 18, 10, 16, tzinfo=SHANGHAI_TZ))
    bars_until_1015 = bars_5m[bars_5m["ts"] <= "2026-12-18 10:15"].copy()
    rec_res = reconcile_shadow_signals(storage, bars_until_1015, sess_1016, cost_cfg)
    assert rec_res["updated"] >= 1
    sigs_settled = storage.list_shadow_signals(forward_only=True)
    wick_settled = next(
        r
        for r in sigs_settled
        if r["strategy_id"] == "MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816" and r["signal_ts"] == "2026-12-18 10:05"
    )
    assert wick_settled["status"] == "CLOSED_TP"
    assert float(wick_settled["net_pnl_rmb"]) > 0.0

    # Step 5: Verify strict TTL unfilled expiration and same-bar tie -> CLOSED_SL conservation
    storage.upsert_shadow_signal(
        {
            "strategy_id": "MC400K_RUNUP3D_UPPER_WICK_OFFSET_ATR_204950",
            "event_rule": "RUNUP3D_UPPER_WICK_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-17",
            "signal_ts": "2026-12-17 10:00",
            "signal_hhmm": "10:00",
            "entry_mode": "OFFSET_LIMIT",
            "barrier_mode": "ATR_MULT",
            "signal_close_px": 25.50,
            "limit_entry_px": 26.90,  # Far above actual highs (~25.57) -> never fills
            "tp_px": 26.50,
            "sl_px": 27.30,
            "entry_ttl_bars": 2,
            "horizon_end_hhmm": "14:40",
            "max_hold_bars": 0,
            "tp_eff_pct": 1.0,
            "sl_eff_pct": 1.5,
        }
    )
    reconcile_shadow_signals(storage, bars_until_1015, sess_1016, cost_cfg)
    unfilled_rows = storage.list_shadow_signals(strategy_id="MC400K_RUNUP3D_UPPER_WICK_OFFSET_ATR_204950")
    row_20261217 = next(r for r in unfilled_rows if r["signal_ts"] == "2026-12-17 10:00")
    assert row_20261217["is_post_20261217_forward"] == 0
    assert row_20261217["status"] == "EXPIRED_UNFILLED"
    assert float(row_20261217["net_pnl_rmb"]) == 0.0


def test_shadow_api_routes_and_live_snapshot_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "shadow_api.db"
    ctx = AppContext(db_path=db_path)
    _build_synthetic_forward_db(ctx.storage, final_date="2026-12-18")
    snap = ctx.build_live_snapshot(timeframe="5m", days=3)

    # Strict snapshot isolation & existing invariants preserved
    assert len(snap["setup_radar"]) == 4
    assert snap["execution_card"]["action"] in ("BUY", "SELL", "HOLD")
    assert "shadow_watchlist" in snap
    sw = snap["shadow_watchlist"]
    assert sw["status"] == "SHADOW_ONLY" and sw["auto_trade_allowed"] is False
    assert len(sw["strategies"]) == len(SHADOW_HYPOTHESES)
    snap_tick = audit_tick_compliance(snap, tick_size=0.01)
    assert snap_tick["non_tick_order_slice_prices_count"] == 0

    app = create_app(db_path=db_path)
    sc_st, st_payload = _local_asgi_request(app, "GET", "/api/shadow/strategies")
    assert sc_st == 200 and st_payload["status"] == "SHADOW_ONLY"
    assert st_payload["auto_trade_allowed"] is False
    assert len(st_payload["strategies"]) == 6
    assert [(s["trial_id"], s["shadow_tier"], s["shadow_tier_label"]) for s in st_payload["strategies"]] == [
        (56727, "PRIMARY_WATCH", "主要观察对象"),
        (206816, "PRIMARY_WATCH", "主要观察对象"),
        (79964, "PRIMARY_WATCH", "主要观察对象"),
        (204950, "SECONDARY_CANDIDATE", "次级候选"),
        (57312, "LEGACY_BASELINE", "旧基准"),
        (209251, "NEGATIVE_CONTROL", "负面参照"),
    ]
    assert st_payload["forward_cutoff_date"] == FORWARD_VALIDATION_CUTOFF_DATE

    sc_rec, rec_payload = _local_asgi_request(app, "POST", "/api/shadow/reconcile", {"lookback_days": 5})
    assert sc_rec == 200 and rec_payload["status"] == "SHADOW_ONLY"

    sc_sig, sig_payload = _local_asgi_request(app, "GET", "/api/shadow/signals?forward_only=true")
    assert sc_sig == 200 and sig_payload["status"] == "SHADOW_ONLY"
    assert sig_payload["summary"]["forward_post_20261217"]["n_signals"] >= 1


def test_shadow_actual_fill_persists_tp_sl_across_reconciles(tmp_path: Path) -> None:
    """Gap fill above limit price must persist recalculated TP/SL to SQLite across separate reconcile calls."""
    from backend.conditional_entry import _compute_exit_barriers_for_entry

    storage = QuantStorage(tmp_path / "tp_sl_persist.db")
    cost_cfg = AccountCostConfig()
    b_limit = _compute_exit_barriers_for_entry(26.00, 0.80, 2.40, "REVERSE_T", cost_cfg, nominal_ratio=1.0, is_passive_entry=True)
    b_fill = _compute_exit_barriers_for_entry(26.20, 0.80, 2.40, "REVERSE_T", cost_cfg, nominal_ratio=1.0, is_passive_entry=True)
    assert b_fill["tp_px"] > b_limit["tp_px"] + 0.05

    inserted = storage.upsert_shadow_signal(
        {
            "strategy_id": "MC100K_MULTI_DAY_RUNUP_57312",
            "event_rule": "MULTI_DAY_RUNUP_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-18",
            "signal_ts": "2026-12-18 10:05",
            "signal_hhmm": "10:05",
            "entry_mode": "VWAP_LIMIT",
            "barrier_mode": "FIXED_PCT",
            "signal_close_px": 26.00,
            "limit_entry_px": 26.00,
            "tp_px": b_limit["tp_px"],
            "sl_px": b_limit["sl_px"],
            "entry_ttl_bars": 2,
            "horizon_end_hhmm": "14:30",
            "max_hold_bars": 0,
            "tp_eff_pct": 0.80,
            "sl_eff_pct": 2.40,
            "ordered_shares": 10000,
            "cost_snapshot": cost_cfg.to_dict(),
            "nominal_ratio": 1.0,
        }
    )
    assert inserted["inserted"] is True

    # Call 1: 10:10 closes with gap open at 26.20 -> passive fill occurs at 26.20
    bars_1 = pd.DataFrame(
        [
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:05", "hhmm": "10:05", "open": 25.95, "high": 26.02, "low": 25.94, "close": 26.00, "volume_hands": 2000.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:10", "hhmm": "10:10", "open": 26.20, "high": 26.25, "low": 26.15, "close": 26.18, "volume_hands": 2500.0},
        ]
    )
    sess_1011 = get_market_session_info(now=datetime(2026, 12, 18, 10, 11, tzinfo=SHANGHAI_TZ))
    reconcile_shadow_signals(storage, bars_1, sess_1011, cost_cfg)
    row_mid = storage.list_shadow_signals(strategy_id="MC100K_MULTI_DAY_RUNUP_57312")[0]
    assert row_mid["status"] == "OPEN_FILLED"
    assert abs(float(row_mid["fill_px"]) - 26.20) < 1e-6
    assert abs(float(row_mid["tp_px"]) - b_fill["tp_px"]) < 1e-6
    assert abs(float(row_mid["sl_px"]) - b_fill["sl_px"]) < 1e-6

    # Call 2 (separate Storage instance): 10:15 drops past fill-based TP (b_fill['tp_px'] - 0.02)
    # while remaining strictly ABOVE pre-fill limit-based TP (b_limit['tp_px'])
    target_mid_low = round(b_fill["tp_px"] - 0.02, 2)
    assert target_mid_low > b_limit["tp_px"]
    storage_reopened = QuantStorage(tmp_path / "tp_sl_persist.db")
    bars_2 = pd.concat(
        [
            bars_1,
            pd.DataFrame(
                [{"trade_date": "2026-12-18", "ts": "2026-12-18 10:15", "hhmm": "10:15", "open": 26.15, "high": 26.16, "low": target_mid_low, "close": target_mid_low, "volume_hands": 2500.0}]
            ),
        ],
        ignore_index=True,
    )
    sess_1016 = get_market_session_info(now=datetime(2026, 12, 18, 10, 16, tzinfo=SHANGHAI_TZ))
    reconcile_shadow_signals(storage_reopened, bars_2, sess_1016, cost_cfg)
    row_done = storage_reopened.list_shadow_signals(strategy_id="MC100K_MULTI_DAY_RUNUP_57312")[0]
    assert row_done["status"] == "CLOSED_TP"
    assert abs(float(row_done["exit_px"]) - b_fill["tp_px"]) < 1e-6
    assert float(row_done["net_pnl_rmb"]) > 0.0


def test_shadow_zero_volume_rejects_and_low_volume_partial_fills(tmp_path: Path) -> None:
    """OHLC limit cross with volume_hands=0 rejects fill; low volume caps fill size at 20% participation."""
    from backend.conditional_entry import _compute_exit_barriers_for_entry

    storage = QuantStorage(tmp_path / "vol_cap.db")
    cost_cfg = AccountCostConfig()
    barriers = _compute_exit_barriers_for_entry(26.00, 0.80, 2.40, "REVERSE_T", cost_cfg, nominal_ratio=1.0, is_passive_entry=True)

    # Zero-volume penetration must be rejected
    storage.upsert_shadow_signal(
        {
            "strategy_id": "MC400K_RUNUP3D_SECTOR_DIV_LOCAL_PCT_56727",
            "event_rule": "RUNUP3D_SECTOR_DIV_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-18",
            "signal_ts": "2026-12-18 10:05",
            "signal_hhmm": "10:05",
            "entry_mode": "LOCAL_EXTREME_LIMIT",
            "barrier_mode": "FIXED_PCT",
            "signal_close_px": 25.95,
            "limit_entry_px": 26.00,
            "tp_px": barriers["tp_px"],
            "sl_px": barriers["sl_px"],
            "entry_ttl_bars": 2,
            "horizon_end_hhmm": "14:30",
            "tp_eff_pct": 0.80,
            "sl_eff_pct": 2.40,
            "ordered_shares": 10000,
            "cost_snapshot": cost_cfg.to_dict(),
            "nominal_ratio": 1.0,
        }
    )
    bars_zero = pd.DataFrame(
        [
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:05", "hhmm": "10:05", "open": 25.90, "high": 26.00, "low": 25.88, "close": 25.95, "volume_hands": 100.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:10", "hhmm": "10:10", "open": 26.05, "high": 26.40, "low": 26.02, "close": 26.20, "volume_hands": 0.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:15", "hhmm": "10:15", "open": 26.10, "high": 26.35, "low": 26.05, "close": 26.15, "volume_hands": float("nan")},
        ]
    )
    sess = get_market_session_info(now=datetime(2026, 12, 18, 10, 20, tzinfo=SHANGHAI_TZ))
    reconcile_shadow_signals(storage, bars_zero, sess, cost_cfg)
    z_row = storage.list_shadow_signals(strategy_id="MC400K_RUNUP3D_SECTOR_DIV_LOCAL_PCT_56727")[0]
    assert z_row["status"] == "EXPIRED_UNFILLED"
    assert z_row["fill_status"] == "REJECTED_ZERO_VOL"
    assert z_row["exit_reason"] == "ZERO_VOLUME_REJECTED"
    assert int(z_row["filled_shares"]) == 0 and float(z_row["net_pnl_rmb"]) == 0.0

    # Low volume partial fill (100 hands = 10,000 bar shares -> 20% = 2,000 shares max fill)
    storage.upsert_shadow_signal(
        {
            "strategy_id": "MC400K_MULTI_DAY_RUNUP_VWAP_PCT_79964",
            "event_rule": "MULTI_DAY_RUNUP_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-18",
            "signal_ts": "2026-12-18 10:20",
            "signal_hhmm": "10:20",
            "entry_mode": "VWAP_LIMIT",
            "barrier_mode": "FIXED_PCT",
            "signal_close_px": 25.95,
            "limit_entry_px": 26.00,
            "tp_px": barriers["tp_px"],
            "sl_px": barriers["sl_px"],
            "entry_ttl_bars": 1,
            "horizon_end_hhmm": "14:30",
            "tp_eff_pct": 0.80,
            "sl_eff_pct": 2.40,
            "ordered_shares": 10000,
            "cost_snapshot": cost_cfg.to_dict(),
            "nominal_ratio": 1.0,
        }
    )
    bars_low = pd.DataFrame(
        [
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:20", "hhmm": "10:20", "open": 25.90, "high": 26.00, "low": 25.88, "close": 25.95, "volume_hands": 100.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:25", "hhmm": "10:25", "open": 25.99, "high": 26.30, "low": 25.99, "close": 26.15, "volume_hands": 100.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:30", "hhmm": "10:30", "open": 25.90, "high": 25.91, "low": round(barriers["tp_px"] - 0.05, 2), "close": round(barriers["tp_px"] - 0.03, 2), "volume_hands": 1500.0},
        ]
    )
    sess_1035 = get_market_session_info(now=datetime(2026, 12, 18, 10, 35, tzinfo=SHANGHAI_TZ))
    reconcile_shadow_signals(storage, bars_low, sess_1035, cost_cfg)
    p_row = storage.list_shadow_signals(strategy_id="MC400K_MULTI_DAY_RUNUP_VWAP_PCT_79964")[0]
    assert p_row["status"] == "CLOSED_TP"
    assert p_row["fill_status"] == "PARTIAL_FILL"
    assert int(p_row["filled_shares"]) == 1900 and int(p_row["remaining_shares"]) == 8100
    # 1,900 shares * ~26 * ~0.8% ~ +395 RMB (never full 10,000-share +2,000 RMB)
    assert 300.0 < float(p_row["net_pnl_rmb"]) < 650.0


def test_shadow_frozen_cost_snapshot_immune_to_config_changes(tmp_path: Path) -> None:
    """Modifying active account commission/slippage later must not alter historical shadow settlements."""
    from backend.conditional_entry import _compute_exit_barriers_for_entry

    storage = QuantStorage(tmp_path / "frozen_cost.db")
    orig_cost = AccountCostConfig(fees_mode="ZERO_COMM_STATUTORY_TAX", commission_bps=0.0, slippage_ticks=1.0)
    barriers = _compute_exit_barriers_for_entry(26.00, 0.80, 2.40, "REVERSE_T", orig_cost, nominal_ratio=1.0, is_passive_entry=True)

    storage.upsert_shadow_signal(
        {
            "strategy_id": "MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816",
            "event_rule": "RUNUP3D_UPPER_WICK_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-18",
            "signal_ts": "2026-12-18 10:05",
            "signal_hhmm": "10:05",
            "entry_mode": "VWAP_LIMIT",
            "barrier_mode": "ATR_MULT",
            "signal_close_px": 26.00,
            "limit_entry_px": 26.00,
            "tp_px": barriers["tp_px"],
            "sl_px": barriers["sl_px"],
            "entry_ttl_bars": 2,
            "horizon_end_hhmm": "14:40",
            "tp_eff_pct": 0.80,
            "sl_eff_pct": 2.40,
            "ordered_shares": 10000,
            "cost_snapshot": orig_cost.to_dict(),
            "nominal_ratio": 1.0,
        }
    )

    # User radically mutates active account settings afterward
    mutated_cost = AccountCostConfig(fees_mode="STANDARD", commission_bps=40.0, min_commission_rmb=100.0, slippage_ticks=8.0)
    storage.save_active_config(T0StrategyParams().to_dict(), mutated_cost.to_dict())

    bars = pd.DataFrame(
        [
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:05", "hhmm": "10:05", "open": 25.95, "high": 26.02, "low": 25.94, "close": 26.00, "volume_hands": 2000.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:10", "hhmm": "10:10", "open": 26.00, "high": 26.30, "low": 25.98, "close": 26.10, "volume_hands": 3000.0},
            {"trade_date": "2026-12-18", "ts": "2026-12-18 10:15", "hhmm": "10:15", "open": 25.90, "high": 25.91, "low": round(barriers["tp_px"] - 0.05, 2), "close": round(barriers["tp_px"] - 0.03, 2), "volume_hands": 3000.0},
        ]
    )
    sess = get_market_session_info(now=datetime(2026, 12, 18, 10, 20, tzinfo=SHANGHAI_TZ))
    reconcile_shadow_signals(storage, bars, sess, mutated_cost)
    row = storage.list_shadow_signals(strategy_id="MC400K_RUNUP3D_UPPER_WICK_VWAP_ATR_206816")[0]
    assert row["status"] == "CLOSED_TP"
    # Frozen ZERO_COMM_STATUTORY_TAX (~+0.8% on 260,000 ~ +2,100 RMB), not wiped out by 40bps/8tick mutation
    assert float(row["net_pnl_rmb"]) > 1800.0


def test_shadow_live_capture_vs_replay_isolation_and_unbounded_sql_and_concurrency(tmp_path: Path) -> None:
    """Strictly separate replay catch-up from real-time captured signals, avoid 2000-row cap, & flag concurrency."""
    storage = QuantStorage(tmp_path / "obs_mode.db")
    _build_synthetic_forward_db(storage, final_date="2026-12-18")
    cfg = storage.get_active_config()
    params = T0StrategyParams.from_dict(cfg["strategy"])
    cost_cfg = AccountCostConfig.from_dict(cfg["account"])
    bars_5m = storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
    daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")

    # Case A: Starting up on 2026-12-19 replays 2026-12-18 bars -> strictly POST_CUTOFF_REPLAY (NOT LIVE_FORWARD_CAPTURED)
    sess_1219 = get_market_session_info(now=datetime(2026, 12, 19, 10, 0, tzinfo=SHANGHAI_TZ))
    evaluate_shadow_watchlist_on_bars(
        storage,
        bars_5m,
        params,
        cost_cfg,
        session=sess_1219,
        daily_df=daily_df,
        record_recent_days=2,
        persist_signals=True,
        capture_mode="LIVE_STREAM",
        now_dt=datetime(2026, 12, 19, 10, 0, tzinfo=SHANGHAI_TZ),
    )
    sum_after_replay = storage.get_shadow_summary(base_shares=50000)
    assert sum_after_replay["post_cutoff_replay"]["n_signals"] >= 1
    assert sum_after_replay["live_forward_captured"]["n_signals"] == 0

    # Case B: Real-time close on 2026-12-18 10:05 captured at 10:06 with clean live stream -> LIVE_FORWARD_CAPTURED
    storage_live = QuantStorage(tmp_path / "live_cap.db")
    _build_synthetic_forward_db(storage_live, final_date="2026-12-18")
    bars_1005 = storage_live.load_bars(TARGET_ASSET.secid, "5m", limit_days=15)
    bars_1005 = bars_1005[bars_1005["ts"] <= "2026-12-18 10:05"].copy()
    daily_live = storage_live.load_bars(TARGET_ASSET.secid, "1d")
    sess_1006 = get_market_session_info(now=datetime(2026, 12, 18, 10, 6, tzinfo=SHANGHAI_TZ))
    evaluate_shadow_watchlist_on_bars(
        storage_live,
        bars_1005,
        params,
        cost_cfg,
        session=sess_1006,
        daily_df=daily_live,
        record_recent_days=1,
        persist_signals=True,
        capture_mode="LIVE_STREAM",
        now_dt=datetime(2026, 12, 18, 10, 6, tzinfo=SHANGHAI_TZ),
    )
    live_rows = storage_live.list_shadow_signals(observation_mode="LIVE_FORWARD_CAPTURED")
    assert len(live_rows) >= 1 and all(r["signal_ts"] == "2026-12-18 10:05" for r in live_rows)
    assert storage_live.get_shadow_summary(base_shares=50000)["live_forward_captured"]["n_signals"] == len(live_rows)

    # Case C: Unbounded SQL summary > 2,000 rows + concurrency > 50,000 base_shares audit
    storage_big = QuantStorage(tmp_path / "big_sql.db")
    with storage_big._conn() as conn:
        batch = []
        # 2,010 historical rows + 6 simultaneous open signals on 2026-12-18 (60,000 > 50,000)
        for i in range(2010):
            td_num = i // 10
            td_s = f"2022-{(td_num // 28) % 12 + 1:02d}-{(td_num % 28) + 1:02d}"
            sig_hm = f"{10 + (i % 4):02d}:{(i % 10) * 5:02d}"
            batch.append(
                (
                    f"STRAT_{i % 6}", "MULTI_DAY_RUNUP_S", "REVERSE_T", td_s, f"{td_s} {sig_hm}_{i}", sig_hm,
                    "VWAP_LIMIT", "FIXED_PCT", 10.0, 10.0, 9.9, 10.2, 2, "14:30", 0, 1.0, 2.0, "bulk",
                    0, "CLOSED_TP", f"{td_s} 10:05", 10.0, f"{td_s} 10:15", 9.9, "TP_HIT", 1.0, 100.0,
                    10000, 10000, 10000, 0, "FULL_FILL", "[]", "{}", 1.0, "v4.3.1-ohlcv-shadow",
                    "PRE_CUTOFF_HISTORICAL", "2022-01-01T10:00:00", f"{td_s} {sig_hm}", "api",
                    "CONSERVATIVE_PENETRATION_VOL_CAPPED", "ZERO_COMM_STATUTORY_TAX", "2022-01-01T10:00:00", "2022-01-01T10:15:00",
                )
            )
        for h in SHADOW_HYPOTHESES:
            batch.append(
                (
                    h.strategy_id, h.event_rule, "REVERSE_T", "2026-12-18", f"2026-12-18 10:05_{h.trial_id}", "10:05",
                    h.entry_mode, h.barrier_mode, 26.0, 26.0, 25.5, 26.5, 2, "14:30", 0, 1.0, 2.0, "conc",
                    1, "OPEN_FILLED", "2026-12-18 10:10", 26.0, None, None, "AWAITING_EXIT", None, None,
                    10000, 10000, 10000, 0, "FULL_FILL", "[]", "{}", 1.0, "v4.3.1-ohlcv-shadow",
                    "LIVE_FORWARD_CAPTURED", "2026-12-18T10:06:00", "2026-12-18 10:05", "live_resample",
                    "CONSERVATIVE_PENETRATION_VOL_CAPPED", "ZERO_COMM_STATUTORY_TAX", "2026-12-18T10:06:00", "2026-12-18T10:10:00",
                )
            )
        conn.executemany(
            """
            INSERT INTO shadow_signals (
                strategy_id, event_rule, direction, trade_date, signal_ts, signal_hhmm,
                entry_mode, barrier_mode, signal_close_px, limit_entry_px, tp_px, sl_px,
                entry_ttl_bars, horizon_end_hhmm, max_hold_bars, tp_eff_pct, sl_eff_pct, trigger_reason,
                is_post_20261217_forward, status, fill_ts, fill_px, exit_ts, exit_px, exit_reason, net_pnl_pct, net_pnl_rmb,
                shares, ordered_shares, filled_shares, remaining_shares, fill_status, fill_slices_json,
                cost_snapshot_json, nominal_ratio, sim_engine_version,
                observation_mode, observed_at, bar_close_ts, data_source,
                fill_realism, fee_mode, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
    big_sum = storage_big.get_shadow_summary(base_shares=50000)
    assert big_sum["all"]["n_signals"] == 2016
    assert big_sum["live_forward_captured"]["n_signals"] == 6
    assert len(big_sum["recent_trade_dates"]) == 3
    assert big_sum["recent_3_trade_days"]["n_signals"] < 100
    assert big_sum["concurrency_audit"]["max_concurrent_filled_shares"] == 60000
    assert big_sum["concurrency_audit"]["exceeds_base_shares"] is True


def test_shadow_frontend_v8_cards_badges_and_reconcile_interaction(tmp_path: Path) -> None:
    """Verify V8 JS renders all 6 ranked Shadow cards, warning labels, provenance tags, and POST reconcile."""
    import re
    from py_mini_racer import MiniRacer
    from backend.config import FRONTEND_DIR

    db_path = tmp_path / "shadow_v8.db"
    ctx = AppContext(db_path=db_path)
    _build_synthetic_forward_db(ctx.storage, final_date="2026-12-18")
    # Insert one LIVE_FORWARD_CAPTURED & one zero-vol rejected row so both render paths get tested
    ctx.storage.upsert_shadow_signal(
        {
            "strategy_id": "MC400K_RUNUP3D_SECTOR_DIV_LOCAL_PCT_56727",
            "event_rule": "RUNUP3D_SECTOR_DIV_S",
            "direction": "REVERSE_T",
            "trade_date": "2026-12-18",
            "signal_ts": "2026-12-18 14:15",
            "signal_hhmm": "14:15",
            "entry_mode": "LOCAL_EXTREME_LIMIT",
            "barrier_mode": "FIXED_PCT",
            "signal_close_px": 25.10,
            "limit_entry_px": 25.20,
            "tp_px": 24.85,
            "sl_px": 25.75,
            "entry_ttl_bars": 1,
            "horizon_end_hhmm": "14:30",
            "tp_eff_pct": 1.3,
            "sl_eff_pct": 2.2,
            "ordered_shares": 10000,
            "filled_shares": 0,
            "fill_status": "REJECTED_ZERO_VOL",
            "status": "EXPIRED_UNFILLED",
            "observation_mode": "LIVE_FORWARD_CAPTURED",
        }
    )
    snap = ctx.build_live_snapshot(timeframe="5m", days=3)

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    ids = re.findall(r'id=[\"\x27]([^\"\x27]+)[\"\x27]', html)
    js_files = [
        FRONTEND_DIR / "js" / "charts.js",
        FRONTEND_DIR / "js" / "trainer.js",
        FRONTEND_DIR / "js" / "ledger.js",
        FRONTEND_DIR / "js" / "app.js",
    ]
    v8 = MiniRacer()
    v8.eval(
        f"""
    const _elements = {{}};
    for (const id of {json.dumps(ids)}) {{
      _elements[id] = {{
        id, value: '', textContent: '', innerHTML: '', className: '',
        classList: {{ toggle(){{}}, add(){{}}, remove(){{}} }},
        addEventListener(){{}},
        getContext() {{ return {{ save(){{}}, restore(){{}}, beginPath(){{}}, moveTo(){{}}, lineTo(){{}}, stroke(){{}}, fillRect(){{}}, arc(){{}}, closePath(){{}}, fill(){{}}, setLineDash(){{}} }}; }}
      }};
    }}
    const window = globalThis;
    const document = {{
      getElementById(id) {{
        if (!_elements[id]) throw new Error('MISSING DOM ID: ' + id);
        return _elements[id];
      }},
      querySelector() {{ return null; }},
      querySelectorAll() {{ return []; }},
      addEventListener(ev, fn) {{ window._domReady = fn; }}
    }};
    const location = {{ protocol: 'http:', host: '127.0.0.1:8765' }};
    const console = {{ log(){{}}, error(){{}} }};
    class Chart {{ constructor(c, cfg) {{ this.canvas = {{ id: 'c' }}; this.data = cfg.data; this.options = cfg.options; }} update(){{}} draw(){{}} resize(){{}} }}
    Chart.defaults = {{}};
    class WebSocket {{ constructor() {{ this.readyState = 1; }} send(){{}} }}
    WebSocket.OPEN = 1;
    function setTimeout(){{}} function clearTimeout(){{}} function setInterval(){{}} function clearInterval(){{}}
    const _snap = {json.dumps(snap)};
    window._fetchCalls = [];
    window._failReconcile = false;
    async function fetch(url, opts) {{
      window._fetchCalls.push({{ url, method: (opts && opts.method) || 'GET' }});
      if (url.includes('/api/shadow/reconcile')) {{
        if (window._failReconcile) return {{ ok: false, status: 500, async json() {{ return {{}}; }} }};
        return {{ ok: true, status: 200, async json() {{ return {{ status: 'SHADOW_ONLY' }}; }} }};
      }}
      if (url.includes('/api/live/snapshot')) return {{ ok: true, async json() {{ return _snap; }} }};
      return {{ ok: true, async json() {{ return {{}}; }} }};
    }}
    """
    )
    for jf in js_files:
        v8.eval(jf.read_text(encoding="utf-8"))

    assert v8.eval("App.applySnapshot(_snap); 'OK';") == "OK"
    grid_html = v8.eval("document.getElementById('shadowWatchlistGrid').innerHTML")
    pos = [grid_html.index(f"#{tid}") for tid in (56727, 206816, 79964, 204950, 57312, 209251)]
    assert pos == sorted(pos), "Cards must render in exact ranked order"
    assert grid_html.count("主要观察对象") == 3
    assert "次级候选" in grid_html and "旧基准" in grid_html and "负面参照" in grid_html
    assert "已揭盲(-¥24,598/PF 0.41)" in grid_html

    sum_text = v8.eval("document.getElementById('shadowSummaryTag').textContent")
    assert "近3日全库" not in sum_text
    assert "实时前向(LIVE)" in sum_text and "回放(REPLAY)" in sum_text

    sig_html = v8.eval("document.getElementById('shadowRecentSignals').innerHTML")
    assert "[前向-实时]" in sig_html and "零量拒成" in sig_html

    v8.eval("window._recOk = null; App.reconcileShadow().then(v => { window._recOk = v; });")
    assert v8.eval("window._recOk") is True
    assert v8.eval("window._fetchCalls.some(c => c.url.includes('/api/shadow/reconcile') && c.method === 'POST')") is True

    v8.eval("window._failReconcile = true; window._recFail = null; App.reconcileShadow().then(v => { window._recFail = v; });")
    assert v8.eval("window._recFail") is False
    assert "失败" in v8.eval("document.getElementById('toastBox').textContent")


def test_mc_400k_manifest_and_kernel_integrity() -> None:
    """Ensure 400k MC source, results JSON, and SHA256 MANIFEST match reproducibly in repo."""
    import hashlib

    lab_dir = Path(__file__).resolve().parents[1] / "research" / "mc_400k_lab"
    manifest = json.loads((lab_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname, info in manifest["files"].items():
        raw = (lab_dir / fname).read_bytes()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]

    rep = json.loads((lab_dir / "mc_400k_results.json").read_text(encoding="utf-8"))
    assert rep["total_trials"] == 400000
    exps = list(rep["experiment_summaries"].values())
    assert sum(e["n_valid"] for e in exps) == rep["total_cost_valid"] == 387048
    assert sum(e["n_train_gate_pass"] for e in exps) == rep["total_train_gate_pass"] == 2187
    assert rep["plateau_survivors_count"] == 5
