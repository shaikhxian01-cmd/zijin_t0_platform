"""Comprehensive V1.1 unit and ASGI contract tests for dual-direction target probability module."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app import create_app
from backend.config import AccountCostConfig, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.execution_sim import is_valid_tick_price
from backend.storage import QuantStorage
from backend.target_probability import (
    DIRECTION_LONG_T,
    DIRECTION_REVERSE_T,
    InvalidCostConfigurationError,
    build_feature_frame,
    build_labeled_samples,
    calc_realized_net_pct,
    compute_direction_barriers,
    compute_round_trip_cost_rate_at_ref,
    train_probability_model,
)


def _asgi_call(app: Any, method: str, path: str, body_obj: Optional[Dict[str, Any]] = None) -> tuple[int, Any]:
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
    chunks: list[bytes] = []

    async def receive() -> Dict[str, Any]:
        nonlocal sent_once
        if not sent_once:
            sent_once = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: Dict[str, Any]) -> None:
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw = b"".join(chunks).decode("utf-8")
    return status_code, json.loads(raw) if raw else None


def _build_5m_day(trade_date: str, price_path: List[tuple[float, float, float, float]]) -> pd.DataFrame:
    hms = [
        f"{m // 60:02d}:{m % 60:02d}"
        for m in list(range(9 * 60 + 35, 11 * 60 + 35, 5)) + list(range(13 * 60 + 5, 15 * 60 + 5, 5))
    ]
    rows = []
    for idx, hm in enumerate(hms):
        o, h, l, c = price_path[idx] if idx < len(price_path) else (20.0, 20.01, 19.99, 20.0)
        rows.append(
            {
                "ts": f"{trade_date} {hm}",
                "trade_date": trade_date,
                "hhmm": hm,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume_hands": 1000.0,
            }
        )
    return pd.DataFrame(rows)


def _generate_multi_regime_bars(n_days: int = 80, start_str: str = "2025-09-01") -> pd.DataFrame:
    """Create weekday-only multi-regime synthetic 5m dataset spanning before and after UNBLINDED_HOLDOUT_START."""
    rng = np.random.default_rng(7)
    d = date.fromisoformat(start_str)
    hms = [
        f"{m // 60:02d}:{m % 60:02d}"
        for m in list(range(9 * 60 + 35, 11 * 60 + 35, 5)) + list(range(13 * 60 + 5, 15 * 60 + 5, 5))
    ]
    rows: List[Dict[str, Any]] = []
    days_added = 0
    px = 24.0
    while days_added < n_days:
        if d.weekday() < 5:
            td = d.isoformat()
            drift = 0.0012 if days_added % 3 == 0 else (-0.0012 if days_added % 3 == 1 else 0.0)
            for b_i, hm in enumerate(hms):
                ret = drift * (1.0 if b_i < 16 else -0.8) + float(rng.normal(0.0, 0.0022))
                nxt = max(5.0, px * (1.0 + ret))
                hi = max(px, nxt) * (1.0 + abs(float(rng.normal(0.0, 0.0018))))
                lo = min(px, nxt) * (1.0 - abs(float(rng.normal(0.0, 0.0018))))
                rows.append(
                    {
                        "secid": TARGET_ASSET.secid,
                        "timeframe": "5m",
                        "ts": f"{td} {hm}",
                        "trade_date": td,
                        "hhmm": hm,
                        "open": round(px, 2),
                        "high": round(hi, 2),
                        "low": round(lo, 2),
                        "close": round(nxt, 2),
                        "volume_hands": float(1000.0 + abs(rng.normal(0.0, 300.0))),
                        "amount": round(nxt * 100000.0, 2),
                        "vwap": round(nxt, 2),
                        "source": "test_synth",
                    }
                )
                px = nxt
            days_added += 1
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def test_features_strictly_causal() -> None:
    bars = _generate_multi_regime_bars(n_days=2)
    f1 = build_feature_frame(bars, horizon_end_hhmm="14:50")
    mutated = bars.copy()
    mutated.loc[mutated.index[-5:], ["open", "high", "low", "close"]] *= 1.35
    f2 = build_feature_frame(mutated, horizon_end_hhmm="14:50")
    pd.testing.assert_frame_equal(f1.iloc[:-5], f2.iloc[:-5])


def test_cross_bar_first_touch_ordering_and_1m_disambiguation() -> None:
    cost_cfg = AccountCostConfig(fees_mode="IGNORE_ALL", slippage_ticks=0, tick_size=0.01)
    # Put high->low->close varied over first 3 bars so lagged returns and volatility are finite at bar 12 ("10:35")
    base = [(20.0 + 0.01 * (i % 3), 20.04, 19.97, 20.0 + 0.01 * ((i + 1) % 3)) for i in range(48)]
    # Case A: At decision bar 12 ("10:35"), bar 13 ("10:40") enters @20.00 AND hits TP (20.20) FIRST;
    # bar 16 ("10:55") hits SL (19.90) LATER -> MUST be TP_FIRST (NOT AMBIGUOUS!)
    path_a = list(base)
    path_a[13] = (20.00, 20.25, 19.98, 20.15)
    path_a[16] = (19.95, 19.96, 19.80, 19.85)
    df_a = _build_5m_day("2025-10-10", path_a)
    f_a = build_feature_frame(df_a, horizon_end_hhmm="14:50")
    s_a, sum_a = build_labeled_samples(
        df_a, f_a, target_net_pct=0.5, stop_loss_pct=0.5, horizon_end_hhmm="14:50", cost_cfg=cost_cfg, direction=DIRECTION_LONG_T
    )
    row_1035 = next(r for r in s_a if r["decision_ts"] == "2025-10-10 10:35")
    assert row_1035["outcome"] == "TP_FIRST"
    assert sum_a["ambiguous_same_bar_samples"] == 0

    # Case B: Single 5m bar 13 ("10:40") hits BOTH TP (20.25) and SL (19.80)
    path_b = list(base)
    path_b[13] = (20.00, 20.25, 19.80, 20.02)
    df_b = _build_5m_day("2025-10-10", path_b)
    f_b = build_feature_frame(df_b, horizon_end_hhmm="14:50")
    s_no_1m, _ = build_labeled_samples(
        df_b, f_b, target_net_pct=0.5, stop_loss_pct=0.5, horizon_end_hhmm="14:50", cost_cfg=cost_cfg, direction=DIRECTION_LONG_T
    )
    assert next(r for r in s_no_1m if r["decision_ts"] == "2025-10-10 10:35")["outcome"] == "AMBIGUOUS"

    # Provide 1m sub-bars inside "10:40" (10:36..10:40) proving SL hit at 10:37 BEFORE TP at 10:39
    bars_1m = pd.DataFrame(
        [
            {"ts": "2025-10-10 10:36", "trade_date": "2025-10-10", "hhmm": "10:36", "open": 20.00, "high": 20.02, "low": 19.99, "close": 20.00},
            {"ts": "2025-10-10 10:37", "trade_date": "2025-10-10", "hhmm": "10:37", "open": 20.00, "high": 20.01, "low": 19.80, "close": 19.92},
            {"ts": "2025-10-10 10:38", "trade_date": "2025-10-10", "hhmm": "10:38", "open": 19.92, "high": 20.05, "low": 19.91, "close": 20.04},
            {"ts": "2025-10-10 10:39", "trade_date": "2025-10-10", "hhmm": "10:39", "open": 20.04, "high": 20.25, "low": 20.03, "close": 20.15},
            {"ts": "2025-10-10 10:40", "trade_date": "2025-10-10", "hhmm": "10:40", "open": 20.15, "high": 20.16, "low": 20.01, "close": 20.02},
        ]
    )
    s_with_1m, sum_1m = build_labeled_samples(
        df_b, f_b, target_net_pct=0.5, stop_loss_pct=0.5, horizon_end_hhmm="14:50", cost_cfg=cost_cfg, direction=DIRECTION_LONG_T, bars_1m=bars_1m
    )
    assert next(r for r in s_with_1m if r["decision_ts"] == "2025-10-10 10:35")["outcome"] == "SL_FIRST"
    assert sum_1m["disambiguated_by_1m_samples"] >= 1


def test_reverse_t_direction_tick_cost_and_invalid_cost_guard() -> None:
    cost_tax = AccountCostConfig(fees_mode="ZERO_COMM_STATUTORY_TAX", slippage_ticks=1, tick_size=0.01)
    cost_free = AccountCostConfig(fees_mode="IGNORE_ALL", slippage_ticks=0, tick_size=0.01)

    assert compute_round_trip_cost_rate_at_ref(25.0, cost_tax) > 0.0012
    assert compute_round_trip_cost_rate_at_ref(25.0, cost_free) == 0.0

    # stop_loss_pct (0.05%) < round_trip_cost (0.132%) MUST raise InvalidCostConfigurationError!
    try:
        compute_direction_barriers(25.0, 0.5, 0.05, DIRECTION_LONG_T, cost_tax)
        raise AssertionError("Expected InvalidCostConfigurationError")
    except InvalidCostConfigurationError as exc:
        assert "INVALID_COST_CONFIGURATION" in str(exc)

    # Check both LONG_T and REVERSE_T tick validity & side geometry
    b_long = compute_direction_barriers(25.0, 0.5, 0.5, DIRECTION_LONG_T, cost_tax)
    b_rev = compute_direction_barriers(25.0, 0.5, 0.5, DIRECTION_REVERSE_T, cost_tax)
    assert b_long["target_price"] > b_long["entry_price"] > b_long["stop_price"]
    assert b_rev["target_price"] < b_rev["entry_price"] < b_rev["stop_price"]
    assert is_valid_tick_price(b_long["target_price"], 0.01) and is_valid_tick_price(b_long["stop_price"], 0.01)
    assert is_valid_tick_price(b_rev["target_price"], 0.01) and is_valid_tick_price(b_rev["stop_price"], 0.01)

    # Net return at REVERSE_T target must clear requested +0.50% net after sell stamp + transfer + slippage
    assert calc_realized_net_pct(25.0, b_rev["target_price"], DIRECTION_REVERSE_T, cost_tax) >= 0.45

    # Mixed price history: day 1 at ¥3.00 has round-trip cost ~0.72% (> sl=0.50% -> skipped cleanly),
    # while day 2 at ¥25.00 has round-trip cost ~0.132% (< sl=0.50% -> labeled validly without inversion)
    low_day = _build_5m_day("2020-05-06", [(3.00, 3.05, 2.95, 3.00) for _ in range(48)])
    high_day = _build_5m_day("2025-11-06", [(25.00, 25.05, 24.95, 25.00) for _ in range(48)])
    mixed_df = pd.concat([low_day, high_day], ignore_index=True)
    mixed_feat = build_feature_frame(mixed_df, horizon_end_hhmm="14:50")
    s_mix, sum_mix = build_labeled_samples(
        mixed_df,
        mixed_feat,
        target_net_pct=0.5,
        stop_loss_pct=0.5,
        horizon_end_hhmm="14:50",
        cost_cfg=cost_tax,
        direction=DIRECTION_LONG_T,
    )
    assert sum_mix["excluded_cost_invalid_samples"] > 0
    assert all(r["trade_date"] == "2025-11-06" for r in s_mix)


def test_asgi_dual_direction_holdout_isolation_expired_and_invalid_cost(tmp_path: Path) -> None:
    db_path = tmp_path / "tp_v11.db"
    storage = QuantStorage(db_path)
    # Generate 80 trading days spanning from 2025-10-01 through ~2026-01 (crossing UNBLINDED_HOLDOUT_START=2025-12-04)
    bars = _generate_multi_regime_bars(n_days=80, start_str="2025-09-25")
    storage.upsert_bars(TARGET_ASSET.secid, "5m", bars.to_dict("records"))

    app = create_app(db_path=db_path)

    # 1. Invalid cost configuration triggers clean 422 on /train
    bad_code, bad_body = _asgi_call(
        app,
        "POST",
        "/api/target-probability/train",
        {"direction": "LONG_T", "timeframe": "5m", "target_net_pct": 0.5, "stop_loss_pct": 0.05, "horizon_end_hhmm": "14:50"},
    )
    assert bad_code == 422
    assert "INVALID_COST_CONFIGURATION" in str(bad_body)

    # 2. Train both separate LONG_T and REVERSE_T models with strict UNBLINDED_HOLDOUT_START isolation
    for direction in (DIRECTION_LONG_T, DIRECTION_REVERSE_T):
        code, res = _asgi_call(
            app,
            "POST",
            "/api/target-probability/train",
            {
                "direction": direction,
                "timeframe": "5m",
                "target_net_pct": 0.4,
                "stop_loss_pct": 0.4,
                "horizon_end_hhmm": "14:50",
            },
        )
        assert code == 200, res
        assert res["direction"] == direction
        assert res["deployment_status"] == "SHADOW_ONLY"
        assert res["validation_governance"]["holdout_isolated"] is True
        assert res["test_metrics"]["end_date"] < UNBLINDED_HOLDOUT_START
        assert "brier_skill_pct_vs_tod_prior" in res["test_metrics"]
        assert "day_block_bootstrap" in res["test_metrics"]
        assert res["unblinded_diagnostic"]["evaluation_role"] == "UNBLINDED_HISTORICAL_DIAGNOSTIC_ONLY"
        assert res["unblinded_diagnostic"]["start_date"] >= UNBLINDED_HOLDOUT_START

    # 3. Verify EXPIRED status when DB latest bar is 15:00 >= cutoff 14:50
    for direction in (DIRECTION_LONG_T, DIRECTION_REVERSE_T):
        est_code, est_exp = _asgi_call(
            app,
            "GET",
            f"/api/target-probability/estimate?direction={direction}&target_net_pct=0.4&stop_loss_pct=0.4&horizon_end_hhmm=14:50",
        )
        assert est_code == 200
        assert est_exp["status"] == "EXPIRED"
        assert est_exp["p_tp_first"] is None
        assert est_exp["expected_net_pct"] is None

    # 4. Simulate live intraday snapshot before cutoff (drop bars >= 11:00 on latest day, train cutoff 14:50 and estimate)
    # Use a fresh DB ending cleanly at 2026-01-15 11:15 (before 14:50 cutoff) to verify SHADOW_ONLY contract
    db2 = tmp_path / "tp_live.db"
    st2 = QuantStorage(db2)
    last_day = str(bars["trade_date"].max())
    bars_intraday = bars[~((bars["trade_date"] == last_day) & (bars["hhmm"] > "11:15"))].copy()
    st2.upsert_bars(TARGET_ASSET.secid, "5m", bars_intraday.to_dict("records"))
    app2 = create_app(db_path=db2)

    for direction in (DIRECTION_LONG_T, DIRECTION_REVERSE_T):
        c_tr, _ = _asgi_call(
            app2,
            "POST",
            "/api/target-probability/train",
            {"direction": direction, "timeframe": "5m", "target_net_pct": 0.4, "stop_loss_pct": 0.4, "horizon_end_hhmm": "14:50"},
        )
        assert c_tr == 200
        c_es, est = _asgi_call(
            app2,
            "GET",
            f"/api/target-probability/estimate?direction={direction}&target_net_pct=0.4&stop_loss_pct=0.4&horizon_end_hhmm=14:50",
        )
        assert c_es == 200, est
        assert est["status"] == "SHADOW_ONLY"
        assert est["direction"] == direction
        assert est["expected_net_pct"] is None
        assert is_valid_tick_price(est["target_price"], 0.01)
        assert is_valid_tick_price(est["stop_price"], 0.01)
        prob_sum = est["p_tp_first"] + est["p_sl_first"] + est["p_ambiguous"] + est["p_neither"]
        assert abs(prob_sum - 1.0) < 0.01

    m_code, mods = _asgi_call(app2, "GET", "/api/target-probability/models")
    assert m_code == 200
    assert len(mods["models"]) == 2
