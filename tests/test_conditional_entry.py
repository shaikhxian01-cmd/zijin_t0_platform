"""V1.2 unit and ASGI contract tests for conditional entry, P(Fill), nominal cost parity, and non-overlapping backtest."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app import create_app
from backend.conditional_entry import (
    _compute_exit_barriers_for_entry,
    _simulate_single_candidate_path,
    backtest_non_overlapping_account_path,
    build_conditional_candidate_dataset,
    compute_daily_nominal_ratio_map,
    compute_leg_cost_rate_nominal,
)
from backend.config import AccountCostConfig, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.storage import QuantStorage
from backend.target_probability import (
    DIRECTION_LONG_T,
    DIRECTION_REVERSE_T,
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    build_feature_frame,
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


def _generate_bars_v12(n_days: int = 80, start_str: str = "2025-09-25") -> pd.DataFrame:
    rng = np.random.default_rng(19)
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
            for b_i, hm in enumerate(hms):
                cyc = 0.0028 if (b_i % 4 < 2) else -0.0028
                nxt = max(5.0, px * (1.0 + cyc + float(rng.normal(0.0, 0.0025))))
                hi = max(px, nxt) * (1.0 + 0.0028)
                lo = min(px, nxt) * (1.0 - 0.0028)
                vol = 1200.0 + float(abs(rng.normal(0.0, 200.0)))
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
                        "volume_hands": vol,
                        "amount": round(nxt * vol * 100.0, 2),
                        "vwap": round(nxt, 2),
                        "source": "test_v12",
                    }
                )
                px = nxt
            days_added += 1
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def test_nominal_ratio_reconstruction_and_slippage_parity() -> None:
    # QFQ stored as 8.00 while actual unadjusted turnover (amount / (volume*100)) = 10.00 -> ratio 1.25
    df = pd.DataFrame(
        [
            {"trade_date": "2021-03-01", "close": 8.00, "volume_hands": 100.0, "amount": 100000.0},
            {"trade_date": "2021-03-01", "close": 8.20, "volume_hands": 100.0, "amount": 102500.0},
        ]
    )
    rmap = compute_daily_nominal_ratio_map(df)
    assert abs(rmap["2021-03-01"] - 1.25) < 1e-4

    cfg = AccountCostConfig(fees_mode="IGNORE_ALL", slippage_ticks=1, tick_size=0.01)
    slip_nom = compute_leg_cost_rate_nominal(8.00, is_sell=False, cost_cfg=cfg, nominal_ratio=rmap["2021-03-01"], apply_slippage=True)
    # 0.01 / 10.00 = 0.0010 (instead of inflated 0.01 / 8.00 = 0.00125!)
    assert abs(slip_nom - 0.0010) < 1e-6


def test_fill_bar_no_phantom_same_bar_tp_and_conservative_penetration() -> None:
    cfg = AccountCostConfig(fees_mode="IGNORE_ALL", slippage_ticks=0, tick_size=0.01, queue_base_fill=0.0)
    # Limit buy @ 19.90 submitted at li=0; bar 1 dips to 19.90 AND bounces to 20.50 -> must NOT fill->TP in bar 1!
    # Bars 2-3 remain inside [19.92, 19.98] (neither TP 20.00 nor SL 19.80), so outcome MUST be NEITHER.
    # Under CONSERVATIVE_PENETRATION with queue_base_fill=0.0, exact touch 19.90 without crossing 19.89 doesn't fill at all!
    opens = np.array([20.00, 20.00, 19.95, 19.95])
    highs = np.array([20.02, 20.50, 19.98, 19.98])
    lows = np.array([19.98, 19.90, 19.92, 19.92])
    closes = np.array([20.00, 19.95, 19.95, 19.95])
    hms = np.array(["10:00", "10:05", "10:10", "10:15"])

    sim_touch = _simulate_single_candidate_path(
        decision_li=0,
        cut_pos=3,
        entry_mode="OFFSET_LIMIT",
        limit_px=19.90,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        hms=hms,
        decision_ts="2025-10-10 10:00",
        direction=DIRECTION_LONG_T,
        target_net_pct=0.5,
        stop_loss_pct=0.5,
        entry_ttl_bars=2,
        fill_realism="LIMIT_TOUCH",
        cost_cfg=cfg,
        nominal_ratio=1.0,
    )
    assert sim_touch is not None and sim_touch["filled"] is True
    # Must NOT credit bar 1's 20.50 high as TP_FIRST on the same bar 1 entry; ends NEITHER at 20.00!
    assert sim_touch["outcome"] == "NEITHER"

    sim_cons = _simulate_single_candidate_path(
        decision_li=0,
        cut_pos=3,
        entry_mode="OFFSET_LIMIT",
        limit_px=19.90,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        hms=hms,
        decision_ts="2025-10-10 10:00",
        direction=DIRECTION_LONG_T,
        target_net_pct=0.5,
        stop_loss_pct=0.5,
        entry_ttl_bars=2,
        fill_realism="CONSERVATIVE_PENETRATION",
        cost_cfg=cfg,
        nominal_ratio=1.0,
    )
    assert sim_cons is not None and sim_cons["filled"] is False


def test_non_overlapping_account_backtest_prevents_double_counting() -> None:
    # 10 sequential bars inside one day, each 4 bars to exit -> non-overlapping allows <= 3 trades, NOT 10!
    cfg = AccountCostConfig(base_shares=50000, t_shares_per_trade=10000)
    n_feat = len(BASE_FEATURE_NAMES) + 4
    rows = []
    for li in range(10):
        rows.append(
            {
                "trade_date": "2025-10-10",
                "hhmm": f"10:{li:02d}",
                "decision_li": li,
                "decision_ts": f"2025-10-10 10:{li:02d}",
                "entry_mode": "MARKET_REF",
                "limit_px": 25.0,
                "ref_close": 25.0,
                "nominal_ratio": 1.0,
                "filled": True,
                "fill_bar": li + 1,
                "exit_bar": min(12, li + 4),
                "fill_px": 25.0,
                "tp_px": 25.15,
                "sl_px": 24.85,
                "exit_px": 25.15,
                "outcome": "TP_FIRST",
                "realized_net_pct": 0.5,
                "x": [0.0] * n_feat,
            }
        )
    bundle = {
        "fill_model": {"feature_mean": [0.0] * n_feat, "feature_std": [1.0] * n_feat, "weights": [0.0] * n_feat, "bias": 2.0, "prior": 0.9},
        "cond_model": {"feature_mean": [0.0] * n_feat, "feature_std": [1.0] * n_feat, "weights": [[0.0] * n_feat] * 4, "bias": [1.0, -1.0, -5.0, -1.0], "temperature": 1.0, "cal_logit_bias": [0.0] * 4},
        "class_payoffs": {"TP_FIRST": 0.5, "SL_FIRST": -0.5, "AMBIGUOUS": -0.5, "NEITHER": 0.0},
        "neither_model": {"mean": 0.0},
    }
    res = backtest_non_overlapping_account_path(
        rows, bundle, mode_filter="MARKET_REF", cost_cfg=cfg, direction=DIRECTION_REVERSE_T
    )
    # li=0 exits at 4 -> li=4 exits at 8 -> li=8 exits at 12 => strictly 3 sequential non-overlapping trades!
    assert res["n_orders_submitted"] == 3
    assert res["n_filled"] == 3
    assert res["inventory_cap_shares"] == 50000
    assert res["shares_per_trade"] == 10000


def test_v12_asgi_evaluate_and_estimate_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "v12_test.db"
    storage = QuantStorage(db_path)
    bars = _generate_bars_v12(n_days=80, start_str="2025-09-25")
    storage.upsert_bars(TARGET_ASSET.secid, "5m", bars.to_dict("records"))

    app = create_app(db_path=db_path)
    code, res = _asgi_call(
        app,
        "POST",
        "/api/conditional-entry/evaluate",
        {
            "direction": DIRECTION_REVERSE_T,
            "target_net_pct": 0.5,
            "stop_loss_pct": 0.5,
            "fill_realism": "CONSERVATIVE_PENETRATION",
        },
    )
    assert code == 200, res
    assert res["direction"] == DIRECTION_REVERSE_T
    assert res["deployment_status"] == "SHADOW_ONLY"
    assert res["validation_governance"]["holdout_isolated"] is True
    assert res["dev_oos"]["end_date"] < UNBLINDED_HOLDOUT_START
    assert res["unblinded_diagnostic"]["start_date"] >= UNBLINDED_HOLDOUT_START
    assert "EV_GT_0_POLICY" in res["dev_oos"]["account_path_backtests"]

    # Expired after cutoff on latest DB bar 15:00
    ce, exp_res = _asgi_call(
        app,
        "GET",
        f"/api/conditional-entry/estimate?direction={DIRECTION_REVERSE_T}&target_net_pct=0.5&stop_loss_pct=0.5&horizon_end_hhmm=14:50",
    )
    assert ce == 200
    assert exp_res["status"] == "EXPIRED"

    # Non-expired intraday check on DB truncated at 11:15 on last day
    db2 = tmp_path / "v12_live.db"
    st2 = QuantStorage(db2)
    last_day = str(bars["trade_date"].max())
    bars_live = bars[~((bars["trade_date"] == last_day) & (bars["hhmm"] > "11:15"))].copy()
    st2.upsert_bars(TARGET_ASSET.secid, "5m", bars_live.to_dict("records"))
    app2 = create_app(db_path=db2)
    c2, _ = _asgi_call(
        app2,
        "POST",
        "/api/conditional-entry/evaluate",
        {"direction": DIRECTION_REVERSE_T, "target_net_pct": 0.5, "stop_loss_pct": 0.5},
    )
    assert c2 == 200
    c3, live_res = _asgi_call(
        app2,
        "GET",
        f"/api/conditional-entry/estimate?direction={DIRECTION_REVERSE_T}&target_net_pct=0.5&stop_loss_pct=0.5&horizon_end_hhmm=14:50",
    )
    assert c3 == 200, live_res
    assert live_res["status"] == "SHADOW_ONLY"
    assert len(live_res["candidates"]) == 4
    for cand in live_res["candidates"]:
        assert 0.0 <= cand["p_fill"] <= 1.0
        assert cand["tick_valid"] is True
