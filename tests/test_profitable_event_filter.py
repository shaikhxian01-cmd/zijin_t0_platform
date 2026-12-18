"""Unit and ASGI tests for V4.2 V3.3-event + V1.2 VWAP_LIMIT conservative execution filter."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.app import create_app
from backend.config import GOLD_10, COPPER_10, TARGET_ASSET, UNBLINDED_HOLDOUT_START
from backend.profitable_event_filter import V42_EVENT_GROUPS
from backend.storage import QuantStorage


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


def _seed_v42_db(db_path: Path, n_days: int = 75) -> None:
    storage = QuantStorage(db_path)
    rng = np.random.default_rng(101)
    d = date(2025, 9, 15)
    hms = [
        f"{m // 60:02d}:{m % 60:02d}"
        for m in list(range(9 * 60 + 35, 11 * 60 + 35, 5)) + list(range(13 * 60 + 5, 15 * 60 + 5, 5))
    ]
    bars_5m: List[Dict[str, Any]] = []
    bars_1d: List[Dict[str, Any]] = []
    sec_bars: Dict[str, List[Dict[str, Any]]] = {a.secid: [] for a in GOLD_10[:6] + COPPER_10[:6]}
    px = 24.0
    days_done = 0
    while days_done < n_days:
        if d.weekday() < 5:
            td = d.isoformat()
            d_open = px
            # Create periodic +gapfade and +surge setups for test exercise
            gap = 0.016 if (days_done % 4 == 0) else 0.0
            px = px * (1.0 + gap)
            for b_i, hm in enumerate(hms):
                drift = -0.0020 if (gap > 0 and b_i < 8) else float(rng.normal(0.0, 0.0025))
                nxt = max(8.0, px * (1.0 + drift))
                hi = max(px, nxt) * 1.0025
                lo = min(px, nxt) * 0.9975
                vol = 1200.0
                bars_5m.append(
                    {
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
                    }
                )
                for secid in sec_bars:
                    sp = 10.0 * (1.0 + 0.001 * (b_i % 5))
                    sec_bars[secid].append(
                        {"ts": f"{td} {hm}", "trade_date": td, "hhmm": hm, "open": sp, "high": sp * 1.002, "low": sp * 0.998, "close": sp, "volume_hands": 500.0, "amount": sp * 50000.0}
                    )
                px = nxt
            bars_1d.append(
                {
                    "ts": td,
                    "trade_date": td,
                    "hhmm": "15:00",
                    "open": round(d_open, 2),
                    "high": round(max(d_open, px) * 1.01, 2),
                    "low": round(min(d_open, px) * 0.99, 2),
                    "close": round(px, 2),
                    "volume_hands": 50000.0,
                    "amount": round(px * 5000000.0, 2),
                }
            )
            days_done += 1
        d += timedelta(days=1)

    storage.upsert_bars(TARGET_ASSET.secid, "5m", bars_5m, source="test_v42")
    storage.upsert_bars(TARGET_ASSET.secid, "1d", bars_1d, source="test_v42")
    for secid, srows in sec_bars.items():
        storage.upsert_bars(secid, "5m", srows, source="test_v42")


def test_v42_event_filter_separated_groups_and_fixed_spec(tmp_path: Path) -> None:
    db_path = tmp_path / "v42_test.db"
    _seed_v42_db(db_path, n_days=75)
    app = create_app(db_path=db_path)

    code, res = _asgi_call(app, "POST", "/api/event-filter/evaluate", {})
    assert code == 200, res
    cfg = res["fixed_config"]
    assert cfg["direction"] == "REVERSE_T"
    assert cfg["entry_mode"] == "VWAP_LIMIT"
    assert cfg["fill_realism"] == "CONSERVATIVE_PENETRATION"
    assert cfg["target_net_pct"] == 0.8
    assert cfg["stop_loss_pct"] == 0.5
    assert res["validation_governance"]["holdout_isolated"] is True
    assert res["validation_governance"]["dev_oos_range"][1] < UNBLINDED_HOLDOUT_START

    groups = res["dev_oos_groups"]
    for name in V42_EVENT_GROUPS:
        assert name in groups
        for side_key in ("raw_vwap_limit", "v12_screened_ev"):
            row = groups[name][side_key]
            assert {"n_filled", "net_pnl_rmb", "profit_factor", "max_drawdown_rmb", "passes_research_gate"}.issubset(row.keys())
