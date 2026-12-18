"""API, WebSocket, collector parsing, and ledger end-to-end tests using pure ASGI harness."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from backend.app import create_app
from backend.collectors import (
    SHANGHAI_TZ,
    build_cached_commodities,
    get_market_session_info,
    parse_eastmoney_trends,
    parse_sina_commodities,
    resample_1m_to_5m,
)
from backend.config import GOLD_10, TARGET_ASSET
from tests.test_simulator_and_trainer import _generate_synthetic_intraday_dataset


def _asgi_request(app: Any, method: str, path: str, body_obj: Optional[Dict[str, Any]] = None) -> tuple[int, Any]:
    """Execute an HTTP request directly against the FastAPI ASGI app without requiring httpx."""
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
    resp_chunks: list[bytes] = []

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


def _asgi_ws_first_snapshot(app: Any, path: str = "/ws/live") -> Dict[str, Any]:
    """Connect to FastAPI WebSocket endpoint directly over ASGI and read initial snapshot message."""
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    in_q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
    out_msgs: list[Dict[str, Any]] = []

    async def _run() -> None:
        await in_q.put({"type": "websocket.connect"})

        async def receive() -> Dict[str, Any]:
            return await in_q.get()

        async def send(msg: Dict[str, Any]) -> None:
            out_msgs.append(msg)
            if msg["type"] == "websocket.send":
                await in_q.put({"type": "websocket.disconnect", "code": 1000})

        await app(scope, receive, send)

    asyncio.run(_run())
    text_msg = next(m["text"] for m in out_msgs if m["type"] == "websocket.send")
    return json.loads(text_msg)


def test_session_state_machine_and_1m_resampling() -> None:
    s_obs = get_market_session_info(datetime(2026, 12, 17, 9, 35, tzinfo=SHANGHAI_TZ))
    assert s_obs["phase"] == "OPEN_OBSERVE"
    assert s_obs["can_open_t"] is False

    s_trade = get_market_session_info(datetime(2026, 12, 17, 10, 15, tzinfo=SHANGHAI_TZ))
    assert s_trade["phase"] == "TRADING_AM"
    assert s_trade["can_open_t"] is True

    s_flat = get_market_session_info(datetime(2026, 12, 17, 14, 53, tzinfo=SHANGHAI_TZ))
    assert s_flat["phase"] == "EOD_FLATTEN"
    assert s_flat["must_flatten"] is True

    lines = [
        "2026-12-17 09:30,24.50,24.52,24.55,24.48,12000,29400000,24.50",
        "2026-12-17 09:31,24.52,24.54,24.56,24.51,800,1963200,24.51",
        "2026-12-17 09:35,24.54,24.58,24.60,24.53,900,2212200,24.53",
    ]
    bars_1m = parse_eastmoney_trends(lines)
    assert len(bars_1m) == 3
    bars_5m = resample_1m_to_5m(bars_1m)
    assert len(bars_5m) == 1
    assert bars_5m[0]["hhmm"] == "09:35"
    assert bars_5m[0]["open"] == 24.50
    assert bars_5m[0]["close"] == 24.58
    assert bars_5m[0]["volume_hands"] == 13700.0

    # Sina futures parser (AU0, CU0, GC, HG)
    sample_sina = (
        'var hq_str_nf_AU0="黄金连续,143000,618.0,620.0,615.0,610.0,619.1,619.2,621.0,618.5,610.0,10,20";\n'
        'var hq_str_nf_CU0="沪铜连续,143000,74000,74500,73800,73500,74200,74210,74400,74100,74000,10,20";\n'
        'var hq_str_hf_GC="2660.0,0,2655,2656,2665,2640,14:30:00,2640.0";\n'
        'var hq_str_hf_HG="4.25,0,4.22,4.23,4.28,4.19,14:30:00,4.20";\n'
    )
    cmd = parse_sina_commodities(sample_sina, gold_weight=0.45)
    assert cmd["au_impulse"] > 1.0
    assert cmd["cu_impulse"] > 0.5
    assert cmd["cmdty_comp"] > 0.8


def test_fastapi_endpoints_train_deploy_ledger_and_ws(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_test.db")
    ctx = app.state.ctx
    df_5m, df_1d = _generate_synthetic_intraday_dataset(n_days=20)
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "5m", df_5m.to_dict("records"), source="test")
    ctx.storage.upsert_bars(TARGET_ASSET.secid, "1d", df_1d.to_dict("records"), source="test")
    ctx.storage.upsert_bars(GOLD_10[0].secid, "1d", df_1d.to_dict("records"), source="test")

    # 1. Health & status
    sc, body = _asgi_request(app, "GET", "/api/health")
    assert sc == 200 and body["ok"] is True

    sc, st_body = _asgi_request(app, "GET", "/api/status")
    assert sc == 200
    assert st_body["coverage"]["5m"]["days"] == 20

    # Seed commodity snapshot cache + test snapshot/ladder/commodities
    ctx.storage.upsert_asset_snapshots([
        {"secid": "FUT.AU0", "code": "AU0", "name": "沪金连续", "mcap_yi": 0.0, "last_price": 621.0, "day_chg_pct": 1.2, "vol_ratio": None},
        {"secid": "FUT.CU0", "code": "CU0", "name": "沪铜连续", "mcap_yi": 0.0, "last_price": 74500.0, "day_chg_pct": 0.8, "vol_ratio": None},
    ])
    cached_cmd = build_cached_commodities(ctx.storage.get_asset_snapshots(), gold_weight=0.45)
    assert cached_cmd["au_impulse"] == 1.2 and cached_cmd["cu_impulse"] == 0.8

    # 2. Live snapshot (fallback from 1m -> 5m seamlessly when only 5m present) + setup_radar + 3-tier ladder
    sc, snap = _asgi_request(app, "GET", "/api/live/snapshot?timeframe=1m&days=3")
    assert sc == 200
    assert snap["has_data"] is True
    assert snap["active_timeframe"] == "5m"
    assert snap["execution_card"]["rt_cost_pct"] > 0.10
    assert len(snap["setup_radar"]) == 4
    assert snap["commodities"]["cmdty_comp"] is not None
    lad = snap["action_ladder"]
    assert len(lad["long_t"]) == 3 and len(lad["short_t"]) == 3
    assert lad["long_t"][0]["entry_price"] > lad["long_t"][1]["entry_price"] > lad["long_t"][2]["entry_price"]
    assert lad["short_t"][0]["entry_price"] < lad["short_t"][1]["entry_price"] < lad["short_t"][2]["entry_price"]
    from backend.execution_sim import is_valid_tick_price
    ec_live = snap["execution_card"]
    for pk in ("suggested_tp_price", "long_t_stop_price", "short_t_stop_price", "long_t_breakeven_tick_price", "short_t_breakeven_tick_price"):
        assert is_valid_tick_price(ec_live[pk], 0.01)
    assert ec_live["breakeven_is_theoretical_ref"] is True
    for grp in (lad["long_t"], lad["short_t"]):
        for tier in grp:
            assert tier["breakeven_is_theoretical_ref"] is True
            for pk in ("entry_price", "tp_price", "sl_price", "breakeven_tick_price"):
                assert is_valid_tick_price(tier[pk], 0.01)
    assert snap["live_receipt_calibration"]["empirical_live_fill_rate_pct"] is None
    assert all(c["empirical_live_fill_rate_pct"] is None for c in snap["setup_decision_cards"])

    # 2b. Verify lookback_days=0 (full DB) training acceptance
    sc, tr_all = _asgi_request(
        app, "POST", "/api/train/run",
        {"timeframe": "5m", "lookback_days": 0, "n_folds": 3, "purge_days": 1},
    )
    assert sc == 200 and tr_all["started"] is True
    for _ in range(60):
        _, st_poll = _asgi_request(app, "GET", "/api/status")
        if not st_poll["train"]["running"]:
            break
        time.sleep(0.2)

    # 3. Update config
    sc, cfg_res = _asgi_request(
        app, "POST", "/api/config",
        {"strategy": {"z_thresh": 1.35}, "account": {"t_shares_per_trade": 8000}},
    )
    assert sc == 200
    assert cfg_res["config"]["strategy"]["z_thresh"] == 1.35
    assert cfg_res["config"]["account"]["t_shares_per_trade"] == 8000

    # 4. Run Walk-Forward training asynchronously & poll completion
    sc, tr_res = _asgi_request(
        app, "POST", "/api/train/run",
        {"timeframe": "5m", "lookback_days": 20, "n_folds": 3, "purge_days": 1},
    )
    assert sc == 200 and tr_res["started"] is True

    run_id = None
    for _ in range(60):
        _, st_poll = _asgi_request(app, "GET", "/api/status")
        tr_st = st_poll["train"]
        if not tr_st["running"] and tr_st["last_run_id"]:
            run_id = tr_st["last_run_id"]
            break
        time.sleep(0.25)
    assert run_id is not None, "Background Walk-Forward training did not finish in time"

    # 5. Deploy top plateau params
    sc, dep_res = _asgi_request(app, "POST", "/api/train/deploy", {"run_id": run_id, "rank": 1})
    assert sc == 200
    assert dep_res["config"]["source_run_id"] == run_id

    # 6. Matrix endpoint
    sc, mat_res = _asgi_request(app, "GET", "/api/matrix")
    assert sc == 200
    assert len(mat_res["gold_10"]) == 10
    assert len(mat_res["copper_10"]) == 10

    # 7. Ledger open -> close -> summary
    sc, open_res = _asgi_request(
        app, "POST", "/api/ledger/open",
        {"trade_date": "2026-12-17", "direction": "LONG_T", "shares": 10000, "open_time": "10:15", "open_price": 24.50, "model_signal_price": 24.49},
    )
    assert sc == 200
    tid = open_res["id"]

    sc, close_res = _asgi_request(app, "POST", f"/api/ledger/close/{tid}", {"close_time": "11:05", "close_price": 24.75})
    assert sc == 200
    assert close_res["net_pnl_rmb"] > 2000.0

    sc, led_res = _asgi_request(app, "GET", "/api/ledger")
    assert sc == 200 and led_res["summary"]["total_closed"] == 1
    assert led_res["summary"]["cum_wool_per_share"] > 0
    assert led_res["summary"]["diluted_cost_price"] < led_res["summary"]["base_cost_price"]

    sc_csv, csv_body = _asgi_request(app, "GET", "/api/ledger/export")
    assert sc_csv == 200 and "2026-12-17" in str(csv_body) and "LONG_T" in str(csv_body)

    # 7b. Real execution receipt calibration (tick validation + status/quantity consistency)
    for bad_payload in (
        {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.505, "ordered_shares": 10000, "filled_shares": 0, "exec_status": "UNFILLED_CANCELLED"},
        {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "ordered_shares": 10000, "filled_shares": 6000, "avg_fill_px": 24.50, "exec_status": "FILLED"},
        {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "ordered_shares": 10000, "filled_shares": 10000, "avg_fill_px": 24.50, "exec_status": "PARTIAL_FILL"},
        {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "ordered_shares": 10000, "filled_shares": 0, "avg_fill_px": 24.50, "exec_status": "PARTIAL_FILL"},
        {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "ordered_shares": 10000, "filled_shares": 0, "avg_fill_px": 24.50, "exec_status": "UNFILLED_CANCELLED"},
    ):
        sc_bad, _ = _asgi_request(app, "POST", "/api/receipts", bad_payload)
        assert sc_bad == 422, f"Expected 422 for contradictory receipt {bad_payload}, got {sc_bad}"

    sc_r1, _ = _asgi_request(
        app, "POST", "/api/receipts",
        {"trade_date": "2026-12-17", "signal_ts": "10:15", "direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "model_signal_price": 24.50, "ordered_shares": 10000, "filled_shares": 0, "exec_status": "UNFILLED_CANCELLED", "model_p_fill_forecast_pct": 70.0},
    )
    sc_r2, _ = _asgi_request(
        app, "POST", "/api/receipts",
        {"trade_date": "2026-12-17", "signal_ts": "10:45", "direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.60, "model_signal_price": 24.58, "ordered_shares": 10000, "filled_shares": 6000, "avg_fill_px": 24.60, "exec_status": "PARTIAL_FILL", "model_p_fill_forecast_pct": 60.0},
    )
    sc_r3, _ = _asgi_request(
        app, "POST", "/api/receipts",
        {"trade_date": "2026-12-17", "signal_ts": "11:10", "direction": "SHORT_T", "setup_type": "SURGE_S", "submitted_limit_px": 25.10, "model_signal_price": 25.10, "ordered_shares": 10000, "filled_shares": 10000, "avg_fill_px": 25.10, "exec_status": "FILLED", "model_p_fill_forecast_pct": 65.0, "submit_ts": "11:10:01.200", "fill_ts": "11:10:03.700", "exec_latency_ms": 2500, "bid1_px": 25.09, "ask1_px": 25.10, "l1_imbalance": -0.25},
    )
    assert sc_r1 == 200 and sc_r2 == 200 and sc_r3 == 200
    sc_rl, rec_payload = _asgi_request(app, "GET", "/api/receipts")
    assert sc_rl == 200
    cal = rec_payload["calibration"]
    assert cal["n_receipts"] == 3 and cal["filled_cnt"] == 2 and cal["partial_cnt"] == 1 and cal["unfilled_cnt"] == 1
    assert cal["mean_exec_latency_ms"] == 2500.0 and cal["microstructure_telemetry_logged"] == 1
    assert cal["empirical_live_fill_rate_pct"] == 66.7
    assert cal["empirical_share_fill_ratio_pct"] == 53.3
    assert cal["per_setup"]["EXHAUST_L"]["empirical_live_fill_rate_pct"] == 50.0
    assert cal["per_setup"]["SURGE_S"]["empirical_live_fill_rate_pct"] == 100.0
    _, snap_after = _asgi_request(app, "GET", "/api/live/snapshot?timeframe=5m&days=3")
    assert "hs300_filter_status" in snap_after and "microstructure_telemetry" in snap_after
    ex_card = next(c for c in snap_after["setup_decision_cards"] if c["setup_type"] == "EXHAUST_L")
    assert ex_card["empirical_live_fill_rate_pct"] == 50.0 and ex_card["empirical_live_n_receipts"] == 2
    from backend.execution_sim import audit_tick_compliance
    snap_tick = audit_tick_compliance(snap_after, tick_size=0.01)
    assert snap_tick["non_tick_order_slice_prices_count"] == 0
    assert snap_tick["coverage_breakdown"]["live_ladder_prices_checked"] == 24
    assert snap_tick["coverage_breakdown"]["live_card_prices_checked"] >= 4

    # 8. WebSocket snapshot handshake
    ws_msg = _asgi_ws_first_snapshot(app)
    assert ws_msg["type"] == "snapshot"
    assert ws_msg["data"]["has_data"] is True

    # 9. Full V8 JS DOM execution test against live API payloads (catches missing exports / null DOM IDs)
    _, run_detail = _asgi_request(app, "GET", f"/api/train/run/{run_id}")
    _, status_payload = _asgi_request(app, "GET", "/api/status")
    _verify_frontend_in_v8(snap_after, status_payload, run_detail, mat_res, led_res, rec_payload)


def _verify_frontend_in_v8(
    snap: Dict[str, Any],
    status_payload: Dict[str, Any],
    run_detail: Dict[str, Any],
    matrix_payload: Dict[str, Any],
    ledger_payload: Dict[str, Any],
    receipts_payload: Optional[Dict[str, Any]] = None,
) -> None:
    import re
    from py_mini_racer import MiniRacer
    from backend.config import FRONTEND_DIR

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    ids = re.findall(r'id=[\"\x27]([^\"\x27]+)[\"\x27]', html)

    js_files = [
        FRONTEND_DIR / "js" / "charts.js",
        FRONTEND_DIR / "js" / "trainer.js",
        FRONTEND_DIR / "js" / "ledger.js",
        FRONTEND_DIR / "js" / "app.js",
    ]
    # Static check: every literal getElementById('...') across JS must exist in index.html
    html_id_set = set(ids)
    for jf in js_files:
        for ref_id in re.findall(r"getElementById\(['\"]([^'\"]+)['\"]\)", jf.read_text(encoding="utf-8")):
            assert ref_id in html_id_set, f"{jf.name} references missing DOM id: {ref_id}"

    ctx = MiniRacer()
    harness = f"""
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
    const console = {{ log(){{}}, error(...a) {{ window._errors.push(a.join(' ')); }} }};
    window._errors = [];
    class Chart {{
      constructor(c, cfg) {{ this.canvas = {{ id: 'c' }}; this.data = cfg.data; this.options = cfg.options; }}
      update(){{}} draw(){{}} resize(){{}}
    }}
    Chart.defaults = {{}};
    class WebSocket {{ constructor() {{ this.readyState = 1; }} send(){{}} }}
    WebSocket.OPEN = 1;
    function setTimeout(){{}} function clearTimeout(){{}} function setInterval(){{}} function clearInterval(){{}}
    const _snap = {json.dumps(snap)};
    const _status = {json.dumps(status_payload)};
    const _run = {json.dumps(run_detail)};
    const _mat = {json.dumps(matrix_payload)};
    const _led = {json.dumps(ledger_payload)};
    const _rec = {json.dumps(receipts_payload or {"receipts": [], "calibration": {"n_receipts": 0}})};
    async function fetch(url) {{
      if (url.includes('/api/live/snapshot')) return {{ ok: true, async json(){{ return _snap; }} }};
      if (url.includes('/api/status')) return {{ ok: true, async json(){{ return _status; }} }};
      if (url.includes('/api/train/run/')) return {{ ok: true, async json(){{ return _run; }} }};
      if (url.includes('/api/matrix')) return {{ ok: true, async json(){{ return _mat; }} }};
      if (url.includes('/api/receipts')) return {{ ok: true, async json(){{ return _rec; }} }};
      if (url.includes('/api/ledger')) return {{ ok: true, async json(){{ return _led; }} }};
      return {{ ok: true, async json(){{ return {{}}; }} }};
    }}
    """
    ctx.eval(harness)
    for jf in js_files:
        ctx.eval(jf.read_text(encoding="utf-8"))

    res_apply = ctx.eval("try { App.applySnapshot(_snap); 'OK'; } catch(e) { e.name + ': ' + e.message; }")
    assert res_apply == "OK", f"App.applySnapshot threw: {res_apply}"
    assert "DB 5m:" in ctx.eval("document.getElementById('archiveBadge').textContent")
    assert ctx.eval("document.getElementById('kpiPrice').textContent") not in ("", "--")
    assert ctx.eval("String(document.getElementById('cfgBaseShares').value)") == "50000"
    assert int(ctx.eval("document.getElementById('setupRadarBox').innerHTML.length")) > 20
    assert int(ctx.eval("document.getElementById('execLadderGrid').innerHTML.length")) > 20
    assert "参考保本" in ctx.eval("document.getElementById('execLadderGrid').innerHTML")
    assert "(档¥" in ctx.eval("document.getElementById('execLadderGrid').innerHTML")
    ctx.eval("window._ledRes = null; Ledger.load().then(() => { window._ledRes = 'OK'; });")
    assert ctx.eval("window._ledRes") == "OK"
    assert "实成率" in ctx.eval("document.getElementById('recCalibrationSummary').textContent") or "暂无" in ctx.eval("document.getElementById('recCalibrationSummary').textContent")

    # Verify Trainer, Matrix, Ledger rendering paths also execute cleanly
    res_train = ctx.eval("try { Trainer.renderCoverage(_status.coverage); 'OK'; } catch(e) { e.message; }")
    assert res_train == "OK"
    assert ctx.eval("typeof Trainer.renderCoverage === 'function'") is True
    assert ctx.eval("typeof Ledger.load === 'function'") is True
    assert ctx.eval("typeof App.switchTab === 'function'") is True
    assert ctx.eval("try { App.setLadderSide('LONG_T'); App.setLadderSide('SHORT_T'); App.setSigFilter('block'); Charts.setTimeRange('am'); 'OK'; } catch(e) { e.message; }") == "OK"
