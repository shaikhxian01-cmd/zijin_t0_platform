# 紫金矿业 (601899.SH) T+0 量化平台 — 独立审计复现指南 (`audit/v3.2.2-reproducible`)

本分支 (`audit/v3.2.2-reproducible`) 基于 V3.2.2 源码基线 **`feat/v3.2-execution-precision`**（完整 SHA：`d570a170d2674f7c2a356b9a9cd82e122bd73454`，标签 `v3.2.2-precision-d570a17`）构建，保留历史 V1 / V2 / V3.1 / V3.2 / V3.2.1 全部代码分支、审计包与不可变标签完整不动。

V3.2.2 保持 **策略参数与回测撮合物理 100% 不变**，仅修复 V3.2.1 独立复核指出的审计辅助层缺口：
1. **`audit_tick_compliance()` 实算 `fill_slices` VWAP 与显式覆盖边界**：直接从 `realistic_event_ledger[*].fill_slices` 核算加权均价（实核 `431` 个委托/切片 `0` 违例，同时实算全账本 `152` 笔中 `50` 多切片 / `20` 非 Tick VWAP，CB 许可 `120` 笔中 `41` 多切片 / `18` 非 Tick VWAP），覆盖实时 `action_ladder` / `execution_card` 合法整档与 `"参考保本"` 标识，并显式报告未在归档 JSON 持久化的字段 (`uncovered_fields`)；非字典入参明确抛出 `TypeError`。
2. **修复本指南第四步脚本**：改用 `audit_tick_compliance(rep)`（整份报告字典）与无 `httpx2` 依赖的纯 ASGI 调用，确保一到五步按原样可执行通过。
3. **`/api/receipts` 与 `QuantStorage.add_exec_receipt()` 状态-成交数量一致性校验**：`FILLED` 须全额成交、`PARTIAL_FILL` 须严格部分成交 (`0 < filled < ordered`)、`UNFILLED_CANCELLED` 须 `0` 成交且 `avg_fill_px is None`。

---

## 1. 仓库分支与不可变标签拓扑

| 分支 / 标签 | Commit / SHA | 用途说明 |
| :--- | :--- | :--- |
| `main` / `v1-stable` | `8ec0531` / tag `v1-stable` | V1 稳定主干（保留不动） |
| `feat/v2-commodities-ladder-diagnostics` | `8815ac7` / tag `v2-pre-execution-rebuild-8815ac7` | V2 冻结代码与审计锚点 |
| `feat/v3-causal-execution-engine` | `49685f8` | V3.1 代码基线 |
| `audit/v3.1-reproducible` / `v3.1-audit-b94a448` | `b94a448` | V3.1 历史审计包 |
| `feat/v3.2-execution-precision` *(V3.2)* | `1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f` / tag `v3.2-precision-1e0e5a9` | V3.2 引擎核心修复 |
| `audit/v3.2-reproducible` / `v3.2-audit-44250a4` | `44250a4` | V3.2 历史审计包 |
| `feat/v3.2-execution-precision` *(V3.2.1)* | `7509d64aaf44a82c5b13961d26214ca6252858c7` / tag `v3.2.1-precision-7509d64` | V3.2.1 P1 外围工程节点 |
| `audit/v3.2.1-reproducible` / `v3.2.1-audit-a9833c9` | `a9833c908ff4212bf477df0b68eda123136b986f` | V3.2.1 历史审计包 |
| `feat/v3.2-execution-precision` *(V3.2.2 HEAD)* | `d570a170d2674f7c2a356b9a9cd82e122bd73454` / tag `v3.2.2-precision-d570a17` | **V3.2.2 业务源码基线**（零策略/撮合改动） |
| **`audit/v3.2.2-reproducible`** / **`v3.2.2-audit-*`** | **本分支 HEAD** | 在 `d570a17` 之上仅追加 `audit_bundle/` 与本复现手册（零源码改动） |

---

## 2. 审计包清单 (`audit_bundle/`)

- `audit_bundle/zijin_t0.db.gz`：`79,379,572` bytes（约 `75.70 MB`，`< 100 MB` 限制），SHA256 `8d622c98974770405943e7beec72272ab8ef50d436286c399180c23d7a36a2bf`。
  - 解压还原为 `data/zijin_t0.db`（`403,857,408` bytes，SHA256 `e8800959cb9e5f8c9729abb834e7a22fb79d20d216c35112e606605e298e310d`），含 `20` 条 `train_runs`。
- `audit_bundle/requirements-lock.txt`：`1,090` bytes，SHA256 `6b817f7b2b44828a4eb3aa83e03311c0ab9bba4ec50b401b812ba2ca661c7aaa`。
- `audit_bundle/v3-audit-reports/`：交付报告 (`DELIVERABLE_1/2/3.md`)、`v3_2_2_tick_audit_boundary.json`（`6,322` bytes，SHA256 `4180493ab39385fc944bd882bf3781a087675a7f562aac96b050ca90d08f5a67`）、`v3_2_1_tick_audit_boundary.json`、`MANIFEST_V3_2_SHA256.json` 与实验 JSON。
- `audit_bundle/v2-pre-execution-rebuild-8815ac7/`：V2 冻结源码、`diff` 补丁、旧交易明细与数据审计。
- `audit_bundle/BUNDLE_SHA256.json`：清单内 `37` 个交付与压缩快照文件（总计 `92,615,796` bytes / 约 `88.33 MB`；连同本清单文件共 `38` 个文件）的字节大小与 SHA256。

---

## 3. 五步独立离线复现流程

### 第一步：检出分支并逐字节校验 `audit_bundle/`
```bash
git checkout audit/v3.2.2-reproducible

python3 - <<'PY'
import hashlib, json, pathlib

manifest = json.loads(pathlib.Path("audit_bundle/BUNDLE_SHA256.json").read_text())
assert len(manifest["files"]) == 37
for rel, meta in manifest["files"].items():
    p = pathlib.Path("audit_bundle") / rel
    assert p.exists(), f"Missing: {p}"
    assert p.stat().st_size == meta["size_bytes"], f"Size mismatch: {rel}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == meta["sha256"], f"SHA256 mismatch: {rel}"
print(f"Step 1 OK: Verified {len(manifest['files'])} manifest files (38 total in audit_bundle/).")
PY
```

### 第二步：恢复 `data/zijin_t0.db` 并实算校验数据库 SHA256
> 请在启动写入服务前先完成数据库还原与哈希校验（只读 ASGI 校验不会改动原始库哈希）。

```bash
mkdir -p data
gunzip -c audit_bundle/zijin_t0.db.gz > data/zijin_t0.db

python3 - <<'PY'
import hashlib, json, pathlib, sqlite3

manifest = json.loads(pathlib.Path("audit_bundle/BUNDLE_SHA256.json").read_text())
db_path = pathlib.Path("data/zijin_t0.db")
h = hashlib.sha256()
with db_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
assert db_path.stat().st_size == manifest["uncompressed_db_size_bytes"]
assert h.hexdigest() == manifest["uncompressed_db_sha256"]

conn = sqlite3.connect(str(db_path))
runs = [r[0] for r in conn.execute("SELECT run_id FROM train_runs ORDER BY run_id").fetchall()]
assert len(runs) == 20 and runs == manifest["train_runs_in_db"]
print(f"Step 2 OK: DB verified ({db_path.stat().st_size} bytes, {len(runs)} train_runs).")
PY
```

### 第三步：安装锁定依赖并运行前端语法检查与 `pytest` 回归测试
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r audit_bundle/requirements-lock.txt

node --check frontend/js/app.js frontend/js/trainer.js frontend/js/charts.js frontend/js/ledger.js
python3 -m pytest -v tests/
```

### 第四步：校验 V3.2.2 VWAP 合规边界、实时阶梯与 `/api/receipts` 状态一致性（纯 ASGI，无需 `httpx2`）
```bash
python3 - <<'PY'
import json, pathlib
from backend.app import create_app
from backend.execution_sim import audit_tick_compliance
from tests.test_api_and_ws import _asgi_request

boundary = json.loads(pathlib.Path("audit_bundle/v3-audit-reports/v3_2_2_tick_audit_boundary.json").read_text())
for fname, expected in boundary["v3_2_json_audits"].items():
    rep = json.loads((pathlib.Path("audit_bundle/v3-audit-reports") / fname).read_text())
    res = audit_tick_compliance(rep, tick_size=0.01)
    assert res == expected["audit"], f"Audit mismatch for {fname}"
    assert res["non_tick_order_slice_prices_count"] == 0
    assert res["cb_active_vwap_non_tick_rows"] == 18

app_inst = create_app()
sc_snap, snap = _asgi_request(app_inst, "GET", "/api/live/snapshot?timeframe=5m&days=3")
assert sc_snap == 200
snap_audit = audit_tick_compliance(snap, tick_size=0.01)
assert snap_audit["non_tick_order_slice_prices_count"] == 0
assert snap_audit["coverage_breakdown"]["live_ladder_prices_checked"] == 24
assert snap_audit["coverage_breakdown"]["live_card_prices_checked"] >= 4

sc_rec, rec_data = _asgi_request(app_inst, "GET", "/api/receipts")
assert sc_rec == 200 and rec_data["calibration"]["n_receipts"] == 0
sc_bad, _ = _asgi_request(
    app_inst, "POST", "/api/receipts",
    {"direction": "LONG_T", "setup_type": "EXHAUST_L", "submitted_limit_px": 24.50, "ordered_shares": 10000, "filled_shares": 6000, "avg_fill_px": 24.50, "exec_status": "FILLED"},
)
assert sc_bad == 422
print("Step 4 OK: Verified V3.2.2 VWAP boundary (41/18 CB-active, 50/20 total), live UI ticks, and receipt state machine.")
PY
```

### 第五步：核对源码差异（确认 V3.2.2 零策略/撮合漂移）
```bash
# V3.2.1 (7509d64) -> V3.2.2 (d570a17) 审计与回执一致性变更
git diff 7509d64aaf44a82c5b13961d26214ca6252858c7..d570a170d2674f7c2a356b9a9cd82e122bd73454 --stat

# 确认 audit/v3.2.2-reproducible 相对 V3.2.2 源码基线零代码变更
git diff d570a170d2674f7c2a356b9a9cd82e122bd73454..audit/v3.2.2-reproducible --stat
```
