# 紫金矿业 (601899.SH) T+0 量化平台 — 独立审计复现指南 (`audit/v3.2.1-reproducible`)

本分支 (`audit/v3.2.1-reproducible`) 基于 V3.2.1 源码基线 **`feat/v3.2-execution-precision`**（完整 SHA：`7509d64aaf44a82c5b13961d26214ca6252858c7`，标签 `v3.2.1-precision-7509d64`）构建，保留先前 V3.2 源码节点 `1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f` 与所有历史审计分支/标签完整不动。

V3.2.1（方案 2）严格保持 **策略参数与回测撮合物理 100% 不变**，仅落地 V3.2 独立审计建议的三项外围 P1 工程治理修复：
1. 保本参考价合法档位与明确标识（`breakeven_tick_price` + `"参考保本"` 非委托提示）；
2. 明确委托/成交切片合规价 (`non_tick_order_slice_prices_count == 0`) 与多笔成交加权持仓成本 (`accounting_vwap_non_tick_rows`) 的审计边界；
3. 实盘成交回执校准存储 (`live_exec_receipts`)、`/api/receipts` 接口与前端回执台账。

---

## 1. 仓库分支与不可变标签拓扑

| 分支 / 标签 | Commit / SHA | 用途说明 |
| :--- | :--- | :--- |
| `main` / `v1-stable` | `8ec0531` / tag `v1-stable` | V1 稳定主干（保留不动） |
| `feat/v2-commodities-ladder-diagnostics` | `8815ac7` / tag `v2-pre-execution-rebuild-8815ac7` | V2 冻结代码与审计锚点 |
| `feat/v3-causal-execution-engine` | `49685f8` | V3.1 代码基线 |
| `audit/v3.1-reproducible` / `v3.1-audit-b94a448` | `b94a448` | V3.1 历史审计包（保留对照） |
| `feat/v3.2-execution-precision` *(V3.2 节点)* | `1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f` / tag `v3.2-precision-1e0e5a9` | V3.2 引擎核心修复基线 |
| `audit/v3.2-reproducible` / `v3.2-audit-44250a4` | `44250a4` | V3.2 历史审计包（保留对照） |
| `feat/v3.2-execution-precision` *(V3.2.1 HEAD)* | `7509d64aaf44a82c5b13961d26214ca6252858c7` / tag `v3.2.1-precision-7509d64` | **V3.2.1 业务源码基线**（零策略/撮合改动，仅 P1 治理完善） |
| **`audit/v3.2.1-reproducible`** / **`v3.2.1-audit-*`** | **本分支 HEAD** | 在 `7509d64` 之上仅追加 `audit_bundle/` 与本复现手册（零业务代码改动） |

> 长期归档与审计引用请直接锚定完整 40 位提交 SHA 及不可变标签，并在 GitHub 仓库设置中开启分支与标签保护。

---

## 2. 审计包清单 (`audit_bundle/`)

- `audit_bundle/zijin_t0.db.gz`：`79,379,572` bytes（约 `75.70 MB`，低于 GitHub 单文件 `100 MB` 限制），SHA256 `8d622c98974770405943e7beec72272ab8ef50d436286c399180c23d7a36a2bf`。
  - 解压还原为 `data/zijin_t0.db`（`403,857,408` bytes，SHA256 `e8800959cb9e5f8c9729abb834e7a22fb79d20d216c35112e606605e298e310d`）。
  - 包含全部 `20` 条 `train_runs`（涵盖 V2 基准及 V3.2 三组官方运行 `wf_5m_20261218_121450_c58567`、`wf_5m_20261218_121647_df7fa3`、`wf_5m_20261218_121846_020e2f`）。
- `audit_bundle/requirements-lock.txt`：`1,090` bytes，SHA256 `6b817f7b2b44828a4eb3aa83e03311c0ab9bba4ec50b401b812ba2ca661c7aaa`。
- `audit_bundle/v3-audit-reports/`：三份交付报告 (`DELIVERABLE_1/2/3.md`)、`v3_2_1_tick_audit_boundary.json`（`1,950` bytes，SHA256 `7ebae5d186ed88a295fbe68adb8e4a6fac72f4049c0d992219f1cae2280d4b65`）、`MANIFEST_V3_2_SHA256.json` 与实验 JSON。
- `audit_bundle/v2-pre-execution-rebuild-8815ac7/`：V2 冻结源码、`diff` 补丁、旧交易明细与数据审计。
- `audit_bundle/BUNDLE_SHA256.json`：清单内 `36` 个交付与压缩快照文件（总计 `92,607,033` bytes / 约 `88.32 MB`；连同本清单文件共 `37` 个文件）的字节大小与 SHA256。

---

## 3. 五步独立离线复现流程

### 第一步：检出分支并逐字节校验 `audit_bundle/`
```bash
git checkout audit/v3.2.1-reproducible

python3 - <<'PY'
import hashlib, json, pathlib

manifest = json.loads(pathlib.Path("audit_bundle/BUNDLE_SHA256.json").read_text())
assert len(manifest["files"]) == 36
for rel, meta in manifest["files"].items():
    p = pathlib.Path("audit_bundle") / rel
    assert p.exists(), f"Missing: {p}"
    assert p.stat().st_size == meta["size_bytes"], f"Size mismatch: {rel}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == meta["sha256"], f"SHA256 mismatch: {rel}"
print(f"Verified all {len(manifest['files'])} manifest files (37 files total in audit_bundle/).")
PY
```

### 第二步：恢复 `data/zijin_t0.db` 并实算校验数据库 SHA256
> 请在启动后端或运行写入测试前完成本步骤（避免写入新记录改变数据库原始哈希）。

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
print(f"DB verified: {db_path.stat().st_size} bytes, {len(runs)} train_runs matched.")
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

### 第四步：校验 V3.2.1 P1 新增边界与实盘回执校准模块（可选全量 WF 复跑）
```bash
python3 - <<'PY'
import json, pathlib
from backend.execution_sim import audit_tick_compliance
from fastapi.testclient import TestClient
from backend.app import app

boundary = json.loads(pathlib.Path("audit_bundle/v3-audit-reports/v3_2_1_tick_audit_boundary.json").read_text())
for fname, expected in boundary["v3_2_json_audits"].items():
    rep = json.loads((pathlib.Path("audit_bundle/v3-audit-reports") / fname).read_text())
    res = audit_tick_compliance(rep.get("realistic_oos_summary", {}).get("trades", []))
    assert res["non_tick_order_slice_prices_count"] == 0
    assert res["checked_order_and_slice_prices"] == expected["oos_realistic"]["checked_order_and_slice_prices"]

with TestClient(app) as client:
    r = client.get("/api/receipts")
    assert r.status_code == 200 and r.json()["calibration"]["n_receipts"] >= 0
print("Verified v3_2_1_tick_audit_boundary.json & /api/receipts.")
PY
```

### 第五步：核对源码差异（确认 V3.2.1 零策略/撮合漂移）
```bash
# V3.2 (1e0e5a9) -> V3.2.1 (7509d64) P1 变更范围
git diff 1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f..7509d64aaf44a82c5b13961d26214ca6252858c7 --stat

# 确认 audit/v3.2.1-reproducible 相对 V3.2.1 源码基线仅增加审计包，零代码改动
git diff 7509d64aaf44a82c5b13961d26214ca6252858c7..audit/v3.2.1-reproducible --stat
```
