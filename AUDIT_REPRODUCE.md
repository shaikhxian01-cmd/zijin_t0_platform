# 紫金矿业 (601899.SH) T+0 量化平台 — 独立审计复现指南 (`audit/v3.2-reproducible`)

本分支 (`audit/v3.2-reproducible`) 基于 V3.2 源码基线 **`feat/v3.2-execution-precision`**（完整 SHA：`1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f`）构建，打包了 **完全离线、字节级可校验** 的全量数据库快照、Python 依赖锁清单 `requirements-lock.txt`、V2 冻结审计证据与 V3/V3.1/V3.2 三份交付报告及明细，供独立审阅方 `git clone` 后在本地完整复现所有测试、哈希与实证计算。

---

## 1. 仓库分支与不可变标签拓扑

| 分支 / 标签 | Commit (短 / 完整 40 位 SHA) | 用途说明 |
| :--- | :--- | :--- |
| `main` | `8ec0531` | V1 稳定主干（保留不动） |
| `v1-stable` (tag) | `da3de19` *(指向 V1)* | V1 里程碑标签 |
| `feat/v2-commodities-ladder-diagnostics` | `8815ac7` | V2 冻结代码分支 |
| `v2-pre-execution-rebuild-8815ac7` (tag) | `2d77645` *(指向 V2)* | V2 冻结审计标签 |
| `feat/v3-causal-execution-engine` | `49685f8` | V3.1 代码基线 |
| `audit/v3.1-reproducible` / `v3.1-audit-b94a448` | `b94a448` | V3.1 已归档审计包（完整保留对照） |
| `feat/v3.2-execution-precision` / `v3.2-precision-1e0e5a9` | `1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f` | **V3.2 业务源码基线**（修复 tick、零量、事前 P(Fill)、方案 A Cancel/Replace 与切片 Markout） |
| **`audit/v3.2-reproducible`** | **本分支 HEAD** | 在 `1e0e5a9` 之上追加 `audit_bundle/` 与本复现手册（零业务代码改动） |

> 长期归档与审计引用建议直接锚定完整 40 位提交 SHA（以及不可变标签 `v3.2-precision-1e0e5a9` / `v3.2-audit-*`），并在 GitHub 仓库设置中对 `audit/*` 分支开启保护。

---

## 2. 审计包清单 (`audit_bundle/`)

- `audit_bundle/zijin_t0.db.gz`：`79,378,462` bytes（约 `75.70 MB`，低于 GitHub 单文件 `100 MB` 限制），SHA256 `dcff97e12d3e401ae125308cc4cc5d8dbc52a90c094a219331a0a3466c42e14c`。
  - 解压还原为 `data/zijin_t0.db`（`403,849,216` bytes，SHA256 `a308dd8c6699c215bc36984fb91d2d6c61b2c896aa88f38af0ac64a3aa195d76`）。
  - 含 `1,757,170` 条行情 K 线（`2016-01-04` ~ `2026-12-17 15:00`）与全部 `20` 条 `train_runs`（涵盖 V2 基准 `wf_5m_20261218_032658_303375`、V3.1 归档与 V3.2 三组官方运行 `wf_5m_20261218_121450_c58567`、`wf_5m_20261218_121647_df7fa3`、`wf_5m_20261218_121846_020e2f`）。
- `audit_bundle/requirements-lock.txt`：导出报告环境（Python `3.14.7`, `macOS-15.7.9-x86_64`）完整 `pip freeze` 依赖版本锁定。
- `audit_bundle/v3-audit-reports/`：三份最新 V3.2 交付报告 (`DELIVERABLE_1/2/3.md`)、`MANIFEST_V3_2_SHA256.json` 与 V3/V3.1/V3.2 完整实验 JSON。
- `audit_bundle/v2-pre-execution-rebuild-8815ac7/`：V2 冻结源码、`diff` 补丁、旧交易明细与数据审计。
- `audit_bundle/BUNDLE_SHA256.json`：清单内 `35` 个交付物与压缩快照文件（总计 `92,601,105` bytes / 约 `88.31 MB`；连同校验清单自身共 `36` 个文件）的字节大小与 SHA256。

---

## 3. 五步独立离线复现流程

### 第一步：检出分支并逐字节校验 `audit_bundle/`
```bash
git checkout audit/v3.2-reproducible

python3 - <<'PY'
import hashlib, json, pathlib

manifest = json.loads(pathlib.Path("audit_bundle/BUNDLE_SHA256.json").read_text())
for rel, meta in manifest["files"].items():
    p = pathlib.Path("audit_bundle") / rel
    assert p.exists(), f"Missing: {p}"
    assert p.stat().st_size == meta["size_bytes"], f"Size mismatch: {rel}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == meta["sha256"], f"SHA256 mismatch: {rel}"
print(f"Verified all {len(manifest['files'])} files in audit_bundle/BUNDLE_SHA256.json.")
PY
```

### 第二步：恢复 `data/zijin_t0.db` 并实算校验数据库 SHA256
> 请在启动后端服务或新跑训练前完成本步骤（避免后续写入新 `train_runs` 记录改变数据库哈希）。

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
assert runs == manifest["train_runs_in_db"]
print(f"DB restored & verified: {db_path.stat().st_size} bytes, {len(runs)} train_runs matched.")
PY
```

### 第三步：安装锁定依赖并运行全部自动化测试（含 V3.2 tick/零量/切片回归测试）
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r audit_bundle/requirements-lock.txt  # 或 pip install -r requirements-dev.txt

node --check frontend/js/app.js frontend/js/trainer.js frontend/js/charts.js frontend/js/ledger.js
python3 -m pytest -v tests/
```

### 第四步：独立离线重跑 V3.2 全量 7 折 WF + 200 种子 CRN（可选）
建议先备份快照 `cp data/zijin_t0.db data/zijin_t0.db.audit_snapshot`，再用 V2 同源配置离线复跑：
```bash
python3 - <<'PY'
import json, pathlib
from backend.config import DB_PATH, AccountCostConfig, T0StrategyParams
from backend.storage import QuantStorage
from backend.trainer import run_walk_forward_training

cfg = json.loads(pathlib.Path("audit_bundle/v2-pre-execution-rebuild-8815ac7/active_config_8815ac7.json").read_text())
res = run_walk_forward_training(
    QuantStorage(DB_PATH),
    timeframe="5m", lookback_days=0, n_folds=7, purge_days=2, embargo_days=2,
    base_params=T0StrategyParams.from_dict(cfg["strategy"]),
    cost_cfg=AccountCostConfig.from_dict(cfg["account"]),  # ZERO_COMM_STATUTORY_TAX
)
print(res["research_manifest"])
print("OOS_THEO:", res["oos_summary"]["net_pnl_rmb"], "OOS_REAL:", res["realistic_oos_summary"]["net_pnl_rmb"])
PY
```

### 第五步：核对源码差异
```bash
# V3.1 (49685f8) -> V3.2 (1e0e5a9) 全量修复 diff
git diff 49685f8..1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f

# 确认 audit/v3.2-reproducible 相对 V3.2 基线仅增加审计包，零业务代码变更
git diff 1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f..audit/v3.2-reproducible --stat
```
