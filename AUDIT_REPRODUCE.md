# 紫金矿业 (601899.SH) T+0 量化平台 — 独立审计复现指南 (`audit/v3.1-reproducible`)

本分支 (`audit/v3.1-reproducible`) 基于研发分支 `feat/v3-causal-execution-engine` (`49685f8`) 构建，打包了 **完全离线、字节级可校验** 的全量数据库快照、V2 冻结审计包（非数据库证据）以及 V3 / V3.1 三份交付物与实验明细，供独立审计方直接 `git clone` 后在本地完整复现所有计算、测试与实证报告。

---

## 1. 仓库分支与标签拓扑

| 分支 / 标签 | Commit | 用途说明 |
| :--- | :--- | :--- |
| `main` | `8ec0531` | V1 原始基线（保留不动） |
| `v1-stable` (tag) | `8ec0531` | V1 稳定里程碑标签 |
| `feat/v2-commodities-ladder-diagnostics` | `8815ac7` | V2 冻结前最终代码态 |
| `v2-pre-execution-rebuild-8815ac7` (tag) | `8815ac7` | V2 冻结审计标签 |
| `feat/v3-causal-execution-engine` | `49685f8` | V3 / V3.1 因果信号与真实撮合引擎源码（不含大体积二进制数据） |
| `audit/v3.1-reproducible` | **本分支** | 在 `49685f8` 之上追加 `audit_bundle/` 与本复现手册，实现单分支全量离线复现 |

---

## 2. 审计包清单 (`audit_bundle/`)

- `audit_bundle/zijin_t0.db.gz`：`79,464,581` bytes（约 `75.78 MB`，低于 GitHub 单文件 `100 MB` 硬限制）。
  - 解压后为 `data/zijin_t0.db`（`416,026,624` bytes，SHA256 `b15fad8553d3dd6706c134bab0331882767a89c7c8ea14e89d151f00cdd30b3f`）。
  - 含 `1,757,170` 条行情 K 线（覆盖 `2016-01-04` ~ `2026-12-17 15:00`）及全部 `17` 次归档 `train_runs`（涵盖 V2 基准 `wf_5m_20261218_032658_303375` 与 V3.1 核心运行 `wf_5m_20261218_102935_a4757f`、`wf_5m_20261218_103127_d43eaf`、`wf_5m_20261218_103322_bad266`）。
- `audit_bundle/v3-audit-reports/`：
  - `DELIVERABLE_1_RESEARCH_GOVERNANCE.md`（交付物 1：研究治理与零泄漏重验报告）
  - `DELIVERABLE_2_REALISTIC_EXECUTION.md`（交付物 2：真实限价撮合评估报告）
  - `DELIVERABLE_3_V2_VS_V3_COMPARISON.md`（交付物 3：V2 与 V3/V3.1 收益对照）
  - `MANIFEST_V3_1_SHA256.json` 及 `v3_1_*.json` / `v3_*.json` 完整实验明细
- `audit_bundle/v2-pre-execution-rebuild-8815ac7/`：
  - `diff_b07aa75_to_8815ac7.patch`、冻结源码 `src/`、`trades_150/158/178/194*.json`、`wf_5m_20261218_032658_303375.json`、`coverage_audit_8815ac7.json`、`active_config_8815ac7.json`、`env_8815ac7.json`、`MANIFEST_SHA256.json`。
  - 注：`zijin_t0_8815ac7.db` 已通过同源数据库 `audit_bundle/zijin_t0.db.gz` 完整保留（完全一致的 `1,757,170` 条行情数据与运行 `wf_5m_20261218_032658_303375`）。
- `audit_bundle/BUNDLE_SHA256.json`：清单内全部 `30` 个交付物与快照文件（总计 `88,077,509` bytes / 约 `84.00 MB`；连同校验清单自身共 `31` 个文件）的完整字节数与 SHA256 清单。

---

## 3. 五步独立复现流程（完全离线）

### 第一步：检出分支并校验审计包完整性
```bash
git checkout audit/v3.1-reproducible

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

### 第二步：恢复 `data/zijin_t0.db` 并校验解压 SHA256
> 请在启动后端服务或新跑训练前完成此校验（避免后续新写入的 `train_runs` 记录改变数据库文件哈希）。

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

### 第三步：安装依赖并运行自动化测试套件（含反泄漏与撮合单元测试）
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 前端 JS 语法检查（需已安装 Node.js）
node --check frontend/js/app.js frontend/js/trainer.js frontend/js/charts.js frontend/js/ledger.js

# 后端全量测试（单元测试、因果防泄漏检查、V3.1 撮合修复验证）
python3 -m pytest -v tests/
```

### 第四步：独立重跑 Walk-Forward + Holdout 盲测（可选，完全离线）
`data/zijin_t0.db` 已包含完整历史分钟线与板块数据，可直接离线重跑训练（建议先备份一份 `cp data/zijin_t0.db data/zijin_t0.db.audit_snapshot`）：
```bash
# 通过 CLI 执行严格外层 7 折 Purged Walk-Forward + Final Holdout 训练
python3 -m backend.cli train --timeframe 5m --days 0 --folds 7
```
核对输出中的：
- `data_snapshot.data_snapshot_sha256`（应为 `51d9c10f7d6afb7f4b7bf0d4cccb7c57e41dd5295337a734e04fb3199bbfc069`）
- `oos_summary`、`holdout_summary`、`stress_test`、`best_params`

### 第五步：启动本地控制台浏览实盘与训练看板（可选）
```bash
./run.sh
# 浏览器打开 http://127.0.0.1:8765
```
可在 Web 端切换历史已归档的 `train_runs`（如 `wf_5m_20261218_103127_d43eaf`），对照查看 `audit_bundle/v3-audit-reports/` 中三份交付报告的每一项统计口径与撮合矩阵。

---

## 4. 代码差异审查常用命令

```bash
# 对比 V1 (main) -> V2 (8815ac7)
git diff main..feat/v2-commodities-ladder-diagnostics

# 对比 V2 (8815ac7) -> V3.1 (49685f8)
git diff feat/v2-commodities-ladder-diagnostics..feat/v3-causal-execution-engine

# 确认 audit/v3.1-reproducible 相对 V3.1 (49685f8) 仅新增 audit_bundle/ 与 AUDIT_REPRODUCE.md，未改动任何业务代码
git diff feat/v3-causal-execution-engine..audit/v3.1-reproducible --stat
```
