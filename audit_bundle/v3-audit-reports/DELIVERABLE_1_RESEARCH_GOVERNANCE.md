# 交付物 1：研究治理与可复现性审计报告（V3.1 Re-Verified）

- **项目路径**: `/Users/youzuyu/.gemini/antigravity/scratch/zijin_t0_platform`
- **V3.1 已提交代码基线**: `feat/v3-causal-execution-engine` / Commit `49685f8`（**`git_working_tree_clean = true`**，正式可复现运行）
- **V2 不可变冻结标签**: `v2-pre-execution-rebuild-8815ac7`（Commit `8815ac7dcc85d8cffe30b9f319e0861299b05de6`）
- **V1 稳定主干**: `main`（Commit `8ec05316617745b24de17cc3160c38eba41af5ef`，未改写）
- **核心优化目标**: $\max E[C_T^{\text{实际成交}}]$（统一底仓分母 `base_shares = 50,000` 股）

---

## 1. 阶段一不可变冻结证据包与 ZIP 交付差异说明（含 P2-03）

1. **本地冻结归档完整性（`archives/v2-pre-execution-rebuild-8815ac7/`）**  
   在重构前已对 `8815ac7` 完成本地只读快照归档，包含 `zijin_t0_8815ac7.db`（411,410,432 字节，SHA256 `29ce0cadb309ded1...`，1,687 天 5m / 2,661 天 1d 无内部缺口）、`wf_5m_20261218_032658_303375.json`、`diff_b07aa75_to_8815ac7.patch` 与 `158 / 150 / 194 / 178` 逐笔明细。
2. **源码 ZIP 与全量库快照说明（P2-03 诚实披露）**  
   因 `.gitignore` 明确排除了 `data/` 与 `archives/`（避免 411 MB 二进制数据库进 Git 仓库），仅打包 Git 追踪源码时 `data/zijin_t0.db` 仅为空表结构（45 KB）。第三方独立复跑 1,687 日实证结果时，须由交付方**另行打包 `zijin_t0.db` 快照或脱敏 Parquet + `MANIFEST_V3_1_SHA256.json` + 完整 Run JSON**；在仅审阅源码 ZIP 环境下，历史实证数字均属「本机 1,687 天数据库实跑产出，需配合库快照复跑验真」。

---

## 2. 独立代码复核缺陷（P0 / P1 / P2）逐项闭环修复清单

| 编号 | 独立复核发现的问题 | V3.1 代码修复（`49685f8`） | 自动化回归测试验收 |
| :--- | :--- | :--- | :--- |
| **P0-01** | `simulate_limit_entry` 扫描整个 TTL 选最大 `best_prob` bar，存在成交时点前视选择 | 改为严格按时间顺序逐 bar 检查潜伏队列秩 `u_queue <= p_b`，首次满足即成交并停止扫后续 bar（全成交立即 `break`） | `test_v3_1` 实测 `exec_seed=42, demo` 在 bar 1 即成交（`fill_bar=1`，不再拖至 bar 2） |
| **P0-02** | 入场/止盈限价单成交价会劣于限价（`20.005` 按 `20.015` 成交） | 采用真实限价语义：`BUY <= submitted_limit_px`，`SELL >= submitted_limit_px`；止盈 `LONG >= entry_tp`、`SHORT <= entry_tp`；真实逆向选择通过成交后 `1b / 3b markout` 统计 | `test_v3_1` 断言买卖双边入场与止盈均严格受限价保护 |
| **P0-03** | 入场 bar 同时触及 TP 与 SL 时被 `i > entry_idx` 屏蔽，`same_bar_conflict` 误报为 0 | 显式审计 `entry_bar_intrabar_ambiguity_cnt` 与 `ohlc_conflict_policy = CONSERVATIVE_SL_FIRST_NO_TICK` 并上屏 | `test_v3_1` 断言入场 bar 跨 TP/SL 精确记录 `entry_bar_intrabar_ambiguity_cnt == 1` |
| **P1-01** | 熔断状态机内部 `max_dd_rmb` 使用评估区间 `np.mean(sig.close)` 存在测试期未来均价泄露 | 新增显式因果参数 `risk_reference_capital`（WF 由 Pre-WF 区间定标、独立调用由 `sig.open[0]` 定标，绝不使用未来收盘均值） | `test_v3_1` 将 OOS 后半段股价篡改放大 6 倍，前半段账本与熔断轨迹 100% 逐字段一致 |
| **P1-02** | 数据快照哈希仅哈希 5m 与板块表，遗漏 `daily_df`、`fallback_5m`、来源与工作区洁净度 | `_compute_data_snapshot_hash` 根哈希覆盖 `target_bars + daily_bars + sector_sync + fallback_5m` 四张完整表及 `source`；manifest 记录 `git_working_tree_clean` | `test_v3_1` 修改 `daily_df` 验证根哈希同步改变；实库在干净 Commit `49685f8` 下跑出 |
| **P1-03** | 部分成交未绑定具体 bar 的 `volume_hands`，也未建模余量在 TTL 内继续排队 | `simulate_limit_entry` 与 `evaluate_tp_limit_slice` 按当 bar 实际 `volume_hands * depth_frac * max_vol_participation_rate(15%)` 约束整手数量，未成余量继续顺延至后续 TTL bar 挂单 | `test_v3_1` 用低量能 `120` 手验证部分成交并拆片至第 2 根 bar |
| **P1-04** | 单一 `exec_seed=42` 不足以判断执行 EV 稳健性 | 新增 `run_execution_seed_sensitivity` 使用 Common Random Numbers (CRN) 对固定因果信号跑 200 种子，输出 P5/P50/P95 | `v3_1_strict_p2e2_production.json` 实出 200 种子 CRN 分布 |
| **P1-05** | `factor_ablation` 用全窗 `params0` 重新跑，未基于折叠因果参数消融 | 主 `factor_ablation` 升级为 `compute_canonical_oos_ablation`（逐折因果参数反事实消融并输出 `filtered_event_ids_sample`）；原全窗探索表单独降级标注 `exploratory_factor_ablation` | 同折验证第 5 步精确等于主 WF `157/158` 笔 |
| **P2-01** | `UNFILLED_EXPIRED` 订单仍计入 `total_delay_cost_rmb` | 未成交 `delay_cost_rmb` 强制归零，仅统计到单独的 `total_unfilled_delay_opp_rmb`；`total_delay_cost_rmb` 仅累计实际成交腿 | `test_v3_1` 验证未成单 `delay_cost_rmb == 0.0` 且 `unfilled_delay_opp_rmb > 0` |
| **P2-02** | “零佣金税费口径”易与“零交易费用”混淆 | 新增显式 `fees_mode`（`ZERO_COMM_STATUTORY_TAX` 默认零佣金+保留万5印花税/万0.1过户费 vs `IGNORE_ALL` 全免测试） | `test_v3_1` 与实库 `bad266` 全免跑对比验证 |

---

## 3. V3.1 严格干净基线实库运行清单（`Commit 49685f8`, `git_working_tree_clean = true`）

全量数据库根哈希 `data_snapshot_sha256`: **`51d9c10f7d6afb7f4b7bf0d4cccb7c57e41dd5295337a734e04fb3199bbfc069`**  
（分表哈希：`target_bars=db1b0f709a05...`, `daily_bars=6b800141f088...`, `sector_sync=905de7efbddb...`, `fallback_5m=NONE`）

| 实验名称 | Run ID | Fees 模式 | Purge / Emb | 因果母集 `universe` | 无熔断理论成交 | V3.1 理论+熔断 | 单 Seed(42) 保守限价 | **200种子 CRN 保守P50 / 宽松P50** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V3.1 Same-158 对标** | `wf_5m_20261218_102935_a4757f` | 零佣金·含法定税费 | `1d / 0d` | 847 | **158 笔 (+15,985.64)** | 132 笔 (+13,181.57) | 106 笔 (-5,464.46) | **+1,138.85 / +11,585.81** |
| **V3.1 严格生产版 (已部署 Rank 1)** | `wf_5m_20261218_103127_d43eaf` | 零佣金·含法定税费 | **`2d / 2d`** | 841 | **157 笔 (+12,427.19)** | 131 笔 (+9,623.12) | 105 笔 (-4,457.44) | **+690.76 / +11,741.92** |
| **V3.1 全免费用敏感性 (`IGNORE_ALL`)** | `wf_5m_20261218_103322_bad266` | 全免测试 (`Fees=0`) | `2d / 2d` | 841 | **157 笔 (+24,129.41)** | 131 笔 (+19,640.29) | 115 笔 (+1,134.87) | **+9,478.69 / +20,987.69** |

---

## 4. V3.1 唯一因果 OOS 反事实因子消融（P1-05，基于 F1~F7 因果同折参数）

在 `V3_1_strict_p2e2`（`wf_5m_20261218_103127_d43eaf`）同一 931 个 WF 交易日区间按折内实选参数逐级加装风控锁（对比原 V2 探索表虚假的高收益增量）：

| 消融阶段 | 笔数 | 胜率 | PF | 净盈亏 (RMB) | $C_T$ (¥/股) | **本步增量 Δ** | 本步拦截笔数（典型 `event_id` 样本） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0-T 基线 (不做T)` | 0 | 0.0% | 0.00 | ¥0.00 | 0.00000 | ¥0.00 | — |
| `1. 无过滤裸结构触发 (因果同折参数)` | 218 | 52.75% | 0.99 | -¥1,022.40 | -0.02045 | -¥1,022.40 | 0 |
| `2. + ToD量能/防飞刀过滤` | 212 | 52.36% | 0.99 | -¥1,260.19 | -0.02520 | **-¥237.79** | 19 (`evt_F1_20220207_0955_S_GAPFADE_S` 等) |
| `3. + MA60 趋势硬拦截` | 193 | 53.37% | 1.02 | +¥2,050.46 | +0.04101 | **+¥3,310.65** | 19 (`evt_F1_20220316_1010_L_EXHAUST_L` 等) |
| `4. + 等权金铜板块联动过滤` | **157** | **54.78%** | **1.13** | **+¥12,427.19** | **+0.24854** | **+¥10,376.73** | 65 (`evt_F1_20220128_1005_L_EXHAUST_L` 等) |
| `5. + 沪深300相对强弱 (唯一因果母集)` | 157 | 54.78% | 1.13 | +¥12,427.19 | +0.24854 | **¥0.00** | 0（受沙箱无网限制仅 32/1687 天有指数字段） |

> 对比标注：`exploratory_factor_ablation`（固定使用 `selection_range` 全局第 1 名 `params0`）给出的第 4 步板块净利为 `+¥29,010.83`（`+¥29,239.89` 增量），**高估了真实因果 OOS 增量近 2.8 倍**；唯一因果 OOS 下等权板块锁真实净贡献为 **`+¥10,376.73`**，但仍稳健显著为正。
