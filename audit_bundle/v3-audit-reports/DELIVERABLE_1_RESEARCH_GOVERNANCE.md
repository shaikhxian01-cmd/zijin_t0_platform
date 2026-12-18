# 交付物 1：研究治理与可复现性审计报告（V3.2 Re-Verified）

- **项目路径**: `/Users/youzuyu/.gemini/antigravity/scratch/zijin_t0_platform`
- **V3.2 业务代码基线**: `feat/v3.2-execution-precision` / Commit **`1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f`** (`1e0e5a9`，**`git_working_tree_clean = true`**，`reproducible_official_run = true`)
- **V3.1 已归档基准标签**: `v3.1-audit-b94a448`（对应分支 `audit/v3.1-reproducible`，基线 `49685f8`）
- **V2 不可变冻结标签**: `v2-pre-execution-rebuild-8815ac7`（Commit `8815ac7dcc85d8cffe30b9f319e0861299b05de6`）
- **V1 稳定主干**: `main`（Commit `8ec05316617745b24de17cc3160c38eba41af5ef`，未改写）
- **核心优化目标**: $\max E[C_T^{\text{实际成交}}]$（统一底仓分母 `base_shares = 50,000` 股）
- **研究费用主表口径**：按原始“免除交易佣金”需求，以 **`ZERO_COMM_STATUTORY_TAX`**（零佣金 · 保留国家印花税 `5 bps` 与过户费 `0.1 bps`）为主表；另严格独立单列 **`IGNORE_ALL`**（全免零费用纯策略研究基准）对照表，两者绝不混用。

---

## 1. V3.1 独立审计问题（V3.2 P0 → P2）闭环修复清单

在延续 V3.1（`49685f8`）已修复项（时间顺序首触、入场/止盈限价语义、入场 K 线歧义审计 `entry_bar_intrabar_ambiguity_cnt`、因果风险资本、四表全量数据哈希与同折因果消融）的基础上，V3.2（`1e0e5a9`）进一步闭环解决了 V3.1 独立审查发现的全部执行精度与统计口径缺陷：

| 优先级 | 独立审计指出的问题 | V3.2 代码修复（`1e0e5a9`） | 验证结果 |
| :--- | :--- | :--- | :--- |
| **P0** | A 股限价单 `submit_delay_ticks=0.5` 与浮点 TP/SL 未按 `0.01` 元最小变动单位对齐（出现 `20.005` 半档价） | 新增 `quantize_order_price(price, side, tick_size, mode)`（买限向下 `floor`、卖限向上 `ceil`，不突破风险边界；不利滑点反向取整）；将 `submit_delay_ticks=0.5` 建模为首根 `arrival_drift` 扣减 `overshoot`，而非生成半档限价；实盘阶梯与决策卡同步对齐 | `test_v3_2` 遍历 `20.00/20.01`、多种 TP% 与 `0/0.5/1.0t` 延迟全部合法；`1,687` 天全库账本 `non_tick_prices_count == 0` |
| **P0** | `_bar_volume_lot_cap()` 在 `bar_vol_hands <= 0` 时反回全量，允许零量/缺量成交 | 零量、`<= 0`、`None` 或 `NaN/inf` 一律返回 `0` 股并记录 `miss_reason="VOLUME_UNAVAILABLE"`（入口与 TP 切片统一拦截）；确认冻结库含 `5` 根 `0` 量 `5m` K 线 | `test_v3_2` 验证 0 / 负 / None / NaN 量能严格返回 `0` 股 |
| **P1** | `fill_prob_est` / `p_fill_pct` 混用未来 TTL 最大 `max_prob_seen`，属事后路径分数 | 彻底拆分：下单前因果 `p_fill_forecast_at_submit`（仅依赖信号触发 bar 特征）vs 事后诊断 `expost_path_fill_score`（TTL 扫描）vs 模型模拟成交率 `simulated_fill_rate_pct (NO L2)`；并补充扩展窗口 OOS Brier 校准检验 | `test_v3_2` 篡改未来 TTL 行情验证 `p_fill_forecast_at_submit` 逐比特不变 |
| **P1** | 部分成交后续切片更新均价，但 `entry_tp` / `entry_stop` 仍停留在首笔成交价 | 按选定的 **方案 A（整单加权均价统一风控模型）**，每次剩余切片到达更新均价后即时 Cancel/Replace 重算并 tick 对齐 `entry_tp` / `entry_stop`，同时逐切片扣减 `sellable_base` | `test_v3_2` 验证多切片降均价后触发新 TP、`cancel_replace_cnt == 1`；全库录得 `41` 次撤改 |
| **P1** | 1b/3b Markout 未按各 fill slice 成交 bar 计算且尾部被 `min(end_i-1)` 截断 | 新增 `_compute_slice_markouts` 按每片 `(fill_bar, shares, fill_px)` 独立核算 `+1`/`+3` bar Markout，跨日界严格不截断并显式输出 `valid_shares` 与 `censored_shares` | `test_v3_2` 手算核对多切片 Markout 与收盘截断股数精确一致 |
| **P2** | CRN 种子盈利占比措辞易与实盘胜率混淆，且顶栏因果漏斗混用理论与现实尝试数 | 后端新增 `crn_profitable_seed_pct` 与 `FIXED_PATH_QUEUE_SENSITIVITY_NOT_LIVE_WIN_PROB`；前端及报告明确展示「因果信号池 `841` → 理论 `157`（熔断 `126`）｜ 现实尝试 `229` → `197` 许可 → `120` 成（含 `51` 部分成）」双漏斗；明确固定 40 位 SHA（`cwd=repo_root`）与不可变审计 tag | `1e0e5a9` 全量 27 项 `pytest` + V8 前端 JS 无报错；跨目录运行 `git_working_tree_clean == true` |

---

## 2. V3.2 严格干净基线实库运行清单（`Commit 1e0e5a9ce239d08665670bb9f81c36f9d37bbf6f`）

全量数据库根哈希 `data_snapshot_sha256`: **`51d9c10f7d6afb7f4b7bf0d4cccb7c57e41dd5295337a734e04fb3199bbfc069`**  
（分表：`target_bars=db1b0f709a05...`、`daily_bars=6b800141f088...`、`sector_sync=905de7efbddb...`、`fallback_5m=NONE`；`non_tick_prices_count = 0`）

| 实验名称 | Run ID | Fees 模式 | Purge / Emb | 因果信号池 `universe` | 无熔断理论成交 | 理论 + CB | 单 Seed(42) 保守限价 | **200种子 CRN 保守 P50 / 宽松 P50** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V3.2 Same-158 对标** | `wf_5m_20261218_121450_c58567` | 零佣金·含法定税费 | `1d / 0d` | 847 | **158 笔 (+¥9,546.57)** | 127 笔 (+¥15,626.48) | 121 笔 (-¥3,698.47) | **-¥1,955.94 / +¥9,611.94** |
| **V3.2 主生产版 (已部署 Rank 1)** | `wf_5m_20261218_121647_df7fa3` | **零佣金·含法定税费** | **`2d / 2d`** | **841** | **157 笔 (+¥9,298.98)** | **126 笔 (+¥15,378.89)** | **120 笔 (-¥5,063.31)** | **-¥2,060.70 / +¥11,387.91** |
| **V3.2 零费用对照 (`IGNORE_ALL`)** | `wf_5m_20261218_121846_020e2f` | 全免研究对照 (`Fees=0`) | `2d / 2d` | 849 *(理论158)* | **158 笔 (+¥21,900.00)** | **127 笔 (+¥26,000.00)** | **121 笔 (+¥4,831.00)** | **+¥6,210.50 / +¥19,881.00** |

> 注：在 V3.2 合规 tick 对齐后，理论成交价受 A 股 1 分钱整数档截断约束，生产主表 `p2e2` 理论净利从 V3.1 `+¥12,427.19` 降至 **`+¥9,298.98`**（税费 `¥11,701.03`）；全免口径下受部分边缘单边价差跨过 `1.2*rt_rate` 门槛影响，信号尝试数由 841 微增至 849、理论 158 笔净利 **`+¥21,900.00`**。

---

## 3. V3.2 唯一因果 OOS 反事实因子消融（`V3_2_strict_p2e2`, `ZERO_COMM_STATUTORY_TAX`）

基于 `wf_5m_20261218_121647_df7fa3` 在 F1~F7 共 `931` 个交易日逐折实选因果参数下运行反事实增量归因：

| 消融阶段 | 笔数 | 胜率 | PF | 净盈亏 (RMB) | $C_T$ (¥/股) | **本步增量 Δ** | 本步拦截笔数与样本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0-T 基线 (不做T)` | 0 | 0.00% | 0.00 | ¥0.00 | 0.00000 | ¥0.00 | — |
| `1. 无过滤裸结构触发 (因果同折参数)` | 218 | 51.83% | 0.94 | -¥9,238.39 | -0.18477 | -¥9,238.39 | 0 |
| `2. + ToD量能/防飞刀过滤` | 212 | 51.89% | 0.94 | -¥8,486.67 | -0.16973 | **+¥751.72** | 19 (`evt_F1_20220207_0955_S_GAPFADE_S` 等) |
| `3. + MA60 趋势硬拦截` | 193 | 52.33% | 0.97 | -¥3,929.42 | -0.07859 | **+¥4,557.25** | 19 (`evt_F1_20220316_1010_L_EXHAUST_L` 等) |
| `4. + 等权金铜板块联动过滤` | **157** | **54.14%** | **1.10** | **+¥9,298.98** | **+0.18598** | **+¥13,228.40** | 65 (`evt_F1_20220128_1005_L_EXHAUST_L` 等) |
| `5. + 沪深300相对强弱 (唯一因果母集)` | 157 | 54.14% | 1.10 | +¥9,298.98 | +0.18598 | **¥0.00** | 0（受无网环境约束仅 32/1687 天有指数数据） |

在严格的合规 tick 定价与零佣金含印花税口径下，**ToD 防飞刀（`+¥751.72`）、MA60 趋势硬锁（`+¥4,557.25`）、等权金铜板块协同过滤（`+¥13,228.40`）三层结构风控均保持稳健正向增量**，将无过滤亏损 `-¥9,238.39` 扭转为 `+¥9,298.98`。

---

## 4. V3.2.1 审计收口补丁说明（零参数改动 · 零撮合逻辑改动）

严格遵循独立复核建议“下一阶段不与调参或撮合改写混杂”，V3.2.1 保持 V3.2（`1e0e5a9`）全部回测参数、撮合规则与三份 JSON 结果 **100% 不变**，仅完成以下三项 P1 外围工程与审计边界闭环（见明细文件 `v3_2_1_tick_audit_boundary.json`）：

1. **Tick 审计边界明确拆分 (`audit_tick_compliance`)**：
   - `non_tick_order_slice_prices_count` 严格定义并校验：**委托申报价 (`submitted_limit_px`)、单片成交执行价 (`fill_slices[*][2]`)、平仓价 (`exit_price`) 以及实盘梯队/风控报价（含新增强制对齐的 `breakeven_tick_price`）**。
   - 在 `v3_2_same158_benchmark.json`（437 项）、`v3_2_strict_p2e2_production.json`（431 项）及 `v3_2_strict_p2e2_ignore_all_fees.json`（433 项）全量校验中，`non_tick_order_slice_prices_count` 全部为 **`0`**；多切片持仓的加权平均会计成本 `entry_price`（例如 `(9600*8.73 + 400*8.71)/10000 = 8.7292`）单列归类于 `accounting_vwap_non_tick_rows`，绝不混入委托合规违例。
2. **实盘保本参考价标识与合法整档补充**：`backend/app.py` 保留 3 位小数理论参考保本价并显式标记 `breakeven_is_theoretical_ref = true`，同时新增经 `quantize_order_price` 对齐的合规 `breakeven_tick_price`；前端 `frontend/js/app.js` 明确展示为 `参考保本¥xx.xxx(档¥xx.xx)`，彻底消除误抄申报风险。
3. **实盘委托回执校准表 (`live_exec_receipts`)**：在 SQLite 与 FastAPI 新增 `/api/receipts` 接口与 UI 录入栏，允许登记实盘 **已成 (`FILLED`)、部分成 (`PARTIAL_FILL`) 与撤单未成 (`UNFILLED_CANCELLED`)** 委托（且接口硬校验 `submitted_limit_px` 为 `0.01` 整数倍），自动对比提交当时模型 `p_fill_forecast_pct`；零真实回执时严格保持 `empirical_live_fill_rate_pct = null`。

---

## 5. V3.2.2 审计核验器与回执状态机收口补丁（零策略/撮合改动）

针对 V3.2.1 独立复核指出的审计辅助层两项 P1 与一项 P2 缺口，V3.2.2 严格保持策略参数与回测撮合物理 **100% 不变**，仅完成以下三项修复（详见 `v3_2_2_tick_audit_boundary.json`）：

1. **`audit_tick_compliance()` 实算 `fill_slices` VWAP 与显式边界** (`backend/execution_sim.py`)：
   - 直接从 `realistic_event_ledger[*].fill_slices` 逐事件核算加权平均成交成本 `sum(sh_i * px_i) / sum(sh_i)`，解决 V3.2.1 `accounting_vwap_non_tick_rows` 漏检为 `0` 的问题；实核 `v3_2_strict_p2e2_production.json` 全账本含阴影 `152` 笔已成中 `50` 笔多切片 / **`20` 笔非 Tick 4 位小数会计成本**，CB 许可 `120` 笔已成中 **`41` 笔多切片 / `18` 笔非 Tick 加权成本**，同时委托及单笔切片合法价检查 **`431` 项全部通过 (`0` 违例)**。
   - 新增实时 `action_ladder`（`24` 项）与 `execution_card`（`5` 项）合法整档核验与 `"参考保本"` 非委托标识校验，并输出 `coverage_breakdown` 与 `uncovered_fields`（明确标注归档 JSON 的 `realistic_event_ledger` 未持久化 `exit_price`，原始模拟器 `trades` 输出时覆盖）。
   - 非字典入参显式抛出 `TypeError`，避免 `AttributeError`。
2. **`AUDIT_REPRODUCE.md` 第四步按原样可执行修正**：修复 `audit_tick_compliance(rep)` 完整报告传参（同时采用无 `httpx2` 依赖的纯 ASGI 校验 `_asgi_request(create_app(), ...)`），现场实跑全部步骤零报错通过。
3. **`/api/receipts` 与 `QuantStorage.add_exec_receipt()` 状态-成交数量一致性校验**：抽取出共享校验器 `validate_exec_receipt_consistency()`，硬约束 `FILLED` 必须 `filled_shares == ordered_shares`、`PARTIAL_FILL` 必须 `0 < filled_shares < ordered_shares`、`UNFILLED_CANCELLED` 必须 `filled_shares == 0` 且 `avg_fill_px is None`；同步更新前端回执录入表单联动与校验提示（`frontend/js/ledger.js`、`frontend/index.html`）。
