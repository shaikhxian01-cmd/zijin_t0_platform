# 紫金矿业 (601899.SH) 底仓增强 T+0 量化后端与实盘终端

## 核心架构升级 (v2.1 稳健审计版)
1. **统一信号源 (`backend/signal_engine.py`)**：实盘监控、T+0 撮合、Walk-Forward 训练三端共用同一份纯函数引擎，统一 `1m` / `5m` 物理分钟尺度缩放，彻底消除代码漂移。
   - 严格按日重置 VWAP、EMA、ATR 与连续阴线计数（彻底隔离隔夜跳空污染）。
   - 剥离 `09:30` 集合竞价异常量，采用历史同时段 **ToD 量能轮廓基线**。
   - 采用严格零前视 **等权黄金10强 + 铜业10强**（要求同日开盘基准对齐与 $\ge 50\%$ 成分股覆盖），配合居中化板块背离 $Z$ 因子与 **MA60 趋势硬拦截 (`MA60_BEAR_LOCK`)**。
   - 实时期货（沪金/沪铜/COMEX）明确标记为 **盘中情绪参考（不参与历史回测与硬拦截）**。
   - 内置 **成本安全边际锁**（零佣金模式下核算印花税+过户费+双边滑点）。
2. **A股底仓 T+0 撮合器 (`backend/t0_simulator.py`)**：
   - 严格 `t` 根发信号、`t+1` 开盘叠加滑点成交（零未来函数）。
   - 全链路统一 **`14:30` 停开新仓、`14:52` 强制平仓还原底仓**（零隔夜敞口）。
   - 实盘仅在有效连续竞价窗口、且 K 线**已闭合且未过期**时发出 `LONG_T` / `SHORT_T` 指令，其余时间严格锁定 `WAIT` 观望态。
3. **Purged Walk-Forward 训练 + 未触碰 Final Holdout 盲测 (`backend/trainer.py`)**：
   - 先在末尾保留与 Purge 隔离的 **未触碰 Final Holdout 盲测集**（大数据集 $\approx 18\%$ 尾部天数），所有参数高原筛选与 `WF Folds` 均严格发生在 Holdout 之前。
   - 部署参数选出后，仅在 Final Holdout 上执行单次盲测验证并单独展示。
   - 压力测试采用 **多日区块 Moving-Block Bootstrap** 保留连亏/波动聚集结构，并叠加 2x/3x 滑点与剔除 Top5% 暴利单检验。

## 快速启动
```bash
cd /Users/youzuyu/.gemini/antigravity/scratch/zijin_t0_platform
chmod +x run.sh
./run.sh
```
启动后浏览器访问：`http://127.0.0.1:8765`

### 开发与测试依赖
```bash
pip install -r requirements-dev.txt
python3 -m pytest -v tests/
```

### 命令行工具（可选）
```bash
# 全量回补 5m/1d 历史及金铜板块数据（含内部缺口检查）
python3 -m backend.cli backfill --months 0

# 执行 6 折 Walk-Forward + 未触碰 Final Holdout 盲测训练
python3 -m backend.cli train --timeframe 5m --days 0 --folds 6
```
