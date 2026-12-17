# 紫金矿业 (601899.SH) 底仓增强 T+0 量化后端与实盘终端

## 核心架构升级
1. **统一信号源 (`backend/signal_engine.py`)**：实盘监控、T+0 撮合、Walk-Forward 训练三端共用同一份纯函数引擎，彻底消除代码漂移。
   - 严格按日重置 VWAP、EMA、ATR 与连续阴线计数（彻底隔离隔夜跳空污染）。
   - 剥离 `09:30` 集合竞价异常量，采用历史同时段 **ToD 量能轮廓基线**。
   - 接入 **黄金10强 + 铜业10强 + 沪深300** 实时日内板块背离与急跌锁（防止板块共振暴跌时逆势接飞刀）。
   - 内置 **成本安全边际锁**：预期回归空间必须 $\ge N \times$ 真实双边税费与滑点。
2. **A股底仓 T+0 撮合器 (`backend/t0_simulator.py`)**：
   - 严格 `t` 根发信号、`t+1` 开盘叠加滑点成交（零未来函数）。
   - `14:40` 停开新仓、`14:52` 强制平仓还原底仓（零隔夜敞口）。
   - 内置硬止损（ATR 倍数）、动态回归止盈与时间止损，纯做 T 收益完全剥离底仓涨跌。
3. **Purged Walk-Forward 训练与压测 (`backend/trainer.py`)**：
   - 基于 SQLite 归档的 **半年~1年半 5m 分钟线 + 板块同步分钟线**。
   - 滚动切分 + 1 日 Purge 隔离 + 样本内 **参数高原平滑选优** + 严格未触碰 OOS 单次盲测。
   - 5,000 次交易序 Bootstrap 压测 + 2x/3x 滑点存活 + 剔除 Top5% 暴利单检验。

## 快速启动
```bash
cd /Users/youzuyu/.gemini/antigravity/scratch/zijin_t0_platform
chmod +x run.sh
./run.sh
```
启动后浏览器访问：`http://127.0.0.1:8765`

### 命令行工具（可选）
```bash
# 回补近 12 个月 5m/1d 历史及金铜板块数据
python3 -m backend.cli backfill --months 12

# 执行 4 折 Walk-Forward 训练与压测
python3 -m backend.cli train --timeframe 5m --days 180 --folds 4
```
