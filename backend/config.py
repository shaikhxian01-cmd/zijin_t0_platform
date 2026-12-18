"""Configuration, stock universe, trading session constants, and strategy defaults."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "zijin_t0.db"
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@dataclass(frozen=True)
class AssetMeta:
    """Metadata for a stock or index tracked by the platform."""

    code: str
    secid: str
    bs_code: str
    sina_symbol: str
    name: str
    group: str  # 'TARGET' | 'BENCHMARK' | 'GOLD' | 'COPPER'
    default_mcap: float  # Billion CNY (亿) fallback weighting


TARGET_ASSET = AssetMeta(
    code="601899",
    secid="1.601899",
    bs_code="sh.601899",
    sina_symbol="sh601899",
    name="紫金矿业",
    group="TARGET",
    default_mcap=7416.9,
)

HS300_ASSET = AssetMeta(
    code="000300",
    secid="1.000300",
    bs_code="sh.000300",
    sina_symbol="sh000300",
    name="沪深300",
    group="BENCHMARK",
    default_mcap=0.0,
)

# Multi-year CSI 300 ETF proxies (used strictly for intraday % return alignment when index 5m history is absent)
HS300_PROXY_510300 = AssetMeta(
    code="510300",
    secid="1.510300",
    bs_code="sh.510300",
    sina_symbol="sh510300",
    name="沪深300ETF(510300)",
    group="BENCHMARK_PROXY",
    default_mcap=0.0,
)
HS300_PROXY_159919 = AssetMeta(
    code="159919",
    secid="0.159919",
    bs_code="sz.159919",
    sina_symbol="sz159919",
    name="沪深300ETF(159919)",
    group="BENCHMARK_PROXY",
    default_mcap=0.0,
)
HS300_PROXY_ASSETS: List[AssetMeta] = [HS300_PROXY_510300, HS300_PROXY_159919]

# Permanently unblinded validation slice from prior development rounds (MUST NEVER be used for tuning/thresholding)
UNBLINDED_HOLDOUT_START = "2025-12-04"
UNBLINDED_HOLDOUT_END = "2026-12-17"
UNBLINDED_HOLDOUT_DAYS = 252

GOLD_10: List[AssetMeta] = [
    AssetMeta("600547", "1.600547", "sh.600547", "sh600547", "山东黄金", "GOLD", 1235.7),
    AssetMeta("600988", "1.600988", "sh.600988", "sh600988", "赤峰黄金", "GOLD", 936.6),
    AssetMeta("600489", "1.600489", "sh.600489", "sh600489", "中金黄金", "GOLD", 915.2),
    AssetMeta("000975", "0.000975", "sz.000975", "sz000975", "山金国际", "GOLD", 719.5),
    AssetMeta("002155", "0.002155", "sz.002155", "sz002155", "湖南黄金", "GOLD", 279.7),
    AssetMeta("601069", "1.601069", "sh.601069", "sh601069", "西部黄金", "GOLD", 211.8),
    AssetMeta("002237", "0.002237", "sz.002237", "sz002237", "恒邦股份", "GOLD", 151.4),
    AssetMeta("000506", "0.000506", "sz.000506", "sz000506", "招金黄金", "GOLD", 132.6),
    AssetMeta("600531", "1.600531", "sh.600531", "sh600531", "豫光金铅", "GOLD", 110.6),
    AssetMeta("601020", "1.601020", "sh.601020", "sh601020", "华钰矿业", "GOLD", 99.3),
]

COPPER_10: List[AssetMeta] = [
    AssetMeta("603993", "1.603993", "sh.603993", "sh603993", "洛阳钼业", "COPPER", 3010.9),
    AssetMeta("600362", "1.600362", "sh.600362", "sh600362", "江西铜业", "COPPER", 981.1),
    AssetMeta("000408", "0.000408", "sz.000408", "sz000408", "藏格矿业", "COPPER", 974.6),
    AssetMeta("601168", "1.601168", "sh.601168", "sh601168", "西部矿业", "COPPER", 612.0),
    AssetMeta("000630", "0.000630", "sz.000630", "sz000630", "铜陵有色", "COPPER", 596.7),
    AssetMeta("601212", "1.601212", "sh.601212", "sh601212", "白银有色", "COPPER", 332.5),
    AssetMeta("000878", "0.000878", "sz.000878", "sz000878", "云南铜业", "COPPER", 309.2),
    AssetMeta("603979", "1.603979", "sh.603979", "sh603979", "金诚信", "COPPER", 308.4),
    AssetMeta("600711", "1.600711", "sh.600711", "sh600711", "盛屯矿业", "COPPER", 246.3),
    AssetMeta("601609", "1.601609", "sh.601609", "sh601609", "金田股份", "COPPER", 162.7),
]

# Core high-weight sector leaders for fast intraday sector pulse (captures >80% cap of Gold10/Copper10)
CORE_SECTOR_LEADERS: List[AssetMeta] = GOLD_10[:5] + COPPER_10[:5]

# Macro cross-market reference ETFs (fetched in quotes only, excluded from Gold10/Copper10 weights)
MACRO_ETFS: List[AssetMeta] = [
    AssetMeta("512400", "1.512400", "sh.512400", "sh512400", "有色ETF", "ETF", 50.0),
    AssetMeta("518880", "1.518880", "sh.518880", "sh518880", "黄金ETF", "ETF", 200.0),
]

ALL_ASSETS: List[AssetMeta] = [TARGET_ASSET, HS300_ASSET, *GOLD_10, *COPPER_10]
QUOTE_ASSETS: List[AssetMeta] = [*ALL_ASSETS, *MACRO_ETFS]
ASSET_BY_SECID: Dict[str, AssetMeta] = {a.secid: a for a in ALL_ASSETS}
ASSET_BY_CODE: Dict[str, AssetMeta] = {a.code: a for a in ALL_ASSETS}


@dataclass
class T0StrategyParams:
    """Unified T+0 strategy and risk parameters shared by live signal engine & simulator."""

    timeframe: str = "5m"  # '1m' | '5m'
    win_bars: int = 12  # Local EMA/std window within same day (bars)
    vwap_weight: float = 0.70  # Anchor = w * VWAP + (1 - w) * local_EMA
    z_thresh: float = 1.65  # Composite Z-score entry threshold (for flat-regime MR)
    k_band: float = 1.60  # Bollinger/ATR band visual & reference multiplier
    vol_break: float = 1.85  # ToD volume ratio threshold for falling-knife / breakout block
    consec_bear_limit: int = 3  # Consecutive bearish bars with elevated vol -> knife block
    min_edge_mult: float = 2.40  # Expected reversion to anchor >= mult * round-trip cost
    sector_weight: float = 0.35  # Weight of Gold/Copper divergence in Z-score
    sector_crash_pct: float = 0.45  # Sector 5-bar drop (%) -> hard lock Positive-T BUY
    gold_weight: float = 0.45  # Sector index blend: gold_weight * Gold10 + (1 - gw) * Copper10
    stop_atr_mult: float = 1.80  # Fallback ATR stop multiplier
    tp_reversion_ratio: float = 0.85  # Fallback reversion TP ratio
    max_hold_bars: int = 24  # Time stop-loss in bars for MR setups
    cooldown_bars: int = 3  # Cooldown bars between closed trade and next entry
    regime_tilt: float = 0.20  # Daily trend asymmetric threshold tilt (0..0.5)
    observe_end_hhmm: str = "09:40"  # Skip opening auction noise before this time
    no_new_entry_hhmm: str = "14:30"  # Stop opening new T trades after this time
    flatten_hhmm: str = "14:52"  # Mandatory EOD flatten time (zero overnight exposure)

    # Structural high-expectancy T+0 parameters (calibrated on Pre-Holdout event study)
    exhaust_drop_3d_pct: float = 2.5  # Prior 3-day drop >= X% -> intraday dip+hook LONG_T
    surge_up_1d_pct: float = 2.5  # Prior 1-day surge >= X% -> morning spike rejection SHORT_T
    gap_fade_pct: float = 1.3  # Opening gap >= X% failing below VWAP -> SHORT_T
    tp_long_pct: float = 1.3  # Target take-profit (%) for structural LONG_T (EXHAUST_L)
    tp_surge_pct: float = 0.9  # Target take-profit (%) for SURGE_S (aligned with MFE_med ~1.0%)
    tp_short_pct: float = 1.2  # Target take-profit (%) for GAPFADE_S (aligned with MFE_med ~1.0%)
    sl_long_pct: float = 1.6  # Asymmetric hard stop-loss (%) for LONG_T
    sl_pct: float = 1.8  # Asymmetric hard stop-loss (%) for SHORT_T
    max_hold_short_bars: int = 48  # Time stop for SHORT_T (48 * 5m = full day 4h)
    use_hs300_rs_filter: bool = True  # Require Zijin >= HS300 on EXHAUST_L (eliminates weak knife-catch)
    use_gap_sector_filter: bool = True  # Require Zijin >= sector OR non-strong T-1 bull on GAPFADE_S
    ma60_lock_enabled: bool = True  # MA60 bear shield hard lock on LONG_T
    prob_gate_min: float = 0.0  # Legacy probability floor (advisory when <= 0)
    ev_gate_enabled: bool = False  # Enable nested-OOS multi-outcome EV gate (EV >= ev_min_rmb)
    ev_min_rmb: float = 0.0  # Minimum expected net RMB per trade when ev_gate_enabled=True
    circuit_breaker_enabled: bool = True  # Independent LONG_T vs SHORT_T drawdown & streak circuit breaker
    long_circuit_max_consec_losses: int = 3  # Pause LONG_T into shadow tracking after N consecutive losses
    long_circuit_max_dd_pct: float = 4.0  # Pause LONG_T into shadow tracking if direction trailing DD >= X%
    short_circuit_max_consec_losses: int = 4  # Pause SHORT_T into shadow tracking after N consecutive losses
    short_circuit_max_dd_pct: float = 4.0  # Pause SHORT_T into shadow tracking if direction trailing DD >= X%
    circuit_min_shadow_trades: int = 3  # Hysteresis: minimum closed shadow signals before recovery check
    circuit_recovery_shadow_wins: int = 2  # Shadow wins required in recovery window to resume ACTIVE
    circuit_recovery_require_pos_pnl: bool = True  # Require cumulative shadow recovery window PnL > 0
    purge_days: int = 2  # Causal label-overlap purge gap between train and test folds
    embargo_days: int = 2  # Causal feature/position embargo buffer after purge
    enable_flat_mr: bool = False  # Enable intraday VWAP band reversion only in flat regimes
    mr_flat_slope_max: float = 0.08  # Max |VWAP 6-bar slope %| allowed for flat-day MR
    long_t_mode: str = "legacy_exhaust"  # 'paused_shadow' | 'legacy_exhaust' | 'v3_3_reversal'
    long_rev_higher_low: bool = True  # Require causal intraday higher-low / rebound structure in v3_3_reversal
    long_rev_vwap_reclaim: bool = True  # Require VWAP reclaim & hold without immediate loss in v3_3_reversal
    long_rev_rs_turn: bool = True  # Require improving relative strength vs sector/HS300 in v3_3_reversal
    long_rev_vol_exhaust: bool = True  # Require declining selling volume / stabilized bounce volume in v3_3_reversal
    gapfade_mode: str = "legacy"  # 'legacy' (A) | 'failed_bounce' (B) | 'orderflow_proxy' (C)
    long_exit_early_fail_bars: int = 0  # Optional causal early exit check after N bars if losing & < VWAP (0=off)
    short_exit_early_fail_bars: int = 0  # Optional causal early exit check after N bars if losing & > VWAP (0=off)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "T0StrategyParams":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


PARAMETER_ROLES: Dict[str, Dict[str, Any]] = {
    "TRIGGER": {
        "label": "实际交易触发与退出",
        "fields": [
            "exhaust_drop_3d_pct", "surge_up_1d_pct", "gap_fade_pct",
            "tp_long_pct", "tp_surge_pct", "tp_short_pct", "sl_long_pct", "sl_pct", "max_hold_short_bars",
            "long_t_mode", "long_rev_higher_low", "long_rev_vwap_reclaim", "long_rev_rs_turn", "long_rev_vol_exhaust",
            "gapfade_mode", "long_exit_early_fail_bars", "short_exit_early_fail_bars",
        ],
    },
    "FILTER": {
        "label": "风控与相对强弱拦截",
        "fields": [
            "use_hs300_rs_filter", "use_gap_sector_filter", "ma60_lock_enabled",
            "vol_break", "consec_bear_limit", "sector_crash_pct", "prob_gate_min",
            "ev_gate_enabled", "ev_min_rmb", "circuit_breaker_enabled",
            "long_circuit_max_consec_losses", "long_circuit_max_dd_pct",
            "short_circuit_max_consec_losses", "short_circuit_max_dd_pct",
            "circuit_min_shadow_trades", "circuit_recovery_shadow_wins", "circuit_recovery_require_pos_pnl",
            "purge_days", "embargo_days",
            "observe_end_hhmm", "no_new_entry_hhmm", "flatten_hhmm",
        ],
    },
    "DIAGNOSTIC_ONLY_WHEN_MR_OFF": {
        "label": "仅平盘MR启用时决策（默认MR关闭时仅作展示诊断）",
        "fields": [
            "win_bars", "vwap_weight", "z_thresh", "k_band", "min_edge_mult",
            "sector_weight", "regime_tilt", "stop_atr_mult", "tp_reversion_ratio",
            "max_hold_bars", "mr_flat_slope_max", "enable_flat_mr",
        ],
    },
}


@dataclass
class AccountCostConfig:
    """User base holding, T+0 sleeve sizing, and realistic A-share friction costs (zero broker commission)."""

    base_shares: int = 50000  # Ample base shares held in account (e.g., 50,000 shares)
    base_cost_price: float = 20.0  # User reference initial cost per share for T+0 dilution tracking
    t_shares_per_trade: int = 10000  # Shares per T+0 leg (must be multiple of 100 and <= base_shares)
    commission_bps: float = 0.0  # Broker commission excluded per user requirement
    min_commission_rmb: float = 0.0  # Minimum ticket commission excluded
    stamp_duty_bps: float = 5.0  # Stamp duty on SELL side only (万5)
    transfer_fee_bps: float = 0.1  # Transfer fee per side (万0.1)
    slippage_ticks: float = 1.0  # Conservative slippage ticks per side (supports 1.0 / 1.5 / 2.0)
    tick_size: float = 0.01  # A-share tick size
    limit_miss_tol: float = 0.0  # Deterministic stress: TP limit fill fails if bar peak/low does not clear TP by > tol (CNY)
    fees_mode: str = "ZERO_COMM_STATUTORY_TAX"  # 'ZERO_COMM_STATUTORY_TAX' (zero broker commission, keeps stamp+transfer) | 'IGNORE_ALL'
    exec_mode: str = "deterministic"  # 'deterministic' (100% fill theory baseline) | 'realistic' (queue/partial/delay/markout)
    submit_delay_ticks: float = 0.5  # Signal-to-order reaction drift setting limit ceiling (ticks against side)
    entry_ttl_bars: int = 2  # Entry limit order timeout horizon before cancel (bars)
    queue_base_fill: float = 0.58  # Conservative baseline queue fill prob when limit price touches (no L2)
    queue_overshoot_scale: float = 0.35  # Fill prob sensitivity to penetration depth / ATR
    partial_fill_min_ratio: float = 0.40  # Minimum partial fill fraction (rounded down to 100-share board lots)
    max_vol_participation_rate: float = 0.15  # Max fraction of bar volume touching limit allowed per fill bar
    adverse_selection_ticks: float = 0.5  # Retained sensitivity parameter; markout tracked directly post-fill under true limit semantics
    tp_repeg_timeout_bars: int = 2  # Remaining unfilled TP wait bars before cancel & re-peg
    repeg_penalty_ticks: float = 1.0  # Extra slippage ticks when canceling & re-pegging unfilled TP remainder
    exec_seed: int = 42  # Deterministic baseline seed for conservative queue-fill modeling

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccountCostConfig":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def validate_config(strategy: T0StrategyParams, account: AccountCostConfig) -> List[str]:
    """Validate parameter bounds and A-share trading-window ordering; returns error list (empty = valid)."""
    errs: List[str] = []
    if strategy.timeframe not in ("1m", "5m"):
        errs.append("timeframe 仅支持 '1m' 或 '5m'")
    if not (4 <= int(strategy.win_bars) <= 120):
        errs.append("win_bars 需在 4..120 之间")
    if not (0.0 <= float(strategy.vwap_weight) <= 1.0):
        errs.append("vwap_weight 需在 0..1 之间")
    if not (0.1 <= float(strategy.z_thresh) <= 5.0):
        errs.append("z_thresh 需在 0.1..5.0 之间")
    if not (0.2 <= float(strategy.k_band) <= 5.0):
        errs.append("k_band 需在 0.2..5.0 之间")
    if not (1.0 <= float(strategy.vol_break) <= 10.0):
        errs.append("vol_break 需在 1.0..10.0 之间")
    if not (1 <= int(strategy.consec_bear_limit) <= 10):
        errs.append("consec_bear_limit 需在 1..10 之间")
    if not (0.5 <= float(strategy.min_edge_mult) <= 10.0):
        errs.append("min_edge_mult 需在 0.5..10.0 之间")
    if not (0.0 <= float(strategy.sector_weight) <= 1.0):
        errs.append("sector_weight 需在 0..1 之间")
    if not (0.0 <= float(strategy.gold_weight) <= 1.0):
        errs.append("gold_weight 需在 0..1 之间")
    if not (0.0 <= float(strategy.sector_crash_pct) <= 5.0):
        errs.append("sector_crash_pct 需在 0..5.0 之间")
    if not (0.0 <= float(strategy.regime_tilt) <= 0.6):
        errs.append("regime_tilt 需在 0..0.6 之间")
    if not (0.2 <= float(strategy.exhaust_drop_3d_pct) <= 15.0):
        errs.append("exhaust_drop_3d_pct 需在 0.2..15.0 之间")
    if not (0.2 <= float(strategy.surge_up_1d_pct) <= 15.0):
        errs.append("surge_up_1d_pct 需在 0.2..15.0 之间")
    if not (0.1 <= float(strategy.gap_fade_pct) <= 10.0):
        errs.append("gap_fade_pct 需在 0.1..10.0 之间")
    if not (0.2 <= float(strategy.tp_long_pct) <= 10.0):
        errs.append("tp_long_pct 需在 0.2..10.0 之间")
    if not (0.2 <= float(strategy.tp_surge_pct) <= 10.0):
        errs.append("tp_surge_pct 需在 0.2..10.0 之间")
    if not (0.2 <= float(strategy.tp_short_pct) <= 10.0):
        errs.append("tp_short_pct 需在 0.2..10.0 之间")
    if not (0.2 <= float(strategy.sl_long_pct) <= 10.0):
        errs.append("sl_long_pct 需在 0.2..10.0 之间")
    if not (0.2 <= float(strategy.sl_pct) <= 10.0):
        errs.append("sl_pct 需在 0.2..10.0 之间")
    if not (0.0 <= float(strategy.prob_gate_min) <= 0.90):
        errs.append("prob_gate_min 需在 0..0.90 之间")
    if not (-50000.0 <= float(strategy.ev_min_rmb) <= 50000.0):
        errs.append("ev_min_rmb 需在 -50000..50000 之间")
    if not (0 <= int(strategy.long_circuit_max_consec_losses) <= 20):
        errs.append("long_circuit_max_consec_losses 需在 0..20 之间")
    if not (0.0 <= float(strategy.long_circuit_max_dd_pct) <= 30.0):
        errs.append("long_circuit_max_dd_pct 需在 0..30 之间")
    if not (0 <= int(strategy.short_circuit_max_consec_losses) <= 20):
        errs.append("short_circuit_max_consec_losses 需在 0..20 之间")
    if not (0.0 <= float(strategy.short_circuit_max_dd_pct) <= 30.0):
        errs.append("short_circuit_max_dd_pct 需在 0..30 之间")
    if not (1 <= int(strategy.circuit_recovery_shadow_wins) <= 10):
        errs.append("circuit_recovery_shadow_wins 需在 1..10 之间")
    if not (1 <= int(strategy.circuit_min_shadow_trades) <= 20):
        errs.append("circuit_min_shadow_trades 需在 1..20 之间")
    if not (0 <= int(strategy.purge_days) <= 20):
        errs.append("purge_days 需在 0..20 之间")
    if not (0 <= int(strategy.embargo_days) <= 20):
        errs.append("embargo_days 需在 0..20 之间")
    if not (1 <= int(strategy.cooldown_bars) <= 100):
        errs.append("cooldown_bars 需在 1..100 之间")
    if not (1 <= int(strategy.max_hold_bars) <= 240):
        errs.append("max_hold_bars 需在 1..240 之间")
    if not (1 <= int(strategy.max_hold_short_bars) <= 360):
        errs.append("max_hold_short_bars 需在 1..360 之间")
    if str(strategy.long_t_mode) not in ("paused_shadow", "legacy_exhaust", "v3_3_reversal"):
        errs.append("long_t_mode 仅支持 'paused_shadow' | 'legacy_exhaust' | 'v3_3_reversal'")
    if str(strategy.gapfade_mode) not in ("legacy", "failed_bounce", "orderflow_proxy"):
        errs.append("gapfade_mode 仅支持 'legacy' | 'failed_bounce' | 'orderflow_proxy'")
    if not (0 <= int(strategy.long_exit_early_fail_bars) <= 48):
        errs.append("long_exit_early_fail_bars 需在 0..48 之间")
    if not (0 <= int(strategy.short_exit_early_fail_bars) <= 48):
        errs.append("short_exit_early_fail_bars 需在 0..48 之间")

    for name, val in (
        ("observe_end_hhmm", strategy.observe_end_hhmm),
        ("no_new_entry_hhmm", strategy.no_new_entry_hhmm),
        ("flatten_hhmm", strategy.flatten_hhmm),
    ):
        if not _HHMM_RE.match(str(val or "")):
            errs.append(f"{name} 格式须为 HH:MM")
        elif not ("09:30" <= str(val) <= "15:00"):
            errs.append(f"{name} 需在 09:30..15:00 交易时段内")

    if len([v for v in (strategy.observe_end_hhmm, strategy.no_new_entry_hhmm, strategy.flatten_hhmm) if _HHMM_RE.match(str(v or ""))]) == 3:
        if not (strategy.observe_end_hhmm < strategy.no_new_entry_hhmm < strategy.flatten_hhmm <= "15:00"):
            errs.append("时间窗顺序须满足 observe_end_hhmm < no_new_entry_hhmm < flatten_hhmm <= 15:00")

    if int(account.base_shares) < 100 or int(account.base_shares) % 100 != 0:
        errs.append("base_shares 须为 >= 100 的 100 股整数倍")
    if int(account.t_shares_per_trade) < 100 or int(account.t_shares_per_trade) % 100 != 0:
        errs.append("t_shares_per_trade 须为 >= 100 的 100 股整数倍")
    if int(account.t_shares_per_trade) > int(account.base_shares):
        errs.append("t_shares_per_trade 不能超过底仓 base_shares")
    if float(account.base_cost_price) <= 0.0:
        errs.append("base_cost_price 须大于 0")
    if not (0.0 <= float(account.commission_bps) <= 50.0):
        errs.append("commission_bps 需在 0..50 之间")
    if not (0.0 <= float(account.min_commission_rmb) <= 50.0):
        errs.append("min_commission_rmb 需在 0..50 之间")
    if not (0.0 <= float(account.stamp_duty_bps) <= 50.0):
        errs.append("stamp_duty_bps 需在 0..50 之间")
    if not (0.0 <= float(account.transfer_fee_bps) <= 20.0):
        errs.append("transfer_fee_bps 需在 0..20 之间")
    if not (0.0 <= float(account.slippage_ticks) <= 20.0):
        errs.append("slippage_ticks 需在 0..20 之间")
    if not (0.001 <= float(account.tick_size) <= 0.5):
        errs.append("tick_size 需在 0.001..0.5 之间")
    if not (0.0 <= float(account.limit_miss_tol) <= 0.20):
        errs.append("limit_miss_tol 需在 0..0.20 之间")
    if str(account.fees_mode) not in ("ZERO_COMM_STATUTORY_TAX", "IGNORE_ALL"):
        errs.append("fees_mode 仅支持 'ZERO_COMM_STATUTORY_TAX' 或 'IGNORE_ALL'")
    if str(account.exec_mode) not in ("deterministic", "realistic"):
        errs.append("exec_mode 仅支持 'deterministic' 或 'realistic'")
    if not (0.0 <= float(account.submit_delay_ticks) <= 10.0):
        errs.append("submit_delay_ticks 需在 0..10 之间")
    if not (1 <= int(account.entry_ttl_bars) <= 20):
        errs.append("entry_ttl_bars 需在 1..20 之间")
    if not (0.05 <= float(account.queue_base_fill) <= 1.0):
        errs.append("queue_base_fill 需在 0.05..1.0 之间")
    if not (0.0 <= float(account.partial_fill_min_ratio) <= 1.0):
        errs.append("partial_fill_min_ratio 需在 0..1.0 之间")
    if not (0.01 <= float(account.max_vol_participation_rate) <= 1.0):
        errs.append("max_vol_participation_rate 需在 0.01..1.0 之间")
    if not (0.0 <= float(account.adverse_selection_ticks) <= 10.0):
        errs.append("adverse_selection_ticks 需在 0..10 之间")
    if not (0.0 <= float(account.repeg_penalty_ticks) <= 10.0):
        errs.append("repeg_penalty_ticks 需在 0..10 之间")
    return errs


# A-share trading session windows (HH:MM)
SESSION_AUCTION_START = "09:15"
SESSION_MORNING_OPEN = "09:30"
SESSION_MORNING_CLOSE = "11:30"
SESSION_AFTERNOON_OPEN = "13:00"
SESSION_AFTERNOON_CLOSE = "15:00"
