"""Configuration, stock universe, trading session constants, and strategy defaults."""

from __future__ import annotations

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

    # Structural high-expectancy T+0 parameters (verified on 601899 5m microstructure)
    exhaust_drop_3d_pct: float = 3.0  # Prior 3-day drop >= X% -> intraday dip+hook LONG_T
    surge_up_1d_pct: float = 2.5  # Prior 1-day surge >= X% -> morning spike rejection SHORT_T
    gap_fade_pct: float = 1.3  # Opening gap >= X% failing below VWAP -> SHORT_T
    tp_long_pct: float = 1.6  # Target take-profit (%) for structural LONG_T
    tp_short_pct: float = 1.3  # Target take-profit (%) for structural SHORT_T
    sl_pct: float = 1.3  # Symmetric/disciplined hard stop-loss (%)
    max_hold_short_bars: int = 36  # Time stop for SHORT_T (36 * 5m = 3h)
    enable_flat_mr: bool = False  # Enable intraday VWAP band reversion only in flat regimes
    mr_flat_slope_max: float = 0.08  # Max |VWAP 6-bar slope %| allowed for flat-day MR

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccountCostConfig":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "T0StrategyParams":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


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
    slippage_ticks: int = 1  # Conservative slippage ticks per side (1 tick = 0.01 CNY)
    tick_size: float = 0.01  # A-share tick size

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccountCostConfig":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


# A-share trading session windows (HH:MM)
SESSION_AUCTION_START = "09:15"
SESSION_MORNING_OPEN = "09:30"
SESSION_MORNING_CLOSE = "11:30"
SESSION_AFTERNOON_OPEN = "13:00"
SESSION_AFTERNOON_CLOSE = "15:00"
