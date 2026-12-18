"""SQLite WAL storage layer for OHLCV bars, strategy config, Walk-Forward runs, and T+0 ledger."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from backend.config import AccountCostConfig, DB_PATH, T0StrategyParams


def validate_exec_receipt_consistency(
    exec_status: str,
    ordered_shares: int,
    filled_shares: int,
    avg_fill_px: Optional[float],
) -> None:
    """Enforce status/fill-quantity consistency for manual live broker execution receipts."""
    status = str(exec_status or "").strip().upper()
    ord_sh = int(ordered_shares)
    fill_sh = int(filled_shares)
    if status not in ("FILLED", "PARTIAL_FILL", "UNFILLED_CANCELLED"):
        raise ValueError(f"不支持的回执状态: {exec_status!r}")
    if ord_sh < 100 or ord_sh % 100 != 0 or fill_sh < 0 or fill_sh % 100 != 0:
        raise ValueError("委托与成交股数须为 100 股整数倍且委托股数 >= 100")
    if fill_sh > ord_sh:
        raise ValueError("成交股数不可大于委托股数")
    if status == "UNFILLED_CANCELLED":
        if fill_sh != 0:
            raise ValueError("UNFILLED_CANCELLED 回执 filled_shares 须为 0")
        if avg_fill_px is not None:
            raise ValueError("UNFILLED_CANCELLED 回执不可填写成交均价 avg_fill_px")
        return
    if status == "FILLED" and fill_sh != ord_sh:
        raise ValueError("FILLED 回执须全额成交 (filled_shares == ordered_shares)")
    if status == "PARTIAL_FILL" and not (0 < fill_sh < ord_sh):
        raise ValueError("PARTIAL_FILL 回执须满足 0 < filled_shares < ordered_shares")
    if avg_fill_px is None or not math.isfinite(float(avg_fill_px)) or float(avg_fill_px) <= 0:
        raise ValueError("存在实际成交时 avg_fill_px 须 > 0")


class QuantStorage:
    """Thread-safe SQLite repository for market bars, training runs, and T+0 ledger."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bars (
                    secid TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    hhmm TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume_hands REAL NOT NULL DEFAULT 0.0,
                    amount REAL NOT NULL DEFAULT 0.0,
                    vwap REAL,
                    source TEXT NOT NULL DEFAULT 'unknown',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (secid, timeframe, ts)
                );

                CREATE INDEX IF NOT EXISTS idx_bars_lookup
                    ON bars(secid, timeframe, trade_date, ts);

                CREATE TABLE IF NOT EXISTS asset_meta_cache (
                    secid TEXT PRIMARY KEY,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    mcap_yi REAL NOT NULL,
                    last_price REAL,
                    day_chg_pct REAL,
                    vol_ratio REAL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS active_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    strategy_json TEXT NOT NULL,
                    account_json TEXT NOT NULL,
                    source_run_id TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS train_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    n_days INTEGER NOT NULL,
                    n_bars INTEGER NOT NULL,
                    params_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    full_result_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    direction TEXT NOT NULL, -- 'LONG_T' | 'SHORT_T'
                    shares INTEGER NOT NULL,
                    open_time TEXT NOT NULL,
                    open_price REAL NOT NULL,
                    close_time TEXT,
                    close_price REAL,
                    model_signal_price REAL,
                    fee_rmb REAL NOT NULL DEFAULT 0.0,
                    net_pnl_rmb REAL,
                    net_pnl_pct REAL,
                    status TEXT NOT NULL DEFAULT 'OPEN', -- 'OPEN' | 'CLOSED'
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_exec_receipts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    signal_ts TEXT NOT NULL,
                    setup_type TEXT NOT NULL,
                    direction TEXT NOT NULL, -- 'LONG_T' | 'SHORT_T'
                    submitted_limit_px REAL NOT NULL,
                    model_signal_price REAL,
                    ordered_shares INTEGER NOT NULL,
                    filled_shares INTEGER NOT NULL DEFAULT 0,
                    avg_fill_px REAL,
                    exec_status TEXT NOT NULL, -- 'FILLED' | 'PARTIAL_FILL' | 'UNFILLED_CANCELLED'
                    model_p_fill_forecast_pct REAL,
                    submit_ts TEXT,
                    fill_ts TEXT,
                    exec_latency_ms INTEGER,
                    cancel_replace_cnt INTEGER DEFAULT 0,
                    bid1_px REAL,
                    ask1_px REAL,
                    l1_imbalance REAL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shadow_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_id TEXT NOT NULL,
                    event_rule TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    signal_ts TEXT NOT NULL,
                    signal_hhmm TEXT NOT NULL,
                    entry_mode TEXT NOT NULL,
                    barrier_mode TEXT NOT NULL,
                    signal_close_px REAL NOT NULL,
                    limit_entry_px REAL NOT NULL,
                    tp_px REAL NOT NULL,
                    sl_px REAL NOT NULL,
                    entry_ttl_bars INTEGER NOT NULL,
                    horizon_end_hhmm TEXT NOT NULL,
                    max_hold_bars INTEGER NOT NULL DEFAULT 0,
                    tp_eff_pct REAL NOT NULL,
                    sl_eff_pct REAL NOT NULL,
                    trigger_reason TEXT DEFAULT '',
                    is_post_20261217_forward INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'PENDING_ENTRY',
                    fill_ts TEXT,
                    fill_px REAL,
                    exit_ts TEXT,
                    exit_px REAL,
                    exit_reason TEXT,
                    net_pnl_pct REAL,
                    net_pnl_rmb REAL,
                    shares INTEGER NOT NULL DEFAULT 10000,
                    ordered_shares INTEGER NOT NULL DEFAULT 10000,
                    filled_shares INTEGER NOT NULL DEFAULT 0,
                    remaining_shares INTEGER NOT NULL DEFAULT 10000,
                    fill_status TEXT NOT NULL DEFAULT 'PENDING',
                    fill_slices_json TEXT NOT NULL DEFAULT '[]',
                    cost_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    nominal_ratio REAL NOT NULL DEFAULT 1.0,
                    sim_engine_version TEXT NOT NULL DEFAULT 'v4.3.1-ohlcv-shadow',
                    observation_mode TEXT NOT NULL DEFAULT 'POST_CUTOFF_REPLAY',
                    observed_at TEXT,
                    bar_close_ts TEXT,
                    data_source TEXT DEFAULT '',
                    fill_realism TEXT NOT NULL DEFAULT 'CONSERVATIVE_PENETRATION_VOL_CAPPED',
                    fee_mode TEXT NOT NULL DEFAULT 'ZERO_COMM_STATUTORY_TAX',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(strategy_id, signal_ts)
                );

                CREATE INDEX IF NOT EXISTS idx_shadow_signals_date
                ON shadow_signals(strategy_id, trade_date, signal_ts);
                """
            )
            existing_shadow_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(shadow_signals)").fetchall()
            }
            for col_name, col_type in (
                ("ordered_shares", "INTEGER NOT NULL DEFAULT 10000"),
                ("filled_shares", "INTEGER NOT NULL DEFAULT 0"),
                ("remaining_shares", "INTEGER NOT NULL DEFAULT 10000"),
                ("fill_status", "TEXT NOT NULL DEFAULT 'PENDING'"),
                ("fill_slices_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("cost_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("nominal_ratio", "REAL NOT NULL DEFAULT 1.0"),
                ("sim_engine_version", "TEXT NOT NULL DEFAULT 'v4.3.1-ohlcv-shadow'"),
                ("observation_mode", "TEXT NOT NULL DEFAULT 'POST_CUTOFF_REPLAY'"),
                ("observed_at", "TEXT"),
                ("bar_close_ts", "TEXT"),
                ("data_source", "TEXT DEFAULT ''"),
            ):
                if col_name not in existing_shadow_cols:
                    conn.execute(f"ALTER TABLE shadow_signals ADD COLUMN {col_name} {col_type}")
            if "observation_mode" not in existing_shadow_cols:
                conn.execute(
                    "UPDATE shadow_signals SET observation_mode = 'PRE_CUTOFF_HISTORICAL' "
                    "WHERE is_post_20261217_forward = 0 AND observation_mode = 'POST_CUTOFF_REPLAY'"
                )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_shadow_signals_obs
                ON shadow_signals(observation_mode, is_post_20261217_forward, trade_date)
                """
            )
            existing_rec_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(live_exec_receipts)").fetchall()
            }
            for col_name, col_type in (
                ("submit_ts", "TEXT"),
                ("fill_ts", "TEXT"),
                ("exec_latency_ms", "INTEGER"),
                ("cancel_replace_cnt", "INTEGER DEFAULT 0"),
                ("bid1_px", "REAL"),
                ("ask1_px", "REAL"),
                ("l1_imbalance", "REAL"),
            ):
                if col_name not in existing_rec_cols:
                    conn.execute(f"ALTER TABLE live_exec_receipts ADD COLUMN {col_name} {col_type}")
            row = conn.execute("SELECT id FROM active_config WHERE id = 1").fetchone()
            if row is None:
                now = datetime.now().isoformat(timespec="seconds")
                conn.execute(
                    "INSERT INTO active_config (id, strategy_json, account_json, source_run_id, updated_at) "
                    "VALUES (1, ?, ?, NULL, ?)",
                    (
                        json.dumps(T0StrategyParams().to_dict(), ensure_ascii=False),
                        json.dumps(AccountCostConfig().to_dict(), ensure_ascii=False),
                        now,
                    ),
                )

    def upsert_bars(
        self,
        secid: str,
        timeframe: str,
        rows: Sequence[Dict[str, Any]],
        source: str = "api",
    ) -> int:
        """Batch upsert OHLCV bars for (secid, timeframe). Returns number of affected rows."""
        if not rows:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        payload = []
        for r in rows:
            ts = str(r["ts"])
            trade_date = str(r.get("trade_date") or ts[:10])
            hhmm = str(r.get("hhmm") or (ts[11:16] if len(ts) >= 16 else "15:00"))
            o = float(r["open"])
            h = float(r["high"])
            l = float(r["low"])
            c = float(r["close"])
            if c <= 0:
                continue
            vh = float(r.get("volume_hands", 0.0) or 0.0)
            amt = float(r.get("amount", 0.0) or 0.0)
            vwap_raw = r.get("vwap")
            vwap = float(vwap_raw) if vwap_raw is not None and float(vwap_raw) > 0 else None
            payload.append((secid, timeframe, ts, trade_date, hhmm, o, h, l, c, vh, amt, vwap, source, now))

        if not payload:
            return 0

        with self._conn() as conn:
            conn.executemany(
                """
                INSERT INTO bars (
                    secid, timeframe, ts, trade_date, hhmm,
                    open, high, low, close, volume_hands, amount, vwap, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(secid, timeframe, ts) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume_hands = excluded.volume_hands,
                    amount = excluded.amount,
                    vwap = COALESCE(excluded.vwap, bars.vwap),
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                payload,
            )
        return len(payload)

    def load_bars(
        self,
        secid: str,
        timeframe: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit_days: Optional[int] = None,
    ) -> pd.DataFrame:
        """Load ordered OHLCV bars as a DataFrame."""
        query = (
            "SELECT ts, trade_date, hhmm, open, high, low, close, volume_hands, amount, vwap, source "
            "FROM bars WHERE secid = ? AND timeframe = ?"
        )
        args: List[Any] = [secid, timeframe]
        if start_date:
            query += " AND trade_date >= ?"
            args.append(start_date)
        if end_date:
            query += " AND trade_date <= ?"
            args.append(end_date)
        if limit_days is not None and limit_days > 0:
            query += (
                " AND trade_date IN ("
                "SELECT DISTINCT trade_date FROM bars WHERE secid = ? AND timeframe = ? "
                "ORDER BY trade_date DESC LIMIT ?"
                ")"
            )
            args.extend([secid, timeframe, int(limit_days)])
        query += " ORDER BY ts ASC"

        with self._conn() as conn:
            df = pd.read_sql_query(query, conn, params=args)
        return df

    def get_coverage_stats(self, secid: str = "1.601899") -> Dict[str, Any]:
        """Return archive coverage (bars count, distinct days, min/max dates) per timeframe."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT timeframe,
                       COUNT(*) AS bars_count,
                       COUNT(DISTINCT trade_date) AS days_count,
                       MIN(trade_date) AS start_date,
                       MAX(trade_date) AS end_date
                FROM bars
                WHERE secid = ?
                GROUP BY timeframe
                """,
                (secid,),
            ).fetchall()
            sector_rows = conn.execute(
                """
                SELECT timeframe, COUNT(DISTINCT secid) AS asset_count
                FROM bars
                WHERE secid != ?
                GROUP BY timeframe
                """,
                (secid,),
            ).fetchall()

        sector_map = {r["timeframe"]: int(r["asset_count"]) for r in sector_rows}
        coverage: Dict[str, Any] = {}
        for tf in ("1m", "5m", "60m", "1d"):
            coverage[tf] = {
                "bars": 0,
                "days": 0,
                "start_date": None,
                "end_date": None,
                "sector_assets": sector_map.get(tf, 0),
            }
        for r in rows:
            tf = r["timeframe"]
            coverage[tf] = {
                "bars": int(r["bars_count"]),
                "days": int(r["days_count"]),
                "start_date": r["start_date"],
                "end_date": r["end_date"],
                "sector_assets": sector_map.get(tf, 0),
            }
        return coverage

    def get_asset_span(self, secid: str, timeframe: str) -> tuple[Optional[str], Optional[str], int]:
        """Return (min_trade_date, max_trade_date, count) stored for (secid, timeframe)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MIN(trade_date) AS d0, MAX(trade_date) AS d1, COUNT(*) AS cnt "
                "FROM bars WHERE secid = ? AND timeframe = ?",
                (secid, timeframe),
            ).fetchone()
        if row is None or not row["cnt"]:
            return None, None, 0
        return row["d0"], row["d1"], int(row["cnt"])

    def is_chunk_covered(self, secid: str, timeframe: str, start_date: str, end_date: str) -> bool:
        """Check that an interior chunk [start_date, end_date] exists in DB WITHOUT material gaps."""
        tf_map = {"5": "5m", "d": "1d", "1": "1m", "60": "60m"}
        tf = tf_map.get(timeframe, timeframe)
        d0, d1, cnt = self.get_asset_span(secid, tf)
        if not d0 or not d1 or cnt <= 0 or end_date >= d1 or start_date < d0:
            return False

        with self._conn() as conn:
            tf_row = conn.execute(
                """
                SELECT COUNT(DISTINCT trade_date) AS n_days,
                       MIN(trade_date) AS c_min,
                       MAX(trade_date) AS c_max
                FROM bars
                WHERE secid = ? AND timeframe = ? AND trade_date >= ? AND trade_date <= ?
                """,
                (secid, tf, start_date, end_date),
            ).fetchone()
            n_tf_days = int(tf_row["n_days"] or 0) if tf_row else 0
            if n_tf_days <= 0:
                return False

            # Prefer comparing against same asset's 1d trading calendar when available
            d1_row = conn.execute(
                """
                SELECT COUNT(DISTINCT trade_date) AS n_days
                FROM bars
                WHERE secid = ? AND timeframe = '1d' AND trade_date >= ? AND trade_date <= ?
                """,
                (secid, start_date, end_date),
            ).fetchone()
            n_1d_days = int(d1_row["n_days"] or 0) if d1_row else 0

        if n_1d_days >= 5:
            return n_tf_days >= int(n_1d_days * 0.90)

        from datetime import datetime as _dt

        s_d = _dt.strptime(start_date, "%Y-%m-%d").date()
        e_d = _dt.strptime(end_date, "%Y-%m-%d").date()
        cal_days = max(1, (e_d - s_d).days + 1)
        approx_weekdays = max(1, int(cal_days * 5 / 7 * 0.65))
        return n_tf_days >= approx_weekdays

    def get_coverage_audit(self, secid: str = "1.601899") -> Dict[str, Any]:
        """Audit trading-day completeness, internal gaps, and incomplete intraday 5m sessions."""
        with self._conn() as conn:
            d1_dates = [
                r["trade_date"]
                for r in conn.execute(
                    "SELECT DISTINCT trade_date FROM bars WHERE secid = ? AND timeframe = '1d' ORDER BY trade_date",
                    (secid,),
                ).fetchall()
            ]
            rows_5m = conn.execute(
                """
                SELECT trade_date, COUNT(*) AS cnt
                FROM bars
                WHERE secid = ? AND timeframe = '5m'
                GROUP BY trade_date
                ORDER BY trade_date
                """,
                (secid,),
            ).fetchall()

        map_5m = {r["trade_date"]: int(r["cnt"]) for r in rows_5m}
        dates_5m = sorted(map_5m.keys())
        missing_5m_dates: List[str] = []
        if dates_5m and d1_dates:
            d5_min, d5_max = dates_5m[0], dates_5m[-1]
            missing_5m_dates = [d for d in d1_dates if d5_min <= d <= d5_max and d not in map_5m]
        incomplete_5m_dates = [d for d, c in map_5m.items() if c < 44]
        return {
            "days_5m": len(dates_5m),
            "days_1d": len(d1_dates),
            "missing_5m_dates_count": len(missing_5m_dates),
            "missing_5m_dates_sample": missing_5m_dates[:15],
            "incomplete_5m_dates_count": len(incomplete_5m_dates),
            "incomplete_5m_dates_sample": incomplete_5m_dates[:15],
            "has_internal_gaps": len(missing_5m_dates) > 0,
        }

    def upsert_asset_snapshots(self, snapshots: Sequence[Dict[str, Any]]) -> None:
        if not snapshots:
            return
        now = datetime.now().isoformat(timespec="seconds")
        payload = [
            (
                str(s["secid"]),
                str(s["code"]),
                str(s["name"]),
                float(s["mcap_yi"]),
                float(s["last_price"]) if s.get("last_price") is not None else None,
                float(s["day_chg_pct"]) if s.get("day_chg_pct") is not None else None,
                float(s["vol_ratio"]) if s.get("vol_ratio") is not None else None,
                now,
            )
            for s in snapshots
        ]
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT INTO asset_meta_cache (
                    secid, code, name, mcap_yi, last_price, day_chg_pct, vol_ratio, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(secid) DO UPDATE SET
                    mcap_yi = CASE WHEN excluded.mcap_yi > 0 THEN excluded.mcap_yi ELSE asset_meta_cache.mcap_yi END,
                    last_price = excluded.last_price,
                    day_chg_pct = excluded.day_chg_pct,
                    vol_ratio = excluded.vol_ratio,
                    updated_at = excluded.updated_at
                """,
                payload,
            )

    def get_asset_snapshots(self) -> Dict[str, Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM asset_meta_cache").fetchall()
        return {r["secid"]: dict(r) for r in rows}

    def get_active_config(self) -> Dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM active_config WHERE id = 1").fetchone()
        if row is None:
            return {
                "strategy": T0StrategyParams().to_dict(),
                "account": AccountCostConfig().to_dict(),
                "source_run_id": None,
                "updated_at": None,
            }
        strat_defaults = T0StrategyParams().to_dict()
        acct_defaults = AccountCostConfig().to_dict()
        strat_loaded = T0StrategyParams.from_dict(json.loads(row["strategy_json"])).to_dict()
        acct_loaded = AccountCostConfig.from_dict(json.loads(row["account_json"])).to_dict()
        strat_defaults.update(strat_loaded)
        acct_defaults.update(acct_loaded)
        return {
            "strategy": strat_defaults,
            "account": acct_defaults,
            "source_run_id": row["source_run_id"],
            "updated_at": row["updated_at"],
        }

    def save_active_config(
        self,
        strategy: Optional[Dict[str, Any]] = None,
        account: Optional[Dict[str, Any]] = None,
        source_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cur = self.get_active_config()
        new_strat = cur["strategy"] if strategy is None else {**cur["strategy"], **strategy}
        new_acct = cur["account"] if account is None else {**cur["account"], **account}
        run_id = source_run_id if source_run_id is not None else cur.get("source_run_id")
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as conn:
            conn.execute(
                "UPDATE active_config SET strategy_json = ?, account_json = ?, source_run_id = ?, updated_at = ? WHERE id = 1",
                (
                    json.dumps(new_strat, ensure_ascii=False),
                    json.dumps(new_acct, ensure_ascii=False),
                    run_id,
                    now,
                ),
            )
        return self.get_active_config()

    def save_train_run(self, result: Dict[str, Any]) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO train_runs (
                    run_id, created_at, timeframe, start_date, end_date,
                    n_days, n_bars, params_json, summary_json, full_result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["run_id"],
                    now,
                    result["timeframe"],
                    result["start_date"],
                    result["end_date"],
                    int(result["n_days"]),
                    int(result["n_bars"]),
                    json.dumps(result["best_params"], ensure_ascii=False),
                    json.dumps(result["oos_summary"], ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                ),
            )

    def get_train_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT full_result_json FROM train_runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row["full_result_json"]) if row else None

    def list_train_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT run_id, created_at, timeframe, start_date, end_date, n_days, n_bars, params_json, summary_json "
                "FROM train_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "run_id": r["run_id"],
                    "created_at": r["created_at"],
                    "timeframe": r["timeframe"],
                    "start_date": r["start_date"],
                    "end_date": r["end_date"],
                    "n_days": r["n_days"],
                    "n_bars": r["n_bars"],
                    "best_params": json.loads(r["params_json"]),
                    "oos_summary": json.loads(r["summary_json"]),
                }
            )
        return out

    def add_ledger_trade(self, entry: Dict[str, Any]) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO trade_ledger (
                    trade_date, direction, shares, open_time, open_price,
                    close_time, close_price, model_signal_price, fee_rmb,
                    net_pnl_rmb, net_pnl_pct, status, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["trade_date"],
                    entry["direction"],
                    int(entry["shares"]),
                    entry["open_time"],
                    float(entry["open_price"]),
                    entry.get("close_time"),
                    float(entry["close_price"]) if entry.get("close_price") is not None else None,
                    float(entry["model_signal_price"]) if entry.get("model_signal_price") is not None else None,
                    float(entry.get("fee_rmb", 0.0)),
                    float(entry["net_pnl_rmb"]) if entry.get("net_pnl_rmb") is not None else None,
                    float(entry["net_pnl_pct"]) if entry.get("net_pnl_pct") is not None else None,
                    entry.get("status", "OPEN"),
                    entry.get("notes", ""),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def close_ledger_trade(
        self,
        trade_id: int,
        close_time: str,
        close_price: float,
        fee_rmb: float,
        net_pnl_rmb: float,
        net_pnl_pct: float,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE trade_ledger
                SET close_time = ?, close_price = ?, fee_rmb = ?,
                    net_pnl_rmb = ?, net_pnl_pct = ?, status = 'CLOSED'
                WHERE id = ?
                """,
                (close_time, float(close_price), float(fee_rmb), float(net_pnl_rmb), float(net_pnl_pct), int(trade_id)),
            )

    def get_ledger_trade(self, trade_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM trade_ledger WHERE id = ?", (int(trade_id),)).fetchone()
        return dict(row) if row else None

    def count_ledger_trades(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM trade_ledger").fetchone()
        return int(row["cnt"] or 0) if row else 0

    def get_ledger_summary(self, base_shares: int = 50000, base_cost_price: float = 20.0) -> Dict[str, Any]:
        """Aggregate full-lifetime T+0 ledger statistics in SQL over all rows (no row cap)."""
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_count,
                    COALESCE(SUM(CASE WHEN status = 'CLOSED' THEN 1 ELSE 0 END), 0) AS closed_count,
                    COALESCE(SUM(CASE WHEN status != 'CLOSED' THEN 1 ELSE 0 END), 0) AS open_count,
                    COALESCE(SUM(CASE WHEN status = 'CLOSED' AND COALESCE(net_pnl_rmb, 0.0) > 0 THEN 1 ELSE 0 END), 0) AS win_count,
                    COALESCE(SUM(CASE WHEN status = 'CLOSED' THEN COALESCE(net_pnl_rmb, 0.0) ELSE 0.0 END), 0.0) AS net_pnl_rmb,
                    COALESCE(SUM(COALESCE(fee_rmb, 0.0)), 0.0) AS total_fees_rmb
                FROM trade_ledger
                """
            ).fetchone()
        total_count = int(row["total_count"] or 0) if row else 0
        total_closed = int(row["closed_count"] or 0) if row else 0
        open_count = int(row["open_count"] or 0) if row else 0
        win_count = int(row["win_count"] or 0) if row else 0
        net_pnl_rmb = float(row["net_pnl_rmb"] or 0.0) if row else 0.0
        total_fees_rmb = float(row["total_fees_rmb"] or 0.0) if row else 0.0
        cum_wool = round(net_pnl_rmb / base_shares, 4) if base_shares > 0 else 0.0
        return {
            "total_count": total_count,
            "total_closed": total_closed,
            "open_count": open_count,
            "win_rate_pct": round((win_count / total_closed) * 100.0, 2) if total_closed else 0.0,
            "net_pnl_rmb": round(net_pnl_rmb, 2),
            "total_fees_rmb": round(total_fees_rmb, 2),
            "cum_wool_per_share": cum_wool,
            "diluted_cost_price": round(float(base_cost_price) - cum_wool, 4),
        }

    def list_ledger_trades(self, limit: Optional[int] = 100, offset: int = 0) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if limit is None or int(limit) <= 0:
                rows = conn.execute(
                    "SELECT * FROM trade_ledger ORDER BY trade_date DESC, id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trade_ledger ORDER BY trade_date DESC, id DESC LIMIT ? OFFSET ?",
                    (int(limit), max(0, int(offset))),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_ledger_trade(self, trade_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM trade_ledger WHERE id = ?", (int(trade_id),))
        return cur.rowcount > 0

    def add_exec_receipt(self, entry: Dict[str, Any]) -> int:
        """Persist a real manual live limit-order receipt (filled, partial, or cancelled unfilled)."""
        ord_sh = int(entry["ordered_shares"])
        fill_sh = int(entry.get("filled_shares") or 0)
        avg_px = float(entry["avg_fill_px"]) if entry.get("avg_fill_px") is not None else None
        validate_exec_receipt_consistency(str(entry["exec_status"]), ord_sh, fill_sh, avg_px)
        now = datetime.now().isoformat(timespec="seconds")
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO live_exec_receipts (
                    trade_date, signal_ts, setup_type, direction,
                    submitted_limit_px, model_signal_price, ordered_shares,
                    filled_shares, avg_fill_px, exec_status,
                    model_p_fill_forecast_pct, submit_ts, fill_ts,
                    exec_latency_ms, cancel_replace_cnt, bid1_px, ask1_px, l1_imbalance,
                    notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry["trade_date"]),
                    str(entry["signal_ts"]),
                    str(entry.get("setup_type") or "LADDER"),
                    str(entry["direction"]),
                    float(entry["submitted_limit_px"]),
                    float(entry["model_signal_price"]) if entry.get("model_signal_price") is not None else None,
                    int(entry["ordered_shares"]),
                    int(entry.get("filled_shares") or 0),
                    float(entry["avg_fill_px"]) if entry.get("avg_fill_px") is not None else None,
                    str(entry["exec_status"]),
                    float(entry["model_p_fill_forecast_pct"]) if entry.get("model_p_fill_forecast_pct") is not None else None,
                    str(entry["submit_ts"]) if entry.get("submit_ts") is not None else None,
                    str(entry["fill_ts"]) if entry.get("fill_ts") is not None else None,
                    int(entry["exec_latency_ms"]) if entry.get("exec_latency_ms") is not None else None,
                    int(entry.get("cancel_replace_cnt") or 0),
                    float(entry["bid1_px"]) if entry.get("bid1_px") is not None else None,
                    float(entry["ask1_px"]) if entry.get("ask1_px") is not None else None,
                    float(entry["l1_imbalance"]) if entry.get("l1_imbalance") is not None else None,
                    str(entry.get("notes") or ""),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_exec_receipts(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM live_exec_receipts ORDER BY trade_date DESC, id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_exec_receipt(self, receipt_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM live_exec_receipts WHERE id = ?", (int(receipt_id),))
        return cur.rowcount > 0

    def get_exec_receipt_calibration(self, tick_size: float = 0.01) -> Dict[str, Any]:
        """
        Compute honest empirical live fill-rate & slippage calibration against model submit-time forecasts.
        Returns `empirical_live_fill_rate_pct = None` when zero live broker receipts have been logged.
        """
        tick = max(1e-4, float(tick_size))
        with self._conn() as conn:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM live_exec_receipts ORDER BY trade_date ASC, id ASC").fetchall()
            ]
        n = len(rows)
        if n == 0:
            return {
                "n_receipts": 0,
                "filled_cnt": 0,
                "partial_cnt": 0,
                "unfilled_cnt": 0,
                "empirical_live_fill_rate_pct": None,
                "empirical_share_fill_ratio_pct": None,
                "mean_model_p_fill_forecast_pct": None,
                "live_calibration_bias_pct": None,
                "live_brier_score": None,
                "mean_slippage_vs_limit_ticks": None,
                "mean_slippage_vs_signal_ticks": None,
                "mean_exec_latency_ms": None,
                "microstructure_telemetry_logged": 0,
                "per_setup": {},
            }

        filled_rows = [r for r in rows if int(r.get("filled_shares") or 0) > 0 and str(r.get("exec_status")) != "UNFILLED_CANCELLED"]
        partial_cnt = sum(1 for r in filled_rows if str(r.get("exec_status")) == "PARTIAL_FILL" or int(r.get("filled_shares") or 0) < int(r.get("ordered_shares") or 0))
        unfilled_cnt = n - len(filled_rows)
        tot_ord = sum(int(r.get("ordered_shares") or 0) for r in rows)
        tot_fill = sum(int(r.get("filled_shares") or 0) for r in filled_rows)

        fc_pairs = [
            (float(r["model_p_fill_forecast_pct"]) / 100.0, 1.0 if (int(r.get("filled_shares") or 0) > 0 and str(r.get("exec_status")) != "UNFILLED_CANCELLED") else 0.0)
            for r in rows
            if r.get("model_p_fill_forecast_pct") is not None
        ]
        emp_rate = round((len(filled_rows) / n) * 100.0, 1)
        mean_fc = round((sum(p for p, _ in fc_pairs) / len(fc_pairs)) * 100.0, 1) if fc_pairs else None
        cal_bias = round(((sum(p for p, _ in fc_pairs) - sum(y for _, y in fc_pairs)) / len(fc_pairs)) * 100.0, 2) if fc_pairs else None
        live_brier = round(sum((p - y) ** 2 for p, y in fc_pairs) / len(fc_pairs), 4) if len(fc_pairs) >= 5 else None

        lim_slips: List[float] = []
        sig_slips: List[float] = []
        for r in filled_rows:
            px = r.get("avg_fill_px")
            if px is None or float(px) <= 0:
                continue
            avg_p = float(px)
            lim_p = float(r["submitted_limit_px"])
            sgn = 1.0 if str(r["direction"]) == "LONG_T" else -1.0
            lim_slips.append(((avg_p - lim_p) * sgn) / tick)
            if r.get("model_signal_price") is not None and float(r["model_signal_price"]) > 0:
                sig_slips.append(((avg_p - float(r["model_signal_price"])) * sgn) / tick)

        per_setup: Dict[str, Dict[str, Any]] = {}
        for st_name in sorted({str(r.get("setup_type") or "LADDER") for r in rows}):
            sub = [r for r in rows if str(r.get("setup_type") or "LADDER") == st_name]
            sub_f = [r for r in sub if int(r.get("filled_shares") or 0) > 0 and str(r.get("exec_status")) != "UNFILLED_CANCELLED"]
            sub_rate = round((len(sub_f) / len(sub)) * 100.0, 1)
            sub_fc_vals = [float(r["model_p_fill_forecast_pct"]) for r in sub if r.get("model_p_fill_forecast_pct") is not None]
            sub_fc = round(sum(sub_fc_vals) / len(sub_fc_vals), 1) if sub_fc_vals else None
            per_setup[st_name] = {
                "n_receipts": len(sub),
                "filled_cnt": len(sub_f),
                "empirical_live_fill_rate_pct": sub_rate,
                "mean_model_p_fill_forecast_pct": sub_fc,
                "live_calibration_bias_pct": round(sub_fc - sub_rate, 2) if sub_fc is not None else None,
            }

        latencies = [int(r["exec_latency_ms"]) for r in rows if r.get("exec_latency_ms") is not None]
        l1_logged = sum(1 for r in rows if r.get("bid1_px") is not None and r.get("ask1_px") is not None)
        return {
            "n_receipts": n,
            "filled_cnt": len(filled_rows),
            "partial_cnt": int(partial_cnt),
            "unfilled_cnt": int(unfilled_cnt),
            "empirical_live_fill_rate_pct": emp_rate,
            "empirical_share_fill_ratio_pct": round((tot_fill / tot_ord) * 100.0, 1) if tot_ord > 0 else None,
            "mean_model_p_fill_forecast_pct": mean_fc,
            "live_calibration_bias_pct": cal_bias,
            "live_brier_score": live_brier,
            "mean_slippage_vs_limit_ticks": round(sum(lim_slips) / len(lim_slips), 3) if lim_slips else None,
            "mean_slippage_vs_signal_ticks": round(sum(sig_slips) / len(sig_slips), 3) if sig_slips else None,
            "mean_exec_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "microstructure_telemetry_logged": int(l1_logged),
            "per_setup": per_setup,
        }

    # ------------------------- Shadow Signals Ledger -------------------------

    def upsert_shadow_signal(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """Idempotently record a closed-bar SHADOW_ONLY trigger with frozen cost & capture metadata."""
        now = datetime.now().isoformat(timespec="seconds")
        strategy_id = str(rec["strategy_id"])
        signal_ts = str(rec["signal_ts"])
        trade_date = str(rec["trade_date"])
        is_forward = 1 if trade_date > "2026-12-17" else 0
        ord_shares = max(100, int(rec.get("ordered_shares") or rec.get("shares") or 10000))
        fill_sh = max(0, int(rec.get("filled_shares") or 0))
        rem_sh = max(0, int(rec["remaining_shares"])) if rec.get("remaining_shares") is not None else max(0, ord_shares - fill_sh)
        cost_snap_raw = rec.get("cost_snapshot")
        if isinstance(cost_snap_raw, str):
            cost_snap_json = cost_snap_raw
        else:
            cost_snap_json = json.dumps(cost_snap_raw or {}, ensure_ascii=False, sort_keys=True)
        slices_raw = rec.get("fill_slices")
        fill_slices_json = slices_raw if isinstance(slices_raw, str) else json.dumps(slices_raw or [])
        obs_mode = str(
            rec.get("observation_mode")
            or ("POST_CUTOFF_REPLAY" if is_forward else "PRE_CUTOFF_HISTORICAL")
        )
        observed_at = str(rec.get("observed_at") or now)
        bar_close_ts = str(rec.get("bar_close_ts") or signal_ts)
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO shadow_signals (
                    strategy_id, event_rule, direction, trade_date, signal_ts, signal_hhmm,
                    entry_mode, barrier_mode, signal_close_px, limit_entry_px, tp_px, sl_px,
                    entry_ttl_bars, horizon_end_hhmm, max_hold_bars, tp_eff_pct, sl_eff_pct,
                    trigger_reason, is_post_20261217_forward, status,
                    shares, ordered_shares, filled_shares, remaining_shares, fill_status, fill_slices_json,
                    cost_snapshot_json, nominal_ratio, sim_engine_version,
                    observation_mode, observed_at, bar_close_ts, data_source,
                    fill_realism, fee_mode, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(strategy_id, signal_ts) DO NOTHING
                """,
                (
                    strategy_id,
                    str(rec["event_rule"]),
                    str(rec["direction"]),
                    trade_date,
                    signal_ts,
                    str(rec["signal_hhmm"]),
                    str(rec["entry_mode"]),
                    str(rec["barrier_mode"]),
                    float(rec["signal_close_px"]),
                    float(rec["limit_entry_px"]),
                    float(rec["tp_px"]),
                    float(rec["sl_px"]),
                    int(rec["entry_ttl_bars"]),
                    str(rec["horizon_end_hhmm"]),
                    int(rec.get("max_hold_bars") or 0),
                    float(rec["tp_eff_pct"]),
                    float(rec["sl_eff_pct"]),
                    str(rec.get("trigger_reason") or ""),
                    is_forward,
                    str(rec.get("status") or "PENDING_ENTRY"),
                    ord_shares,
                    ord_shares,
                    fill_sh,
                    rem_sh,
                    str(rec.get("fill_status") or "PENDING"),
                    fill_slices_json,
                    cost_snap_json,
                    float(rec.get("nominal_ratio") or 1.0),
                    str(rec.get("sim_engine_version") or "v4.3.1-ohlcv-shadow"),
                    obs_mode,
                    observed_at,
                    bar_close_ts,
                    str(rec.get("data_source") or ""),
                    str(rec.get("fill_realism") or "CONSERVATIVE_PENETRATION_VOL_CAPPED"),
                    str(rec.get("fee_mode") or "ZERO_COMM_STATUTORY_TAX"),
                    now,
                    now,
                ),
            )
            inserted = cur.rowcount > 0
            row = conn.execute(
                "SELECT * FROM shadow_signals WHERE strategy_id = ? AND signal_ts = ?",
                (strategy_id, signal_ts),
            ).fetchone()
            out = dict(row) if row is not None else {}
            out["inserted"] = bool(inserted)
            return out

    def list_shadow_signals(
        self,
        strategy_id: Optional[str] = None,
        status: Optional[str] = None,
        forward_only: bool = False,
        observation_mode: Optional[str] = None,
        recent_days: Optional[int] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Query persisted shadow signals ordered newest first with explicit time/capture filters."""
        clauses: List[str] = []
        args: List[Any] = []
        if strategy_id:
            clauses.append("strategy_id = ?")
            args.append(str(strategy_id))
        if status:
            clauses.append("status = ?")
            args.append(str(status))
        if forward_only:
            clauses.append("is_post_20261217_forward = 1")
        if observation_mode:
            clauses.append("observation_mode = ?")
            args.append(str(observation_mode))
        if recent_days is not None and int(recent_days) > 0:
            clauses.append(
                "trade_date IN (SELECT DISTINCT trade_date FROM shadow_signals ORDER BY trade_date DESC LIMIT ?)"
            )
            args.append(int(recent_days))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM shadow_signals {where_sql} ORDER BY signal_ts DESC, id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 5000)))
        with self._conn() as conn:
            rows = conn.execute(sql, tuple(args)).fetchall()
            return [dict(r) for r in rows]

    def list_unsettled_shadow_signals(self) -> List[Dict[str, Any]]:
        """Return shadow signals still awaiting entry fill or exit settlement."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM shadow_signals
                WHERE status IN ('PENDING_ENTRY', 'OPEN_FILLED')
                ORDER BY signal_ts ASC, id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_shadow_signal_settlement(self, signal_id: int, updates: Dict[str, Any]) -> None:
        """Persist closed-bar settlement updates including recalculated actual TP/SL barriers & volume fill."""
        now = datetime.now().isoformat(timespec="seconds")
        slices_val = updates.get("fill_slices_json")
        if slices_val is None and "fill_slices" in updates:
            slices_val = json.dumps(updates.get("fill_slices") or [])
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE shadow_signals
                SET status = ?,
                    tp_px = COALESCE(?, tp_px),
                    sl_px = COALESCE(?, sl_px),
                    fill_ts = ?,
                    fill_px = ?,
                    filled_shares = COALESCE(?, filled_shares),
                    remaining_shares = COALESCE(?, remaining_shares),
                    fill_status = COALESCE(?, fill_status),
                    fill_slices_json = COALESCE(?, fill_slices_json),
                    exit_ts = ?,
                    exit_px = ?,
                    exit_reason = ?,
                    net_pnl_pct = ?,
                    net_pnl_rmb = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    str(updates["status"]),
                    updates.get("tp_px"),
                    updates.get("sl_px"),
                    updates.get("fill_ts"),
                    updates.get("fill_px"),
                    updates.get("filled_shares"),
                    updates.get("remaining_shares"),
                    updates.get("fill_status"),
                    slices_val,
                    updates.get("exit_ts"),
                    updates.get("exit_px"),
                    updates.get("exit_reason"),
                    updates.get("net_pnl_pct"),
                    updates.get("net_pnl_rmb"),
                    now,
                    int(signal_id),
                ),
            )

    def get_shadow_summary(
        self,
        forward_only: Optional[bool] = None,
        observation_mode: Optional[str] = None,
        base_shares: int = 50000,
    ) -> Dict[str, Any]:
        """Unbounded full-table SQLite aggregation separating live capture, replay, and exact 3-day window."""
        base_sh = max(100, int(base_shares))

        def _sql_agg(conn: sqlite3.Connection, extra_where: str = "", params: Tuple[Any, ...] = ()) -> Dict[str, Any]:
            w = f"WHERE {extra_where}" if extra_where else ""
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS n_signals,
                    SUM(CASE WHEN status = 'PENDING_ENTRY' THEN 1 ELSE 0 END) AS n_pending_entry,
                    SUM(CASE WHEN status = 'OPEN_FILLED' THEN 1 ELSE 0 END) AS n_open_filled,
                    SUM(CASE WHEN status = 'EXPIRED_UNFILLED' THEN 1 ELSE 0 END) AS n_expired_unfilled,
                    SUM(CASE WHEN fill_status = 'REJECTED_ZERO_VOL' THEN 1 ELSE 0 END) AS n_zero_vol_rejected,
                    SUM(CASE WHEN fill_status = 'PARTIAL_FILL' THEN 1 ELSE 0 END) AS n_partial_fill,
                    SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') THEN 1 ELSE 0 END) AS n_filled_closed,
                    SUM(CASE WHEN status = 'CLOSED_TP' THEN 1 ELSE 0 END) AS n_tp,
                    SUM(CASE WHEN status = 'CLOSED_SL' THEN 1 ELSE 0 END) AS n_sl,
                    SUM(CASE WHEN status = 'CLOSED_TIME' THEN 1 ELSE 0 END) AS n_time,
                    SUM(CASE WHEN observation_mode = 'LIVE_FORWARD_CAPTURED' THEN 1 ELSE 0 END) AS n_live_captured,
                    SUM(CASE WHEN observation_mode = 'POST_CUTOFF_REPLAY' THEN 1 ELSE 0 END) AS n_replay,
                    SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') AND net_pnl_rmb IS NOT NULL AND net_pnl_rmb > 0 THEN 1 ELSE 0 END) AS n_win,
                    SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') AND net_pnl_rmb IS NOT NULL THEN 1 ELSE 0 END) AS n_pnl_cnt,
                    COALESCE(SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') THEN net_pnl_rmb ELSE 0.0 END), 0.0) AS net_pnl_rmb,
                    COALESCE(SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') AND net_pnl_rmb > 0 THEN net_pnl_rmb ELSE 0.0 END), 0.0) AS gross_win,
                    COALESCE(SUM(CASE WHEN status IN ('CLOSED_TP', 'CLOSED_SL', 'CLOSED_TIME') AND net_pnl_rmb < 0 THEN -net_pnl_rmb ELSE 0.0 END), 0.0) AS gross_loss
                FROM shadow_signals
                {w}
                """,
                params,
            ).fetchone()
            n_sig = int(row["n_signals"] or 0)
            n_closed = int(row["n_filled_closed"] or 0)
            n_pnl = int(row["n_pnl_cnt"] or 0)
            n_win = int(row["n_win"] or 0)
            net_rmb = float(row["net_pnl_rmb"] or 0.0)
            gw = float(row["gross_win"] or 0.0)
            gl = float(row["gross_loss"] or 0.0)
            pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0.0 else 0.0)
            return {
                "n_signals": n_sig,
                "n_pending_entry": int(row["n_pending_entry"] or 0),
                "n_open_filled": int(row["n_open_filled"] or 0),
                "n_expired_unfilled": int(row["n_expired_unfilled"] or 0),
                "n_zero_vol_rejected": int(row["n_zero_vol_rejected"] or 0),
                "n_partial_fill": int(row["n_partial_fill"] or 0),
                "n_filled_closed": n_closed,
                "n_tp": int(row["n_tp"] or 0),
                "n_sl": int(row["n_sl"] or 0),
                "n_time": int(row["n_time"] or 0),
                "n_live_captured": int(row["n_live_captured"] or 0),
                "n_replay": int(row["n_replay"] or 0),
                "win_rate_pct": round((n_win / n_pnl) * 100.0, 1) if n_pnl > 0 else None,
                "net_pnl_rmb": round(net_rmb, 2),
                "profit_factor": round(pf, 3) if n_pnl > 0 else None,
                "cum_ct_rmb_per_share": round(net_rmb / base_sh, 5),
            }

        with self._conn() as conn:
            recent_days_rows = conn.execute(
                "SELECT DISTINCT trade_date FROM shadow_signals ORDER BY trade_date DESC LIMIT 3"
            ).fetchall()
            recent_trade_dates = [str(r["trade_date"]) for r in recent_days_rows]
            if recent_trade_dates:
                placeholders = ",".join("?" for _ in recent_trade_dates)
                rec3_where = f"trade_date IN ({placeholders})"
                rec3_params = tuple(recent_trade_dates)
            else:
                rec3_where = "1 = 0"
                rec3_params = ()

            all_agg = _sql_agg(conn)
            rec3_agg = _sql_agg(conn, rec3_where, rec3_params)
            fwd_agg = _sql_agg(conn, "is_post_20261217_forward = 1")
            live_fwd_agg = _sql_agg(conn, "observation_mode = 'LIVE_FORWARD_CAPTURED'")
            replay_agg = _sql_agg(conn, "observation_mode = 'POST_CUTOFF_REPLAY'")
            pre_hist_agg = _sql_agg(conn, "observation_mode = 'PRE_CUTOFF_HISTORICAL'")

            sids = [
                str(r["strategy_id"])
                for r in conn.execute("SELECT DISTINCT strategy_id FROM shadow_signals ORDER BY strategy_id").fetchall()
            ]
            per_strategy: Dict[str, Any] = {}
            for sid in sids:
                per_strategy[sid] = {
                    "all": _sql_agg(conn, "strategy_id = ?", (sid,)),
                    "recent_3_trade_days": _sql_agg(conn, f"strategy_id = ? AND {rec3_where}", (sid, *rec3_params)),
                    "forward_post_20261217": _sql_agg(conn, "strategy_id = ? AND is_post_20261217_forward = 1", (sid,)),
                    "live_forward_captured": _sql_agg(conn, "strategy_id = ? AND observation_mode = 'LIVE_FORWARD_CAPTURED'", (sid,)),
                    "post_cutoff_replay": _sql_agg(conn, "strategy_id = ? AND observation_mode = 'POST_CUTOFF_REPLAY'", (sid,)),
                }

            # Concurrent cross-strategy exposure sweep-line (audit-honest telemetry)
            conc_rows = conn.execute(
                """
                SELECT trade_date, signal_ts, exit_ts, status,
                       COALESCE(ordered_shares, shares) AS ord_sh,
                       COALESCE(filled_shares, 0) AS fill_sh
                FROM shadow_signals
                WHERE status != 'EXPIRED_UNFILLED' AND status != 'COST_INVALID'
                ORDER BY trade_date ASC, signal_ts ASC
                """
            ).fetchall()

        events_by_day: Dict[str, List[Tuple[str, int, int]]] = {}
        for cr in conc_rows:
            td = str(cr["trade_date"])
            st_ts = str(cr["signal_ts"])
            ex_ts = str(cr["exit_ts"]) if cr["exit_ts"] else f"{td} 15:05"
            ord_s = int(cr["ord_sh"] or 0)
            fill_s = int(cr["fill_sh"] or 0)
            events_by_day.setdefault(td, []).append((st_ts, ord_s, fill_s))
            events_by_day.setdefault(td, []).append((ex_ts, -ord_s, -fill_s))

        max_conc_ord = 0
        max_conc_fill = 0
        over_base_events = 0
        for td, evs in events_by_day.items():
            # Process exits before new entries at identical timestamps
            evs.sort(key=lambda x: (x[0], 0 if x[1] <= 0 else 1))
            cur_ord = 0
            cur_fill = 0
            idx = 0
            while idx < len(evs):
                cur_ts = evs[idx][0]
                while idx < len(evs) and evs[idx][0] == cur_ts:
                    cur_ord += evs[idx][1]
                    cur_fill += evs[idx][2]
                    idx += 1
                if cur_ord > max_conc_ord:
                    max_conc_ord = cur_ord
                if cur_fill > max_conc_fill:
                    max_conc_fill = cur_fill
                if cur_ord > base_sh or cur_fill > base_sh:
                    over_base_events += 1

        return {
            "base_shares": base_sh,
            "forward_cutoff_date": "2026-12-17",
            "aggregation_mode": "SQL_FULL_TABLE_UNTRUNCATED",
            "portfolio_mode": "INDEPENDENT_PER_STRATEGY_NO_CAPITAL_CONSTRAINT",
            "recent_trade_dates": recent_trade_dates,
            "all": all_agg,
            "recent_3_trade_days": rec3_agg,
            "forward_post_20261217": fwd_agg,
            "live_forward_captured": live_fwd_agg,
            "post_cutoff_replay": replay_agg,
            "pre_cutoff_historical": pre_hist_agg,
            "per_strategy": per_strategy,
            "concurrency_audit": {
                "base_shares": base_sh,
                "max_concurrent_ordered_shares": max_conc_ord,
                "max_concurrent_filled_shares": max_conc_fill,
                "over_base_shares_events": over_base_events,
                "exceeds_base_shares": bool(max_conc_ord > base_sh or max_conc_fill > base_sh),
            },
        }
