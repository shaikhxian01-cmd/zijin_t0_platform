"""SQLite WAL storage layer for OHLCV bars, strategy config, Walk-Forward runs, and T+0 ledger."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from backend.config import AccountCostConfig, DB_PATH, T0StrategyParams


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
                """
            )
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

    def list_ledger_trades(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trade_ledger ORDER BY trade_date DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_ledger_trade(self, trade_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM trade_ledger WHERE id = ?", (int(trade_id),))
        return cur.rowcount > 0
