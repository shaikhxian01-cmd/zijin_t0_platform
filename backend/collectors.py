"""Resilient multi-source historical backfill & live intraday collectors for 601899 and Gold/Copper sector."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from backend.config import (
    ALL_ASSETS,
    ASSET_BY_SECID,
    CORE_SECTOR_LEADERS,
    COPPER_10,
    GOLD_10,
    HS300_ASSET,
    HS300_PROXY_510300,
    HS300_PROXY_159919,
    HS300_PROXY_ASSETS,
    MACRO_ETFS,
    QUOTE_ASSETS,
    TARGET_ASSET,
    AssetMeta,
)
from backend.storage import QuantStorage

logger = logging.getLogger(__name__)
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}


def get_market_session_info(
    now: Optional[datetime] = None,
    observe_end_hhmm: str = "09:40",
    no_new_entry_hhmm: str = "14:30",
    flatten_hhmm: str = "14:52",
) -> Dict[str, Any]:
    """Return current A-share trading session state in Asia/Shanghai time."""
    dt = now.astimezone(SHANGHAI_TZ) if now is not None else datetime.now(SHANGHAI_TZ)
    hhmm = dt.strftime("%H:%M")
    weekday = dt.weekday()  # 0=Mon .. 6=Sun

    if weekday >= 5:
        phase = "CLOSED_WEEKEND"
        label = "休市 (周末)"
        is_live_market = False
    elif hhmm < "09:15":
        phase = "PRE_OPEN"
        label = "盘前准备"
        is_live_market = False
    elif hhmm < "09:30":
        phase = "AUCTION"
        label = "早盘集合竞价"
        is_live_market = True
    elif hhmm < observe_end_hhmm:
        phase = "OPEN_OBSERVE"
        label = f"开盘观察期 ({observe_end_hhmm}前禁开)"
        is_live_market = True
    elif hhmm < "11:30":
        phase = "TRADING_AM"
        label = "早盘连续竞价 (可做T)"
        is_live_market = True
    elif hhmm < "13:00":
        phase = "LUNCH_BREAK"
        label = "午间休市"
        is_live_market = False
    elif hhmm < no_new_entry_hhmm:
        phase = "TRADING_PM"
        label = "午盘连续竞价 (可做T)"
        is_live_market = True
    elif hhmm < flatten_hhmm:
        phase = "NO_NEW_OPEN"
        label = f"尾盘停开期 ({no_new_entry_hhmm}起只平不开)"
        is_live_market = True
    elif hhmm <= "15:00":
        phase = "EOD_FLATTEN"
        label = "尾盘强平还原底仓"
        is_live_market = True
    else:
        phase = "CLOSED"
        label = "已收盘"
        is_live_market = False

    return {
        "now_iso": dt.isoformat(timespec="seconds"),
        "today": dt.strftime("%Y-%m-%d"),
        "hhmm": hhmm,
        "clock_second": int(dt.second),
        "phase": phase,
        "label": label,
        "is_live_market": is_live_market,
        "can_open_t": phase in ("TRADING_AM", "TRADING_PM"),
        "must_flatten": phase == "EOD_FLATTEN",
        "observe_end_hhmm": observe_end_hhmm,
        "no_new_entry_hhmm": no_new_entry_hhmm,
        "flatten_hhmm": flatten_hhmm,
    }


def is_bar_closed(bar_date: str, bar_hhmm: str, timeframe: str, session: Dict[str, Any]) -> bool:
    """Return True strictly when a bar stamped at its end minute (bar_hhmm) has finalized."""
    today_str = str(session.get("today") or "")
    if not bar_date or not today_str:
        return False
    if bar_date < today_str:
        return True
    if bar_date > today_str:
        return False
    phase = str(session.get("phase") or "")
    now_hhmm = str(session.get("hhmm") or "00:00")
    if phase in ("PRE_OPEN", "AUCTION"):
        return False
    if phase in ("CLOSED", "CLOSED_WEEKEND"):
        return bar_hhmm <= "15:00"
    if phase == "LUNCH_BREAK":
        return bar_hhmm <= "11:30"
    # During continuous trading / flatten sessions, a bar stamped HH:MM closes once HH:MM has passed
    return bar_hhmm < now_hhmm


def _attach_intraday_vwap(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compute scale-consistent intraday VWAP from bar typical price ((H+L+C)/3 * volume).
    CRITICAL: Never compute VWAP from unadjusted amount/volume when prices are qfq-adjusted,
    as pre-dividend qfq prices diverge by 2-4% from unadjusted amount/volume!
    Only retain an explicitly provided VWAP (e.g. same-day live trends2) when consistent with close.
    """
    cur_day = None
    cum_tp_vol = 0.0
    cum_vol = 0.0
    for r in rows:
        d = r["trade_date"]
        if d != cur_day:
            cur_day = d
            cum_tp_vol = 0.0
            cum_vol = 0.0
        vol_hands = float(r.get("volume_hands", 0.0) or 0.0)
        tp = (float(r["high"]) + float(r["low"]) + float(r["close"])) / 3.0
        if vol_hands > 0:
            cum_tp_vol += tp * vol_hands
            cum_vol += vol_hands
        tp_vwap = (cum_tp_vol / cum_vol) if cum_vol > 0 else float(r["close"])

        raw_vwap = r.get("vwap")
        if raw_vwap is not None and float(raw_vwap) > 0:
            rv = float(raw_vwap)
            # Only accept external VWAP if within 0.4% of scale-consistent tp_vwap
            if abs(rv / max(1e-6, tp_vwap) - 1.0) <= 0.004:
                r["vwap"] = round(rv, 4)
                continue
        r["vwap"] = round(tp_vwap, 4)
    return rows


def parse_eastmoney_trends(trends: Sequence[str]) -> List[Dict[str, Any]]:
    """Parse Eastmoney trends2 lines into normalized 1m bar dicts (volume in hands)."""
    out: List[Dict[str, Any]] = []
    for line in trends:
        parts = str(line).split(",")
        if len(parts) < 7:
            continue
        ts = parts[0].strip()[:16]
        if len(ts) < 16:
            continue
        hhmm = ts[11:16]
        if hhmm < "09:30" or hhmm > "15:00":
            continue
        try:
            o = float(parts[1])
            c = float(parts[2])
            h = float(parts[3])
            l = float(parts[4])
            vol_hands = float(parts[5])
            amt = float(parts[6])
            avg = float(parts[7]) if len(parts) > 7 and parts[7] else 0.0
        except (TypeError, ValueError):
            continue
        if c <= 0:
            continue
        out.append(
            {
                "ts": ts,
                "trade_date": ts[:10],
                "hhmm": hhmm,
                "open": o if o > 0 else c,
                "high": h if h > 0 else c,
                "low": l if l > 0 else c,
                "close": c,
                "volume_hands": max(0.0, vol_hands),
                "amount": max(0.0, amt),
                "vwap": avg if avg > 0 else None,
            }
        )
    return _attach_intraday_vwap(out)


def resample_1m_to_5m(
    bars_1m: Sequence[Dict[str, Any]],
    drop_unclosed_today: Optional[str] = None,
    session: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate 1m bars into standard A-share 5m bars (09:35..11:30, 13:05..15:00), excluding incomplete buckets."""
    if not bars_1m:
        return []
    df = pd.DataFrame(bars_1m)
    if df.empty:
        return []
    dt = pd.to_datetime(df["ts"])
    # Map 09:30 -> 09:35 and 13:00 -> 13:05 so afternoon open ticks fold cleanly into 13:05 bucket
    mins_from_midnight = dt.dt.hour * 60 + dt.dt.minute
    bucket_min = np.where(
        (mins_from_midnight == 9 * 60 + 30) | (mins_from_midnight == 13 * 60),
        mins_from_midnight + 5,
        ((mins_from_midnight + 4) // 5) * 5,
    )
    bucket_hh = (bucket_min // 60).astype(int)
    bucket_mm = (bucket_min % 60).astype(int)
    df["bucket_hhmm"] = [f"{h:02d}:{m:02d}" for h, m in zip(bucket_hh, bucket_mm)]
    df["bucket_ts"] = df["trade_date"] + " " + df["bucket_hhmm"]

    grouped = (
        df.sort_values("ts")
        .groupby(["trade_date", "bucket_hhmm", "bucket_ts"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume_hands=("volume_hands", "sum"),
            amount=("amount", "sum"),
            vwap=("vwap", "last"),
        )
        .sort_values("bucket_ts")
    )
    if drop_unclosed_today and session is not None:
        keep_mask = [
            not (
                str(r["trade_date"]) == drop_unclosed_today
                and not is_bar_closed(str(r["trade_date"]), str(r["bucket_hhmm"]), "5m", session)
            )
            for _, r in grouped.iterrows()
        ]
        grouped = grouped.loc[keep_mask]
        if grouped.empty:
            return []

    out = [
        {
            "ts": r["bucket_ts"],
            "trade_date": r["trade_date"],
            "hhmm": r["bucket_hhmm"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume_hands": float(r["volume_hands"]),
            "amount": float(r["amount"]),
            "vwap": float(r["vwap"]) if pd.notna(r["vwap"]) and float(r["vwap"]) > 0 else None,
        }
        for _, r in grouped.iterrows()
    ]
    return _attach_intraday_vwap(out)


def parse_sina_commodities(txt: str, gold_weight: float = 0.45) -> Dict[str, Any]:
    """Parse Sina inner/global futures quote feed (AU0, CU0, GC, HG) into live impulse metrics."""
    out: Dict[str, Any] = {
        "au_shfe": None,
        "cu_shfe": None,
        "gc_comex": None,
        "hg_comex": None,
        "au_impulse": None,
        "cu_impulse": None,
        "cmdty_comp": None,
    }
    if not txt:
        return out

    def _f(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    for line in txt.strip().splitlines():
        if '"' not in line:
            continue
        payload = line.split('"', 2)[1].split(",")
        if "hq_str_nf_AU0=" in line and len(payload) > 10:
            px, pre = _f(payload[8]), _f(payload[10])
            if px > 0 and pre > 0:
                out["au_shfe"] = {"secid": "FUT.AU0", "code": "AU0", "name": "沪金连续", "price": round(px, 2), "pct": round((px / pre - 1.0) * 100.0, 2)}
        elif "hq_str_nf_CU0=" in line and len(payload) > 10:
            px, pre = _f(payload[8]), _f(payload[10])
            if px > 0 and pre > 0:
                out["cu_shfe"] = {"secid": "FUT.CU0", "code": "CU0", "name": "沪铜连续", "price": round(px, 0), "pct": round((px / pre - 1.0) * 100.0, 2)}
        elif "hq_str_hf_GC=" in line and len(payload) > 8:
            px, pre = _f(payload[0]), _f(payload[7])
            if px > 0 and pre > 0:
                out["gc_comex"] = {"secid": "FUT.GC", "code": "GC", "name": "COMEX金", "price": round(px, 1), "pct": round((px / pre - 1.0) * 100.0, 2)}
        elif "hq_str_hf_HG=" in line and len(payload) > 8:
            px, pre = _f(payload[0]), _f(payload[7])
            if px > 0 and pre > 0:
                out["hg_comex"] = {"secid": "FUT.HG", "code": "HG", "name": "COMEX铜", "price": round(px, 2), "pct": round((px / pre - 1.0) * 100.0, 2)}

    au_vals = [x["pct"] for x in (out["au_shfe"], out["gc_comex"]) if x is not None]
    cu_vals = [x["pct"] for x in (out["cu_shfe"], out["hg_comex"]) if x is not None]
    if au_vals:
        out["au_impulse"] = round(sum(au_vals) / len(au_vals), 2)
    if cu_vals:
        out["cu_impulse"] = round(sum(cu_vals) / len(cu_vals), 2)
    if out["au_impulse"] is not None and out["cu_impulse"] is not None:
        out["cmdty_comp"] = round(gold_weight * out["au_impulse"] + (1.0 - gold_weight) * out["cu_impulse"], 2)
    elif out["au_impulse"] is not None:
        out["cmdty_comp"] = out["au_impulse"]
    elif out["cu_impulse"] is not None:
        out["cmdty_comp"] = out["cu_impulse"]
    return out


def build_cached_commodities(snaps: Dict[str, Dict[str, Any]], gold_weight: float = 0.45) -> Dict[str, Any]:
    """Reconstruct gold/copper futures telemetry cleanly from cached SQLite snapshots."""
    mapping = [
        ("FUT.AU0", "au_shfe", "沪金连续"),
        ("FUT.CU0", "cu_shfe", "沪铜连续"),
        ("FUT.GC", "gc_comex", "COMEX金"),
        ("FUT.HG", "hg_comex", "COMEX铜"),
    ]
    out: Dict[str, Any] = {
        "au_shfe": None,
        "cu_shfe": None,
        "gc_comex": None,
        "hg_comex": None,
        "au_impulse": None,
        "cu_impulse": None,
        "cmdty_comp": None,
        "updated_at": None,
    }
    upd_list = []
    for secid, key, label in mapping:
        row = snaps.get(secid)
        if row and row.get("last_price") is not None and row.get("day_chg_pct") is not None:
            out[key] = {"name": label, "price": row["last_price"], "pct": round(float(row["day_chg_pct"]), 2)}
            if row.get("updated_at"):
                upd_list.append(str(row["updated_at"]))
    au_vals = [x["pct"] for x in (out["au_shfe"], out["gc_comex"]) if x is not None]
    cu_vals = [x["pct"] for x in (out["cu_shfe"], out["hg_comex"]) if x is not None]
    if au_vals:
        out["au_impulse"] = round(sum(au_vals) / len(au_vals), 2)
    if cu_vals:
        out["cu_impulse"] = round(sum(cu_vals) / len(cu_vals), 2)
    if out["au_impulse"] is not None and out["cu_impulse"] is not None:
        out["cmdty_comp"] = round(gold_weight * out["au_impulse"] + (1.0 - gold_weight) * out["cu_impulse"], 2)
    elif out["au_impulse"] is not None:
        out["cmdty_comp"] = out["au_impulse"]
    elif out["cu_impulse"] is not None:
        out["cmdty_comp"] = out["cu_impulse"]
    if upd_list:
        out["updated_at"] = max(upd_list)
    return out


class MarketDataCollector:
    """Fetches historical & live quotes/bars across Baostock, Eastmoney, and Sina."""

    def __init__(self, storage: QuantStorage, timeout: float = 8.0) -> None:
        self.storage = storage
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)

    # ------------------------------------------------------------------
    # HTTP / API Fetchers
    # ------------------------------------------------------------------
    def fetch_eastmoney_trends(self, secid: str, ndays: int = 1) -> List[Dict[str, Any]]:
        url = "https://push2.eastmoney.com/api/qt/stock/trends2/get"
        params = {
            "secid": secid,
            "ndays": str(ndays),
            "iscr": "0",
            "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
            "ut": "7eea3edcaed734bea9cbfc24409ed989",
        }
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        trends = (data.get("data") or {}).get("trends") or []
        return parse_eastmoney_trends(trends)

    def fetch_eastmoney_klines(
        self, secid: str, klt: int, beg: str = "20240101", lmt: int = 10000
    ) -> List[Dict[str, Any]]:
        """Fetch Eastmoney klines: klt=5/15/60/101. Returns normalized bar dicts."""
        url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        beg_param = "0" if klt < 100 else beg
        params = {
            "secid": secid,
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            "klt": str(klt),
            "fqt": "1",
            "beg": beg_param,
            "end": "20500101",
            "lmt": str(lmt),
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
        }
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        klines = ((resp.json().get("data") or {}).get("klines")) or []
        out: List[Dict[str, Any]] = []
        is_daily = klt >= 100
        for line in klines:
            p = str(line).split(",")
            if len(p) < 6:
                continue
            raw_dt = p[0].strip()
            try:
                o, c, h, l = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                vol_hands = float(p[5])
                amt = float(p[6]) if len(p) > 6 and p[6] else 0.0
            except ValueError:
                continue
            if c <= 0:
                continue
            trade_date = raw_dt[:10]
            hhmm = "15:00" if is_daily else raw_dt[11:16]
            ts = trade_date if is_daily else raw_dt[:16]
            if not is_daily and (hhmm < "09:30" or hhmm > "15:00"):
                continue
            out.append(
                {
                    "ts": ts,
                    "trade_date": trade_date,
                    "hhmm": hhmm,
                    "open": o if o > 0 else c,
                    "high": h if h > 0 else c,
                    "low": l if l > 0 else c,
                    "close": c,
                    "volume_hands": max(0.0, vol_hands),
                    "amount": max(0.0, amt),
                    "vwap": None,
                }
            )
        return out if is_daily else _attach_intraday_vwap(out)

    def fetch_sina_klines(self, sina_symbol: str, scale: int = 5, datalen: int = 1023) -> List[Dict[str, Any]]:
        """Fallback fetcher via Sina Finance JSON endpoint (volume converted shares -> hands)."""
        url = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_s=/CN_MarketDataService.getKLineData"
        params = {"symbol": sina_symbol, "scale": str(scale), "ma": "no", "datalen": str(datalen)}
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        text = resp.text
        match = re.search(r"(\[.*\])", text, flags=re.S)
        if not match:
            return []
        rows = json.loads(match.group(1))
        is_daily = scale >= 240
        out: List[Dict[str, Any]] = []
        for r in rows:
            raw_day = str(r.get("day", "")).strip()
            try:
                o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
                vol_shares = float(r.get("volume", 0.0) or 0.0)
            except (TypeError, ValueError, KeyError):
                continue
            if c <= 0 or not raw_day:
                continue
            trade_date = raw_day[:10]
            hhmm = "15:00" if is_daily else raw_day[11:16]
            ts = trade_date if is_daily else raw_day[:16]
            out.append(
                {
                    "ts": ts,
                    "trade_date": trade_date,
                    "hhmm": hhmm,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume_hands": max(0.0, vol_shares / 100.0),
                    "amount": max(0.0, vol_shares * c),
                    "vwap": None,
                }
            )
        return out if is_daily else _attach_intraday_vwap(out)

    def fetch_baostock_klines(
        self,
        asset: AssetMeta,
        frequency: str,
        start_date: str,
        end_date: str,
    ) -> List[Dict[str, Any]]:
        """Fetch long-history qfq bars from Baostock ('5', '60', or 'd')."""
        import baostock as bs

        is_daily = frequency == "d"
        fields = (
            "date,open,high,low,close,volume,amount"
            if is_daily
            else "date,time,open,high,low,close,volume,amount"
        )
        adjustflag = "3" if asset.group == "BENCHMARK" else "2"
        rs = bs.query_history_k_data_plus(
            asset.bs_code,
            fields,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency,
            adjustflag=adjustflag,
        )
        if rs.error_code != "0":
            logger.warning("Baostock error for %s (%s): %s", asset.code, frequency, rs.error_msg)
            return []

        out: List[Dict[str, Any]] = []
        while rs.next():
            row = rs.get_row_data()
            if not row:
                continue
            try:
                if is_daily:
                    d, o, h, l, c, v, amt = row
                    trade_date = d[:10]
                    hhmm = "15:00"
                    ts = trade_date
                else:
                    d, t_raw, o, h, l, c, v, amt = row
                    trade_date = d[:10]
                    # Baostock minute time is YYYYMMDDHHMMSSsss
                    hhmm = f"{t_raw[8:10]}:{t_raw[10:12]}" if len(t_raw) >= 12 else "15:00"
                    ts = f"{trade_date} {hhmm}"
                o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
                vol_shares = float(v) if v else 0.0
                amt_f = float(amt) if amt else 0.0
            except (ValueError, IndexError):
                continue
            if c_f <= 0:
                continue
            out.append(
                {
                    "ts": ts,
                    "trade_date": trade_date,
                    "hhmm": hhmm,
                    "open": o_f,
                    "high": h_f,
                    "low": l_f,
                    "close": c_f,
                    "volume_hands": max(0.0, vol_shares / 100.0),
                    "amount": max(0.0, amt_f),
                    "vwap": None,
                }
            )
        return out if is_daily else _attach_intraday_vwap(out)

    def fetch_baostock_klines_chunked(
        self,
        asset: AssetMeta,
        frequency: str,
        start_date: str,
        end_date: str,
        chunk_days: int = 180,
        skip_range: Optional[tuple[Optional[str], Optional[str]]] = None,
        on_chunk: Optional[Callable[[List[Dict[str, Any]], str, str], None]] = None,
        coverage_checker: Optional[Callable[[str, str], bool]] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch multi-year Baostock bars in 180-day chunks, checking chunk completeness to avoid silent gaps."""
        s_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        e_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        if s_dt > e_dt:
            return []

        db_min, db_max = skip_range if skip_range else (None, None)
        all_rows: List[Dict[str, Any]] = []
        cur = s_dt
        step_delta = timedelta(days=chunk_days if frequency != "d" else 3650)

        while cur <= e_dt:
            nxt = min(e_dt, cur + step_delta - timedelta(days=1))
            cs = cur.strftime("%Y-%m-%d")
            ce = nxt.strftime("%Y-%m-%d")
            if coverage_checker is not None:
                already_covered = bool(db_max is not None and ce < db_max and coverage_checker(cs, ce))
            else:
                already_covered = bool(
                    db_min is not None and db_max is not None and cs >= db_min and ce < db_max
                )
            if not already_covered:
                rows = self.fetch_baostock_klines(asset, frequency, cs, ce)
                if rows:
                    all_rows.extend(rows)
                    if on_chunk:
                        on_chunk(rows, cs, ce)
            cur = nxt + timedelta(days=1)
        return all_rows

    def fetch_live_quotes(self, assets: Sequence[AssetMeta] = QUOTE_ASSETS) -> List[Dict[str, Any]]:
        """Batch fetch real-time snapshots for Zijin, HS300, Gold10, Copper10, and macro ETFs."""
        secids = ",".join(a.secid for a in assets)
        url = "https://push2.eastmoney.com/api/qt/ulist.np/get"
        params = {
            "fltt": "2",
            "invt": "2",
            "fields": "f2,f3,f5,f6,f10,f12,f14,f20",
            "secids": secids,
        }
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        diff = ((resp.json().get("data") or {}).get("diff")) or []
        out: List[Dict[str, Any]] = []
        for item in diff:
            code = str(item.get("f12", ""))
            price = item.get("f2")
            if not code or price in (None, "-"):
                continue
            try:
                p = float(price)
            except (TypeError, ValueError):
                continue
            if p <= 0:
                continue
            meta = next((a for a in assets if a.code == code), None)
            if meta is None:
                continue
            mcap_raw = item.get("f20")
            mcap_yi = float(mcap_raw) / 1e8 if isinstance(mcap_raw, (int, float)) and mcap_raw > 0 else meta.default_mcap
            chg_raw = item.get("f3")
            vr_raw = item.get("f10")
            out.append(
                {
                    "secid": meta.secid,
                    "code": meta.code,
                    "name": meta.name,
                    "mcap_yi": round(mcap_yi, 2),
                    "last_price": p,
                    "day_chg_pct": float(chg_raw) if isinstance(chg_raw, (int, float)) else None,
                    "vol_ratio": float(vr_raw) if isinstance(vr_raw, (int, float)) else None,
                    "today_vol_hands": float(item.get("f5") or 0.0),
                }
            )
        return out

    def fetch_target_l1_microstructure(self, sina_symbol: str = TARGET_ASSET.sina_symbol) -> Optional[Dict[str, Any]]:
        """
        Fetch live Level-1 bid1/ask1 quote depth & spread/imbalance telemetry (forward live observation only;
        historical OHLCV DB has no L2/order-book depth). Returns None cleanly if unavailable/offline.
        """
        try:
            url = f"https://hq.sinajs.cn/list={sina_symbol}"
            resp = self.session.get(
                url,
                headers={"Referer": "https://finance.sina.com.cn", "User-Agent": DEFAULT_HEADERS["User-Agent"]},
                timeout=min(3.0, self.timeout),
            )
            resp.encoding = "gbk"
            if '"' not in resp.text:
                return None
            parts = resp.text.split('"')[1].split(",")
            if len(parts) < 22:
                return None
            bid1_vol = float(parts[10])
            bid1_px = float(parts[11])
            ask1_vol = float(parts[20])
            ask1_px = float(parts[21])
            if bid1_px <= 0 or ask1_px <= 0 or ask1_px < bid1_px:
                return None
            mid = 0.5 * (bid1_px + ask1_px)
            spread_bps = ((ask1_px - bid1_px) / mid) * 10000.0 if mid > 0 else 0.0
            tot_l1 = bid1_vol + ask1_vol
            imb = ((bid1_vol - ask1_vol) / tot_l1) if tot_l1 > 0 else 0.0
            return {
                "provenance": "FORWARD_LIVE_L1_ONLY_NO_HISTORICAL_L2",
                "ts": datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds"),
                "bid1_px": round(bid1_px, 3),
                "ask1_px": round(ask1_px, 3),
                "bid1_vol": int(bid1_vol),
                "ask1_vol": int(ask1_vol),
                "spread_bps": round(spread_bps, 2),
                "l1_imbalance": round(imb, 4),
            }
        except Exception:
            return None

    def fetch_live_commodities(self, gold_weight: float = 0.45) -> Dict[str, Any]:
        """Fetch live SHFE Au/Cu & COMEX Gold/Copper futures from Sina quote feed."""
        url = "https://hq.sinajs.cn/list=nf_AU0,nf_CU0,hf_GC,hf_HG"
        resp = self.session.get(
            url,
            headers={"Referer": "https://finance.sina.com.cn", "User-Agent": DEFAULT_HEADERS["User-Agent"]},
            timeout=min(4.0, self.timeout),
        )
        resp.encoding = "gbk"
        return parse_sina_commodities(resp.text, gold_weight=gold_weight)

    # ------------------------------------------------------------------
    # Orchestrated Backfill & Live Sync
    # ------------------------------------------------------------------
    def backfill_history(
        self,
        months: int = 0,
        include_sector_5m: bool = True,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Backfill real historical bars into SQLite.
        - months == 0 (full history): 5m from 2019-01-01 ~ today (~7-8 years), 1d from 2016-01-01 ~ today (~10+ years).
        - Uses 180-day chunking for Baostock 5m so zero bars are truncated, skipping already-archived interior chunks.
        """
        end_dt = datetime.now(SHANGHAI_TZ).date()
        if months <= 0:
            start_5m_str = "2019-01-01"
            start_1d_str = "2016-01-01"
            beg_compact = "20160101"
        else:
            start_dt = end_dt - timedelta(days=int(months * 31))
            start_5m_str = start_dt.strftime("%Y-%m-%d")
            start_1d_str = start_dt.strftime("%Y-%m-%d")
            beg_compact = start_dt.strftime("%Y%m%d")

        end_str = end_dt.strftime("%Y-%m-%d")
        daily_assets = [*ALL_ASSETS, *HS300_PROXY_ASSETS]
        sector_assets = (
            [HS300_ASSET, *HS300_PROXY_ASSETS, *GOLD_10, *COPPER_10]
            if include_sector_5m
            else [HS300_ASSET, *HS300_PROXY_ASSETS]
        )
        tasks_total = 2 + len(daily_assets) + len(sector_assets)
        step = 0
        summary: Dict[str, Any] = {
            "start_date": start_5m_str,
            "end_date": end_str,
            "target_5m": 0,
            "target_1m": 0,
            "daily_bars": 0,
            "sector_5m_bars": 0,
            "errors": [],
        }

        def report(msg: str) -> None:
            if progress_cb:
                progress_cb(msg, step, tasks_total)

        bs_logged_in = False
        try:
            import baostock as bs

            lg = bs.login()
            bs_logged_in = lg.error_code == "0"
        except Exception as exc:
            summary["errors"].append(f"baostock login: {exc}")

        session_now = get_market_session_info()
        try:
            # 1. Target 601899 full multi-year 5m history (chunked 180d at a time)
            step += 1
            report(f"回补紫金矿业 5m 全量分钟线 ({start_5m_str} ~ {end_str})...")
            d0_5m, d1_5m, cnt_5m = self.storage.get_asset_span(TARGET_ASSET.secid, "5m")
            skip_5m = (d0_5m, d1_5m) if cnt_5m > 100 else None
            inserted_5m = 0
            if bs_logged_in:
                def _save_target_chunk(rows: List[Dict[str, Any]], cs: str, ce: str) -> None:
                    nonlocal inserted_5m
                    inserted_5m += self.storage.upsert_bars(TARGET_ASSET.secid, "5m", rows, source="backfill")
                    report(f"紫金 5m 已入库 {cs} ~ {ce} (+{len(rows)}根)")

                self.fetch_baostock_klines_chunked(
                    TARGET_ASSET, "5", start_5m_str, end_str,
                    chunk_days=180, skip_range=skip_5m, on_chunk=_save_target_chunk,
                    coverage_checker=lambda cs, ce: self.storage.is_chunk_covered(TARGET_ASSET.secid, "5m", cs, ce),
                )
            if inserted_5m == 0 and cnt_5m < 200:
                try:
                    em_5m = self.fetch_eastmoney_klines(TARGET_ASSET.secid, 5, beg_compact, 10000)
                    inserted_5m += self.storage.upsert_bars(TARGET_ASSET.secid, "5m", em_5m, source="backfill_em")
                except Exception as exc:
                    summary["errors"].append(f"601899 EM 5m: {exc}")
                if inserted_5m == 0:
                    try:
                        sina_5m = self.fetch_sina_klines(TARGET_ASSET.sina_symbol, 5, 1023)
                        inserted_5m += self.storage.upsert_bars(TARGET_ASSET.secid, "5m", sina_5m, source="backfill_sina")
                    except Exception as exc:
                        summary["errors"].append(f"601899 Sina 5m: {exc}")
            summary["target_5m"] = inserted_5m

            # 2. Target & sector recent 5-day 1m bars + resample into 5m (excluding unclosed live tail)
            step += 1
            report("拉取紫金及核心金铜股近5日 1m 分钟线...")
            for asset in [TARGET_ASSET, HS300_ASSET, *CORE_SECTOR_LEADERS]:
                try:
                    bars_1m = self.fetch_eastmoney_trends(asset.secid, ndays=5)
                    n1 = self.storage.upsert_bars(asset.secid, "1m", bars_1m, source="eastmoney_1m")
                    if asset.secid == TARGET_ASSET.secid:
                        summary["target_1m"] += n1
                    bars_5m_recent = resample_1m_to_5m(
                        bars_1m, drop_unclosed_today=session_now["today"], session=session_now
                    )
                    self.storage.upsert_bars(asset.secid, "5m", bars_5m_recent, source="resample_1m")
                except Exception as exc:
                    summary["errors"].append(f"{asset.code} 1m: {exc}")

            # 3. Daily 1d bars for all tracked assets + HS300 ETF proxies (full multi-year history)
            for asset in daily_assets:
                step += 1
                report(f"回补日线 {asset.name} ({asset.code})...")
                d0_1d, d1_1d, cnt_1d = self.storage.get_asset_span(asset.secid, "1d")
                skip_1d = (d0_1d, d1_1d) if cnt_1d > 100 else None
                d_bars: List[Dict[str, Any]] = []
                if bs_logged_in:
                    try:
                        d_bars = self.fetch_baostock_klines_chunked(
                            asset, "d", start_1d_str, end_str, chunk_days=3650, skip_range=skip_1d,
                            coverage_checker=lambda cs, ce, _sid=asset.secid: self.storage.is_chunk_covered(_sid, "1d", cs, ce),
                        )
                    except Exception as exc:
                        logger.warning("Daily baostock backfill failed for %s: %s", asset.code, exc)
                        summary["errors"].append(f"{asset.code} 1d bs: {exc}")
                        d_bars = []
                if not d_bars and cnt_1d < 20:
                    try:
                        d_bars = self.fetch_eastmoney_klines(asset.secid, 101, beg_compact, 5000)
                    except Exception as exc:
                        summary["errors"].append(f"{asset.code} 1d: {exc}")
                summary["daily_bars"] += self.storage.upsert_bars(asset.secid, "1d", d_bars, source="backfill")

            # 4. Sector 5m history for intraday sector-divergence backtest (chunked)
            for asset in sector_assets:
                step += 1
                report(f"回补板块 5m {asset.name} ({asset.code})...")
                s0, s1, scnt = self.storage.get_asset_span(asset.secid, "5m")
                skip_s = (s0, s1) if scnt > 100 else None
                if bs_logged_in and asset.group != "BENCHMARK":
                    try:
                        def _save_sec_chunk(
                            rows: List[Dict[str, Any]], _cs: str, _ce: str, _secid: str = asset.secid
                        ) -> None:
                            summary["sector_5m_bars"] += self.storage.upsert_bars(_secid, "5m", rows, source="backfill")

                        self.fetch_baostock_klines_chunked(
                            asset, "5", start_5m_str, end_str,
                            chunk_days=180, skip_range=skip_s, on_chunk=_save_sec_chunk,
                            coverage_checker=lambda cs, ce, _sid=asset.secid: self.storage.is_chunk_covered(_sid, "5m", cs, ce),
                        )
                    except Exception as exc:
                        logger.warning("Sector 5m baostock backfill failed for %s: %s", asset.code, exc)
                        summary["errors"].append(f"{asset.code} 5m bs: {exc}")
                if scnt < 50:
                    try:
                        s_bars = self.fetch_eastmoney_klines(asset.secid, 5, beg_compact, 10000)
                        if len(s_bars) < 50:
                            s_bars = self.fetch_sina_klines(asset.sina_symbol, 5, 1023)
                        summary["sector_5m_bars"] += self.storage.upsert_bars(asset.secid, "5m", s_bars, source="backfill")
                    except Exception as exc:
                        summary["errors"].append(f"{asset.code} 5m: {exc}")
        finally:
            if bs_logged_in:
                try:
                    import baostock as bs

                    bs.logout()
                except Exception:
                    pass

        report("回补完成")
        summary["coverage"] = self.storage.get_coverage_stats(TARGET_ASSET.secid)
        summary["coverage_audit"] = self.storage.get_coverage_audit(TARGET_ASSET.secid)
        return summary

    def sync_live_tick(self) -> Dict[str, Any]:
        """Pull live quotes, gold/copper commodities, and today's 1m bars for 601899 & core leaders."""
        session = get_market_session_info()
        today_str = session["today"]
        quotes_updated = 0
        commodities_updated = 0
        bars_1m_updated = 0
        latest_bar_date: Optional[str] = None
        errors: List[str] = []

        try:
            snaps = self.fetch_live_quotes(QUOTE_ASSETS)
            if snaps:
                self.storage.upsert_asset_snapshots(snaps)
                quotes_updated = len(snaps)
        except Exception as exc:
            errors.append(f"quotes: {exc}")

        l1_telemetry = self.fetch_target_l1_microstructure(TARGET_ASSET.sina_symbol)

        try:
            cmd = self.fetch_live_commodities()
            cmd_snaps = []
            for key in ("au_shfe", "cu_shfe", "gc_comex", "hg_comex"):
                item = cmd.get(key)
                if item:
                    cmd_snaps.append(
                        {
                            "secid": item["secid"],
                            "code": item["code"],
                            "name": item["name"],
                            "mcap_yi": 0.0,
                            "last_price": item["price"],
                            "day_chg_pct": item["pct"],
                            "vol_ratio": None,
                        }
                    )
            if cmd_snaps:
                self.storage.upsert_asset_snapshots(cmd_snaps)
                commodities_updated = len(cmd_snaps)
        except Exception as exc:
            errors.append(f"commodities: {exc}")

        # Parallel fetch 1m trends for target + HS300 + top 10 gold/copper leaders
        watch_list = [TARGET_ASSET, HS300_ASSET, *CORE_SECTOR_LEADERS]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(self.fetch_eastmoney_trends, a.secid, 1): a for a in watch_list}
            for fut in as_completed(futs):
                asset = futs[fut]
                try:
                    bars = fut.result()
                    if not bars:
                        continue
                    bar_date = bars[-1]["trade_date"]
                    if asset.secid == TARGET_ASSET.secid:
                        latest_bar_date = bar_date
                    # Strict guard: do not label yesterday's bars as today if before 09:30
                    if session["phase"] in ("PRE_OPEN", "AUCTION") and bar_date < today_str:
                        self.storage.upsert_bars(asset.secid, "1m", bars, source="archive_prev")
                        continue
                    cnt = self.storage.upsert_bars(asset.secid, "1m", bars, source="live_1m")
                    # Never persist still-forming incomplete 5m bucket during live continuous trading
                    bars_5m = resample_1m_to_5m(bars, drop_unclosed_today=today_str, session=session)
                    if bars_5m:
                        self.storage.upsert_bars(asset.secid, "5m", bars_5m, source="live_resample")
                    if asset.secid == TARGET_ASSET.secid:
                        bars_1m_updated = cnt
                except Exception as exc:
                    errors.append(f"{asset.code} 1m: {exc}")

        return {
            "session": session,
            "quotes_updated": quotes_updated,
            "commodities_updated": commodities_updated,
            "bars_1m_updated": bars_1m_updated,
            "latest_bar_date": latest_bar_date,
            "is_today_live": latest_bar_date == today_str,
            "l1_microstructure": l1_telemetry,
            "errors": errors,
        }


def build_synced_sector_series(
    storage: QuantStorage,
    target_df: pd.DataFrame,
    timeframe: str,
    gold_weight: float = 0.45,
    min_coverage_ratio: float = 0.5,
) -> pd.DataFrame:
    """
    Align leak-free equal-weight Gold10+Copper10 intraday % return and HS300 % return onto target_df timestamps.
    - Uses deterministic point-in-time equal weights (never live future market caps).
    - Requires constituent presence near each trading day's opening baseline timestamp.
    - Enforces minimum constituent coverage ratio (default >= 50%, i.e. >=5/10 stocks per active group).
    """
    empty_cols = ["ts", "sector_ret", "hs300_ret", "sector_available", "hs300_available", "hs300_source"]
    if target_df.empty:
        out_empty = pd.DataFrame(columns=empty_cols)
        out_empty.attrs["sector_meta"] = {
            "method": "equal_weight",
            "min_coverage_ratio": min_coverage_ratio,
            "coverage_pct": 0.0,
            "gold_active_median": 0,
            "copper_active_median": 0,
        }
        return out_empty

    start_date = str(target_df["trade_date"].iloc[0])
    end_date = str(target_df["trade_date"].iloc[-1])
    target_index = pd.Index(target_df["ts"].tolist(), name="ts")
    target_dates = pd.Series(target_df["trade_date"].values, index=target_index)

    # Second earliest timestamp per day in target_df: constituent must start on/before this bar to share morning baseline
    day_ts_rank = target_df.groupby("trade_date").cumcount()
    day_open_cutoff = (
        target_df.loc[day_ts_rank <= 1]
        .groupby("trade_date")["ts"]
        .max()
        .to_dict()
    )

    def _intraday_ret_series(asset: AssetMeta) -> Optional[pd.Series]:
        df = storage.load_bars(asset.secid, timeframe, start_date=start_date, end_date=end_date)
        if df.empty:
            return None
        df = df[["ts", "trade_date", "close"]].drop_duplicates(subset=["ts"]).sort_values("ts").copy()
        first_ts_per_day = df.groupby("trade_date")["ts"].transform("first")
        cutoff_series = df["trade_date"].map(day_open_cutoff)
        valid_day_open = first_ts_per_day <= cutoff_series
        df = df.loc[valid_day_open].copy()
        if df.empty:
            return None
        day_open_ref = df.groupby("trade_date")["close"].transform("first")
        df["ret"] = np.where(day_open_ref > 0, (df["close"] / day_open_ref - 1.0) * 100.0, np.nan)
        return df.set_index("ts")["ret"]

    def _group_equal_ret(group_assets: Sequence[AssetMeta]) -> tuple[Optional[pd.Series], pd.Series]:
        ret_sum = pd.Series(0.0, index=target_index, dtype=float)
        active_cnt = pd.Series(0, index=target_index, dtype=int)
        min_required = max(1, int(np.ceil(len(group_assets) * min_coverage_ratio)))

        for asset in group_assets:
            s = _intraday_ret_series(asset)
            if s is None or s.empty:
                continue
            aligned = s.reindex(target_index)
            # Forward-fill strictly within the same trade_date (never cross overnight)
            aligned = aligned.groupby(target_dates).ffill()
            valid = aligned.notna()
            ret_sum[valid] += aligned[valid]
            active_cnt[valid] += 1

        if int(active_cnt.max()) < min_required:
            return None, active_cnt
        out = pd.Series(np.nan, index=target_index, dtype=float)
        mask = active_cnt >= min_required
        out[mask] = ret_sum[mask] / active_cnt[mask].astype(float)
        return out, active_cnt

    def _align_hs300_ret(asset: AssetMeta) -> Optional[pd.Series]:
        s = _intraday_ret_series(asset)
        if s is None or s.empty:
            return None
        return s.reindex(target_index).groupby(target_dates).ffill()

    hs_idx_ret = _align_hs300_ret(HS300_ASSET)
    hs_510300_ret = _align_hs300_ret(HS300_PROXY_510300)
    hs_159919_ret = _align_hs300_ret(HS300_PROXY_159919)

    hs_ret = pd.Series(np.nan, index=target_index, dtype=float)
    hs_source = pd.Series("missing", index=target_index, dtype=object)

    # Strict tier precedence per bar/day (intraday % return from same-day open; never mix price levels)
    for tier_name, tier_series in (
        ("index_000300", hs_idx_ret),
        ("etf_510300", hs_510300_ret),
        ("etf_159919", hs_159919_ret),
    ):
        if tier_series is None:
            continue
        # Only fill trade_dates not already provided by a higher-precedence benchmark tier
        existing_days = set(target_dates.loc[hs_ret.notna()].astype(str).tolist())
        fill_mask = tier_series.notna() & (~target_dates.astype(str).isin(existing_days))
        if bool(fill_mask.any()):
            hs_ret[fill_mask] = tier_series[fill_mask]
            hs_source[fill_mask] = tier_name

    def _audit_overlap(proxy_series: Optional[pd.Series], label: str) -> Optional[Dict[str, Any]]:
        if hs_idx_ret is None or proxy_series is None:
            return None
        both_m = hs_idx_ret.notna() & proxy_series.notna()
        n_bars = int(both_m.sum())
        if n_bars < 20:
            return None
        a_s = hs_idx_ret[both_m].astype(float)
        b_s = proxy_series[both_m].astype(float)
        std_ok = float(a_s.std()) > 1e-9 and float(b_s.std()) > 1e-9
        corr = float(a_s.corr(b_s)) if std_ok else 0.0
        med_diff = float((a_s - b_s).abs().median())
        return {
            "proxy": label,
            "overlap_bars": n_bars,
            "intraday_corr": round(corr, 5),
            "median_abs_diff_pct": round(med_diff, 4),
        }

    proxy_overlaps = [
        o
        for o in (
            _audit_overlap(hs_510300_ret, "1.510300"),
            _audit_overlap(hs_159919_ret, "0.159919"),
        )
        if o is not None
    ]

    gold_ret, gold_cnt = _group_equal_ret(GOLD_10)
    copper_ret, copper_cnt = _group_equal_ret(COPPER_10)

    if gold_ret is not None and copper_ret is not None:
        both = gold_ret.notna() & copper_ret.notna()
        sector_ret = pd.Series(np.nan, index=target_index, dtype=float)
        sector_ret[both] = gold_weight * gold_ret[both] + (1.0 - gold_weight) * copper_ret[both]
        only_gold = gold_ret.notna() & copper_ret.isna()
        only_copper = copper_ret.notna() & gold_ret.isna()
        sector_ret[only_gold] = gold_ret[only_gold]
        sector_ret[only_copper] = copper_ret[only_copper]
    elif gold_ret is not None:
        sector_ret = gold_ret
    elif copper_ret is not None:
        sector_ret = copper_ret
    else:
        sector_ret = pd.Series(np.nan, index=target_index, dtype=float)

    avail = sector_ret.notna()
    hs_avail = hs_ret.notna()
    total_days = int(target_dates.nunique())
    idx_days = int(target_dates.loc[hs_source == "index_000300"].nunique())
    p510_days = int(target_dates.loc[hs_source == "etf_510300"].nunique())
    p159_days = int(target_dates.loc[hs_source == "etf_159919"].nunique())
    covered_days = idx_days + p510_days + p159_days
    hs_cov_pct = round(float(hs_avail.mean() * 100.0), 2) if len(target_index) else 0.0
    # Audit multi-year 1d proxy tracking stability by calendar year when both index and proxy 1d exist in DB
    yearly_stability: List[Dict[str, Any]] = []
    idx_1d = storage.load_bars(HS300_ASSET.secid, "1d")
    if not idx_1d.empty:
        idx_1d_c = idx_1d[["trade_date", "close"]].drop_duplicates("trade_date").sort_values("trade_date")
        idx_1d_c["idx_ret"] = idx_1d_c["close"].astype(float).pct_change() * 100.0
        for px_asset in (HS300_PROXY_510300, HS300_PROXY_159919):
            px_1d = storage.load_bars(px_asset.secid, "1d")
            if px_1d.empty:
                continue
            px_1d_c = px_1d[["trade_date", "close"]].drop_duplicates("trade_date").sort_values("trade_date")
            px_1d_c["px_ret"] = px_1d_c["close"].astype(float).pct_change() * 100.0
            merged = idx_1d_c.merge(px_1d_c, on="trade_date", how="inner").dropna()
            if len(merged) < 20:
                continue
            merged["yr"] = merged["trade_date"].astype(str).str[:4]
            yr_rows = []
            for yr, grp in merged.groupby("yr"):
                if len(grp) < 15:
                    continue
                corr_y = float(grp["idx_ret"].corr(grp["px_ret"])) if float(grp["idx_ret"].std()) > 1e-9 else 0.0
                td_med = float((grp["px_ret"] - grp["idx_ret"]).abs().median())
                yr_rows.append({"year": str(yr), "days": int(len(grp)), "corr": round(corr_y, 5), "med_abs_diff_pct": round(td_med, 4)})
            if yr_rows:
                yearly_stability.append({"proxy": px_asset.secid, "years": yr_rows})

    hs_daily_src = (
        pd.Series(hs_source.values, index=target_dates.values)
        .groupby(level=0)
        .first()
        .to_dict()
    )
    # Use explicit UNAVAILABLE tag for dates lacking HS300/ETF bars (never masquerade missing as 0.0)
    hs_daily_src = {str(k): ("UNAVAILABLE" if v == "missing" else str(v)) for k, v in hs_daily_src.items()}

    hs_audit = {
        "total_days": total_days,
        "covered_days": covered_days,
        "coverage_pct": hs_cov_pct,
        "index_000300_days": idx_days,
        "proxy_510300_days": p510_days,
        "proxy_159919_days": p159_days,
        "missing_days": total_days - covered_days,
        "proxy_overlaps": proxy_overlaps,
        "yearly_1d_stability": yearly_stability,
        "daily_source_sample": dict(list(hs_daily_src.items())[:10]),
        "proxy_note": (
            "代理ETF严格按同日开盘起涨跌幅对齐且绝不混用绝对价格口径；"
            "无基准数据日期保持 hs300_ret=NaN 且 hs300_available=False 自动旁路，绝不写入0值伪装平盘"
        ),
    }
    res = pd.DataFrame(
        {
            "ts": target_index.values,
            "sector_ret": sector_ret.fillna(0.0).values,
            "hs300_ret": hs_ret.values,
            "sector_available": avail.values,
            "hs300_available": hs_avail.values,
            "hs300_source": hs_source.replace({"missing": "UNAVAILABLE"}).values,
        }
    )
    res.attrs["sector_meta"] = {
        "method": "equal_weight_v2_p50_hs300_proxy",
        "min_coverage_ratio": min_coverage_ratio,
        "coverage_pct": round(float(avail.mean() * 100.0), 2) if len(res) else 0.0,
        "hs300_coverage_pct": hs_cov_pct,
        "hs300_audit": hs_audit,
        "gold_active_median": int(gold_cnt.median()) if len(gold_cnt) else 0,
        "copper_active_median": int(copper_cnt.median()) if len(copper_cnt) else 0,
    }
    return res
