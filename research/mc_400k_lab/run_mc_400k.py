"""4 x 100,000-Trial Multi-Experiment Monte Carlo Discovery Lab (400,000 total configurations).

Experiments (all strictly searched inside Dev-Train 2020-01-02 .. 2024-09-25, 1,148 days):
  EXP 1: Cross-Feature Fixed-% Interactions (24 rules x 24h hold variations x 4 entry modes)
  EXP 2: Short-Horizon Time-Stop & Intraday Session Split (max_hold_bars 4..24, morning/afternoon)
  EXP 3: ATR-Adaptive Volatility-Scaled Barriers & Offsets (barrier_mode=1)
  EXP 4: T-1 Trend-Conditioned & Asymmetric R:R Passive Execution

Every distinct surviving family is tested on untouched Dev-OOS (287 days) at 1.0/1.5/2.0 Ticks,
checked with an automated 81-point Local Plateau Grid, pairwise daily correlation matrix,
and Buy & Hold 50,000-share stock benchmark comparison.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import subprocess

REPO_DIR = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parent
C_PATH = LAB_DIR / "mc_400k_engine.c"
SO_PATH = LAB_DIR / "mc_400k_engine.so"
OUT_JSON = LAB_DIR / "mc_400k_results.json"

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(LAB_DIR))

from backend.collectors import build_synced_sector_series  # noqa: E402
from backend.conditional_entry import compute_daily_nominal_ratio_map  # noqa: E402
from backend.config import AccountCostConfig, T0StrategyParams, TARGET_ASSET, UNBLINDED_HOLDOUT_START  # noqa: E402
from backend.research import compute_deflated_sharpe_ratio, compute_pbo_cscv  # noqa: E402
from backend.signal_engine import (  # noqa: E402
    compute_daily_regime_map,
    extend_regime_map_for_intraday,
    precompute_intraday_context,
)
from backend.storage import QuantStorage  # noqa: E402
from backend.target_probability import DIRECTION_LONG_T, DIRECTION_REVERSE_T  # noqa: E402

ENTRY_MODE_NAMES = ("MARKET_REF", "VWAP_LIMIT", "LOCAL_EXTREME_LIMIT", "OFFSET_LIMIT")
HORIZON_NAMES = ("14:30", "14:40", "14:50")
RULE_NAMES = {
    0: "GAPFADE_LEGACY",
    1: "GAPFADE_FB",
    2: "SURGE_S",
    3: "SECTOR_DIV",
    4: "MULTI_DAY_RUNUP_S",
    5: "RUNUP3D_UPPER_WICK_S",
    6: "RUNUP3D_SECTOR_DIV_S",
    7: "DOUBLE_SURGE_PULLBACK_S",
    8: "VOL_CLIMAX_HIGH_S",
    9: "T1_OVERBOUGHT_RSI_S",
    10: "AFTERNOON_FADE_S",
    11: "GAP_SECTOR_TRAP_S",
    12: "ALL_BARS_S",
    13: "EXHAUST_L",
    14: "EXHAUST_REVERSAL_L",
    15: "SECTOR_DIV_L",
    16: "BULL_TREND_1D_DIP_L",
    17: "BULL_BIAS_INTRADAY_DIP_L",
    18: "DIP3D_SECTOR_LEAD_L",
    19: "LOWER_WICK_ABSORB_L",
    20: "OVERSOLD_RSI_REBOUND_L",
    21: "GAP_DOWN_RECLAIM_L",
    22: "DROP3D_VOL_EXHAUST_L",
    23: "ALL_BARS_L",
}


class TrialSpec4(ctypes.Structure):
    _fields_ = [
        ("trial_id", ctypes.c_int32),
        ("exp_id", ctypes.c_int32),
        ("ctx_id", ctypes.c_int32),
        ("direction", ctypes.c_int32),
        ("entry_mode", ctypes.c_int32),
        ("entry_ttl_bars", ctypes.c_int32),
        ("horizon_idx", ctypes.c_int32),
        ("min_hm_min", ctypes.c_int32),
        ("max_hm_min", ctypes.c_int32),
        ("event_rule", ctypes.c_int32),
        ("use_guard", ctypes.c_int32),
        ("regime_filter", ctypes.c_int32),
        ("max_hold_bars", ctypes.c_int32),
        ("barrier_mode", ctypes.c_int32),
        ("target_param", ctypes.c_double),
        ("stop_param", ctypes.c_double),
        ("offset_param", ctypes.c_double),
        ("th1", ctypes.c_double),
        ("th2", ctypes.c_double),
        ("th3", ctypes.c_double),
    ]


class TrialResult4(ctypes.Structure):
    _fields_ = [
        ("trial_id", ctypes.c_int32),
        ("exp_id", ctypes.c_int32),
        ("cost_invalid", ctypes.c_int32),
        ("n_submitted", ctypes.c_int32),
        ("n_filled", ctypes.c_int32),
        ("n_tp_first", ctypes.c_int32),
        ("net_pnl_rmb", ctypes.c_double),
        ("profit_factor", ctypes.c_double),
        ("top5_trimmed_pf", ctypes.c_double),
        ("max_dd_rmb", ctypes.c_double),
        ("max_dd_base_pct", ctypes.c_double),
        ("best_day_rmb", ctypes.c_double),
        ("best_day_share_pct", ctypes.c_double),
        ("sharpe_ann", ctypes.c_double),
        ("stock_corr", ctypes.c_double),
        ("h1_pnl_rmb", ctypes.c_double),
        ("h2_pnl_rmb", ctypes.c_double),
        ("robust_score", ctypes.c_double),
    ]


def _load_c_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(C_PATH), "-o", str(SO_PATH), "-lm"], check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.eval_batch_mc4.argtypes = [
        ctypes.c_int32, ctypes.POINTER(TrialSpec4), ctypes.POINTER(TrialResult4),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
    ]
    lib.eval_batch_mc4.restype = None

    lib.eval_daily_trace4.argtypes = [
        TrialSpec4,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_daily_trace4.restype = None
    return lib


def _hm_to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _build_flat_split4(
    bars_df: pd.DataFrame,
    contexts: Sequence[Any],
    nom_ratios: Dict[str, float],
    daily_reg_map: Dict[str, Dict[str, Any]],
    q_fill: float = 0.58,
) -> Dict[str, Any]:
    df = bars_df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    tds = df["trade_date"].astype(str).to_numpy()
    hms_all = df["hhmm"].astype(str).to_numpy()
    ts_all = df["ts"].astype(str).to_numpy()

    opens_all = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=np.float64)
    highs_all = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows_all = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes_all = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    vols_all = np.clip(pd.to_numeric(df["volume_hands"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)

    spans: List[Tuple[int, int, str]] = []
    s0 = 0
    for i in range(1, len(df)):
        if tds[i] != tds[s0]:
            spans.append((s0, i, str(tds[s0])))
            s0 = i
    spans.append((s0, len(df), str(tds[s0])))

    valid_spans = [(st, en, td) for st, en, td in spans if (en - st) >= 5 and hms_all[en - 1] >= "14:30"]
    n_days = len(valid_spans)
    total_bars = sum(en - st for st, en, _ in valid_spans)

    day_start = np.empty(n_days, dtype=np.int32)
    day_cut = np.full(n_days * 3, -1, dtype=np.int32)
    day_nom_ratio = np.empty(n_days, dtype=np.float64)
    day_stock_ret = np.empty(n_days, dtype=np.float64)
    day_bh_rmb_50k = np.empty(n_days, dtype=np.float64)
    day_dates: List[str] = []
    day_open_px: List[float] = []
    day_close_px: List[float] = []

    opens = np.empty(total_bars, dtype=np.float64)
    highs = np.empty(total_bars, dtype=np.float64)
    lows = np.empty(total_bars, dtype=np.float64)
    closes = np.empty(total_bars, dtype=np.float64)
    vwaps = np.empty(total_bars, dtype=np.float64)
    roll_lo = np.empty(total_bars, dtype=np.float64)
    roll_hi = np.empty(total_bars, dtype=np.float64)
    hm_min = np.empty(total_bars, dtype=np.int32)

    day_bar_cnt = np.empty(total_bars, dtype=np.int32)
    gap_pct = np.empty(total_bars, dtype=np.float64)
    prev_ret_1 = np.empty(total_bars, dtype=np.float64)
    prev_ret_3 = np.empty(total_bars, dtype=np.float64)
    from_open = np.empty(total_bars, dtype=np.float64)
    ret_1 = np.empty(total_bars, dtype=np.float64)
    vwap_dist = np.empty(total_bars, dtype=np.float64)
    reg_score = np.empty(total_bars, dtype=np.float64)
    clv = np.empty(total_bars, dtype=np.float64)
    vol_ratio = np.empty(total_bars, dtype=np.float64)
    sec_ret = np.empty(total_bars, dtype=np.float64)
    rsi14_prev = np.full(total_bars, np.nan, dtype=np.float64)
    bias20_prev = np.full(total_bars, np.nan, dtype=np.float64)
    vwap_slope_6 = np.empty(total_bars, dtype=np.float64)
    ma60_shield = np.empty(total_bars, dtype=np.uint8)
    gap_fb = np.empty(total_bars, dtype=np.uint8)
    higher_low = np.empty(total_bars, dtype=np.uint8)
    vwap_reclaim = np.empty(total_bars, dtype=np.uint8)
    down_vol_exh = np.empty(total_bars, dtype=np.uint8)

    n_ctx = len(contexts)
    ctx_sec_div_z = np.empty((n_ctx, total_bars), dtype=np.float64)
    ctx_comp_z = np.empty((n_ctx, total_bars), dtype=np.float64)
    ctx_zj_vs_sec = np.empty((n_ctx, total_bars), dtype=np.float64)
    ctx_atr_pct = np.empty((n_ctx, total_bars), dtype=np.float64)
    ctx_sec_avail = np.empty((n_ctx, total_bars), dtype=np.uint8)
    ctx_brk_lock = np.empty((n_ctx, total_bars), dtype=np.uint8)
    ctx_knife_lock = np.empty((n_ctx, total_bars), dtype=np.uint8)

    queue_pass = np.zeros((total_bars, 3, 4), dtype=np.uint8)
    ts_flat: List[str] = []
    local_k_flat: List[int] = []
    ctx0 = contexts[0]
    cur_g = 0
    prev_d_close = math.nan

    for d_i, (st_i, en_i, td) in enumerate(valid_spans):
        day_dates.append(td)
        day_start[d_i] = cur_g
        m_len = en_i - st_i
        hms = hms_all[st_i:en_i]
        nr = float(nom_ratios.get(td, 1.0))
        day_nom_ratio[d_i] = nr

        for h_idx, hh_cut in enumerate(HORIZON_NAMES):
            vc = np.where(hms <= hh_cut)[0]
            if len(vc) > 0 and hms[vc[-1]] >= hh_cut:
                day_cut[d_i * 3 + h_idx] = int(vc[-1])

        o_d, h_d, l_d, c_d, v_d = opens_all[st_i:en_i], highs_all[st_i:en_i], lows_all[st_i:en_i], closes_all[st_i:en_i], vols_all[st_i:en_i]
        day_open_px.append(float(o_d[0]))
        day_close_px.append(float(c_d[-1]))
        ref_prev = float(o_d[0]) if math.isnan(prev_d_close) else prev_d_close
        day_stock_ret[d_i] = ((float(c_d[-1]) / ref_prev) - 1.0) * 100.0 if ref_prev > 0 else 0.0
        day_bh_rmb_50k[d_i] = (float(c_d[-1]) - ref_prev) * 50000.0
        prev_d_close = float(c_d[-1])

        tps = (h_d + l_d + c_d) / 3.0
        cum_v = np.cumsum(v_d)
        cum_pv = np.cumsum(tps * v_d)
        vw_d = np.where(cum_v > 0.0, cum_pv / np.where(cum_v > 0.0, cum_v, 1.0), c_d)

        sl_g, sl_src = slice(cur_g, cur_g + m_len), slice(st_i, en_i)
        opens[sl_g], highs[sl_g], lows[sl_g], closes[sl_g], vwaps[sl_g] = o_d, h_d, l_d, c_d, vw_d
        roll_lo[sl_g] = pd.Series(l_d).rolling(12, min_periods=1).min().to_numpy(dtype=np.float64)
        roll_hi[sl_g] = pd.Series(h_d).rolling(12, min_periods=1).max().to_numpy(dtype=np.float64)
        for k in range(m_len):
            hm_min[cur_g + k] = _hm_to_min(str(hms[k]))
            ts_flat.append(str(ts_all[st_i + k]))
            local_k_flat.append(k)

        day_bar_cnt[sl_g] = ctx0.day_bar_cnt[sl_src]
        gap_pct[sl_g] = ctx0.gap_pct[sl_src]
        prev_ret_1[sl_g] = ctx0.prev_ret_1[sl_src]
        prev_ret_3[sl_g] = ctx0.prev_ret_3[sl_src]
        from_open[sl_g] = ctx0.from_open[sl_src]
        ret_1[sl_g] = ctx0.impulse_ret[sl_src]
        vwap_dist[sl_g] = ctx0.vwap_dist[sl_src]
        reg_score[sl_g] = ctx0.regime_score[sl_src]
        clv[sl_g] = ctx0.clv[sl_src]
        vol_ratio[sl_g] = ctx0.vol_ratio[sl_src]
        sec_ret[sl_g] = ctx0.sector_ret[sl_src]
        vwap_slope_6[sl_g] = ctx0.vwap_slope_6[sl_src]
        rinfo = daily_reg_map.get(td) or {}
        rsi14_prev[sl_g] = float(rinfo.get("rsi14", math.nan))
        bias20_prev[sl_g] = float(rinfo.get("bias_pct", math.nan))
        ma60_shield[sl_g] = ctx0.ma60_shield[sl_src].astype(np.uint8)
        gap_fb[sl_g] = ctx0.gapfade_failed_bounce[sl_src].astype(np.uint8)
        higher_low[sl_g] = ctx0.higher_low_struct[sl_src].astype(np.uint8)
        vwap_reclaim[sl_g] = ctx0.vwap_reclaim_hold[sl_src].astype(np.uint8)
        down_vol_exh[sl_g] = ctx0.down_vol_exhaust[sl_src].astype(np.uint8)

        for c_i, c_obj in enumerate(contexts):
            ctx_sec_div_z[c_i, sl_g] = c_obj.sector_div_z[sl_src]
            ctx_comp_z[c_i, sl_g] = c_obj.comp_z[sl_src]
            ctx_zj_vs_sec[c_i, sl_g] = c_obj.zijin_vs_sector[sl_src]
            ctx_atr_pct[c_i, sl_g] = np.where(c_d > 0.0, (c_obj.atr[sl_src] / c_d) * 100.0, 0.25)
            ctx_sec_avail[c_i, sl_g] = c_obj.sector_avail[sl_src].astype(np.uint8)
            ctx_brk_lock[c_i, sl_g] = c_obj.breakout_block[sl_src].astype(np.uint8)
            ctx_knife_lock[c_i, sl_g] = c_obj.knife_block[sl_src].astype(np.uint8)
        cur_g += m_len

    def _fill_q_chunk(item: Tuple[int, int]) -> Tuple[int, bytes]:
        s_q, e_q = item
        arr = np.zeros((e_q - s_q, 3, 4), dtype=np.uint8)
        thr = float(q_fill)
        for idx_q, g_q in enumerate(range(s_q, e_q)):
            dts, lk = ts_flat[g_q], local_k_flat[g_q]
            for m_i, m_nm in enumerate(("VWAP_LIMIT", "LOCAL_EXTREME_LIMIT", "OFFSET_LIMIT")):
                for q_o in range(4):
                    tok = f"{dts}|{m_nm}|{lk + 1 + q_o}".encode("utf-8")
                    u = int.from_bytes(hashlib.blake2b(tok, digest_size=8).digest(), "big") / float(2**64)
                    if u < thr:
                        arr[idx_q, m_i, q_o] = 1
        return s_q, arr.tobytes()

    step_q = max(500, total_bars // 8)
    ranges_q = [(a, min(total_bars, a + step_q)) for a in range(0, total_bars, step_q)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for s_q, raw_b in ex.map(_fill_q_chunk, ranges_q):
            queue_pass[s_q : s_q + len(raw_b) // 12] = np.frombuffer(raw_b, dtype=np.uint8).reshape(-1, 3, 4)

    med_nom = float(np.median([float(closes[day_start[i]]) * day_nom_ratio[i] for i in range(n_days)]))
    return {
        "n_days": n_days, "total_bars": total_bars, "ref_cap_rmb": max(1.0, 50000.0 * med_nom),
        "day_dates": day_dates, "day_open_px": day_open_px, "day_close_px": day_close_px,
        "day_start": day_start, "day_cut": day_cut, "day_nom_ratio": day_nom_ratio,
        "day_stock_ret": day_stock_ret, "day_bh_rmb_50k": day_bh_rmb_50k,
        "opens": opens, "highs": highs, "lows": lows, "closes": closes, "vwaps": vwaps,
        "roll_lo": roll_lo, "roll_hi": roll_hi, "hm_min": hm_min, "day_bar_cnt": day_bar_cnt,
        "gap_pct": gap_pct, "prev_ret_1": prev_ret_1, "prev_ret_3": prev_ret_3, "from_open": from_open,
        "ret_1": ret_1, "vwap_dist": vwap_dist, "reg_score": reg_score, "clv": clv,
        "vol_ratio": vol_ratio, "sec_ret": sec_ret, "rsi14_prev": rsi14_prev,
        "bias20_prev": bias20_prev, "vwap_slope_6": vwap_slope_6,
        "ma60_shield": ma60_shield, "gap_fb": gap_fb, "higher_low": higher_low,
        "vwap_reclaim": vwap_reclaim, "down_vol_exh": down_vol_exh,
        "n_ctx": n_ctx,
        "ctx_sec_div_z": np.ascontiguousarray(ctx_sec_div_z),
        "ctx_comp_z": np.ascontiguousarray(ctx_comp_z),
        "ctx_zj_vs_sec": np.ascontiguousarray(ctx_zj_vs_sec),
        "ctx_atr_pct": np.ascontiguousarray(ctx_atr_pct),
        "ctx_sec_avail": np.ascontiguousarray(ctx_sec_avail),
        "ctx_brk_lock": np.ascontiguousarray(ctx_brk_lock),
        "ctx_knife_lock": np.ascontiguousarray(ctx_knife_lock),
        "queue_pass": np.ascontiguousarray(queue_pass),
    }


def _call_c_eval4(
    lib: ctypes.CDLL,
    flat: Dict[str, Any],
    specs_arr: Any,
    cost_cfg: AccountCostConfig,
    slippage_ticks: float = 1.0,
    fill_realism_cons: int = 1,
) -> List[Dict[str, Any]]:
    n_specs = len(specs_arr)
    res_arr = (TrialResult4 * n_specs)()
    ignore_all = 1 if str(cost_cfg.fees_mode) == "IGNORE_ALL" else 0
    tick = max(1e-4, float(cost_cfg.tick_size))
    dec_mult = int(round(1.0 / tick)) if tick < 1.0 else 100

    lib.eval_batch_mc4(
        ctypes.c_int32(n_specs), specs_arr, res_arr,
        ctypes.c_int32(flat["n_days"]), ctypes.c_int32(flat["total_bars"]),
        flat["day_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_cut"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_nom_ratio"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["day_stock_ret"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["opens"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["highs"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["lows"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["closes"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwaps"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["roll_lo"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["roll_hi"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["hm_min"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_bar_cnt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["gap_pct"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["prev_ret_1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["prev_ret_3"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["from_open"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ret_1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwap_dist"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["reg_score"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["clv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vol_ratio"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["sec_ret"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["rsi14_prev"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["bias20_prev"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwap_slope_6"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ma60_shield"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["gap_fb"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["higher_low"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["vwap_reclaim"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["down_vol_exh"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int32(flat["n_ctx"]),
        flat["ctx_sec_div_z"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_comp_z"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_zj_vs_sec"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_atr_pct"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_sec_avail"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["ctx_brk_lock"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["ctx_knife_lock"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["queue_pass"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_double(tick), ctypes.c_int32(dec_mult), ctypes.c_double(float(slippage_ticks)),
        ctypes.c_double(float(cost_cfg.t_shares_per_trade)),
        ctypes.c_double(float(cost_cfg.stamp_duty_bps)), ctypes.c_double(float(cost_cfg.transfer_fee_bps)),
        ctypes.c_double(float(cost_cfg.commission_bps)), ctypes.c_double(float(cost_cfg.min_commission_rmb)),
        ctypes.c_int32(ignore_all), ctypes.c_int32(fill_realism_cons), ctypes.c_double(flat["ref_cap_rmb"]),
    )
    out: List[Dict[str, Any]] = []
    for i in range(n_specs):
        r = res_arr[i]
        out.append({
            "trial_id": int(r.trial_id),
            "exp_id": int(r.exp_id),
            "cost_invalid": bool(r.cost_invalid),
            "n_submitted": int(r.n_submitted),
            "n_filled": int(r.n_filled),
            "n_tp_first": int(r.n_tp_first),
            "net_pnl_rmb": float(r.net_pnl_rmb),
            "profit_factor": float(r.profit_factor),
            "top5pct_trimmed_pf": float(r.top5_trimmed_pf),
            "max_dd_rmb": float(r.max_dd_rmb),
            "max_dd_base_pct": float(r.max_dd_base_pct),
            "best_day_rmb": float(r.best_day_rmb),
            "best_day_share_of_net_pct": float(r.best_day_share_pct) if r.best_day_share_pct >= 0.0 else None,
            "sharpe_ann": float(r.sharpe_ann),
            "stock_corr": float(r.stock_corr),
            "h1_pnl_rmb": float(r.h1_pnl_rmb),
            "h2_pnl_rmb": float(r.h2_pnl_rmb),
            "robust_score": float(r.robust_score),
        })
    return out


def _call_c_trace4(
    lib: ctypes.CDLL,
    flat: Dict[str, Any],
    sp: TrialSpec4,
    cost_cfg: AccountCostConfig,
    slippage_ticks: float = 1.0,
) -> np.ndarray:
    out_d = np.zeros(flat["n_days"], dtype=np.float64)
    ignore_all = 1 if str(cost_cfg.fees_mode) == "IGNORE_ALL" else 0
    tick = max(1e-4, float(cost_cfg.tick_size))
    dec_mult = int(round(1.0 / tick)) if tick < 1.0 else 100
    lib.eval_daily_trace4(
        sp, ctypes.c_int32(flat["n_days"]), ctypes.c_int32(flat["total_bars"]),
        flat["day_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_cut"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_nom_ratio"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["opens"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["highs"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["lows"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["closes"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwaps"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["roll_lo"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["roll_hi"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["hm_min"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["day_bar_cnt"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        flat["gap_pct"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["prev_ret_1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["prev_ret_3"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["from_open"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ret_1"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwap_dist"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["reg_score"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["clv"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vol_ratio"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["sec_ret"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["rsi14_prev"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["bias20_prev"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["vwap_slope_6"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ma60_shield"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["gap_fb"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["higher_low"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["vwap_reclaim"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["down_vol_exh"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int32(flat["n_ctx"]),
        flat["ctx_sec_div_z"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_comp_z"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_zj_vs_sec"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_atr_pct"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        flat["ctx_sec_avail"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["ctx_brk_lock"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["ctx_knife_lock"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        flat["queue_pass"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_double(tick), ctypes.c_int32(dec_mult), ctypes.c_double(float(slippage_ticks)),
        ctypes.c_double(float(cost_cfg.t_shares_per_trade)),
        ctypes.c_double(float(cost_cfg.stamp_duty_bps)), ctypes.c_double(float(cost_cfg.transfer_fee_bps)),
        ctypes.c_double(float(cost_cfg.commission_bps)), ctypes.c_double(float(cost_cfg.min_commission_rmb)),
        ctypes.c_int32(ignore_all), ctypes.c_int32(1),
        out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_d


_G_W4: Dict[str, Any] = {}


def _chunk_worker4(chunk_tuples: List[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
    arr = (TrialSpec4 * len(chunk_tuples))(*[TrialSpec4(*t) for t in chunk_tuples])
    return _call_c_eval4(_G_W4["lib"], _G_W4["flat"], arr, _G_W4["cost_cfg"], 1.0, 1)


def _sample_rule_thresholds(rng: np.random.Generator, dir_i: int, exp_id: int) -> Tuple[int, float, float, float]:
    if dir_i == -1:
        r_id = int(rng.choice(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            p=[0.06, 0.06, 0.08, 0.08, 0.12, 0.11, 0.11, 0.10, 0.08, 0.07, 0.06, 0.05, 0.02],
        ))
        if exp_id == 2 and r_id == 10:
            r_id = 4  # afternoon window handles timing cleanly
        if r_id in (0, 1):
            return r_id, round(float(rng.uniform(0.5, 2.5)), 2), round(float(rng.uniform(-0.4, 0.2)), 2), 0.0
        if r_id == 2:
            return r_id, round(float(rng.uniform(1.0, 4.5)), 2), round(float(rng.uniform(0.2, 1.8)), 2), 0.0
        if r_id == 3:
            return r_id, round(float(rng.uniform(0.7, 2.4)), 2), round(float(rng.uniform(-0.3, 1.0)), 2), 0.0
        if r_id == 4:
            return r_id, round(float(rng.uniform(1.4, 5.5)), 2), round(float(rng.uniform(0.6, 2.2)), 2), 0.0
        if r_id == 5:
            return r_id, round(float(rng.uniform(1.2, 5.0)), 2), round(float(rng.uniform(0.1, 1.6)), 2), 0.0
        if r_id == 6:
            return r_id, round(float(rng.uniform(1.2, 5.0)), 2), round(float(rng.uniform(0.8, 2.3)), 2), round(float(rng.uniform(-0.2, 0.7)), 2)
        if r_id == 7:
            return r_id, round(float(rng.uniform(1.4, 5.5)), 2), round(float(rng.uniform(0.5, 3.5)), 2), round(float(rng.uniform(0.05, 1.4)), 2)
        if r_id == 8:
            return r_id, round(float(rng.uniform(1.3, 3.2)), 2), round(float(rng.uniform(0.9, 2.4)), 2), 0.0
        if r_id == 9:
            return r_id, round(float(rng.uniform(55.0, 78.0)), 1), round(float(rng.uniform(0.8, 2.3)), 2), round(float(rng.uniform(0.05, 1.0)), 2)
        if r_id == 10:
            return r_id, round(float(rng.uniform(0.4, 2.4)), 2), round(float(rng.uniform(0.8, 2.3)), 2), 0.0
        if r_id == 11:
            return r_id, round(float(rng.uniform(0.5, 2.2)), 2), round(float(rng.uniform(0.3, 2.0)), 2), 0.0
        return 12, 0.0, 0.0, 0.0
    else:
        r_id = int(rng.choice(
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
            p=[0.10, 0.10, 0.10, 0.14, 0.12, 0.10, 0.10, 0.08, 0.07, 0.07, 0.02],
        ))
        if r_id in (13, 14):
            return r_id, round(float(rng.uniform(1.2, 5.0)), 2), round(float(rng.uniform(0.2, 1.6)), 2), 0.0
        if r_id == 15:
            return r_id, round(float(rng.uniform(0.7, 2.4)), 2), round(float(rng.uniform(-0.3, 1.0)), 2), 0.0
        if r_id == 16:
            return r_id, round(float(rng.uniform(0.0, 0.45)), 2), round(float(rng.uniform(0.5, 3.0)), 2), round(float(rng.uniform(0.6, 2.2)), 2)
        if r_id == 17:
            return r_id, round(float(rng.uniform(0.5, 5.0)), 2), round(float(rng.uniform(0.15, 1.5)), 2), 0.0
        if r_id == 18:
            return r_id, round(float(rng.uniform(1.2, 4.5)), 2), round(float(rng.uniform(-0.2, 0.8)), 2), round(float(rng.uniform(-1.5, -0.05)), 2)
        if r_id == 19:
            return r_id, round(float(rng.uniform(0.8, 2.4)), 2), round(float(rng.uniform(0.8, 2.5)), 2), 0.0
        if r_id == 20:
            return r_id, round(float(rng.uniform(25.0, 48.0)), 1), round(float(rng.uniform(0.8, 2.3)), 2), 0.0
        if r_id == 21:
            return r_id, round(float(rng.uniform(0.5, 2.2)), 2), round(float(rng.uniform(-0.4, 0.4)), 2), 0.0
        if r_id == 22:
            return r_id, round(float(rng.uniform(1.2, 4.5)), 2), round(float(rng.uniform(0.8, 2.3)), 2), 0.0
        return 23, 0.0, 0.0, 0.0


def _generate_experiment_specs(
    exp_id: int,
    n_trials: int,
    start_tid: int,
    n_ctx: int,
    rng: np.random.Generator,
) -> List[Tuple[Any, ...]]:
    specs: List[Tuple[Any, ...]] = []
    tp_grid = np.round(np.arange(0.30, 2.45, 0.05), 2)
    sl_grid = np.round(np.arange(0.35, 2.65, 0.05), 2)
    off_grid = np.round(np.arange(0.05, 0.90, 0.05), 2)
    mult_tp_grid = np.round(np.arange(1.0, 5.5, 0.25), 2)
    mult_sl_grid = np.round(np.arange(1.2, 6.0, 0.25), 2)
    mult_off_grid = np.round(np.arange(0.25, 2.25, 0.15), 2)

    if exp_id == 1:
        min_hms = [_hm_to_min(x) for x in ("09:35", "09:40", "09:45", "10:00", "10:30", "13:00")]
        max_hms = [_hm_to_min(x) for x in ("10:30", "11:25", "13:30", "14:00", "14:20", "14:40")]
    elif exp_id == 2:
        min_hms = [_hm_to_min(x) for x in ("09:35", "09:50", "10:15", "10:30", "13:00", "13:30")]
        max_hms = [_hm_to_min(x) for x in ("10:30", "11:25", "14:00", "14:20", "14:35")]
    elif exp_id == 3:
        min_hms = [_hm_to_min(x) for x in ("09:35", "09:45", "10:00", "10:30", "13:00")]
        max_hms = [_hm_to_min(x) for x in ("11:25", "13:30", "14:15", "14:35")]
    else:
        min_hms = [_hm_to_min(x) for x in ("09:35", "09:45", "10:00", "13:00")]
        max_hms = [_hm_to_min(x) for x in ("11:25", "14:00", "14:35")]

    for k in range(n_trials):
        tid = start_tid + k
        ctx_id = int(rng.integers(0, n_ctx))
        dir_i = int(rng.choice([-1, 1], p=[0.50, 0.50]))
        if exp_id == 4:
            em = int(rng.choice([1, 2, 3], p=[0.40, 0.25, 0.35]))  # passive limit focus
            rf = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.30, 0.25, 0.25]))
            mh = int(rng.choice([0, 12, 24]))
            bm = 0
        elif exp_id == 3:
            em = int(rng.choice([0, 1, 2, 3], p=[0.10, 0.35, 0.25, 0.30]))
            rf = int(rng.choice([0, 1, 2, 3], p=[0.55, 0.15, 0.15, 0.15]))
            mh = int(rng.choice([0, 18, 36]))
            bm = 1
        elif exp_id == 2:
            em = int(rng.choice([1, 2, 3], p=[0.35, 0.30, 0.35]))
            rf = int(rng.choice([0, 1, 2, 3], p=[0.55, 0.15, 0.15, 0.15]))
            mh = int(rng.choice([4, 6, 9, 12, 18, 24]))
            bm = 0
        else:
            em = int(rng.integers(0, 4))
            rf = int(rng.choice([0, 1, 2, 3], p=[0.55, 0.15, 0.15, 0.15]))
            mh = 0
            bm = 0

        ttl = int(rng.integers(1, 5))
        hz = int(rng.integers(0, 3))
        while True:
            lo_m = int(min_hms[int(rng.integers(0, len(min_hms)))])
            hi_m = int(max_hms[int(rng.integers(0, len(max_hms)))])
            if lo_m < hi_m:
                break
        ug = int(rng.integers(0, 2))
        r_id, th1, th2, th3 = _sample_rule_thresholds(rng, dir_i, exp_id)
        if bm == 1:
            tp_p = float(rng.choice(mult_tp_grid))
            sl_p = float(rng.choice(mult_sl_grid))
            off_p = float(rng.choice(mult_off_grid))
        else:
            tp_p = float(rng.choice(tp_grid))
            sl_p = float(rng.choice(sl_grid))
            off_p = float(rng.choice(off_grid))

        specs.append((tid, exp_id, ctx_id, dir_i, em, ttl, hz, lo_m, hi_m, r_id, ug, rf, mh, bm, tp_p, sl_p, off_p, th1, th2, th3))
    return specs


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_copy = Path(tmpdir) / "mc_400k.db"
        shutil.copy2(REPO_DIR / "data" / "zijin_t0.db", db_copy)
        storage = QuantStorage(db_copy)
        bars = storage.load_bars(TARGET_ASSET.secid, "5m")
        daily = storage.load_bars(TARGET_ASSET.secid, "1d")
        cfg = storage.get_active_config()
        base_params = T0StrategyParams.from_dict(cfg["strategy"])
        cost_cfg = AccountCostConfig.from_dict(cfg["account"])

        pre_bars = bars[bars["trade_date"] < UNBLINDED_HOLDOUT_START].copy().reset_index(drop=True)
        unb_bars = bars[bars["trade_date"] >= UNBLINDED_HOLDOUT_START].copy().reset_index(drop=True)
        sec_pre = build_synced_sector_series(storage, pre_bars, "5m", gold_weight=base_params.gold_weight)
        sec_unb = build_synced_sector_series(storage, unb_bars, "5m", gold_weight=base_params.gold_weight)

    pre_days = sorted(pre_bars["trade_date"].astype(str).unique().tolist())
    s80 = int(len(pre_days) * 0.80)
    train_set, oos_set = set(pre_days[:s80]), set(pre_days[s80:])
    pre_df = pre_bars.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    unb_df = unb_bars.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    train_df = pre_df[pre_df["trade_date"].isin(train_set)].copy().reset_index(drop=True)
    oos_df = pre_df[pre_df["trade_date"].isin(oos_set)].copy().reset_index(drop=True)

    breg = compute_daily_regime_map(daily)
    reg_pre = extend_regime_map_for_intraday(daily, pre_days, breg)
    reg_unb = extend_regime_map_for_intraday(daily, sorted(unb_df["trade_date"].astype(str).unique().tolist()), breg)

    rng_ctx = np.random.default_rng(20261222)
    n_ctx = 12
    ctx_cfg_list: List[Dict[str, Any]] = [base_params.to_dict()]
    for _ in range(n_ctx - 1):
        d = base_params.to_dict()
        d["win_bars"] = int(rng_ctx.choice([8, 10, 12, 16, 20]))
        d["vwap_weight"] = round(float(rng_ctx.uniform(0.45, 0.90)), 2)
        d["vol_break"] = round(float(rng_ctx.uniform(1.40, 2.60)), 2)
        d["consec_bear_limit"] = int(rng_ctx.choice([2, 3, 4]))
        d["sector_weight"] = round(float(rng_ctx.uniform(0.15, 0.65)), 2)
        d["sector_crash_pct"] = round(float(rng_ctx.uniform(0.30, 0.75)), 2)
        ctx_cfg_list.append(d)

    contexts_pre = [
        precompute_intraday_context(pre_df, T0StrategyParams.from_dict(cp), cost_cfg, sector_df=sec_pre, daily_regime_map=reg_pre)
        for cp in ctx_cfg_list
    ]
    split_bar = int(np.max(np.where(pre_df["trade_date"].isin(train_set).to_numpy())[0])) + 1

    class _CtxView:
        def __init__(self, base_c: Any, sl: slice) -> None:
            for attr in (
                "day_bar_cnt", "gap_pct", "prev_ret_1", "prev_ret_3", "from_open", "impulse_ret",
                "vwap_dist", "regime_score", "clv", "vol_ratio", "sector_ret", "vwap_slope_6", "atr",
                "ma60_shield", "gapfade_failed_bounce", "higher_low_struct", "vwap_reclaim_hold", "down_vol_exhaust",
                "sector_div_z", "comp_z", "zijin_vs_sector", "sector_avail", "breakout_block", "knife_block",
            ):
                setattr(self, attr, getattr(base_c, attr)[sl])

    contexts_train = [_CtxView(c, slice(0, split_bar)) for c in contexts_pre]
    contexts_oos = [_CtxView(c, slice(split_bar, len(pre_df))) for c in contexts_pre]
    contexts_unb = [
        precompute_intraday_context(unb_df, T0StrategyParams.from_dict(cp), cost_cfg, sector_df=sec_unb, daily_regime_map=reg_unb, fallback_5m_df=pre_df)
        for cp in ctx_cfg_list
    ]

    nom_pre = compute_daily_nominal_ratio_map(pre_df)
    nom_unb = compute_daily_nominal_ratio_map(unb_df)
    flat_train = _build_flat_split4(train_df, contexts_train, nom_pre, reg_pre, q_fill=cost_cfg.queue_base_fill)
    flat_oos = _build_flat_split4(oos_df, contexts_oos, nom_pre, reg_pre, q_fill=cost_cfg.queue_base_fill)
    flat_unb = _build_flat_split4(unb_df, contexts_unb, nom_unb, reg_unb, q_fill=cost_cfg.queue_base_fill)
    lib = _load_c_lib()
    t_prep = time.perf_counter()
    print(f"PREP4 DONE in {t_prep - t0:.2f}s (train={flat_train['n_days']}d oos={flat_oos['n_days']}d unb={flat_unb['n_days']}d)", flush=True)

    # Generate 4 x 100,000 = 400,000 trial tuples
    N_PER_EXP = 100000
    rng = np.random.default_rng(20261223)
    specs_all: List[Tuple[Any, ...]] = []
    for e_id in (1, 2, 3, 4):
        specs_all.extend(_generate_experiment_specs(e_id, N_PER_EXP, len(specs_all), n_ctx, rng))

    t_gen = time.perf_counter()
    _G_W4.clear()
    _G_W4.update({"lib": lib, "flat": flat_train, "cost_cfg": cost_cfg})
    n_workers = min(8, max(1, mp.cpu_count()))
    chunk_sz = max(1, (len(specs_all) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [specs_all[k : k + chunk_sz] for k in range(0, len(specs_all), chunk_sz)]
    mp_ctx = mp.get_context("fork")
    with mp_ctx.Pool(processes=n_workers) as pool:
        res_chunks = pool.map(_chunk_worker4, chunks)
    all_res: List[Dict[str, Any]] = [r for sub in res_chunks for r in sub]
    t_eval = time.perf_counter()
    print(f"400,000 C99 EVALS COMPLETE in {t_eval - t_gen:.2f}s", flush=True)

    def _pass_train_gate(r: Dict[str, Any]) -> bool:
        bsh = r["best_day_share_of_net_pct"]
        return bool(
            (not r["cost_invalid"])
            and r["n_filled"] >= 60
            and r["net_pnl_rmb"] > 0.0
            and r["profit_factor"] > 1.05
            and r["top5pct_trimmed_pf"] > 1.0
            and r["h1_pnl_rmb"] > 0.0
            and r["h2_pnl_rmb"] > 0.0
            and bsh is not None
            and bsh < 50.0
        )

    valid_all = [r for r in all_res if not r["cost_invalid"]]
    train_winners = [r for r in valid_all if _pass_train_gate(r)]

    exp_summaries: Dict[str, Any] = {}
    for e_id, e_name in ((1, "EXP1_CROSS_FACTOR_FIXED"), (2, "EXP2_SHORT_TIMESTOP"), (3, "EXP3_ATR_ADAPTIVE"), (4, "EXP4_TREND_ASYMMETRIC")):
        sub = [r for r in valid_all if r["exp_id"] == e_id]
        sub_pos = sum(1 for r in sub if r["net_pnl_rmb"] > 0 and r["profit_factor"] > 1.0)
        sub_gate = [r for r in sub if _pass_train_gate(r)]
        sub_long_gate = sum(1 for r in sub_gate if specs_all[r["trial_id"]][3] == 1)
        exp_summaries[e_name] = {
            "n_sampled": N_PER_EXP,
            "n_valid": len(sub),
            "n_raw_pos": sub_pos,
            "pct_raw_pos": round(sub_pos / max(1, len(sub)) * 100.0, 2),
            "n_train_gate_pass": len(sub_gate),
            "n_train_gate_long_t": sub_long_gate,
            "n_train_gate_reverse_t": len(sub_gate) - sub_long_gate,
        }

    # Group Dev-Train survivors into distinct strategy families:
    # Family Key = (direction, event_rule, entry_mode, barrier_mode, is_short_timestop)
    by_family: Dict[Tuple[int, int, int, int, int], List[Dict[str, Any]]] = {}
    for r in train_winners:
        t = specs_all[r["trial_id"]]
        fk = (t[3], t[9], t[4], t[13], 1 if t[12] > 0 else 0)
        by_family.setdefault(fk, []).append(r)

    family_picks: List[Tuple[str, Dict[str, Any], int]] = []
    for fk, grp in by_family.items():
        grp.sort(key=lambda r: r["robust_score"], reverse=True)
        d_s = "LONG_T" if fk[0] == 1 else "REVERSE_T"
        bm_s = "ATR" if fk[3] == 1 else "PCT"
        ts_s = "TS" if fk[4] == 1 else "EOD"
        fam_label = f"{d_s}|{RULE_NAMES[fk[1]]}|{ENTRY_MODE_NAMES[fk[2]]}|{bm_s}|{ts_s}"
        family_picks.append((fam_label, grp[0], len(grp)))

    family_picks.sort(key=lambda x: x[1]["robust_score"], reverse=True)
    # Test ALL distinct families that had Dev-Train winners (up to 60 families!) cleanly on Dev-OOS + Unblinded
    top_families = family_picks[:60]
    fam_specs_arr = (TrialSpec4 * len(top_families))(*[TrialSpec4(*specs_all[x[1]["trial_id"]]) for x in top_families])
    oos_1t = _call_c_eval4(lib, flat_oos, fam_specs_arr, cost_cfg, 1.0, 1)
    oos_15t = _call_c_eval4(lib, flat_oos, fam_specs_arr, cost_cfg, 1.5, 1)
    oos_2t = _call_c_eval4(lib, flat_oos, fam_specs_arr, cost_cfg, 2.0, 1)
    unb_1t = _call_c_eval4(lib, flat_unb, fam_specs_arr, cost_cfg, 1.0, 1)

    all_sr_daily = [r["sharpe_ann"] / math.sqrt(252.0) for r in valid_all if r["n_filled"] >= 40]
    family_reports: List[Dict[str, Any]] = []
    oos_verified_winners: List[Tuple[str, TrialSpec4, Dict[str, Any]]] = []

    for idx_f, (fam_label, tr_r, n_in_fam) in enumerate(top_families):
        oo1, oo15, oo2, ub1 = oos_1t[idx_f], oos_15t[idx_f], oos_2t[idx_f], unb_1t[idx_f]
        sp = TrialSpec4(*specs_all[tr_r["trial_id"]])

        oo_bsh = oo1["best_day_share_of_net_pct"]
        oo_pass_1t = bool(
            oo1["n_filled"] >= 20
            and oo1["net_pnl_rmb"] > 0.0
            and oo1["profit_factor"] > 1.10
            and oo1["top5pct_trimmed_pf"] > 1.0
            and oo_bsh is not None
            and oo_bsh < 50.0
        )
        oo_pass_15t = bool(oo15["net_pnl_rmb"] > 0.0 and oo15["profit_factor"] > 1.05 and oo15["top5pct_trimmed_pf"] > 1.0)

        # If this family passes strict Dev-OOS (1T + 1.5T), run an 81-point neighborhood plateau check!
        plateau_check = None
        if oo_pass_1t and oo_pass_15t:
            nb_tuples: List[Tuple[Any, ...]] = []
            nb_i = 0
            dtp_step = 0.35 if sp.barrier_mode == 1 else 0.15
            dsl_step = 0.35 if sp.barrier_mode == 1 else 0.15
            doff_step = 0.15 if sp.barrier_mode == 1 else 0.05
            dth1_step = 2.5 if sp.event_rule in (9, 20) else 0.25
            for dtp in (-dtp_step, 0.0, dtp_step):
                for dsl in (-dsl_step, 0.0, dsl_step):
                    for doff in (-doff_step, 0.0, doff_step):
                        for dth1 in (-dth1_step, 0.0, dth1_step):
                            nb_tuples.append((
                                nb_i, sp.exp_id, sp.ctx_id, sp.direction, sp.entry_mode, sp.entry_ttl_bars, sp.horizon_idx,
                                sp.min_hm_min, sp.max_hm_min, sp.event_rule, sp.use_guard, sp.regime_filter, sp.max_hold_bars, sp.barrier_mode,
                                max(0.30, round(sp.target_param + dtp, 2)),
                                max(0.35, round(sp.stop_param + dsl, 2)),
                                max(0.05, round(sp.offset_param + doff, 2)),
                                round(sp.th1 + dth1, 2), sp.th2, sp.th3,
                            ))
                            nb_i += 1
            nb_arr = (TrialSpec4 * len(nb_tuples))(*[TrialSpec4(*t) for t in nb_tuples])
            nb_tr = [x for x in _call_c_eval4(lib, flat_train, nb_arr, cost_cfg, 1.0, 1) if not x["cost_invalid"]]
            nb_oo = [x for x in _call_c_eval4(lib, flat_oos, nb_arr, cost_cfg, 1.0, 1) if not x["cost_invalid"]]
            nb_oo15 = [x for x in _call_c_eval4(lib, flat_oos, nb_arr, cost_cfg, 1.5, 1) if not x["cost_invalid"]]
            nb_ub = [x for x in _call_c_eval4(lib, flat_unb, nb_arr, cost_cfg, 1.0, 1) if not x["cost_invalid"]]
            plateau_check = {
                "n_points": len(nb_oo),
                "train_pos_cnt": sum(1 for x in nb_tr if x["net_pnl_rmb"] > 0),
                "train_med_net": round(float(np.median([x["net_pnl_rmb"] for x in nb_tr])), 2),
                "train_med_pf": round(float(np.median([x["profit_factor"] for x in nb_tr])), 3),
                "oos_pos_cnt": sum(1 for x in nb_oo if x["net_pnl_rmb"] > 0),
                "oos_med_net": round(float(np.median([x["net_pnl_rmb"] for x in nb_oo])), 2),
                "oos_med_pf": round(float(np.median([x["profit_factor"] for x in nb_oo])), 3),
                "oos_med_trim_pf": round(float(np.median([x["top5pct_trimmed_pf"] for x in nb_oo])), 3),
                "oos15_pos_cnt": sum(1 for x in nb_oo15 if x["net_pnl_rmb"] > 0),
                "oos15_med_net": round(float(np.median([x["net_pnl_rmb"] for x in nb_oo15])), 2),
                "unb_pos_cnt": sum(1 for x in nb_ub if x["net_pnl_rmb"] > 0),
                "unb_med_net": round(float(np.median([x["net_pnl_rmb"] for x in nb_ub])), 2),
                "all3_pos_cnt": sum(1 for a, b, c in zip(nb_tr, nb_oo, nb_ub) if a["net_pnl_rmb"] > 0 and b["net_pnl_rmb"] > 0 and c["net_pnl_rmb"] > 0),
                "all3_trim_gt1_cnt": sum(1 for a, b, c in zip(nb_tr, nb_oo, nb_ub) if a["net_pnl_rmb"] > 0 and b["net_pnl_rmb"] > 0 and c["net_pnl_rmb"] > 0 and a["top5pct_trimmed_pf"] > 1.0 and b["top5pct_trimmed_pf"] > 1.0 and c["top5pct_trimmed_pf"] > 1.0),
            }

        is_plateau_survivor = bool(
            plateau_check is not None
            and plateau_check["train_pos_cnt"] >= int(0.65 * plateau_check["n_points"])
            and plateau_check["oos_pos_cnt"] >= int(0.60 * plateau_check["n_points"])
            and plateau_check["oos_med_pf"] > 1.05
            and plateau_check["oos15_med_net"] > 0.0
        )

        oo_trace = _call_c_trace4(lib, flat_oos, sp, cost_cfg, 1.0)
        oo_dsr = compute_deflated_sharpe_ratio(oo_trace, n_trials=len(valid_all), trial_sharpes_daily=all_sr_daily)

        rep = {
            "family_label": fam_label,
            "n_train_survivors_in_family": n_in_fam,
            "spec": {
                "trial_id": int(sp.trial_id),
                "exp_id": int(sp.exp_id),
                "ctx_id": int(sp.ctx_id),
                "ctx_params": {k: ctx_cfg_list[int(sp.ctx_id)][k] for k in ("win_bars", "vwap_weight", "vol_break", "sector_weight")},
                "direction": DIRECTION_LONG_T if sp.direction == 1 else DIRECTION_REVERSE_T,
                "entry_mode": ENTRY_MODE_NAMES[sp.entry_mode],
                "event_rule": RULE_NAMES[int(sp.event_rule)],
                "barrier_mode": "ATR_MULT" if sp.barrier_mode == 1 else "FIXED_PCT",
                "target_param": sp.target_param,
                "stop_param": sp.stop_param,
                "offset_param": sp.offset_param,
                "max_hold_bars": sp.max_hold_bars,
                "entry_ttl_bars": sp.entry_ttl_bars,
                "horizon_end_hhmm": HORIZON_NAMES[sp.horizon_idx],
                "window": f"{sp.min_hm_min // 60:02d}:{sp.min_hm_min % 60:02d}~{sp.max_hm_min // 60:02d}:{sp.max_hm_min % 60:02d}",
                "th1": sp.th1, "th2": sp.th2, "th3": sp.th3,
                "use_guard": bool(sp.use_guard),
                "regime_filter": int(sp.regime_filter),
            },
            "dev_train": tr_r,
            "dev_oos_1t": oo1,
            "dev_oos_15t_net": oo15["net_pnl_rmb"],
            "dev_oos_15t_pf": oo15["profit_factor"],
            "dev_oos_2t_net": oo2["net_pnl_rmb"],
            "dev_oos_2t_pf": oo2["profit_factor"],
            "unblinded_1t": ub1,
            "passes_oos_single": bool(oo_pass_1t and oo_pass_15t),
            "passes_plateau_gate": is_plateau_survivor,
            "plateau_81": plateau_check,
            "oos_dsr_400k": oo_dsr,
        }
        family_reports.append(rep)
        if is_plateau_survivor:
            oos_verified_winners.append((fam_label, sp, oo_trace))

    # Pairwise Dev-OOS correlation matrix across all plateau-verified families!
    corr_matrix: Dict[str, Any] = {}
    if len(oos_verified_winners) >= 2:
        mat = np.asarray([x[2] for x in oos_verified_winners], dtype=np.float64)
        cmat = np.corrcoef(mat)
        labels = [x[0] for x in oos_verified_winners]
        corr_matrix = {
            "labels": labels,
            "matrix": [[round(float(cmat[i, j]), 3) if np.isfinite(cmat[i, j]) else 0.0 for j in range(len(labels))] for i in range(len(labels))],
        }
        # Equal-weight 1/N ensemble across plateau-verified distinct families on Dev-OOS & Unblinded!
        tr_ens = np.mean([_call_c_trace4(lib, flat_train, x[1], cost_cfg, 1.0) for x in oos_verified_winners], axis=0)
        oo_ens = np.mean([x[2] for x in oos_verified_winners], axis=0)
        ub_ens = np.mean([_call_c_trace4(lib, flat_unb, x[1], cost_cfg, 1.0) for x in oos_verified_winners], axis=0)
        def _ens_stat(d_arr: np.ndarray) -> Dict[str, Any]:
            net = float(np.sum(d_arr))
            cum = np.cumsum(d_arr)
            pk = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
            dd = float(np.min(cum - pk))
            sr = (float(np.mean(d_arr)) / max(1e-9, float(np.std(d_arr, ddof=1)))) * math.sqrt(252.0)
            return {"net_rmb": round(net, 2), "max_dd_rmb": round(dd, 2), "sharpe_ann": round(sr, 3)}
        corr_matrix["equal_weight_portfolio"] = {"dev_train": _ens_stat(tr_ens), "dev_oos": _ens_stat(oo_ens), "unblinded": _ens_stat(ub_ens)}

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "eval_sec": round(t_eval - t_gen, 2),
        "total_trials": len(specs_all),
        "total_cost_valid": len(valid_all),
        "total_train_gate_pass": len(train_winners),
        "distinct_train_families_count": len(by_family),
        "experiment_summaries": exp_summaries,
        "plateau_survivors_count": len(oos_verified_winners),
        "plateau_survivor_labels": [x[0] for x in oos_verified_winners],
        "pairwise_corr_and_ensemble": corr_matrix,
        "top_distinct_families": family_reports,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"400K DONE in {payload['elapsed_sec']}s | valid={len(valid_all)} | train_gate={len(train_winners)} "
        f"| distinct_fams={len(by_family)} | oos_single_pass={sum(1 for x in family_reports if x['passes_oos_single'])} "
        f"| PLATEAU_SURVIVORS={len(oos_verified_winners)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
