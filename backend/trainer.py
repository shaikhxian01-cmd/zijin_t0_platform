"""Purged Walk-Forward optimizer, parameter plateau selector, and Monte Carlo Bootstrap stress tester."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.collectors import build_synced_sector_series
from backend.config import (
    PARAMETER_ROLES,
    UNBLINDED_HOLDOUT_END,
    UNBLINDED_HOLDOUT_START,
    AccountCostConfig,
    T0StrategyParams,
    TARGET_ASSET,
)
from backend.execution_sim import FILL_MODEL_PROVENANCE
from backend.research import (
    build_exit_horizon_diagnostics,
    compute_deflated_sharpe_ratio,
    compute_factor_ablation,
    compute_pbo_cscv,
    compute_setup_event_study,
    evaluate_oos_prob_calibration,
    extract_signal_feature_vector,
    run_nested_calibration_on_samples,
)
from backend.signal_engine import (
    ComputedSignalFrame,
    IntradaySignalContext,
    compute_daily_regime_map,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    normalize_params_for_timeframe,
    precompute_intraday_context,
    summarize_hs300_filter_status,
)
from backend.storage import QuantStorage
from backend.t0_simulator import compute_execution_audit, compute_tail_audit, simulate_t0_portfolio


def _score_simulation(summary: Dict[str, Any], train_days: int) -> float:
    """
    Economic objective centered on base-share cost dilution (annualized_base_alpha_pct)
    with drawdown, minimum sample, and single-direction fragility penalties (SMF-P1-03 / P2-04).
    """
    trades = int(summary.get("total_trades", 0))
    min_trades = max(5, int(train_days * 0.05))
    if trades < min_trades:
        return -999.0 + trades * 0.1
    ann_alpha = float(np.clip(summary.get("annualized_base_alpha_pct", 0.0), -25.0, 40.0))
    max_dd = float(summary.get("max_drawdown_pct", 0.0))
    sharpe = float(np.clip(summary.get("sharpe", 0.0), -3.0, 4.0))
    pf = float(summary.get("profit_factor", 0.0))
    dir_bd = summary.get("direction_breakdown") or {}
    fragility_pen = 0.0
    for d_key in ("LONG_T", "SHORT_T"):
        ds = dir_bd.get(d_key) or {}
        if int(ds.get("trades", 0)) >= 8 and float(ds.get("profit_factor", 1.0)) < 0.75:
            fragility_pen += 1.25

    return (
        ann_alpha * 1.00
        + sharpe * 0.45
        + float(np.clip(pf - 1.0, -1.0, 1.5)) * 0.80
        - max_dd * 0.18
        - fragility_pen
    )


def _score_directional_sim(summary: Dict[str, Any], dir_key: str, train_days: int) -> float:
    """Decoupled directional optimization objective focused on C_T dilution, PF, and drawdown."""
    ds = (summary.get("direction_breakdown") or {}).get(dir_key) or {}
    trades = int(ds.get("trades", 0))
    min_trades = max(4, int(train_days * 0.02))
    if trades < min_trades:
        return -999.0 + trades * 0.1
    ct_ann = float(ds.get("ct_rmb_per_share", 0.0)) * (252.0 / max(1, train_days))
    pf = float(ds.get("profit_factor", 0.0))
    max_dd = float(summary.get("max_drawdown_pct", 0.0))
    return float(np.clip(ct_ann * 10.0, -20.0, 40.0)) + float(np.clip(pf - 1.0, -1.0, 2.0)) * 0.90 - max_dd * 0.15


def _filter_sig_action(sig: Any, keep_action: Optional[str] = None) -> Any:
    if not keep_action:
        return sig
    import copy

    s = copy.copy(sig)
    s.action = [a if a == keep_action else "HOLD" for a in s.action]
    return s


def _evaluate_grid_on_ctx_slice(
    ctx: IntradaySignalContext,
    start_idx: int,
    end_idx: int,
    n_days: int,
    base_params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    grid_axes: Dict[str, List[Any]],
    direction_only: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Evaluate parameter lattice on precomputed ctx[start_idx:end_idx] and compute Manhattan-1 Plateau Scores."""
    keys = list(grid_axes.keys())
    value_lists = [grid_axes[k] for k in keys]
    shape = tuple(len(v) for v in value_lists)

    raw_scores = np.full(shape, -999.0, dtype=np.float64)
    records: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    keep_act = "BUY" if direction_only == "LONG_T" else ("SELL" if direction_only == "SHORT_T" else None)

    index_tuples = list(itertools.product(*[range(s) for s in shape]))
    for idx_t in index_tuples:
        p_dict = base_params.to_dict()
        for dim_i, k in enumerate(keys):
            p_dict[k] = value_lists[dim_i][idx_t[dim_i]]
        cand_params = T0StrategyParams.from_dict(p_dict)
        sig = evaluate_signals_from_context(
            ctx,
            cand_params,
            start_idx=start_idx,
            end_idx=end_idx,
            include_records=False,
        )
        sig_eval = _filter_sig_action(sig, keep_act)
        sim = simulate_t0_portfolio(sig_eval, cand_params, cost_cfg)
        sc = (
            _score_directional_sim(sim["summary"], direction_only, n_days)
            if direction_only in ("LONG_T", "SHORT_T")
            else _score_simulation(sim["summary"], n_days)
        )
        raw_scores[idx_t] = sc
        records[idx_t] = {
            "params": cand_params,
            "summary": sim["summary"],
            "raw_score": round(float(sc), 4),
        }

    candidates: List[Dict[str, Any]] = []
    for idx_t in index_tuples:
        own = float(raw_scores[idx_t])
        if own <= -900.0:
            continue
        neighbor_scores: List[float] = []
        for dim_i, dim_len in enumerate(shape):
            for delta in (-1, 1):
                nb = idx_t[dim_i] + delta
                if 0 <= nb < dim_len:
                    nb_idx = list(idx_t)
                    nb_idx[dim_i] = nb
                    nb_sc = float(raw_scores[tuple(nb_idx)])
                    if nb_sc > -900.0:
                        neighbor_scores.append(nb_sc)
        nb_mean = float(np.mean(neighbor_scores)) if neighbor_scores else own - 1.5
        plateau_score = 0.50 * own + 0.50 * nb_mean
        rec = records[idx_t]
        rec["neighbor_mean_score"] = round(nb_mean, 4)
        rec["plateau_score"] = round(float(plateau_score), 4)
        candidates.append(rec)

    if not candidates:
        best_idx = max(records.keys(), key=lambda k: records[k]["raw_score"])
        rec = records[best_idx]
        rec["neighbor_mean_score"] = rec["raw_score"]
        rec["plateau_score"] = rec["raw_score"]
        candidates.append(rec)

    candidates.sort(key=lambda r: r["plateau_score"], reverse=True)
    return candidates


def build_oos_block_cone(
    daily_curve: Sequence[Dict[str, Any]],
    sleeve_cap: float,
    n_paths: int = 1000,
    horizon_days: int = 242,
    block_len: int = 10,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Moving-Block Bootstrap future 1-year P&L fan cone preserving daily autocorrelation."""
    if not daily_curve or len(daily_curve) < 25:
        return None
    day_pnls = np.array([float(r["day_pnl_rmb"]) for r in daily_curve], dtype=np.float64)
    n_hist = len(day_pnls)
    rng = np.random.default_rng(seed)
    blk = min(block_len, max(5, n_hist // 4))
    n_blocks = (horizon_days + blk - 1) // blk
    starts = rng.integers(0, max(1, n_hist - blk + 1), size=(n_paths, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx_3d = (starts[:, :, None] + offsets) % n_hist
    sampled = day_pnls[idx_3d].reshape(n_paths, n_blocks * blk)[:, :horizon_days]
    cum_paths = np.cumsum(sampled, axis=1)

    step_idx = np.linspace(0, horizon_days - 1, 25, dtype=int)
    sub = cum_paths[:, step_idx]
    p5, p25, p50, p75, p95 = np.percentile(sub, [5, 25, 50, 75, 95], axis=0)
    end_vals = cum_paths[:, -1]
    return {
        "n_paths": n_paths,
        "horizon_days": horizon_days,
        "block_len": blk,
        "x_days": [int(x + 1) for x in step_idx],
        "p5": np.round(p5, 0).tolist(),
        "p25": np.round(p25, 0).tolist(),
        "p50": np.round(p50, 0).tolist(),
        "p75": np.round(p75, 0).tolist(),
        "p95": np.round(p95, 0).tolist(),
        "win_prob_pct": round(float(np.mean(end_vals > 0) * 100.0), 1),
        "median_1y_pnl": round(float(np.median(end_vals)), 0),
        "median_1y_roi_pct": round(float(np.median(end_vals) / max(sleeve_cap, 1.0) * 100.0), 1),
        "var95_1y": round(float(np.percentile(end_vals, 5)), 0),
    }


def run_bootstrap_stress_test(
    oos_trades: List[Dict[str, Any]],
    cost_cfg: AccountCostConfig,
    ref_price: float,
    n_iter: int = 5000,
    daily_curve: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Stress-test realized OOS trades via Bootstrap resampling, 2x/3x slippage, and top-5% luck removal."""
    lot_shares = max(100, (int(cost_cfg.t_shares_per_trade) // 100) * 100)
    sleeve_cap = max(1.0, lot_shares * max(1.0, ref_price))
    n = len(oos_trades)

    if n == 0:
        return {
            "iterations": n_iter,
            "n_trades": 0,
            "bootstrap_method": "moving_block",
            "block_len": 0,
            "prob_profit_pct": 0.0,
            "pnl_rmb_p05": 0.0,
            "pnl_rmb_p50": 0.0,
            "pnl_rmb_p95": 0.0,
            "max_dd_pct_p95": 0.0,
            "max_losing_streak_p95": 0,
            "luck_removed_dropped": 0,
            "luck_removed_pnl_rmb": 0.0,
            "luck_removed_pf": 0.0,
            "slippage_stress": [],
        }

    pnls = np.array([float(t["net_pnl_rmb"]) for t in oos_trades], dtype=np.float64)
    rng = np.random.default_rng(42)

    # Moving-Block Bootstrap preserving multi-day / streak autocorrelation (P2-02)
    if daily_curve and len(daily_curve) >= 10:
        day_dates = [str(r["trade_date"]) for r in daily_curve]
        day_pnls = np.array([float(r["day_pnl_rmb"]) for r in daily_curve], dtype=np.float64)
        n_days = len(day_pnls)
        blk = min(10, max(2, n_days // 4))
        n_blocks = (n_days + blk - 1) // blk
        starts = rng.integers(0, max(1, n_days - blk + 1), size=(n_iter, n_blocks))
        offsets = np.arange(blk)[None, None, :]
        idx_mat = (starts[:, :, None] + offsets).reshape(n_iter, n_blocks * blk)[:, :n_days] % n_days
        sampled_days = day_pnls[idx_mat]  # shape (n_iter, n_days)
        cum_days = np.cumsum(sampled_days, axis=1)
        boot_totals = cum_days[:, -1]
        eq_days = sleeve_cap + cum_days
        peaks = np.maximum.accumulate(eq_days, axis=1)
        peaks = np.maximum(peaks, sleeve_cap)
        dd_days = np.where(peaks > 0, (peaks - eq_days) / peaks, 0.0)
        boot_dds = np.max(dd_days, axis=1) * 100.0

        trades_by_day: Dict[str, List[float]] = {d: [] for d in day_dates}
        for t in oos_trades:
            trades_by_day.setdefault(str(t["trade_date"]), []).append(float(t["net_pnl_rmb"]))
        day_trade_lists = [trades_by_day.get(d, []) for d in day_dates]

        streak_iters = min(n_iter, 1500)
        boot_streaks = np.empty(streak_iters, dtype=np.int32)
        for k in range(streak_iters):
            max_streak = 0
            cur_streak = 0
            for d_idx in idx_mat[k]:
                for tp in day_trade_lists[int(d_idx)]:
                    if tp <= 0:
                        cur_streak += 1
                        if cur_streak > max_streak:
                            max_streak = cur_streak
                    else:
                        cur_streak = 0
            boot_streaks[k] = max_streak
    else:
        blk = min(5, max(2, n // 4)) if n >= 8 else 1
        n_blocks = (n + blk - 1) // blk
        starts = rng.integers(0, max(1, n - blk + 1), size=(n_iter, n_blocks))
        offsets = np.arange(blk)[None, None, :]
        idx_mat = (starts[:, :, None] + offsets).reshape(n_iter, n_blocks * blk)[:, :n] % n
        sampled = pnls[idx_mat]
        cum = np.cumsum(sampled, axis=1)
        boot_totals = cum[:, -1]
        eq = sleeve_cap + cum
        peaks = np.maximum(np.maximum.accumulate(eq, axis=1), sleeve_cap)
        boot_dds = np.max(np.where(peaks > 0, (peaks - eq) / peaks, 0.0), axis=1) * 100.0

        boot_streaks = np.empty(n_iter, dtype=np.int32)
        for k in range(n_iter):
            max_streak = 0
            cur_streak = 0
            for x in sampled[k]:
                if x <= 0:
                    cur_streak += 1
                    if cur_streak > max_streak:
                        max_streak = cur_streak
                else:
                    cur_streak = 0
            boot_streaks[k] = max_streak

    sorted_pnls = np.sort(pnls)
    drop_cnt = max(1, int(np.ceil(n * 0.05))) if n >= 10 else 0
    trimmed = sorted_pnls[: n - drop_cnt] if drop_cnt > 0 else sorted_pnls
    trim_wins = float(np.sum(trimmed[trimmed > 0]))
    trim_losses = abs(float(np.sum(trimmed[trimmed <= 0])))
    trim_pf = (trim_wins / trim_losses) if trim_losses > 1e-6 else (5.0 if trim_wins > 0 else 0.0)

    slip_rows: List[Dict[str, Any]] = []
    base_ticks = float(cost_cfg.slippage_ticks)
    base_sh = max(1, int(cost_cfg.base_shares))
    for ticks in (1.0, 1.5, 2.0):
        extra_ticks = max(0.0, float(ticks) - base_ticks)
        extra_cost_per_trade = 2.0 * extra_ticks * float(cost_cfg.tick_size) * lot_shares
        adj_pnls = pnls - extra_cost_per_trade
        adj_sum = float(np.sum(adj_pnls))
        adj_wins = adj_pnls[adj_pnls > 0]
        adj_losses = adj_pnls[adj_pnls <= 0]
        gw = float(np.sum(adj_wins)) if len(adj_wins) else 0.0
        gl = abs(float(np.sum(adj_losses))) if len(adj_losses) else 0.0
        pf_s = (gw / gl) if gl > 1e-6 else (5.0 if gw > 0 else 0.0)
        slip_rows.append(
            {
                "slippage_ticks_per_side": ticks,
                "net_pnl_rmb": round(adj_sum, 2),
                "ct_rmb_per_share": round(adj_sum / base_sh, 5),
                "sleeve_ret_pct": round((adj_sum / sleeve_cap) * 100.0, 3),
                "win_rate_pct": round((len(adj_wins) / n) * 100.0, 1),
                "profit_factor": round(min(99.9, pf_s), 2),
            }
        )

    return {
        "iterations": n_iter,
        "n_trades": n,
        "bootstrap_method": f"moving_block_{blk}d" if (daily_curve and len(daily_curve) >= 10) else f"moving_block_{blk}t",
        "block_len": int(blk),
        "prob_profit_pct": round(float(np.mean(boot_totals > 0)) * 100.0, 1),
        "pnl_rmb_p05": round(float(np.percentile(boot_totals, 5)), 2),
        "pnl_rmb_p50": round(float(np.percentile(boot_totals, 50)), 2),
        "pnl_rmb_p95": round(float(np.percentile(boot_totals, 95)), 2),
        "max_dd_pct_p95": round(float(np.percentile(boot_dds, 95)), 3),
        "max_losing_streak_p95": int(np.percentile(boot_streaks, 95)),
        "luck_removed_dropped": drop_cnt,
        "luck_removed_pnl_rmb": round(float(np.sum(trimmed)), 2),
        "luck_removed_pf": round(min(99.9, trim_pf), 2),
        "slippage_stress": slip_rows,
        "future_cone": build_oos_block_cone(daily_curve or [], sleeve_cap),
    }


def _score_execution_aware_candidate(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    train_days: int,
    risk_reference_capital: float,
    stage1_plateau_score: float,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Tuple[float, Dict[str, Any]]:
    """
    Stage-2 execution-aware candidate scorer evaluated strictly inside the training slice:
    combines median/p25 CRN conservative realistic C_T, PF, drawdown, 1.5-tick stress survival,
    sub-period temporal consistency, and tail-concentration penalty.
    Note: Still uses `MODEL_ESTIMATED_CONSERVATIVE_NO_L2` (not empirical broker fills).
    """
    base_sh = max(1, int(cost_cfg.base_shares))
    d_cfg = {**cost_cfg.to_dict(), "exec_mode": "realistic"}
    nets: List[float] = []
    pfs: List[float] = []
    dds: List[float] = []
    trade_cnts: List[int] = []
    ref_daily: List[float] = []
    ref_trades: List[Dict[str, Any]] = []

    for idx_s, sd in enumerate(seeds):
        c_sd = AccountCostConfig(**{**d_cfg, "exec_seed": int(sd)})
        sim_s = simulate_t0_portfolio(
            sig, params, c_sd, apply_circuit_breaker=True, risk_reference_capital=risk_reference_capital
        )
        sm = sim_s["summary"]
        nets.append(float(sm.get("net_pnl_rmb", 0.0)))
        pfs.append(float(sm.get("profit_factor", 0.0)))
        dds.append(float(sm.get("max_drawdown_pct", 0.0)))
        trade_cnts.append(int(sm.get("total_trades", 0)))
        if idx_s == 0:
            ref_daily = [float(r.get("day_pnl_rmb", 0.0)) for r in (sim_s.get("daily_curve") or [])]
            ref_trades = sim_s.get("trades") or []

    c_stress = AccountCostConfig(
        **{**d_cfg, "exec_seed": int(seeds[0]), "slippage_ticks": max(1.5, float(cost_cfg.slippage_ticks) + 0.5)}
    )
    sm_stress = simulate_t0_portfolio(
        sig, params, c_stress, apply_circuit_breaker=True, risk_reference_capital=risk_reference_capital
    )["summary"]
    stress_net = float(sm_stress.get("net_pnl_rmb", 0.0))

    med_trades = float(np.median(trade_cnts)) if trade_cnts else 0.0
    min_req = max(4, int(train_days * 0.02))
    if med_trades < min_req:
        return round(-900.0 + med_trades * 0.5, 4), {
            "med_real_net_rmb": round(float(np.median(nets)) if nets else 0.0, 2),
            "p25_real_net_rmb": round(float(np.percentile(nets, 25)) if nets else 0.0, 2),
            "stress_1_5t_net_rmb": round(stress_net, 2),
            "med_trades": int(round(med_trades)),
            "subperiod_pos_frac": 0.0,
        }

    med_net = float(np.median(nets))
    p25_net = float(np.percentile(nets, 25))
    med_pf = float(np.median(pfs))
    med_dd = float(np.median(dds))

    ann_scale = 252.0 / max(1, train_days)
    med_ct_ann = (med_net / base_sh) * ann_scale
    p25_ct_ann = (p25_net / base_sh) * ann_scale
    stress_ct_ann = (stress_net / base_sh) * ann_scale

    # Temporal sub-period stability across chronological training chunks
    n_sub = 3 if len(ref_daily) >= 60 else 2
    sub_pos_cnt = 0
    if len(ref_daily) >= n_sub * 3:
        for ch in np.array_split(np.asarray(ref_daily, dtype=np.float64), n_sub):
            if float(np.sum(ch)) > 0.0:
                sub_pos_cnt += 1
    sub_frac = sub_pos_cnt / max(1, n_sub)

    # Tail concentration penalty on single lucky trade dependency
    conc_pen = 0.0
    if ref_trades:
        wins = [float(t["net_pnl_rmb"]) for t in ref_trades if float(t.get("net_pnl_rmb", 0.0)) > 0.0]
        tot_w = sum(wins)
        if tot_w > 1e-6 and (max(wins) / tot_w) > 0.45 and len(ref_trades) < 25:
            conc_pen = 1.5

    score = (
        float(np.clip(med_ct_ann * 10.0, -25.0, 40.0)) * 0.45
        + float(np.clip(p25_ct_ann * 10.0, -25.0, 35.0)) * 0.30
        + float(np.clip(stress_ct_ann * 10.0, -25.0, 35.0)) * 0.15
        + float(np.clip(med_pf - 1.0, -1.0, 2.0)) * 1.40
        - med_dd * 0.18
        + sub_frac * 1.25
        + float(np.clip(stage1_plateau_score, -10.0, 15.0)) * 0.05
        - conc_pen
    )
    return round(float(score), 4), {
        "med_real_net_rmb": round(med_net, 2),
        "p25_real_net_rmb": round(p25_net, 2),
        "min_real_net_rmb": round(float(np.min(nets)), 2),
        "stress_1_5t_net_rmb": round(stress_net, 2),
        "med_pf": round(med_pf, 2),
        "med_dd_pct": round(med_dd, 3),
        "med_trades": int(round(med_trades)),
        "subperiod_pos_frac": round(sub_frac, 3),
        "conc_penalty": conc_pen,
    }


def _optimize_dual_strategy_slice(
    ctx: IntradaySignalContext,
    start_idx: int,
    end_idx: int,
    n_days: int,
    base_params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    selection_mode: str = "deterministic",
    risk_reference_capital: float = 1000000.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Independently optimize LONG_T and SHORT_T plateaus first, then merge and rank top joint configs (optionally Stage-2 realistic)."""
    long_axes = {
        "exhaust_drop_3d_pct": [2.2, 2.5, 3.0],
        "tp_long_pct": [1.0, 1.3, 1.6],
        "sl_long_pct": [1.4, 1.6, 1.9],
    }
    short_axes = {
        "surge_up_1d_pct": [2.2, 2.5],
        "gap_fade_pct": [1.1, 1.3],
        "tp_surge_pct": [0.9, 1.1],
        "tp_short_pct": [1.1, 1.3],
        "sl_pct": [1.6, 1.8],
    }
    if str(getattr(base_params, "long_t_mode", "legacy_exhaust")) == "paused_shadow":
        # Keep grid identical without wasting identical paused-LONG evaluations
        long_ranked = _evaluate_grid_on_ctx_slice(
            ctx, start_idx=start_idx, end_idx=end_idx, n_days=n_days,
            base_params=base_params, cost_cfg=cost_cfg,
            grid_axes={k: [v[0]] for k, v in long_axes.items()}, direction_only="LONG_T",
        )
        top_long_slice = long_ranked[:1]
        top_short_slice = None  # populated after short_ranked
    else:
        long_ranked = _evaluate_grid_on_ctx_slice(
            ctx, start_idx=start_idx, end_idx=end_idx, n_days=n_days,
            base_params=base_params, cost_cfg=cost_cfg, grid_axes=long_axes, direction_only="LONG_T",
        )
        top_long_slice = long_ranked[:3]
        top_short_slice = None

    short_ranked = _evaluate_grid_on_ctx_slice(
        ctx, start_idx=start_idx, end_idx=end_idx, n_days=n_days,
        base_params=base_params, cost_cfg=cost_cfg, grid_axes=short_axes, direction_only="SHORT_T",
    )
    if top_short_slice is None:
        top_short_slice = short_ranked[: (8 if len(top_long_slice) == 1 else 3)]

    merged_candidates: List[Dict[str, Any]] = []
    seen_sigs = set()
    for lr in top_long_slice:
        for sr in top_short_slice:
            md = {
                **base_params.to_dict(),
                "exhaust_drop_3d_pct": lr["params"].exhaust_drop_3d_pct,
                "tp_long_pct": lr["params"].tp_long_pct,
                "sl_long_pct": lr["params"].sl_long_pct,
                "surge_up_1d_pct": sr["params"].surge_up_1d_pct,
                "gap_fade_pct": sr["params"].gap_fade_pct,
                "tp_surge_pct": sr["params"].tp_surge_pct,
                "tp_short_pct": sr["params"].tp_short_pct,
                "sl_pct": sr["params"].sl_pct,
            }
            key = tuple(md[k] for k in (*long_axes.keys(), *short_axes.keys()))
            if key in seen_sigs:
                continue
            seen_sigs.add(key)
            mp = T0StrategyParams.from_dict(md)
            sig_m = evaluate_signals_from_context(ctx, mp, start_idx=start_idx, end_idx=end_idx, include_records=False)
            sim_m = simulate_t0_portfolio(sig_m, mp, cost_cfg)
            raw_sc = _score_simulation(sim_m["summary"], n_days)
            comb_sc = round(0.5 * raw_sc + 0.25 * float(lr["plateau_score"]) + 0.25 * float(sr["plateau_score"]), 4)
            merged_candidates.append(
                {
                    "params": mp,
                    "summary": sim_m["summary"],
                    "raw_score": round(float(raw_sc), 4),
                    "neighbor_mean_score": round(float((lr["plateau_score"] + sr["plateau_score"]) * 0.5), 4),
                    "plateau_score": comb_sc,
                    "stage1_plateau_score": comb_sc,
                    "trials_count": len(long_ranked) + len(short_ranked),
                }
            )
    merged_candidates.sort(key=lambda r: r["plateau_score"], reverse=True)

    if str(selection_mode) == "realistic_two_stage" and merged_candidates:
        for cand in merged_candidates[:8]:
            sig_c = evaluate_signals_from_context(ctx, cand["params"], start_idx=start_idx, end_idx=end_idx, include_records=False)
            ex_sc, s2_meta = _score_execution_aware_candidate(
                sig_c,
                cand["params"],
                cost_cfg,
                n_days,
                risk_reference_capital=risk_reference_capital,
                stage1_plateau_score=float(cand["stage1_plateau_score"]),
            )
            cand["exec_aware_score"] = ex_sc
            cand["stage2_metrics"] = s2_meta
            cand["plateau_score"] = ex_sc
        merged_candidates[:8] = sorted(merged_candidates[:8], key=lambda r: r["plateau_score"], reverse=True)
        merged_candidates.sort(key=lambda r: r.get("exec_aware_score", -1e9), reverse=True)

    return (
        merged_candidates,
        {"params": long_ranked[0]["params"].to_dict(), "plateau_score": long_ranked[0]["plateau_score"], "summary": long_ranked[0]["summary"], "n_grid_evaluated": len(long_ranked)},
        {"params": short_ranked[0]["params"].to_dict(), "plateau_score": short_ranked[0]["plateau_score"], "summary": short_ranked[0]["summary"], "n_grid_evaluated": len(short_ranked)},
    )


def _stitch_causal_signal_frames(
    segments: Sequence[Tuple[int, int, ComputedSignalFrame]],
) -> Tuple[ComputedSignalFrame, List[int]]:
    """
    Chronologically stitch per-fold OOS ComputedSignalFrames into ONE unique canonical signal frame,
    tagging every candidate BUY/SELL signal with a unique deterministic `event_id` and preserving
    the global `ctx` bar index mapping (`global_bar_map`).
    """
    ts: List[str] = []
    trade_date: List[str] = []
    hhmm: List[str] = []
    action: List[str] = []
    reason: List[str] = []
    setup_type: List[str] = []
    event_ids: List[str] = []
    fold_tags: List[int] = []
    global_bar_map: List[int] = []

    arr_fields = (
        "open", "high", "low", "close", "volume_hands", "vwap", "local_ema", "anchor",
        "upper", "lower", "atr", "vol_ratio", "price_z", "sector_ret", "zijin_ret",
        "sector_div_z", "comp_z", "buy_thresh", "sell_thresh", "rt_cost_rate",
        "expected_edge_rate", "regime_score", "tp_pct", "sl_pct", "max_hold",
    )
    arr_chunks: Dict[str, List[np.ndarray]] = {k: [] for k in arr_fields}

    for fold_num, ctx_start_bar, seg in segments:
        m = len(seg.ts)
        ts.extend(seg.ts)
        trade_date.extend(seg.trade_date)
        hhmm.extend(seg.hhmm)
        action.extend(seg.action)
        reason.extend(seg.reason)
        setup_type.extend(seg.setup_type)
        fold_tags.extend([fold_num] * m)
        for j in range(m):
            global_bar_map.append(ctx_start_bar + j)
            act_j = seg.action[j]
            if act_j in ("BUY", "SELL"):
                st_j = seg.setup_type[j] or ("MR_L" if act_j == "BUY" else "MR_S")
                d_str = str(seg.trade_date[j]).replace("-", "")
                hm_str = str(seg.hhmm[j]).replace(":", "")
                dir_tag = "L" if act_j == "BUY" else "S"
                event_ids.append(f"evt_F{fold_num}_{d_str}_{hm_str}_{dir_tag}_{st_j}")
            else:
                event_ids.append("")
        for k in arr_fields:
            arr_chunks[k].append(getattr(seg, k))

    concat_arrays = {
        k: (np.concatenate(v) if v else np.array([], dtype=np.float64))
        for k, v in arr_chunks.items()
    }
    stitched = ComputedSignalFrame(
        ts=ts,
        trade_date=trade_date,
        hhmm=hhmm,
        **concat_arrays,
        action=action,
        reason=reason,
        setup_type=setup_type,
        bar_records=[],
        event_ids=event_ids,
        fold_tags=fold_tags,
    )
    return stitched, global_bar_map


def run_execution_realism_matrix(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    risk_reference_capital: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Run ALL execution sensitivity & conservative limit-order physics scenarios on the IDENTICAL
    canonical causal signal stream `sig` (zero cross-window mixing).
    """
    base_d = cost_cfg.to_dict()
    scenarios = [
        ("1.0 Tick + 触价即成 (理论基线)", {**base_d, "exec_mode": "deterministic", "slippage_ticks": 1.0, "limit_miss_tol": 0.0}, False),
        ("1.5 Tick + 触价即成", {**base_d, "exec_mode": "deterministic", "slippage_ticks": 1.5, "limit_miss_tol": 0.0}, False),
        ("2.0 Tick + 触价即成", {**base_d, "exec_mode": "deterministic", "slippage_ticks": 2.0, "limit_miss_tol": 0.0}, False),
        ("1.0 Tick + 穿价1Tick (理论队列)", {**base_d, "exec_mode": "deterministic", "slippage_ticks": 1.0, "limit_miss_tol": float(cost_cfg.tick_size)}, False),
        (
            "限价模拟-宽松 (模型估计|0t延迟/72%基础成/15%量限/0.5t重挂)",
            {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.0, "submit_delay_ticks": 0.0, "queue_base_fill": 0.72, "repeg_penalty_ticks": 0.5},
            False,
        ),
        (
            "限价模拟-保守基准 (模型估计|0.5t延迟/58%成/15%量限/1t重挂)",
            {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.0, "submit_delay_ticks": 0.5, "queue_base_fill": 0.58, "repeg_penalty_ticks": 1.0},
            False,
        ),
        (
            "限价模拟-保+独立熔断 (真实限价核心口径)",
            {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.0, "submit_delay_ticks": 0.5, "queue_base_fill": 0.58, "repeg_penalty_ticks": 1.0},
            True,
        ),
        (
            "限价模拟-严苛压力 (模型估计|1.0t延迟/45%成/15%量限/1.5t重挂)",
            {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.5, "submit_delay_ticks": 1.0, "queue_base_fill": 0.45, "repeg_penalty_ticks": 1.5},
            True,
        ),
    ]
    rows: List[Dict[str, Any]] = []
    realistic_base_sim: Dict[str, Any] = {}
    for label, cfg_dict, use_cb in scenarios:
        c_s = AccountCostConfig.from_dict(cfg_dict)
        sim_s = simulate_t0_portfolio(
            sig, params, c_s, apply_circuit_breaker=use_cb, risk_reference_capital=risk_reference_capital
        )
        sm = sim_s["summary"]
        ea = sm.get("execution_audit") or {}
        if label.startswith("限价模拟-保+独立熔断"):
            realistic_base_sim = sim_s
        rows.append(
            {
                "scenario": label,
                "exec_mode": ea.get("exec_mode", "deterministic"),
                "provenance": ea.get("fill_model_provenance", "DETERMINISTIC_THEORY"),
                "cb_enabled": use_cb,
                "slippage_ticks": float(c_s.slippage_ticks),
                "limit_miss_tol": float(c_s.limit_miss_tol),
                "candidate_signals": int(ea.get("candidate_signals_cnt", sm.get("total_trades", 0))),
                "trades": int(sm.get("total_trades", 0)),
                "unfilled_cnt": int(ea.get("unfilled_expired_cnt", 0)),
                "partial_cnt": int(ea.get("partial_fill_cnt", 0)),
                "avg_fill_prob_pct": float(ea.get("avg_fill_forecast_pct", ea.get("avg_fill_prob_pct", 100.0))),
                "avg_expost_path_fill_score_pct": float(ea.get("avg_expost_path_fill_score_pct", 100.0)),
                "simulated_fill_rate_pct": float(ea.get("simulated_fill_rate_pct", 100.0)),
                "win_rate_pct": float(sm.get("win_rate_pct", 0.0)),
                "profit_factor": float(sm.get("profit_factor", 0.0)),
                "net_pnl_rmb": float(sm.get("net_pnl_rmb", 0.0)),
                "ct_rmb_per_share": float(sm.get("ct_rmb_per_share", 0.0)),
                "max_drawdown_pct": float(sm.get("max_drawdown_pct", 0.0)),
                "unfilled_opp_pnl_rmb": float(ea.get("unfilled_opp_pnl_rmb", 0.0)),
                "tp_grazed_miss_cnt": int((sm.get("path_audit") or {}).get("tp_grazed_miss_cnt", 0)),
            }
        )
    return rows, realistic_base_sim


def run_execution_seed_sensitivity(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    risk_reference_capital: Optional[float] = None,
    n_seeds: int = 200,
) -> Dict[str, Any]:
    """
    Evaluate queue-uncertainty distribution over `n_seeds` Common Random Numbers (CRN) on the fixed
    canonical OOS signal stream (post-optimization evaluation only; never used to tune parameters).
    """
    k_seeds = max(5, int(n_seeds))
    base_seed = int(getattr(cost_cfg, "exec_seed", 42) or 42)
    base_d = cost_cfg.to_dict()
    profiles = {
        "conservative_cb": {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.0, "submit_delay_ticks": 0.5, "queue_base_fill": 0.58, "repeg_penalty_ticks": 1.0},
        "relaxed_cb": {**base_d, "exec_mode": "realistic", "slippage_ticks": 1.0, "submit_delay_ticks": 0.0, "queue_base_fill": 0.72, "repeg_penalty_ticks": 0.5},
    }
    raw_series: Dict[str, List[Dict[str, float]]] = {p: [] for p in profiles}
    for s_idx in range(k_seeds):
        sd = base_seed + s_idx
        for p_name, p_dict in profiles.items():
            c_s = AccountCostConfig.from_dict({**p_dict, "exec_seed": sd})
            sim = simulate_t0_portfolio(
                sig, params, c_s, apply_circuit_breaker=True, risk_reference_capital=risk_reference_capital
            )
            sm = sim["summary"]
            ea = sm.get("execution_audit") or {}
            cand = max(1, int(ea.get("cb_permitted_cnt", 0) or sm.get("total_trades", 0)))
            fill_cnt = int(ea.get("filled_trades_cnt", sm.get("total_trades", 0)))
            raw_series[p_name].append(
                {
                    "net": float(sm.get("net_pnl_rmb", 0.0)),
                    "ct": float(sm.get("ct_rmb_per_share", 0.0)),
                    "pf": float(sm.get("profit_factor", 0.0)),
                    "wr": float(sm.get("win_rate_pct", 0.0)),
                    "fill_rate": (fill_cnt / cand) * 100.0 if cand > 0 else 0.0,
                }
            )

    def _dist(vals: List[float], digits: int = 2) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "p05": round(float(np.percentile(arr, 5)), digits),
            "p50": round(float(np.percentile(arr, 50)), digits),
            "p95": round(float(np.percentile(arr, 95)), digits),
            "mean": round(float(np.mean(arr)), digits),
        }

    out: Dict[str, Any] = {
        "n_seeds": k_seeds,
        "crn_base_seed": base_seed,
        "provenance": FILL_MODEL_PROVENANCE,
        "crn_interpretation": "FIXED_PATH_QUEUE_SENSITIVITY_NOT_LIVE_WIN_PROB",
    }
    for p_name, rows_p in raw_series.items():
        nets = [r["net"] for r in rows_p]
        seed_pos_pct = round((sum(1 for v in nets if v > 0) / k_seeds) * 100.0, 1)
        out[p_name] = {
            "crn_profitable_seed_pct": seed_pos_pct,
            "prob_profit_pct": seed_pos_pct,
            "net_pnl_rmb": _dist(nets, 2),
            "ct_rmb_per_share": _dist([r["ct"] for r in rows_p], 5),
            "profit_factor": _dist([r["pf"] for r in rows_p], 2),
            "win_rate_pct": _dist([r["wr"] for r in rows_p], 2),
            "model_trigger_rate_pct": _dist([r["fill_rate"] for r in rows_p], 1),
        }
    paired_ct_deltas = [
        raw_series["relaxed_cb"][i]["ct"] - raw_series["conservative_cb"][i]["ct"]
        for i in range(k_seeds)
    ]
    out["crn_paired_relaxed_minus_conservative_ct"] = _dist(paired_ct_deltas, 5)
    return out


def compute_canonical_oos_ablation(
    ctx: IntradaySignalContext,
    fold_specs: List[Tuple[int, int, int, T0StrategyParams]],
    params0: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    base_shares: int,
    risk_reference_capital: float,
    canonical_oos_sig: ComputedSignalFrame,
    canonical_theo_sim: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Counterfactual ablation strictly over the identical F1..Fk OOS folds using each fold's actual
    causal selected parameters, returning changed/filtered `event_id` inventories per stage.
    """
    oos_days = len(set(canonical_oos_sig.trade_date)) if canonical_oos_sig.trade_date else 0
    rows: List[Dict[str, Any]] = [
        {
            "stage": "0-T 基线 (不做T)",
            "provenance": "CANONICAL_OOS_COUNTERFACTUAL",
            "n_days": oos_days,
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_rmb": 0.0,
            "wool_per_share_rmb": 0.0,
            "ct_rmb_per_share": 0.0,
            "max_drawdown_pct": 0.0,
            "delta_pnl_rmb": 0.0,
            "filtered_vs_prev_cnt": 0,
            "filtered_event_ids_sample": [],
        }
    ]

    ctx_bare = copy.copy(ctx)
    ctx_bare.knife_block = np.zeros_like(ctx.knife_block)
    ctx_bare.breakout_block = np.zeros_like(ctx.breakout_block)
    ctx_bare.sector_avail = np.zeros_like(ctx.sector_avail)
    ctx_bare.sector_crash_lock = np.zeros_like(ctx.sector_crash_lock)

    ctx_vol = copy.copy(ctx)
    ctx_vol.sector_avail = np.zeros_like(ctx.sector_avail)
    ctx_vol.sector_crash_lock = np.zeros_like(ctx.sector_crash_lock)

    def _run_stage(stage_ctx: IntradaySignalContext, override_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], set[str]]:
        segs: List[Tuple[int, int, ComputedSignalFrame]] = []
        for fnum, s_b, e_b, w_p in fold_specs:
            p_stage = T0StrategyParams(**{**w_p.to_dict(), **override_dict}) if override_dict else w_p
            sg = evaluate_signals_from_context(stage_ctx, p_stage, start_idx=s_b, end_idx=e_b, include_records=False)
            segs.append((fnum, s_b, sg))
        st_sig, _ = _stitch_causal_signal_frames(segs)
        sim_st = simulate_t0_portfolio(
            st_sig, params0, cost_cfg, apply_circuit_breaker=False, risk_reference_capital=risk_reference_capital
        )
        evts = {str(e.get("event_id")) for e in (sim_st.get("event_ledger") or []) if e.get("event_id")}
        return sim_st["summary"], evts

    sm_bare, ev_bare = _run_stage(
        ctx_bare,
        {
            "use_hs300_rs_filter": False,
            "use_gap_sector_filter": False,
            "ma60_lock_enabled": False,
            "sector_crash_pct": 99.0,
            "vol_break": 9.9,
            "consec_bear_limit": 9,
        },
    )
    sm_vol, ev_vol = _run_stage(
        ctx_vol, {"use_hs300_rs_filter": False, "use_gap_sector_filter": False, "ma60_lock_enabled": False}
    )
    sm_ma, ev_ma = _run_stage(
        ctx_vol, {"use_hs300_rs_filter": False, "use_gap_sector_filter": False, "ma60_lock_enabled": True}
    )
    sm_sec, ev_sec = _run_stage(
        ctx, {"use_hs300_rs_filter": False, "use_gap_sector_filter": True, "ma60_lock_enabled": True}
    )
    sm_full = _aggregate_oos_summary(
        canonical_theo_sim["trades"],
        canonical_theo_sim["daily_curve"],
        {"knife": 0, "sector": 0, "breakout": 0, "ma60": 0, "hs300": 0, "gap_trend": 0, "low_edge": 0},
        max(1.0, risk_reference_capital / max(1, base_shares) * max(100, cost_cfg.t_shares_per_trade)),
        risk_reference_capital,
        base_shares=base_shares,
        event_ledger=canonical_theo_sim.get("event_ledger"),
        is_realistic=False,
    )
    ev_full = {str(e.get("event_id")) for e in (canonical_theo_sim.get("event_ledger") or []) if e.get("event_id")}

    prev_pnl = 0.0
    prev_evts: set[str] = set()
    for lbl, sm_cur, ev_cur in (
        ("1. 无过滤裸结构触发 (三策略因果同折参数)", sm_bare, ev_bare),
        ("2. + ToD量能/防飞刀过滤", sm_vol, ev_vol),
        ("3. + MA60 趋势硬拦截", sm_ma, ev_ma),
        ("4. + 等权金铜板块联动过滤", sm_sec, ev_sec),
        ("5. + 沪深300相对强弱 (唯一因果母集完整策略)", sm_full, ev_full),
    ):
        net_val = float(sm_cur.get("net_pnl_rmb", 0.0))
        filtered_out = sorted(prev_evts - ev_cur) if prev_evts else []
        rows.append(
            {
                "stage": lbl,
                "provenance": "CANONICAL_OOS_COUNTERFACTUAL",
                "n_days": int(sm_cur.get("n_days", oos_days)),
                "trades": int(sm_cur.get("total_trades", 0)),
                "win_rate_pct": float(sm_cur.get("win_rate_pct", 0.0)),
                "profit_factor": float(sm_cur.get("profit_factor", 0.0)),
                "net_pnl_rmb": round(net_val, 2),
                "wool_per_share_rmb": float(sm_cur.get("wool_per_share_rmb", 0.0)),
                "ct_rmb_per_share": float(sm_cur.get("ct_rmb_per_share", 0.0)),
                "max_drawdown_pct": float(sm_cur.get("max_drawdown_pct", 0.0)),
                "delta_pnl_rmb": round(net_val - prev_pnl, 2) if not lbl.startswith("1.") else round(net_val, 2),
                "filtered_vs_prev_cnt": len(filtered_out),
                "filtered_event_ids_sample": filtered_out[:12],
            }
        )
        prev_pnl = net_val
        prev_evts = ev_cur
    return rows


def _hash_df_cols(df: Optional[pd.DataFrame], candidate_cols: Sequence[str]) -> str:
    if df is None or df.empty:
        return "EMPTY"
    cols = [c for c in candidate_cols if c in df.columns]
    if not cols:
        cols = list(df.columns)
    sub = df[cols].copy()
    for c in cols:
        if sub[c].dtype == object:
            sub[c] = sub[c].fillna("").astype(str)
    return hashlib.sha256(pd.util.hash_pandas_object(sub, index=False).values.tobytes()).hexdigest()


def _compute_data_snapshot_hash(
    target_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    fallback_5m_df: Optional[pd.DataFrame] = None,
) -> Tuple[str, Dict[str, str]]:
    comp = {
        "target_bars": _hash_df_cols(target_df, ("ts", "open", "high", "low", "close", "volume_hands", "amount", "vwap", "source")),
        "daily_bars": _hash_df_cols(daily_df, ("trade_date", "open", "high", "low", "close", "volume_hands", "amount", "source")),
        "sector_sync": _hash_df_cols(sector_df, ("ts", "sector_ret", "hs300_ret", "sector_available", "hs300_available", "hs300_source")),
        "fallback_5m": _hash_df_cols(fallback_5m_df, ("ts", "open", "high", "low", "close", "volume_hands", "source")) if fallback_5m_df is not None else "NONE",
    }
    root = hashlib.sha256(json.dumps(comp, sort_keys=True).encode("utf-8")).hexdigest()
    return root, comp


def run_walk_forward_training(
    storage: QuantStorage,
    timeframe: str = "5m",
    lookback_days: int = 0,
    n_folds: int = 5,
    purge_days: Optional[int] = None,
    embargo_days: Optional[int] = None,
    base_params: Optional[T0StrategyParams] = None,
    cost_cfg: Optional[AccountCostConfig] = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    selection_mode: str = "deterministic",
) -> Dict[str, Any]:
    """
    Execute Purged+Embargoed Rolling Walk-Forward optimization generating ONE Canonical Causal OOS
    Signal Frame (`causal_oos_sig` with unique `event_id`s), deriving ALL downstream stress, lifecycle,
    tail concentration, and nested EV calibration from that identical causal signal stream.
    """
    params0 = normalize_params_for_timeframe(base_params or T0StrategyParams(timeframe=timeframe), timeframe)
    cfg = cost_cfg or AccountCostConfig()
    # Always force theoretical baseline in fold parameter search; realistic stress evaluates cleanly afterward
    cfg_det = AccountCostConfig(**{**cfg.to_dict(), "exec_mode": "deterministic"})

    limit_arg = lookback_days if lookback_days and lookback_days > 0 else None
    target_df = storage.load_bars(TARGET_ASSET.secid, timeframe, limit_days=limit_arg)
    if target_df.empty:
        raise ValueError(f"数据库中暂无 {TARGET_ASSET.code} 的 {timeframe} 分钟线数据，请先回补历史数据。")

    target_df = target_df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    unique_days = sorted(target_df["trade_date"].unique().tolist())
    n_total_days = len(unique_days)
    if n_total_days < 15:
        raise ValueError(f"{timeframe} 数据仅 {n_total_days} 个交易日，至少需要 15 个交易日才能执行严格留出 Holdout + Walk-Forward 切分。")

    daily_df = storage.load_bars(TARGET_ASSET.secid, "1d")
    daily_regime = extend_regime_map_for_intraday(daily_df, unique_days, compute_daily_regime_map(daily_df))
    sector_df = build_synced_sector_series(storage, target_df, timeframe, gold_weight=params0.gold_weight)
    sector_meta = sector_df.attrs.get("sector_meta", {})

    fallback_5m_df = None
    if timeframe == "1m":
        fallback_5m_df = storage.load_bars(TARGET_ASSET.secid, "5m", limit_days=max(60, limit_arg or 60))

    ctx = precompute_intraday_context(
        target_df,
        params0,
        cfg,
        sector_df=sector_df,
        daily_regime_map=daily_regime,
        fallback_5m_df=fallback_5m_df,
    )
    if ctx is None:
        raise ValueError("无法构建信号特征上下文")

    # Map each trade_date -> (bar_start_idx, bar_end_idx)
    day_bar_bounds: Dict[str, Tuple[int, int]] = {}
    s_bar = 0
    n_bars = len(ctx.trade_date)
    for i in range(1, n_bars):
        if ctx.trade_date[i] != ctx.trade_date[s_bar]:
            day_bar_bounds[ctx.trade_date[s_bar]] = (s_bar, i)
            s_bar = i
    day_bar_bounds[ctx.trade_date[s_bar]] = (s_bar, n_bars)

    # Permanently freeze the previously unblinded validation window (2025-12-04 ~ 2026-12-17)
    import bisect

    is_unblinded_locked = False
    if n_total_days >= 160 and unique_days[0] < UNBLINDED_HOLDOUT_START <= unique_days[-1]:
        cand_idx = bisect.bisect_left(unique_days, UNBLINDED_HOLDOUT_START)
        if 40 <= cand_idx <= n_total_days - 20:
            holdout_start_idx = cand_idx
            holdout_days = n_total_days - holdout_start_idx
            is_unblinded_locked = True
        else:
            holdout_days = max(30, min(252, int(round(n_total_days * 0.18))))
            holdout_start_idx = n_total_days - holdout_days
    else:
        holdout_days = (
            max(30, min(252, int(round(n_total_days * 0.18))))
            if n_total_days >= 160
            else max(4, n_total_days // 5)
        )
        holdout_start_idx = n_total_days - holdout_days
    eff_purge = max(1, int(purge_days if purge_days is not None else params0.purge_days))
    eff_embargo = (
        0
        if n_total_days < 60
        else max(0, int(embargo_days if embargo_days is not None else params0.embargo_days))
    )
    fold_gap_days = eff_purge + eff_embargo
    pre_holdout_end_idx = max(10, holdout_start_idx - fold_gap_days)
    holdout_status = "UNBLINDED_USED_HISTORICAL" if is_unblinded_locked else "BLIND_HOLDOUT"

    first_oos_idx = max(6 + fold_gap_days, int(pre_holdout_end_idx * 0.35))
    avail_wf_days = max(4, pre_holdout_end_idx - first_oos_idx)
    eff_folds = max(2, min(n_folds, max(2, avail_wf_days // 3)))
    oos_block = max(2, avail_wf_days // eff_folds)

    folds_meta: List[Dict[str, Any]] = []
    oos_sig_segments: List[Tuple[int, int, ComputedSignalFrame]] = []
    fold_specs: List[Tuple[int, int, int, T0StrategyParams]] = []
    all_oos_trades: List[Dict[str, Any]] = []
    all_oos_daily: List[Dict[str, Any]] = []
    all_oos_cb_trades: List[Dict[str, Any]] = []
    all_oos_cb_daily: List[Dict[str, Any]] = []
    all_oos_signals_diag = {"knife": 0, "sector": 0, "breakout": 0, "ma60": 0, "hs300": 0, "gap_trend": 0, "low_edge": 0}
    total_steps = eff_folds + 4

    def _report(msg: str, cur: int) -> None:
        if progress_cb:
            progress_cb(msg, cur, total_steps)

    cum_oos_pnl = 0.0
    cum_oos_cb_pnl = 0.0
    lot_shares = max(100, (int(cfg_det.t_shares_per_trade) // 100) * 100)
    base_shares = max(lot_shares, int(cfg_det.base_shares))
    pre_holdout_end_bar = day_bar_bounds[unique_days[pre_holdout_end_idx - 1]][1]
    # Strictly causal scaling price from prior pre-WF training baseline (never touches future OOS/Holdout)
    pre_wf_bar = day_bar_bounds[unique_days[max(0, first_oos_idx - fold_gap_days - 1)]][1]
    avg_ref_price = float(np.mean(ctx.close[:pre_wf_bar]))
    sleeve_cap = max(1.0, lot_shares * avg_ref_price)
    base_cap = max(1.0, base_shares * avg_ref_price)

    for k in range(eff_folds):
        oos_start_idx = first_oos_idx + k * oos_block
        if oos_start_idx >= pre_holdout_end_idx:
            break
        oos_end_idx = (
            pre_holdout_end_idx
            if k == eff_folds - 1
            else min(pre_holdout_end_idx, oos_start_idx + oos_block)
        )
        train_end_idx = max(5, oos_start_idx - fold_gap_days)

        tr_start_bar = day_bar_bounds[unique_days[0]][0]
        tr_end_bar = day_bar_bounds[unique_days[train_end_idx - 1]][1]
        oos_start_bar = day_bar_bounds[unique_days[oos_start_idx]][0]
        oos_end_bar = day_bar_bounds[unique_days[oos_end_idx - 1]][1]

        _report(f"Walk-Forward Fold {k + 1}/{eff_folds}: 纯因果正反T参数寻优 (Purge {eff_purge}d + Embargo {eff_embargo}d)...", k + 1)

        fold_cb_ref_cap = max(1.0, base_shares * float(np.mean(ctx.close[:tr_end_bar])))
        ranked, fold_long_top, fold_short_top = _optimize_dual_strategy_slice(
            ctx,
            start_idx=tr_start_bar,
            end_idx=tr_end_bar,
            n_days=train_end_idx,
            base_params=params0,
            cost_cfg=cfg_det,
            selection_mode=selection_mode,
            risk_reference_capital=fold_cb_ref_cap,
        )
        winner = ranked[0]
        win_params: T0StrategyParams = winner["params"]

        oos_sig = evaluate_signals_from_context(
            ctx, win_params, start_idx=oos_start_bar, end_idx=oos_end_bar, include_records=False
        )
        oos_sig_segments.append((k + 1, oos_start_bar, oos_sig))
        fold_specs.append((k + 1, oos_start_bar, oos_end_bar, win_params))
        # Assign matching fold & event_id on per-fold sig before simulation so per-fold ledger matches canonical frame
        _, fold_map_check = _stitch_causal_signal_frames([(k + 1, oos_start_bar, oos_sig)])
        oos_sig_tagged, _ = _stitch_causal_signal_frames([(k + 1, oos_start_bar, oos_sig)])
        assert len(fold_map_check) == len(oos_sig.ts)

        oos_sim = simulate_t0_portfolio(
            oos_sig_tagged, win_params, cfg_det, apply_circuit_breaker=False, risk_reference_capital=fold_cb_ref_cap
        )
        oos_sim_cb = simulate_t0_portfolio(
            oos_sig_tagged, win_params, cfg_det, apply_circuit_breaker=True, risk_reference_capital=fold_cb_ref_cap
        )

        all_oos_trades.extend(oos_sim["trades"])
        all_oos_cb_trades.extend(oos_sim_cb["trades"])
        for dr in oos_sim["daily_curve"]:
            cum_oos_pnl += float(dr["day_pnl_rmb"])
            all_oos_daily.append(
                {
                    **dr,
                    "fold": k + 1,
                    "cum_pnl_rmb": round(cum_oos_pnl, 2),
                    "sleeve_ret_pct": round((cum_oos_pnl / sleeve_cap) * 100.0, 3),
                    "base_alpha_pct": round((cum_oos_pnl / base_cap) * 100.0, 3),
                }
            )
        for dr in oos_sim_cb["daily_curve"]:
            cum_oos_cb_pnl += float(dr["day_pnl_rmb"])
            all_oos_cb_daily.append({**dr, "fold": k + 1, "cum_pnl_rmb": round(cum_oos_cb_pnl, 2)})

        oos_sum = oos_sim["summary"]
        all_oos_signals_diag["knife"] += int(oos_sum["knife_blocked"])
        all_oos_signals_diag["sector"] += int(oos_sum["sector_locked"])
        all_oos_signals_diag["breakout"] += int(oos_sum["breakout_locked"])
        all_oos_signals_diag["ma60"] += int(oos_sum.get("ma60_locked", 0))
        all_oos_signals_diag["hs300"] += int(oos_sum.get("hs300_locked", 0))
        all_oos_signals_diag["gap_trend"] += int(oos_sum.get("gap_trend_locked", 0))
        all_oos_signals_diag["low_edge"] += int(oos_sum["low_edge_skipped"])

        folds_meta.append(
            {
                "fold": k + 1,
                "train_range": f"{unique_days[0]} ~ {unique_days[train_end_idx - 1]}",
                "oos_range": f"{unique_days[oos_start_idx]} ~ {unique_days[oos_end_idx - 1]}",
                "train_days": train_end_idx,
                "oos_days": oos_end_idx - oos_start_idx,
                "purge_days": eff_purge,
                "embargo_days": eff_embargo,
                "selected_params": win_params.to_dict(),
                "is_plateau_score": winner["plateau_score"],
                "long_is_score": fold_long_top["plateau_score"],
                "short_is_score": fold_short_top["plateau_score"],
                "is_summary": winner["summary"],
                "oos_summary": oos_sum,
                "oos_cb_summary": oos_sim_cb["summary"],
                "lifecycle": oos_sim_cb.get("lifecycle") or {},
            }
        )

    # Canonical Causal OOS Signal Frame (SINGLE SOURCE OF TRUTH across all V3 evaluations!)
    causal_oos_sig, causal_global_bar_map = _stitch_causal_signal_frames(oos_sig_segments)
    canonical_theo_sim = simulate_t0_portfolio(
        causal_oos_sig, params0, cfg_det, apply_circuit_breaker=False, risk_reference_capital=base_cap
    )
    canonical_cb_sim = simulate_t0_portfolio(
        causal_oos_sig, params0, cfg_det, apply_circuit_breaker=True, risk_reference_capital=base_cap
    )

    oos_summary = _aggregate_oos_summary(
        canonical_theo_sim["trades"], canonical_theo_sim["daily_curve"], all_oos_signals_diag,
        sleeve_cap, base_cap, base_shares=base_shares,
        event_ledger=canonical_theo_sim.get("event_ledger"), is_realistic=False,
    )
    oos_cb_summary = _aggregate_oos_summary(
        canonical_cb_sim["trades"], canonical_cb_sim["daily_curve"], all_oos_signals_diag,
        sleeve_cap, base_cap, base_shares=base_shares,
        event_ledger=canonical_cb_sim.get("event_ledger"), is_realistic=False,
    )
    oos_cb_summary["lifecycle"] = canonical_cb_sim.get("lifecycle") or {}

    _report("在 Pre-Holdout 筛选前瞻实盘部署参数高原 (不参与历史 OOS 评价)...", eff_folds + 1)
    sel_start_day_idx = max(0, int(pre_holdout_end_idx * 0.30))
    sel_start_bar = day_bar_bounds[unique_days[sel_start_day_idx]][0]
    sel_end_bar = pre_holdout_end_bar
    rec_ranked, sel_long_top, sel_short_top = _optimize_dual_strategy_slice(
        ctx,
        start_idx=sel_start_bar,
        end_idx=sel_end_bar,
        n_days=pre_holdout_end_idx - sel_start_day_idx,
        base_params=params0,
        cost_cfg=cfg_det,
        selection_mode=selection_mode,
        risk_reference_capital=base_cap,
    )

    top_plateaus = [
        {
            "rank": idx + 1,
            "params": r["params"].to_dict(),
            "plateau_score": r["plateau_score"],
            "raw_score": r["raw_score"],
            "neighbor_mean_score": r["neighbor_mean_score"],
            "summary": r["summary"],
        }
        for idx, r in enumerate(rec_ranked[:5])
    ]
    best_params_dict = top_plateaus[0]["params"] if top_plateaus else params0.to_dict()
    best_params_obj = T0StrategyParams.from_dict(best_params_dict)

    _report("基于唯一因果事件账本运行真实限价撮合、多种子分布、去尾审计与嵌套 EV 校准...", eff_folds + 2)
    exec_realism_matrix, realistic_cb_sim = run_execution_realism_matrix(
        causal_oos_sig, params0, cfg_det, risk_reference_capital=base_cap
    )
    n_exec_seeds = 200 if n_total_days >= 60 else 25
    exec_seed_sensitivity = run_execution_seed_sensitivity(
        causal_oos_sig, params0, cfg_det, risk_reference_capital=base_cap, n_seeds=n_exec_seeds
    )
    realistic_oos_summary = (
        _aggregate_oos_summary(
            realistic_cb_sim["trades"], realistic_cb_sim["daily_curve"], all_oos_signals_diag,
            sleeve_cap, base_cap, base_shares=base_shares,
            event_ledger=realistic_cb_sim.get("event_ledger"), is_realistic=True,
        )
        if realistic_cb_sim
        else {}
    )
    if realistic_cb_sim:
        realistic_oos_summary["lifecycle"] = realistic_cb_sim.get("lifecycle") or {}

    # Attach per-fold canonical realistic CB outcomes so fold stability (x / K positive folds) is audited honestly
    real_trades_all = (realistic_cb_sim.get("trades") or []) if realistic_cb_sim else []
    for fm in folds_meta:
        f_num = int(fm["fold"])
        f_tr = [t for t in real_trades_all if int(t.get("fold") or 0) == f_num]
        f_wins = sum(1 for t in f_tr if float(t.get("net_pnl_rmb", 0.0)) > 0.0)
        fm["realistic_cb_oos"] = {
            "trades": len(f_tr),
            "wins": f_wins,
            "win_rate_pct": round((f_wins / len(f_tr)) * 100.0, 1) if f_tr else 0.0,
            "net_pnl_rmb": round(sum(float(t.get("net_pnl_rmb", 0.0)) for t in f_tr), 2),
        }
    real_pos_folds = sum(1 for fm in folds_meta if float(fm["realistic_cb_oos"]["net_pnl_rmb"]) > 0.0)

    # Post-hoc overfitting governance diagnostics (PBO via CSCV + Deflated Sharpe Ratio; strictly audit-only, never alters selection)
    first_oos_bar = day_bar_bounds[unique_days[first_oos_idx]][0]
    hs300_oos_status = summarize_hs300_filter_status(ctx, params0, start_idx=first_oos_bar, end_idx=pre_holdout_end_bar)
    per_slice_trials = (
        int(sel_long_top.get("n_grid_evaluated") or 0)
        + int(sel_short_top.get("n_grid_evaluated") or 0)
        + min(9, len(rec_ranked))
        + (min(8, len(rec_ranked)) * 6 if str(selection_mode) == "realistic_two_stage" else 0)
    )
    total_grid_trials = max(1, (len(folds_meta) + 1) * per_slice_trials)
    cand_mat_rows: List[List[float]] = []
    cfg_real_diag = AccountCostConfig(**{**cfg_det.to_dict(), "exec_mode": "realistic"})
    for cand_r in rec_ranked[:8]:
        sig_pbo = evaluate_signals_from_context(
            ctx, cand_r["params"], start_idx=first_oos_bar, end_idx=pre_holdout_end_bar, include_records=False
        )
        sim_pbo = simulate_t0_portfolio(
            sig_pbo, cand_r["params"], cfg_real_diag, apply_circuit_breaker=True, risk_reference_capital=base_cap
        )
        d_vals = [float(dr.get("day_pnl_rmb", 0.0)) for dr in (sim_pbo.get("daily_curve") or [])]
        if d_vals:
            cand_mat_rows.append(d_vals)
    min_len_c = min((len(r) for r in cand_mat_rows), default=0)
    if len(cand_mat_rows) >= 2 and min_len_c >= 16:
        cand_mat = np.asarray([r[:min_len_c] for r in cand_mat_rows], dtype=np.float64)
        pbo_report = compute_pbo_cscv(cand_mat, n_slices=8 if min_len_c >= 32 else 4)
        trial_srs = []
        for row in cand_mat:
            sd_r = float(np.std(row, ddof=1))
            if sd_r > 1e-12:
                trial_srs.append(float(np.mean(row)) / sd_r)
    else:
        pbo_report = compute_pbo_cscv(np.empty((0, 0)), n_slices=4)
        trial_srs = []
    real_daily_pnls = [float(dr.get("day_pnl_rmb", 0.0)) for dr in (realistic_cb_sim.get("daily_curve") or [])] if realistic_cb_sim else []
    dsr_report = compute_deflated_sharpe_ratio(real_daily_pnls, n_trials=max(1, total_grid_trials), trial_sharpes_daily=trial_srs or None)
    exit_diagnostics = build_exit_horizon_diagnostics(realistic_cb_sim.get("trades") or []) if realistic_cb_sim else {}

    # Build strict causal EV samples directly from canonical causal trades (zero best_params leakage!)
    causal_samples: List[Dict[str, Any]] = []
    for tr in canonical_theo_sim["trades"]:
        si_local = int(tr.get("signal_idx", -1))
        if si_local < 0 or si_local >= len(causal_global_bar_map):
            continue
        si_global = causal_global_bar_map[si_local]
        causal_samples.append(
            {
                "event_id": tr.get("event_id", ""),
                "trade_date": tr["trade_date"],
                "direction": tr["direction"],
                "setup_type": tr["setup_type"],
                "exit_reason": tr.get("exit_reason", ""),
                "net_pnl_rmb": float(tr["net_pnl_rmb"]),
                "tp_first": bool(tr.get("tp_first", False)),
                "mfe_pct": float(tr.get("mfe_pct", 0.0)),
                "mae_pct": float(tr.get("mae_pct", 0.0)),
                "x": extract_signal_feature_vector(ctx, si_global, tr["setup_type"]),
            }
        )
    # Optional causal pre-WF warmup (using initial baseline params0, strictly < first_oos_bar - fold_gap)
    warmup_end_bar = day_bar_bounds[unique_days[max(0, first_oos_idx - fold_gap_days - 1)]][1]
    warmup_sig = evaluate_signals_from_context(ctx, params0, start_idx=0, end_idx=warmup_end_bar, include_records=False)
    warmup_sim = simulate_t0_portfolio(
        warmup_sig, params0, cfg_det, apply_circuit_breaker=False, risk_reference_capital=base_cap
    )
    warmup_samples: List[Dict[str, Any]] = []
    for tr in warmup_sim["trades"]:
        si_w = int(tr.get("signal_idx", -1))
        if si_w < 0:
            continue
        warmup_samples.append(
            {
                "event_id": f"warmup_{tr.get('event_id', '')}",
                "trade_date": tr["trade_date"],
                "direction": tr["direction"],
                "setup_type": tr["setup_type"],
                "exit_reason": tr.get("exit_reason", ""),
                "net_pnl_rmb": float(tr["net_pnl_rmb"]),
                "tp_first": bool(tr.get("tp_first", False)),
                "mfe_pct": float(tr.get("mfe_pct", 0.0)),
                "mae_pct": float(tr.get("mae_pct", 0.0)),
                "x": extract_signal_feature_vector(ctx, si_w, tr["setup_type"]),
            }
        )

    # Evaluate nested OOS EV strictly over the canonical causal trades (after warmup or inside causal_samples)
    combined_causal_samples = warmup_samples + causal_samples
    if len(warmup_samples) >= 25 and len(causal_samples) >= 20:
        prob_eval = run_nested_calibration_on_samples(
            combined_causal_samples,
            base_shares=base_shares,
            min_train_trades=25,
            outer_start_idx=len(warmup_samples),
            provenance="CANONICAL_CAUSAL_EVENT_LEDGER",
        )
    else:
        prob_eval = run_nested_calibration_on_samples(
            causal_samples,
            base_shares=base_shares,
            min_train_trades=25,
            provenance="CANONICAL_CAUSAL_EVENT_LEDGER",
        )
    tp_model = prob_eval.pop("model", None)

    # Event study & ablation on non-leaky canonical/baseline scopes
    event_study = {
        "n_days": oos_summary["n_days"],
        "setups": oos_summary.get("setup_breakdown") or {},
        "directions": oos_summary.get("direction_breakdown") or {},
        "pre_regime_breakdown": oos_summary.get("pre_regime_breakdown") or {},
        "ex_post_regime_breakdown": oos_summary.get("ex_post_regime_breakdown") or {},
        "exit_breakdown": oos_summary.get("exit_breakdown") or {},
        "provenance": "CANONICAL_CAUSAL_OOS_LEDGER",
    }
    canonical_ablation_table = compute_canonical_oos_ablation(
        ctx,
        fold_specs,
        params0,
        cfg_det,
        base_shares=base_shares,
        risk_reference_capital=base_cap,
        canonical_oos_sig=causal_oos_sig,
        canonical_theo_sim=canonical_theo_sim,
    )
    exploratory_ablation_table = compute_factor_ablation(
        ctx, params0, cfg_det, start_idx=first_oos_bar, end_idx=pre_holdout_end_bar
    )

    _report("在锁定历史验证窗口输出最终同口径参照（严格禁调参）...", eff_folds + 3)
    ho_start_bar = day_bar_bounds[unique_days[holdout_start_idx]][0]
    ho_end_bar = n_bars
    pre_holdout_ref_cap = max(1.0, base_shares * float(np.mean(ctx.close[:pre_holdout_end_bar])))
    ho_sig = evaluate_signals_from_context(
        ctx, best_params_obj, start_idx=ho_start_bar, end_idx=ho_end_bar, include_records=False
    )
    ho_sim = simulate_t0_portfolio(
        ho_sig, best_params_obj, cfg_det, apply_circuit_breaker=False, risk_reference_capital=pre_holdout_ref_cap
    )
    ho_sim_cb = simulate_t0_portfolio(
        ho_sig, best_params_obj, cfg_det, apply_circuit_breaker=True, risk_reference_capital=pre_holdout_ref_cap
    )
    cfg_real_ho = AccountCostConfig(**{**cfg_det.to_dict(), "exec_mode": "realistic"})
    ho_sim_real = simulate_t0_portfolio(
        ho_sig, best_params_obj, cfg_real_ho, apply_circuit_breaker=True, risk_reference_capital=pre_holdout_ref_cap
    )
    ho_cum = 0.0
    ho_daily_curve = []
    for dr in ho_sim["daily_curve"]:
        ho_cum += float(dr["day_pnl_rmb"])
        ho_daily_curve.append(
            {
                **dr,
                "cum_pnl_rmb": round(ho_cum, 2),
                "sleeve_ret_pct": round((ho_cum / sleeve_cap) * 100.0, 3),
                "base_alpha_pct": round((ho_cum / base_cap) * 100.0, 3),
            }
        )
    holdout_summary = {
        **ho_sim["summary"],
        "holdout_status": holdout_status,
        "holdout_warning": (
            f"永久锁定预警: {unique_days[holdout_start_idx]} ~ {unique_days[-1]} 为已揭盲验证集，严禁用于调参或挑选阈值"
            if is_unblinded_locked
            else "未揭盲独立盲测窗"
        ),
        "holdout_range": f"{unique_days[holdout_start_idx]} ~ {unique_days[-1]}",
        "holdout_days": holdout_days,
        "lifecycle_cb": {
            "summary": ho_sim_cb["summary"],
            "lifecycle": ho_sim_cb.get("lifecycle") or {},
            "shadow_trades_cnt": len(ho_sim_cb.get("shadow_trades") or []),
        },
        "realistic_cb": {
            "summary": ho_sim_real["summary"],
            "lifecycle": ho_sim_real.get("lifecycle") or {},
        },
        "daily_curve": ho_daily_curve,
        "recent_trades": ho_sim["trades"][-40:],
    }

    stress = run_bootstrap_stress_test(canonical_theo_sim["trades"], cfg_det, avg_ref_price, n_iter=5000, daily_curve=canonical_theo_sim["daily_curve"])
    stress["execution_matrix"] = exec_realism_matrix
    stress["execution_seed_sensitivity"] = exec_seed_sensitivity
    stress["realistic_tail_audit"] = realistic_oos_summary.get("tail_audit") or {}

    try:
        repo_root = str(Path(__file__).resolve().parent.parent)
        git_commit_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL).decode().strip()
        git_commit = git_commit_full[:7]
        dirty_txt = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_root, stderr=subprocess.DEVNULL).decode().strip()
        git_dirty = bool(dirty_txt)
        git_dirty_diff_sha = (
            hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL)).hexdigest()
            if git_dirty
            else None
        )
    except Exception:
        git_commit_full = "unknown"
        git_commit = "unknown"
        git_dirty = True
        git_dirty_diff_sha = None
    data_hash, data_components = _compute_data_snapshot_hash(target_df, daily_df, sector_df, fallback_5m_df)
    cfg_hash = hashlib.sha256(json.dumps({"strategy": params0.to_dict(), "account": cfg_det.to_dict()}, sort_keys=True).encode()).hexdigest()
    fees_mode_val = str(getattr(cfg_det, "fees_mode", "ZERO_COMM_STATUTORY_TAX"))
    fees_label = "全免测试 (IgnoreAll)" if fees_mode_val == "IGNORE_ALL" else "零佣金 · 保留印花税(5bps)与过户费(0.1bps)"

    run_id = f"wf_{timeframe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    causal_signal_universe = [eid for eid in (causal_oos_sig.event_ids or []) if eid]
    real_ea = realistic_oos_summary.get("execution_audit") or {}
    research_manifest = {
        "run_id": run_id,
        "strategy_version": "v3.3-strategy-research",
        "selection_mode": str(selection_mode),
        "long_t_mode": str(params0.long_t_mode),
        "gapfade_mode": str(params0.gapfade_mode),
        "hs300_filter_status": hs300_oos_status,
        "total_trials_evaluated": int(total_grid_trials),
        "pbo_cscv": pbo_report,
        "deflated_sharpe_ratio": dsr_report,
        "git_commit": git_commit,
        "git_commit_full": git_commit_full,
        "git_working_tree_clean": not git_dirty,
        "git_dirty_diff_sha256": git_dirty_diff_sha,
        "reproducible_official_run": not git_dirty,
        "data_snapshot_sha256": data_hash,
        "data_snapshot_components": data_components,
        "config_sha256": cfg_hash,
        "fees_mode": fees_mode_val,
        "fees_label": fees_label,
        "exec_seed": int(cfg_det.exec_seed),
        "exec_sensitivity_seeds": n_exec_seeds,
        "bootstrap_seed": 42,
        "purge_days": eff_purge,
        "embargo_days": eff_embargo,
        "canonical_signal_universe_cnt": len(causal_signal_universe),
        "canonical_candidate_signals": len(canonical_theo_sim.get("event_ledger") or []),
        "cb_permitted_signals": len(canonical_cb_sim["trades"]),
        "cb_shadow_blocked_signals": len(canonical_cb_sim.get("shadow_trades") or []),
        "realistic_attempt_signals": int(real_ea.get("candidate_signals_cnt", 0)),
        "realistic_permitted_signals": int(real_ea.get("cb_permitted_cnt", 0)),
        "realistic_shadow_blocked_signals": int(real_ea.get("cb_shadow_blocked_cnt", 0)),
        "realistic_filled_trades": len(realistic_cb_sim.get("trades") or []),
        "realistic_partial_trades": int(real_ea.get("partial_fill_cnt", 0)),
        "realistic_unfilled_signals": int(real_ea.get("unfilled_expired_cnt", 0)),
        "realistic_volume_unavailable_misses": int(real_ea.get("volume_unavailable_miss_cnt", 0)),
        "realistic_cancel_replace_cnt": int(real_ea.get("cancel_replace_cnt", 0)),
        "realistic_positive_folds": f"{real_pos_folds}/{len(folds_meta)}",
        "fill_model_provenance": FILL_MODEL_PROVENANCE,
        "ohlc_conflict_policy": "CONSERVATIVE_SL_FIRST_NO_TICK",
        "causal_guarantee": "ALL wf/cb/execution/seed_ci/ablation/tail/ev experiments trace strictly to identical canonical fold-causal event_ids",
    }

    result = {
        "run_id": run_id,
        "strategy_version": "v3.1-causal-execution-engine",
        "research_manifest": research_manifest,
        "timeframe": timeframe,
        "start_date": unique_days[0],
        "end_date": unique_days[-1],
        "n_days": n_total_days,
        "n_bars": len(target_df),
        "wf_range": f"{unique_days[first_oos_idx]} ~ {unique_days[pre_holdout_end_idx - 1]}",
        "selection_range": f"{unique_days[sel_start_day_idx]} ~ {unique_days[pre_holdout_end_idx - 1]}",
        "holdout_range": f"{unique_days[holdout_start_idx]} ~ {unique_days[-1]}",
        "holdout_status": holdout_status,
        "holdout_days": holdout_days,
        "purge_days": eff_purge,
        "embargo_days": eff_embargo,
        "parameter_roles": PARAMETER_ROLES,
        "data_snapshot": {
            "timeframe": timeframe,
            "start_date": unique_days[0],
            "end_date": unique_days[-1],
            "n_days": n_total_days,
            "n_bars": len(target_df),
            "data_snapshot_sha256": data_hash,
            "data_snapshot_components": data_components,
            "fees_mode": fees_mode_val,
            "fees_label": fees_label,
            "sector_method": sector_meta.get("method", "equal_weight_v2_p50_hs300_proxy"),
            "gold_active_median": sector_meta.get("gold_active_median", 0),
            "copper_active_median": sector_meta.get("copper_active_median", 0),
            "hs300_coverage_pct": sector_meta.get("hs300_coverage_pct", 0.0),
            "hs300_audit": sector_meta.get("hs300_audit") or {},
            "base_shares": base_shares,
        },
        "sector_coverage_pct": round(float(sector_df["sector_available"].mean()) * 100.0, 1),
        "best_params": best_params_dict,
        "directional_optimization": {
            "LONG_T": sel_long_top,
            "SHORT_T": sel_short_top,
        },
        "oos_summary": oos_summary,
        "oos_lifecycle_summary": oos_cb_summary,
        "realistic_oos_summary": realistic_oos_summary,
        "exit_diagnostics": exit_diagnostics,
        "pbo_cscv": pbo_report,
        "deflated_sharpe_ratio": dsr_report,
        "canonical_signal_universe": causal_signal_universe,
        "canonical_event_ledger": canonical_cb_sim.get("event_ledger") or [],
        "realistic_event_ledger": realistic_cb_sim.get("event_ledger") or [],
        "holdout_summary": holdout_summary,
        "event_study": event_study,
        "factor_ablation": canonical_ablation_table,
        "exploratory_factor_ablation": exploratory_ablation_table,
        "prob_calibration": prob_eval,
        "tp_model": tp_model,
        "folds": folds_meta,
        "oos_daily_curve": all_oos_daily,
        "oos_recent_trades": canonical_theo_sim["trades"][-60:],
        "top_plateaus": top_plateaus,
        "stress_test": stress,
    }
    storage.save_train_run(result)
    _report("训练完成", total_steps)
    return result


def _aggregate_oos_summary(
    trades: List[Dict[str, Any]],
    daily_curve: List[Dict[str, Any]],
    diag: Dict[str, int],
    sleeve_cap: float,
    base_cap: float,
    base_shares: int = 50000,
    event_ledger: Optional[List[Dict[str, Any]]] = None,
    is_realistic: bool = False,
) -> Dict[str, Any]:
    n_days = len(daily_curve)
    total_trades = len(trades)
    base_sh = max(1, int(base_shares))
    if n_days == 0:
        return {
            "n_days": 0,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl_rmb": 0.0,
            "ct_rmb_per_share": 0.0,
            "annualized_ct_rmb_per_share": 0.0,
            "ct_per_100_trades_rmb": 0.0,
            "base_shares": base_sh,
            "top5_profit_concentration_pct": 0.0,
            "total_fees_rmb": 0.0,
            "sleeve_return_pct": 0.0,
            "base_alpha_pct": 0.0,
            "annualized_base_alpha_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "path_audit": {
                "tp_touched_pct": 0.0,
                "tp_first_pct": 0.0,
                "sl_first_pct": 0.0,
                "time_or_eod_pct": 0.0,
                "same_bar_conflict_cnt": 0,
                "entry_bar_intrabar_ambiguity_cnt": 0,
                "ohlc_conflict_policy": "CONSERVATIVE_SL_FIRST_NO_TICK",
                "tp_grazed_miss_cnt": 0,
                "tp_post_drawdown_med_pct": 0.0,
                "tp_post_upside_med_pct": 0.0,
                "pre_sl_mfe_med_pct": 0.0,
            },
            "exit_breakdown": {},
            "setup_breakdown": {},
            "regime_breakdown": {},
            "diagnostics": diag,
        }

    pnls = np.array([float(t["net_pnl_rmb"]) for t in trades], dtype=np.float64)
    pcts = np.array([float(t["net_pnl_pct"]) for t in trades], dtype=np.float64)
    fees = sum(float(t["fee_rmb"]) for t in trades)
    net_rmb = float(np.sum(pnls)) if total_trades else 0.0
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = (len(wins) / total_trades) * 100.0 if total_trades else 0.0
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = abs(float(np.sum(losses))) if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 1e-6 else (5.0 if gross_win > 0 else 0.0)

    day_rets = np.array([float(r["day_pnl_rmb"]) / sleeve_cap for r in daily_curve], dtype=np.float64)
    eq = 1.0 + np.cumsum(day_rets)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = np.where(peak > 0, (peak - eq) / peak, 0.0)
    max_dd = float(np.max(dd)) * 100.0 if len(dd) else 0.0

    mean_dr = float(np.mean(day_rets))
    std_dr = float(np.std(day_rets))
    sharpe = (mean_dr / std_dr) * np.sqrt(252.0) if std_dr > 1e-9 else 0.0

    sleeve_ret = (net_rmb / sleeve_cap) * 100.0
    base_alpha = (net_rmb / base_cap) * 100.0
    ann_base_alpha = base_alpha * (252.0 / max(1, n_days))

    exit_breakdown: Dict[str, int] = {}
    setup_breakdown: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        r = t["exit_reason"]
        exit_breakdown[r] = exit_breakdown.get(r, 0) + 1
        st = t.get("setup_type") or "MR"
        sb = setup_breakdown.setdefault(
            st,
            {"trades": 0, "wins": 0, "tp_first": 0, "net_pnl_rmb": 0.0, "mfe_list": [], "mae_list": [], "pct_list": []},
        )
        sb["trades"] += 1
        if float(t["net_pnl_rmb"]) > 0:
            sb["wins"] += 1
        if t.get("tp_first"):
            sb["tp_first"] += 1
        sb["net_pnl_rmb"] = round(sb["net_pnl_rmb"] + float(t["net_pnl_rmb"]), 2)
        sb["mfe_list"].append(float(t.get("mfe_pct", 0.0)))
        sb["mae_list"].append(float(t.get("mae_pct", 0.0)))
        sb["pct_list"].append(float(t.get("net_pnl_pct", 0.0)))
    for sb in setup_breakdown.values():
        cnt = max(1, sb["trades"])
        sb["win_rate_pct"] = round((sb["wins"] / cnt) * 100.0, 1) if sb["trades"] else 0.0
        sb["tp_first_pct"] = round((sb["tp_first"] / cnt) * 100.0, 1) if sb["trades"] else 0.0
        sb["expectancy_pct"] = round(float(np.mean(sb["pct_list"])) if sb["pct_list"] else 0.0, 3)
        sb["mfe_med_pct"] = round(float(np.median(sb["mfe_list"])) if sb["mfe_list"] else 0.0, 3)
        sb["mae_med_pct"] = round(float(np.median(sb["mae_list"])) if sb["mae_list"] else 0.0, 3)
        sb.pop("mfe_list", None)
        sb.pop("mae_list", None)
        sb.pop("pct_list", None)

    direction_stats: Dict[str, Dict[str, Any]] = {}
    for d_key in ("LONG_T", "SHORT_T"):
        dt = [t for t in trades if t.get("direction") == d_key]
        dw = [float(t["net_pnl_rmb"]) for t in dt if float(t["net_pnl_rmb"]) > 0]
        dl = [float(t["net_pnl_rmb"]) for t in dt if float(t["net_pnl_rmb"]) <= 0]
        dp_gw, dp_gl = sum(dw), abs(sum(dl))
        dp_pf = (dp_gw / dp_gl) if dp_gl > 1e-6 else (5.0 if dp_gw > 0 else 0.0)
        dir_net = round(sum(float(t["net_pnl_rmb"]) for t in dt), 2)
        direction_stats[d_key] = {
            "trades": len(dt),
            "wins": len(dw),
            "win_rate_pct": round((len(dw) / len(dt)) * 100.0, 1) if dt else 0.0,
            "tp_first_pct": round((sum(1 for t in dt if t.get("tp_first")) / len(dt)) * 100.0, 1) if dt else 0.0,
            "net_pnl_rmb": dir_net,
            "ct_rmb_per_share": round(dir_net / base_sh, 5),
            "ct_share_pct": round((dir_net / net_rmb) * 100.0, 1) if abs(net_rmb) > 1e-6 else 0.0,
            "profit_factor": round(min(99.9, dp_pf), 2),
            "mfe_med_pct": round(float(np.median([float(t.get("mfe_pct", 0.0)) for t in dt])) if dt else 0.0, 3),
            "mae_med_pct": round(float(np.median([float(t.get("mae_pct", 0.0)) for t in dt])) if dt else 0.0, 3),
        }

    pre_regime_stats: Dict[str, Dict[str, Any]] = {}
    for reg in ("BULL", "RANGE", "BEAR"):
        rt = [t for t in trades if (t.get("pre_regime") or "RANGE") == reg]
        rw = sum(1 for t in rt if float(t["net_pnl_rmb"]) > 0)
        rp = sum(float(t["net_pnl_rmb"]) for t in rt)
        pre_regime_stats[reg] = {
            "trades": len(rt),
            "win_rate_pct": round((rw / len(rt)) * 100.0, 1) if rt else 0.0,
            "net_pnl_rmb": round(rp, 2),
        }

    day_reg_map = {d["trade_date"]: d["regime"] for d in daily_curve}
    regime_stats: Dict[str, Dict[str, Any]] = {}
    for reg in ("BULL", "RANGE", "BEAR"):
        rd = [d for d in daily_curve if d["regime"] == reg]
        rt = [t for t in trades if day_reg_map.get(t["trade_date"]) == reg]
        rw = sum(1 for t in rt if float(t["net_pnl_rmb"]) > 0)
        rp = sum(float(t["net_pnl_rmb"]) for t in rt)
        regime_stats[reg] = {
            "days": len(rd),
            "trades": len(rt),
            "win_rate_pct": round((rw / len(rt)) * 100.0, 1) if rt else 0.0,
            "net_pnl_rmb": round(rp, 2),
        }

    ct_per_sh = net_rmb / base_sh
    ann_ct = ct_per_sh * (252.0 / max(1, n_days))
    ct_per_100 = (ct_per_sh / total_trades) * 100.0 if total_trades > 0 else 0.0
    tail_audit = compute_tail_audit([float(t["net_pnl_rmb"]) for t in trades], base_sh)
    top5_conc_pct = float(tail_audit["top5_share_of_gross_win_pct"])
    top5_vs_net_pct = float(tail_audit["top5_share_of_net_pnl_pct"])
    execution_audit = compute_execution_audit(event_ledger, base_sh, is_realistic=is_realistic)

    tp_trades = [t for t in trades if t.get("exit_reason") == "TAKE_PROFIT"]
    sl_trades = [t for t in trades if t.get("exit_reason") == "HARD_STOP"]
    other_cnt = sum(1 for t in trades if t.get("exit_reason") in ("TIME_STOP", "EOD_FLATTEN", "OPPOSITE_SIG", "REPEG_TIMEOUT"))
    path_audit = {
        "tp_touched_pct": round((sum(1 for t in trades if t.get("tp_touched")) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "tp_first_pct": round((len(tp_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "sl_first_pct": round((len(sl_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "time_or_eod_pct": round((other_cnt / total_trades) * 100.0, 1) if total_trades else 0.0,
        "same_bar_conflict_cnt": int(sum(1 for t in trades if t.get("same_bar_conflict"))),
        "entry_bar_intrabar_ambiguity_cnt": int(sum(1 for t in trades if t.get("entry_bar_intrabar_ambiguity"))),
        "ohlc_conflict_policy": "CONSERVATIVE_SL_FIRST_NO_TICK",
        "tp_grazed_miss_cnt": int(sum(int(t.get("tp_grazed_missed", 0)) for t in trades)),
        "tp_post_drawdown_med_pct": round(float(np.median([float(t.get("tp_post_drawdown_pct", 0.0)) for t in tp_trades])) if tp_trades else 0.0, 3),
        "tp_post_upside_med_pct": round(float(np.median([float(t.get("tp_post_upside_pct", 0.0)) for t in tp_trades])) if tp_trades else 0.0, 3),
        "pre_sl_mfe_med_pct": round(float(np.median([float(t.get("pre_sl_mfe_pct", 0.0)) for t in sl_trades])) if sl_trades else 0.0, 3),
    }

    return {
        "n_days": n_days,
        "total_trades": total_trades,
        "long_t_trades": sum(1 for t in trades if t["direction"] == "LONG_T"),
        "short_t_trades": sum(1 for t in trades if t["direction"] == "SHORT_T"),
        "win_rate_pct": round(win_rate, 2),
        "net_pnl_rmb": round(net_rmb, 2),
        "wool_per_share_rmb": round(ct_per_sh, 5),
        "ct_rmb_per_share": round(ct_per_sh, 5),
        "annualized_ct_rmb_per_share": round(ann_ct, 5),
        "ct_per_100_trades_rmb": round(ct_per_100, 5),
        "base_shares": int(base_sh),
        "top5_profit_concentration_pct": round(top5_conc_pct, 1),
        "top5_vs_net_pct": round(top5_vs_net_pct, 1),
        "path_audit": path_audit,
        "tail_audit": tail_audit,
        "execution_audit": execution_audit,
        "total_fees_rmb": round(fees, 2),
        "sleeve_return_pct": round(sleeve_ret, 3),
        "base_alpha_pct": round(base_alpha, 3),
        "annualized_base_alpha_pct": round(ann_base_alpha, 2),
        "profit_factor": round(min(99.9, pf), 2),
        "expectancy_pct": round(float(np.mean(pcts)) if total_trades else 0.0, 4),
        "max_drawdown_pct": round(max_dd, 3),
        "sharpe": round(float(sharpe), 2),
        "exit_breakdown": exit_breakdown,
        "setup_breakdown": setup_breakdown,
        "direction_breakdown": direction_stats,
        "pre_regime_breakdown": pre_regime_stats,
        "ex_post_regime_breakdown": regime_stats,
        "regime_breakdown": regime_stats,
        "diagnostics": diag,
    }
