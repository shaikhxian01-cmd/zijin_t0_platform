"""Purged Walk-Forward optimizer, parameter plateau selector, and Monte Carlo Bootstrap stress tester."""

from __future__ import annotations

import itertools
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.collectors import build_synced_sector_series
from backend.config import PARAMETER_ROLES, AccountCostConfig, T0StrategyParams, TARGET_ASSET
from backend.research import (
    compute_factor_ablation,
    compute_setup_event_study,
    evaluate_oos_prob_calibration,
)
from backend.signal_engine import (
    IntradaySignalContext,
    compute_daily_regime_map,
    evaluate_signals_from_context,
    extend_regime_map_for_intraday,
    normalize_params_for_timeframe,
    precompute_intraday_context,
)
from backend.storage import QuantStorage
from backend.t0_simulator import simulate_t0_portfolio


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


def _evaluate_grid_on_ctx_slice(
    ctx: IntradaySignalContext,
    start_idx: int,
    end_idx: int,
    n_days: int,
    base_params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    grid_axes: Dict[str, List[Any]],
) -> List[Dict[str, Any]]:
    """Evaluate parameter lattice on precomputed ctx[start_idx:end_idx] and compute Manhattan-1 Plateau Scores."""
    keys = list(grid_axes.keys())
    value_lists = [grid_axes[k] for k in keys]
    shape = tuple(len(v) for v in value_lists)

    raw_scores = np.full(shape, -999.0, dtype=np.float64)
    records: Dict[Tuple[int, ...], Dict[str, Any]] = {}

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
        sim = simulate_t0_portfolio(sig, cand_params, cost_cfg)
        sc = _score_simulation(sim["summary"], n_days)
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
    base_ticks = int(cost_cfg.slippage_ticks)
    for mult in (1, 2, 3):
        extra_ticks = max(0, mult * max(1, base_ticks) - base_ticks)
        extra_cost_per_trade = 2.0 * extra_ticks * cost_cfg.tick_size * lot_shares
        adj_pnls = pnls - extra_cost_per_trade
        adj_wins = adj_pnls[adj_pnls > 0]
        adj_wr = (len(adj_wins) / n) * 100.0
        slip_rows.append(
            {
                "slippage_ticks_per_side": mult * max(1, base_ticks),
                "net_pnl_rmb": round(float(np.sum(adj_pnls)), 2),
                "sleeve_ret_pct": round((float(np.sum(adj_pnls)) / sleeve_cap) * 100.0, 3),
                "win_rate_pct": round(adj_wr, 1),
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


def run_walk_forward_training(
    storage: QuantStorage,
    timeframe: str = "5m",
    lookback_days: int = 0,
    n_folds: int = 5,
    purge_days: int = 1,
    base_params: Optional[T0StrategyParams] = None,
    cost_cfg: Optional[AccountCostConfig] = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Execute Purged Rolling Walk-Forward optimization + Parameter Plateau selection
     strictly pre-holdout -> Single blind evaluation on untouched Final Holdout (P1-08)
    + Moving-Block Bootstrap stress test (P2-02).
    """
    params0 = normalize_params_for_timeframe(base_params or T0StrategyParams(timeframe=timeframe), timeframe)
    cfg = cost_cfg or AccountCostConfig()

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

    # Strictly carve out final untouched holdout at trailing end of dataset (P1-08)
    holdout_days = (
        max(30, min(252, int(round(n_total_days * 0.18))))
        if n_total_days >= 160
        else max(4, n_total_days // 5)
    )
    holdout_start_idx = n_total_days - holdout_days
    eff_purge = max(1, int(purge_days))
    pre_holdout_end_idx = max(10, holdout_start_idx - eff_purge)

    grid_axes = {
        "exhaust_drop_3d_pct": [2.5, 3.0],
        "surge_up_1d_pct": [2.2, 2.5],
        "gap_fade_pct": [1.1, 1.3],
        "tp_long_pct": [1.2, 1.5],
        "tp_surge_pct": [0.9, 1.2],
        "tp_short_pct": [1.1, 1.3],
        "sl_pct": [1.6, 1.8],
    }

    first_oos_idx = max(6, int(pre_holdout_end_idx * 0.35))
    avail_wf_days = max(4, pre_holdout_end_idx - first_oos_idx)
    eff_folds = max(2, min(n_folds, max(2, avail_wf_days // 3)))
    oos_block = max(2, avail_wf_days // eff_folds)

    folds_meta: List[Dict[str, Any]] = []
    all_oos_trades: List[Dict[str, Any]] = []
    all_oos_daily: List[Dict[str, Any]] = []
    all_oos_signals_diag = {"knife": 0, "sector": 0, "breakout": 0, "ma60": 0, "hs300": 0, "gap_trend": 0, "low_edge": 0}
    total_steps = eff_folds + 4

    def _report(msg: str, cur: int) -> None:
        if progress_cb:
            progress_cb(msg, cur, total_steps)

    cum_oos_pnl = 0.0
    lot_shares = max(100, (int(cfg.t_shares_per_trade) // 100) * 100)
    base_shares = max(lot_shares, (int(cfg.base_shares) // 100) * 100)
    # Use pre-holdout close mean for portfolio baseline to prevent even minor scaling leak from holdout prices
    pre_holdout_end_bar = day_bar_bounds[unique_days[pre_holdout_end_idx - 1]][1]
    avg_ref_price = float(np.mean(ctx.close[:pre_holdout_end_bar]))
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
        train_end_idx = max(5, oos_start_idx - eff_purge)

        tr_start_bar = day_bar_bounds[unique_days[0]][0]
        tr_end_bar = day_bar_bounds[unique_days[train_end_idx - 1]][1]
        oos_start_bar = day_bar_bounds[unique_days[oos_start_idx]][0]
        oos_end_bar = day_bar_bounds[unique_days[oos_end_idx - 1]][1]

        _report(f"Walk-Forward Fold {k + 1}/{eff_folds}: 样本内参数高原寻优...", k + 1)

        ranked = _evaluate_grid_on_ctx_slice(
            ctx,
            start_idx=tr_start_bar,
            end_idx=tr_end_bar,
            n_days=train_end_idx,
            base_params=params0,
            cost_cfg=cfg,
            grid_axes=grid_axes,
        )
        winner = ranked[0]
        win_params: T0StrategyParams = winner["params"]

        oos_sig = evaluate_signals_from_context(
            ctx, win_params, start_idx=oos_start_bar, end_idx=oos_end_bar, include_records=False
        )
        oos_sim = simulate_t0_portfolio(oos_sig, win_params, cfg)

        all_oos_trades.extend(oos_sim["trades"])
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
                "selected_params": win_params.to_dict(),
                "is_plateau_score": winner["plateau_score"],
                "is_summary": winner["summary"],
                "oos_summary": oos_sum,
            }
        )

    oos_summary = _aggregate_oos_summary(all_oos_trades, all_oos_daily, all_oos_signals_diag, sleeve_cap, base_cap)

    _report("在 Holdout 之前样本窗筛选部署参数高原...", eff_folds + 1)
    sel_start_day_idx = max(0, int(pre_holdout_end_idx * 0.30))
    sel_start_bar = day_bar_bounds[unique_days[sel_start_day_idx]][0]
    sel_end_bar = pre_holdout_end_bar
    rec_ranked = _evaluate_grid_on_ctx_slice(
        ctx,
        start_idx=sel_start_bar,
        end_idx=sel_end_bar,
        n_days=pre_holdout_end_idx - sel_start_day_idx,
        base_params=params0,
        cost_cfg=cfg,
        grid_axes=grid_axes,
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

    _report("执行 Pre-Holdout 因子增量消融与 OOS 概率模型校准...", eff_folds + 2)
    ablation_table = compute_factor_ablation(ctx, best_params_obj, cfg, start_idx=sel_start_bar, end_idx=sel_end_bar)
    event_study = compute_setup_event_study(ctx, best_params_obj, cfg, start_idx=sel_start_bar, end_idx=sel_end_bar)
    prob_eval = evaluate_oos_prob_calibration(ctx, best_params_obj, cfg, start_idx=0, end_idx=pre_holdout_end_bar)
    tp_model = prob_eval.pop("model", None)

    _report("在未参与寻优的最终留出集 (Final Holdout) 单次盲测...", eff_folds + 3)
    ho_start_bar = day_bar_bounds[unique_days[holdout_start_idx]][0]
    ho_end_bar = n_bars
    ho_sig = evaluate_signals_from_context(
        ctx, best_params_obj, start_idx=ho_start_bar, end_idx=ho_end_bar, include_records=False
    )
    ho_sim = simulate_t0_portfolio(ho_sig, best_params_obj, cfg)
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
        "holdout_range": f"{unique_days[holdout_start_idx]} ~ {unique_days[-1]}",
        "holdout_days": holdout_days,
        "daily_curve": ho_daily_curve,
        "recent_trades": ho_sim["trades"][-40:],
    }

    stress = run_bootstrap_stress_test(all_oos_trades, cfg, avg_ref_price, n_iter=5000, daily_curve=all_oos_daily)

    run_id = f"wf_{timeframe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    result = {
        "run_id": run_id,
        "timeframe": timeframe,
        "start_date": unique_days[0],
        "end_date": unique_days[-1],
        "n_days": n_total_days,
        "n_bars": len(target_df),
        "wf_range": f"{unique_days[first_oos_idx]} ~ {unique_days[pre_holdout_end_idx - 1]}",
        "selection_range": f"{unique_days[sel_start_day_idx]} ~ {unique_days[pre_holdout_end_idx - 1]}",
        "holdout_range": f"{unique_days[holdout_start_idx]} ~ {unique_days[-1]}",
        "holdout_days": holdout_days,
        "purge_days": eff_purge,
        "parameter_roles": PARAMETER_ROLES,
        "data_snapshot": {
            "timeframe": timeframe,
            "start_date": unique_days[0],
            "end_date": unique_days[-1],
            "n_days": n_total_days,
            "n_bars": len(target_df),
            "sector_method": sector_meta.get("method", "equal_weight_v2_p50_hs300"),
            "gold_active_median": sector_meta.get("gold_active_median", 0),
            "copper_active_median": sector_meta.get("copper_active_median", 0),
            "hs300_coverage_pct": sector_meta.get("hs300_coverage_pct", 0.0),
        },
        "sector_coverage_pct": round(float(sector_df["sector_available"].mean()) * 100.0, 1),
        "best_params": best_params_dict,
        "oos_summary": oos_summary,
        "holdout_summary": holdout_summary,
        "event_study": event_study,
        "factor_ablation": ablation_table,
        "prob_calibration": prob_eval,
        "tp_model": tp_model,
        "folds": folds_meta,
        "oos_daily_curve": all_oos_daily,
        "oos_recent_trades": all_oos_trades[-60:],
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
) -> Dict[str, Any]:
    n_days = len(daily_curve)
    total_trades = len(trades)
    if n_days == 0:
        return {
            "n_days": 0,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl_rmb": 0.0,
            "total_fees_rmb": 0.0,
            "sleeve_return_pct": 0.0,
            "base_alpha_pct": 0.0,
            "annualized_base_alpha_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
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
        direction_stats[d_key] = {
            "trades": len(dt),
            "wins": len(dw),
            "win_rate_pct": round((len(dw) / len(dt)) * 100.0, 1) if dt else 0.0,
            "tp_first_pct": round((sum(1 for t in dt if t.get("tp_first")) / len(dt)) * 100.0, 1) if dt else 0.0,
            "net_pnl_rmb": round(sum(float(t["net_pnl_rmb"]) for t in dt), 2),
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

    return {
        "n_days": n_days,
        "total_trades": total_trades,
        "long_t_trades": sum(1 for t in trades if t["direction"] == "LONG_T"),
        "short_t_trades": sum(1 for t in trades if t["direction"] == "SHORT_T"),
        "win_rate_pct": round(win_rate, 2),
        "net_pnl_rmb": round(net_rmb, 2),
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
