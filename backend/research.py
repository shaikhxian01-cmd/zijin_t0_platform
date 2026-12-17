"""Empirical event studies, sequential factor ablation, and OOS calibrated TP-first logistic probability model."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from backend.config import AccountCostConfig, T0StrategyParams
from backend.signal_engine import (
    ComputedSignalFrame,
    IntradaySignalContext,
    evaluate_signals_from_context,
)
from backend.t0_simulator import simulate_t0_portfolio

SIGNAL_FEATURE_NAMES: List[str] = [
    "is_gapfade",
    "is_surge",
    "is_exhaust",
    "t1_regime_score",
    "gap_pct",
    "from_open",
    "vwap_dist",
    "impulse_ret",
    "vol_ratio",
    "zijin_vs_hs300",
    "zijin_vs_sector",
    "atr_pct",
]


def extract_signal_feature_vector(ctx: IntradaySignalContext, bar_idx: int, setup_type: str) -> List[float]:
    """Extract strictly point-in-time feature vector available at `bar_idx` close (zero future leak)."""
    i = max(0, min(len(ctx.ts) - 1, int(bar_idx)))
    close_p = max(1e-6, float(ctx.close[i]))
    sec_on = bool(ctx.sector_avail[i])
    hs_on = bool(ctx.hs300_avail[i])
    return [
        1.0 if setup_type == "GAPFADE_S" else 0.0,
        1.0 if setup_type == "SURGE_S" else 0.0,
        1.0 if setup_type == "EXHAUST_L" else 0.0,
        float(ctx.regime_score[i]),
        float(ctx.gap_pct[i]),
        float(ctx.from_open[i]),
        float(ctx.vwap_dist[i]),
        float(ctx.impulse_ret[i]),
        float(ctx.vol_ratio[i]),
        float(ctx.zijin_vs_hs300[i]) if hs_on else 0.0,
        float(ctx.zijin_vs_sector[i]) if sec_on else 0.0,
        float((float(ctx.atr[i]) / close_p) * 100.0),
    ]


def _sigmoid(z: np.ndarray | float) -> Any:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -12.0, 12.0)))


def fit_tp_first_logistic_model(
    samples: Sequence[Dict[str, Any]],
    l2: float = 10.0,
    lr: float = 0.12,
    steps: int = 300,
) -> Optional[Dict[str, Any]]:
    """
    Train deterministic L2-regularized Logistic Regression estimating P(net_pnl > 0 | features)
    plus per-setup empirical MFE/MAE & win/loss payoff statistics.
    """
    if len(samples) < 25:
        return None
    X = np.asarray([s["x"] for s in samples], dtype=np.float64)
    y = np.asarray([1.0 if float(s["net_pnl_rmb"]) > 0 else 0.0 for s in samples], dtype=np.float64)
    pnls = np.asarray([float(s["net_pnl_rmb"]) for s in samples], dtype=np.float64)

    mu = X.mean(axis=0)
    sd_raw = X.std(axis=0)
    sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)
    Xs = (X - mu) / sd

    n_rows, n_cols = Xs.shape
    w = np.zeros(n_cols, dtype=np.float64)
    # Initialize intercept at training empirical base rate log-odds
    pos_rate = float(np.clip(y.mean(), 0.05, 0.95))
    b = float(np.log(pos_rate / (1.0 - pos_rate)))

    for _ in range(steps):
        p = _sigmoid(Xs @ w + b)
        err = p - y
        gw = (Xs.T @ err) / n_rows + (l2 / n_rows) * w
        gb = float(err.mean())
        w -= lr * gw
        b -= lr * gb

    preds = _sigmoid(Xs @ w + b)
    brier = float(np.mean((preds - y) ** 2))
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls <= 0])
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0

    setup_priors: Dict[str, Dict[str, Any]] = {}
    for st in ("EXHAUST_L", "GAPFADE_S", "SURGE_S", "MR_L", "MR_S"):
        sub = [s for s in samples if s["setup_type"] == st]
        if not sub:
            continue
        sub_p = np.asarray([float(s["net_pnl_rmb"]) for s in sub], dtype=np.float64)
        sub_w = sub_p[sub_p > 0]
        sub_l = np.abs(sub_p[sub_p <= 0])
        setup_priors[st] = {
            "n": len(sub),
            "win_rate_pct": round(float(np.mean(sub_p > 0) * 100.0), 1),
            "tp_first_pct": round(float(np.mean([1.0 if s.get("tp_first") else 0.0 for s in sub]) * 100.0), 1),
            "avg_win_rmb": round(float(np.mean(sub_w)) if len(sub_w) else avg_win, 1),
            "avg_loss_rmb": round(float(np.mean(sub_l)) if len(sub_l) else avg_loss, 1),
            "mfe_med_pct": round(float(np.median([float(s.get("mfe_pct", 0.0)) for s in sub])), 2),
            "mae_med_pct": round(float(np.median([float(s.get("mae_pct", 0.0)) for s in sub])), 2),
        }

    return {
        "model_type": "l2_logistic_v1",
        "feature_names": SIGNAL_FEATURE_NAMES,
        "weights": np.round(w, 6).tolist(),
        "bias": round(float(b), 6),
        "mean": np.round(mu, 6).tolist(),
        "std": np.round(sd, 6).tolist(),
        "n_train": int(n_rows),
        "base_win_rate_pct": round(pos_rate * 100.0, 2),
        "avg_win_rmb": round(avg_win, 2),
        "avg_loss_rmb": round(avg_loss, 2),
        "brier_in_sample": round(brier, 4),
        "train_range": f"{samples[0]['trade_date']} ~ {samples[-1]['trade_date']}",
        "setup_priors": setup_priors,
    }


def score_tp_first_probability(
    model: Optional[Dict[str, Any]],
    feature_vec: Sequence[float],
    setup_type: str = "",
) -> Dict[str, Any]:
    """Evaluate calibrated conditional win probability & expected RMB payoff from fitted model."""
    if not model or not model.get("weights"):
        return {
            "available": False,
            "p_win": None,
            "expected_pnl_rmb": None,
            "similar_n": 0,
            "prior_win_pct": None,
            "prior_mfe_med_pct": None,
            "prior_mae_med_pct": None,
            "top_drivers": [],
        }

    w = np.asarray(model["weights"], dtype=np.float64)
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    x = np.asarray(feature_vec, dtype=np.float64)
    if len(x) != len(w):
        return {"available": False, "p_win": None, "expected_pnl_rmb": None, "similar_n": 0, "top_drivers": []}

    xs = (x - mu) / np.where(sd > 1e-6, sd, 1.0)
    contrib = xs * w
    z = float(np.sum(contrib) + float(model["bias"]))
    # Mild shrinkage toward setup/global prior avoids overconfident tails
    p_raw = float(_sigmoid(z))
    p_cal = float(np.clip(0.85 * p_raw + 0.15 * (float(model.get("base_win_rate_pct", 50.0)) / 100.0), 0.10, 0.90))

    priors = (model.get("setup_priors") or {}).get(setup_type) or {}
    aw = float(priors.get("avg_win_rmb") or model.get("avg_win_rmb") or 1500.0)
    al = float(priors.get("avg_loss_rmb") or model.get("avg_loss_rmb") or 1500.0)
    ev = p_cal * aw - (1.0 - p_cal) * al

    names = model.get("feature_names") or SIGNAL_FEATURE_NAMES
    ranked = sorted(zip(names, contrib.tolist()), key=lambda t: abs(t[1]), reverse=True)[:3]
    return {
        "available": True,
        "p_win": round(p_cal * 100.0, 1),
        "p_raw": round(p_raw * 100.0, 1),
        "expected_pnl_rmb": round(ev, 0),
        "similar_n": int(priors.get("n") or model.get("n_train") or 0),
        "prior_win_pct": priors.get("win_rate_pct"),
        "prior_tp_first_pct": priors.get("tp_first_pct"),
        "prior_mfe_med_pct": priors.get("mfe_med_pct"),
        "prior_mae_med_pct": priors.get("mae_med_pct"),
        "top_drivers": [{"feature": k, "contrib": round(float(v), 3)} for k, v in ranked],
    }


def evaluate_oos_prob_calibration(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    start_idx: int,
    end_idx: int,
    min_train_trades: int = 35,
) -> Dict[str, Any]:
    """
    Train expanding OOS logistic probability model strictly on Pre-Holdout history
    and return both OOS calibration metrics & final Pre-Holdout model for live deployment.
    """
    sig = evaluate_signals_from_context(ctx, params, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim = simulate_t0_portfolio(sig, params, cost_cfg)
    trades = sim["trades"]

    samples: List[Dict[str, Any]] = []
    for tr in trades:
        si = int(tr.get("signal_idx", -1))
        if si < 0:
            continue
        samples.append(
            {
                "trade_date": tr["trade_date"],
                "setup_type": tr["setup_type"],
                "net_pnl_rmb": float(tr["net_pnl_rmb"]),
                "tp_first": bool(tr.get("tp_first", False)),
                "mfe_pct": float(tr.get("mfe_pct", 0.0)),
                "mae_pct": float(tr.get("mae_pct", 0.0)),
                "x": extract_signal_feature_vector(ctx, start_idx + si, tr["setup_type"]),
            }
        )

    final_model = fit_tp_first_logistic_model(samples)
    if len(samples) < min_train_trades + 15:
        return {
            "oos_trades": 0,
            "oos_brier": None,
            "calibration_bins": [],
            "gate_p50_delta_rmb": 0.0,
            "model": final_model,
        }

    oos_preds: List[float] = []
    oos_ys: List[float] = []
    oos_pnls: List[float] = []
    cur_model: Optional[Dict[str, Any]] = None
    for idx in range(min_train_trades, len(samples)):
        if (idx - min_train_trades) % 10 == 0 or cur_model is None:
            # 2-trade gap ensures clean chronological isolation
            cur_model = fit_tp_first_logistic_model(samples[: idx - 2])
        if not cur_model:
            continue
        sc = score_tp_first_probability(cur_model, samples[idx]["x"], samples[idx]["setup_type"])
        if sc["available"]:
            oos_preds.append(float(sc["p_win"]) / 100.0)
            oos_ys.append(1.0 if samples[idx]["net_pnl_rmb"] > 0 else 0.0)
            oos_pnls.append(samples[idx]["net_pnl_rmb"])

    if not oos_preds:
        return {"oos_trades": 0, "oos_brier": None, "calibration_bins": [], "gate_p50_delta_rmb": 0.0, "model": final_model}

    p_arr = np.asarray(oos_preds, dtype=np.float64)
    y_arr = np.asarray(oos_ys, dtype=np.float64)
    pnl_arr = np.asarray(oos_pnls, dtype=np.float64)
    brier = float(np.mean((p_arr - y_arr) ** 2))

    bins = []
    for label, lo, hi in [("低胜率 (<50%)", 0.0, 0.50), ("中性 (50~60%)", 0.50, 0.60), ("高胜率 (≥60%)", 0.60, 1.01)]:
        m = (p_arr >= lo) & (p_arr < hi)
        if np.any(m):
            bins.append(
                {
                    "label": label,
                    "trades": int(np.sum(m)),
                    "avg_pred_pct": round(float(np.mean(p_arr[m]) * 100.0), 1),
                    "real_win_pct": round(float(np.mean(y_arr[m]) * 100.0), 1),
                    "net_pnl_rmb": round(float(np.sum(pnl_arr[m])), 2),
                }
            )

    p50_mask = p_arr >= 0.50
    gated_pnl = float(np.sum(pnl_arr[p50_mask])) if np.any(p50_mask) else 0.0
    all_pnl = float(np.sum(pnl_arr))
    return {
        "oos_trades": len(oos_preds),
        "oos_brier": round(brier, 4),
        "oos_all_pnl_rmb": round(all_pnl, 2),
        "gate_p50_trades": int(np.sum(p50_mask)),
        "gate_p50_win_pct": round(float(np.mean(y_arr[p50_mask]) * 100.0), 1) if np.any(p50_mask) else 0.0,
        "gate_p50_pnl_rmb": round(gated_pnl, 2),
        "gate_p50_delta_rmb": round(gated_pnl - all_pnl, 2),
        "calibration_bins": bins,
        "model": final_model,
    }


def compute_setup_event_study(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    start_idx: int,
    end_idx: int,
) -> Dict[str, Any]:
    """Produce per-setup event study (MFE/MAE quantiles, TP-first%, forward 1/3/6/12b returns, T-1 regime)."""
    sig = evaluate_signals_from_context(ctx, params, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim = simulate_t0_portfolio(sig, params, cost_cfg)
    sm = sim["summary"]
    trades = sim["trades"]

    # Map day end relative to slice
    m = len(sig.ts)
    day_end = np.zeros(m, dtype=int)
    cur_e = m - 1
    for idx in range(m - 1, -1, -1):
        if idx == m - 1 or sig.trade_date[idx] != sig.trade_date[idx + 1]:
            cur_e = idx
        day_end[idx] = cur_e

    ts_to_local = {ts: idx for idx, ts in enumerate(sig.ts)}
    fwd_buckets: Dict[str, Dict[int, List[float]]] = {}
    days_by_setup: Dict[str, set[str]] = {}
    for t in trades:
        st = t["setup_type"]
        days_by_setup.setdefault(st, set()).add(t["trade_date"])
        li = ts_to_local.get(t["entry_ts"])
        if li is None or t["entry_price"] <= 0:
            continue
        d = 1 if t["direction"] == "LONG_T" else -1
        ep = float(t["entry_price"])
        de = day_end[li]
        fb = fwd_buckets.setdefault(st, {1: [], 3: [], 6: [], 12: []})
        for h in (1, 3, 6, 12):
            ti = min(de, li + h)
            fb[h].append(d * ((float(sig.close[ti]) / ep) - 1.0) * 100.0)

    setups_out: Dict[str, Any] = {}
    for st, stats in (sm.get("setup_breakdown") or {}).items():
        fb = fwd_buckets.get(st, {})
        setups_out[st] = {
            **stats,
            "active_days": len(days_by_setup.get(st, set())),
            "fwd_1b_pct": round(float(np.mean(fb[1])) if fb.get(1) else 0.0, 3),
            "fwd_3b_pct": round(float(np.mean(fb[3])) if fb.get(3) else 0.0, 3),
            "fwd_6b_pct": round(float(np.mean(fb[6])) if fb.get(6) else 0.0, 3),
            "fwd_12b_pct": round(float(np.mean(fb[12])) if fb.get(12) else 0.0, 3),
        }

    return {
        "n_days": sm["n_days"],
        "setups": setups_out,
        "directions": sm.get("direction_breakdown") or {},
        "pre_regime_breakdown": sm.get("pre_regime_breakdown") or {},
        "ex_post_regime_breakdown": sm.get("ex_post_regime_breakdown") or {},
        "exit_breakdown": sm.get("exit_breakdown") or {},
    }


def _filter_sig_setup(sig: ComputedSignalFrame, keep_setup: str) -> ComputedSignalFrame:
    s = copy.copy(sig)
    act = list(s.action)
    for i, a in enumerate(act):
        if a in ("BUY", "SELL") and s.setup_type[i] != keep_setup:
            act[i] = "HOLD"
    s.action = act
    return s


def compute_factor_ablation(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    start_idx: int,
    end_idx: int,
) -> List[Dict[str, Any]]:
    """
    Compare 0-T benchmark, isolated single setups, unconditioned baseline, and sequential factor additions
    on identical data slice [start_idx : end_idx] (SMF-P1-01 / Section 5).
    """
    n_days = len(set(ctx.trade_date[start_idx:end_idx]))
    rows: List[Dict[str, Any]] = [
        {
            "stage": "0-T 基线 (不做T)",
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_rmb": 0.0,
            "wool_per_share_rmb": 0.0,
            "max_drawdown_pct": 0.0,
            "delta_pnl_rmb": 0.0,
        }
    ]

    # Step 1: Unconditioned structural triggers (disable HS300, Gap-Sector, MA60, Sector-Crash, Vol-Break)
    p_bare = T0StrategyParams(
        **{
            **params.to_dict(),
            "use_hs300_rs_filter": False,
            "use_gap_sector_filter": False,
            "ma60_lock_enabled": False,
            "sector_crash_pct": 99.0,
            "vol_break": 9.9,
            "consec_bear_limit": 9,
        }
    )
    ctx_bare = copy.copy(ctx)
    ctx_bare.knife_block = np.zeros_like(ctx.knife_block)
    ctx_bare.breakout_block = np.zeros_like(ctx.breakout_block)
    ctx_bare.sector_avail = np.zeros_like(ctx.sector_avail)
    ctx_bare.sector_crash_lock = np.zeros_like(ctx.sector_crash_lock)

    sig_bare = evaluate_signals_from_context(ctx_bare, p_bare, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim_bare = simulate_t0_portfolio(sig_bare, p_bare, cost_cfg)["summary"]

    # Step 2: + ToD Volume & Knife Guard (still no MA60/Sector/HS300)
    p_vol = T0StrategyParams(**{**params.to_dict(), "use_hs300_rs_filter": False, "use_gap_sector_filter": False, "ma60_lock_enabled": False})
    ctx_vol = copy.copy(ctx)
    ctx_vol.sector_avail = np.zeros_like(ctx.sector_avail)
    ctx_vol.sector_crash_lock = np.zeros_like(ctx.sector_crash_lock)
    sig_vol = evaluate_signals_from_context(ctx_vol, p_vol, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim_vol = simulate_t0_portfolio(sig_vol, p_vol, cost_cfg)["summary"]

    # Step 3: + MA60 Trend Hard Lock
    p_ma = T0StrategyParams(**{**params.to_dict(), "use_hs300_rs_filter": False, "use_gap_sector_filter": False, "ma60_lock_enabled": True})
    sig_ma = evaluate_signals_from_context(ctx_vol, p_ma, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim_ma = simulate_t0_portfolio(sig_ma, p_ma, cost_cfg)["summary"]

    # Step 4: + Equal-Weight Sector Crash & Gap-Sector Filters
    p_sec = T0StrategyParams(**{**params.to_dict(), "use_hs300_rs_filter": False, "use_gap_sector_filter": True, "ma60_lock_enabled": True})
    sig_sec = evaluate_signals_from_context(ctx, p_sec, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim_sec = simulate_t0_portfolio(sig_sec, p_sec, cost_cfg)["summary"]

    # Step 5: + Full Conditioned Current Strategy (+ HS300 Relative Strength)
    sig_full = evaluate_signals_from_context(ctx, params, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim_full = simulate_t0_portfolio(sig_full, params, cost_cfg)["summary"]

    # Isolated single-setup benchmarks under active conditioned guards
    isolated_entries = []
    for st, lbl in [("GAPFADE_S", "仅 GAPFADE_S (孤立基线)"), ("SURGE_S", "仅 SURGE_S (孤立基线)"), ("EXHAUST_L", "仅 EXHAUST_L (孤立基线)")]:
        sm_iso = simulate_t0_portfolio(_filter_sig_setup(sig_full, st), params, cost_cfg)["summary"]
        isolated_entries.append((lbl, sm_iso))

    prev_pnl = 0.0
    for lbl, sm_cur in [
        *isolated_entries,
        ("1. 无过滤裸结构触发 (三策略)", sim_bare),
        ("2. + ToD量能/防飞刀过滤", sim_vol),
        ("3. + MA60 趋势硬拦截", sim_ma),
        ("4. + 等权金铜板块联动过滤", sim_sec),
        ("5. + 沪深300相对强弱 (完整策略)", sim_full),
    ]:
        net_val = float(sm_cur.get("net_pnl_rmb", 0.0))
        rows.append(
            {
                "stage": lbl,
                "n_days": n_days,
                "trades": int(sm_cur.get("total_trades", 0)),
                "win_rate_pct": float(sm_cur.get("win_rate_pct", 0.0)),
                "profit_factor": float(sm_cur.get("profit_factor", 0.0)),
                "net_pnl_rmb": round(net_val, 2),
                "wool_per_share_rmb": float(sm_cur.get("wool_per_share_rmb", 0.0)),
                "max_drawdown_pct": float(sm_cur.get("max_drawdown_pct", 0.0)),
                "delta_pnl_rmb": round(net_val - prev_pnl, 2) if lbl.startswith(("2.", "3.", "4.", "5.")) else round(net_val, 2),
            }
        )
        if lbl.startswith(("1.", "2.", "3.", "4.", "5.")):
            prev_pnl = net_val

    return rows
