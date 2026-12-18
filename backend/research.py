"""Empirical event studies, sequential factor ablation, and OOS calibrated TP-first logistic probability model."""

from __future__ import annotations

import copy
import itertools
import math
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _fit_binary_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 10.0,
    lr: float = 0.12,
    steps: int = 300,
) -> Dict[str, Any]:
    """Fit a deterministic L2-regularized binary logistic head."""
    mu = X.mean(axis=0)
    sd_raw = X.std(axis=0)
    sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)
    Xs = (X - mu) / sd

    n_rows, n_cols = Xs.shape
    w = np.zeros(n_cols, dtype=np.float64)
    pos_rate = float(np.clip(y.mean(), 0.03, 0.97))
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
    return {
        "weights": np.round(w, 6).tolist(),
        "bias": round(float(b), 6),
        "mean": np.round(mu, 6).tolist(),
        "std": np.round(sd, 6).tolist(),
        "base_rate": round(pos_rate, 4),
        "brier": round(brier, 4),
    }


def _classify_trade_outcome(sample: Dict[str, Any]) -> str:
    er = str(sample.get("exit_reason") or "").upper()
    if er == "TAKE_PROFIT":
        return "TP"
    if er == "HARD_STOP":
        return "SL"
    if er in ("TIME_STOP", "EOD_FLATTEN", "OPPOSITE_SIG"):
        return "OTHER"
    if bool(sample.get("tp_first", False)):
        return "TP"
    return "SL" if float(sample.get("net_pnl_rmb", 0.0)) < 0 else "OTHER"


def _fit_single_outcome_bundle(
    samples: Sequence[Dict[str, Any]],
    l2: float = 10.0,
    lr: float = 0.12,
    steps: int = 300,
    min_samples: int = 15,
) -> Optional[Dict[str, Any]]:
    """Train directional multi-outcome (TP / SL / OTHER) heads + conditional RMB payoffs."""
    if len(samples) < min_samples:
        return None
    X = np.asarray([s["x"] for s in samples], dtype=np.float64)
    pnls = np.asarray([float(s["net_pnl_rmb"]) for s in samples], dtype=np.float64)
    outcomes = [_classify_trade_outcome(s) for s in samples]
    y_win = np.asarray([1.0 if p > 0 else 0.0 for p in pnls], dtype=np.float64)
    y_tp = np.asarray([1.0 if o == "TP" else 0.0 for o in outcomes], dtype=np.float64)
    y_sl = np.asarray([1.0 if o == "SL" else 0.0 for o in outcomes], dtype=np.float64)

    win_head = _fit_binary_logistic(X, y_win, l2=l2, lr=lr, steps=steps)
    tp_head = _fit_binary_logistic(X, y_tp, l2=l2, lr=lr, steps=steps)
    sl_head = _fit_binary_logistic(X, y_sl, l2=l2, lr=lr, steps=steps)

    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls <= 0])
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0

    tp_pnls = pnls[y_tp > 0.5]
    sl_pnls = np.abs(pnls[y_sl > 0.5])
    oth_pnls = pnls[(y_tp < 0.5) & (y_sl < 0.5)]

    e_gain_tp = float(np.mean(tp_pnls)) if len(tp_pnls) else avg_win
    e_loss_sl = float(np.mean(sl_pnls)) if len(sl_pnls) else avg_loss
    e_other = float(np.mean(oth_pnls)) if len(oth_pnls) else 0.0

    setup_priors: Dict[str, Dict[str, Any]] = {}
    for st in ("EXHAUST_L", "GAPFADE_S", "SURGE_S", "MR_L", "MR_S"):
        idxs = [k for k, s in enumerate(samples) if s["setup_type"] == st]
        if not idxs:
            continue
        sub_p = pnls[idxs]
        sub_tp = y_tp[idxs] > 0.5
        sub_sl = y_sl[idxs] > 0.5
        sub_oth = (~sub_tp) & (~sub_sl)
        sub_w = sub_p[sub_p > 0]
        sub_l = np.abs(sub_p[sub_p <= 0])
        setup_priors[st] = {
            "n": len(idxs),
            "win_rate_pct": round(float(np.mean(sub_p > 0) * 100.0), 1),
            "tp_first_pct": round(float(np.mean(sub_tp) * 100.0), 1),
            "sl_first_pct": round(float(np.mean(sub_sl) * 100.0), 1),
            "other_pct": round(float(np.mean(sub_oth) * 100.0), 1),
            "e_gain_tp_rmb": round(float(np.mean(sub_p[sub_tp])) if np.any(sub_tp) else e_gain_tp, 1),
            "e_loss_sl_rmb": round(float(np.mean(np.abs(sub_p[sub_sl]))) if np.any(sub_sl) else e_loss_sl, 1),
            "e_other_rmb": round(float(np.mean(sub_p[sub_oth])) if np.any(sub_oth) else e_other, 1),
            "avg_win_rmb": round(float(np.mean(sub_w)) if len(sub_w) else avg_win, 1),
            "avg_loss_rmb": round(float(np.mean(sub_l)) if len(sub_l) else avg_loss, 1),
            "mfe_med_pct": round(float(np.median([float(samples[k].get("mfe_pct", 0.0)) for k in idxs])), 2),
            "mae_med_pct": round(float(np.median([float(samples[k].get("mae_pct", 0.0)) for k in idxs])), 2),
        }

    return {
        "model_type": "multi_outcome_l2_v2",
        "feature_names": SIGNAL_FEATURE_NAMES,
        "weights": win_head["weights"],
        "bias": win_head["bias"],
        "mean": win_head["mean"],
        "std": win_head["std"],
        "win_head": win_head,
        "tp_head": tp_head,
        "sl_head": sl_head,
        "n_train": int(len(samples)),
        "base_win_rate_pct": round(float(win_head["base_rate"]) * 100.0, 2),
        "prior_tp_rate": round(float(tp_head["base_rate"]), 4),
        "prior_sl_rate": round(float(sl_head["base_rate"]), 4),
        "avg_win_rmb": round(avg_win, 2),
        "avg_loss_rmb": round(avg_loss, 2),
        "e_gain_tp_rmb": round(e_gain_tp, 2),
        "e_loss_sl_rmb": round(e_loss_sl, 2),
        "e_other_rmb": round(e_other, 2),
        "brier_in_sample": win_head["brier"],
        "train_range": f"{samples[0]['trade_date']} ~ {samples[-1]['trade_date']}",
        "setup_priors": setup_priors,
    }


def _infer_direction(setup_type: str, direction: str = "") -> str:
    if direction in ("LONG_T", "SHORT_T"):
        return direction
    if setup_type in ("EXHAUST_L", "MR_L"):
        return "LONG_T"
    if setup_type in ("SURGE_S", "GAPFADE_S", "MR_S"):
        return "SHORT_T"
    return ""


def fit_tp_first_logistic_model(
    samples: Sequence[Dict[str, Any]],
    l2: float = 10.0,
    lr: float = 0.12,
    steps: int = 300,
) -> Optional[Dict[str, Any]]:
    """
    Train strictly separated LONG_T and SHORT_T 3-outcome (TP / SL / TIME_EOD) L2 logistic models
    plus a fallback pooled bundle for small datasets.
    """
    if len(samples) < 15:
        return None

    long_s = [s for s in samples if _infer_direction(str(s.get("setup_type", "")), str(s.get("direction", ""))) == "LONG_T"]
    short_s = [s for s in samples if _infer_direction(str(s.get("setup_type", "")), str(s.get("direction", ""))) == "SHORT_T"]

    long_m = _fit_single_outcome_bundle(long_s, l2=l2, lr=lr, steps=steps, min_samples=15)
    short_m = _fit_single_outcome_bundle(short_s, l2=l2, lr=lr, steps=steps, min_samples=15)
    pooled_m = _fit_single_outcome_bundle(samples, l2=l2, lr=lr, steps=steps, min_samples=15)
    if pooled_m is None:
        return None

    return {
        "model_type": "dir_multi_outcome_ev_v2",
        "feature_names": SIGNAL_FEATURE_NAMES,
        "directions": {
            "LONG_T": long_m,
            "SHORT_T": short_m,
        },
        "pooled": pooled_m,
        # Compatibility top-level keys mirrored from pooled bundle
        "weights": pooled_m["weights"],
        "bias": pooled_m["bias"],
        "mean": pooled_m["mean"],
        "std": pooled_m["std"],
        "n_train": pooled_m["n_train"],
        "base_win_rate_pct": pooled_m["base_win_rate_pct"],
        "avg_win_rmb": pooled_m["avg_win_rmb"],
        "avg_loss_rmb": pooled_m["avg_loss_rmb"],
        "brier_in_sample": pooled_m["brier_in_sample"],
        "train_range": pooled_m["train_range"],
        "setup_priors": pooled_m["setup_priors"],
    }


def _eval_head_prob(head: Dict[str, Any], x: np.ndarray) -> tuple[float, np.ndarray]:
    w = np.asarray(head["weights"], dtype=np.float64)
    mu = np.asarray(head["mean"], dtype=np.float64)
    sd = np.asarray(head["std"], dtype=np.float64)
    xs = (x - mu) / np.where(sd > 1e-6, sd, 1.0)
    contrib = xs * w
    z = float(np.sum(contrib) + float(head["bias"]))
    return float(_sigmoid(z)), contrib


def score_tp_first_probability(
    model: Optional[Dict[str, Any]],
    feature_vec: Sequence[float],
    setup_type: str = "",
    direction: str = "",
) -> Dict[str, Any]:
    """
    Evaluate directional 3-outcome probabilities P(TP), P(SL), P(OTHER) and conditional payoff EV:
      EV = P(TP)*E[G|TP] - P(SL)*E[L|SL] + P(OTHER)*E[OTHER]
    """
    if not model:
        return {
            "available": False,
            "p_win": None,
            "p_tp": None,
            "p_sl": None,
            "p_other": None,
            "expected_pnl_rmb": None,
            "similar_n": 0,
            "prior_win_pct": None,
            "prior_mfe_med_pct": None,
            "prior_mae_med_pct": None,
            "top_drivers": [],
        }

    dir_key = _infer_direction(setup_type, direction)
    sub_m = None
    if model.get("model_type") == "dir_multi_outcome_ev_v2":
        sub_m = (model.get("directions") or {}).get(dir_key) or model.get("pooled")
    else:
        sub_m = model

    if not sub_m or not sub_m.get("weights"):
        return {
            "available": False,
            "p_win": None,
            "p_tp": None,
            "p_sl": None,
            "p_other": None,
            "expected_pnl_rmb": None,
            "similar_n": 0,
            "prior_win_pct": None,
            "prior_mfe_med_pct": None,
            "prior_mae_med_pct": None,
            "top_drivers": [],
        }

    x = np.asarray(feature_vec, dtype=np.float64)
    w_ref = sub_m.get("weights") or []
    if len(x) != len(w_ref):
        return {
            "available": False,
            "p_win": None,
            "p_tp": None,
            "p_sl": None,
            "p_other": None,
            "expected_pnl_rmb": None,
            "similar_n": 0,
            "top_drivers": [],
        }

    priors = (sub_m.get("setup_priors") or {}).get(setup_type) or {}
    base_win = float(sub_m.get("base_win_rate_pct", 50.0)) / 100.0

    if sub_m.get("tp_head") and sub_m.get("sl_head") and sub_m.get("win_head"):
        p_win_raw, contrib = _eval_head_prob(sub_m["win_head"], x)
        p_tp_raw, tp_contrib = _eval_head_prob(sub_m["tp_head"], x)
        p_sl_raw, _ = _eval_head_prob(sub_m["sl_head"], x)

        prior_tp = float(sub_m.get("prior_tp_rate", base_win))
        prior_sl = float(sub_m.get("prior_sl_rate", 1.0 - base_win))
        p_tp = float(np.clip(0.80 * p_tp_raw + 0.20 * prior_tp, 0.03, 0.90))
        p_sl = float(np.clip(0.80 * p_sl_raw + 0.20 * prior_sl, 0.03, 0.90))
        p_oth = float(np.clip(1.0 - p_tp - p_sl, 0.02, 0.90))
        norm = p_tp + p_sl + p_oth
        p_tp, p_sl, p_oth = p_tp / norm, p_sl / norm, p_oth / norm
        p_cal = float(np.clip(0.85 * p_win_raw + 0.15 * base_win, 0.08, 0.92))
        p_raw = p_win_raw

        e_g = float(priors.get("e_gain_tp_rmb") if priors.get("e_gain_tp_rmb") is not None else (sub_m.get("e_gain_tp_rmb") or 1500.0))
        e_l = float(priors.get("e_loss_sl_rmb") if priors.get("e_loss_sl_rmb") is not None else (sub_m.get("e_loss_sl_rmb") or 1500.0))
        e_o = float(priors.get("e_other_rmb") if priors.get("e_other_rmb") is not None else (sub_m.get("e_other_rmb") or 0.0))
        ev = p_tp * e_g - p_sl * e_l + p_oth * e_o
        # Rank feature importance using TP/Win logit drivers
        driver_vec = tp_contrib if float(np.max(np.abs(tp_contrib))) > 1e-6 else contrib
    else:
        p_raw, driver_vec = _eval_head_prob(sub_m, x)
        p_cal = float(np.clip(0.85 * p_raw + 0.15 * base_win, 0.10, 0.90))
        e_g = float(priors.get("avg_win_rmb") or sub_m.get("avg_win_rmb") or 1500.0)
        e_l = float(priors.get("avg_loss_rmb") or sub_m.get("avg_loss_rmb") or 1500.0)
        e_o = 0.0
        p_tp, p_sl, p_oth = p_cal, 1.0 - p_cal, 0.0
        ev = p_tp * e_g - p_sl * e_l

    names = sub_m.get("feature_names") or SIGNAL_FEATURE_NAMES
    ranked = sorted(zip(names, driver_vec.tolist()), key=lambda t: abs(t[1]), reverse=True)[:3]
    return {
        "available": True,
        "experimental": True,
        "direction": dir_key or "POOLED",
        "model_scope": "directional" if (model.get("directions") or {}).get(dir_key) else "pooled",
        "p_win": round(p_cal * 100.0, 1),
        "p_raw": round(p_raw * 100.0, 1),
        "base_win_rate_pct": round(base_win * 100.0, 2),
        "p_tp": round(p_tp * 100.0, 1),
        "p_sl": round(p_sl * 100.0, 1),
        "p_other": round(p_oth * 100.0, 1),
        "prior_tp_pct": round(float(sub_m.get("prior_tp_rate", 0.35)) * 100.0, 2),
        "prior_sl_pct": round(float(sub_m.get("prior_sl_rate", 0.25)) * 100.0, 2),
        "prior_other_pct": round(max(0.02, 1.0 - float(sub_m.get("prior_tp_rate", 0.35)) - float(sub_m.get("prior_sl_rate", 0.25))) * 100.0, 2),
        "e_gain_tp_rmb": round(e_g, 0),
        "e_loss_sl_rmb": round(e_l, 0),
        "e_other_rmb": round(e_o, 0),
        "expected_pnl_rmb": round(ev, 0),
        "similar_n": int(priors.get("n") or sub_m.get("n_train") or 0),
        "prior_win_pct": priors.get("win_rate_pct"),
        "prior_tp_first_pct": priors.get("tp_first_pct"),
        "prior_mfe_med_pct": priors.get("mfe_med_pct"),
        "prior_mae_med_pct": priors.get("mae_med_pct"),
        "top_drivers": [{"feature": k, "contrib": round(float(v), 3)} for k, v in ranked],
    }


def _select_causal_ev_threshold(val_rows: Sequence[Dict[str, Any]]) -> float:
    """Select EV threshold strictly inside an earlier validation slice (maximizing PnL with min trade retention)."""
    if len(val_rows) < 6:
        return 0.0
    total_pnl = float(sum(r["net_pnl_rmb"] for r in val_rows))
    min_keep = max(4, int(np.ceil(len(val_rows) * 0.35)))
    best_th = 0.0
    best_pnl = total_pnl
    for th in (-600.0, -300.0, -100.0, 0.0, 150.0, 300.0, 500.0):
        kept = [r["net_pnl_rmb"] for r in val_rows if r["ev_rmb"] >= th]
        if len(kept) < min_keep:
            continue
        p_sum = float(sum(kept))
        if p_sum > best_pnl + 1e-6:
            best_pnl = p_sum
            best_th = float(th)
    return best_th if best_pnl > total_pnl + 100.0 else 0.0


def _compute_multiclass_metrics(oos_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute 3-class (TP / SL / OTHER) Brier, Log Loss, ECE per class, and skill vs causal training priors."""
    if not oos_records:
        return {
            "multiclass_brier": None,
            "multiclass_brier_prior": None,
            "multiclass_brier_skill_pct": 0.0,
            "multiclass_log_loss": None,
            "multiclass_log_loss_prior": None,
            "log_loss_skill_pct": 0.0,
            "class_ece_pct": {},
        }

    cls_map = {"TP": 0, "SL": 1, "OTHER": 2}
    n = len(oos_records)
    y_oh = np.zeros((n, 3), dtype=np.float64)
    p_mat = np.zeros((n, 3), dtype=np.float64)
    q_mat = np.zeros((n, 3), dtype=np.float64)

    for idx, r in enumerate(oos_records):
        c = cls_map.get(str(r.get("outcome", "OTHER")), 2)
        y_oh[idx, c] = 1.0
        p_vec = np.array([float(r["p_tp"]), float(r["p_sl"]), float(r["p_other"])], dtype=np.float64)
        p_vec = np.clip(p_vec, 1e-4, 0.999)
        p_vec /= np.sum(p_vec)
        q_vec = np.array([float(r["prior_tp"]), float(r["prior_sl"]), float(r["prior_other"])], dtype=np.float64)
        q_vec = np.clip(q_vec, 1e-4, 0.999)
        q_vec /= np.sum(q_vec)
        p_mat[idx] = p_vec
        q_mat[idx] = q_vec

    mc_brier = float(np.mean(np.sum((p_mat - y_oh) ** 2, axis=1)))
    mc_brier_prior = float(np.mean(np.sum((q_mat - y_oh) ** 2, axis=1)))
    mc_brier_skill = ((1.0 - mc_brier / mc_brier_prior) * 100.0) if mc_brier_prior > 1e-9 else 0.0

    mc_logloss = float(-np.mean(np.sum(y_oh * np.log(np.clip(p_mat, 1e-6, 1.0)), axis=1)))
    mc_logloss_prior = float(-np.mean(np.sum(y_oh * np.log(np.clip(q_mat, 1e-6, 1.0)), axis=1)))
    mc_ll_skill = ((1.0 - mc_logloss / mc_logloss_prior) * 100.0) if mc_logloss_prior > 1e-9 else 0.0

    ece_by_cls: Dict[str, float] = {}
    bins_edges = np.linspace(0.0, 1.0, 6)
    for cname, ci in cls_map.items():
        probs_c = p_mat[:, ci]
        truth_c = y_oh[:, ci]
        ece_val = 0.0
        for b0, b1 in zip(bins_edges[:-1], bins_edges[1:]):
            mask = (probs_c >= b0) & (probs_c <= b1 if b1 == 1.0 else probs_c < b1)
            if np.any(mask):
                acc = float(np.mean(truth_c[mask]))
                conf = float(np.mean(probs_c[mask]))
                ece_val += (float(np.sum(mask)) / n) * abs(acc - conf)
        ece_by_cls[cname] = round(ece_val * 100.0, 2)

    return {
        "multiclass_brier": round(mc_brier, 4),
        "multiclass_brier_prior": round(mc_brier_prior, 4),
        "multiclass_brier_skill_pct": round(mc_brier_skill, 2),
        "multiclass_log_loss": round(mc_logloss, 4),
        "multiclass_log_loss_prior": round(mc_logloss_prior, 4),
        "log_loss_skill_pct": round(mc_ll_skill, 2),
        "class_ece_pct": ece_by_cls,
    }


def run_nested_calibration_on_samples(
    samples: Sequence[Dict[str, Any]],
    base_shares: int = 50000,
    min_train_trades: int = 35,
    outer_start_idx: Optional[int] = None,
    provenance: str = "CANONICAL_CAUSAL_EVENT_LEDGER",
) -> Dict[str, Any]:
    """
    Shared strictly nested OOS calibration core across arbitrary chronological sample streams.
      - Inner window [0 : t_fit] fits directional (LONG_T / SHORT_T) 3-outcome EV models
      - Inner val [t_fit : t_val] selects directional EV threshold causally
      - Outer blind fold [t_val : t_test] tests threshold, binary & multiclass Brier, Log Loss, and ECE
    """
    base_sh = max(1, int(base_shares))
    final_model = fit_tp_first_logistic_model(samples)
    if final_model is not None:
        final_model["experimental"] = True
        final_model["gate_recommended"] = False
        final_model["provenance"] = provenance

    eff_min_fit = min(min_train_trades, max(20, int(len(samples) * 0.45))) if len(samples) >= 40 else min_train_trades
    start_pos = outer_start_idx if outer_start_idx is not None else max(eff_min_fit + 12, int(len(samples) * 0.50))
    if len(samples) < eff_min_fit + 18 or start_pos >= len(samples):
        return {
            "experimental": True,
            "provenance": provenance,
            "oos_trades": 0,
            "oos_brier": None,
            "oos_brier_baseline": None,
            "brier_skill_pct": 0.0,
            "multiclass_brier": None,
            "multiclass_brier_prior": None,
            "multiclass_log_loss": None,
            "multiclass_log_loss_prior": None,
            "class_ece_pct": {},
            "calibration_bins": [],
            "ev_bins": [],
            "gate_p50_delta_rmb": 0.0,
            "gate_nested_ev_delta_rmb": 0.0,
            "gate_nested_ev_effective": False,
            "directional_oos": {},
            "chosen_ev_thresholds": {"LONG_T": 0.0, "SHORT_T": 0.0},
            "scored_events": [],
            "model": final_model,
        }

    n_s = len(samples)
    step = max(12, int(np.ceil((n_s - start_pos) / 5.0)))
    oos_records: List[Dict[str, Any]] = []
    last_thresholds = {"LONG_T": 0.0, "SHORT_T": 0.0}

    for t0 in range(start_pos, n_s, step):
        t1 = min(n_s, t0 + step)
        hist_end = t0 - 2  # 2-trade purge gap strictly before outer test trade
        # Also ensure strict date gap (>= 1 day) against outer test fold start
        test_date0 = str(samples[t0]["trade_date"])
        while hist_end > 0 and str(samples[hist_end - 1]["trade_date"]) >= test_date0:
            hist_end -= 1
        if hist_end < eff_min_fit:
            continue
        hist = list(samples[:hist_end])
        split_idx = max(int(len(hist) * 0.62), 20)
        if len(hist) - split_idx < 8:
            split_idx = max(18, len(hist) - 8)
        inner_fit = hist[: split_idx - 1]
        inner_val = hist[split_idx:]
        m_inner = fit_tp_first_logistic_model(inner_fit)
        th_by_dir = {"LONG_T": 0.0, "SHORT_T": 0.0}
        if m_inner and len(inner_val) >= 6:
            val_scored: List[Dict[str, Any]] = []
            for vs in inner_val:
                sc_v = score_tp_first_probability(m_inner, vs["x"], vs["setup_type"], vs["direction"])
                if sc_v["available"] and sc_v["expected_pnl_rmb"] is not None:
                    val_scored.append(
                        {
                            "direction": vs["direction"],
                            "ev_rmb": float(sc_v["expected_pnl_rmb"]),
                            "net_pnl_rmb": float(vs["net_pnl_rmb"]),
                        }
                    )
            for dk in ("LONG_T", "SHORT_T"):
                d_rows = [r for r in val_scored if r["direction"] == dk]
                th_by_dir[dk] = _select_causal_ev_threshold(d_rows if len(d_rows) >= 6 else val_scored)

        last_thresholds = dict(th_by_dir)
        m_outer = fit_tp_first_logistic_model(hist)
        if not m_outer:
            continue
        for s_test in samples[t0:t1]:
            sc_t = score_tp_first_probability(m_outer, s_test["x"], s_test["setup_type"], s_test["direction"])
            if not sc_t["available"]:
                continue
            dk = s_test["direction"]
            ev_v = float(sc_t["expected_pnl_rmb"] or 0.0)
            p_w = float(sc_t["p_win"]) / 100.0
            p_base = float(sc_t.get("base_win_rate_pct") or 50.0) / 100.0
            oos_records.append(
                {
                    "event_id": s_test.get("event_id", ""),
                    "trade_date": s_test["trade_date"],
                    "direction": dk,
                    "setup_type": s_test["setup_type"],
                    "outcome": _classify_trade_outcome(s_test),
                    "p_win": p_w,
                    "p_base": p_base,
                    "p_tp": float(sc_t.get("p_tp") or sc_t["p_win"]) / 100.0,
                    "p_sl": float(sc_t.get("p_sl") or 25.0) / 100.0,
                    "p_other": float(sc_t.get("p_other") or 25.0) / 100.0,
                    "prior_tp": float(sc_t.get("prior_tp_pct") or 35.0) / 100.0,
                    "prior_sl": float(sc_t.get("prior_sl_pct") or 25.0) / 100.0,
                    "prior_other": float(sc_t.get("prior_other_pct") or 40.0) / 100.0,
                    "ev_rmb": ev_v,
                    "chosen_th_rmb": th_by_dir.get(dk, 0.0),
                    "pass_nested_ev": ev_v >= th_by_dir.get(dk, 0.0),
                    "pass_ev0": ev_v >= 0.0,
                    "y_win": 1.0 if s_test["net_pnl_rmb"] > 0 else 0.0,
                    "net_pnl_rmb": float(s_test["net_pnl_rmb"]),
                }
            )

    if not oos_records:
        return {
            "experimental": True,
            "provenance": provenance,
            "oos_trades": 0,
            "oos_brier": None,
            "oos_brier_baseline": None,
            "brier_skill_pct": 0.0,
            "multiclass_brier": None,
            "multiclass_brier_prior": None,
            "multiclass_log_loss": None,
            "multiclass_log_loss_prior": None,
            "class_ece_pct": {},
            "calibration_bins": [],
            "ev_bins": [],
            "gate_p50_delta_rmb": 0.0,
            "gate_nested_ev_delta_rmb": 0.0,
            "gate_nested_ev_effective": False,
            "directional_oos": {},
            "chosen_ev_thresholds": last_thresholds,
            "scored_events": [],
            "model": final_model,
        }

    p_arr = np.asarray([r["p_win"] for r in oos_records], dtype=np.float64)
    pb_arr = np.asarray([r["p_base"] for r in oos_records], dtype=np.float64)
    ev_arr = np.asarray([r["ev_rmb"] for r in oos_records], dtype=np.float64)
    y_arr = np.asarray([r["y_win"] for r in oos_records], dtype=np.float64)
    pnl_arr = np.asarray([r["net_pnl_rmb"] for r in oos_records], dtype=np.float64)

    brier_model = float(np.mean((p_arr - y_arr) ** 2))
    brier_base = float(np.mean((pb_arr - y_arr) ** 2))
    brier_skill_pct = ((1.0 - brier_model / brier_base) * 100.0) if brier_base > 1e-6 else 0.0
    mc_stats = _compute_multiclass_metrics(oos_records)

    bins = []
    for label, lo, hi in [("P<50%", 0.0, 0.50), ("50~60%", 0.50, 0.60), ("P≥60%", 0.60, 1.01)]:
        m = (p_arr >= lo) & (p_arr < hi)
        if np.any(m):
            bins.append(
                {
                    "label": label,
                    "trades": int(np.sum(m)),
                    "avg_pred_pct": round(float(np.mean(p_arr[m]) * 100.0), 1),
                    "real_win_pct": round(float(np.mean(y_arr[m]) * 100.0), 1),
                    "real_avg_pnl_rmb": round(float(np.mean(pnl_arr[m])), 0),
                    "net_pnl_rmb": round(float(np.sum(pnl_arr[m])), 2),
                }
            )

    ev_bins = []
    for label, lo, hi in [("负期望 (EV<0)", -1e9, 0.0), ("微正期望 (0~300)", 0.0, 300.0), ("正期望 (EV≥300)", 300.0, 1e9)]:
        m = (ev_arr >= lo) & (ev_arr < hi)
        if np.any(m):
            ev_bins.append(
                {
                    "label": label,
                    "trades": int(np.sum(m)),
                    "avg_ev_rmb": round(float(np.mean(ev_arr[m])), 0),
                    "real_avg_pnl_rmb": round(float(np.mean(pnl_arr[m])), 0),
                    "real_win_pct": round(float(np.mean(y_arr[m]) * 100.0), 1),
                    "net_pnl_rmb": round(float(np.sum(pnl_arr[m])), 2),
                }
            )

    all_pnl = float(np.sum(pnl_arr))
    p50_mask = p_arr >= 0.50
    p50_pnl = float(np.sum(pnl_arr[p50_mask])) if np.any(p50_mask) else 0.0
    nested_mask = np.asarray([r["pass_nested_ev"] for r in oos_records], dtype=bool)
    nested_pnl = float(np.sum(pnl_arr[nested_mask])) if np.any(nested_mask) else 0.0
    ev0_mask = np.asarray([r["pass_ev0"] for r in oos_records], dtype=bool)
    ev0_pnl = float(np.sum(pnl_arr[ev0_mask])) if np.any(ev0_mask) else 0.0

    directional_oos: Dict[str, Any] = {}
    for dk in ("LONG_T", "SHORT_T"):
        sub_r = [r for r in oos_records if r["direction"] == dk]
        if not sub_r:
            directional_oos[dk] = {"trades": 0, "all_pnl_rmb": 0.0, "nested_ev_pnl_rmb": 0.0, "nested_ev_delta_rmb": 0.0}
            continue
        dp = np.asarray([r["p_win"] for r in sub_r], dtype=np.float64)
        dpb = np.asarray([r["p_base"] for r in sub_r], dtype=np.float64)
        dy = np.asarray([r["y_win"] for r in sub_r], dtype=np.float64)
        dpnl = np.asarray([r["net_pnl_rmb"] for r in sub_r], dtype=np.float64)
        dm = np.asarray([r["pass_nested_ev"] for r in sub_r], dtype=bool)
        db_mod = float(np.mean((dp - dy) ** 2))
        db_base = float(np.mean((dpb - dy) ** 2))
        d_mc = _compute_multiclass_metrics(sub_r)
        d_all = float(np.sum(dpnl))
        d_nest = float(np.sum(dpnl[dm])) if np.any(dm) else 0.0
        directional_oos[dk] = {
            "trades": len(sub_r),
            "win_pct": round(float(np.mean(dy) * 100.0), 1),
            "brier_model": round(db_mod, 4),
            "brier_baseline": round(db_base, 4),
            "brier_skill_pct": round(((1.0 - db_mod / db_base) * 100.0) if db_base > 1e-6 else 0.0, 2),
            "multiclass_brier": d_mc["multiclass_brier"],
            "multiclass_brier_prior": d_mc["multiclass_brier_prior"],
            "multiclass_log_loss": d_mc["multiclass_log_loss"],
            "multiclass_log_loss_prior": d_mc["multiclass_log_loss_prior"],
            "class_ece_pct": d_mc["class_ece_pct"],
            "all_pnl_rmb": round(d_all, 2),
            "nested_ev_trades": int(np.sum(dm)),
            "nested_ev_win_pct": round(float(np.mean(dy[dm]) * 100.0), 1) if np.any(dm) else 0.0,
            "nested_ev_pnl_rmb": round(d_nest, 2),
            "nested_ev_delta_rmb": round(d_nest - d_all, 2),
            "last_chosen_ev_min_rmb": round(float(last_thresholds.get(dk, 0.0)), 1),
        }

    if final_model is not None:
        final_model["chosen_ev_thresholds"] = last_thresholds
        final_model["oos_brier_skill_pct"] = round(brier_skill_pct, 2)
        final_model["status_note"] = f"实验性预测模型｜尚未击败常数基线｜Brier Skill {brier_skill_pct:+.2f}%"

    return {
        "experimental": True,
        "provenance": provenance,
        "status_note": f"实验性预测模型｜尚未击败常数基线｜Skill {brier_skill_pct:+.2f}%",
        "oos_trades": len(oos_records),
        "oos_brier": round(brier_model, 4),
        "oos_brier_baseline": round(brier_base, 4),
        "brier_skill_pct": round(brier_skill_pct, 2),
        **mc_stats,
        "oos_all_pnl_rmb": round(all_pnl, 2),
        "oos_all_ct_rmb_per_share": round(all_pnl / base_sh, 5),
        "gate_nested_ev_trades": int(np.sum(nested_mask)),
        "gate_nested_ev_win_pct": round(float(np.mean(y_arr[nested_mask]) * 100.0), 1) if np.any(nested_mask) else 0.0,
        "gate_nested_ev_pnl_rmb": round(nested_pnl, 2),
        "gate_nested_ev_ct_rmb_per_share": round(nested_pnl / base_sh, 5),
        "gate_nested_ev_delta_rmb": round(nested_pnl - all_pnl, 2),
        "gate_nested_ev_effective": bool((nested_pnl > all_pnl) and np.sum(nested_mask) >= max(10, len(oos_records) * 0.25)),
        "gate_ev0_trades": int(np.sum(ev0_mask)),
        "gate_ev0_win_pct": round(float(np.mean(y_arr[ev0_mask]) * 100.0), 1) if np.any(ev0_mask) else 0.0,
        "gate_ev0_pnl_rmb": round(ev0_pnl, 2),
        "gate_ev0_delta_rmb": round(ev0_pnl - all_pnl, 2),
        "gate_p50_trades": int(np.sum(p50_mask)),
        "gate_p50_win_pct": round(float(np.mean(y_arr[p50_mask]) * 100.0), 1) if np.any(p50_mask) else 0.0,
        "gate_p50_pnl_rmb": round(p50_pnl, 2),
        "gate_p50_delta_rmb": round(p50_pnl - all_pnl, 2),
        "calibration_bins": bins,
        "ev_bins": ev_bins,
        "directional_oos": directional_oos,
        "chosen_ev_thresholds": last_thresholds,
        "scored_events": oos_records[-120:],
        "model": final_model,
    }


def evaluate_oos_prob_calibration(
    ctx: IntradaySignalContext,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    start_idx: int,
    end_idx: int,
    min_train_trades: int = 35,
) -> Dict[str, Any]:
    """Build samples from `evaluate_signals_from_context` on `[start_idx:end_idx]` and run strict nested calibration."""
    sig = evaluate_signals_from_context(ctx, params, start_idx=start_idx, end_idx=end_idx, include_records=False)
    sim = simulate_t0_portfolio(sig, params, cost_cfg)
    samples: List[Dict[str, Any]] = []
    for tr in sim["trades"]:
        si = int(tr.get("signal_idx", -1))
        if si < 0:
            continue
        samples.append(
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
                "x": extract_signal_feature_vector(ctx, start_idx + si, tr["setup_type"]),
            }
        )
    return run_nested_calibration_on_samples(
        samples,
        base_shares=int(cost_cfg.base_shares),
        min_train_trades=min_train_trades,
        provenance="FIXED_PARAMS_SLICE",
    )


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
                "ct_rmb_per_share": float(sm_cur.get("ct_rmb_per_share", sm_cur.get("wool_per_share_rmb", 0.0))),
                "max_drawdown_pct": float(sm_cur.get("max_drawdown_pct", 0.0)),
                "delta_pnl_rmb": round(net_val - prev_pnl, 2) if lbl.startswith(("2.", "3.", "4.", "5.")) else round(net_val, 2),
            }
        )
        if lbl.startswith(("1.", "2.", "3.", "4.", "5.")):
            prev_pnl = net_val

    return rows


def compute_deflated_sharpe_ratio(
    daily_pnls: Sequence[float],
    n_trials: int = 1,
    trial_sharpes_daily: Optional[Sequence[float]] = None,
    annual_days: int = 252,
) -> Dict[str, Any]:
    """
    Compute Probabilistic Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) adjusting
    observed Sharpe for sample length, skewness, excess kurtosis, and number of trials `n_trials`.
    """
    arr = np.asarray(list(daily_pnls), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_len = len(arr)
    if t_len < 10 or float(np.std(arr, ddof=1)) <= 1e-12:
        return {
            "available": False,
            "n_days": int(t_len),
            "n_trials": max(1, int(n_trials)),
            "observed_sharpe_ann": 0.0,
            "sr_threshold_ann": 0.0,
            "dsr": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
        }

    mean_d = float(np.mean(arr))
    std_d = float(np.std(arr, ddof=1))
    sr_daily = mean_d / std_d
    sr_ann = sr_daily * math.sqrt(annual_days)

    centered = (arr - mean_d) / std_d
    skew = float(np.mean(centered ** 3))
    kurt = float(np.mean(centered ** 4))

    m_trials = max(1, int(n_trials))
    if m_trials <= 1:
        sr_star_daily = 0.0
    else:
        nd = NormalDist()
        euler_gamma = 0.5772156649015329
        p1 = min(1.0 - 1e-9, max(1e-9, 1.0 - 1.0 / m_trials))
        p2 = min(1.0 - 1e-9, max(1e-9, 1.0 - 1.0 / (m_trials * math.e)))
        z_max = (1.0 - euler_gamma) * nd.inv_cdf(p1) + euler_gamma * nd.inv_cdf(p2)
        if trial_sharpes_daily and len(trial_sharpes_daily) >= 2:
            sr_var = float(np.var(np.asarray(list(trial_sharpes_daily), dtype=np.float64), ddof=1))
            sr_std = max(1e-6, math.sqrt(max(0.0, sr_var)))
        else:
            # Conservative theoretical standard deviation across independent trials of length T
            sr_std = 1.0 / math.sqrt(max(2, t_len - 1))
        sr_star_daily = sr_std * z_max

    denom_var = max(1e-9, (1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)) / max(1, t_len - 1))
    sigma_sr = math.sqrt(denom_var)
    z_stat = (sr_daily - sr_star_daily) / sigma_sr
    dsr_val = NormalDist().cdf(z_stat)

    return {
        "available": True,
        "n_days": int(t_len),
        "n_trials": m_trials,
        "observed_sharpe_ann": round(sr_ann, 3),
        "sr_threshold_ann": round(sr_star_daily * math.sqrt(annual_days), 3),
        "dsr": round(float(dsr_val), 4),
        "dsr_pct": round(float(dsr_val) * 100.0, 2),
        "skewness": round(skew, 3),
        "kurtosis": round(kurt, 3),
    }


def compute_pbo_cscv(
    candidate_daily_matrix: np.ndarray,
    n_slices: int = 8,
) -> Dict[str, Any]:
    """
    Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO, Bailey et al. 2014).
    `candidate_daily_matrix` has shape `(n_candidates, n_days)`.
    """
    mat = np.asarray(candidate_daily_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < max(16, n_slices * 2):
        return {
            "available": False,
            "pbo": None,
            "pbo_pct": None,
            "n_candidates": int(mat.shape[0]) if mat.ndim == 2 else 0,
            "n_combinations": 0,
        }

    s_even = int(n_slices) - (int(n_slices) % 2)
    s_even = max(4, s_even)
    m_cands, n_days = mat.shape
    blk_len = n_days // s_even
    if blk_len < 2:
        return {"available": False, "pbo": None, "pbo_pct": None, "n_candidates": int(m_cands), "n_combinations": 0}

    trimmed = mat[:, : s_even * blk_len].reshape(m_cands, s_even, blk_len)
    # Precompute sufficient sums & sum-squares per block so CSCV combinations run in microseconds
    blk_sums = trimmed.sum(axis=2)  # (M, S)
    blk_sq = (trimmed ** 2).sum(axis=2)  # (M, S)
    half_s = s_even // 2
    half_days = half_s * blk_len
    tot_sums = blk_sums.sum(axis=1)
    tot_sq = blk_sq.sum(axis=1)

    def _sharpe_vec(s1: np.ndarray, s2: np.ndarray, n_d: int) -> np.ndarray:
        mu = s1 / n_d
        var = np.maximum(1e-12, (s2 / n_d) - mu ** 2)
        return mu / np.sqrt(var)

    logits: List[float] = []
    overfit_cnt = 0
    for is_idx in itertools.combinations(range(s_even), half_s):
        idx_arr = list(is_idx)
        is_s1 = blk_sums[:, idx_arr].sum(axis=1)
        is_s2 = blk_sq[:, idx_arr].sum(axis=1)
        oos_s1 = tot_sums - is_s1
        oos_s2 = tot_sq - is_s2

        sr_is = _sharpe_vec(is_s1, is_s2, half_days)
        sr_oos = _sharpe_vec(oos_s1, oos_s2, half_days)
        best_m = int(np.argmax(sr_is))
        # Relative OOS rank in (0, 1)
        oos_rank = float(np.sum(sr_oos <= sr_oos[best_m])) / float(m_cands + 1)
        oos_rank = min(1.0 - 1e-6, max(1e-6, oos_rank))
        logit_val = math.log(oos_rank / (1.0 - oos_rank))
        logits.append(logit_val)
        if logit_val < 0.0:
            overfit_cnt += 1

    n_comb = len(logits)
    pbo_val = overfit_cnt / max(1, n_comb)
    return {
        "available": True,
        "pbo": round(pbo_val, 4),
        "pbo_pct": round(pbo_val * 100.0, 2),
        "median_logit": round(float(np.median(logits)), 4),
        "n_candidates": int(m_cands),
        "n_slices": int(s_even),
        "n_combinations": int(n_comb),
    }


def build_exit_horizon_diagnostics(
    trades: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize exit types, pre-stop MFE, and intraday entry hour attribution (diagnostic only)."""
    by_exit: Dict[str, Dict[str, Any]] = {}
    by_hour: Dict[str, Dict[str, Any]] = {}
    for tr in trades:
        er = str(tr.get("exit_reason") or "UNKNOWN")
        pnl = float(tr.get("net_pnl_rmb") or 0.0)
        mfe = float(tr.get("mfe_pct") or 0.0)
        mae = float(tr.get("mae_pct") or 0.0)
        pre_sl = float(tr.get("pre_sl_mfe_pct") or 0.0)
        row = by_exit.setdefault(
            er,
            {"trades": 0, "wins": 0, "net_pnl_rmb": 0.0, "mfe_list": [], "mae_list": [], "pre_sl_mfe_list": []},
        )
        row["trades"] += 1
        if pnl > 0:
            row["wins"] += 1
        row["net_pnl_rmb"] += pnl
        row["mfe_list"].append(mfe)
        row["mae_list"].append(mae)
        if er == "HARD_STOP":
            row["pre_sl_mfe_list"].append(pre_sl)

        ets = str(tr.get("entry_ts") or "")
        hr = f"{ets[11:13]}:00" if len(ets) >= 13 else "UNK"
        hrow = by_hour.setdefault(hr, {"trades": 0, "wins": 0, "net_pnl_rmb": 0.0})
        hrow["trades"] += 1
        if pnl > 0:
            hrow["wins"] += 1
        hrow["net_pnl_rmb"] += pnl

    exit_out: Dict[str, Any] = {}
    for k, v in sorted(by_exit.items()):
        n_t = v["trades"]
        exit_out[k] = {
            "trades": n_t,
            "win_rate_pct": round((v["wins"] / n_t) * 100.0, 1) if n_t else 0.0,
            "net_pnl_rmb": round(v["net_pnl_rmb"], 2),
            "mfe_med_pct": round(float(np.median(v["mfe_list"])), 3) if v["mfe_list"] else 0.0,
            "mae_med_pct": round(float(np.median(v["mae_list"])), 3) if v["mae_list"] else 0.0,
            "pre_sl_mfe_med_pct": round(float(np.median(v["pre_sl_mfe_list"])), 3) if v["pre_sl_mfe_list"] else None,
        }
    hour_out = {
        k: {
            "trades": v["trades"],
            "win_rate_pct": round((v["wins"] / v["trades"]) * 100.0, 1) if v["trades"] else 0.0,
            "net_pnl_rmb": round(v["net_pnl_rmb"], 2),
        }
        for k, v in sorted(by_hour.items())
    }
    return {"by_exit_reason": exit_out, "by_entry_hour_diagnostic": hour_out}
