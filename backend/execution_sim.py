"""Conservative limit-order execution physics (delay, queue prob, partial fill, adverse selection, re-peg, timeout).

Note: Because historical feeds lack tick-by-tick L2 order-book depth, queue fill probabilities are
explicitly tagged `MODEL_ESTIMATED_CONSERVATIVE_NO_L2` and paired with sensitivity bands.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict

import numpy as np

from backend.config import AccountCostConfig

FILL_MODEL_PROVENANCE = "MODEL_ESTIMATED_CONSERVATIVE_NO_L2"


def _det_uniform(seed: int, event_key: str, salt: str) -> float:
    """Deterministic pseudo-random U(0, 1) keyed strictly by (seed, event_key, salt) — zero global state leak."""
    raw = f"{seed}:{event_key}:{salt}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    return val / float(1 << 64)


def quantize_board_lot(shares: int, max_shares: int) -> int:
    """Round shares down to valid A-share 100-share board lot (0 if < 100)."""
    s = min(int(shares), int(max_shares))
    if s < 100:
        return 0
    return (s // 100) * 100


def estimate_queue_fill_prob(
    overshoot: float,
    atr: float,
    vol_ratio: float,
    tick_size: float,
    base_fill: float,
    overshoot_scale: float,
    is_tp_limit: bool = False,
) -> float:
    """
    Conservative model-estimated limit fill probability without L2 depth:
      - Exact graze (overshoot < 1 tick): discounted fill probability (~25%-40%).
      - Deeper penetration vs ATR + active volume ratio: scales monotonically up to 0.92.
    """
    tick = max(1e-4, float(tick_size))
    if overshoot < 0.0:
        return 0.0
    vr_factor = float(np.clip(vol_ratio, 0.55, 1.75))
    if overshoot < tick * 0.99:
        graze_disc = 0.50 if is_tp_limit else 0.58
        return float(np.clip(base_fill * graze_disc * (0.85 + 0.15 * vr_factor), 0.15, 0.65))

    ref_band = max(tick, 0.35 * max(tick, float(atr)))
    depth_norm = float(np.clip(overshoot / ref_band, 0.0, 2.0))
    prob = base_fill + overshoot_scale * (depth_norm * 0.5) * (0.80 + 0.25 * vr_factor)
    return float(np.clip(prob, 0.20, 0.92))


def simulate_limit_entry(
    t_dir: int,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    atr_val: float,
    vr_val: float,
    start_bar: int,
    max_bar: int,
    lot_shares: int,
    cost_cfg: AccountCostConfig,
    event_id: str,
) -> Dict[str, Any]:
    """
    Simulate delayed limit submission over `[start_bar .. min(max_bar, start_bar + entry_ttl_bars - 1)]`:
      - Models signal-to-submit drift (`submit_delay_ticks`)
      - Models passive limit fill across TTL bars (`queue_base_fill` + overshoot vs ATR)
      - Computes partial fill shares (`>=100` lot) or timeout cancel (`UNFILLED_EXPIRED`)
      - Adds adverse selection penalty (`adverse_selection_ticks`) when bar closes weakly against passive fill
    """
    tick = float(cost_cfg.tick_size)
    slip = float(cost_cfg.slippage_ticks) * tick
    delay_amt = float(cost_cfg.submit_delay_ticks) * tick
    adv_ticks = float(cost_cfg.adverse_selection_ticks) * tick
    ttl = max(1, int(cost_cfg.entry_ttl_bars))

    open_0 = float(open_arr[start_bar])
    # Arrival limit price anchored near signal-next open after reaction delay
    limit_px = (open_0 + delay_amt) if t_dir == 1 else max(tick, open_0 - delay_amt)

    best_prob = 0.0
    fill_bar = start_bar
    adverse_drag = 0.0
    delay_cost_per_sh = delay_amt

    last_try = min(max_bar, start_bar + ttl - 1)
    for b in range(start_bar, last_try + 1):
        bh = float(high_arr[b])
        bl = float(low_arr[b])
        bc = float(close_arr[b])
        overshoot = (limit_px - bl) if t_dir == 1 else (bh - limit_px)
        p_b = estimate_queue_fill_prob(
            overshoot=overshoot,
            atr=atr_val,
            vol_ratio=vr_val,
            tick_size=tick,
            base_fill=float(cost_cfg.queue_base_fill),
            overshoot_scale=float(cost_cfg.queue_overshoot_scale),
            is_tp_limit=False,
        )
        if p_b > best_prob:
            best_prob = p_b
            fill_bar = b
            # Adverse selection: limit order gets hit harder when bar closes adversely beyond limit
            adverse_move = (limit_px - bc) > 0 if t_dir == 1 else (bc - limit_px) > 0
            adverse_drag = adv_ticks if (adverse_move and overshoot >= tick) else (0.25 * adv_ticks)
            if overshoot >= max(tick, 0.4 * atr_val) and b > start_bar:
                # Filled conservatively at limit + adverse selection + base slip cushion
                break

    if best_prob <= 0.0:
        return {
            "filled": False,
            "exec_status": "UNFILLED_EXPIRED",
            "fill_bar": start_bar,
            "filled_shares": 0,
            "ordered_shares": lot_shares,
            "fill_ratio": 0.0,
            "fill_prob_est": 0.0,
            "fill_price": limit_px,
            "delay_cost_rmb": round(delay_cost_per_sh * lot_shares, 2),
            "adverse_selection_rmb": 0.0,
        }

    u = _det_uniform(int(cost_cfg.exec_seed), event_id, "entry_queue")
    if u > best_prob:
        return {
            "filled": False,
            "exec_status": "UNFILLED_EXPIRED",
            "fill_bar": last_try,
            "filled_shares": 0,
            "ordered_shares": lot_shares,
            "fill_ratio": 0.0,
            "fill_prob_est": round(best_prob, 3),
            "fill_price": round(limit_px, 4),
            "delay_cost_rmb": round(delay_cost_per_sh * lot_shares, 2),
            "adverse_selection_rmb": 0.0,
        }

    # Quantized partial fill when queue fill prob is moderate, full fill when overshoot clears depth
    min_r = float(cost_cfg.partial_fill_min_ratio)
    raw_ratio = 1.0 if best_prob >= 0.78 else float(np.clip(min_r + (1.0 - min_r) * (best_prob / 0.78), min_r, 1.0))
    filled_sh = quantize_board_lot(int(round(lot_shares * raw_ratio)), lot_shares)
    if filled_sh <= 0:
        return {
            "filled": False,
            "exec_status": "UNFILLED_EXPIRED",
            "fill_bar": last_try,
            "filled_shares": 0,
            "ordered_shares": lot_shares,
            "fill_ratio": 0.0,
            "fill_prob_est": round(best_prob, 3),
            "fill_price": round(limit_px, 4),
            "delay_cost_rmb": round(delay_cost_per_sh * lot_shares, 2),
            "adverse_selection_rmb": 0.0,
        }

    status = "FILLED" if filled_sh == lot_shares else "PARTIAL_FILL"
    # Conservative arrival/slippage/adverse execution price
    eff_px = (
        (limit_px + 0.5 * slip + adverse_drag)
        if t_dir == 1
        else max(tick, limit_px - 0.5 * slip - adverse_drag)
    )
    return {
        "filled": True,
        "exec_status": status,
        "fill_bar": fill_bar,
        "filled_shares": int(filled_sh),
        "ordered_shares": int(lot_shares),
        "fill_ratio": round(filled_sh / max(1, lot_shares), 3),
        "fill_prob_est": round(best_prob, 3),
        "fill_price": round(eff_px, 4),
        "delay_cost_rmb": round(delay_cost_per_sh * filled_sh, 2),
        "adverse_selection_rmb": round(adverse_drag * filled_sh, 2),
    }


def evaluate_tp_limit_slice(
    t_dir: int,
    entry_tp: float,
    high_p: float,
    low_p: float,
    open_p: float,
    atr_val: float,
    vr_val: float,
    remaining_shares: int,
    cost_cfg: AccountCostConfig,
    event_id: str,
    bar_idx: int,
) -> Dict[str, Any]:
    """
    Evaluate whether resting TP limit fills fully, partially, or misses queue on touched bar `bar_idx`.
    Unfilled remainder triggers cancel & re-peg timeout tracking in caller.
    """
    tick = float(cost_cfg.tick_size)
    slip = float(cost_cfg.slippage_ticks) * tick
    overshoot = (high_p - entry_tp) if t_dir == 1 else (entry_tp - low_p)
    p_tp_fill = estimate_queue_fill_prob(
        overshoot=overshoot,
        atr=atr_val,
        vol_ratio=vr_val,
        tick_size=tick,
        base_fill=float(cost_cfg.queue_base_fill),
        overshoot_scale=float(cost_cfg.queue_overshoot_scale),
        is_tp_limit=True,
    )
    u = _det_uniform(int(cost_cfg.exec_seed), event_id, f"tp_{bar_idx}")
    if u > p_tp_fill:
        return {"fill_shares": 0, "fill_prob_est": round(p_tp_fill, 3), "exit_price": entry_tp, "grazed_miss": True}

    min_r = float(cost_cfg.partial_fill_min_ratio)
    ratio = 1.0 if p_tp_fill >= 0.72 else float(np.clip(min_r + (1.0 - min_r) * (p_tp_fill / 0.72), min_r, 1.0))
    fill_sh = quantize_board_lot(int(round(remaining_shares * ratio)), remaining_shares)
    if fill_sh <= 0:
        fill_sh = 100 if remaining_shares >= 100 and u <= p_tp_fill * 0.5 else 0
    if fill_sh == 0:
        return {"fill_shares": 0, "fill_prob_est": round(p_tp_fill, 3), "exit_price": entry_tp, "grazed_miss": True}

    raw_fill = max(open_p, entry_tp) if t_dir == 1 else min(open_p, entry_tp)
    px = max(tick, raw_fill - 0.5 * slip) if t_dir == 1 else (raw_fill + 0.5 * slip)
    return {"fill_shares": int(fill_sh), "fill_prob_est": round(p_tp_fill, 3), "exit_price": round(px, 4), "grazed_miss": False}


def estimate_live_setup_fill_prob(
    vol_ratio: float,
    atr: float,
    cost_cfg: AccountCostConfig,
) -> Dict[str, Any]:
    """Provide conservative model-estimated entry & round-trip Fill Probability + sensitivity bounds for live UI."""
    tick = float(cost_cfg.tick_size)
    # Assume typical 1-tick favorable entry pull vs strict exact graze for sensitivity range
    p_strict = estimate_queue_fill_prob(0.5 * tick, atr, vol_ratio, tick, float(cost_cfg.queue_base_fill) * 0.85, float(cost_cfg.queue_overshoot_scale), False)
    p_base = estimate_queue_fill_prob(1.5 * tick, atr, vol_ratio, tick, float(cost_cfg.queue_base_fill), float(cost_cfg.queue_overshoot_scale), False)
    p_opt = estimate_queue_fill_prob(max(2.5 * tick, 0.35 * atr), atr, vol_ratio, tick, min(0.85, float(cost_cfg.queue_base_fill) * 1.15), float(cost_cfg.queue_overshoot_scale), False)
    return {
        "provenance": FILL_MODEL_PROVENANCE,
        "p_fill_pct": round(p_base * 100.0, 1),
        "p_fill_range_pct": [round(p_strict * 100.0, 1), round(p_opt * 100.0, 1)],
    }
