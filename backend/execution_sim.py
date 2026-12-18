"""Causal limit-order execution physics (chronological first-fill, strict limit cap, bar-volume participation).

Note: Because historical feeds lack tick-by-tick L2 order-book depth, queue fill probabilities and bar
volume participation constraints are explicitly tagged `MODEL_ESTIMATED_CONSERVATIVE_NO_L2` and must
never be interpreted as empirical exchange queue statistics.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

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


def _bar_volume_lot_cap(
    overshoot: float,
    high_p: float,
    low_p: float,
    bar_vol_hands: float,
    tick_size: float,
    max_part_rate: float,
    rem_shares: int,
) -> int:
    """Estimate maximum 100-share lots fillable from bar volume touching the limit level."""
    if bar_vol_hands <= 0.0:
        return int(rem_shares)
    bar_shares = bar_vol_hands * 100.0
    bar_range = max(tick_size, float(high_p) - float(low_p))
    depth_frac = float(np.clip(overshoot / bar_range, 0.05, 1.0))
    avail_sh = int(round(max_part_rate * depth_frac * bar_shares))
    return quantize_board_lot(min(avail_sh, int(bar_shares)), rem_shares)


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
    vol_hands_arr: Optional[np.ndarray] = None,
    vol_ratio_arr: Optional[np.ndarray] = None,
    atr_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Strictly chronological delayed limit-order simulation over `[start_bar .. min(max_bar, start_bar + entry_ttl_bars - 1)]`:
      - True limit semantics: BUY fill_price <= submitted_limit_px; SELL fill_price >= submitted_limit_px.
      - Strictly chronological first fill: single latent queue rank `u_queue` checked sequentially per bar;
        stops scanning future bars as soon as full lot fills (zero lookahead to later bars).
      - Volume-constrained partial fills: per-bar fill capped by bar volume participation; any unfilled
        remainder (>= 100 sh) stays resting at `submitted_limit_px` through remaining TTL bars.
      - Unfilled expiry incurs `delay_cost_rmb = 0.0` and reports theoretical drift under `unfilled_delay_opp_rmb`.
    """
    tick = max(1e-4, float(cost_cfg.tick_size))
    delay_amt = float(cost_cfg.submit_delay_ticks) * tick
    ttl = max(1, int(cost_cfg.entry_ttl_bars))
    max_vol_part = float(getattr(cost_cfg, "max_vol_participation_rate", 0.15) or 0.15)
    min_r = float(cost_cfg.partial_fill_min_ratio)

    open_0 = float(open_arr[start_bar])
    submitted_limit_px = round((open_0 + delay_amt) if t_dir == 1 else max(tick, open_0 - delay_amt), 4)
    u_queue = _det_uniform(int(cost_cfg.exec_seed), event_id, "entry_queue")

    rem_ordered = int(lot_shares)
    slices: List[Tuple[int, int, float]] = []
    max_prob_seen = 0.0
    queue_cleared = False
    last_try = min(max_bar, start_bar + ttl - 1)

    for b in range(start_bar, last_try + 1):
        bo = float(open_arr[b])
        bh = float(high_arr[b])
        bl = float(low_arr[b])
        overshoot = (submitted_limit_px - bl) if t_dir == 1 else (bh - submitted_limit_px)
        if overshoot < 0.0:
            continue

        bar_atr = max(tick, float(atr_arr[b])) if (atr_arr is not None and b < len(atr_arr)) else max(tick, float(atr_val))
        bar_vr = float(vol_ratio_arr[b]) if (vol_ratio_arr is not None and b < len(vol_ratio_arr)) else float(vr_val)
        bar_vh = float(vol_hands_arr[b]) if (vol_hands_arr is not None and b < len(vol_hands_arr)) else 0.0

        p_b = estimate_queue_fill_prob(
            overshoot=overshoot,
            atr=bar_atr,
            vol_ratio=bar_vr,
            tick_size=tick,
            base_fill=float(cost_cfg.queue_base_fill),
            overshoot_scale=float(cost_cfg.queue_overshoot_scale),
            is_tp_limit=False,
        )
        max_prob_seen = max(max_prob_seen, p_b)

        # Latent queue rank check happens chronologically on bar `b` (never peeks at later bars first)
        if not queue_cleared:
            if u_queue > p_b:
                continue
            queue_cleared = True

        raw_ratio = 1.0 if p_b >= 0.78 else float(np.clip(min_r + (1.0 - min_r) * (p_b / 0.78), min_r, 1.0))
        queue_sh = quantize_board_lot(int(round(rem_ordered * raw_ratio)), rem_ordered)
        vol_cap_sh = _bar_volume_lot_cap(overshoot, bh, bl, bar_vh, tick, max_vol_part, rem_ordered)
        exec_sh_b = min(queue_sh, vol_cap_sh)
        if exec_sh_b < 100:
            continue

        # Strict exchange limit protection: NEVER execute worse than submitted_limit_px
        if t_dir == 1:
            px_b = submitted_limit_px if b == start_bar else max(tick, min(bo, submitted_limit_px))
            px_b = min(px_b, submitted_limit_px)
        else:
            px_b = submitted_limit_px if b == start_bar else max(bo, submitted_limit_px)
            px_b = max(px_b, submitted_limit_px)

        slices.append((b, int(exec_sh_b), round(px_b, 4)))
        rem_ordered -= int(exec_sh_b)
        if rem_ordered < 100:
            break

    if not slices:
        return {
            "filled": False,
            "exec_status": "UNFILLED_EXPIRED",
            "fill_bar": start_bar if max_prob_seen <= 0.0 else last_try,
            "filled_shares": 0,
            "ordered_shares": int(lot_shares),
            "fill_ratio": 0.0,
            "fill_prob_est": round(max_prob_seen, 3),
            "submitted_limit_px": submitted_limit_px,
            "fill_price": submitted_limit_px,
            "delay_cost_rmb": 0.0,
            "unfilled_delay_opp_rmb": round(delay_amt * lot_shares, 2),
            "adverse_selection_rmb": 0.0,
            "slices": [],
        }

    total_sh = sum(s[1] for s in slices)
    vwap_px = sum(s[1] * s[2] for s in slices) / max(1, total_sh)
    realized_delay = sum(
        (max(0.0, spx - open_0) if t_dir == 1 else max(0.0, open_0 - spx)) * ssh
        for _, ssh, spx in slices
    )
    status = "FILLED" if total_sh == int(lot_shares) else "PARTIAL_FILL"
    return {
        "filled": True,
        "exec_status": status,
        "fill_bar": int(slices[0][0]),
        "filled_shares": int(total_sh),
        "ordered_shares": int(lot_shares),
        "fill_ratio": round(total_sh / max(1, lot_shares), 3),
        "fill_prob_est": round(max_prob_seen, 3),
        "submitted_limit_px": submitted_limit_px,
        "fill_price": round(vwap_px, 4),
        "delay_cost_rmb": round(realized_delay, 2),
        "unfilled_delay_opp_rmb": 0.0,
        "adverse_selection_rmb": 0.0,
        "slices": slices,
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
    bar_vol_hands: float = 0.0,
) -> Dict[str, Any]:
    """
    Evaluate whether resting TP limit fills fully, partially, or misses queue on touched bar `bar_idx`:
      - True TP limit semantics: SELL TP limit (>= entry_tp), BUY TP limit (<= entry_tp).
      - Volume-constrained partial fills capped by `max_vol_participation_rate * bar_vol_hands`.
    """
    tick = max(1e-4, float(cost_cfg.tick_size))
    overshoot = (high_p - entry_tp) if t_dir == 1 else (entry_tp - low_p)
    if overshoot < 0.0:
        return {"fill_shares": 0, "fill_prob_est": 0.0, "exit_price": entry_tp, "grazed_miss": True}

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
    queue_sh = quantize_board_lot(int(round(remaining_shares * ratio)), remaining_shares)
    max_vol_part = float(getattr(cost_cfg, "max_vol_participation_rate", 0.15) or 0.15)
    vol_cap_sh = _bar_volume_lot_cap(overshoot, high_p, low_p, bar_vol_hands, tick, max_vol_part, remaining_shares)
    fill_sh = min(queue_sh, vol_cap_sh)
    if fill_sh <= 0:
        return {"fill_shares": 0, "fill_prob_est": round(p_tp_fill, 3), "exit_price": entry_tp, "grazed_miss": True}

    # Strict TP limit protection: LONG SELL never < entry_tp; SHORT BUY never > entry_tp
    px = max(open_p, entry_tp) if t_dir == 1 else max(tick, min(open_p, entry_tp))
    return {"fill_shares": int(fill_sh), "fill_prob_est": round(p_tp_fill, 3), "exit_price": round(px, 4), "grazed_miss": False}


def estimate_live_setup_fill_prob(
    vol_ratio: float,
    atr: float,
    cost_cfg: AccountCostConfig,
) -> Dict[str, Any]:
    """Provide conservative model-estimated entry & round-trip Fill Probability + sensitivity bounds for live UI."""
    tick = float(cost_cfg.tick_size)
    p_strict = estimate_queue_fill_prob(0.5 * tick, atr, vol_ratio, tick, float(cost_cfg.queue_base_fill) * 0.85, float(cost_cfg.queue_overshoot_scale), False)
    p_base = estimate_queue_fill_prob(1.5 * tick, atr, vol_ratio, tick, float(cost_cfg.queue_base_fill), float(cost_cfg.queue_overshoot_scale), False)
    p_opt = estimate_queue_fill_prob(max(2.5 * tick, 0.35 * atr), atr, vol_ratio, tick, min(0.85, float(cost_cfg.queue_base_fill) * 1.15), float(cost_cfg.queue_overshoot_scale), False)
    return {
        "provenance": FILL_MODEL_PROVENANCE,
        "p_fill_pct": round(p_base * 100.0, 1),
        "p_fill_base_pct": round(p_base * 100.0, 1),
        "p_fill_range_pct": [round(p_strict * 100.0, 1), round(p_opt * 100.0, 1)],
    }
