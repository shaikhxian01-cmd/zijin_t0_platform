"""Causal limit-order execution physics (chronological first-fill, strict limit cap, bar-volume participation).

Note: Because historical feeds lack tick-by-tick L2 order-book depth, queue fill probabilities and bar
volume participation constraints are explicitly tagged `MODEL_ESTIMATED_CONSERVATIVE_NO_L2` and must
never be interpreted as empirical exchange queue statistics.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import AccountCostConfig

FILL_MODEL_PROVENANCE = "MODEL_ESTIMATED_CONSERVATIVE_NO_L2"


def quantize_order_price(
    price: float,
    side: str,
    tick_size: float = 0.01,
    mode: str = "limit",
) -> float:
    """
    Snap an A-share equity price strictly onto a valid tick grid (`price / tick_size == int`).

    - `mode="limit"` (resting/submitted limit orders & TP/SL limits):
        BUY rounds DOWN (`floor`) so cost/limit ceiling is never exceeded;
        SELL rounds UP (`ceil`) so revenue/profit floor is never undercut.
    - `mode="adverse_fill"` (simulated market/stop/gap fills with conservative slippage):
        BUY rounds UP (`ceil`) and SELL rounds DOWN (`floor`).
    """
    tick = max(1e-4, float(tick_size))
    dec = max(2, int(round(-math.log10(tick))) if tick < 1.0 else 2)
    s_norm = str(side).upper()
    if s_norm not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported side for tick quantization: {side!r}")
    steps = float(price) / tick
    eps = 1e-7
    use_floor = (mode == "limit" and s_norm == "BUY") or (mode != "limit" and s_norm == "SELL")
    q_steps = math.floor(steps + eps) if use_floor else math.ceil(steps - eps)
    q_steps = max(1, int(q_steps))
    return round(q_steps * tick, dec)


def is_valid_tick_price(price: float, tick_size: float = 0.01, tol: float = 1e-6) -> bool:
    """Return True iff `price >= tick_size` and lies on an integer multiple of `tick_size`."""
    if price is None or not math.isfinite(float(price)):
        return False
    tick = max(1e-4, float(tick_size))
    if float(price) < tick - tol:
        return False
    steps = float(price) / tick
    return abs(steps - round(steps)) <= tol


def _compute_slices_vwap(slices: List[Any]) -> Tuple[int, int, Optional[float]]:
    """Return `(total_filled_shares, positive_slice_count, weighted_avg_price)` from `fill_slices`."""
    tot_sh = 0
    weighted_px = 0.0
    slice_cnt = 0
    for sl in slices:
        if not isinstance(sl, (list, tuple)) or len(sl) < 3 or sl[1] is None or sl[2] is None:
            continue
        sh = int(sl[1])
        px = float(sl[2])
        if sh > 0:
            tot_sh += sh
            weighted_px += sh * px
            slice_cnt += 1
    if tot_sh <= 0:
        return 0, 0, None
    return tot_sh, slice_cnt, (weighted_px / tot_sh)


def audit_tick_compliance(res_payload: Dict[str, Any], tick_size: float = 0.01) -> Dict[str, Any]:
    """
    Separate exchange-submitted order/fill slice tick compliance from multi-slice accounting VWAP cost:
      - `non_tick_order_slice_prices_count`: strictly checks `submitted_limit_px`, individual `fill_slices[*][2]`,
        realistic trade `exit_price` (when present), and live `action_ladder` / `execution_card` tick fields. Must equal `0`.
      - `accounting_vwap_rows_checked` / `accounting_vwap_non_tick_rows`: computes weighted-average `VWAP` directly
        from `fill_slices` across filled events (falling back to multi-slice trade `entry_price` when ledger
        slices are absent), distinguishing multi-slice 4-decimal accounting cost from illegal order ticks.
      - Also reports CB-active VWAP metrics (`lifecycle_status != 'PAUSED_SHADOW'`) and explicit `uncovered_fields`.
    """
    if not isinstance(res_payload, dict):
        raise TypeError(f"audit_tick_compliance() expects a dict payload, got {type(res_payload).__name__}")

    checked = 0
    bad_order_slice = 0
    submitted_limit_px_checked = 0
    fill_slice_prices_checked = 0
    trade_entry_prices_checked = 0
    realistic_exit_prices_checked = 0
    ledger_filled_without_exit = 0

    vwap_rows_checked = 0
    vwap_multi_slice_rows = 0
    vwap_non_tick_rows = 0
    cb_active_vwap_rows_checked = 0
    cb_active_multi_slice_rows = 0
    cb_active_vwap_non_tick_rows = 0
    checked_vwap_event_ids = set()

    def _check_tick(px: Any) -> bool:
        nonlocal checked, bad_order_slice
        checked += 1
        ok = is_valid_tick_price(px, tick_size)
        if not ok:
            bad_order_slice += 1
        return ok

    ledger = res_payload.get("realistic_event_ledger")
    if ledger is None:
        ledger = res_payload.get("event_ledger") or []

    for ev in ledger:
        if not isinstance(ev, dict):
            continue
        s_px = ev.get("submitted_limit_px")
        if s_px is not None:
            submitted_limit_px_checked += 1
            _check_tick(s_px)

        slices = ev.get("fill_slices") or []
        for sl in slices:
            if isinstance(sl, (list, tuple)) and len(sl) >= 3 and sl[2] is not None:
                fill_slice_prices_checked += 1
                _check_tick(sl[2])

        tot_sh, pos_slices, vwap_px = _compute_slices_vwap(slices)
        if tot_sh > 0 and vwap_px is not None:
            is_multi = pos_slices > 1
            is_non_tick_vwap = is_multi and (not is_valid_tick_price(vwap_px, tick_size))
            vwap_rows_checked += 1
            if is_multi:
                vwap_multi_slice_rows += 1
            if is_non_tick_vwap:
                vwap_non_tick_rows += 1

            if str(ev.get("lifecycle_status") or "") != "PAUSED_SHADOW":
                cb_active_vwap_rows_checked += 1
                if is_multi:
                    cb_active_multi_slice_rows += 1
                if is_non_tick_vwap:
                    cb_active_vwap_non_tick_rows += 1

            if ev.get("event_id"):
                checked_vwap_event_ids.add(str(ev["event_id"]))

            xp_ev = ev.get("exit_price")
            if xp_ev is not None:
                realistic_exit_prices_checked += 1
                _check_tick(xp_ev)
            else:
                ledger_filled_without_exit += 1

    had_ledger_vwap = vwap_rows_checked > 0
    real_trades = (
        res_payload.get("realistic_trades")
        or (res_payload.get("realistic_oos_summary") or {}).get("recent_trades")
        or res_payload.get("trades")
        or []
    )
    for tr in real_trades:
        if not isinstance(tr, dict):
            continue
        xp = tr.get("exit_price")
        if xp is not None:
            realistic_exit_prices_checked += 1
            _check_tick(xp)
        ep = tr.get("entry_price")
        if ep is None:
            continue
        slices_cnt = int(tr.get("fill_slices_cnt") or 1)
        ep_ok = is_valid_tick_price(ep, tick_size)
        if slices_cnt == 1:
            trade_entry_prices_checked += 1
            _check_tick(ep)
        ev_id = str(tr.get("event_id") or "")
        already_covered = had_ledger_vwap and ((not ev_id) or (ev_id in checked_vwap_event_ids))
        if not already_covered:
            vwap_rows_checked += 1
            if slices_cnt > 1:
                vwap_multi_slice_rows += 1
                if not ep_ok:
                    vwap_non_tick_rows += 1

    theo_recent_checked = 0
    theo_recent_non_tick = 0
    for tr_th in res_payload.get("oos_recent_trades") or []:
        if not isinstance(tr_th, dict):
            continue
        for k in ("submitted_limit_px", "entry_price", "exit_price"):
            v = tr_th.get(k)
            if v is not None:
                theo_recent_checked += 1
                if not is_valid_tick_price(v, tick_size):
                    theo_recent_non_tick += 1

    live_ladder_checked = 0
    live_card_checked = 0
    live_unlabeled_be = 0

    ladder = res_payload.get("action_ladder")
    if isinstance(ladder, dict):
        for grp_name in ("long_t", "short_t"):
            for tier in ladder.get(grp_name) or []:
                if not isinstance(tier, dict):
                    continue
                for k in ("entry_price", "tp_price", "sl_price", "breakeven_tick_price"):
                    if tier.get(k) is not None:
                        live_ladder_checked += 1
                        _check_tick(tier[k])
                if tier.get("breakeven_price") is not None and tier.get("breakeven_is_theoretical_ref") is not True:
                    live_unlabeled_be += 1

    exec_card = res_payload.get("execution_card")
    if isinstance(exec_card, dict):
        for k in (
            "long_t_breakeven_tick_price",
            "short_t_breakeven_tick_price",
            "suggested_tp_price",
            "long_t_stop_price",
            "short_t_stop_price",
        ):
            if exec_card.get(k) is not None:
                live_card_checked += 1
                _check_tick(exec_card[k])
        if (
            exec_card.get("long_t_breakeven_price") is not None
            or exec_card.get("short_t_breakeven_price") is not None
        ) and exec_card.get("breakeven_is_theoretical_ref") is not True:
            live_unlabeled_be += 1

    if live_unlabeled_be > 0:
        bad_order_slice += live_unlabeled_be

    uncovered_fields: List[str] = []
    if vwap_rows_checked > 0 and realistic_exit_prices_checked == 0 and ledger_filled_without_exit > 0:
        uncovered_fields.append(
            "realistic_event_ledger[*].exit_price (not persisted in WF JSON archives; covered when raw simulator realistic_trades/trades are audited)"
        )
    if not isinstance(ladder, dict):
        uncovered_fields.append("action_ladder (only present in /api/live/snapshot payloads)")
    if not isinstance(exec_card, dict):
        uncovered_fields.append("execution_card (only present in /api/live/snapshot payloads)")

    return {
        "tick_size": float(tick_size),
        "checked_order_and_slice_prices": int(checked),
        "non_tick_order_slice_prices_count": int(bad_order_slice),
        "accounting_vwap_rows_checked": int(vwap_rows_checked),
        "accounting_vwap_multi_slice_rows": int(vwap_multi_slice_rows),
        "accounting_vwap_non_tick_rows": int(vwap_non_tick_rows),
        "cb_active_vwap_rows_checked": int(cb_active_vwap_rows_checked),
        "cb_active_multi_slice_rows": int(cb_active_multi_slice_rows),
        "cb_active_vwap_non_tick_rows": int(cb_active_vwap_non_tick_rows),
        "coverage_breakdown": {
            "submitted_limit_px_checked": int(submitted_limit_px_checked),
            "fill_slice_prices_checked": int(fill_slice_prices_checked),
            "realistic_trade_entry_prices_checked": int(trade_entry_prices_checked),
            "realistic_trade_exit_prices_checked": int(realistic_exit_prices_checked),
            "theoretical_oos_recent_prices_checked": int(theo_recent_checked),
            "theoretical_oos_recent_non_tick_count": int(theo_recent_non_tick),
            "live_ladder_prices_checked": int(live_ladder_checked),
            "live_card_prices_checked": int(live_card_checked),
            "live_unlabeled_theoretical_breakeven_count": int(live_unlabeled_be),
            "ledger_filled_events_without_exit_price": int(ledger_filled_without_exit),
        },
        "uncovered_fields": uncovered_fields,
    }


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
    bar_vol_hands: Optional[float],
    tick_size: float,
    max_part_rate: float,
    rem_shares: int,
) -> int:
    """
    Estimate maximum 100-share lots fillable from bar volume touching the limit level.
    Zero, negative, None, or non-finite bar volumes strictly return 0 (never fabricate liquidity).
    """
    if bar_vol_hands is None:
        return 0
    try:
        vh = float(bar_vol_hands)
    except (TypeError, ValueError):
        return 0
    if (not math.isfinite(vh)) or vh <= 0.0:
        return 0
    bar_shares = vh * 100.0
    bar_range = max(tick_size, float(high_p) - float(low_p))
    depth_frac = float(np.clip(overshoot / bar_range, 0.05, 1.0))
    avail_sh = int(round(max_part_rate * depth_frac * bar_shares))
    return quantize_board_lot(min(avail_sh, int(bar_shares)), rem_shares)


def estimate_submit_fill_forecast(
    vol_ratio: float,
    atr: float,
    cost_cfg: AccountCostConfig,
) -> float:
    """
    Causal submit-time fill probability forecast computed strictly from signal-bar features
    (never reads future TTL bars `[start_bar .. last_try]`).
    """
    tick = max(1e-4, float(cost_cfg.tick_size))
    delay_t = max(0.0, float(cost_cfg.submit_delay_ticks))
    ttl = max(1, int(cost_cfg.entry_ttl_bars))
    eff_pen = max(0.25 * tick, (1.5 - 0.5 * delay_t) * tick)
    p_single = estimate_queue_fill_prob(
        overshoot=eff_pen,
        atr=atr,
        vol_ratio=vol_ratio,
        tick_size=tick,
        base_fill=float(cost_cfg.queue_base_fill),
        overshoot_scale=float(cost_cfg.queue_overshoot_scale),
        is_tp_limit=False,
    )
    p_multi = p_single + 0.35 * (1.0 - p_single) * (1.0 - (0.65 ** max(0, ttl - 1)))
    return float(np.clip(p_multi, 0.15, 0.92))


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
      - Valid A-share tick quantization: all submitted limit prices and execution fills lie on `tick_size` grid.
      - Arrival drift separation: fractional `submit_delay_ticks` models market arrival price drift without
        fabricating illegal half-tick order prices.
      - Zero/NaN/None bar volume strictly blocks execution (`0` fillable shares, tracked as `volume_unavailable`).
      - Separates causal `p_fill_forecast_at_submit` from ex-post `expost_path_fill_score`.
    """
    tick = max(1e-4, float(cost_cfg.tick_size))
    side = "BUY" if t_dir == 1 else "SELL"
    delay_ticks = max(0.0, float(cost_cfg.submit_delay_ticks))
    arrival_drift = delay_ticks * tick
    ttl = max(1, int(cost_cfg.entry_ttl_bars))
    max_vol_part = float(getattr(cost_cfg, "max_vol_participation_rate", 0.15) or 0.15)
    min_r = float(cost_cfg.partial_fill_min_ratio)

    # Strictly causal submit-time forecast before reading any future bar in [start_bar .. last_try]
    p_forecast = estimate_submit_fill_forecast(vr_val, atr_val, cost_cfg)

    open_0 = float(open_arr[start_bar])
    arrival_px = (open_0 + arrival_drift) if t_dir == 1 else max(tick, open_0 - arrival_drift)
    submitted_limit_px = quantize_order_price(arrival_px, side=side, tick_size=tick, mode="limit")
    uncomp_drift = max(
        0.0,
        (arrival_px - submitted_limit_px) if t_dir == 1 else (submitted_limit_px - arrival_px),
    )
    u_queue = _det_uniform(int(cost_cfg.exec_seed), event_id, "entry_queue")

    rem_ordered = int(lot_shares)
    slices: List[Tuple[int, int, float]] = []
    expost_max_prob = 0.0
    queue_cleared = False
    touched_bars = 0
    volume_unavailable_bars = 0
    last_try = min(max_bar, start_bar + ttl - 1)

    for b in range(start_bar, last_try + 1):
        bo = float(open_arr[b])
        bh = float(high_arr[b])
        bl = float(low_arr[b])
        raw_overshoot = (submitted_limit_px - bl) if t_dir == 1 else (bh - submitted_limit_px)
        eff_overshoot = (raw_overshoot - uncomp_drift) if b == start_bar else raw_overshoot
        if eff_overshoot < 0.0:
            continue
        touched_bars += 1

        raw_vh = vol_hands_arr[b] if (vol_hands_arr is not None and b < len(vol_hands_arr)) else None
        if raw_vh is None or (not math.isfinite(float(raw_vh))) or float(raw_vh) <= 0.0:
            volume_unavailable_bars += 1
            continue
        bar_vh = float(raw_vh)

        bar_atr = max(tick, float(atr_arr[b])) if (atr_arr is not None and b < len(atr_arr)) else max(tick, float(atr_val))
        bar_vr = float(vol_ratio_arr[b]) if (vol_ratio_arr is not None and b < len(vol_ratio_arr)) else float(vr_val)

        p_b = estimate_queue_fill_prob(
            overshoot=eff_overshoot,
            atr=bar_atr,
            vol_ratio=bar_vr,
            tick_size=tick,
            base_fill=float(cost_cfg.queue_base_fill),
            overshoot_scale=float(cost_cfg.queue_overshoot_scale),
            is_tp_limit=False,
        )
        expost_max_prob = max(expost_max_prob, p_b)

        # Latent queue rank check happens chronologically on bar `b` (never peeks at later bars first)
        if not queue_cleared:
            if u_queue > p_b:
                continue
            queue_cleared = True

        raw_ratio = 1.0 if p_b >= 0.78 else float(np.clip(min_r + (1.0 - min_r) * (p_b / 0.78), min_r, 1.0))
        queue_sh = quantize_board_lot(int(round(rem_ordered * raw_ratio)), rem_ordered)
        vol_cap_sh = _bar_volume_lot_cap(eff_overshoot, bh, bl, bar_vh, tick, max_vol_part, rem_ordered)
        exec_sh_b = min(queue_sh, vol_cap_sh)
        if exec_sh_b < 100:
            continue

        # Strict exchange limit protection + valid A-share tick price on EVERY fill slice
        if b == start_bar:
            px_b = submitted_limit_px
        elif t_dir == 1:
            bo_q = quantize_order_price(bo, "BUY", tick_size=tick, mode="adverse_fill")
            px_b = min(submitted_limit_px, max(tick, bo_q))
        else:
            bo_q = quantize_order_price(bo, "SELL", tick_size=tick, mode="adverse_fill")
            px_b = max(submitted_limit_px, max(tick, bo_q))

        slices.append((b, int(exec_sh_b), px_b))
        rem_ordered -= int(exec_sh_b)
        if rem_ordered < 100:
            break

    if not slices:
        if touched_bars == 0:
            miss_reason = "PRICE_NOT_TOUCHED"
        elif volume_unavailable_bars == touched_bars:
            miss_reason = "VOLUME_UNAVAILABLE"
        else:
            miss_reason = "QUEUE_OR_PARTICIPATION_MISS"
        return {
            "filled": False,
            "exec_status": "UNFILLED_EXPIRED",
            "fill_miss_reason": miss_reason,
            "volume_unavailable_bars": int(volume_unavailable_bars),
            "fill_bar": start_bar if expost_max_prob <= 0.0 else last_try,
            "filled_shares": 0,
            "ordered_shares": int(lot_shares),
            "fill_ratio": 0.0,
            "p_fill_forecast_at_submit": round(p_forecast, 3),
            "expost_path_fill_score": round(expost_max_prob, 3),
            "fill_prob_est": round(p_forecast, 3),
            "submitted_limit_px": submitted_limit_px,
            "fill_price": submitted_limit_px,
            "delay_cost_rmb": 0.0,
            "unfilled_delay_opp_rmb": round(arrival_drift * lot_shares, 2),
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
        "fill_miss_reason": "",
        "volume_unavailable_bars": int(volume_unavailable_bars),
        "fill_bar": int(slices[0][0]),
        "filled_shares": int(total_sh),
        "ordered_shares": int(lot_shares),
        "fill_ratio": round(total_sh / max(1, lot_shares), 3),
        "p_fill_forecast_at_submit": round(p_forecast, 3),
        "expost_path_fill_score": round(expost_max_prob, 3),
        "fill_prob_est": round(p_forecast, 3),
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
    bar_vol_hands: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """
    Evaluate whether resting TP limit fills fully, partially, or misses queue on touched bar `bar_idx`:
      - Valid A-share tick quantization & strict TP protection: LONG SELL >= entry_tp_q; SHORT BUY <= entry_tp_q.
      - Zero/NaN/None bar volume strictly blocks execution (`fill_shares = 0`, `miss_reason='VOLUME_UNAVAILABLE'`).
    """
    tick = max(1e-4, float(cost_cfg.tick_size))
    tp_side = "SELL" if t_dir == 1 else "BUY"
    entry_tp_q = quantize_order_price(entry_tp, tp_side, tick_size=tick, mode="limit")
    overshoot = (high_p - entry_tp_q) if t_dir == 1 else (entry_tp_q - low_p)
    if overshoot < 0.0:
        return {"fill_shares": 0, "expost_path_fill_score": 0.0, "fill_prob_est": 0.0, "exit_price": entry_tp_q, "grazed_miss": True, "miss_reason": "PRICE_NOT_TOUCHED"}

    if bar_vol_hands is None or (not math.isfinite(float(bar_vol_hands))) or float(bar_vol_hands) <= 0.0:
        return {"fill_shares": 0, "expost_path_fill_score": 0.0, "fill_prob_est": 0.0, "exit_price": entry_tp_q, "grazed_miss": True, "miss_reason": "VOLUME_UNAVAILABLE"}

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
        return {"fill_shares": 0, "expost_path_fill_score": round(p_tp_fill, 3), "fill_prob_est": round(p_tp_fill, 3), "exit_price": entry_tp_q, "grazed_miss": True, "miss_reason": "QUEUE_MISS"}

    min_r = float(cost_cfg.partial_fill_min_ratio)
    ratio = 1.0 if p_tp_fill >= 0.72 else float(np.clip(min_r + (1.0 - min_r) * (p_tp_fill / 0.72), min_r, 1.0))
    queue_sh = quantize_board_lot(int(round(remaining_shares * ratio)), remaining_shares)
    max_vol_part = float(getattr(cost_cfg, "max_vol_participation_rate", 0.15) or 0.15)
    vol_cap_sh = _bar_volume_lot_cap(overshoot, high_p, low_p, bar_vol_hands, tick, max_vol_part, remaining_shares)
    fill_sh = min(queue_sh, vol_cap_sh)
    if fill_sh <= 0:
        return {"fill_shares": 0, "expost_path_fill_score": round(p_tp_fill, 3), "fill_prob_est": round(p_tp_fill, 3), "exit_price": entry_tp_q, "grazed_miss": True, "miss_reason": "VOL_CAP_MISS"}

    # Strict TP limit protection + valid A-share tick fill price
    open_q = quantize_order_price(open_p, tp_side, tick_size=tick, mode="adverse_fill")
    px = max(open_q, entry_tp_q) if t_dir == 1 else max(tick, min(open_q, entry_tp_q))
    return {"fill_shares": int(fill_sh), "expost_path_fill_score": round(p_tp_fill, 3), "fill_prob_est": round(p_tp_fill, 3), "exit_price": px, "grazed_miss": False, "miss_reason": ""}


def estimate_live_setup_fill_prob(
    vol_ratio: float,
    atr: float,
    cost_cfg: AccountCostConfig,
) -> Dict[str, Any]:
    """Provide strictly causal submit-time model-estimated Fill Probability + sensitivity bounds for live UI."""
    tick = float(cost_cfg.tick_size)
    p_strict = estimate_queue_fill_prob(0.5 * tick, atr, vol_ratio, tick, float(cost_cfg.queue_base_fill) * 0.85, float(cost_cfg.queue_overshoot_scale), False)
    p_base = estimate_submit_fill_forecast(vol_ratio, atr, cost_cfg)
    p_opt = estimate_queue_fill_prob(max(2.5 * tick, 0.35 * atr), atr, vol_ratio, tick, min(0.85, float(cost_cfg.queue_base_fill) * 1.15), float(cost_cfg.queue_overshoot_scale), False)
    return {
        "provenance": FILL_MODEL_PROVENANCE,
        "p_fill_pct": round(p_base * 100.0, 1),
        "p_fill_forecast_at_submit_pct": round(p_base * 100.0, 1),
        "p_fill_base_pct": round(p_base * 100.0, 1),
        "p_fill_range_pct": [round(min(p_strict, p_base) * 100.0, 1), round(max(p_opt, p_base) * 100.0, 1)],
    }
