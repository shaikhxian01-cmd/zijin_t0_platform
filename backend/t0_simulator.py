"""Exact A-share intraday T+0 closed-loop execution simulator (with ample base holding)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import AccountCostConfig, T0StrategyParams
from backend.execution_sim import (
    FILL_MODEL_PROVENANCE,
    evaluate_tp_limit_slice,
    quantize_order_price,
    simulate_limit_entry,
)
from backend.signal_engine import ComputedSignalFrame


@dataclass
class T0Trade:
    """Single closed intraday T+0 round-trip trade."""

    trade_date: str
    direction: str  # 'LONG_T' | 'SHORT_T'
    setup_type: str  # 'EXHAUST_L' | 'GAPFADE_S' | 'SURGE_S' | 'MR_L' | 'MR_S'
    shares: int
    entry_ts: str
    entry_price: float
    exit_ts: str
    exit_price: float
    exit_reason: str  # 'TAKE_PROFIT' | 'OPPOSITE_SIG' | 'HARD_STOP' | 'TIME_STOP' | 'EOD_FLATTEN'
    hold_bars: int
    gross_pnl_rmb: float
    fee_rmb: float
    net_pnl_rmb: float
    net_pnl_pct: float
    entry_z: float
    entry_vr: float
    regime_score: float
    pre_regime: str = "RANGE"
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    tp_first: bool = False
    tp_touched: bool = False
    same_bar_conflict: bool = False
    tp_grazed_missed: int = 0
    pre_sl_mfe_pct: float = 0.0
    tp_post_drawdown_pct: float = 0.0
    tp_post_upside_pct: float = 0.0
    is_shadow: bool = False
    signal_idx: int = -1
    event_id: str = ""
    fold: int = 0
    ordered_shares: int = 0
    exec_status: str = "FILLED_THEORY"
    fill_prob_est: float = 1.0
    p_fill_forecast_at_submit: float = 1.0
    expost_path_fill_score: float = 1.0
    fill_ratio: float = 1.0
    delay_cost_rmb: float = 0.0
    adverse_selection_rmb: float = 0.0
    repeg_triggered: bool = False
    cb_trip_reason: str = ""
    entry_bar_intrabar_ambiguity: bool = False
    unfilled_delay_opp_rmb: float = 0.0
    markout_1b_rmb: float = 0.0
    markout_3b_rmb: float = 0.0
    markout_6b_rmb: float = 0.0
    markout_1b_valid_shares: int = 0
    markout_1b_censored_shares: int = 0
    markout_3b_valid_shares: int = 0
    markout_3b_censored_shares: int = 0
    markout_6b_valid_shares: int = 0
    markout_6b_censored_shares: int = 0
    submitted_limit_px: float = 0.0
    fill_slices_cnt: int = 1
    cancel_replace_cnt: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calc_leg_fee_rmb(notional: float, is_sell: bool, cfg: AccountCostConfig) -> float:
    """Exact single-leg A-share transaction fee in CNY."""
    if notional <= 0 or str(getattr(cfg, "fees_mode", "ZERO_COMM_STATUTORY_TAX")) == "IGNORE_ALL":
        return 0.0
    comm = max(cfg.min_commission_rmb, notional * cfg.commission_bps / 10000.0)
    transfer = notional * cfg.transfer_fee_bps / 10000.0
    stamp = (notional * cfg.stamp_duty_bps / 10000.0) if is_sell else 0.0
    return comm + transfer + stamp


def _compute_tp_sl_levels(
    t_dir: int,
    avg_cost_px: float,
    sig_tp_pct: float,
    sig_sl_pct: float,
    anchor_px: float,
    atr_val: float,
    rt_rate: float,
    params: T0StrategyParams,
    tick_size: float,
) -> Tuple[float, float]:
    """Compute A-share tick-quantized (entry_stop, entry_tp) from current position weighted-average cost."""
    tick = max(1e-4, float(tick_size))
    exit_side = "SELL" if t_dir == 1 else "BUY"
    if t_dir == 1:
        raw_sl = (
            avg_cost_px * (1.0 - sig_sl_pct / 100.0)
            if sig_sl_pct > 0.0
            else max(tick, avg_cost_px - params.stop_atr_mult * atr_val)
        )
        if sig_tp_pct > 0.0:
            raw_tp = avg_cost_px * (1.0 + sig_tp_pct / 100.0)
        else:
            cand_tp = avg_cost_px + params.tp_reversion_ratio * max(0.0, anchor_px - avg_cost_px)
            raw_tp = max(avg_cost_px * (1.0 + 1.2 * rt_rate), cand_tp)
    else:
        raw_sl = (
            avg_cost_px * (1.0 + sig_sl_pct / 100.0)
            if sig_sl_pct > 0.0
            else (avg_cost_px + params.stop_atr_mult * atr_val)
        )
        if sig_tp_pct > 0.0:
            raw_tp = avg_cost_px * (1.0 - sig_tp_pct / 100.0)
        else:
            cand_tp = avg_cost_px - params.tp_reversion_ratio * max(0.0, avg_cost_px - anchor_px)
            raw_tp = min(avg_cost_px * (1.0 - 1.2 * rt_rate), cand_tp)
    stop_q = quantize_order_price(raw_sl, side=exit_side, tick_size=tick, mode="limit")
    tp_q = quantize_order_price(raw_tp, side=exit_side, tick_size=tick, mode="limit")
    return stop_q, tp_q


def _compute_slice_markouts(
    realized_slices: List[Tuple[int, int, float]],
    close_arr: np.ndarray,
    t_dir: int,
    end_i: int,
) -> Dict[str, Any]:
    """
    Compute realized +1 / +3 / +6 bar markouts strictly per individual fill slice `(fill_bar, shares, fill_px)`
    without clamping past intraday close boundary `end_i` (explicitly tracks EOD-censored shares).
    """
    m1_rmb = 0.0
    m3_rmb = 0.0
    m6_rmb = 0.0
    m1_valid_sh = 0
    m1_cens_sh = 0
    m3_valid_sh = 0
    m3_cens_sh = 0
    m6_valid_sh = 0
    m6_cens_sh = 0
    for b_s, sh_s, px_s in realized_slices:
        if (b_s + 1) < end_i:
            m1_rmb += ((float(close_arr[b_s + 1]) - px_s) * t_dir) * sh_s
            m1_valid_sh += sh_s
        else:
            m1_cens_sh += sh_s
        if (b_s + 3) < end_i:
            m3_rmb += ((float(close_arr[b_s + 3]) - px_s) * t_dir) * sh_s
            m3_valid_sh += sh_s
        else:
            m3_cens_sh += sh_s
        if (b_s + 6) < end_i:
            m6_rmb += ((float(close_arr[b_s + 6]) - px_s) * t_dir) * sh_s
            m6_valid_sh += sh_s
        else:
            m6_cens_sh += sh_s
    return {
        "markout_1b_rmb": round(m1_rmb, 2),
        "markout_3b_rmb": round(m3_rmb, 2),
        "markout_6b_rmb": round(m6_rmb, 2),
        "markout_1b_valid_shares": int(m1_valid_sh),
        "markout_1b_censored_shares": int(m1_cens_sh),
        "markout_3b_valid_shares": int(m3_valid_sh),
        "markout_3b_censored_shares": int(m3_cens_sh),
        "markout_6b_valid_shares": int(m6_valid_sh),
        "markout_6b_censored_shares": int(m6_cens_sh),
    }


def _counterfactual_deterministic_pnl(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    sig_bar_idx: int,
    start_i: int,
    end_i: int,
    t_dir: int,
    lot_shares: int,
    entry_tp_pct: float,
    entry_sl_pct: float,
    entry_max_hold: int,
) -> float:
    """Compute counterfactual theoretical PnL of an unfilled or CB-blocked signal for opportunity cost tracking."""
    tick = max(1e-4, float(cost_cfg.tick_size))
    slip = float(cost_cfg.slippage_ticks) * tick
    e_idx = sig_bar_idx + 1
    if e_idx >= end_i:
        return 0.0
    o_e = float(sig.open[e_idx])
    atr_i = max(0.01, float(sig.atr[sig_bar_idx]))
    rt_i = float(sig.rt_cost_rate[sig_bar_idx])
    entry_side = "BUY" if t_dir == 1 else "SELL"
    exit_side = "SELL" if t_dir == 1 else "BUY"
    ep = quantize_order_price((o_e + slip) if t_dir == 1 else max(tick, o_e - slip), side=entry_side, tick_size=tick, mode="adverse_fill")
    efee = calc_leg_fee_rmb(lot_shares * ep, is_sell=(t_dir == -1), cfg=cost_cfg)
    est_sl, est_tp = _compute_tp_sl_levels(
        t_dir, ep, entry_tp_pct, entry_sl_pct, float(sig.anchor[sig_bar_idx]), atr_i, rt_i, params, tick
    )

    xp = quantize_order_price(float(sig.close[end_i - 1]), side=exit_side, tick_size=tick, mode="adverse_fill")
    for j in range(e_idx, end_i):
        hh = sig.hhmm[j]
        oi, hi, lo, ci = float(sig.open[j]), float(sig.high[j]), float(sig.low[j]), float(sig.close[j])
        if hh >= params.flatten_hhmm or j == end_i - 1:
            xp = quantize_order_price(max(tick, ci - slip) if t_dir == 1 else (ci + slip), side=exit_side, tick_size=tick, mode="adverse_fill")
            break
        if t_dir == 1 and lo <= est_sl:
            xp = quantize_order_price(max(tick, min(oi, est_sl) - slip), side=exit_side, tick_size=tick, mode="adverse_fill")
            break
        if t_dir == -1 and hi >= est_sl:
            xp = quantize_order_price(max(oi, est_sl) + slip, side=exit_side, tick_size=tick, mode="adverse_fill")
            break
        if j > e_idx and t_dir == 1 and hi >= est_tp:
            xp = quantize_order_price(max(tick, max(oi, est_tp) - slip), side=exit_side, tick_size=tick, mode="adverse_fill")
            break
        if j > e_idx and t_dir == -1 and lo <= est_tp:
            xp = quantize_order_price(max(tick, min(oi, est_tp) + slip), side=exit_side, tick_size=tick, mode="adverse_fill")
            break
        if (j - e_idx) >= entry_max_hold:
            xp = quantize_order_price(max(tick, ci - slip) if t_dir == 1 else (ci + slip), side=exit_side, tick_size=tick, mode="adverse_fill")
            break
    xfee = calc_leg_fee_rmb(lot_shares * xp, is_sell=(t_dir == 1), cfg=cost_cfg)
    gross = (xp - ep) * lot_shares if t_dir == 1 else (ep - xp) * lot_shares
    return round(gross - (efee + xfee), 2)


def simulate_t0_portfolio(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    apply_circuit_breaker: bool = False,
    risk_reference_capital: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Simulate intraday T+0 execution with strict A-share rules:
      - Zero overnight holds: forced flatten at/after `flatten_hhmm` or last bar of each day.
      - Zero same-bar lookahead: bar[i] close signal fills at bar[i+1] open +/- slippage (or realistic queue).
      - Supports both `exec_mode='deterministic'` (theoretical 100% fill baseline) and
        `exec_mode='realistic'` (submission delay, conservative queue prob, partial fill, adverse selection,
        cancel/re-peg, timeout cancel & opportunity cost).
      - Traces every attempted signal via unique `event_id` in `event_ledger`.
      - Enforces independent LONG_T / SHORT_T circuit breakers with hysteresis shadow recovery & opportunity cost.
    """
    n = len(sig.ts)
    if n == 0:
        return {
            "trades": [],
            "shadow_trades": [],
            "event_ledger": [],
            "daily_curve": [],
            "lifecycle": {},
            "summary": _empty_summary(sig),
        }

    is_realistic = str(getattr(cost_cfg, "exec_mode", "deterministic")) == "realistic"
    tick = max(1e-4, float(cost_cfg.tick_size))
    slip = float(cost_cfg.slippage_ticks) * tick
    limit_tol = max(0.0, float(getattr(cost_cfg, "limit_miss_tol", 0.0) or 0.0))
    repeg_pen = float(getattr(cost_cfg, "repeg_penalty_ticks", 1.0) or 0.0) * tick
    repeg_ttl = max(1, int(getattr(cost_cfg, "tp_repeg_timeout_bars", 2) or 2))
    lot_shares = max(100, (int(cost_cfg.t_shares_per_trade) // 100) * 100)
    base_shares_cfg = max(lot_shares, int(cost_cfg.base_shares))
    base_shares_init = max(lot_shares, (base_shares_cfg // 100) * 100)

    trades: List[T0Trade] = []
    shadow_trades: List[T0Trade] = []
    event_ledger: List[Dict[str, Any]] = []
    daily_records: List[Dict[str, Any]] = []

    day_spans: List[tuple[int, int, str]] = []
    s_idx = 0
    for i in range(1, n):
        if sig.trade_date[i] != sig.trade_date[s_idx]:
            day_spans.append((s_idx, i, sig.trade_date[s_idx]))
            s_idx = i
    day_spans.append((s_idx, n, sig.trade_date[s_idx]))

    cum_pnl_rmb = 0.0
    avg_ref_price = float(np.mean(sig.close))
    sleeve_cap = max(1.0, lot_shares * avg_ref_price)
    base_cap = max(1.0, base_shares_cfg * avg_ref_price)
    # Strictly causal risk capital reference for circuit breaker thresholds (never leaks future slice mean)
    cb_ref_cap = (
        max(1.0, float(risk_reference_capital))
        if (risk_reference_capital is not None and float(risk_reference_capital) > 0.0)
        else max(1.0, base_shares_cfg * max(0.01, float(sig.open[0])))
    )
    max_cash_used_rmb = 0.0
    min_sellable_base = base_shares_init

    # Independent LONG_T / SHORT_T lifecycle circuit-breaker state with anti-chatter hysteresis
    use_cb = bool(apply_circuit_breaker and getattr(params, "circuit_breaker_enabled", False))
    min_shadow_req = max(1, int(getattr(params, "circuit_min_shadow_trades", 3) or 3))
    recovery_wins_req = max(1, int(getattr(params, "circuit_recovery_shadow_wins", 2) or 2))
    req_pos_shadow_pnl = bool(getattr(params, "circuit_recovery_require_pos_pnl", True))
    dir_cb: Dict[int, Dict[str, Any]] = {
        1: {
            "status": "ACTIVE",
            "trip_reason": "",
            "consec_losses": 0,
            "cum_pnl": 0.0,
            "peak_pnl": 0.0,
            "shadow_since_trip": [],
            "trips": 0,
            "consec_trips": 0,
            "dd_trips": 0,
            "recoveries": 0,
            "shadow_pnl_rmb": 0.0,
            "max_consec": int(getattr(params, "long_circuit_max_consec_losses", 3) or 0),
            "max_dd_rmb": cb_ref_cap * (float(getattr(params, "long_circuit_max_dd_pct", 4.0) or 0.0) / 100.0),
        },
        -1: {
            "status": "ACTIVE",
            "trip_reason": "",
            "consec_losses": 0,
            "cum_pnl": 0.0,
            "peak_pnl": 0.0,
            "shadow_since_trip": [],
            "trips": 0,
            "consec_trips": 0,
            "dd_trips": 0,
            "recoveries": 0,
            "shadow_pnl_rmb": 0.0,
            "max_consec": int(getattr(params, "short_circuit_max_consec_losses", 4) or 0),
            "max_dd_rmb": cb_ref_cap * (float(getattr(params, "short_circuit_max_dd_pct", 4.0) or 0.0) / 100.0),
        },
    }

    for start_i, end_i, d in day_spans:
        sellable_base = base_shares_init
        day_pnl_rmb = 0.0
        day_trades = 0
        day_wins = 0
        used_long_structural = False
        used_short_structural = False

        flatten_i = end_i - 1
        for k in range(start_i, end_i):
            if sig.hhmm[k] >= params.flatten_hhmm:
                flatten_i = k
                break

        t_dir = 0
        is_shadow_leg = False
        entry_setup = ""
        entry_idx = -1
        entry_price = 0.0
        entry_fee = 0.0
        entry_stop = 0.0
        entry_tp = 0.0
        entry_max_hold = int(params.max_hold_bars)
        dynamic_anchor_tp = False
        entry_z = 0.0
        entry_vr = 1.0
        entry_reg = 0.0
        entry_pre_reg = "RANGE"
        entry_sig_idx = -1
        entry_event_id = ""
        entry_fold = 0
        entry_ordered_sh = lot_shares
        entry_filled_sh = lot_shares
        rem_shares = 0
        closed_gross_rmb = 0.0
        closed_fee_rmb = 0.0
        entry_exec_status = "FILLED_THEORY"
        entry_fill_prob = 1.0
        entry_expost_score = 1.0
        entry_fill_ratio = 1.0
        entry_delay_cost = 0.0
        entry_adverse_cost = 0.0
        entry_cb_reason = ""
        entry_theo_pnl = 0.0
        entry_open_0 = 0.0
        entry_submitted_limit = 0.0
        entry_slices_exec = 1
        entry_vol_unavail_bars = 0
        tp_sl_cancel_replace_cnt = 0
        entry_sig_tp_pct = 0.0
        entry_sig_sl_pct = 0.0
        entry_atr_i = 0.01
        entry_rt_rate = 0.0
        pending_fill_slices: List[Tuple[int, int, float]] = []
        realized_entry_slices: List[Tuple[int, int, float]] = []
        entry_bar_ambig_flag = False
        repeg_wait_bars = 0
        repeg_flag = False
        trade_hi = 0.0
        trade_lo = 0.0
        pre_bar_hi = 0.0
        pre_bar_lo = 0.0
        tp_touched_flag = False
        tp_grazed_cnt = 0
        last_close_idx = -999

        for i in range(start_i, end_i):
            is_last_bar = i == (end_i - 1)
            hhmm = sig.hhmm[i]
            o_i = float(sig.open[i])
            h_i = float(sig.high[i])
            l_i = float(sig.low[i])
            c_i = float(sig.close[i])

            # 1) Exit check for active T+0 leg (only once i >= delayed/scheduled entry_idx)
            if t_dir != 0 and i >= entry_idx:
                if pending_fill_slices and pending_fill_slices[0][0] == i:
                    _, s_sh, s_px = pending_fill_slices.pop(0)
                    if t_dir == -1 and not is_shadow_leg:
                        add_sh = min(int(s_sh), max(0, (sellable_base // 100) * 100))
                        sellable_base -= add_sh
                        min_sellable_base = min(min_sellable_base, sellable_base)
                    else:
                        add_sh = int(s_sh)
                    if add_sh >= 100:
                        new_tot = entry_filled_sh + add_sh
                        entry_price = (entry_price * entry_filled_sh + s_px * add_sh) / new_tot
                        entry_filled_sh = new_tot
                        rem_shares += add_sh
                        realized_entry_slices.append((i, int(add_sh), float(s_px)))
                        entry_fill_ratio = round(entry_filled_sh / max(1, entry_ordered_sh), 3)
                        entry_exec_status = "FILLED" if entry_filled_sh >= entry_ordered_sh else "PARTIAL_FILL"
                        entry_fee += calc_leg_fee_rmb(add_sh * s_px, is_sell=(t_dir == -1), cfg=cost_cfg)
                        if t_dir == 1 and not is_shadow_leg:
                            max_cash_used_rmb = max(max_cash_used_rmb, entry_filled_sh * entry_price)
                        d_slice = (max(0.0, s_px - entry_open_0) if t_dir == 1 else max(0.0, entry_open_0 - s_px)) * add_sh
                        entry_delay_cost = round(entry_delay_cost + d_slice, 2)
                        entry_slices_exec += 1
                        # Option A uniform weighted-average position model: cancel & re-peg TP/SL on updated avg cost
                        entry_stop, entry_tp = _compute_tp_sl_levels(
                            t_dir,
                            entry_price,
                            entry_sig_tp_pct,
                            entry_sig_sl_pct,
                            float(sig.anchor[i]),
                            entry_atr_i,
                            entry_rt_rate,
                            params,
                            tick,
                        )
                        tp_sl_cancel_replace_cnt += 1

                if i == entry_idx:
                    trade_hi = h_i
                    trade_lo = l_i
                    pre_bar_hi = h_i
                    pre_bar_lo = l_i
                else:
                    pre_bar_hi = trade_hi
                    pre_bar_lo = trade_lo
                    trade_hi = max(trade_hi, h_i)
                    trade_lo = min(trade_lo, l_i)
                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                if dynamic_anchor_tp:
                    rt_rate = float(sig.rt_cost_rate[i])
                    if t_dir == 1:
                        min_tp = quantize_order_price(entry_price * (1.0 + 1.15 * rt_rate), "SELL", tick, mode="limit")
                        dyn_tp = quantize_order_price(
                            entry_price + params.tp_reversion_ratio * max(0.0, float(sig.anchor[i]) - entry_price),
                            "SELL",
                            tick,
                            mode="limit",
                        )
                        entry_tp = max(min_tp, min(entry_tp, dyn_tp)) if dyn_tp >= min_tp else entry_tp
                    else:
                        max_tp = quantize_order_price(entry_price * (1.0 - 1.15 * rt_rate), "BUY", tick, mode="limit")
                        dyn_tp = quantize_order_price(
                            entry_price - params.tp_reversion_ratio * max(0.0, entry_price - float(sig.anchor[i])),
                            "BUY",
                            tick,
                            mode="limit",
                        )
                        entry_tp = min(max_tp, max(entry_tp, dyn_tp)) if dyn_tp <= max_tp else entry_tp

                entry_bar_tp_hit = (i == entry_idx) and (
                    (t_dir == 1 and h_i >= entry_tp) or (t_dir == -1 and l_i <= entry_tp)
                )
                tp_touched_bar = (i > entry_idx) and (
                    (t_dir == 1 and h_i >= entry_tp) or (t_dir == -1 and l_i <= entry_tp)
                )
                if tp_touched_bar:
                    tp_touched_flag = True
                sl_touched_bar = (t_dir == 1 and l_i <= entry_stop) or (t_dir == -1 and h_i >= entry_stop)
                if entry_bar_tp_hit and sl_touched_bar:
                    entry_bar_ambig_flag = True
                bar_conflict = bool(tp_touched_bar and sl_touched_bar)

                tp_fill_hit = (i > entry_idx) and (
                    (t_dir == 1 and h_i >= (entry_tp + limit_tol))
                    or (t_dir == -1 and l_i <= (entry_tp - limit_tol))
                )
                if tp_touched_bar and not tp_fill_hit and not sl_touched_bar and limit_tol > 0:
                    tp_grazed_cnt += 1

                exit_side = "SELL" if t_dir == 1 else "BUY"
                if hhmm >= params.flatten_hhmm or is_last_bar:
                    exit_price = quantize_order_price(max(tick, c_i - slip) if t_dir == 1 else (c_i + slip), exit_side, tick, mode="adverse_fill")
                    exit_reason = "EOD_FLATTEN"
                elif t_dir == 1 and l_i <= entry_stop:
                    raw_fill = min(o_i, entry_stop)
                    exit_price = quantize_order_price(max(tick, raw_fill - slip), "SELL", tick, mode="adverse_fill")
                    exit_reason = "HARD_STOP"
                elif t_dir == -1 and h_i >= entry_stop:
                    raw_fill = max(o_i, entry_stop)
                    exit_price = quantize_order_price(raw_fill + slip, "BUY", tick, mode="adverse_fill")
                    exit_reason = "HARD_STOP"
                elif tp_fill_hit:
                    if is_realistic:
                        vr_cur = float(sig.vol_ratio[i]) if len(sig.vol_ratio) > i else entry_vr
                        atr_cur = max(0.01, float(sig.atr[i])) if len(sig.atr) > i else 0.1
                        tp_slice = evaluate_tp_limit_slice(
                            t_dir, entry_tp, h_i, l_i, o_i, atr_cur, vr_cur, rem_shares, cost_cfg, entry_event_id, i,
                            bar_vol_hands=float(sig.volume_hands[i]) if len(sig.volume_hands) > i else 0.0,
                        )
                        part_sh = int(tp_slice["fill_shares"])
                        if part_sh >= rem_shares:
                            exit_price = float(tp_slice["exit_price"])
                            exit_reason = "TAKE_PROFIT"
                        elif part_sh > 0:
                            part_px = float(tp_slice["exit_price"])
                            part_fee = calc_leg_fee_rmb(part_sh * part_px, is_sell=(t_dir == 1), cfg=cost_cfg)
                            part_gross = ((part_px - entry_price) if t_dir == 1 else (entry_price - part_px)) * part_sh
                            closed_gross_rmb += part_gross
                            closed_fee_rmb += part_fee
                            rem_shares -= part_sh
                            if t_dir == 1 and (not is_shadow_leg):
                                sellable_base = max(0, sellable_base - part_sh)
                                min_sellable_base = min(min_sellable_base, sellable_base)
                            repeg_flag = True
                            repeg_wait_bars += 1
                        else:
                            tp_grazed_cnt += 1
                            repeg_flag = True
                            repeg_wait_bars += 1
                            if repeg_wait_bars >= repeg_ttl:
                                exit_price = quantize_order_price(
                                    max(tick, c_i - slip - repeg_pen) if t_dir == 1 else (c_i + slip + repeg_pen),
                                    exit_side,
                                    tick,
                                    mode="adverse_fill",
                                )
                                exit_reason = "REPEG_TIMEOUT"
                    else:
                        raw_fill = (max(o_i, entry_tp) - slip) if t_dir == 1 else (min(o_i, entry_tp) + slip)
                        exit_price = quantize_order_price(max(tick, raw_fill) if t_dir == 1 else raw_fill, exit_side, tick, mode="adverse_fill")
                        exit_reason = "TAKE_PROFIT"
                elif repeg_flag and repeg_wait_bars >= repeg_ttl:
                    exit_price = quantize_order_price(
                        max(tick, c_i - slip - repeg_pen) if t_dir == 1 else (c_i + slip + repeg_pen),
                        exit_side,
                        tick,
                        mode="adverse_fill",
                    )
                    exit_reason = "REPEG_TIMEOUT"
                elif repeg_flag:
                    repeg_wait_bars += 1
                elif i > entry_idx and t_dir == 1 and sig.action[i - 1] == "SELL":
                    exit_price = quantize_order_price(max(tick, o_i - slip), "SELL", tick, mode="adverse_fill")
                    exit_reason = "OPPOSITE_SIG"
                elif i > entry_idx and t_dir == -1 and sig.action[i - 1] == "BUY":
                    exit_price = quantize_order_price(o_i + slip, "BUY", tick, mode="adverse_fill")
                    exit_reason = "OPPOSITE_SIG"
                elif (
                    (
                        t_dir == 1
                        and int(getattr(params, "long_exit_early_fail_bars", 0)) > 0
                        and (i - entry_idx) >= int(getattr(params, "long_exit_early_fail_bars", 0)) * (5 if params.timeframe == "1m" else 1)
                        and c_i < entry_price
                        and c_i < float(sig.vwap[i])
                    )
                    or (
                        t_dir == -1
                        and int(getattr(params, "short_exit_early_fail_bars", 0)) > 0
                        and (i - entry_idx) >= int(getattr(params, "short_exit_early_fail_bars", 0)) * (5 if params.timeframe == "1m" else 1)
                        and c_i > entry_price
                        and c_i > float(sig.vwap[i])
                    )
                ):
                    exit_price = quantize_order_price(max(tick, c_i - slip) if t_dir == 1 else (c_i + slip), exit_side, tick, mode="adverse_fill")
                    exit_reason = "EARLY_MARKOUT_STOP"
                elif (i - entry_idx) >= entry_max_hold:
                    exit_price = quantize_order_price(max(tick, c_i - slip) if t_dir == 1 else (c_i + slip), exit_side, tick, mode="adverse_fill")
                    exit_reason = "TIME_STOP"

                if exit_price is not None and exit_reason is not None:
                    pending_fill_slices = []
                    is_sell_close = t_dir == 1
                    if (not is_shadow_leg) and is_sell_close:
                        sellable_base = max(0, sellable_base - rem_shares)
                        min_sellable_base = min(min_sellable_base, sellable_base)
                    rem_fee = calc_leg_fee_rmb(rem_shares * exit_price, is_sell=is_sell_close, cfg=cost_cfg)
                    rem_gross = (
                        (exit_price - entry_price) * rem_shares
                        if t_dir == 1
                        else (entry_price - exit_price) * rem_shares
                    )
                    total_fee = entry_fee + closed_fee_rmb + rem_fee
                    gross_pnl = closed_gross_rmb + rem_gross
                    net_pnl = gross_pnl - total_fee
                    net_pct = (net_pnl / max(1e-6, entry_filled_sh * entry_price)) * 100.0
                    mfe_val = ((trade_hi / entry_price - 1.0) if t_dir == 1 else (1.0 - trade_lo / entry_price)) * 100.0
                    mae_val = ((trade_lo / entry_price - 1.0) if t_dir == 1 else (1.0 - trade_hi / entry_price)) * 100.0
                    pre_sl_mfe = (
                        ((pre_bar_hi / entry_price - 1.0) if t_dir == 1 else (1.0 - pre_bar_lo / entry_price)) * 100.0
                        if i > entry_idx
                        else 0.0
                    )

                    post_dd_pct = 0.0
                    post_up_pct = 0.0
                    if exit_reason == "TAKE_PROFIT" and i < flatten_i:
                        after_hi = float(np.max(sig.high[i + 1 : flatten_i + 1]))
                        after_lo = float(np.min(sig.low[i + 1 : flatten_i + 1]))
                        if t_dir == 1 and exit_price > 0:
                            post_dd_pct = max(0.0, (1.0 - after_lo / exit_price) * 100.0)
                            post_up_pct = max(0.0, (after_hi / exit_price - 1.0) * 100.0)
                        elif t_dir == -1 and exit_price > 0:
                            post_dd_pct = max(0.0, (after_hi / exit_price - 1.0) * 100.0)
                            post_up_pct = max(0.0, (1.0 - after_lo / exit_price) * 100.0)

                    mo = _compute_slice_markouts(realized_entry_slices, sig.close, t_dir, end_i)
                    markout_1b_rmb = float(mo["markout_1b_rmb"])
                    markout_3b_rmb = float(mo["markout_3b_rmb"])
                    markout_6b_rmb = float(mo["markout_6b_rmb"])

                    rec = T0Trade(
                        trade_date=d,
                        direction="LONG_T" if t_dir == 1 else "SHORT_T",
                        setup_type=entry_setup,
                        shares=entry_filled_sh,
                        entry_ts=sig.ts[entry_idx],
                        entry_price=round(entry_price, 4),
                        exit_ts=sig.ts[i],
                        exit_price=round(exit_price, 4),
                        exit_reason=exit_reason,
                        hold_bars=max(0, i - entry_idx),
                        gross_pnl_rmb=round(gross_pnl, 2),
                        fee_rmb=round(total_fee, 2),
                        net_pnl_rmb=round(net_pnl, 2),
                        net_pnl_pct=round(net_pct, 4),
                        entry_z=round(entry_z, 3),
                        entry_vr=round(entry_vr, 2),
                        regime_score=round(entry_reg, 3),
                        pre_regime=entry_pre_reg,
                        mfe_pct=round(mfe_val, 3),
                        mae_pct=round(mae_val, 3),
                        tp_first=(exit_reason == "TAKE_PROFIT"),
                        tp_touched=tp_touched_flag,
                        same_bar_conflict=bar_conflict,
                        tp_grazed_missed=tp_grazed_cnt,
                        pre_sl_mfe_pct=round(pre_sl_mfe, 3),
                        tp_post_drawdown_pct=round(post_dd_pct, 3),
                        tp_post_upside_pct=round(post_up_pct, 3),
                        is_shadow=is_shadow_leg,
                        signal_idx=entry_sig_idx,
                        event_id=entry_event_id,
                        fold=entry_fold,
                        ordered_shares=entry_ordered_sh,
                        exec_status="CB_PAUSED_SHADOW" if is_shadow_leg else entry_exec_status,
                        fill_prob_est=entry_fill_prob,
                        p_fill_forecast_at_submit=entry_fill_prob,
                        expost_path_fill_score=entry_expost_score,
                        fill_ratio=entry_fill_ratio,
                        delay_cost_rmb=entry_delay_cost,
                        adverse_selection_rmb=entry_adverse_cost,
                        repeg_triggered=repeg_flag,
                        cb_trip_reason=entry_cb_reason,
                        entry_bar_intrabar_ambiguity=entry_bar_ambig_flag,
                        unfilled_delay_opp_rmb=0.0,
                        markout_1b_rmb=markout_1b_rmb,
                        markout_3b_rmb=markout_3b_rmb,
                        markout_6b_rmb=markout_6b_rmb,
                        markout_1b_valid_shares=int(mo["markout_1b_valid_shares"]),
                        markout_1b_censored_shares=int(mo["markout_1b_censored_shares"]),
                        markout_3b_valid_shares=int(mo["markout_3b_valid_shares"]),
                        markout_3b_censored_shares=int(mo["markout_3b_censored_shares"]),
                        markout_6b_valid_shares=int(mo["markout_6b_valid_shares"]),
                        markout_6b_censored_shares=int(mo["markout_6b_censored_shares"]),
                        submitted_limit_px=entry_submitted_limit,
                        fill_slices_cnt=entry_slices_exec,
                        cancel_replace_cnt=tp_sl_cancel_replace_cnt,
                    )

                    event_ledger.append(
                        {
                            "event_id": entry_event_id,
                            "fold": entry_fold,
                            "trade_date": d,
                            "signal_ts": sig.ts[entry_sig_idx],
                            "direction": rec.direction,
                            "setup_type": entry_setup,
                            "ordered_shares": entry_ordered_sh,
                            "filled_shares": 0 if is_shadow_leg else entry_filled_sh,
                            "fill_prob_est": entry_fill_prob,
                            "p_fill_forecast_at_submit": entry_fill_prob,
                            "expost_path_fill_score": entry_expost_score,
                            "fill_miss_reason": "",
                            "volume_unavailable_bars": entry_vol_unavail_bars,
                            "fill_ratio": entry_fill_ratio,
                            "exec_status": rec.exec_status,
                            "lifecycle_status": "PAUSED_SHADOW" if is_shadow_leg else "ACTIVE",
                            "cb_trip_reason": entry_cb_reason,
                            "exit_reason": exit_reason,
                            "net_pnl_rmb": 0.0 if is_shadow_leg else round(net_pnl, 2),
                            "shadow_pnl_rmb": round(net_pnl, 2) if is_shadow_leg else 0.0,
                            "theoretical_net_pnl_rmb": entry_theo_pnl,
                            "unfilled_opp_pnl_rmb": 0.0,
                            "delay_cost_rmb": 0.0 if is_shadow_leg else entry_delay_cost,
                            "unfilled_delay_opp_rmb": 0.0,
                            "adverse_selection_rmb": entry_adverse_cost,
                            "markout_1b_rmb": 0.0 if is_shadow_leg else markout_1b_rmb,
                            "markout_3b_rmb": 0.0 if is_shadow_leg else markout_3b_rmb,
                            "markout_6b_rmb": 0.0 if is_shadow_leg else markout_6b_rmb,
                            "markout_1b_valid_shares": 0 if is_shadow_leg else int(mo["markout_1b_valid_shares"]),
                            "markout_1b_censored_shares": 0 if is_shadow_leg else int(mo["markout_1b_censored_shares"]),
                            "markout_3b_valid_shares": 0 if is_shadow_leg else int(mo["markout_3b_valid_shares"]),
                            "markout_3b_censored_shares": 0 if is_shadow_leg else int(mo["markout_3b_censored_shares"]),
                            "markout_6b_valid_shares": 0 if is_shadow_leg else int(mo["markout_6b_valid_shares"]),
                            "markout_6b_censored_shares": 0 if is_shadow_leg else int(mo["markout_6b_censored_shares"]),
                            "submitted_limit_px": entry_submitted_limit,
                            "fill_slices_cnt": entry_slices_exec,
                            "fill_slices": [[int(bs), int(shs), float(pxs)] for bs, shs, pxs in realized_entry_slices],
                            "cancel_replace_cnt": tp_sl_cancel_replace_cnt,
                            "repeg_triggered": repeg_flag,
                        }
                    )

                    if is_shadow_leg:
                        shadow_trades.append(rec)
                        st = dir_cb[t_dir]
                        st["shadow_pnl_rmb"] = round(st["shadow_pnl_rmb"] + net_pnl, 2)
                        st["shadow_since_trip"].append(net_pnl)
                        hist_sh = st["shadow_since_trip"]
                        if len(hist_sh) >= min_shadow_req:
                            tail_wins = sum(1 for v in hist_sh[-recovery_wins_req:] if v > 0)
                            tail_pnl = sum(hist_sh[-min_shadow_req:])
                            if tail_wins >= recovery_wins_req and (not req_pos_shadow_pnl or tail_pnl > 0.0):
                                st["status"] = "ACTIVE"
                                st["trip_reason"] = ""
                                st["consec_losses"] = 0
                                st["shadow_since_trip"] = []
                                st["peak_pnl"] = st["cum_pnl"]
                                st["recoveries"] += 1
                    else:
                        trades.append(rec)
                        day_pnl_rmb += net_pnl
                        day_trades += 1
                        if net_pnl > 0:
                            day_wins += 1
                        if use_cb:
                            st = dir_cb[t_dir]
                            st["cum_pnl"] += net_pnl
                            if st["cum_pnl"] > st["peak_pnl"]:
                                st["peak_pnl"] = st["cum_pnl"]
                            if net_pnl > 0:
                                st["consec_losses"] = 0
                            else:
                                st["consec_losses"] += 1
                            cur_dd = st["peak_pnl"] - st["cum_pnl"]
                            hit_consec = st["max_consec"] > 0 and st["consec_losses"] >= st["max_consec"]
                            hit_dd = st["max_dd_rmb"] > 0 and cur_dd >= st["max_dd_rmb"]
                            if hit_consec or hit_dd:
                                st["status"] = "PAUSED_SHADOW"
                                st["shadow_since_trip"] = []
                                st["trips"] += 1
                                if hit_consec and hit_dd:
                                    st["trip_reason"] = "CONSEC_LOSS+MAX_DD"
                                    st["consec_trips"] += 1
                                    st["dd_trips"] += 1
                                elif hit_consec:
                                    st["trip_reason"] = "CONSEC_LOSS"
                                    st["consec_trips"] += 1
                                else:
                                    st["trip_reason"] = "MAX_DD"
                                    st["dd_trips"] += 1

                    t_dir = 0
                    is_shadow_leg = False
                    last_close_idx = i

            # 2) New T+0 entry triggered by bar[i] close -> fills at bar[i+1] open (or delayed realistic limit)
            tf_scale = 5 if params.timeframe == "1m" else 1
            eff_cooldown = int(params.cooldown_bars) * tf_scale
            if (
                t_dir == 0
                and (i + 1) < (end_i - 1)
                and (i + 1 - last_close_idx) >= eff_cooldown
                and sig.hhmm[i + 1] < params.flatten_hhmm
            ):
                act = sig.action[i]
                stype = sig.setup_type[i] if sig.setup_type else ""
                is_struct = stype in ("EXHAUST_L", "GAPFADE_S", "SURGE_S")
                if act == "BUY" and is_struct and used_long_structural:
                    continue
                if act == "SELL" and is_struct and used_short_structural:
                    continue

                if act in ("BUY", "SELL") and sellable_base >= lot_shares:
                    cand_dir = 1 if act == "BUY" else -1
                    is_shadow_leg = bool(use_cb and dir_cb[cand_dir]["status"] == "PAUSED_SHADOW")
                    ev_id = (
                        sig.event_ids[i]
                        if sig.event_ids and len(sig.event_ids) > i and sig.event_ids[i]
                        else f"evt_{d.replace('-', '')}_{sig.hhmm[i].replace(':', '')}_{'LONG' if cand_dir == 1 else 'SHORT'}_{stype or 'MR'}"
                    )
                    ev_fold = int(sig.fold_tags[i]) if sig.fold_tags and len(sig.fold_tags) > i else 0
                    entry_setup = stype or ("MR_L" if act == "BUY" else "MR_S")
                    sig_tp_pct = float(sig.tp_pct[i]) if len(sig.tp_pct) > i else 0.0
                    sig_sl_pct = float(sig.sl_pct[i]) if len(sig.sl_pct) > i else 0.0
                    sig_mh = int(sig.max_hold[i]) if len(sig.max_hold) > i and sig.max_hold[i] > 0 else (int(params.max_hold_bars) * tf_scale)
                    atr_i = max(0.01, float(sig.atr[i]))
                    vr_i = float(sig.vol_ratio[i])
                    rt_rate = float(sig.rt_cost_rate[i])

                    theo_pnl = _counterfactual_deterministic_pnl(
                        sig, params, cost_cfg, i, start_i, end_i, cand_dir, lot_shares, sig_tp_pct, sig_sl_pct, sig_mh
                    )

                    if is_realistic:
                        efill = simulate_limit_entry(
                            cand_dir,
                            sig.open,
                            sig.high,
                            sig.low,
                            sig.close,
                            atr_i,
                            vr_i,
                            i + 1,
                            flatten_i - 1 if flatten_i > i + 1 else end_i - 1,
                            lot_shares,
                            cost_cfg,
                            ev_id,
                            vol_hands_arr=sig.volume_hands,
                            vol_ratio_arr=sig.vol_ratio,
                            atr_arr=sig.atr,
                        )
                        if not efill["filled"]:
                            if not is_shadow_leg:
                                event_ledger.append(
                                    {
                                        "event_id": ev_id,
                                        "fold": ev_fold,
                                        "trade_date": d,
                                        "signal_ts": sig.ts[i],
                                        "direction": "LONG_T" if cand_dir == 1 else "SHORT_T",
                                        "setup_type": entry_setup,
                                        "ordered_shares": lot_shares,
                                        "filled_shares": 0,
                                        "fill_prob_est": float(efill["p_fill_forecast_at_submit"]),
                                        "p_fill_forecast_at_submit": float(efill["p_fill_forecast_at_submit"]),
                                        "expost_path_fill_score": float(efill["expost_path_fill_score"]),
                                        "fill_miss_reason": str(efill.get("fill_miss_reason") or "UNFILLED_EXPIRED"),
                                        "volume_unavailable_bars": int(efill.get("volume_unavailable_bars") or 0),
                                        "fill_ratio": 0.0,
                                        "exec_status": "UNFILLED_EXPIRED",
                                        "lifecycle_status": "ACTIVE",
                                        "cb_trip_reason": "",
                                        "exit_reason": "UNFILLED_EXPIRED",
                                        "net_pnl_rmb": 0.0,
                                        "shadow_pnl_rmb": 0.0,
                                        "theoretical_net_pnl_rmb": theo_pnl,
                                        "unfilled_opp_pnl_rmb": theo_pnl,
                                        "delay_cost_rmb": 0.0,
                                        "unfilled_delay_opp_rmb": float(efill["unfilled_delay_opp_rmb"]),
                                        "adverse_selection_rmb": 0.0,
                                        "markout_1b_rmb": 0.0,
                                        "markout_3b_rmb": 0.0,
                                        "markout_6b_rmb": 0.0,
                                        "markout_1b_valid_shares": 0,
                                        "markout_1b_censored_shares": 0,
                                        "markout_3b_valid_shares": 0,
                                        "markout_3b_censored_shares": 0,
                                        "markout_6b_valid_shares": 0,
                                        "markout_6b_censored_shares": 0,
                                        "submitted_limit_px": float(efill["submitted_limit_px"]),
                                        "fill_slices_cnt": 0,
                                        "fill_slices": [],
                                        "cancel_replace_cnt": 0,
                                        "repeg_triggered": False,
                                    }
                                )
                            continue
                        first_b, first_sh, first_px = efill["slices"][0]
                        pending_fill_slices = list(efill["slices"][1:])
                        realized_entry_slices = [(int(first_b), int(first_sh), float(first_px))]
                        entry_open_0 = float(sig.open[i + 1])
                        entry_submitted_limit = float(efill["submitted_limit_px"])
                        entry_slices_exec = 1
                        entry_vol_unavail_bars = int(efill.get("volume_unavailable_bars") or 0)
                        tp_sl_cancel_replace_cnt = 0
                        entry_idx = int(first_b)
                        entry_price = float(first_px)
                        entry_filled_sh = int(first_sh)
                        entry_exec_status = "FILLED" if entry_filled_sh >= lot_shares else "PARTIAL_FILL"
                        entry_fill_prob = float(efill["p_fill_forecast_at_submit"])
                        entry_expost_score = float(efill["expost_path_fill_score"])
                        entry_fill_ratio = round(entry_filled_sh / max(1, lot_shares), 3)
                        entry_delay_cost = round(
                            (max(0.0, entry_price - entry_open_0) if cand_dir == 1 else max(0.0, entry_open_0 - entry_price))
                            * entry_filled_sh,
                            2,
                        )
                        entry_adverse_cost = 0.0
                    else:
                        fill_open = float(sig.open[i + 1])
                        entry_idx = i + 1
                        entry_price = quantize_order_price(
                            (fill_open + slip) if act == "BUY" else max(tick, fill_open - slip),
                            act,
                            tick_size=tick,
                            mode="adverse_fill",
                        )
                        entry_filled_sh = lot_shares
                        entry_exec_status = "FILLED_THEORY"
                        entry_fill_prob = 1.0
                        entry_expost_score = 1.0
                        entry_fill_ratio = 1.0
                        entry_delay_cost = 0.0
                        entry_adverse_cost = 0.0
                        pending_fill_slices = []
                        realized_entry_slices = [(entry_idx, entry_filled_sh, entry_price)]
                        entry_open_0 = fill_open
                        entry_submitted_limit = entry_price
                        entry_slices_exec = 1
                        entry_vol_unavail_bars = 0
                        tp_sl_cancel_replace_cnt = 0

                    entry_sig_tp_pct = sig_tp_pct
                    entry_sig_sl_pct = sig_sl_pct
                    entry_atr_i = atr_i
                    entry_rt_rate = rt_rate
                    entry_max_hold = sig_mh
                    dynamic_anchor_tp = sig_tp_pct <= 0.0
                    entry_event_id = ev_id
                    entry_fold = ev_fold
                    entry_ordered_sh = lot_shares
                    rem_shares = entry_filled_sh
                    closed_gross_rmb = 0.0
                    closed_fee_rmb = 0.0
                    repeg_wait_bars = 0
                    repeg_flag = False
                    entry_cb_reason = dir_cb[cand_dir]["trip_reason"] if is_shadow_leg else ""
                    entry_theo_pnl = theo_pnl

                    if act == "BUY":
                        if is_struct and not is_shadow_leg:
                            used_long_structural = True
                        t_dir = 1
                        entry_fee = calc_leg_fee_rmb(entry_filled_sh * entry_price, is_sell=False, cfg=cost_cfg)
                        if not is_shadow_leg:
                            max_cash_used_rmb = max(max_cash_used_rmb, entry_filled_sh * entry_price)
                    else:
                        if is_struct and not is_shadow_leg:
                            used_short_structural = True
                        t_dir = -1
                        if not is_shadow_leg:
                            sellable_base -= entry_filled_sh
                            min_sellable_base = min(min_sellable_base, sellable_base)
                        entry_fee = calc_leg_fee_rmb(entry_filled_sh * entry_price, is_sell=True, cfg=cost_cfg)
                    entry_stop, entry_tp = _compute_tp_sl_levels(
                        t_dir,
                        entry_price,
                        sig_tp_pct,
                        sig_sl_pct,
                        float(sig.anchor[i]),
                        atr_i,
                        rt_rate,
                        params,
                        tick,
                    )

                    entry_bar_ambig_flag = False
                    entry_z = float(sig.comp_z[i])
                    entry_vr = vr_i
                    entry_reg = float(sig.regime_score[i])
                    entry_pre_reg = "BULL" if entry_reg >= 0.30 else ("BEAR" if entry_reg <= -0.30 else "RANGE")
                    entry_sig_idx = i
                    trade_hi = float(sig.high[entry_idx])
                    trade_lo = float(sig.low[entry_idx])
                    pre_bar_hi = trade_hi
                    pre_bar_lo = trade_lo
                    tp_touched_flag = False
                    tp_grazed_cnt = 0

        cum_pnl_rmb += day_pnl_rmb
        day_open_p = float(sig.open[start_i])
        day_close_p = float(sig.close[end_i - 1])
        day_stock_ret = (day_close_p / day_open_p - 1.0) * 100.0 if day_open_p > 0 else 0.0
        daily_records.append(
            {
                "trade_date": d,
                "day_pnl_rmb": round(day_pnl_rmb, 2),
                "cum_pnl_rmb": round(cum_pnl_rmb, 2),
                "sleeve_ret_pct": round((cum_pnl_rmb / sleeve_cap) * 100.0, 3),
                "base_alpha_pct": round((cum_pnl_rmb / base_cap) * 100.0, 3),
                "day_trades": day_trades,
                "day_wins": day_wins,
                "stock_day_ret_pct": round(day_stock_ret, 3),
                "regime": "BULL" if day_stock_ret > 1.0 else ("BEAR" if day_stock_ret < -1.0 else "RANGE"),
            }
        )

    peak_cash_util_pct = (max_cash_used_rmb / base_cap) * 100.0 if base_cap > 0 else 0.0
    peak_base_util_pct = ((base_shares_init - min_sellable_base) / base_shares_init) * 100.0 if base_shares_init > 0 else 0.0
    summary = summarize_simulation(
        trades,
        daily_records,
        sig,
        sleeve_cap,
        base_cap,
        base_shares=base_shares_cfg,
        peak_capital_utilization_pct=peak_cash_util_pct,
        peak_base_utilization_pct=peak_base_util_pct,
        event_ledger=event_ledger,
        is_realistic=is_realistic,
    )
    lifecycle = {
        "enabled": use_cb,
        "min_shadow_trades_hysteresis": min_shadow_req,
        "recovery_shadow_wins": recovery_wins_req,
        "require_pos_recovery_pnl": req_pos_shadow_pnl,
        "LONG_T": {
            "status": dir_cb[1]["status"],
            "trip_reason": dir_cb[1]["trip_reason"],
            "trips": dir_cb[1]["trips"],
            "consec_trips": dir_cb[1]["consec_trips"],
            "dd_trips": dir_cb[1]["dd_trips"],
            "recoveries": dir_cb[1]["recoveries"],
            "shadow_trades": sum(1 for t in shadow_trades if t.direction == "LONG_T"),
            "shadow_pnl_rmb": dir_cb[1]["shadow_pnl_rmb"],
            "cb_opportunity_cost_rmb": dir_cb[1]["shadow_pnl_rmb"],
            "cb_saved_rmb": round(-dir_cb[1]["shadow_pnl_rmb"], 2),
        },
        "SHORT_T": {
            "status": dir_cb[-1]["status"],
            "trip_reason": dir_cb[-1]["trip_reason"],
            "trips": dir_cb[-1]["trips"],
            "consec_trips": dir_cb[-1]["consec_trips"],
            "dd_trips": dir_cb[-1]["dd_trips"],
            "recoveries": dir_cb[-1]["recoveries"],
            "shadow_trades": sum(1 for t in shadow_trades if t.direction == "SHORT_T"),
            "shadow_pnl_rmb": dir_cb[-1]["shadow_pnl_rmb"],
            "cb_opportunity_cost_rmb": dir_cb[-1]["shadow_pnl_rmb"],
            "cb_saved_rmb": round(-dir_cb[-1]["shadow_pnl_rmb"], 2),
        },
    }
    return {
        "trades": [t.to_dict() for t in trades],
        "shadow_trades": [t.to_dict() for t in shadow_trades],
        "event_ledger": event_ledger,
        "daily_curve": daily_records,
        "lifecycle": lifecycle,
        "summary": summary,
    }


def _empty_summary(sig: ComputedSignalFrame) -> Dict[str, Any]:
    return {
        "n_days": 0,
        "n_bars": len(sig.ts),
        "total_trades": 0,
        "long_t_trades": 0,
        "short_t_trades": 0,
        "win_rate_pct": 0.0,
        "net_pnl_rmb": 0.0,
        "gross_pnl_rmb": 0.0,
        "total_fees_rmb": 0.0,
        "sleeve_return_pct": 0.0,
        "base_alpha_pct": 0.0,
        "annualized_base_alpha_pct": 0.0,
        "profit_factor": 0.0,
        "expectancy_pct": 0.0,
        "avg_win_pct": 0.0,
        "avg_loss_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe": 0.0,
        "calmar": 0.0,
        "knife_blocked": 0,
        "sector_locked": 0,
        "breakout_locked": 0,
        "ma60_locked": 0,
        "hs300_locked": 0,
        "gap_trend_locked": 0,
        "low_edge_skipped": 0,
        "wool_per_share_rmb": 0.0,
        "ct_rmb_per_share": 0.0,
        "annualized_ct_rmb_per_share": 0.0,
        "ct_per_100_trades_rmb": 0.0,
        "base_shares": 0,
        "top5_profit_concentration_pct": 0.0,
        "top5_vs_net_pct": 0.0,
        "peak_capital_utilization_pct": 0.0,
        "peak_base_utilization_pct": 0.0,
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
        "tail_audit": {},
        "execution_audit": {},
        "exit_breakdown": {},
        "setup_breakdown": {},
        "direction_breakdown": {},
        "pre_regime_breakdown": {},
        "ex_post_regime_breakdown": {},
        "regime_breakdown": {},
    }


def compute_tail_audit(pnls_list: List[float], base_shares: int) -> Dict[str, Any]:
    """Compute Top 1%/3%/5% trimmed profitability, streaks, extremes, and distribution skewness/kurtosis."""
    n = len(pnls_list)
    base_sh = max(1, int(base_shares))
    if n == 0:
        return {
            "max_single_win_rmb": 0.0,
            "max_single_loss_rmb": 0.0,
            "max_consec_wins": 0,
            "max_consec_losses": 0,
            "pnl_skewness": 0.0,
            "pnl_excess_kurtosis": 0.0,
            "top5_share_of_gross_win_pct": 0.0,
            "top5_share_of_net_pnl_pct": 0.0,
            "trimmed": {},
        }

    arr = np.asarray(pnls_list, dtype=np.float64)
    gross_win = float(np.sum(arr[arr > 0]))
    net_rmb = float(np.sum(arr))
    sorted_desc = np.sort(arr)[::-1]

    # Longest winning/losing streaks
    max_cw = max_cl = cur_cw = cur_cl = 0
    for v in pnls_list:
        if v > 0:
            cur_cw += 1
            cur_cl = 0
            max_cw = max(max_cw, cur_cw)
        else:
            cur_cl += 1
            cur_cw = 0
            max_cl = max(max_cl, cur_cl)

    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd > 1e-6 and n >= 3:
        z = (arr - mu) / sd
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0

    trimmed: Dict[str, Dict[str, Any]] = {}
    for pct_label, frac in (("top1", 0.01), ("top3", 0.03), ("top5", 0.05)):
        k = max(1, int(np.ceil(n * frac)))
        # Only drop from positive winning tail
        drop_k = min(k, int(np.sum(sorted_desc > 0)))
        kept = sorted_desc[drop_k:] if drop_k > 0 else sorted_desc
        kp_w = kept[kept > 0]
        kp_l = kept[kept <= 0]
        gw = float(np.sum(kp_w)) if len(kp_w) else 0.0
        gl = abs(float(np.sum(kp_l))) if len(kp_l) else 0.0
        pf = (gw / gl) if gl > 1e-6 else (5.0 if gw > 0 else 0.0)
        k_net = float(np.sum(kept)) if len(kept) else 0.0
        trimmed[pct_label] = {
            "dropped": int(drop_k),
            "remaining_trades": int(len(kept)),
            "win_rate_pct": round((len(kp_w) / len(kept)) * 100.0, 1) if len(kept) else 0.0,
            "net_pnl_rmb": round(k_net, 2),
            "ct_rmb_per_share": round(k_net / base_sh, 5),
            "profit_factor": round(min(99.9, pf), 2),
        }

    k5 = max(1, int(np.ceil(n * 0.05)))
    top5_pos = float(np.sum(sorted_desc[: min(k5, int(np.sum(sorted_desc > 0)))])) if gross_win > 0 else 0.0
    return {
        "max_single_win_rmb": round(float(np.max(arr)), 2),
        "max_single_loss_rmb": round(float(np.min(arr)), 2),
        "max_consec_wins": int(max_cw),
        "max_consec_losses": int(max_cl),
        "pnl_skewness": round(skew, 3),
        "pnl_excess_kurtosis": round(kurt, 3),
        "top5_share_of_gross_win_pct": round((top5_pos / gross_win) * 100.0, 1) if gross_win > 1e-6 else 0.0,
        "top5_share_of_net_pnl_pct": round((top5_pos / net_rmb) * 100.0, 1) if net_rmb > 1e-6 else 0.0,
        "trimmed": trimmed,
    }


def compute_execution_audit(
    event_ledger: Optional[List[Dict[str, Any]]],
    base_shares: int,
    is_realistic: bool = False,
) -> Dict[str, Any]:
    """Summarize execution quality, P(Fill), EV_Theory vs EV_Filled, unfilled opportunity cost, per Setup."""
    rows = event_ledger or []
    base_sh = max(1, int(base_shares))
    cand_cnt = len(rows)
    cb_blocked = [r for r in rows if r.get("exec_status") == "CB_PAUSED_SHADOW"]
    permitted = [r for r in rows if r.get("exec_status") != "CB_PAUSED_SHADOW"]
    filled = [r for r in permitted if r.get("exec_status") in ("FILLED", "PARTIAL_FILL", "FILLED_THEORY")]
    partial = [r for r in permitted if r.get("exec_status") == "PARTIAL_FILL"]
    unfilled = [r for r in permitted if r.get("exec_status") == "UNFILLED_EXPIRED"]
    repeg_cnt = sum(1 for r in filled if r.get("repeg_triggered"))

    per_setup: Dict[str, Dict[str, Any]] = {}
    for st_name in sorted({str(r.get("setup_type") or "MR") for r in rows}):
        sub_perm = [r for r in permitted if (r.get("setup_type") or "MR") == st_name]
        sub_fill = [r for r in sub_perm if r.get("exec_status") in ("FILLED", "PARTIAL_FILL", "FILLED_THEORY")]
        sub_unf = [r for r in sub_perm if r.get("exec_status") == "UNFILLED_EXPIRED"]
        p_fill_fc = (
            float(np.mean([float(r.get("p_fill_forecast_at_submit", r.get("fill_prob_est", 1.0))) for r in sub_perm]))
            if sub_perm
            else 0.0
        )
        p_expost = (
            float(np.mean([float(r.get("expost_path_fill_score", r.get("fill_prob_est", 1.0))) for r in sub_perm]))
            if sub_perm
            else 0.0
        )
        ev_theo = float(np.mean([float(r.get("theoretical_net_pnl_rmb", 0.0)) for r in sub_perm])) if sub_perm else 0.0
        filled_net = float(sum(float(r.get("net_pnl_rmb", 0.0)) for r in sub_fill))
        ev_filled = (filled_net / len(sub_fill)) if sub_fill else 0.0
        unf_opp = float(sum(float(r.get("unfilled_opp_pnl_rmb", 0.0)) for r in sub_unf))
        sim_rate = round((len(sub_fill) / len(sub_perm)) * 100.0, 1) if sub_perm else 0.0
        per_setup[st_name] = {
            "candidates": len(sub_perm),
            "filled_trades": len(sub_fill),
            "unfilled_cnt": len(sub_unf),
            "p_fill_forecast_pct": round(p_fill_fc * 100.0, 1),
            "p_fill_pct": round(p_fill_fc * 100.0, 1),
            "expost_path_fill_score_pct": round(p_expost * 100.0, 1),
            "simulated_fill_rate_pct": sim_rate,
            "realized_fill_rate_pct": sim_rate,
            "empirical_live_fill_rate_pct": None,
            "ev_theory_rmb": round(ev_theo, 1),
            "ev_filled_rmb": round(ev_filled, 1),
            "ev_filled_per_share_rmb": round(ev_filled / base_sh, 5),
            "filled_net_pnl_rmb": round(filled_net, 2),
            "filled_ct_rmb_per_share": round(filled_net / base_sh, 5),
            "unfilled_opp_pnl_rmb": round(unf_opp, 2),
            "markout_1b_rmb": round(float(sum(float(r.get("markout_1b_rmb", 0.0)) for r in sub_fill)), 2),
            "markout_3b_rmb": round(float(sum(float(r.get("markout_3b_rmb", 0.0)) for r in sub_fill)), 2),
            "markout_6b_rmb": round(float(sum(float(r.get("markout_6b_rmb", 0.0)) for r in sub_fill)), 2),
        }

    # Causal chronological out-of-sample evaluation of submit-time P(Fill) forecast
    p_fc_all = [float(r.get("p_fill_forecast_at_submit", r.get("fill_prob_est", 1.0))) for r in permitted]
    y_fill_all = [1.0 if r.get("exec_status") in ("FILLED", "PARTIAL_FILL", "FILLED_THEORY") else 0.0 for r in permitted]
    p_fill_brier = round(float(np.mean([(p - y) ** 2 for p, y in zip(p_fc_all, y_fill_all)])), 4) if permitted else None
    p_fill_cal_err = round((float(np.mean(p_fc_all)) - float(np.mean(y_fill_all))) * 100.0, 2) if permitted else None
    p_fill_prior_brier = None
    p_fill_oos_brier = None
    if is_realistic and len(permitted) >= 15:
        sq_fc: List[float] = []
        sq_pr: List[float] = []
        for idx_k in range(10, len(permitted)):
            prior_rate = float(np.mean(y_fill_all[:idx_k]))
            sq_fc.append((p_fc_all[idx_k] - y_fill_all[idx_k]) ** 2)
            sq_pr.append((prior_rate - y_fill_all[idx_k]) ** 2)
        p_fill_oos_brier = round(float(np.mean(sq_fc)), 4)
        p_fill_prior_brier = round(float(np.mean(sq_pr)), 4)

    sim_overall_rate = round((len(filled) / len(permitted)) * 100.0, 1) if permitted else 0.0
    return {
        "exec_mode": "realistic" if is_realistic else "deterministic",
        "fill_model_provenance": FILL_MODEL_PROVENANCE if is_realistic else "DETERMINISTIC_THEORY",
        "candidate_signals_cnt": cand_cnt,
        "cb_permitted_cnt": len(permitted),
        "cb_shadow_blocked_cnt": len(cb_blocked),
        "filled_trades_cnt": len(filled),
        "partial_fill_cnt": len(partial),
        "unfilled_expired_cnt": len(unfilled),
        "volume_unavailable_miss_cnt": int(sum(1 for r in unfilled if r.get("fill_miss_reason") == "VOLUME_UNAVAILABLE")),
        "volume_unavailable_bars_total": int(sum(int(r.get("volume_unavailable_bars") or 0) for r in permitted)),
        "cancel_replace_cnt": int(sum(int(r.get("cancel_replace_cnt") or 0) for r in filled)),
        "repeg_timeout_cnt": int(sum(1 for r in filled if r.get("exit_reason") == "REPEG_TIMEOUT")),
        "repeg_triggered_cnt": int(repeg_cnt),
        "avg_fill_forecast_pct": round(float(np.mean(p_fc_all)) * 100.0, 1) if permitted else 0.0,
        "avg_fill_prob_pct": round(float(np.mean(p_fc_all)) * 100.0, 1) if permitted else 0.0,
        "avg_expost_path_fill_score_pct": round(float(np.mean([float(r.get("expost_path_fill_score", r.get("fill_prob_est", 1.0))) for r in permitted])) * 100.0, 1) if permitted else 0.0,
        "simulated_fill_rate_pct": sim_overall_rate,
        "empirical_live_fill_rate_pct": None,
        "p_fill_forecast_brier": p_fill_brier,
        "p_fill_forecast_oos_brier": p_fill_oos_brier,
        "p_fill_forecast_prior_brier": p_fill_prior_brier,
        "p_fill_forecast_cal_err_pct": p_fill_cal_err,
        "avg_fill_ratio_pct": round(float(np.mean([float(r.get("fill_ratio", 1.0)) for r in filled])) * 100.0, 1) if filled else 0.0,
        "total_delay_cost_rmb": round(float(sum(float(r.get("delay_cost_rmb", 0.0)) for r in filled)), 2),
        "total_unfilled_delay_opp_rmb": round(float(sum(float(r.get("unfilled_delay_opp_rmb", 0.0)) for r in unfilled)), 2),
        "total_adverse_selection_rmb": 0.0,
        "total_markout_1b_rmb": round(float(sum(float(r.get("markout_1b_rmb", 0.0)) for r in filled)), 2),
        "total_markout_3b_rmb": round(float(sum(float(r.get("markout_3b_rmb", 0.0)) for r in filled)), 2),
        "total_markout_6b_rmb": round(float(sum(float(r.get("markout_6b_rmb", 0.0)) for r in filled)), 2),
        "total_markout_1b_valid_shares": int(sum(int(r.get("markout_1b_valid_shares") or 0) for r in filled)),
        "total_markout_1b_censored_shares": int(sum(int(r.get("markout_1b_censored_shares") or 0) for r in filled)),
        "total_markout_3b_valid_shares": int(sum(int(r.get("markout_3b_valid_shares") or 0) for r in filled)),
        "total_markout_3b_censored_shares": int(sum(int(r.get("markout_3b_censored_shares") or 0) for r in filled)),
        "total_markout_6b_valid_shares": int(sum(int(r.get("markout_6b_valid_shares") or 0) for r in filled)),
        "total_markout_6b_censored_shares": int(sum(int(r.get("markout_6b_censored_shares") or 0) for r in filled)),
        "unfilled_opp_pnl_rmb": round(float(sum(float(r.get("unfilled_opp_pnl_rmb", 0.0)) for r in unfilled)), 2),
        "setup_execution_breakdown": per_setup,
    }


def summarize_simulation(
    trades: List[T0Trade],
    daily_records: List[Dict[str, Any]],
    sig: ComputedSignalFrame,
    sleeve_cap: float,
    base_cap: float,
    base_shares: Optional[int] = None,
    peak_capital_utilization_pct: float = 0.0,
    peak_base_utilization_pct: float = 0.0,
    event_ledger: Optional[List[Dict[str, Any]]] = None,
    is_realistic: bool = False,
) -> Dict[str, Any]:
    """Compute rigorous T+0 performance metrics, drawdown, path/tail/execution attribution, and C_T dilution."""
    n_days = len(daily_records)
    if n_days == 0:
        return _empty_summary(sig)

    pnls = np.array([t.net_pnl_rmb for t in trades], dtype=np.float64)
    pcts = np.array([t.net_pnl_pct for t in trades], dtype=np.float64)
    fees = sum(t.fee_rmb for t in trades)
    gross = sum(t.gross_pnl_rmb for t in trades)
    net_rmb = float(np.sum(pnls)) if len(pnls) else 0.0

    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_pcts = pcts[pcts > 0]
    loss_pcts = pcts[pcts <= 0]

    total_trades = len(trades)
    win_rate = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = abs(float(np.sum(losses))) if len(losses) else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-6 else (5.0 if gross_win > 0 else 0.0)
    expectancy_pct = float(np.mean(pcts)) if total_trades > 0 else 0.0

    day_rets = np.array([r["day_pnl_rmb"] / sleeve_cap for r in daily_records], dtype=np.float64)
    equity = 1.0 + np.cumsum(day_rets)
    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    dd = np.where(peak > 0, (peak - equity) / peak, 0.0)
    max_dd_pct = float(np.max(dd)) * 100.0 if len(dd) else 0.0

    mean_dr = float(np.mean(day_rets))
    std_dr = float(np.std(day_rets))
    sharpe = (mean_dr / std_dr) * np.sqrt(252.0) if std_dr > 1e-9 else 0.0

    sleeve_ret_pct = (net_rmb / sleeve_cap) * 100.0
    base_alpha_pct = (net_rmb / base_cap) * 100.0
    ann_base_alpha = base_alpha_pct * (252.0 / max(1, n_days))
    ann_sleeve_ret = sleeve_ret_pct * (252.0 / max(1, n_days))
    calmar = (ann_sleeve_ret / max_dd_pct) if max_dd_pct > 0.05 else (ann_sleeve_ret if ann_sleeve_ret > 0 else 0.0)

    exit_breakdown: Dict[str, int] = {}
    setup_breakdown: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        exit_breakdown[t.exit_reason] = exit_breakdown.get(t.exit_reason, 0) + 1
        sb = setup_breakdown.setdefault(
            t.setup_type,
            {"trades": 0, "wins": 0, "tp_first": 0, "net_pnl_rmb": 0.0, "mfe_list": [], "mae_list": [], "pct_list": []},
        )
        sb["trades"] += 1
        if t.net_pnl_rmb > 0:
            sb["wins"] += 1
        if t.tp_first:
            sb["tp_first"] += 1
        sb["net_pnl_rmb"] = round(sb["net_pnl_rmb"] + t.net_pnl_rmb, 2)
        sb["mfe_list"].append(t.mfe_pct)
        sb["mae_list"].append(t.mae_pct)
        sb["pct_list"].append(t.net_pnl_pct)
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
        dt = [t for t in trades if t.direction == d_key]
        dw = [t.net_pnl_rmb for t in dt if t.net_pnl_rmb > 0]
        dl = [t.net_pnl_rmb for t in dt if t.net_pnl_rmb <= 0]
        dp_gw = float(sum(dw))
        dp_gl = abs(float(sum(dl)))
        dp_pf = (dp_gw / dp_gl) if dp_gl > 1e-6 else (5.0 if dp_gw > 0 else 0.0)
        direction_stats[d_key] = {
            "trades": len(dt),
            "wins": len(dw),
            "win_rate_pct": round((len(dw) / len(dt)) * 100.0, 1) if dt else 0.0,
            "tp_first_pct": round((sum(1 for t in dt if t.tp_first) / len(dt)) * 100.0, 1) if dt else 0.0,
            "net_pnl_rmb": round(sum(t.net_pnl_rmb for t in dt), 2),
            "profit_factor": round(min(99.9, dp_pf), 2),
            "mfe_med_pct": round(float(np.median([t.mfe_pct for t in dt])) if dt else 0.0, 3),
            "mae_med_pct": round(float(np.median([t.mae_pct for t in dt])) if dt else 0.0, 3),
        }

    # Strictly tradeable T-1 pre_market_regime breakdown (SMF-P2-05)
    pre_regime_stats: Dict[str, Dict[str, Any]] = {}
    for reg in ("BULL", "RANGE", "BEAR"):
        rt = [t for t in trades if t.pre_regime == reg]
        rw = sum(1 for t in rt if t.net_pnl_rmb > 0)
        rp = sum(t.net_pnl_rmb for t in rt)
        pre_regime_stats[reg] = {
            "trades": len(rt),
            "win_rate_pct": round((rw / len(rt)) * 100.0, 1) if rt else 0.0,
            "net_pnl_rmb": round(rp, 2),
        }

    # Ex-post close-open day return attribution (labeled explicitly as ex-post)
    day_regime_map = {r["trade_date"]: r["regime"] for r in daily_records}
    ex_post_stats: Dict[str, Dict[str, Any]] = {}
    for reg in ("BULL", "RANGE", "BEAR"):
        r_days = [r for r in daily_records if r["regime"] == reg]
        r_trades = [t for t in trades if day_regime_map.get(t.trade_date) == reg]
        r_wins = sum(1 for t in r_trades if t.net_pnl_rmb > 0)
        r_pnl = sum(t.net_pnl_rmb for t in r_trades)
        ex_post_stats[reg] = {
            "days": len(r_days),
            "trades": len(r_trades),
            "win_rate_pct": round((r_wins / len(r_trades)) * 100.0, 1) if r_trades else 0.0,
            "net_pnl_rmb": round(r_pnl, 2),
        }

    base_sh = int(base_shares) if (base_shares and int(base_shares) > 0) else max(1, int(round(base_cap / max(1e-6, float(np.mean(sig.close))))))
    ct_per_sh = net_rmb / base_sh
    ann_ct = ct_per_sh * (252.0 / max(1, n_days))
    ct_per_100 = (ct_per_sh / total_trades) * 100.0 if total_trades > 0 else 0.0

    for d_key, ds in direction_stats.items():
        dir_net = float(ds.get("net_pnl_rmb", 0.0))
        ds["ct_rmb_per_share"] = round(dir_net / base_sh, 5)
        ds["ct_share_pct"] = round((dir_net / net_rmb) * 100.0, 1) if abs(net_rmb) > 1e-6 else 0.0

    # Top 1%/3%/5% profit concentration & tail distribution audit
    tail_audit = compute_tail_audit([float(t.net_pnl_rmb) for t in trades], base_sh)
    top5_conc_pct = float(tail_audit["top5_share_of_gross_win_pct"])
    top5_vs_net_pct = float(tail_audit["top5_share_of_net_pnl_pct"])
    execution_audit = compute_execution_audit(event_ledger, base_sh, is_realistic=is_realistic)

    # Complete trade path audit metrics
    tp_trades = [t for t in trades if t.exit_reason == "TAKE_PROFIT"]
    sl_trades = [t for t in trades if t.exit_reason == "HARD_STOP"]
    other_cnt = sum(1 for t in trades if t.exit_reason in ("TIME_STOP", "EOD_FLATTEN", "OPPOSITE_SIG", "REPEG_TIMEOUT", "EARLY_MARKOUT_STOP"))
    path_audit = {
        "tp_touched_pct": round((sum(1 for t in trades if t.tp_touched) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "tp_first_pct": round((len(tp_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "sl_first_pct": round((len(sl_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "time_or_eod_pct": round((other_cnt / total_trades) * 100.0, 1) if total_trades else 0.0,
        "same_bar_conflict_cnt": int(sum(1 for t in trades if t.same_bar_conflict)),
        "entry_bar_intrabar_ambiguity_cnt": int(sum(1 for t in trades if t.entry_bar_intrabar_ambiguity)),
        "ohlc_conflict_policy": "CONSERVATIVE_SL_FIRST_NO_TICK",
        "tp_grazed_miss_cnt": int(sum(int(t.tp_grazed_missed) for t in trades)),
        "tp_post_drawdown_med_pct": round(float(np.median([t.tp_post_drawdown_pct for t in tp_trades])) if tp_trades else 0.0, 3),
        "tp_post_upside_med_pct": round(float(np.median([t.tp_post_upside_pct for t in tp_trades])) if tp_trades else 0.0, 3),
        "pre_sl_mfe_med_pct": round(float(np.median([t.pre_sl_mfe_pct for t in sl_trades])) if sl_trades else 0.0, 3),
    }

    return {
        "n_days": n_days,
        "n_bars": len(sig.ts),
        "total_trades": total_trades,
        "long_t_trades": sum(1 for t in trades if t.direction == "LONG_T"),
        "short_t_trades": sum(1 for t in trades if t.direction == "SHORT_T"),
        "win_rate_pct": round(win_rate, 2),
        "net_pnl_rmb": round(net_rmb, 2),
        "wool_per_share_rmb": round(ct_per_sh, 5),
        "ct_rmb_per_share": round(ct_per_sh, 5),
        "annualized_ct_rmb_per_share": round(ann_ct, 5),
        "ct_per_100_trades_rmb": round(ct_per_100, 5),
        "base_shares": int(base_sh),
        "top5_profit_concentration_pct": round(top5_conc_pct, 1),
        "top5_vs_net_pct": round(top5_vs_net_pct, 1),
        "peak_capital_utilization_pct": round(float(peak_capital_utilization_pct), 2),
        "peak_base_utilization_pct": round(float(peak_base_utilization_pct), 2),
        "path_audit": path_audit,
        "tail_audit": tail_audit,
        "execution_audit": execution_audit,
        "gross_pnl_rmb": round(gross, 2),
        "total_fees_rmb": round(fees, 2),
        "sleeve_return_pct": round(sleeve_ret_pct, 3),
        "base_alpha_pct": round(base_alpha_pct, 3),
        "annualized_base_alpha_pct": round(ann_base_alpha, 2),
        "profit_factor": round(min(99.9, profit_factor), 2),
        "expectancy_pct": round(expectancy_pct, 4),
        "avg_win_pct": round(float(np.mean(win_pcts)) if len(win_pcts) else 0.0, 4),
        "avg_loss_pct": round(float(np.mean(loss_pcts)) if len(loss_pcts) else 0.0, 4),
        "max_drawdown_pct": round(max_dd_pct, 3),
        "sharpe": round(float(sharpe), 2),
        "calmar": round(float(calmar), 2),
        "knife_blocked": sum(1 for r in sig.reason if r == "KNIFE_BLOCKED"),
        "sector_locked": sum(1 for r in sig.reason if r == "SECTOR_CRASH_LOCK"),
        "breakout_locked": sum(1 for r in sig.reason if r == "BREAKOUT_LOCKED"),
        "ma60_locked": sum(1 for r in sig.reason if r == "MA60_BEAR_LOCK"),
        "hs300_locked": sum(1 for r in sig.reason if r == "HS300_RS_LOCK"),
        "gap_trend_locked": sum(1 for r in sig.reason if r == "GAP_TREND_LOCK"),
        "low_edge_skipped": sum(1 for r in sig.reason if r == "LOW_EDGE"),
        "exit_breakdown": exit_breakdown,
        "setup_breakdown": setup_breakdown,
        "direction_breakdown": direction_stats,
        "pre_regime_breakdown": pre_regime_stats,
        "ex_post_regime_breakdown": ex_post_stats,
        "regime_breakdown": ex_post_stats,
    }
