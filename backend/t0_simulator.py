"""Exact A-share intraday T+0 closed-loop execution simulator (with ample base holding)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from backend.config import AccountCostConfig, T0StrategyParams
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calc_leg_fee_rmb(notional: float, is_sell: bool, cfg: AccountCostConfig) -> float:
    """Exact single-leg A-share transaction fee in CNY."""
    if notional <= 0:
        return 0.0
    comm = max(cfg.min_commission_rmb, notional * cfg.commission_bps / 10000.0)
    transfer = notional * cfg.transfer_fee_bps / 10000.0
    stamp = (notional * cfg.stamp_duty_bps / 10000.0) if is_sell else 0.0
    return comm + transfer + stamp


def simulate_t0_portfolio(
    sig: ComputedSignalFrame,
    params: T0StrategyParams,
    cost_cfg: AccountCostConfig,
    apply_circuit_breaker: bool = False,
) -> Dict[str, Any]:
    """
    Simulate intraday T+0 execution with strict A-share rules:
      - Zero overnight holds: forced flatten at/after `flatten_hhmm` or last bar of each day.
      - Zero same-bar lookahead: bar[i] close signal fills at bar[i+1] open +/- slippage.
      - Tracks sellable base shares budget per day (newly bought shares are T+1 frozen).
      - Computes path diagnostics (TP touched, same-bar TP/SL conflict, pre-SL MFE, post-TP drift).
      - Supports continuous slippage_ticks, limit-order queue miss stress (`limit_miss_tol`),
        and independent LONG_T / SHORT_T circuit breakers with shadow recovery tracking.
    """
    n = len(sig.ts)
    if n == 0:
        return {
            "trades": [],
            "shadow_trades": [],
            "daily_curve": [],
            "lifecycle": {},
            "summary": _empty_summary(sig),
        }

    slip = float(cost_cfg.slippage_ticks) * float(cost_cfg.tick_size)
    limit_tol = max(0.0, float(getattr(cost_cfg, "limit_miss_tol", 0.0) or 0.0))
    lot_shares = max(100, (int(cost_cfg.t_shares_per_trade) // 100) * 100)
    base_shares_cfg = max(lot_shares, int(cost_cfg.base_shares))
    base_shares_init = max(lot_shares, (base_shares_cfg // 100) * 100)

    trades: List[T0Trade] = []
    shadow_trades: List[T0Trade] = []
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
    max_cash_used_rmb = 0.0
    min_sellable_base = base_shares_init

    # Independent LONG_T / SHORT_T lifecycle circuit-breaker state
    use_cb = bool(apply_circuit_breaker and getattr(params, "circuit_breaker_enabled", False))
    recovery_wins_req = max(1, int(getattr(params, "circuit_recovery_shadow_wins", 2) or 2))
    dir_cb: Dict[int, Dict[str, Any]] = {
        1: {
            "status": "ACTIVE",
            "consec_losses": 0,
            "cum_pnl": 0.0,
            "peak_pnl": 0.0,
            "shadow_wins": 0,
            "trips": 0,
            "recoveries": 0,
            "shadow_pnl_rmb": 0.0,
            "max_consec": int(getattr(params, "long_circuit_max_consec_losses", 3) or 0),
            "max_dd_rmb": base_cap * (float(getattr(params, "long_circuit_max_dd_pct", 4.0) or 0.0) / 100.0),
        },
        -1: {
            "status": "ACTIVE",
            "consec_losses": 0,
            "cum_pnl": 0.0,
            "peak_pnl": 0.0,
            "shadow_wins": 0,
            "trips": 0,
            "recoveries": 0,
            "shadow_pnl_rmb": 0.0,
            "max_consec": int(getattr(params, "short_circuit_max_consec_losses", 4) or 0),
            "max_dd_rmb": base_cap * (float(getattr(params, "short_circuit_max_dd_pct", 4.0) or 0.0) / 100.0),
        },
    }

    for start_i, end_i, d in day_spans:
        sellable_base = base_shares_init
        day_pnl_rmb = 0.0
        day_trades = 0
        day_wins = 0
        used_long_structural = False
        used_short_structural = False

        # Find end-of-day flatten bar for post-TP path audit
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

            # 1) Exit check for active T+0 leg
            if t_dir != 0:
                if i > entry_idx:
                    pre_bar_hi = trade_hi
                    pre_bar_lo = trade_lo
                trade_hi = max(trade_hi, h_i)
                trade_lo = min(trade_lo, l_i)
                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                if dynamic_anchor_tp:
                    rt_rate = float(sig.rt_cost_rate[i])
                    if t_dir == 1:
                        min_tp = entry_price * (1.0 + 1.15 * rt_rate)
                        dyn_tp = entry_price + params.tp_reversion_ratio * max(0.0, float(sig.anchor[i]) - entry_price)
                        entry_tp = max(min_tp, min(entry_tp, dyn_tp)) if dyn_tp >= min_tp else entry_tp
                    else:
                        max_tp = entry_price * (1.0 - 1.15 * rt_rate)
                        dyn_tp = entry_price - params.tp_reversion_ratio * max(0.0, entry_price - float(sig.anchor[i]))
                        entry_tp = min(max_tp, max(entry_tp, dyn_tp)) if dyn_tp <= max_tp else entry_tp

                tp_touched_bar = (i > entry_idx) and (
                    (t_dir == 1 and h_i >= entry_tp) or (t_dir == -1 and l_i <= entry_tp)
                )
                if tp_touched_bar:
                    tp_touched_flag = True
                sl_touched_bar = (t_dir == 1 and l_i <= entry_stop) or (t_dir == -1 and h_i >= entry_stop)
                bar_conflict = bool(tp_touched_bar and sl_touched_bar)

                tp_fill_hit = (i > entry_idx) and (
                    (t_dir == 1 and h_i >= (entry_tp + limit_tol))
                    or (t_dir == -1 and l_i <= (entry_tp - limit_tol))
                )
                if tp_touched_bar and not tp_fill_hit and not sl_touched_bar and limit_tol > 0:
                    tp_grazed_cnt += 1

                if hhmm >= params.flatten_hhmm or is_last_bar:
                    exit_price = max(0.01, c_i - slip) if t_dir == 1 else (c_i + slip)
                    exit_reason = "EOD_FLATTEN"
                elif t_dir == 1 and l_i <= entry_stop:
                    raw_fill = min(o_i, entry_stop)
                    exit_price = max(0.01, raw_fill - slip)
                    exit_reason = "HARD_STOP"
                elif t_dir == -1 and h_i >= entry_stop:
                    raw_fill = max(o_i, entry_stop)
                    exit_price = raw_fill + slip
                    exit_reason = "HARD_STOP"
                elif tp_fill_hit and t_dir == 1:
                    raw_fill = max(o_i, entry_tp)
                    exit_price = max(0.01, raw_fill - slip)
                    exit_reason = "TAKE_PROFIT"
                elif tp_fill_hit and t_dir == -1:
                    raw_fill = min(o_i, entry_tp)
                    exit_price = raw_fill + slip
                    exit_reason = "TAKE_PROFIT"
                elif i > entry_idx and t_dir == 1 and sig.action[i - 1] == "SELL":
                    exit_price = max(0.01, o_i - slip)
                    exit_reason = "OPPOSITE_SIG"
                elif i > entry_idx and t_dir == -1 and sig.action[i - 1] == "BUY":
                    exit_price = o_i + slip
                    exit_reason = "OPPOSITE_SIG"
                elif (i - entry_idx) >= entry_max_hold:
                    exit_price = max(0.01, c_i - slip) if t_dir == 1 else (c_i + slip)
                    exit_reason = "TIME_STOP"

                if exit_price is not None and exit_reason is not None:
                    is_sell_close = t_dir == 1
                    if (not is_shadow_leg) and is_sell_close:
                        sellable_base = max(0, sellable_base - lot_shares)
                        min_sellable_base = min(min_sellable_base, sellable_base)
                    exit_fee = calc_leg_fee_rmb(lot_shares * exit_price, is_sell=is_sell_close, cfg=cost_cfg)
                    total_fee = entry_fee + exit_fee
                    gross_pnl = (
                        (exit_price - entry_price) * lot_shares
                        if t_dir == 1
                        else (entry_price - exit_price) * lot_shares
                    )
                    net_pnl = gross_pnl - total_fee
                    net_pct = (net_pnl / (lot_shares * entry_price)) * 100.0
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

                    rec = T0Trade(
                        trade_date=d,
                        direction="LONG_T" if t_dir == 1 else "SHORT_T",
                        setup_type=entry_setup,
                        shares=lot_shares,
                        entry_ts=sig.ts[entry_idx],
                        entry_price=round(entry_price, 4),
                        exit_ts=sig.ts[i],
                        exit_price=round(exit_price, 4),
                        exit_reason=exit_reason,
                        hold_bars=i - entry_idx,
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
                    )

                    if is_shadow_leg:
                        shadow_trades.append(rec)
                        st = dir_cb[t_dir]
                        st["shadow_pnl_rmb"] = round(st["shadow_pnl_rmb"] + net_pnl, 2)
                        if net_pnl > 0:
                            st["shadow_wins"] += 1
                            if st["shadow_wins"] >= recovery_wins_req:
                                st["status"] = "ACTIVE"
                                st["consec_losses"] = 0
                                st["shadow_wins"] = 0
                                st["peak_pnl"] = st["cum_pnl"]
                                st["recoveries"] += 1
                        else:
                            st["shadow_wins"] = 0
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
                                st["shadow_wins"] = 0
                                st["trips"] += 1

                    t_dir = 0
                    is_shadow_leg = False
                    last_close_idx = i

            # 2) New T+0 entry triggered by bar[i] close -> fills at bar[i+1] open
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
                    fill_open = float(sig.open[i + 1])
                    atr_i = max(0.01, float(sig.atr[i]))
                    rt_rate = float(sig.rt_cost_rate[i])
                    sig_tp_pct = float(sig.tp_pct[i]) if len(sig.tp_pct) > i else 0.0
                    sig_sl_pct = float(sig.sl_pct[i]) if len(sig.sl_pct) > i else 0.0
                    sig_mh = int(sig.max_hold[i]) if len(sig.max_hold) > i and sig.max_hold[i] > 0 else (int(params.max_hold_bars) * tf_scale)

                    entry_setup = stype or ("MR_L" if act == "BUY" else "MR_S")
                    entry_max_hold = sig_mh
                    dynamic_anchor_tp = sig_tp_pct <= 0.0

                    if act == "BUY":
                        if is_struct and not is_shadow_leg:
                            used_long_structural = True
                        t_dir = 1
                        entry_idx = i + 1
                        entry_price = fill_open + slip
                        entry_fee = calc_leg_fee_rmb(lot_shares * entry_price, is_sell=False, cfg=cost_cfg)
                        if not is_shadow_leg:
                            max_cash_used_rmb = max(max_cash_used_rmb, lot_shares * entry_price)
                        entry_stop = (
                            entry_price * (1.0 - sig_sl_pct / 100.0)
                            if sig_sl_pct > 0.0
                            else max(0.01, entry_price - params.stop_atr_mult * atr_i)
                        )
                        if sig_tp_pct > 0.0:
                            entry_tp = entry_price * (1.0 + sig_tp_pct / 100.0)
                        else:
                            raw_tp = entry_price + params.tp_reversion_ratio * max(0.0, float(sig.anchor[i]) - entry_price)
                            entry_tp = max(entry_price * (1.0 + 1.2 * rt_rate), raw_tp)
                    else:
                        if is_struct and not is_shadow_leg:
                            used_short_structural = True
                        t_dir = -1
                        if not is_shadow_leg:
                            sellable_base -= lot_shares
                            min_sellable_base = min(min_sellable_base, sellable_base)
                        entry_idx = i + 1
                        entry_price = max(0.01, fill_open - slip)
                        entry_fee = calc_leg_fee_rmb(lot_shares * entry_price, is_sell=True, cfg=cost_cfg)
                        entry_stop = (
                            entry_price * (1.0 + sig_sl_pct / 100.0)
                            if sig_sl_pct > 0.0
                            else (entry_price + params.stop_atr_mult * atr_i)
                        )
                        if sig_tp_pct > 0.0:
                            entry_tp = entry_price * (1.0 - sig_tp_pct / 100.0)
                        else:
                            raw_tp = entry_price - params.tp_reversion_ratio * max(0.0, entry_price - float(sig.anchor[i]))
                            entry_tp = min(entry_price * (1.0 - 1.2 * rt_rate), raw_tp)

                    entry_z = float(sig.comp_z[i])
                    entry_vr = float(sig.vol_ratio[i])
                    entry_reg = float(sig.regime_score[i])
                    entry_pre_reg = "BULL" if entry_reg >= 0.30 else ("BEAR" if entry_reg <= -0.30 else "RANGE")
                    entry_sig_idx = i
                    trade_hi = float(sig.high[i + 1])
                    trade_lo = float(sig.low[i + 1])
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
    )
    lifecycle = {
        "enabled": use_cb,
        "LONG_T": {
            "status": dir_cb[1]["status"],
            "trips": dir_cb[1]["trips"],
            "recoveries": dir_cb[1]["recoveries"],
            "shadow_trades": sum(1 for t in shadow_trades if t.direction == "LONG_T"),
            "shadow_pnl_rmb": dir_cb[1]["shadow_pnl_rmb"],
        },
        "SHORT_T": {
            "status": dir_cb[-1]["status"],
            "trips": dir_cb[-1]["trips"],
            "recoveries": dir_cb[-1]["recoveries"],
            "shadow_trades": sum(1 for t in shadow_trades if t.direction == "SHORT_T"),
            "shadow_pnl_rmb": dir_cb[-1]["shadow_pnl_rmb"],
        },
    }
    return {
        "trades": [t.to_dict() for t in trades],
        "shadow_trades": [t.to_dict() for t in shadow_trades],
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
            "tp_grazed_miss_cnt": 0,
            "tp_post_drawdown_med_pct": 0.0,
            "tp_post_upside_med_pct": 0.0,
            "pre_sl_mfe_med_pct": 0.0,
        },
        "exit_breakdown": {},
        "setup_breakdown": {},
        "direction_breakdown": {},
        "pre_regime_breakdown": {},
        "ex_post_regime_breakdown": {},
        "regime_breakdown": {},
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
) -> Dict[str, Any]:
    """Compute rigorous T+0 performance metrics, drawdown, exit/path attribution, C_T dilution, and regime breakdown."""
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

    # Top 5% profit concentration audit
    pos_pnls = sorted([float(t.net_pnl_rmb) for t in trades if t.net_pnl_rmb > 0], reverse=True)
    top_k = max(1, int(np.ceil(total_trades * 0.05))) if total_trades > 0 else 0
    top5_sum = float(sum(pos_pnls[:top_k])) if pos_pnls else 0.0
    top5_conc_pct = (top5_sum / gross_win) * 100.0 if gross_win > 1e-6 else 0.0
    top5_vs_net_pct = (top5_sum / net_rmb) * 100.0 if net_rmb > 1e-6 else 0.0

    # Complete trade path audit metrics
    tp_trades = [t for t in trades if t.exit_reason == "TAKE_PROFIT"]
    sl_trades = [t for t in trades if t.exit_reason == "HARD_STOP"]
    other_cnt = sum(1 for t in trades if t.exit_reason in ("TIME_STOP", "EOD_FLATTEN", "OPPOSITE_SIG"))
    path_audit = {
        "tp_touched_pct": round((sum(1 for t in trades if t.tp_touched) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "tp_first_pct": round((len(tp_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "sl_first_pct": round((len(sl_trades) / total_trades) * 100.0, 1) if total_trades else 0.0,
        "time_or_eod_pct": round((other_cnt / total_trades) * 100.0, 1) if total_trades else 0.0,
        "same_bar_conflict_cnt": int(sum(1 for t in trades if t.same_bar_conflict)),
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
