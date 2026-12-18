/* C99 Multi-Experiment 400k-Trial T+0 Monte Carlo Engine (fixed-%, time-stop, ATR-adaptive, 24-rule catalog). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    int32_t trial_id;
    int32_t exp_id;          /* 1..4 */
    int32_t ctx_id;
    int32_t direction;       /* +1 = LONG_T, -1 = REVERSE_T */
    int32_t entry_mode;      /* 0=MARKET_REF, 1=VWAP_LIMIT, 2=LOCAL_EXTREME_LIMIT, 3=OFFSET_LIMIT */
    int32_t entry_ttl_bars;  /* 1..4 */
    int32_t horizon_idx;     /* 0=14:30, 1=14:40, 2=14:50 */
    int32_t min_hm_min;      /* hh*60+mm */
    int32_t max_hm_min;      /* hh*60+mm */
    int32_t event_rule;      /* 0..23 */
    int32_t use_guard;       /* 0/1 */
    int32_t regime_filter;   /* 0=all, 1=trend_aligned, 2=range_only, 3=exclude_strong_adverse */
    int32_t max_hold_bars;   /* 0=until cut_pos, >0 = fill_bar + max_hold_bars */
    int32_t barrier_mode;    /* 0=fixed_pct, 1=atr_scaled_mult */
    double target_param;     /* fixed % or ATR mult */
    double stop_param;       /* fixed % or ATR mult */
    double offset_param;     /* fixed % or ATR mult */
    double th1;
    double th2;
    double th3;
} TrialSpec4;

typedef struct {
    int32_t trial_id;
    int32_t exp_id;
    int32_t cost_invalid;
    int32_t n_submitted;
    int32_t n_filled;
    int32_t n_tp_first;
    double net_pnl_rmb;
    double profit_factor;
    double top5_trimmed_pf;
    double max_dd_rmb;
    double max_dd_base_pct;
    double best_day_rmb;
    double best_day_share_pct;
    double sharpe_ann;
    double stock_corr;
    double h1_pnl_rmb;
    double h2_pnl_rmb;
    double robust_score;
} TrialResult4;

static int cmp_double_desc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return 1;
    if (da > db) return -1;
    return 0;
}

static inline double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline double quantize_order_price(double price, int is_buy, double tick, int dec_mult, int is_limit) {
    double steps = price / tick;
    const double eps = 1e-7;
    int use_floor = (is_limit && is_buy) || (!is_limit && !is_buy);
    long q_steps = use_floor ? (long)floor(steps + eps) : (long)ceil(steps - eps);
    if (q_steps < 1) q_steps = 1;
    return round((q_steps * tick) * dec_mult) / (double)dec_mult;
}

static inline double quantize_in_qfq_space(double raw_qfq, int is_buy, double tick, int dec_mult, double nom_ratio, int is_limit) {
    double ratio = nom_ratio > 0.5 ? nom_ratio : 0.5;
    double nom_q = quantize_order_price(raw_qfq * ratio, is_buy, tick, dec_mult, is_limit);
    return nom_q / ratio;
}

static inline double compute_leg_cost_rate_nominal(
    double qfq_px, int is_sell, double nom_ratio, int apply_slippage,
    double slip_ticks, double tick, double t_shares,
    double stamp_bps, double transfer_bps, double comm_bps, double min_comm, int ignore_all
) {
    if (!isfinite(qfq_px) || qfq_px <= 0.0) return 0.0;
    double ratio = nom_ratio > 0.5 ? nom_ratio : 0.5;
    double nom_px = qfq_px * ratio;
    double slip_rate = apply_slippage ? ((slip_ticks * tick) / nom_px) : 0.0;
    if (ignore_all) return slip_rate;
    double notional = nom_px * t_shares;
    double comm = notional * comm_bps / 10000.0;
    if (min_comm > comm) comm = min_comm;
    double transfer = notional * transfer_bps / 10000.0;
    double stamp = is_sell ? (notional * stamp_bps / 10000.0) : 0.0;
    return ((comm + transfer + stamp) / notional) + slip_rate;
}

static inline double calc_conditional_net_pct(
    double entry_qfq, double exit_qfq, int dir, double nom_ratio,
    int entry_slip, int exit_slip, double slip_ticks, double tick, double t_shares,
    double stamp_bps, double transfer_bps, double comm_bps, double min_comm, int ignore_all
) {
    if (entry_qfq <= 0.0 || exit_qfq <= 0.0) return 0.0;
    double c_in, c_out, gross;
    if (dir == 1) {
        c_in = compute_leg_cost_rate_nominal(entry_qfq, 0, nom_ratio, entry_slip, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all) * entry_qfq;
        c_out = compute_leg_cost_rate_nominal(exit_qfq, 1, nom_ratio, exit_slip, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all) * exit_qfq;
        gross = exit_qfq - entry_qfq;
    } else {
        c_in = compute_leg_cost_rate_nominal(entry_qfq, 1, nom_ratio, entry_slip, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all) * entry_qfq;
        c_out = compute_leg_cost_rate_nominal(exit_qfq, 0, nom_ratio, exit_slip, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all) * exit_qfq;
        gross = entry_qfq - exit_qfq;
    }
    return ((gross - c_in - c_out) / entry_qfq) * 100.0;
}

static inline int compute_exit_barriers(
    double entry_qfq, double tp_pct, double sl_pct, int dir, double nom_ratio, int is_passive,
    double slip_ticks, double tick, int dec_mult, double t_shares,
    double stamp_bps, double transfer_bps, double comm_bps, double min_comm, int ignore_all,
    double *out_tp, double *out_sl
) {
    double ratio = nom_ratio > 0.5 ? nom_ratio : 0.5;
    double rt_rate =
        compute_leg_cost_rate_nominal(entry_qfq, (dir == -1), ratio, !is_passive, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all) +
        compute_leg_cost_rate_nominal(entry_qfq, (dir == 1), ratio, 1, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all);
    if ((sl_pct / 100.0) <= rt_rate + 1e-9) return 0;

    double eff_tick = tick / ratio;
    if (dir == 1) {
        double raw_tp = entry_qfq * (1.0 + tp_pct / 100.0 + rt_rate);
        double raw_sl = entry_qfq * (1.0 - sl_pct / 100.0 + rt_rate);
        double tp_px = quantize_in_qfq_space(raw_tp, 0, tick, dec_mult, ratio, 1);
        double sl_px = quantize_in_qfq_space(raw_sl, 0, tick, dec_mult, ratio, 0);
        if (tp_px <= entry_qfq + 0.25 * eff_tick || sl_px >= entry_qfq - 0.25 * eff_tick) return 0;
        *out_tp = tp_px;
        *out_sl = sl_px;
    } else {
        double raw_tp = entry_qfq * (1.0 - tp_pct / 100.0 - rt_rate);
        double raw_sl = entry_qfq * (1.0 + sl_pct / 100.0 - rt_rate);
        double tp_px = quantize_in_qfq_space(raw_tp, 1, tick, dec_mult, ratio, 1);
        double sl_px = quantize_in_qfq_space(raw_sl, 1, tick, dec_mult, ratio, 0);
        if (tp_px >= entry_qfq - 0.25 * eff_tick || sl_px <= entry_qfq + 0.25 * eff_tick || tp_px <= eff_tick) return 0;
        *out_tp = tp_px;
        *out_sl = sl_px;
    }
    return 1;
}

void eval_batch_mc4(
    int32_t n_specs,
    const TrialSpec4 *specs,
    TrialResult4 *results,
    int32_t n_days,
    int32_t total_bars,
    const int32_t *day_start,
    const int32_t *day_cut,
    const double *day_nom_ratio,
    const double *day_stock_ret,
    const double *opens,
    const double *highs,
    const double *lows,
    const double *closes,
    const double *vwaps,
    const double *roll_lo,
    const double *roll_hi,
    const int32_t *hm_min,
    const int32_t *day_bar_cnt,
    const double *gap_pct,
    const double *prev_ret_1,
    const double *prev_ret_3,
    const double *from_open,
    const double *ret_1,
    const double *vwap_dist,
    const double *reg_score,
    const double *clv,
    const double *vol_ratio,
    const double *sec_ret,
    const double *rsi14_prev,
    const double *bias20_prev,
    const double *vwap_slope_6,
    const uint8_t *ma60_shield,
    const uint8_t *gap_fb,
    const uint8_t *higher_low,
    const uint8_t *vwap_reclaim,
    const uint8_t *down_vol_exh,
    int32_t n_ctx,
    const double *ctx_sec_div_z,
    const double *ctx_comp_z,
    const double *ctx_zj_vs_sec,
    const double *ctx_atr_pct,
    const uint8_t *ctx_sec_avail,
    const uint8_t *ctx_brk_lock,
    const uint8_t *ctx_knife_lock,
    const uint8_t *queue_pass,
    double tick,
    int32_t dec_mult,
    double slip_ticks,
    double t_shares,
    double stamp_bps,
    double transfer_bps,
    double comm_bps,
    double min_comm,
    int32_t ignore_all,
    int32_t fill_realism_cons,
    double ref_cap_rmb
) {
    double *daily_pnls = (double *)malloc((size_t)n_days * sizeof(double));
    double *trade_pnls = (double *)malloc((size_t)total_bars * sizeof(double));
    if (!daily_pnls || !trade_pnls) {
        free(daily_pnls);
        free(trade_pnls);
        return;
    }

    for (int32_t s = 0; s < n_specs; ++s) {
        TrialSpec4 sp = specs[s];
        int32_t c_id = sp.ctx_id;
        if (c_id < 0 || c_id >= n_ctx) c_id = 0;
        const size_t c_off = (size_t)c_id * (size_t)total_bars;
        const double *sec_div_z = ctx_sec_div_z + c_off;
        const double *comp_z = ctx_comp_z + c_off;
        const double *zj_vs_sec = ctx_zj_vs_sec + c_off;
        const double *atr_pct = ctx_atr_pct + c_off;
        const uint8_t *sec_avail = ctx_sec_avail + c_off;
        const uint8_t *brk_lock = ctx_brk_lock + c_off;
        const uint8_t *knife_lock = ctx_knife_lock + c_off;

        int dir = sp.direction;
        int em = sp.entry_mode;
        int is_passive = (em != 0);
        int side_buy_entry = (dir == 1);

        int32_t n_submitted = 0, n_filled = 0, n_tp = 0;
        int cost_invalid = 0;

        for (int32_t d = 0; d < n_days; ++d) {
            int32_t cut_pos = day_cut[d * 3 + sp.horizon_idx];
            if (cut_pos < 0) { daily_pnls[d] = 0.0; continue; }
            int32_t d_st = day_start[d];
            double nom_ratio = day_nom_ratio[d];
            double ratio_safe = nom_ratio > 0.5 ? nom_ratio : 0.5;
            double eff_tick = tick / ratio_safe;
            double pen_req = fill_realism_cons ? eff_tick : 0.0;

            if (sp.barrier_mode == 0) {
                double tmp_tp, tmp_sl;
                if (!compute_exit_barriers(closes[d_st], sp.target_param, sp.stop_param, dir, ratio_safe, is_passive,
                                           slip_ticks, tick, dec_mult, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all,
                                           &tmp_tp, &tmp_sl)) {
                    cost_invalid = 1;
                    break;
                }
            }

            double rs0 = reg_score[d_st];
            if (sp.regime_filter == 1) {
                if (dir == 1 && rs0 < -0.10) { daily_pnls[d] = 0.0; continue; }
                if (dir == -1 && rs0 > 0.10) { daily_pnls[d] = 0.0; continue; }
            } else if (sp.regime_filter == 2) {
                if (fabs(rs0) > 0.35) { daily_pnls[d] = 0.0; continue; }
            } else if (sp.regime_filter == 3) {
                if (dir == -1 && rs0 >= 0.45) { daily_pnls[d] = 0.0; continue; }
                if (dir == 1 && rs0 <= -0.45) { daily_pnls[d] = 0.0; continue; }
            }

            int32_t cut_hm = hm_min[d_st + cut_pos];
            int32_t free_li = -1;
            double day_rmb = 0.0;
            int32_t max_li = cut_pos - 1;

            for (int32_t li = 0; li < max_li; ++li) {
                if (li < free_li) continue;
                int32_t g_i = d_st + li;
                if (day_bar_cnt[g_i] < 3) continue;
                int32_t hmv = hm_min[g_i];
                if (hmv < sp.min_hm_min || hmv >= sp.max_hm_min || hmv >= cut_hm) continue;

                int trig = 0;
                double th1 = sp.th1, th2 = sp.th2, th3 = sp.th3;
                int ug = sp.use_guard, rule = sp.event_rule;
                double p1 = prev_ret_1[g_i], p3 = prev_ret_3[g_i];

                if (dir == -1) {
                    if (rule == 0) { /* GAPFADE_LEGACY */
                        trig = (gap_pct[g_i] >= th1) && (vwap_dist[g_i] < th2) && (ret_1[g_i] < -0.05) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 1) { /* GAPFADE_FB */
                        trig = (gap_pct[g_i] >= th1) && gap_fb[g_i] && (!ug || !brk_lock[g_i]);
                    } else if (rule == 2) { /* SURGE_S */
                        trig = (!isnan(p1)) && (p1 >= th1) && (from_open[g_i] >= th2) && (ret_1[g_i] < -0.08) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 3) { /* SECTOR_DIV */
                        trig = sec_avail[g_i] && (sec_div_z[g_i] >= th1) && (zj_vs_sec[g_i] >= th2) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 4) { /* MULTI_DAY_RUNUP_S */
                        trig = (!isnan(p3)) && (p3 >= th1) && (comp_z[g_i] >= th2) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 5) { /* RUNUP3D_UPPER_WICK_S */
                        trig = (!isnan(p3)) && (p3 >= th1) && (vwap_dist[g_i] >= th2) && (clv[g_i] <= 0.40) && (ret_1[g_i] < 0.0) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 6) { /* RUNUP3D_SECTOR_DIV_S */
                        trig = (!isnan(p3)) && (p3 >= th1) && sec_avail[g_i] && (sec_div_z[g_i] >= th2) && (zj_vs_sec[g_i] > th3) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 7) { /* DOUBLE_SURGE_PULLBACK_S */
                        trig = (!isnan(p3)) && (!isnan(p1)) && (p3 >= th1) && (p1 >= th2) && (vwap_dist[g_i] >= th3) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 8) { /* VOL_CLIMAX_HIGH_S */
                        trig = (vol_ratio[g_i] >= th1) && (comp_z[g_i] >= th2) && (clv[g_i] <= 0.48) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 9) { /* T1_OVERBOUGHT_RSI_S */
                        double r14 = rsi14_prev[g_i];
                        trig = (!isnan(r14)) && (r14 >= th1) && (comp_z[g_i] >= th2) && (vwap_dist[g_i] >= th3) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 10) { /* AFTERNOON_FADE_S */
                        trig = (hmv >= 780) && (from_open[g_i] >= th1) && (comp_z[g_i] >= th2) && (vwap_slope_6[g_i] <= 0.12) && (!ug || !brk_lock[g_i]);
                    } else if (rule == 11) { /* GAP_SECTOR_TRAP_S */
                        trig = sec_avail[g_i] && (gap_pct[g_i] >= th1) && ((gap_pct[g_i] - sec_ret[g_i]) >= th2) && (clv[g_i] <= 0.50) && (!ug || !brk_lock[g_i]);
                    } else { /* ALL_BARS_S */
                        trig = (!ug || !brk_lock[g_i]);
                    }
                } else {
                    if (rule == 13) { /* EXHAUST_L */
                        trig = (!isnan(p3)) && (p3 <= -th1) && (from_open[g_i] <= -th2) && (ret_1[g_i] > 0.03) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                    } else if (rule == 14) { /* EXHAUST_REVERSAL_L */
                        trig = (!isnan(p3)) && (p3 <= -th1) && higher_low[g_i] && vwap_reclaim[g_i] && (!ug || !knife_lock[g_i]);
                    } else if (rule == 15) { /* SECTOR_DIV_L */
                        trig = sec_avail[g_i] && (sec_div_z[g_i] <= -th1) && (zj_vs_sec[g_i] <= -th2) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                    } else if (rule == 16) { /* BULL_TREND_1D_DIP_L */
                        trig = (!isnan(p1)) && (rs0 >= th1) && (p1 <= -th2) && (comp_z[g_i] <= -th3) && (!ug || !knife_lock[g_i]);
                    } else if (rule == 17) { /* BULL_BIAS_INTRADAY_DIP_L */
                        double b20 = bias20_prev[g_i];
                        trig = (!isnan(b20)) && (b20 >= th1) && (vwap_dist[g_i] <= -th2) && higher_low[g_i] && (!ug || !knife_lock[g_i]);
                    } else if (rule == 18) { /* DIP3D_SECTOR_LEAD_L */
                        trig = (!isnan(p3)) && (p3 <= -th1) && sec_avail[g_i] && (zj_vs_sec[g_i] >= th2) && (vwap_dist[g_i] <= th3) && (!ug || !knife_lock[g_i]);
                    } else if (rule == 19) { /* LOWER_WICK_ABSORB_L */
                        trig = (comp_z[g_i] <= -th1) && (clv[g_i] >= 0.62) && (vol_ratio[g_i] >= th2) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                    } else if (rule == 20) { /* OVERSOLD_RSI_REBOUND_L */
                        double r14 = rsi14_prev[g_i];
                        trig = (!isnan(r14)) && (r14 <= th1) && (comp_z[g_i] <= -th2) && (ret_1[g_i] > 0.03) && (!ug || !knife_lock[g_i]);
                    } else if (rule == 21) { /* GAP_DOWN_RECLAIM_L */
                        trig = (gap_pct[g_i] <= -th1) && (vwap_dist[g_i] >= th2) && (ret_1[g_i] > 0.04) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                    } else if (rule == 22) { /* DROP3D_VOL_EXHAUST_L */
                        trig = (!isnan(p3)) && (p3 <= -th1) && (comp_z[g_i] <= -th2) && down_vol_exh[g_i] && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                    } else { /* ALL_BARS_L */
                        trig = (!ug || !knife_lock[g_i]);
                    }
                }
                if (!trig) continue;

                double tp_eff = sp.target_param;
                double sl_eff = sp.stop_param;
                double off_eff = sp.offset_param;
                if (sp.barrier_mode == 1) {
                    double a_p = atr_pct[g_i];
                    if (a_p < 0.05) a_p = 0.25;
                    tp_eff = clamp_d(sp.target_param * a_p, 0.30, 3.00);
                    sl_eff = clamp_d(sp.stop_param * a_p, 0.35, 3.20);
                    off_eff = clamp_d(sp.offset_param * a_p, 0.05, 1.20);
                }

                double c_t = closes[g_i];
                double raw_px;
                if (em == 0) raw_px = c_t;
                else if (em == 1) raw_px = (dir == 1) ? fmin(c_t, vwaps[g_i]) : fmax(c_t, vwaps[g_i]);
                else if (em == 2) raw_px = (dir == 1) ? roll_lo[g_i] : roll_hi[g_i];
                else raw_px = (dir == 1) ? c_t * (1.0 - off_eff / 100.0) : c_t * (1.0 + off_eff / 100.0);

                double limit_px = quantize_in_qfq_space(raw_px, side_buy_entry, tick, dec_mult, ratio_safe, is_passive);

                int filled = 0;
                int32_t fill_bar = -1;
                double fill_px = 0.0;
                int32_t default_unfill_exit = (li + sp.entry_ttl_bars < cut_pos) ? (li + sp.entry_ttl_bars) : cut_pos;

                if (em == 0) {
                    int32_t f_idx = li + 1;
                    if (f_idx >= cut_pos) continue;
                    double op = opens[d_st + f_idx];
                    double slip_amt = slip_ticks * eff_tick;
                    fill_px = (dir == 1) ? (op + slip_amt) : fmax(eff_tick, op - slip_amt);
                    fill_bar = f_idx;
                    filled = 1;
                } else {
                    int32_t max_wait = li + sp.entry_ttl_bars;
                    if (max_wait > cut_pos - 1) max_wait = cut_pos - 1;
                    for (int32_t k = li + 1; k <= max_wait; ++k) {
                        int32_t gk = d_st + k;
                        double op_k = opens[gk], hi_k = highs[gk], lo_k = lows[gk];
                        int32_t q_off = (k - li) - 1;
                        uint8_t q_ok = queue_pass[((size_t)g_i * 3 + (size_t)(em - 1)) * 4 + (size_t)q_off];
                        if (dir == 1) {
                            if (op_k <= limit_px) { fill_px = op_k; fill_bar = k; filled = 1; break; }
                            if (lo_k <= limit_px - pen_req || (fill_realism_cons && lo_k <= limit_px && q_ok)) { fill_px = limit_px; fill_bar = k; filled = 1; break; }
                        } else {
                            if (op_k >= limit_px) { fill_px = op_k; fill_bar = k; filled = 1; break; }
                            if (hi_k >= limit_px + pen_req || (fill_realism_cons && hi_k >= limit_px && q_ok)) { fill_px = limit_px; fill_bar = k; filled = 1; break; }
                        }
                    }
                }

                if (!filled) {
                    n_submitted++;
                    free_li = default_unfill_exit;
                    continue;
                }

                double tp_px = 0.0, sl_px = 0.0;
                if (!compute_exit_barriers(fill_px, tp_eff, sl_eff, dir, ratio_safe, is_passive,
                                           slip_ticks, tick, dec_mult, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all,
                                           &tp_px, &sl_px)) {
                    continue;
                }
                n_submitted++;

                int32_t trade_cut = cut_pos;
                if (sp.max_hold_bars > 0 && (fill_bar + sp.max_hold_bars) < cut_pos) {
                    trade_cut = fill_bar + sp.max_hold_bars;
                }
                int32_t exit_bar = trade_cut;
                double exit_px = closes[d_st + trade_cut];
                int exit_slip = 1;
                int outcome_tp = 0;

                if (em != 0) {
                    int32_t gf = d_st + fill_bar;
                    if ((dir == 1 && lows[gf] <= sl_px) || (dir == -1 && highs[gf] >= sl_px)) {
                        exit_bar = fill_bar; exit_px = sl_px; exit_slip = 1; goto record_fill;
                    }
                }

                int32_t start_tp_bar = (em == 0) ? fill_bar : (fill_bar + 1);
                if (start_tp_bar > trade_cut) {
                    exit_bar = trade_cut; exit_px = closes[d_st + trade_cut]; exit_slip = 1; goto record_fill;
                }

                int32_t t_idx = -1, s_idx = -1;
                for (int32_t b = start_tp_bar; b <= trade_cut; ++b) {
                    int32_t gb = d_st + b;
                    int hit_tp = (dir == 1) ? (highs[gb] >= tp_px + pen_req) : (lows[gb] <= tp_px - pen_req);
                    int hit_sl = (dir == 1) ? (lows[gb] <= sl_px) : (highs[gb] >= sl_px);
                    if (t_idx < 0 && hit_tp) t_idx = b;
                    if (s_idx < 0 && hit_sl) s_idx = b;
                    if (t_idx >= 0 && s_idx >= 0) break;
                }

                if (t_idx >= 0 && (s_idx < 0 || t_idx < s_idx)) {
                    exit_bar = t_idx; exit_px = tp_px; exit_slip = 0; outcome_tp = 1;
                } else if (s_idx >= 0 && (t_idx < 0 || s_idx < t_idx)) {
                    exit_bar = s_idx;
                    double op_s = opens[d_st + s_idx];
                    exit_px = (dir == 1) ? fmin(op_s, sl_px) : fmax(op_s, sl_px);
                    exit_slip = 1;
                } else if (t_idx >= 0 && s_idx == t_idx) {
                    exit_bar = t_idx; exit_px = sl_px; exit_slip = 1;
                }

record_fill:;
                double net_pct = calc_conditional_net_pct(
                    fill_px, exit_px, dir, ratio_safe, !is_passive, exit_slip,
                    slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all
                );
                double tr_rmb = (net_pct / 100.0) * (fill_px * nom_ratio * t_shares);
                day_rmb += tr_rmb;
                if (n_filled < total_bars) trade_pnls[n_filled] = tr_rmb;
                n_filled++;
                if (outcome_tp) n_tp++;
                free_li = exit_bar;
            }
            daily_pnls[d] = day_rmb;
        }

        TrialResult4 res = {0};
        res.trial_id = sp.trial_id;
        res.exp_id = sp.exp_id;
        if (cost_invalid) { res.cost_invalid = 1; results[s] = res; continue; }
        res.n_submitted = n_submitted;
        res.n_filled = n_filled;
        res.n_tp_first = n_tp;

        double net_rmb = 0.0, gw = 0.0, gl = 0.0;
        for (int32_t k = 0; k < n_filled; ++k) {
            double v = trade_pnls[k];
            net_rmb += v;
            if (v > 0.0) gw += v; else gl += fabs(v);
        }
        double pf = (gl > 1e-6) ? (gw / gl) : (gw > 0.0 ? 5.0 : 0.0);
        if (pf > 99.0) pf = 99.0;

        double trimmed_pf = 0.0;
        if (n_filled >= 10) {
            qsort(trade_pnls, (size_t)n_filled, sizeof(double), cmp_double_desc);
            int32_t k_drop = (int32_t)ceil((double)n_filled * 0.05);
            if (k_drop < 1) k_drop = 1;
            int32_t pos_cnt = 0;
            for (int32_t k = 0; k < n_filled; ++k) if (trade_pnls[k] > 0.0) pos_cnt++;
            if (k_drop > pos_cnt) k_drop = pos_cnt;
            double kw = 0.0, kl = 0.0;
            for (int32_t k = k_drop; k < n_filled; ++k) {
                double v = trade_pnls[k];
                if (v > 0.0) kw += v; else kl += fabs(v);
            }
            trimmed_pf = (kl > 1e-6) ? (kw / kl) : (kw > 0.0 ? 5.0 : 0.0);
            if (trimmed_pf > 99.0) trimmed_pf = 99.0;
        }

        double cum = 0.0, peak = 0.0, dd_rmb = 0.0, best_day = 0.0;
        double sum_d = 0.0, sum_d2 = 0.0, sum_s = 0.0, sum_s2 = 0.0, sum_ds = 0.0, h1 = 0.0, h2 = 0.0;
        int32_t half = n_days / 2;
        for (int32_t d = 0; d < n_days; ++d) {
            double dp = daily_pnls[d], sr = day_stock_ret[d];
            cum += dp;
            if (cum > peak) peak = cum;
            double dd = cum - peak;
            if (dd < dd_rmb) dd_rmb = dd;
            if (dp > best_day) best_day = dp;
            if (d < half) h1 += dp; else h2 += dp;
            sum_d += dp; sum_d2 += dp * dp; sum_s += sr; sum_s2 += sr * sr; sum_ds += dp * sr;
        }
        double mean_d = sum_d / (double)n_days;
        double var_d = (sum_d2 - sum_d * mean_d) / (double)(n_days > 1 ? n_days - 1 : 1);
        double std_d = var_d > 1e-18 ? sqrt(var_d) : 0.0;
        double sr_ann = std_d > 1e-9 ? (mean_d / std_d) * sqrt(252.0) : 0.0;
        double var_s = (sum_s2 - sum_s * (sum_s / (double)n_days)) / (double)(n_days > 1 ? n_days - 1 : 1);
        double std_s = var_s > 1e-18 ? sqrt(var_s) : 0.0;
        double cov_ds = (sum_ds - sum_d * (sum_s / (double)n_days)) / (double)(n_days > 1 ? n_days - 1 : 1);
        double corr_ds = (std_d > 1e-9 && std_s > 1e-9) ? (cov_ds / (std_d * std_s)) : 0.0;

        double best_share = (net_rmb > 1e-6 && best_day > 0.0) ? (best_day / net_rmb * 100.0) : -1.0;
        int pos_both = (h1 > 0.0 && h2 > 0.0);
        double pf_clip = clamp_d(pf - 1.0, -1.0, 2.0);
        double tr_clip = clamp_d(trimmed_pf - 1.0, -1.0, 1.5);
        double robust_sc = (net_rmb / 10000.0) + pf_clip * 3.0 + tr_clip * 3.0 + (dd_rmb / 25000.0)
                         + (pos_both ? 1.5 : -1.5)
                         - ((best_share > 0.0 && best_share < 45.0) ? 0.0 : 2.5)
                         - (n_filled >= 60 ? 0.0 : 8.0);

        res.net_pnl_rmb = round(net_rmb * 100.0) / 100.0;
        res.profit_factor = round(pf * 1000.0) / 1000.0;
        res.top5_trimmed_pf = round(trimmed_pf * 1000.0) / 1000.0;
        res.max_dd_rmb = round(dd_rmb * 100.0) / 100.0;
        res.max_dd_base_pct = round((dd_rmb / (ref_cap_rmb > 1.0 ? ref_cap_rmb : 1.0)) * 100000.0) / 1000.0;
        res.best_day_rmb = round(best_day * 100.0) / 100.0;
        res.best_day_share_pct = best_share >= 0.0 ? (round(best_share * 10.0) / 10.0) : -1.0;
        res.sharpe_ann = round(sr_ann * 1000.0) / 1000.0;
        res.stock_corr = round(corr_ds * 1000.0) / 1000.0;
        res.h1_pnl_rmb = round(h1 * 100.0) / 100.0;
        res.h2_pnl_rmb = round(h2 * 100.0) / 100.0;
        res.robust_score = round(robust_sc * 10000.0) / 10000.0;
        results[s] = res;
    }

    free(daily_pnls);
    free(trade_pnls);
}

/* Also export a single-trial daily PnL trace helper for instant CSCV / correlation matrix in C! */
void eval_daily_trace4(
    TrialSpec4 sp,
    int32_t n_days,
    int32_t total_bars,
    const int32_t *day_start,
    const int32_t *day_cut,
    const double *day_nom_ratio,
    const double *opens,
    const double *highs,
    const double *lows,
    const double *closes,
    const double *vwaps,
    const double *roll_lo,
    const double *roll_hi,
    const int32_t *hm_min,
    const int32_t *day_bar_cnt,
    const double *gap_pct,
    const double *prev_ret_1,
    const double *prev_ret_3,
    const double *from_open,
    const double *ret_1,
    const double *vwap_dist,
    const double *reg_score,
    const double *clv,
    const double *vol_ratio,
    const double *sec_ret,
    const double *rsi14_prev,
    const double *bias20_prev,
    const double *vwap_slope_6,
    const uint8_t *ma60_shield,
    const uint8_t *gap_fb,
    const uint8_t *higher_low,
    const uint8_t *vwap_reclaim,
    const uint8_t *down_vol_exh,
    int32_t n_ctx,
    const double *ctx_sec_div_z,
    const double *ctx_comp_z,
    const double *ctx_zj_vs_sec,
    const double *ctx_atr_pct,
    const uint8_t *ctx_sec_avail,
    const uint8_t *ctx_brk_lock,
    const uint8_t *ctx_knife_lock,
    const uint8_t *queue_pass,
    double tick,
    int32_t dec_mult,
    double slip_ticks,
    double t_shares,
    double stamp_bps,
    double transfer_bps,
    double comm_bps,
    double min_comm,
    int32_t ignore_all,
    int32_t fill_realism_cons,
    double *out_daily_pnls
) {
    /* Minimal fast wrapper reusing exact same C rules for daily PnL extraction */
    int32_t c_id = (sp.ctx_id >= 0 && sp.ctx_id < n_ctx) ? sp.ctx_id : 0;
    const size_t c_off = (size_t)c_id * (size_t)total_bars;
    const double *sec_div_z = ctx_sec_div_z + c_off, *comp_z = ctx_comp_z + c_off, *zj_vs_sec = ctx_zj_vs_sec + c_off, *atr_pct = ctx_atr_pct + c_off;
    const uint8_t *sec_avail = ctx_sec_avail + c_off, *brk_lock = ctx_brk_lock + c_off, *knife_lock = ctx_knife_lock + c_off;
    int dir = sp.direction, em = sp.entry_mode, is_passive = (em != 0), side_buy_entry = (dir == 1);

    for (int32_t d = 0; d < n_days; ++d) {
        int32_t cut_pos = day_cut[d * 3 + sp.horizon_idx];
        if (cut_pos < 0) { out_daily_pnls[d] = 0.0; continue; }
        int32_t d_st = day_start[d];
        double nom_ratio = day_nom_ratio[d], ratio_safe = nom_ratio > 0.5 ? nom_ratio : 0.5;
        double eff_tick = tick / ratio_safe, pen_req = fill_realism_cons ? eff_tick : 0.0;
        double rs0 = reg_score[d_st];
        if (sp.regime_filter == 1 && ((dir == 1 && rs0 < -0.10) || (dir == -1 && rs0 > 0.10))) { out_daily_pnls[d] = 0.0; continue; }
        if (sp.regime_filter == 2 && fabs(rs0) > 0.35) { out_daily_pnls[d] = 0.0; continue; }
        if (sp.regime_filter == 3 && ((dir == -1 && rs0 >= 0.45) || (dir == 1 && rs0 <= -0.45))) { out_daily_pnls[d] = 0.0; continue; }

        int32_t cut_hm = hm_min[d_st + cut_pos], free_li = -1, max_li = cut_pos - 1;
        double day_rmb = 0.0;
        for (int32_t li = 0; li < max_li; ++li) {
            if (li < free_li) continue;
            int32_t g_i = d_st + li;
            if (day_bar_cnt[g_i] < 3) continue;
            int32_t hmv = hm_min[g_i];
            if (hmv < sp.min_hm_min || hmv >= sp.max_hm_min || hmv >= cut_hm) continue;
            int trig = 0, ug = sp.use_guard, rule = sp.event_rule;
            double th1 = sp.th1, th2 = sp.th2, th3 = sp.th3, p1 = prev_ret_1[g_i], p3 = prev_ret_3[g_i];
            if (dir == -1) {
                if (rule == 0) trig = (gap_pct[g_i] >= th1) && (vwap_dist[g_i] < th2) && (ret_1[g_i] < -0.05) && (!ug || !brk_lock[g_i]);
                else if (rule == 1) trig = (gap_pct[g_i] >= th1) && gap_fb[g_i] && (!ug || !brk_lock[g_i]);
                else if (rule == 2) trig = (!isnan(p1)) && (p1 >= th1) && (from_open[g_i] >= th2) && (ret_1[g_i] < -0.08) && (!ug || !brk_lock[g_i]);
                else if (rule == 3) trig = sec_avail[g_i] && (sec_div_z[g_i] >= th1) && (zj_vs_sec[g_i] >= th2) && (!ug || !brk_lock[g_i]);
                else if (rule == 4) trig = (!isnan(p3)) && (p3 >= th1) && (comp_z[g_i] >= th2) && (!ug || !brk_lock[g_i]);
                else if (rule == 5) trig = (!isnan(p3)) && (p3 >= th1) && (vwap_dist[g_i] >= th2) && (clv[g_i] <= 0.40) && (ret_1[g_i] < 0.0) && (!ug || !brk_lock[g_i]);
                else if (rule == 6) trig = (!isnan(p3)) && (p3 >= th1) && sec_avail[g_i] && (sec_div_z[g_i] >= th2) && (zj_vs_sec[g_i] > th3) && (!ug || !brk_lock[g_i]);
                else if (rule == 7) trig = (!isnan(p3)) && (!isnan(p1)) && (p3 >= th1) && (p1 >= th2) && (vwap_dist[g_i] >= th3) && (!ug || !brk_lock[g_i]);
                else if (rule == 8) trig = (vol_ratio[g_i] >= th1) && (comp_z[g_i] >= th2) && (clv[g_i] <= 0.48) && (!ug || !brk_lock[g_i]);
                else if (rule == 9) { double r14 = rsi14_prev[g_i]; trig = (!isnan(r14)) && (r14 >= th1) && (comp_z[g_i] >= th2) && (vwap_dist[g_i] >= th3) && (!ug || !brk_lock[g_i]); }
                else if (rule == 10) trig = (hmv >= 780) && (from_open[g_i] >= th1) && (comp_z[g_i] >= th2) && (vwap_slope_6[g_i] <= 0.12) && (!ug || !brk_lock[g_i]);
                else if (rule == 11) trig = sec_avail[g_i] && (gap_pct[g_i] >= th1) && ((gap_pct[g_i] - sec_ret[g_i]) >= th2) && (clv[g_i] <= 0.50) && (!ug || !brk_lock[g_i]);
                else trig = (!ug || !brk_lock[g_i]);
            } else {
                if (rule == 13) trig = (!isnan(p3)) && (p3 <= -th1) && (from_open[g_i] <= -th2) && (ret_1[g_i] > 0.03) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                else if (rule == 14) trig = (!isnan(p3)) && (p3 <= -th1) && higher_low[g_i] && vwap_reclaim[g_i] && (!ug || !knife_lock[g_i]);
                else if (rule == 15) trig = sec_avail[g_i] && (sec_div_z[g_i] <= -th1) && (zj_vs_sec[g_i] <= -th2) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                else if (rule == 16) trig = (!isnan(p1)) && (rs0 >= th1) && (p1 <= -th2) && (comp_z[g_i] <= -th3) && (!ug || !knife_lock[g_i]);
                else if (rule == 17) { double b20 = bias20_prev[g_i]; trig = (!isnan(b20)) && (b20 >= th1) && (vwap_dist[g_i] <= -th2) && higher_low[g_i] && (!ug || !knife_lock[g_i]); }
                else if (rule == 18) trig = (!isnan(p3)) && (p3 <= -th1) && sec_avail[g_i] && (zj_vs_sec[g_i] >= th2) && (vwap_dist[g_i] <= th3) && (!ug || !knife_lock[g_i]);
                else if (rule == 19) trig = (comp_z[g_i] <= -th1) && (clv[g_i] >= 0.62) && (vol_ratio[g_i] >= th2) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                else if (rule == 20) { double r14 = rsi14_prev[g_i]; trig = (!isnan(r14)) && (r14 <= th1) && (comp_z[g_i] <= -th2) && (ret_1[g_i] > 0.03) && (!ug || !knife_lock[g_i]); }
                else if (rule == 21) trig = (gap_pct[g_i] <= -th1) && (vwap_dist[g_i] >= th2) && (ret_1[g_i] > 0.04) && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                else if (rule == 22) trig = (!isnan(p3)) && (p3 <= -th1) && (comp_z[g_i] <= -th2) && down_vol_exh[g_i] && (!ug || (!knife_lock[g_i] && !ma60_shield[g_i]));
                else trig = (!ug || !knife_lock[g_i]);
            }
            if (!trig) continue;

            double tp_eff = sp.target_param, sl_eff = sp.stop_param, off_eff = sp.offset_param;
            if (sp.barrier_mode == 1) {
                double a_p = atr_pct[g_i] < 0.05 ? 0.25 : atr_pct[g_i];
                tp_eff = clamp_d(sp.target_param * a_p, 0.30, 3.00);
                sl_eff = clamp_d(sp.stop_param * a_p, 0.35, 3.20);
                off_eff = clamp_d(sp.offset_param * a_p, 0.05, 1.20);
            }
            double c_t = closes[g_i], raw_px;
            if (em == 0) raw_px = c_t;
            else if (em == 1) raw_px = (dir == 1) ? fmin(c_t, vwaps[g_i]) : fmax(c_t, vwaps[g_i]);
            else if (em == 2) raw_px = (dir == 1) ? roll_lo[g_i] : roll_hi[g_i];
            else raw_px = (dir == 1) ? c_t * (1.0 - off_eff / 100.0) : c_t * (1.0 + off_eff / 100.0);
            double limit_px = quantize_in_qfq_space(raw_px, side_buy_entry, tick, dec_mult, ratio_safe, is_passive);

            int filled = 0; int32_t fill_bar = -1; double fill_px = 0.0;
            int32_t def_ex = (li + sp.entry_ttl_bars < cut_pos) ? (li + sp.entry_ttl_bars) : cut_pos;
            if (em == 0) {
                int32_t f_idx = li + 1; if (f_idx >= cut_pos) continue;
                double op = opens[d_st + f_idx], sa = slip_ticks * eff_tick;
                fill_px = (dir == 1) ? (op + sa) : fmax(eff_tick, op - sa);
                fill_bar = f_idx; filled = 1;
            } else {
                int32_t mw = li + sp.entry_ttl_bars; if (mw > cut_pos - 1) mw = cut_pos - 1;
                for (int32_t k = li + 1; k <= mw; ++k) {
                    int32_t gk = d_st + k;
                    double op_k = opens[gk], hi_k = highs[gk], lo_k = lows[gk];
                    uint8_t q_ok = queue_pass[((size_t)g_i * 3 + (size_t)(em - 1)) * 4 + (size_t)((k - li) - 1)];
                    if (dir == 1) {
                        if (op_k <= limit_px) { fill_px = op_k; fill_bar = k; filled = 1; break; }
                        if (lo_k <= limit_px - pen_req || (fill_realism_cons && lo_k <= limit_px && q_ok)) { fill_px = limit_px; fill_bar = k; filled = 1; break; }
                    } else {
                        if (op_k >= limit_px) { fill_px = op_k; fill_bar = k; filled = 1; break; }
                        if (hi_k >= limit_px + pen_req || (fill_realism_cons && hi_k >= limit_px && q_ok)) { fill_px = limit_px; fill_bar = k; filled = 1; break; }
                    }
                }
            }
            if (!filled) { free_li = def_ex; continue; }
            double tp_px = 0.0, sl_px = 0.0;
            if (!compute_exit_barriers(fill_px, tp_eff, sl_eff, dir, ratio_safe, is_passive, slip_ticks, tick, dec_mult, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all, &tp_px, &sl_px)) continue;
            int32_t tc = cut_pos;
            if (sp.max_hold_bars > 0 && (fill_bar + sp.max_hold_bars) < cut_pos) tc = fill_bar + sp.max_hold_bars;
            int32_t exit_bar = tc; double exit_px = closes[d_st + tc]; int exit_slip = 1;
            if (em != 0 && ((dir == 1 && lows[d_st + fill_bar] <= sl_px) || (dir == -1 && highs[d_st + fill_bar] >= sl_px))) {
                exit_bar = fill_bar; exit_px = sl_px; exit_slip = 1;
            } else {
                int32_t sb = (em == 0) ? fill_bar : (fill_bar + 1);
                if (sb <= tc) {
                    int32_t ti = -1, si = -1;
                    for (int32_t b = sb; b <= tc; ++b) {
                        int32_t gb = d_st + b;
                        if (ti < 0 && ((dir == 1 && highs[gb] >= tp_px + pen_req) || (dir == -1 && lows[gb] <= tp_px - pen_req))) ti = b;
                        if (si < 0 && ((dir == 1 && lows[gb] <= sl_px) || (dir == -1 && highs[gb] >= sl_px))) si = b;
                        if (ti >= 0 && si >= 0) break;
                    }
                    if (ti >= 0 && (si < 0 || ti < si)) { exit_bar = ti; exit_px = tp_px; exit_slip = 0; }
                    else if (si >= 0 && (ti < 0 || si < ti)) { exit_bar = si; double ops = opens[d_st + si]; exit_px = (dir == 1) ? fmin(ops, sl_px) : fmax(ops, sl_px); exit_slip = 1; }
                    else if (ti >= 0 && si == ti) { exit_bar = ti; exit_px = sl_px; exit_slip = 1; }
                }
            }
            double npct = calc_conditional_net_pct(fill_px, exit_px, dir, ratio_safe, !is_passive, exit_slip, slip_ticks, tick, t_shares, stamp_bps, transfer_bps, comm_bps, min_comm, ignore_all);
            day_rmb += (npct / 100.0) * (fill_px * nom_ratio * t_shares);
            free_li = exit_bar;
        }
        out_daily_pnls[d] = day_rmb;
    }
}
