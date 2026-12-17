window.Trainer = (() => {
  let currentRun = null;
  let pollTimer = null;

  function pctCls(v) {
    return v > 0.001 ? 'text-up' : v < -0.001 ? 'text-down' : 'text-slate-300';
  }
  function fmtPct(v, d = 2) {
    return `${v > 0 ? '+' : ''}${Number(v || 0).toFixed(d)}%`;
  }

  async function refreshStatus() {
    const res = await fetch('/api/status');
    const st = await res.json();
    renderCoverage(st.coverage);
    renderHistoryDropdown(st.recent_runs || []);

    const wrap = document.getElementById('trainProgressBarWrap');
    const msg = document.getElementById('trainProgressMsg');
    const pct = document.getElementById('trainProgressPct');

    if (st.backfill.running) {
      wrap.classList.remove('hidden');
      const p = st.backfill.total > 0 ? Math.round((st.backfill.step / st.backfill.total) * 100) : 0;
      msg.textContent = `[数据回补] ${st.backfill.message}`;
      pct.textContent = `${p}%`;
    } else if (st.train.running) {
      wrap.classList.remove('hidden');
      const p = st.train.total > 0 ? Math.round((st.train.step / st.train.total) * 100) : 0;
      msg.textContent = `[Walk-Forward 训练] ${st.train.message}`;
      pct.textContent = `${p}%`;
    } else {
      wrap.classList.add('hidden');
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
        if (st.train.last_run_id && (!currentRun || currentRun.run_id !== st.train.last_run_id)) {
          await loadRun(st.train.last_run_id);
        }
        App.refreshSnapshot();
      }
    }
    return st;
  }

  function renderCoverage(cov) {
    const box = document.getElementById('dbCoveragePills');
    if (!box || !cov) return;
    const items = ['5m', '1m', '1d'].map((tf) => {
      const c = cov[tf] || { bars: 0, days: 0, sector_assets: 0 };
      const col = c.days > 0 ? 'border-cyan-400/35 bg-cyan-500/10 text-cyan-200' : 'border-slate-800 bg-slate-950 text-slate-400';
      return `<span class="px-2 py-0.5 rounded border ${col}">${tf}: <b>${c.days}天</b> (${c.bars}根 · 板块${c.sector_assets}只)</span>`;
    });
    box.innerHTML = items.join('');
    const badge = document.getElementById('archiveBadge');
    if (badge && cov['5m']) {
      badge.textContent = `DB 5m:${cov['5m'].days}天 · 1m:${(cov['1m'] || {}).days || 0}天`;
    }
  }

  function renderHistoryDropdown(runs) {
    const sel = document.getElementById('trainHistorySelect');
    if (!sel) return;
    if (!runs.length) {
      sel.innerHTML = '<option value="">暂无历史训练</option>';
      return;
    }
    sel.innerHTML = runs
      .map((r) => `<option value="${r.run_id}" class="bg-slate-950">${r.run_id.slice(0, 18)} (${r.timeframe} · ${r.n_days}天 · OOS ${fmtPct(r.oos_summary.sleeve_return_pct)})</option>`)
      .join('');
    if (currentRun) sel.value = currentRun.run_id;
  }

  async function startBackfill() {
    const months = Number(document.getElementById('backfillMonths').value);
    const res = await fetch('/api/data/backfill', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ months, include_sector_5m: true }),
    });
    const data = await res.json();
    if (!res.ok) return App.toast(data.detail || data.message || '回补启动受阻');
    const label = months === 0 ? '全量真实历史 (2019–至今)' : `近 ${months} 个月`;
    App.toast(data.started ? `已启动 ${label} 分钟线与板块回补...` : data.message);
    ensurePolling();
  }

  async function startTraining() {
    const timeframe = document.getElementById('trainTimeframe').value;
    const lookback_days = Number(document.getElementById('trainLookbackDays').value);
    const n_folds = Number(document.getElementById('trainFolds').value || 5);
    const res = await fetch('/api/train/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ timeframe, lookback_days, n_folds, purge_days: 1 }),
    });
    const data = await res.json();
    if (!res.ok) return App.toast(data.detail || data.message || '训练启动受阻');
    App.toast(data.started ? `已启动 ${timeframe} ${lookback_days === 0 ? '全量历史' : lookback_days + '日'} Walk-Forward + Holdout 压测...` : data.message);
    ensurePolling();
  }

  function ensurePolling() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(refreshStatus, 1000);
    refreshStatus();
  }

  async function loadRun(runId) {
    if (!runId) return;
    const res = await fetch(`/api/train/run/${encodeURIComponent(runId)}`);
    if (!res.ok) return;
    currentRun = await res.json();
    renderRunResult(currentRun);
  }

  function renderRunResult(r) {
    const oos = r.oos_summary || {};
    const oosCb = r.oos_lifecycle_summary || {};
    const st = r.stress_test || {};
    const ho = r.holdout_summary || {};
    const ds = r.data_snapshot || {};
    const hsAudit = ds.hs300_audit || {};
    const isUnblinded = (r.holdout_status || ho.holdout_status) === 'UNBLINDED_USED_HISTORICAL';

    const pillsBox = document.getElementById('wfRangePills');
    if (pillsBox) {
      const secTag = ds.sector_method || '等权板块';
      const hsCov = ds.hs300_coverage_pct != null ? ` · HS300:${ds.hs300_coverage_pct}%` : '';
      const baseShTag = oos.base_shares || ds.base_shares || '--';
      pillsBox.innerHTML = [
        r.wf_range ? `<span class="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-800">WF OOS: ${r.wf_range}</span>` : '',
        r.selection_range ? `<span class="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-800">选参窗: ${r.selection_range}</span>` : '',
        r.holdout_range ? `<span class="px-1.5 py-0.5 rounded ${isUnblinded ? 'bg-rose-500/15 border-rose-400/45 text-rose-200' : 'bg-amber-500/10 border-amber-400/35 text-amber-200'} border">${isUnblinded ? '已揭盲锁定窗' : '未触碰 Holdout'}: ${r.holdout_range} (${r.holdout_days || 0}天)</span>` : '',
        `<span class="px-1.5 py-0.5 rounded bg-cyan-500/10 border border-cyan-400/30 text-cyan-200">${secTag}${hsCov} · 底仓${Number(baseShTag).toLocaleString()}股</span>`,
      ].join('');
    }
    const unbBanner = document.getElementById('wfUnblindedBanner');
    if (unbBanner) {
      if (isUnblinded) {
        unbBanner.textContent = ho.holdout_warning || `⚠️ ${r.holdout_range} 已在既往验证中揭盲，本轮永久冻结禁用于调参或选择阈值，仅作同口径参照。`;
        unbBanner.classList.remove('hidden');
      } else {
        unbBanner.classList.add('hidden');
      }
    }

    const ctVal = Number(oos.ct_rmb_per_share ?? oos.wool_per_share_rmb ?? 0);
    const ctAnn = Number(oos.annualized_ct_rmb_per_share ?? 0);
    const ct100 = Number(oos.ct_per_100_trades_rmb ?? 0);
    const netEl = document.getElementById('wfNetPnl');
    netEl.textContent = `${ctVal >= 0 ? '+' : ''}${ctVal.toFixed(4)} 元/股 (¥${Number(oos.net_pnl_rmb || 0).toLocaleString()})`;
    netEl.className = `num text-base font-bold mt-0.5 ${pctCls(oos.net_pnl_rmb)}`;
    document.getElementById('wfAlphaSub').textContent = `年化 ${ctAnn >= 0 ? '+' : ''}${ctAnn.toFixed(4)}/股 · 每百笔 ${ct100 >= 0 ? '+' : ''}${ct100.toFixed(4)}/股`;

    document.getElementById('wfWinRate').textContent = `${Number(oos.win_rate_pct || 0).toFixed(1)}% · PF ${Number(oos.profit_factor || 0).toFixed(2)}`;
    const top5Conc = oos.top5_profit_concentration_pct != null ? ` · Top5%占盈${oos.top5_profit_concentration_pct}%` : '';
    document.getElementById('wfTradesSub').textContent = `闭环 ${oos.total_trades || 0} 笔 · 期望 ${fmtPct(oos.expectancy_pct, 3)}${top5Conc}`;

    document.getElementById('wfSharpe').textContent = `SR ${Number(oos.sharpe || 0).toFixed(2)} · DD -${Number(oos.max_drawdown_pct || 0).toFixed(2)}%`;
    document.getElementById('wfDdSub').textContent = `总税费 ¥${Number(oos.total_fees_rmb || 0).toLocaleString()} · 板块 ${r.sector_coverage_pct || 0}%`;

    const bootTitle = document.getElementById('wfBootTitle');
    if (bootTitle && st.block_len) bootTitle.textContent = `${st.block_len}日区块 Bootstrap 压测`;
    document.getElementById('wfBootProb').textContent = `盈利概率 ${Number(st.prob_profit_pct || 0).toFixed(1)}%`;
    document.getElementById('wfBootRange').textContent = `P5 ¥${st.pnl_rmb_p05 || 0} ~ P95 ¥${st.pnl_rmb_p95 || 0} · 连亏≤${st.max_losing_streak_p95 || 0}`;

    const luckEl = document.getElementById('wfLuckRemoved');
    luckEl.textContent = `¥${Number(st.luck_removed_pnl_rmb || 0).toLocaleString()} (PF ${st.luck_removed_pf || 0})`;
    luckEl.className = `num text-base font-bold mt-0.5 ${pctCls(st.luck_removed_pnl_rmb)}`;
    const slip2 = (st.slippage_stress || []).find((x) => Number(x.slippage_ticks_per_side) === 2) || (st.slippage_stress || [])[1];
    document.getElementById('wfSlip2x').textContent = slip2
      ? `2x滑点: ¥${slip2.net_pnl_rmb.toLocaleString()} (C_T ${Number(slip2.ct_rmb_per_share || 0).toFixed(4)})`
      : '2x滑点: --';

    const hoTitle = document.getElementById('wfHoldoutTitle');
    if (hoTitle) hoTitle.textContent = isUnblinded ? '已揭盲验证窗 (锁定禁调参)' : '未触碰 Final Holdout 盲测';
    const hoEl = document.getElementById('wfHoldoutVal');
    const hoSub = document.getElementById('wfHoldoutSub');
    if (hoEl && hoSub) {
      if (ho.holdout_range) {
        const hoCt = Number(ho.ct_rmb_per_share ?? ho.wool_per_share_rmb ?? 0);
        hoEl.textContent = `${hoCt >= 0 ? '+' : ''}${hoCt.toFixed(4)}/股 (¥${Number(ho.net_pnl_rmb || 0).toLocaleString()})`;
        hoEl.className = `num text-base font-bold mt-0.5 ${pctCls(ho.net_pnl_rmb)}`;
        hoSub.textContent = `${ho.total_trades || 0}笔 · 胜率 ${ho.win_rate_pct || 0}% · PF ${ho.profit_factor || 0} · DD -${ho.max_drawdown_pct || 0}%`;
      } else {
        hoEl.textContent = '--';
        hoSub.textContent = '旧版运行记录未划分 Holdout';
      }
    }

    Charts.renderWalkForwardChart(r.oos_daily_curve || []);
    Charts.renderConeChart(st.future_cone || null);

    // Pre-Market T-1 Regime (tradeable) vs Ex-Post Close-Open Day Attribution (SMF-P2-05)
    const regNames = { BULL: '上涨 (>+0.3/1%)', RANGE: '震荡', BEAR: '下跌 (<-0.3/1%)' };
    const preMap = oos.pre_regime_breakdown || {};
    const expMap = oos.ex_post_regime_breakdown || oos.regime_breakdown || {};
    const dirMap = oos.direction_breakdown || {};
    const preHtml = ['BULL', 'RANGE', 'BEAR']
      .map((k) => {
        const g = preMap[k] || { trades: 0, win_rate_pct: 0, net_pnl_rmb: 0 };
        return `<div class="flex justify-between py-0.5 border-b border-slate-800/40"><span class="text-cyan-200/90">[T-1盘前] ${regNames[k]}</span><span>${g.trades}笔 · ${g.win_rate_pct}% · <b class="${pctCls(g.net_pnl_rmb)}">¥${g.net_pnl_rmb}</b></span></div>`;
      })
      .join('');
    const expHtml = ['BULL', 'RANGE', 'BEAR']
      .map((k) => {
        const g = expMap[k] || { days: 0, trades: 0, win_rate_pct: 0, net_pnl_rmb: 0 };
        return `<div class="flex justify-between py-0.5 border-b border-slate-800/40 text-slate-400"><span>[事后收盘] ${k} (${g.days}天)</span><span>${g.trades}笔 · ${g.win_rate_pct}% · <b class="${pctCls(g.net_pnl_rmb)}">¥${g.net_pnl_rmb}</b></span></div>`;
      })
      .join('');
    const dirHtml = ['LONG_T', 'SHORT_T']
      .map((dk) => {
        const d = dirMap[dk] || { trades: 0, win_rate_pct: 0, profit_factor: 0, net_pnl_rmb: 0, ct_rmb_per_share: 0 };
        const dCt = Number(d.ct_rmb_per_share || 0);
        return `<div class="flex justify-between py-0.5"><span class="text-amber-200">[独立] ${dk}</span><span>${d.trades}笔 · ${d.win_rate_pct}% · PF ${d.profit_factor || 0} · <b class="${pctCls(d.net_pnl_rmb)}">¥${d.net_pnl_rmb} (${dCt >= 0 ? '+' : ''}${dCt.toFixed(4)}/股)</b></span></div>`;
      })
      .join('');
    document.getElementById('wfRegimeTable').innerHTML = `${preHtml}${expHtml}<div class="pt-1 border-t border-slate-800/70">${dirHtml}</div>`;

    // Slippage, Nested OOS EV Calibration & Diagnostics
    const diag = oos.diagnostics || {};
    const pc = r.prob_calibration || {};
    const evBinsHtml = (pc.ev_bins || pc.calibration_bins || [])
      .map((b) => `<div class="flex justify-between"><span>${b.label} (${b.avg_ev_rmb != null ? 'EV¥' + b.avg_ev_rmb : '预测' + b.avg_pred_pct + '%'})</span><span>实 ${b.real_win_pct}% (${b.trades}笔) · <b class="${pctCls(b.net_pnl_rmb)}">¥${b.net_pnl_rmb}</b></span></div>`)
      .join('');
    const skillStr = pc.brier_skill_pct != null ? ` · Skill ${pc.brier_skill_pct >= 0 ? '+' : ''}${pc.brier_skill_pct}% vs基线${pc.oos_brier_baseline ?? '--'}` : '';
    const nestedStr = pc.gate_nested_ev_delta_rmb != null
      ? `嵌套EVΔ <b class="${pctCls(pc.gate_nested_ev_delta_rmb)}">¥${pc.gate_nested_ev_delta_rmb}</b> (${pc.gate_nested_ev_effective ? '有效' : '未胜基线'})`
      : `P≥50%Δ <b class="${pctCls(pc.gate_p50_delta_rmb)}">¥${pc.gate_p50_delta_rmb}</b>`;
    const probBlock = pc.oos_trades
      ? `<div class="pt-1 mt-1 border-t border-slate-800/60 space-y-0.5"><div class="text-cyan-300">嵌套OOS EV (n=${pc.oos_trades} · Brier ${pc.oos_brier}${skillStr} · ${nestedStr})</div>${evBinsHtml}</div>`
      : '';
    const slipRows = (st.slippage_stress || [])
      .map((s) => `<div class="flex justify-between"><span>${s.slippage_ticks_per_side} Tick/边</span><span class="${pctCls(s.net_pnl_rmb)}">¥${s.net_pnl_rmb} (${s.win_rate_pct}% · C_T ${Number(s.ct_rmb_per_share || 0).toFixed(4)})</span></div>`)
      .join('');
    document.getElementById('wfStressDetails').innerHTML = `
      ${slipRows}
      ${probBlock}
      <div class="pt-1 mt-1 border-t border-slate-800/60 text-slate-400">
        拦截: 飞刀 ${diag.knife || 0} · 板块锁 ${diag.sector || 0} · HS300锁 ${diag.hs300 || 0} · 强趋势锁 ${diag.gap_trend || 0} · MA60 ${diag.ma60 || 0} · 卖飞 ${diag.breakout || 0}
      </div>
    `;

    // Real Execution Matrix (continuous 1.0/1.5/2.0 tick + limit non-fill stress)
    const exBody = document.getElementById('wfExecStressTable');
    if (exBody) {
      const mat = st.execution_matrix || [];
      exBody.innerHTML = mat.length
        ? mat.map((m) => `<tr>
            <td class="py-1 text-slate-200">${m.scenario}${m.tp_grazed_miss_cnt ? ` <span class="text-slate-500">(未成${m.tp_grazed_miss_cnt})</span>` : ''}</td>
            <td class="py-1 text-right">${m.win_rate_pct}% / PF ${m.profit_factor}</td>
            <td class="py-1 text-right ${pctCls(m.ct_rmb_per_share)}">${m.ct_rmb_per_share >= 0 ? '+' : ''}${Number(m.ct_rmb_per_share || 0).toFixed(4)}</td>
            <td class="py-1 text-right ${pctCls(m.net_pnl_rmb)}">¥${m.net_pnl_rmb} / -${m.max_drawdown_pct}%</td>
          </tr>`).join('')
        : '<tr><td colspan="4" class="py-2 text-slate-500 text-center">重新运行训练后生成真实撮合压测矩阵</td></tr>';
    }

    // Path Audit + Independent Circuit-Breaker + Benchmark Proxy Audit Box
    const plBox = document.getElementById('wfPathLifecycleBox');
    if (plBox) {
      const pa = oos.path_audit || ho.path_audit || {};
      const dirOos = pc.directional_oos || {};
      const lOos = dirOos.LONG_T || {};
      const sOos = dirOos.SHORT_T || {};
      const cbDelta = oosCb.total_trades != null
        ? `<div class="flex justify-between py-0.5 border-b border-slate-800/50"><span class="text-amber-200">独立熔断OOS对比</span><span>原 ¥${oos.net_pnl_rmb || 0} (${oos.total_trades || 0}笔) → 熔断后 <b class="${pctCls(oosCb.net_pnl_rmb)}">¥${oosCb.net_pnl_rmb || 0} (${oosCb.total_trades || 0}笔 · DD -${oosCb.max_drawdown_pct || 0}%)</b></span></div>`
        : '';
      const dirEvLine = pc.oos_trades
        ? `<div class="flex justify-between py-0.5 border-b border-slate-800/50"><span class="text-cyan-200">分方向嵌套EVΔ</span><span>正T <b class="${pctCls(lOos.nested_ev_delta_rmb || 0)}">¥${lOos.nested_ev_delta_rmb || 0}</b>(th=${lOos.last_chosen_ev_min_rmb ?? 0}) · 反T <b class="${pctCls(sOos.nested_ev_delta_rmb || 0)}">¥${sOos.nested_ev_delta_rmb || 0}</b>(th=${sOos.last_chosen_ev_min_rmb ?? 0})</span></div>`
        : '';
      const hsLine = hsAudit.total_days
        ? `<div class="text-[9px] text-slate-400 pt-0.5">HS300基准: 指数${hsAudit.index_000300_days || 0}天 + 510300代理${hsAudit.proxy_510300_days || 0}天 + 159919代理${hsAudit.proxy_159919_days || 0}天 (${hsAudit.coverage_pct || 0}%)</div>`
        : '';
      plBox.innerHTML = `
        <div class="flex justify-between py-0.5 border-b border-slate-800/50"><span>路径去向</span><span>TP触及 ${pa.tp_touched_pct ?? '--'}% · TP先盈 ${pa.tp_first_pct ?? '--'}% · SL先损 ${pa.sl_first_pct ?? '--'}% · 时间/收盘 ${pa.time_or_eod_pct ?? '--'}%</span></div>
        <div class="flex justify-between py-0.5 border-b border-slate-800/50"><span>路径极值/冲突</span><span>同bar冲突 ${pa.same_bar_conflict_cnt ?? 0}次 · TP后撤/续涨 ${pa.tp_post_drawdown_med_pct ?? '--'}% / +${pa.tp_post_upside_med_pct ?? '--'}% · SL前浮盈 ${pa.pre_sl_mfe_med_pct ?? '--'}%</span></div>
        ${cbDelta}
        ${dirEvLine}
        <div class="flex justify-between py-0.5 text-slate-400"><span>资金/底仓峰值占用</span><span>资金 ${(ho.peak_capital_utilization_pct ?? oos.peak_capital_utilization_pct ?? 0)}% · 底仓 ${(ho.peak_base_utilization_pct ?? oos.peak_base_utilization_pct ?? 0)}%</span></div>
        ${hsLine}
      `;
    }

    // Pre-Holdout Event Study Table
    const ev = r.event_study || {};
    const evBody = document.getElementById('wfEventStudyTable');
    if (evBody) {
      const evEntries = [
        ...Object.entries(ev.setups || {}),
        ...Object.entries(ev.directions || {}).map(([k, v]) => [`[汇总] ${k}`, v]),
      ];
      evBody.innerHTML = evEntries.length
        ? evEntries.map(([k, v]) => `<tr>
            <td class="py-1 text-slate-200">${k}</td>
            <td class="py-1 text-right">${v.trades || 0}${v.active_days ? ` (${v.active_days}d)` : ''}</td>
            <td class="py-1 text-right">${v.win_rate_pct || 0}% / ${v.tp_first_pct ?? '--'}%</td>
            <td class="py-1 text-right text-slate-300">${v.mfe_med_pct ?? '--'} / ${v.mae_med_pct ?? '--'}</td>
            <td class="py-1 text-right font-semibold ${pctCls(v.net_pnl_rmb)}">¥${v.net_pnl_rmb || 0}</td>
          </tr>`).join('')
        : '<tr><td colspan="5" class="py-2 text-slate-500 text-center">无事件研究记录</td></tr>';
    }

    // Factor Ablation Table
    const abBody = document.getElementById('wfAblationTable');
    if (abBody) {
      const abRows = r.factor_ablation || [];
      abBody.innerHTML = abRows.length
        ? abRows.map((a) => `<tr>
            <td class="py-1 text-slate-200">${a.stage}</td>
            <td class="py-1 text-right">${a.trades} / ${a.win_rate_pct}%</td>
            <td class="py-1 text-right">${a.profit_factor} / -${a.max_drawdown_pct}%</td>
            <td class="py-1 text-right font-semibold ${pctCls(a.net_pnl_rmb)}">¥${a.net_pnl_rmb} <span class="text-[9px] text-slate-400">(${a.delta_pnl_rmb >= 0 ? '+' : ''}¥${a.delta_pnl_rmb})</span></td>
          </tr>`).join('')
        : '<tr><td colspan="4" class="py-2 text-slate-500 text-center">无消融对照记录</td></tr>';
    }

    // Top 5 Plateaus
    document.getElementById('wfPlateauTable').innerHTML = (r.top_plateaus || [])
      .map((p) => {
        const pm = p.params;
        const sm = p.summary;
        return `<tr class="hover:bg-slate-800/40 ${p.rank === 1 ? 'bg-amber-500/10' : ''}">
          <td class="py-1.5 font-bold ${p.rank === 1 ? 'text-amber-300' : 'text-slate-500'}">${p.rank}</td>
          <td class="py-1.5 text-slate-200">-${pm.exhaust_drop_3d_pct}/+${pm.surge_up_1d_pct}/+${pm.gap_fade_pct} · ${pm.tp_long_pct ?? 1.3}/${pm.tp_surge_pct ?? 0.9}/${pm.tp_short_pct}/${pm.sl_pct}</td>
          <td class="py-1.5 text-right text-cyan-300">${p.plateau_score.toFixed(2)} <span class="text-slate-500 text-[9px]">(邻${p.neighbor_mean_score.toFixed(2)})</span></td>
          <td class="py-1.5 text-right text-slate-300">${sm.win_rate_pct}% (${sm.total_trades})</td>
          <td class="py-1.5 text-right"><button onclick="Trainer.deployRank(${p.rank})" class="px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/35 border border-emerald-400/40 text-emerald-200 text-[10px]">部署</button></td>
        </tr>`;
      })
      .join('');

    // Folds
    document.getElementById('wfFoldsTable').innerHTML = (r.folds || [])
      .map((f) => {
        const sp = f.selected_params;
        const os = f.oos_summary;
        return `<tr class="hover:bg-slate-800/40">
          <td class="py-1.5 text-cyan-300">F${f.fold}</td>
          <td class="py-1.5 text-slate-300">${f.oos_range} (${f.oos_days}天)</td>
          <td class="py-1.5 text-right text-slate-400">-${sp.exhaust_drop_3d_pct}/+${sp.surge_up_1d_pct}/+${sp.gap_fade_pct}</td>
          <td class="py-1.5 text-right font-semibold ${pctCls(os.net_pnl_rmb)}">¥${os.net_pnl_rmb}</td>
          <td class="py-1.5 text-right text-slate-300">${os.win_rate_pct}% (${os.total_trades})</td>
        </tr>`;
      })
      .join('');
  }

  async function deployRank(rank) {
    if (!currentRun) return App.toast('请先完成或选择一次 Walk-Forward 训练');
    const res = await fetch('/api/train/deploy', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: currentRun.run_id, rank }),
    });
    if (!res.ok) return App.toast('部署失败');
    const data = await res.json();
    App.applySnapshot(data.snapshot);
    App.toast(`已将高原第 ${rank} 名参数部署到实盘指挥台 (${currentRun.run_id})`);
    App.switchTab('live');
  }

  async function init() {
    const st = await refreshStatus();
    if ((st.recent_runs || []).length > 0 && !currentRun) {
      await loadRun(st.recent_runs[0].run_id);
    }
    if (st.backfill.running || st.train.running) ensurePolling();
  }

  return { init, refreshStatus, renderCoverage, startBackfill, startTraining, loadRun, deployRank };
})();
