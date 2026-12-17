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
    const st = r.stress_test || {};
    const ho = r.holdout_summary || {};
    const ds = r.data_snapshot || {};

    const pillsBox = document.getElementById('wfRangePills');
    if (pillsBox) {
      const secTag = ds.sector_method === 'equal_weight' ? '等权板块(无前视)' : (ds.sector_method || '等权');
      pillsBox.innerHTML = [
        r.wf_range ? `<span class="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-800">WF OOS: ${r.wf_range}</span>` : '',
        r.selection_range ? `<span class="px-1.5 py-0.5 rounded bg-slate-950 border border-slate-800">选参窗: ${r.selection_range}</span>` : '',
        r.holdout_range ? `<span class="px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-400/35 text-amber-200">未触碰 Holdout: ${r.holdout_range} (${r.holdout_days || 0}天)</span>` : '',
        `<span class="px-1.5 py-0.5 rounded bg-cyan-500/10 border border-cyan-400/30 text-cyan-200">${secTag} · ${r.n_bars || 0}根</span>`,
      ].join('');
    }

    const netEl = document.getElementById('wfNetPnl');
    netEl.textContent = `¥${Number(oos.net_pnl_rmb || 0).toLocaleString()} (${fmtPct(oos.sleeve_return_pct)})`;
    netEl.className = `num text-base font-bold mt-0.5 ${pctCls(oos.net_pnl_rmb)}`;
    document.getElementById('wfAlphaSub').textContent = `底仓增厚: ${fmtPct(oos.base_alpha_pct)} · 年化 ${fmtPct(oos.annualized_base_alpha_pct)}`;

    document.getElementById('wfWinRate').textContent = `${Number(oos.win_rate_pct || 0).toFixed(1)}% · PF ${Number(oos.profit_factor || 0).toFixed(2)}`;
    document.getElementById('wfTradesSub').textContent = `闭环 ${oos.total_trades || 0} 笔 · 期望 ${fmtPct(oos.expectancy_pct, 3)}/笔`;

    document.getElementById('wfSharpe').textContent = `SR ${Number(oos.sharpe || 0).toFixed(2)} · DD -${Number(oos.max_drawdown_pct || 0).toFixed(2)}%`;
    document.getElementById('wfDdSub').textContent = `总税费 ¥${Number(oos.total_fees_rmb || 0).toLocaleString()} · 板块覆盖 ${r.sector_coverage_pct || 0}%`;

    const bootTitle = document.getElementById('wfBootTitle');
    if (bootTitle && st.block_len) bootTitle.textContent = `${st.block_len}日区块 Bootstrap 压测`;
    document.getElementById('wfBootProb').textContent = `盈利概率 ${Number(st.prob_profit_pct || 0).toFixed(1)}%`;
    document.getElementById('wfBootRange').textContent = `P5 ¥${st.pnl_rmb_p05 || 0} ~ P95 ¥${st.pnl_rmb_p95 || 0} · 连亏≤${st.max_losing_streak_p95 || 0}`;

    const luckEl = document.getElementById('wfLuckRemoved');
    luckEl.textContent = `¥${Number(st.luck_removed_pnl_rmb || 0).toLocaleString()} (PF ${st.luck_removed_pf || 0})`;
    luckEl.className = `num text-base font-bold mt-0.5 ${pctCls(st.luck_removed_pnl_rmb)}`;
    const slip2 = (st.slippage_stress || [])[1];
    document.getElementById('wfSlip2x').textContent = slip2
      ? `2x滑点: ¥${slip2.net_pnl_rmb.toLocaleString()} (胜率 ${slip2.win_rate_pct}%)`
      : '2x滑点: --';

    const hoEl = document.getElementById('wfHoldoutVal');
    const hoSub = document.getElementById('wfHoldoutSub');
    if (hoEl && hoSub) {
      if (ho.holdout_range) {
        hoEl.textContent = `¥${Number(ho.net_pnl_rmb || 0).toLocaleString()} (PF ${ho.profit_factor || 0})`;
        hoEl.className = `num text-base font-bold mt-0.5 ${pctCls(ho.net_pnl_rmb)}`;
        hoSub.textContent = `${ho.total_trades || 0}笔 · 胜率 ${ho.win_rate_pct || 0}% · DD -${ho.max_drawdown_pct || 0}%`;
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
        const d = dirMap[dk] || { trades: 0, win_rate_pct: 0, pf: 0, profit_factor: 0, net_pnl_rmb: 0 };
        return `<div class="flex justify-between py-0.5"><span class="text-amber-200">[独立方向] ${dk}</span><span>${d.trades}笔 · ${d.win_rate_pct}% · PF ${d.profit_factor || 0} · <b class="${pctCls(d.net_pnl_rmb)}">¥${d.net_pnl_rmb}</b></span></div>`;
      })
      .join('');
    document.getElementById('wfRegimeTable').innerHTML = `${preHtml}${expHtml}<div class="pt-1 border-t border-slate-800/70">${dirHtml}</div>`;

    // Slippage, Probability Calibration & Diagnostics
    const diag = oos.diagnostics || {};
    const pc = r.prob_calibration || {};
    const pcBins = (pc.calibration_bins || [])
      .map((b) => `<div class="flex justify-between"><span>${b.label} (预测${b.avg_pred_pct}%)</span><span>实 ${b.real_win_pct}% (${b.trades}笔) · <b class="${pctCls(b.net_pnl_rmb)}">¥${b.net_pnl_rmb}</b></span></div>`)
      .join('');
    const probBlock = pc.oos_trades
      ? `<div class="pt-1 mt-1 border-t border-slate-800/60 space-y-0.5"><div class="text-cyan-300">OOS 逻辑概率校准 (n=${pc.oos_trades} · Brier ${pc.oos_brier} · P≥50%门控Δ <b class="${pctCls(pc.gate_p50_delta_rmb)}">¥${pc.gate_p50_delta_rmb}</b>)</div>${pcBins}</div>`
      : '';
    const slipRows = (st.slippage_stress || [])
      .map((s) => `<div class="flex justify-between"><span>${s.slippage_ticks_per_side} Tick 滑点/边</span><span class="${pctCls(s.net_pnl_rmb)}">¥${s.net_pnl_rmb} (${s.win_rate_pct}%)</span></div>`)
      .join('');
    document.getElementById('wfStressDetails').innerHTML = `
      ${slipRows}
      ${probBlock}
      <div class="pt-1 mt-1 border-t border-slate-800/60 text-slate-400">
        拦截: 飞刀 ${diag.knife || 0} · 板块锁 ${diag.sector || 0} · HS300锁 ${diag.hs300 || 0} · 强趋势锁 ${diag.gap_trend || 0} · MA60 ${diag.ma60 || 0} · 卖飞 ${diag.breakout || 0}
      </div>
    `;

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
