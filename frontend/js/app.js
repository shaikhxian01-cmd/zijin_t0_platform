window.App = (() => {
  let ws = null;
  let activeTab = 'live';
  let currentTf = '1m';
  let configSyncedToForm = false;

  function toast(msg) {
    const box = document.getElementById('toastBox');
    if (!box) return;
    box.textContent = msg;
    box.classList.remove('hidden');
    clearTimeout(box._tid);
    box._tid = setTimeout(() => box.classList.add('hidden'), 3200);
  }

  function pctCls(v) {
    return v > 0.001 ? 'text-up' : v < -0.001 ? 'text-down' : 'text-slate-300';
  }
  function fmtPct(v, d = 2) {
    return `${v > 0 ? '+' : ''}${Number(v || 0).toFixed(d)}%`;
  }

  function switchTab(tab) {
    activeTab = tab;
    ['live', 'train', 'matrix', 'ledger'].forEach((t) => {
      const panel = document.getElementById(`panel${t.charAt(0).toUpperCase() + t.slice(1)}`);
      const btn = document.getElementById(`tabBtn${t.charAt(0).toUpperCase() + t.slice(1)}`);
      if (panel) panel.classList.toggle('hidden', t !== tab);
      if (btn) {
        btn.classList.toggle('active', t === tab);
        btn.classList.toggle('text-slate-400', t !== tab);
      }
    });
    if (tab === 'train') Trainer.refreshStatus();
    if (tab === 'matrix') loadMatrix();
    if (tab === 'ledger') Ledger.load();
    setTimeout(() => Charts.resizeAll(), 25);
  }

  function setVal(id, v) {
    const el = document.getElementById(id);
    if (el) el.value = v;
  }
  function setText(id, v) {
    const el = document.getElementById(id);
    if (el) el.textContent = v;
  }

  function populateConfigForm(cfg) {
    if (!cfg || !cfg.strategy || !cfg.account) return;
    const s = cfg.strategy;
    const a = cfg.account;
    setVal('cfgBaseShares', a.base_shares);
    setVal('cfgTShares', a.t_shares_per_trade);
    setVal('cfgExhaustDrop', s.exhaust_drop_3d_pct);
    setVal('cfgGapFade', s.gap_fade_pct);
    setVal('cfgSurgeUp', s.surge_up_1d_pct);
    setVal('cfgTpShort', s.tp_short_pct);
    setVal('cfgSlPct', s.sl_pct);
    setVal('cfgVolBreak', s.vol_break);
    setVal('cfgFlatMr', s.enable_flat_mr ? 'true' : 'false');
    setText('kpiDeployedTag', cfg.source_run_id ? `已部署 ${cfg.source_run_id.slice(0, 12)}` : '结构化默认');
  }

  async function saveLiveConfig() {
    const strategy = {
      exhaust_drop_3d_pct: Number(document.getElementById('cfgExhaustDrop').value),
      gap_fade_pct: Number(document.getElementById('cfgGapFade').value),
      surge_up_1d_pct: Number(document.getElementById('cfgSurgeUp').value),
      tp_short_pct: Number(document.getElementById('cfgTpShort').value),
      sl_pct: Number(document.getElementById('cfgSlPct').value),
      vol_break: Number(document.getElementById('cfgVolBreak').value),
      enable_flat_mr: document.getElementById('cfgFlatMr').value === 'true',
    };
    const account = {
      base_shares: Number(document.getElementById('cfgBaseShares').value),
      t_shares_per_trade: Number(document.getElementById('cfgTShares').value),
    };
    const res = await fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy, account }),
    });
    if (!res.ok) return toast('参数保存失败，请检查取值范围');
    const data = await res.json();
    configSyncedToForm = false;
    applySnapshot(data.snapshot);
    toast('已保存参数并重新计算实盘信号');
  }

  function applySnapshot(snap) {
    if (!snap) return;
    if (snap.session) {
      document.getElementById('sessionText').textContent = `${snap.session.label} · ${snap.session.hhmm}`;
      const dot = document.getElementById('wsDot');
      dot.className = `pulse-dot ${snap.session.is_live_market ? 'bg-emerald-400' : 'bg-amber-400'}`;
    }
    if (snap.coverage) Trainer.renderCoverage(snap.coverage);
    if (snap.config && !configSyncedToForm) {
      populateConfigForm(snap.config);
      configSyncedToForm = true;
    }

    const reg = snap.daily_regime || { score: 0, label: '--', rsi14: 50, bias_pct: 0 };
    document.getElementById('kpiRegimeLabel').textContent = reg.label;
    document.getElementById('kpiRegimeScore').textContent = `评分 ${reg.score >= 0 ? '+' : ''}${reg.score}`;
    document.getElementById('kpiRegimeRsi').textContent = `RSI ${reg.rsi14} · 20D乖离 ${fmtPct(reg.bias_pct)}`;

    document.getElementById('emptyDataNotice').classList.toggle('hidden', !!snap.has_data);
    if (!snap.has_data || !snap.execution_card) {
      Charts.renderLiveCharts([]);
      return;
    }

    const ec = snap.execution_card;
    document.getElementById('liveModeNote').textContent = `${snap.active_timeframe}${snap.fallback_used ? ' (1m空缺已切5m)' : ''} · ${ec.is_today_live ? '今日实时' : '最近归档 ' + ec.trade_date}`;
    document.getElementById('kpiDateTag').textContent = ec.ts.slice(5);
    document.getElementById('kpiPrice').textContent = ec.last_price.toFixed(2);
    const retEl = document.getElementById('kpiRet');
    retEl.textContent = fmtPct(ec.zijin_ret_pct);
    retEl.className = `num text-xs font-semibold ${pctCls(ec.zijin_ret_pct)}`;

    document.getElementById('kpiVwap').textContent = ec.vwap.toFixed(3);
    document.getElementById('kpiAnchor').textContent = `锚 ${ec.anchor.toFixed(3)}`;
    const anchorGap = ((ec.last_price / ec.anchor) - 1) * 100;
    document.getElementById('kpiAnchorGap').textContent = `偏离 ${fmtPct(anchorGap)}`;

    const spEl = document.getElementById('kpiSectorSpread');
    spEl.textContent = fmtPct(ec.sector_spread_pct);
    spEl.className = `num text-sm font-bold ${pctCls(ec.sector_spread_pct)}`;
    document.getElementById('kpiSectorRaw').textContent = `板块 ${fmtPct(ec.sector_ret_pct)}`;
    document.getElementById('kpiVolRatio').textContent = `ToD量比 ${ec.vol_ratio.toFixed(2)}x`;

    const zEl = document.getElementById('kpiCompZ');
    zEl.textContent = `${ec.comp_z >= 0 ? '+' : ''}${ec.comp_z.toFixed(2)}σ`;
    zEl.className = `num text-sm font-bold ${ec.comp_z <= -ec.buy_thresh ? 'text-up' : ec.comp_z >= ec.sell_thresh ? 'text-down' : 'text-white'}`;
    document.getElementById('kpiThreshRange').textContent = `-${ec.buy_thresh.toFixed(2)} / +${ec.sell_thresh.toFixed(2)}`;
    document.getElementById('kpiEdgeStatus').textContent = `空间 ${ec.current_edge_pct}% / 需 ${ec.min_required_edge_pct}%`;

    const actEl = document.getElementById('kpiActionBadge');
    const reasonMap = {
      SIGNAL: '满足所有风控与成本锁',
      KNIFE_BLOCKED: '◇ 拦截: 放量/连阴飞刀',
      SECTOR_CRASH_LOCK: '◇ 拦截: 金铜板块急跌锁',
      BREAKOUT_LOCKED: '◇ 拦截: 放量突破防卖飞',
      LOW_EDGE: '过滤: 空间不足覆盖成本',
      TIME_GUARD: '过滤: 非做T开仓窗口',
      NONE: '等待极端偏离',
    };
    const setupNames = {
      EXHAUST_L: '连跌修复正T',
      GAPFADE_S: '假高开破VWAP反T',
      SURGE_S: '暴涨冲高回落反T',
      MR_L: '平盘下轨正T',
      MR_S: '平盘上轨反T',
    };
    document.getElementById('kpiReasonText').textContent = ec.setup_type ? (setupNames[ec.setup_type] || ec.setup_type) : (reasonMap[ec.reason] || ec.reason);
    if (ec.action === 'BUY') { actEl.textContent = `▲ ${setupNames[ec.setup_type] || '正T低吸'}`; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-up-soft'; }
    else if (ec.action === 'SELL') { actEl.textContent = `▼ ${setupNames[ec.setup_type] || '反T高抛'}`; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-down-soft'; }
    else if (ec.reason === 'KNIFE_BLOCKED' || ec.reason === 'SECTOR_CRASH_LOCK') { actEl.textContent = '禁止接飞刀'; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-warn-soft'; }
    else { actEl.textContent = '观望'; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-neutral-soft'; }

    // Execution Ladder
    document.getElementById('execLotTag').textContent = `${Number(ec.lot_shares).toLocaleString()} 股/笔`;
    document.getElementById('execLadderGrid').innerHTML = `
      <div class="px-2 py-1 rounded-md bg-cyan-500/8 border border-cyan-500/25">
        <div class="text-[10px] text-cyan-300 font-sans">目标止盈锚 (Anchor)</div>
        <div class="text-xs font-bold text-white">¥${ec.suggested_tp_price.toFixed(3)}</div>
      </div>
      <div class="px-2 py-1 rounded-md bg-amber-500/8 border border-amber-500/25">
        <div class="text-[10px] text-amber-300 font-sans">零佣金成本 (税+滑点)</div>
        <div class="text-xs font-bold text-amber-200">${ec.rt_cost_pct.toFixed(3)}% <span class="text-[10px] font-normal">(¥${ec.est_friction_rmb})</span></div>
      </div>
      <div class="px-2 py-1 rounded-md bg-rose-500/8 border border-rose-500/25">
        <div class="text-[10px] text-rose-300 font-sans">正T保本 / 硬止损</div>
        <div class="text-[11px] font-bold text-white">¥${ec.long_t_breakeven_price.toFixed(3)} <span class="text-rose-300">/ 止¥${ec.long_t_stop_price.toFixed(3)}</span></div>
      </div>
      <div class="px-2 py-1 rounded-md bg-emerald-500/8 border border-emerald-500/25">
        <div class="text-[10px] text-emerald-300 font-sans">反T保本 / 硬止损</div>
        <div class="text-[11px] font-bold text-white">¥${ec.short_t_breakeven_price.toFixed(3)} <span class="text-emerald-300">/ 止¥${ec.short_t_stop_price.toFixed(3)}</span></div>
      </div>
    `;
    document.getElementById('execFrictionNote').textContent =
      `成本安全锁(零佣金)：预期回归空间 ≥ ${ec.min_required_edge_pct.toFixed(3)}% (当前 ${ec.current_edge_pct.toFixed(3)}%)；14:40停开，14:52强平还原底仓`;

    const radarBox = document.getElementById('setupRadarBox');
    if (radarBox) {
      const radar = snap.setup_radar || [];
      radarBox.innerHTML = radar
        .map((item) => {
          const pill = item.armed
            ? '<span class="px-1 py-0.2 rounded bg-amber-500/20 text-amber-300 border border-amber-400/35">就绪</span>'
            : '<span class="px-1 py-0.2 rounded bg-slate-800/80 text-slate-400">待机</span>';
          return `<div class="flex items-center justify-between gap-2"><span class="text-slate-300 font-sans shrink-0">${pill} ${item.name}</span><span class="text-slate-400 truncate">${item.status}</span></div>`;
        })
        .join('');
    }

    // Recent simulation summary box
    const rsim = snap.recent_sim_summary || {};
    document.getElementById('recentLiveSimBox').innerHTML =
      `近 ${rsim.n_days || 0} 日同源T+0闭环: <b>${rsim.total_trades || 0} 笔</b> · 胜率 <b class="text-amber-300">${rsim.win_rate_pct || 0}%</b> · 净盈亏 <b class="${pctCls(rsim.net_pnl_rmb || 0)}">¥${Number(rsim.net_pnl_rmb || 0).toFixed(1)}</b> · 拦截飞刀 ${rsim.knife_blocked || 0} · 板块锁 ${rsim.sector_locked || 0}`;

    // Signal stream
    const sigs = [...(snap.signals || [])].reverse();
    document.getElementById('liveSigCount').textContent = `${sigs.length} 条`;
    document.getElementById('liveSignalStream').innerHTML = sigs.length === 0
      ? '<div class="text-xs text-slate-500 py-4 text-center">近期无极端信号或拦截触发</div>'
      : sigs.slice(0, 30).map((s) => {
          const isBuy = s.action === 'BUY';
          const isSell = s.action === 'SELL';
          const tagCls = isBuy ? 'bg-up-soft' : isSell ? 'bg-down-soft' : 'bg-warn-soft';
          const tagTxt = isBuy ? (setupNames[s.setup_type] || '正T低吸') : isSell ? (setupNames[s.setup_type] || '反T高抛') : s.reason === 'SECTOR_CRASH_LOCK' ? '◇ 板块急跌锁' : s.reason === 'BREAKOUT_LOCKED' ? '◇ 防卖飞锁' : '◇ 防飞刀';
          return `<div class="flex items-center justify-between px-2 py-1 rounded-lg bg-slate-950/65 border border-slate-800/80">
            <div class="flex items-center gap-1.5 min-w-0">
              <span class="px-1 py-0.2 rounded text-[10px] font-bold shrink-0 ${tagCls}">${tagTxt}</span>
              <span class="text-[11px] font-semibold text-slate-100 num shrink-0">${s.ts.slice(5)} ¥${s.close.toFixed(2)}</span>
              <span class="text-[10px] text-slate-400 num truncate">量比${s.vol_ratio.toFixed(1)}x 差${fmtPct(s.sector_ret - s.zijin_ret, 1)}</span>
            </div>
            <div class="num text-[11px] font-bold shrink-0 ${isBuy ? 'text-up' : isSell ? 'text-down' : 'text-amber-300'}">${s.comp_z >= 0 ? '+' : ''}${s.comp_z.toFixed(2)}σ</div>
          </div>`;
        }).join('');

    try {
      Charts.renderLiveCharts(snap.bars || []);
    } catch (e) {
      console.error('Chart render error:', e);
    }
  }

  async function refreshSnapshot() {
    const res = await fetch(`/api/live/snapshot?timeframe=${currentTf}&days=3`);
    if (res.ok) applySnapshot(await res.json());
  }

  async function syncNow() {
    const btn = document.getElementById('btnSyncLive');
    btn.textContent = '同步中...';
    try {
      const res = await fetch(`/api/live/sync?timeframe=${currentTf}&days=3`, { method: 'POST' });
      if (res.ok) {
        const snap = await res.json();
        applySnapshot(snap);
        const sm = snap.sync_meta || {};
        toast(`同步完成: 报价 ${sm.quotes_updated || 0}/22 · 1m ${sm.bars_1m_updated || 0} 根`);
      }
    } finally {
      btn.textContent = '立即同步';
    }
  }

  async function loadMatrix() {
    const res = await fetch('/api/matrix');
    if (!res.ok) return;
    const m = await res.json();
    document.getElementById('matrixPills').innerHTML = `
      <span class="px-2 py-0.5 rounded bg-slate-950 border border-slate-800">紫金 20D: <b class="${pctCls(m.zijin.ret_20_pct)}">${fmtPct(m.zijin.ret_20_pct)}</b></span>
      <span class="px-2 py-0.5 rounded bg-amber-500/10 border border-amber-500/30 text-amber-200">黄金10强: <b>${fmtPct(m.gold_20_pct)}</b></span>
      <span class="px-2 py-0.5 rounded bg-orange-500/10 border border-orange-500/30 text-orange-200">铜业10强: <b>${fmtPct(m.copper_20_pct)}</b></span>
      <span class="px-2 py-0.5 rounded bg-cyan-500/10 border border-cyan-500/30 text-cyan-200">合成基准: <b>${fmtPct(m.blend_20_pct)}</b></span>
    `;
    document.getElementById('goldMcapLabel').textContent = `总市值 ${m.gold_total_mcap_yi} 亿 · 20日 ${fmtPct(m.gold_20_pct)}`;
    document.getElementById('copperMcapLabel').textContent = `总市值 ${m.copper_total_mcap_yi} 亿 · 20日 ${fmtPct(m.copper_20_pct)}`;

    const renderRows = (rows) => rows.map((r) => `
      <tr class="hover:bg-slate-800/35">
        <td class="py-1 font-sans"><span class="text-slate-100 font-medium">${r.name}</span> <span class="text-[10px] text-slate-500 num">${r.code}</span></td>
        <td class="py-1 text-right text-slate-200">${r.last_price ? r.last_price.toFixed(2) : '--'}</td>
        <td class="py-1 text-right ${pctCls(r.day_chg_pct)}">${fmtPct(r.day_chg_pct)}</td>
        <td class="py-1 text-right font-semibold ${pctCls(r.ret_20_pct)}">${fmtPct(r.ret_20_pct)}</td>
        <td class="py-1 text-right text-slate-400">${r.vol_ratio ? r.vol_ratio.toFixed(2) + 'x' : '--'}</td>
        <td class="py-1 text-right text-slate-400">${r.mcap_yi}</td>
      </tr>`).join('');

    document.getElementById('goldMatrixBody').innerHTML = renderRows(m.gold_10);
    document.getElementById('copperMatrixBody').innerHTML = renderRows(m.copper_10);
    Charts.renderMatrixChart(m);
  }

  function connectWS() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws/live`);
    ws.onopen = () => {
      sendWsConfig();
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'snapshot') applySnapshot(msg.data);
      } catch (e) {
        console.error('WS snapshot error:', e);
      }
    };
    ws.onclose = () => {
      setTimeout(connectWS, 3000);
    };
  }

  function sendWsConfig() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      const interval = Number(document.getElementById('wsIntervalSelect').value || 3);
      ws.send(JSON.stringify({ type: 'configure', timeframe: currentTf, interval }));
    }
  }

  function onTimeframeChange() {
    currentTf = document.getElementById('liveTimeframeSelect').value;
    sendWsConfig();
    refreshSnapshot();
  }

  function onIntervalChange() {
    sendWsConfig();
  }

  async function boot() {
    try {
      await refreshSnapshot();
      await Trainer.init();
      connectWS();
    } catch (e) {
      console.error('Boot error:', e);
      toast('初始化异常: ' + (e && e.message ? e.message : e));
    }
  }

  document.addEventListener('DOMContentLoaded', boot);

  return { switchTab, saveLiveConfig, syncNow, refreshSnapshot, applySnapshot, onTimeframeChange, onIntervalChange, toast };
})();
