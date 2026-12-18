window.App = (() => {
  let ws = null;
  let activeTab = 'live';
  let currentTf = '1m';
  let configSyncedToForm = false;
  let lastSnap = null;
  let ladderSide = 'SHORT_T';
  let ladderSidePinned = false;
  let sigFilter = 'all';
  let audioEnabled = false;
  let lastAlertKey = '';

  function toast(msg) {
    const box = document.getElementById('toastBox');
    if (!box) return;
    box.textContent = msg;
    box.classList.remove('hidden');
    clearTimeout(box._tid);
    box._tid = setTimeout(() => box.classList.add('hidden'), 3200);
  }

  function playBeep(freq = 880) {
    if (!audioEnabled) return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.06, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.18);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.19);
    } catch (e) {}
  }

  function toggleAudio() {
    audioEnabled = !audioEnabled;
    const btn = document.getElementById('btnAudioAlert');
    if (btn) {
      btn.textContent = audioEnabled ? '🔔' : '🔇';
      btn.classList.toggle('text-amber-300', audioEnabled);
    }
    if (audioEnabled) playBeep(880);
    toast(audioEnabled ? '已开启实盘信号蜂鸣提示' : '已静音信号提示');
  }

  function copyText(val, label = '') {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(String(val));
    } catch (e) {}
    toast(`已复制${label ? ' ' + label : ''}: ${val}`);
  }

  function setLadderSide(side) {
    ladderSide = side === 'LONG_T' ? 'LONG_T' : 'SHORT_T';
    ladderSidePinned = true;
    if (lastSnap) renderExecutionLadder(lastSnap);
  }

  function setSigFilter(mode) {
    sigFilter = mode || 'all';
    document.querySelectorAll('.sig-fpill').forEach((el) => {
      el.classList.toggle('active', el.dataset.sigf === sigFilter);
    });
    if (lastSnap) renderSignalStream(lastSnap);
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
    setVal('cfgTpLong', s.tp_long_pct ?? 1.3);
    setVal('cfgTpSurge', s.tp_surge_pct ?? 0.9);
    setVal('cfgTpShort', s.tp_short_pct);
    setVal('cfgSlLong', s.sl_long_pct ?? 1.6);
    setVal('cfgSlPct', s.sl_pct);
    setVal('cfgVolBreak', s.vol_break);
    setVal('cfgEvGate', s.ev_gate_enabled ? 'true' : 'false');
    setVal('cfgCircuitBreaker', s.circuit_breaker_enabled === false ? 'false' : 'true');
    setVal('cfgHs300Filter', s.use_hs300_rs_filter === false ? 'false' : 'true');
    setVal('cfgFlatMr', s.enable_flat_mr ? 'true' : 'false');
    setText('kpiDeployedTag', cfg.source_run_id ? `已部署 ${cfg.source_run_id.slice(0, 12)}` : '结构化默认');
    const hint = document.getElementById('paramRoleHint');
    if (hint) {
      hint.textContent = s.enable_flat_mr
        ? 'MR已启用：Z/锚/量能与结构引擎共同参与决策'
        : 'MR已关闭：仅[触发][退出][风控]参数参与下单 · Z/锚仅展示诊断';
    }
  }

  async function saveLiveConfig() {
    const strategy = {
      exhaust_drop_3d_pct: Number(document.getElementById('cfgExhaustDrop').value),
      gap_fade_pct: Number(document.getElementById('cfgGapFade').value),
      surge_up_1d_pct: Number(document.getElementById('cfgSurgeUp').value),
      tp_long_pct: Number(document.getElementById('cfgTpLong').value),
      tp_surge_pct: Number(document.getElementById('cfgTpSurge').value),
      tp_short_pct: Number(document.getElementById('cfgTpShort').value),
      sl_long_pct: Number(document.getElementById('cfgSlLong').value),
      sl_pct: Number(document.getElementById('cfgSlPct').value),
      vol_break: Number(document.getElementById('cfgVolBreak').value),
      ev_gate_enabled: document.getElementById('cfgEvGate').value === 'true',
      circuit_breaker_enabled: document.getElementById('cfgCircuitBreaker').value === 'true',
      use_hs300_rs_filter: document.getElementById('cfgHs300Filter').value === 'true',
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
    if (!res.ok) {
      let errMsg = '参数保存失败，请检查取值范围';
      try {
        const errData = await res.json();
        if (errData && errData.detail) errMsg = errData.detail;
      } catch (e) {}
      return toast(errMsg);
    }
    const data = await res.json();
    configSyncedToForm = false;
    applySnapshot(data.snapshot);
    toast('已保存参数并重新计算实盘信号');
  }

  function invalidReasonText(reason) {
    const map = {
      MARKET_CLOSED: '已收盘·非交易时段',
      LUNCH_BREAK: '午间休市',
      NO_TODAY_BAR: '非今日实时K线',
      BAR_UNCLOSED: '等待K线闭合',
      DATA_STALE: '行情数据超时陈旧',
      OPEN_OBSERVE: '开盘观察期禁开',
      NO_NEW_OPEN: '尾盘停开只平不开',
      EOD_FLATTEN: '尾盘强平还原底仓',
      EV_GATE_LOW: '多结果EV期望低于嵌套门槛',
      CB_PAUSED_LONG_T: '正T独立熔断(影子恢复中)',
      CB_PAUSED_SHORT_T: '反T独立熔断(影子恢复中)',
    };
    return map[reason] || reason || '观望等待';
  }

  function renderExecutionLadder(snap) {
    const ec = snap.execution_card || {};
    const ladder = snap.action_ladder || {};
    if (!ladderSidePinned) {
      if (ec.recommended_side === 'LONG_T' || ec.recommended_side === 'SHORT_T') {
        ladderSide = ec.recommended_side;
      } else {
        ladderSide = ec.z_bias === 'LONG_BIAS' ? 'LONG_T' : 'SHORT_T';
      }
    }

    const isValidSignal = !!ec.signal_valid;
    const isActionableSide = isValidSignal && ec.recommended_side === ladderSide;

    const btnShort = document.getElementById('ladderTabShort');
    const btnLong = document.getElementById('ladderTabLong');
    if (btnShort) btnShort.classList.toggle('active', ladderSide === 'SHORT_T');
    if (btnLong) btnLong.classList.toggle('active', ladderSide === 'LONG_T');

    const rows = ladderSide === 'LONG_T' ? (ladder.long_t || []) : (ladder.short_t || []);
    const isLong = ladderSide === 'LONG_T';
    const actWord = isLong ? '买' : '卖';
    const tpWord = isLong ? '卖' : '回补';
    const pxCls = isLong ? 'text-rose-300' : 'text-emerald-300';
    const lotSh = ec.lot_shares || 10000;
    const grid = document.getElementById('execLadderGrid');
    if (!grid) return;

    if (!rows.length) {
      grid.innerHTML = '<div class="text-slate-500 text-center py-2">等待行情数据...</div>';
      return;
    }

    const bannerHtml = !isValidSignal
      ? `<div class="px-2 py-1 rounded bg-slate-900/90 border border-amber-500/35 text-amber-200/90 text-[10px] flex justify-between">
          <span>⛔ 当前观望 (WAIT · ${invalidReasonText(ec.invalid_reason)})</span>
          <span class="text-slate-400">下方仅作锚点参考</span>
        </div>`
      : '';

    const cardsHtml = rows.map((t) => {
      const recHighlight = isActionableSide && t.recommended;
      const recCls = recHighlight
        ? (isLong ? 'bg-rose-500/10 border-rose-400/45' : 'bg-emerald-500/10 border-emerald-400/45')
        : 'bg-slate-950/75 border-slate-800/80';
      const star = recHighlight ? '<span class="text-amber-300">★</span> ' : '';
      const distSign = isLong ? '-' : '+';
      const beTick = Number(t.breakeven_tick_price ?? t.breakeven_price).toFixed(2);
      const titleTip = `理论保本参考 ¥${Number(t.breakeven_price).toFixed(3)}（非委托价 · 合规保本整档 ¥${beTick}） · 硬止损 ¥${Number(t.sl_price).toFixed(2)} · 距现价 ${t.gap_to_last_rmb >= 0 ? '+' : ''}${t.gap_to_last_rmb}`;
      const fillBtn = isValidSignal
        ? `<button onclick="Ledger.quickFill('${ladderSide}', ${Number(t.entry_price).toFixed(2)}, ${lotSh})" class="px-1.5 py-1 rounded bg-cyan-500/20 hover:bg-cyan-500/35 border border-cyan-400/40 text-cyan-200 text-[9px] font-bold">成交</button>`
        : `<button disabled title="非有效实时开仓窗口 (${invalidReasonText(ec.invalid_reason)})" class="px-1.5 py-1 rounded bg-slate-900 border border-slate-800 text-slate-600 text-[9px] cursor-not-allowed">观望</button>`;
      return `<div class="px-2 py-1 rounded-lg border ${recCls} flex items-center justify-between gap-1.5" title="${titleTip}">
        <div class="min-w-0">
          <div class="text-[10px] text-slate-300 font-sans truncate">${star}${t.label} <span class="num text-slate-400">(${distSign}${t.dist_pct}%)</span></div>
          <div class="text-[10px] text-slate-400 truncate">参考保本¥${Number(t.breakeven_price).toFixed(3)}(档¥${beTick}) · 止¥${Number(t.sl_price).toFixed(2)}</div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          <div class="text-right">
            <div><span class="text-slate-400">${actWord}</span> <b class="${pxCls} text-xs">¥${Number(t.entry_price).toFixed(2)}</b> <button onclick="App.copyText('${Number(t.entry_price).toFixed(2)}','${t.label}${actWord}价')" class="px-1 rounded bg-slate-800 hover:bg-slate-700 text-[9px] text-cyan-200">复制</button></div>
            <div class="text-[10px] text-slate-300">${tpWord}¥${Number(t.tp_price).toFixed(2)} <b class="text-amber-300">+¥${t.est_net_rmb}</b></div>
          </div>
          ${fillBtn}
        </div>
      </div>`;
    }).join('');
    grid.innerHTML = bannerHtml + cardsHtml;
  }

  function renderSignalStream(snap) {
    const setupNames = {
      EXHAUST_L: '连跌修复正T',
      GAPFADE_S: '假高开破VWAP反T',
      SURGE_S: '暴涨冲高回落反T',
      MR_L: '平盘下轨正T',
      MR_S: '平盘上轨反T',
    };
    const allSigs = [...(snap.signals || [])].reverse();
    const filtered = allSigs.filter((s) => {
      if (sigFilter === 'trade') return s.action === 'BUY' || s.action === 'SELL';
      if (sigFilter === 'block') return s.action !== 'BUY' && s.action !== 'SELL';
      return true;
    });
    document.getElementById('liveSigCount').textContent = `${filtered.length}/${allSigs.length} 条`;
    document.getElementById('liveSignalStream').innerHTML = filtered.length === 0
      ? '<div class="text-xs text-slate-500 py-3 text-center">当前筛选条件下暂无记录</div>'
      : filtered.slice(0, 30).map((s) => {
          const isBuy = s.action === 'BUY';
          const isSell = s.action === 'SELL';
          const tagCls = isBuy ? 'bg-up-soft' : isSell ? 'bg-down-soft' : 'bg-warn-soft';
          const tagTxt = isBuy
            ? (setupNames[s.setup_type] || '正T低吸')
            : isSell
              ? (setupNames[s.setup_type] || '反T高抛')
              : s.reason === 'SECTOR_CRASH_LOCK'
                ? '◇ 板块急跌锁'
                : s.reason === 'BREAKOUT_LOCKED'
                  ? '◇ 防卖飞锁'
                  : s.reason === 'MA60_BEAR_LOCK'
                    ? '◇ MA60趋势锁'
                    : s.reason === 'HS300_RS_LOCK'
                      ? '◇ HS300弱势锁'
                      : s.reason === 'GAP_TREND_LOCK'
                        ? '◇ 强趋势禁反T'
                        : '◇ 防飞刀';
          return `<div class="flex items-center justify-between px-2 py-1 rounded-lg bg-slate-950/65 border border-slate-800/80">
            <div class="flex items-center gap-1.5 min-w-0">
              <span class="px-1 py-0.2 rounded text-[10px] font-bold shrink-0 ${tagCls}">${tagTxt}</span>
              <span class="text-[11px] font-semibold text-slate-100 num shrink-0">${s.ts.slice(5)} ¥${s.close.toFixed(2)}</span>
              <span class="text-[10px] text-slate-400 num truncate">量比${s.vol_ratio.toFixed(1)}x 差${fmtPct(s.sector_ret - s.zijin_ret, 1)}</span>
            </div>
            <div class="num text-[11px] font-bold shrink-0 ${isBuy ? 'text-up' : isSell ? 'text-down' : 'text-amber-300'}">${s.comp_z >= 0 ? '+' : ''}${s.comp_z.toFixed(2)}σ</div>
          </div>`;
        }).join('');
  }

  function applySnapshot(snap) {
    if (!snap) return;
    lastSnap = snap;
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

    const reg = snap.daily_regime || { score: 0, label: '--', rsi14: 50, bias_pct: 0, ma60_bias_pct: 0, ma60_shield: false };
    document.getElementById('kpiRegimeLabel').textContent = reg.label;
    document.getElementById('kpiRegimeScore').textContent = `评分 ${reg.score >= 0 ? '+' : ''}${reg.score}`;
    document.getElementById('kpiRegimeRsi').textContent = `RSI ${reg.rsi14} · 20D ${fmtPct(reg.bias_pct)}`;
    const ma60El = document.getElementById('kpiMa60Line');
    if (ma60El) {
      const m60 = Number(reg.ma60_bias_pct || 0);
      ma60El.textContent = reg.ma60_shield ? `🛑 MA60 ${fmtPct(m60)} (硬拦截禁正T)` : `MA60乖离 ${fmtPct(m60)} · 护盾正常`;
      ma60El.className = `num text-[10px] truncate ${reg.ma60_shield ? 'text-rose-300 font-bold' : 'text-slate-400'}`;
    }

    document.getElementById('emptyDataNotice').classList.toggle('hidden', !!snap.has_data);
    if (!snap.has_data || !snap.execution_card) {
      Charts.renderLiveCharts([], null);
      return;
    }

    const ec = snap.execution_card;
    const asofShort = (ec.bar_end_ts || ec.ts || '').slice(5);
    const closedTag = ec.bar_closed ? '已闭合' : '未闭合';
    document.getElementById('liveModeNote').textContent = `${snap.active_timeframe}${snap.fallback_used ? '(切5m)' : ''} · ${ec.signal_valid ? '实时有效' : invalidReasonText(ec.invalid_reason)} · ${asofShort} ${closedTag}(延迟${ec.data_age_sec ?? 0}s)`;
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
    document.getElementById('kpiSectorRaw').textContent = `板块 ${fmtPct(ec.sector_ret_pct)} · 强弱HS300 ${fmtPct(ec.zijin_vs_hs300_pct ?? 0)}`;
    document.getElementById('kpiVolRatio').textContent = `量比 ${ec.vol_ratio.toFixed(2)}x`;

    const cmd = snap.commodities || {};
    const cmdLineEl = document.getElementById('kpiCmdtyLine');
    if (cmdLineEl) {
      if (cmd.cmdty_comp !== null && cmd.cmdty_comp !== undefined) {
        const refTag = ec.cmdty_shield === 'ADVISORY_WEAK' ? '弱' : ec.cmdty_shield === 'ADVISORY_BOOST' ? '强' : '平';
        cmdLineEl.textContent = `期货(${refTag}·不拦截) ${fmtPct(cmd.cmdty_comp)} 金${cmd.au_impulse ?? '--'}%/铜${cmd.cu_impulse ?? '--'}%`;
        cmdLineEl.className = `num text-[10px] truncate ${ec.cmdty_shield === 'ADVISORY_WEAK' ? 'text-amber-300' : ec.cmdty_shield === 'ADVISORY_BOOST' ? 'text-emerald-300/90' : 'text-slate-300'}`;
      } else {
        cmdLineEl.textContent = '点「立即同步」拉取期货参考(不参与拦截)';
        cmdLineEl.className = 'num text-[10px] text-slate-500 truncate';
      }
    }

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
      MA60_BEAR_LOCK: '🛑 拦截: MA60趋势禁开正T',
      HS300_RS_LOCK: '🛑 拦截: 弱于HS300禁接飞刀',
      GAP_TREND_LOCK: '🛑 拦截: 强多头未超板块禁反T',
      PROB_GATE_LOW: '🛑 拦截: 条件胜率低于门槛',
      EV_GATE_LOW: '🛑 拦截: EV期望低于嵌套门槛',
      CB_PAUSED_LONG_T: '🛑 正T独立熔断暂停',
      CB_PAUSED_SHORT_T: '🛑 反T独立熔断暂停',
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
    if (!ec.signal_valid) {
      document.getElementById('kpiReasonText').textContent = invalidReasonText(ec.invalid_reason);
      actEl.textContent = '观望 (WAIT)';
      actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-neutral-soft';
    } else {
      document.getElementById('kpiReasonText').textContent = ec.setup_type ? (setupNames[ec.setup_type] || ec.setup_type) : (reasonMap[ec.reason] || ec.reason);
      if (ec.action === 'BUY') { actEl.textContent = `▲ ${setupNames[ec.setup_type] || '正T低吸'}`; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-up-soft'; }
      else if (ec.action === 'SELL') { actEl.textContent = `▼ ${setupNames[ec.setup_type] || '反T高抛'}`; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-down-soft'; }
      else if (ec.reason === 'KNIFE_BLOCKED' || ec.reason === 'SECTOR_CRASH_LOCK' || ec.reason === 'MA60_BEAR_LOCK') { actEl.textContent = '禁止开仓'; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-warn-soft'; }
      else { actEl.textContent = '观望 (WAIT)'; actEl.className = 'px-2 py-0.5 rounded text-xs font-bold bg-neutral-soft'; }
    }

    if (ec.signal_valid && ec.is_today_live && (ec.action === 'BUY' || ec.action === 'SELL')) {
      const k = `${ec.bar_end_ts || ec.ts}:${ec.action}`;
      if (k !== lastAlertKey) {
        lastAlertKey = k;
        playBeep(ec.action === 'BUY' ? 880 : 1046);
      }
    }

    // 3-Tier Execution Ladder + Cost Lock (time windows synchronized dynamically from backend)
    document.getElementById('execLotTag').textContent = `${Number(ec.lot_shares).toLocaleString()}股/笔`;
    renderExecutionLadder(snap);
    const noEntry = ec.no_new_entry_hhmm || '14:30';
    const flattenT = ec.flatten_hhmm || '14:52';
    document.getElementById('execFrictionNote').textContent =
      `零佣金成本 ${ec.rt_cost_pct.toFixed(3)}% (¥${ec.est_friction_rmb}) · 需≥${ec.min_required_edge_pct.toFixed(3)}% (现${ec.current_edge_pct.toFixed(3)}%) · ${noEntry}停开/${flattenT}平`;

    const probBox = document.getElementById('execProbBox');
    if (probBox) {
      const pm = ec.prob_model || {};
      const statusTag = pm.status_note || '实验性预测模型｜尚未击败常数基线｜仅积累样本不拦截';
      if (pm.available) {
        const evCls = (pm.expected_pnl_rmb || 0) >= 0 ? 'text-emerald-300' : 'text-rose-300';
        const le = pm.long_eval || {};
        const se = pm.short_eval || {};
        const outcomes = pm.p_tp != null ? `TP ${pm.p_tp}% / SL ${pm.p_sl}% / 它 ${pm.p_other}%` : `胜率 ${pm.p_win}%`;
        probBox.innerHTML = `<div class="text-[9px] text-amber-300/90 font-sans truncate">⚠️ ${statusTag}</div><div class="flex justify-between gap-1 mt-0.5"><span>${outcomes} (n=${pm.similar_n})</span><b class="${evCls}">理论EV ¥${pm.expected_pnl_rmb}</b></div><div class="flex justify-between text-[9px] text-slate-400 gap-1"><span class="truncate">正T:${le.available ? '¥' + le.expected_pnl_rmb : '--'} · 反T:${se.available ? '¥' + se.expected_pnl_rmb : '--'}</span><span>仅供参考</span></div>`;
      } else {
        probBox.textContent = '⚠️ 实验性预测模型: 待运行 Walk-Forward 训练后积累事件样本';
      }
    }

    const rsim = snap.recent_sim_summary || {};
    const lcBox = document.getElementById('liveLifecycleBox');
    if (lcBox) {
      const lc = ec.lifecycle || snap.lifecycle || {};
      const ls = lc.LONG_T || { status: 'ACTIVE', trips: 0, shadow_trades: 0, trip_reason: '' };
      const ss = lc.SHORT_T || { status: 'ACTIVE', trips: 0, shadow_trades: 0, trip_reason: '' };
      const lPill = ls.status === 'PAUSED_SHADOW' ? `<span class="text-rose-300">正T熔断(${ls.trip_reason || '影子'})</span>` : '<span class="text-emerald-300">正T正常</span>';
      const sPill = ss.status === 'PAUSED_SHADOW' ? `<span class="text-rose-300">反T熔断(${ss.trip_reason || '影子'})</span>` : '<span class="text-emerald-300">反T正常</span>';
      const baseSh = ec.base_shares || rsim.base_shares || 50000;
      lcBox.innerHTML = `<div class="flex justify-between"><span>生命周期: ${lPill} · ${sPill}</span><span class="text-slate-400">底仓 ${Number(baseSh).toLocaleString()}股</span></div>`;
    }

    const ledgerBox = document.getElementById('baseCostLedgerBox');
    if (ledgerBox) {
      const bcl = snap.base_cost_ledger || {};
      const rCt = Number(bcl.realized_ct_rmb_per_share || 0);
      const fCt = Number(bcl.floating_ct_rmb_per_share || 0);
      ledgerBox.innerHTML = `<div class="flex justify-between"><span>目标 max E[C_T] · 已实现 <b class="${pctCls(rCt)}">${rCt >= 0 ? '+' : ''}${rCt.toFixed(4)}元/股</b> (¥${bcl.realized_net_rmb ?? 0})</span><span>浮盈 ${fCt >= 0 ? '+' : ''}${fCt.toFixed(4)}/股</span></div><div class="flex justify-between text-[9px] text-slate-400"><span>摊薄成本 ¥${bcl.effective_cost_price ?? '--'} (基准 ¥${bcl.base_cost_price ?? '--'})</span><span>在途库存占比 ${bcl.open_inventory_util_pct ?? 0}%</span></div>`;
    }

    const decCardsBox = document.getElementById('setupRadarBox');
    if (decCardsBox) {
      const dCards = snap.setup_decision_cards || [];
      if (dCards.length) {
        decCardsBox.innerHTML = dCards
          .map((c) => {
            const armPill = c.armed
              ? '<span class="px-1 py-0.2 rounded bg-amber-500/20 text-amber-300 border border-amber-400/35">就绪</span>'
              : '<span class="px-1 py-0.2 rounded bg-slate-800/80 text-slate-400">待机</span>';
            const lcCls = c.lifecycle_status === 'PAUSED_SHADOW' ? 'text-rose-300' : 'text-emerald-300';
            const evPs = c.ev_filled_per_share_rmb != null ? `${c.ev_filled_per_share_rmb >= 0 ? '+' : ''}${Number(c.ev_filled_per_share_rmb).toFixed(4)}/股 (¥${c.ev_filled_est_rmb})` : '--';
            const empStr = c.empirical_live_fill_rate_pct != null ? `实盘${c.empirical_live_fill_rate_pct}%(${c.empirical_live_n_receipts})` : '实盘待回执';
            return `<div class="bg-slate-950/70 border border-slate-800/80 rounded px-2 py-1 space-y-0.5">
              <div class="flex justify-between items-center gap-1"><span class="font-sans text-slate-200">${armPill} <b>${c.name}</b> <span class="text-slate-500">[${c.direction}]</span></span><span class="${lcCls}">${c.lifecycle_status}</span></div>
              <div class="flex justify-between text-[9px] text-slate-300"><span>预期增厚: <b class="${pctCls(c.ev_filled_est_rmb || 0)}">${evPs}</b></span><span title="${c.fill_provenance}">P(Fill)≈${c.fill_prob_pct}% · ${empStr}</span></div>
              <div class="flex justify-between text-[9px] text-slate-400"><span>止盈 ${c.tp_pct}% / MFE ${c.prior_mfe_med_pct ?? '--'}%</span><span>止损 ${c.sl_pct}% / MAE ${c.prior_mae_med_pct ?? '--'}%</span></div>
            </div>`;
          })
          .join('');
      } else {
        const radar = snap.setup_radar || [];
        decCardsBox.innerHTML = radar
          .map((item) => {
            const pill = item.armed
              ? '<span class="px-1 py-0.2 rounded bg-amber-500/20 text-amber-300 border border-amber-400/35">就绪</span>'
              : '<span class="px-1 py-0.2 rounded bg-slate-800/80 text-slate-400">待机</span>';
            return `<div class="flex items-center justify-between gap-2"><span class="text-slate-300 font-sans shrink-0">${pill} ${item.name}</span><span class="text-slate-400 truncate">${item.status}</span></div>`;
          })
          .join('');
      }
    }

    // Recent simulation summary box with C_T dilution and blocking funnel
    const ctRecent = rsim.ct_rmb_per_share ?? rsim.wool_per_share_rmb ?? 0;
    document.getElementById('recentLiveSimBox').innerHTML =
      `近${rsim.n_days || 0}日闭环: <b>${rsim.total_trades || 0}笔</b> · 胜率 <b class="text-amber-300">${rsim.win_rate_pct || 0}%</b> · <b class="${pctCls(rsim.net_pnl_rmb || 0)}">¥${Number(rsim.net_pnl_rmb || 0).toFixed(1)}</b> (C_T ${ctRecent >= 0 ? '+' : ''}${Number(ctRecent).toFixed(4)}) <span class="text-slate-400">| 拦: 飞刀${rsim.knife_blocked || 0} HS300:${rsim.hs300_locked || 0} 板块${rsim.sector_locked || 0} 趋势${rsim.gap_trend_locked || 0} MA60:${rsim.ma60_locked || 0}</span>`;

    renderShadowWatchlist(snap.shadow_watchlist);
    renderSignalStream(snap);

    try {
      Charts.renderLiveCharts(snap.bars || [], {
        execCard: ec,
        actionLadder: snap.action_ladder,
        openTrades: snap.open_ledger_trades || [],
      });
    } catch (e) {
      console.error('Chart render error:', e);
    }
  }

  function renderShadowWatchlist(sw) {
    const grid = document.getElementById('shadowWatchlistGrid');
    const sigBox = document.getElementById('shadowRecentSignals');
    const metaTag = document.getElementById('shadowMetaTag');
    const sumTag = document.getElementById('shadowSummaryTag');
    const concTag = document.getElementById('shadowConcurrencyTag');
    if (!grid || !sigBox || !metaTag || !sumTag) return;
    if (!sw || !sw.strategies) {
      metaTag.textContent = '暂无5m收盘数据';
      sumTag.textContent = '--';
      if (concTag) concTag.textContent = '单策略独立观察 · 无跨策略组合约束';
      grid.innerHTML = '';
      sigBox.innerHTML = '';
      return;
    }

    const sumAll = (sw.summary && sw.summary.all) || {};
    const sumRec3 = (sw.summary && sw.summary.recent_3_trade_days) || {};
    const sumLive = (sw.summary && sw.summary.live_forward_captured) || {};
    const sumReplay = (sw.summary && sw.summary.post_cutoff_replay) || {};
    const perSid = (sw.summary && sw.summary.per_strategy) || {};
    const conc = (sw.summary && sw.summary.concurrency_audit) || {};
    metaTag.textContent = `收盘决策 ${sw.decision_ts || '--'} · 触发 ${sw.triggered_count || 0} 组 · DSR 0~0.5%`;
    sumTag.textContent = `实时前向(LIVE): ${sumLive.n_signals || 0}笔 ¥${Number(sumLive.net_pnl_rmb || 0).toFixed(0)} · 回放(REPLAY): ${sumReplay.n_signals || 0}笔 | 近3交易日: ${sumRec3.n_signals || 0}笔 · 全库${sumAll.n_signals || 0}笔(单组独立模拟)`;
    if (concTag) {
      concTag.textContent = conc.exceeds_base_shares
        ? `⚠ 多组并发峰值 ${conc.max_concurrent_ordered_shares || 0} 股 > 底仓 ${conc.base_shares || 50000} 股（仅单策略独立观察）`
        : `单策略独立模拟(1万股/组) · 并发峰值 ${conc.max_concurrent_ordered_shares || 0}/${conc.base_shares || 50000} 股`;
    }

    const tierBadge = (tier, label) => {
      if (tier === 'PRIMARY_WATCH') return `<span class="px-1 py-0.2 rounded bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 font-sans">${label}</span>`;
      if (tier === 'SECONDARY_CANDIDATE') return `<span class="px-1 py-0.2 rounded bg-amber-500/20 border border-amber-400/40 text-amber-200 font-sans">${label}</span>`;
      if (tier === 'NEGATIVE_CONTROL') return `<span class="px-1 py-0.2 rounded bg-rose-500/20 border border-rose-400/40 text-rose-200 font-sans">${label}</span>`;
      return `<span class="px-1 py-0.2 rounded bg-slate-800 border border-slate-700 text-slate-300 font-sans">${label}</span>`;
    };

    const sortedStrats = [...sw.strategies].sort((a, b) => Number(a.display_rank || 99) - Number(b.display_rank || 99));
    grid.innerHTML = sortedStrats
      .map((st) => {
        const lv = st.reference_levels || {};
        const rs = st.research_summary || {};
        const oos = rs.oos_1t || {};
        const unb = rs.unblinded_1t || {};
        const stLive = (perSid[st.strategy_id] && perSid[st.strategy_id].all) || {};
        const trigPill = st.triggered_on_closed_bar
          ? '<span class="px-1 py-0.2 rounded bg-emerald-500/25 border border-emerald-400/50 text-emerald-200 font-bold">触发</span>'
          : '<span class="px-1 py-0.2 rounded bg-slate-900 text-slate-500">待机</span>';
        const warnLine = st.unblinded_regime_warning
          ? '<div class="text-[9px] text-rose-300 font-sans truncate">⚠ 已揭盲(-¥24,598/PF 0.41)，仅作对照</div>'
          : '';
        return `<div class="rounded bg-slate-950/80 border ${st.shadow_tier === 'NEGATIVE_CONTROL' ? 'border-rose-500/35' : st.shadow_tier === 'PRIMARY_WATCH' ? 'border-cyan-500/30' : 'border-slate-800'} px-2 py-1.5 space-y-0.5">
          <div class="flex items-center justify-between gap-1">
            <span class="flex items-center gap-1">${tierBadge(st.shadow_tier, st.shadow_tier_label)} <b class="text-slate-100">#${st.trial_id}</b></span>
            ${trigPill}
          </div>
          <div class="text-[9px] text-slate-300 truncate">${st.event_rule} · ${st.entry_mode} · ${st.window}</div>
          <div class="text-[9px] text-slate-300">限卖 <b class="text-emerald-300">¥${lv.limit_entry_px ?? '--'}</b> · 止盈 ¥${lv.tp_px ?? '--'} · 止损 ¥${lv.sl_px ?? '--'}</div>
          <div class="text-[9px] text-slate-400 flex justify-between">
            <span>OOS PF:${oos.pf ?? '--'} · 揭盲 PF:${unb.pf ?? '--'}</span>
            <span>模拟 ${stLive.n_signals || 0}笔 ¥${Number(stLive.net_pnl_rmb || 0).toFixed(0)}</span>
          </div>
          ${warnLine}
        </div>`;
      })
      .join('');

    const recSigs = sw.recent_signals || [];
    if (!recSigs.length) {
      sigBox.innerHTML = '<div class="text-slate-500 text-[10px]">全库暂无已闭合 Shadow 触发记录</div>';
      return;
    }
    sigBox.innerHTML = recSigs
      .slice(0, 8)
      .map((r) => {
        const om = r.observation_mode || (r.is_post_20261217_forward ? 'POST_CUTOFF_REPLAY' : 'PRE_CUTOFF_HISTORICAL');
        const fwdTag = om === 'LIVE_FORWARD_CAPTURED'
          ? '<span class="text-cyan-300">[前向-实时]</span>'
          : (om === 'POST_CUTOFF_REPLAY' ? '<span class="text-amber-300">[截后-回放]</span>' : '<span class="text-slate-500">[历史]</span>');
        const fillStr = `${r.filled_shares ?? 0}/${r.ordered_shares ?? r.shares ?? 10000}股`;
        const rejNote = r.fill_status === 'REJECTED_ZERO_VOL' ? ' · 零量拒成' : '';
        const pnlStr = r.net_pnl_rmb != null ? `<b class="${pctCls(r.net_pnl_rmb)}">¥${Number(r.net_pnl_rmb).toFixed(0)}</b>` : '--';
        return `<div class="flex items-center justify-between gap-2 bg-slate-950/60 border border-slate-800/60 rounded px-2 py-0.5 text-[9px]">
          <span class="truncate">${fwdTag} <b>${r.signal_ts}</b> · ${r.event_rule} · 限卖¥${r.limit_entry_px} · ${fillStr}${rejNote}</span>
          <span class="shrink-0">${r.status} · ${pnlStr}</span>
        </div>`;
      })
      .join('');
  }

  async function reconcileShadow() {
    try {
      const res = await fetch('/api/shadow/reconcile', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lookback_days: 5 }),
      });
      if (res.ok) {
        toast('Shadow 模拟结算已刷新');
        await refreshSnapshot();
        return true;
      }
      toast('Shadow 结算刷新失败: HTTP ' + res.status);
      return false;
    } catch (e) {
      toast('Shadow 结算刷新异常: ' + (e && e.message ? e.message : e));
      return false;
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

  return {
    switchTab, saveLiveConfig, syncNow, refreshSnapshot, applySnapshot, reconcileShadow,
    onTimeframeChange, onIntervalChange, toast, toggleAudio, copyText,
    setLadderSide, setSigFilter,
  };
})();
