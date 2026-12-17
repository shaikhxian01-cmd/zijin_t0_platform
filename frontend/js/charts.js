window.Charts = (() => {
  if (typeof Chart !== 'undefined') Chart.defaults.animation = false;

  const state = {
    main: null,
    vol: null,
    z: null,
    wfEq: null,
    wfCone: null,
    matrix: null,
    hoverIdx: null,
    allBars: [],
    bars: [],
    meta: null,
    timeRange: 'today',
    customStart: '09:30',
    customEnd: '15:00',
  };

  function filterBarsForRange(rawBars) {
    if (!rawBars || !rawBars.length) return [];
    const dates = [];
    for (const b of rawBars) {
      if (!dates.length || dates[dates.length - 1] !== b.trade_date) dates.push(b.trade_date);
    }
    const latestDate = dates[dates.length - 1];
    let subset = rawBars;
    if (state.timeRange === 'today') {
      subset = rawBars.filter((b) => b.trade_date === latestDate);
    } else if (state.timeRange === 'am') {
      subset = rawBars.filter((b) => b.trade_date === latestDate && b.hhmm <= '11:30');
    } else if (state.timeRange === 'pm') {
      const pm = rawBars.filter((b) => b.trade_date === latestDate && b.hhmm >= '13:00');
      subset = pm.length ? pm : rawBars.filter((b) => b.trade_date === latestDate);
    } else if (state.timeRange === '2d') {
      const keep = new Set(dates.slice(-2));
      subset = rawBars.filter((b) => keep.has(b.trade_date));
    } else if (state.timeRange === 'custom') {
      const st = state.customStart || '09:30';
      const ed = state.customEnd || '15:00';
      const win = rawBars.filter((b) => b.trade_date === latestDate && b.hhmm >= st && b.hhmm <= ed);
      subset = win.length ? win : rawBars.filter((b) => b.trade_date === latestDate);
    }
    return subset;
  }

  function updateRangeUI() {
    document.querySelectorAll('.range-pill').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.range === state.timeRange);
    });
    const infoEl = document.getElementById('chartSliceInfo');
    if (infoEl && state.bars.length) {
      const first = state.bars[0];
      const last = state.bars[state.bars.length - 1];
      infoEl.textContent = `${first.trade_date === last.trade_date ? first.trade_date.slice(5) + ' ' + first.hhmm : first.ts.slice(5)} ~ ${last.hhmm} (${state.bars.length}根)`;
    } else if (infoEl) {
      infoEl.textContent = '';
    }
  }

  function setTimeRange(mode) {
    state.timeRange = mode || 'today';
    if (mode === 'am') {
      const s = document.getElementById('chartRangeStart');
      const e = document.getElementById('chartRangeEnd');
      if (s) s.value = '09:30';
      if (e) e.value = '11:30';
    } else if (mode === 'pm') {
      const s = document.getElementById('chartRangeStart');
      const e = document.getElementById('chartRangeEnd');
      if (s) s.value = '13:00';
      if (e) e.value = '15:00';
    } else if (mode === 'today') {
      const s = document.getElementById('chartRangeStart');
      const e = document.getElementById('chartRangeEnd');
      if (s) s.value = '09:30';
      if (e) e.value = '15:00';
    }
    state.hoverIdx = null;
    renderLiveCharts(state.allBars, state.meta);
  }

  function onCustomWindowChange() {
    const s = document.getElementById('chartRangeStart')?.value || '09:30';
    const e = document.getElementById('chartRangeEnd')?.value || '15:00';
    state.customStart = s <= e ? s : e;
    state.customEnd = s <= e ? e : s;
    state.timeRange = 'custom';
    state.hoverIdx = null;
    renderLiveCharts(state.allBars, state.meta);
  }

  const candlestickPlugin = {
    id: 'zijinCandles',
    afterDatasetsDraw(chart) {
      if (chart.canvas.id !== 'liveMainChart') return;
      const bars = state.bars;
      if (!bars || !bars.length) return;
      const { ctx, chartArea, scales: { x, y } } = chart;
      if (!x || !y) return;

      ctx.save();
      const drawRefLine = (px, col, dash, label) => {
        if (!px || !Number.isFinite(px) || !chartArea) return;
        const yp = y.getPixelForValue(px);
        if (yp < chartArea.top + 4 || yp > chartArea.bottom - 4) return;
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, yp);
        ctx.lineTo(chartArea.right, yp);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = '10px "SF Mono", ui-monospace, monospace';
        ctx.fillText(label, chartArea.left + 4, yp - 3);
        ctx.restore();
      };

      const m = state.meta || {};
      const ec = m.execCard || {};
      const lad = m.actionLadder || {};
      if (ec.pre_close) drawRefLine(ec.pre_close, 'rgba(148,163,184,0.45)', [2, 3], `昨收 ${ec.pre_close.toFixed(2)}`);
      const coreLong = (lad.long_t || [])[1];
      const coreShort = (lad.short_t || [])[1];
      const longLbl = lad.signal_valid ? '正T低吸' : '正T参考';
      const shortLbl = lad.signal_valid ? '反T高抛' : '反T参考';
      if (coreLong) drawRefLine(coreLong.entry_price, 'rgba(251,113,133,0.45)', [4, 4], `${longLbl} ${coreLong.entry_price.toFixed(2)}`);
      if (coreShort) drawRefLine(coreShort.entry_price, 'rgba(52,211,153,0.45)', [4, 4], `${shortLbl} ${coreShort.entry_price.toFixed(2)}`);
      const openPos = (m.openTrades || [])[0];
      if (openPos) drawRefLine(Number(openPos.open_price), '#fbbf24', [], `在途${openPos.direction === 'LONG_T' ? '买' : '卖'}仓 ${Number(openPos.open_price).toFixed(2)}`);

      const barW = Math.max(2.2, Math.min(9, ((x.right - x.left) / Math.max(12, bars.length)) * 0.65));
      for (let i = 0; i < bars.length; i++) {
        const b = bars[i];
        const cx = x.getPixelForValue(i);
        if (i > 0 && b.trade_date !== bars[i - 1].trade_date && chartArea) {
          ctx.save();
          ctx.strokeStyle = 'rgba(148,163,184,0.22)';
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cx - barW * 0.6, chartArea.top);
          ctx.lineTo(cx - barW * 0.6, chartArea.bottom);
          ctx.stroke();
          ctx.restore();
        }
        const yO = y.getPixelForValue(b.open);
        const yC = y.getPixelForValue(b.close);
        const yH = y.getPixelForValue(b.high);
        const yL = y.getPixelForValue(b.low);
        const col = b.close >= b.open ? '#f43f5e' : '#10b981';

        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, yH);
        ctx.lineTo(cx, yL);
        ctx.stroke();

        ctx.fillStyle = col;
        ctx.fillRect(cx - barW / 2, Math.min(yO, yC), barW, Math.max(1.4, Math.abs(yC - yO)));

        // Subtle amber/cyan diamond for KNIFE_BLOCKED, SECTOR_CRASH_LOCK, or MA60_BEAR_LOCK
        if (b.reason === 'KNIFE_BLOCKED' || b.reason === 'SECTOR_CRASH_LOCK' || b.reason === 'MA60_BEAR_LOCK' || b.reason === 'HS300_RS_LOCK' || b.reason === 'GAP_TREND_LOCK') {
          const cy = Math.min(y.bottom - 8, yL + 8);
          const r = 4;
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(cx, cy - r);
          ctx.lineTo(cx + r, cy);
          ctx.lineTo(cx, cy + r);
          ctx.lineTo(cx - r, cy);
          ctx.closePath();
          ctx.fillStyle = b.reason === 'SECTOR_CRASH_LOCK' ? 'rgba(34,211,238,0.25)' : 'rgba(245,158,11,0.22)';
          ctx.fill();
          ctx.strokeStyle = b.reason === 'SECTOR_CRASH_LOCK' ? '#22d3ee' : '#fbbf24';
          ctx.lineWidth = 1.4;
          ctx.stroke();
          ctx.restore();
        }
      }
      ctx.restore();
    },
  };

  const crosshairPlugin = {
    id: 'zijinCrosshair',
    afterDraw(chart) {
      const id = chart.canvas.id;
      if (id !== 'liveMainChart' && id !== 'liveVolChart' && id !== 'liveZChart') return;
      if (state.hoverIdx === null || !state.bars[state.hoverIdx]) return;
      const { ctx, chartArea, scales: { x } } = chart;
      if (!x || !chartArea) return;
      const px = x.getPixelForValue(state.hoverIdx);
      if (!Number.isFinite(px) || px < chartArea.left - 1 || px > chartArea.right + 1) return;

      ctx.save();
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.55)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, chartArea.top);
      ctx.lineTo(px, chartArea.bottom);
      ctx.stroke();
      ctx.restore();
    },
  };

  function bindCrosshair(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || canvas._boundCross) return;
    canvas._boundCross = true;
    canvas.addEventListener('mousemove', (e) => {
      const active = canvasId === 'liveMainChart' ? state.main : (canvasId === 'liveVolChart' ? state.vol : state.z);
      if (!active || !active.scales || !active.scales.x || !state.bars.length) return;
      const rect = canvas.getBoundingClientRect();
      let idx = Math.round(active.scales.x.getValueForPixel(e.clientX - rect.left));
      idx = Math.max(0, Math.min(state.bars.length - 1, idx));
      state.hoverIdx = idx;
      if (state.main) state.main.draw();
      if (state.vol) state.vol.draw();
      if (state.z) state.z.draw();
      updateHud(idx);
    });
    canvas.addEventListener('mouseleave', () => {
      state.hoverIdx = null;
      if (state.main) state.main.draw();
      if (state.vol) state.vol.draw();
      if (state.z) state.z.draw();
      updateHud(state.bars.length - 1);
    });
  }

  function updateHud(idx) {
    const b = state.bars[idx];
    if (!b) return;
    document.getElementById('hudTs').textContent = b.ts;
    document.getElementById('hudO').textContent = b.open.toFixed(2);
    document.getElementById('hudH').textContent = b.high.toFixed(2);
    document.getElementById('hudL').textContent = b.low.toFixed(2);
    document.getElementById('hudC').textContent = b.close.toFixed(2);
    document.getElementById('hudVR').textContent = `${b.vol_ratio.toFixed(2)}x`;
    document.getElementById('hudVwap').textContent = b.vwap.toFixed(3);
    document.getElementById('hudAnchor').textContent = b.anchor.toFixed(3);
    const secDiff = b.sector_ret - b.zijin_ret;
    const secEl = document.getElementById('hudSec');
    secEl.textContent = `${secDiff >= 0 ? '+' : ''}${secDiff.toFixed(2)}%`;
    secEl.className = secDiff >= 0 ? 'text-up' : 'text-down';

    const zEl = document.getElementById('hudZ');
    zEl.textContent = `${b.comp_z >= 0 ? '+' : ''}${b.comp_z.toFixed(2)}σ`;
    zEl.className = b.comp_z <= -b.buy_thresh ? 'text-up' : (b.comp_z >= b.sell_thresh ? 'text-down' : 'text-white');

    const flagEl = document.getElementById('hudFlag');
    if (b.action === 'BUY') { flagEl.textContent = '▲ 正T低吸'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-up-soft'; }
    else if (b.action === 'SELL') { flagEl.textContent = '▼ 反T高抛'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-down-soft'; }
    else if (b.reason === 'KNIFE_BLOCKED') { flagEl.textContent = '◇ 飞刀拦截'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'SECTOR_CRASH_LOCK') { flagEl.textContent = '◇ 板块急跌锁'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'BREAKOUT_LOCKED') { flagEl.textContent = '◇ 防卖飞锁'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'MA60_BEAR_LOCK') { flagEl.textContent = '◇ MA60趋势锁'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'HS300_RS_LOCK') { flagEl.textContent = '◇ HS300弱势锁'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'GAP_TREND_LOCK') { flagEl.textContent = '◇ 强趋势禁反T'; flagEl.className = 'px-1.5 rounded text-[10px] font-bold bg-warn-soft'; }
    else if (b.reason === 'LOW_EDGE') { flagEl.textContent = '空间不足过滤'; flagEl.className = 'px-1.5 rounded text-[10px] bg-neutral-soft'; }
    else { flagEl.textContent = '观望'; flagEl.className = 'px-1.5 rounded text-[10px] bg-neutral-soft'; }
  }

  function renderLiveCharts(bars, meta = null) {
    state.allBars = bars || [];
    if (meta !== null) state.meta = meta;
    state.bars = filterBarsForRange(state.allBars);
    if (state.hoverIdx !== null && state.hoverIdx >= state.bars.length) state.hoverIdx = null;
    updateRangeUI();
    if (typeof Chart === 'undefined') {
      if (state.bars.length) updateHud(state.bars.length - 1);
      return;
    }
    const singleDay = !state.bars.length || state.bars[0].trade_date === state.bars[state.bars.length - 1].trade_date;
    const labels = state.bars.map((b) => (singleDay ? b.hhmm : b.ts.slice(5)));
    const closes = state.bars.map((b) => b.close);
    const vwap = state.bars.map((b) => b.vwap);
    const anchor = state.bars.map((b) => b.anchor);
    const upper = state.bars.map((b) => b.upper);
    const lower = state.bars.map((b) => b.lower);
    const buyPts = state.bars.map((b) => (b.action === 'BUY' ? b.low * 0.999 : null));
    const sellPts = state.bars.map((b) => (b.action === 'SELL' ? b.high * 1.001 : null));

    const vols = state.bars.map((b) => b.volume_hands);
    const volColors = state.bars.map((b) => (b.close >= b.open ? 'rgba(244,63,94,0.48)' : 'rgba(16,185,129,0.48)'));

    const compZ = state.bars.map((b) => b.comp_z);
    const sellTh = state.bars.map((b) => b.sell_thresh);
    const negBuyTh = state.bars.map((b) => -b.buy_thresh);
    const secSpread = state.bars.map((b) => b.sector_ret - b.zijin_ret);

    if (state.main) {
      const c = state.main;
      c.data.labels = labels;
      c.data.datasets[0].data = upper;
      c.data.datasets[1].data = lower;
      c.data.datasets[2].data = vwap;
      c.data.datasets[3].data = anchor;
      c.data.datasets[4].data = closes;
      c.data.datasets[5].data = buyPts;
      c.data.datasets[6].data = sellPts;
      c.update('none');
    } else {
      state.main = new Chart(document.getElementById('liveMainChart').getContext('2d'), {
        type: 'line',
        plugins: [candlestickPlugin, crosshairPlugin],
        data: {
          labels,
          datasets: [
            { label: '上轨', data: upper, borderColor: 'rgba(52,211,153,0.40)', borderWidth: 1, borderDash: [4, 4], pointRadius: 0 },
            { label: '下轨', data: lower, borderColor: 'rgba(251,113,133,0.40)', borderWidth: 1, borderDash: [4, 4], backgroundColor: 'rgba(34,211,238,0.03)', fill: '-1', pointRadius: 0 },
            { label: 'VWAP (当日均价)', data: vwap, borderColor: '#f59e0b', borderWidth: 1.4, pointRadius: 0 },
            { label: '回归锚 (Anchor)', data: anchor, borderColor: '#22d3ee', borderWidth: 1.2, borderDash: [3, 3], pointRadius: 0 },
            { label: '收盘', data: closes, borderColor: 'rgba(255,255,255,0)', borderWidth: 0, pointRadius: 0 },
            { label: '正T低吸', data: buyPts, showLine: false, pointStyle: 'triangle', pointRadius: 5.5, pointBackgroundColor: '#f43f5e', pointBorderColor: '#fff', pointBorderWidth: 1 },
            { label: '反T高抛', data: sellPts, showLine: false, pointStyle: 'triangle', rotation: 180, pointRadius: 5.5, pointBackgroundColor: '#10b981', pointBorderColor: '#fff', pointBorderWidth: 1 },
          ],
        },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          layout: { padding: { top: 4, right: 10, bottom: 0, left: 4 } },
          plugins: {
            legend: { labels: { color: '#94a3b8', boxWidth: 10, font: { size: 10 }, filter: (item) => item.text !== '收盘' } },
            tooltip: { enabled: false },
          },
          scales: {
            x: { grid: { color: 'rgba(148,163,184,0.04)' }, ticks: { display: false } },
            y: { afterFit(s) { s.width = 56; }, grid: { color: 'rgba(148,163,184,0.06)' }, ticks: { color: '#64748b', font: { size: 10 }, callback: (v) => v.toFixed(2) } },
          },
        },
      });
      bindCrosshair('liveMainChart');
    }

    if (state.vol) {
      state.vol.data.labels = labels;
      state.vol.data.datasets[0].data = vols;
      state.vol.data.datasets[0].backgroundColor = volColors;
      state.vol.update('none');
    } else {
      state.vol = new Chart(document.getElementById('liveVolChart').getContext('2d'), {
        type: 'bar',
        plugins: [crosshairPlugin],
        data: { labels, datasets: [{ label: '成交量(手)', data: vols, backgroundColor: volColors, borderRadius: 1 }] },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          layout: { padding: { top: 2, right: 10, bottom: 0, left: 4 } },
          plugins: { legend: { display: false }, tooltip: { enabled: false } },
          scales: {
            x: { grid: { display: false }, ticks: { display: false } },
            y: { afterFit(s) { s.width = 56; }, grid: { color: 'rgba(148,163,184,0.04)' }, ticks: { color: '#64748b', font: { size: 9 }, maxTicksLimit: 3 } },
          },
        },
      });
      bindCrosshair('liveVolChart');
    }

    if (state.z) {
      state.z.data.labels = labels;
      state.z.data.datasets[0].data = sellTh;
      state.z.data.datasets[1].data = negBuyTh;
      state.z.data.datasets[2].data = compZ;
      state.z.data.datasets[3].data = secSpread;
      state.z.update('none');
    } else {
      state.z = new Chart(document.getElementById('liveZChart').getContext('2d'), {
        type: 'line',
        plugins: [crosshairPlugin],
        data: {
          labels,
          datasets: [
            { label: '+反T高抛门槛', data: sellTh, borderColor: 'rgba(16,185,129,0.55)', borderWidth: 1, borderDash: [4, 4], pointRadius: 0 },
            { label: '-正T低吸门槛', data: negBuyTh, borderColor: 'rgba(244,63,94,0.55)', borderWidth: 1, borderDash: [4, 4], pointRadius: 0 },
            { label: '复合 Z', data: compZ, borderColor: '#22d3ee', backgroundColor: 'rgba(34,211,238,0.08)', borderWidth: 1.6, fill: true, pointRadius: 0 },
            { label: '板块差(%)', data: secSpread, borderColor: '#f59e0b', borderWidth: 1.1, pointRadius: 0 },
          ],
        },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          layout: { padding: { top: 4, right: 10, bottom: 4, left: 4 } },
          plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 10, font: { size: 9 } } }, tooltip: { enabled: false } },
          scales: {
            x: { grid: { color: 'rgba(148,163,184,0.04)' }, ticks: { color: '#64748b', font: { size: 10 }, maxTicksLimit: 10 } },
            y: { afterFit(s) { s.width = 56; }, suggestedMin: -2.5, suggestedMax: 2.5, grid: { color: 'rgba(148,163,184,0.06)' }, ticks: { color: '#64748b', font: { size: 10 } } },
          },
        },
      });
      bindCrosshair('liveZChart');
    }

    if (state.bars.length) updateHud(state.bars.length - 1);
  }

  function renderWalkForwardChart(dailyCurve) {
    const labels = dailyCurve.map((d) => d.trade_date);
    const alphaCurve = dailyCurve.map((d) => d.sleeve_ret_pct);
    const foldMarkers = dailyCurve.map((d, i) => (i > 0 && d.fold !== dailyCurve[i - 1].fold ? d.sleeve_ret_pct : null));

    if (state.wfEq) {
      state.wfEq.data.labels = labels;
      state.wfEq.data.datasets[0].data = alphaCurve;
      state.wfEq.data.datasets[1].data = foldMarkers;
      state.wfEq.update('none');
    } else {
      state.wfEq = new Chart(document.getElementById('wfEquityChart').getContext('2d'), {
        type: 'line',
        data: {
          labels,
          datasets: [
            { label: '纯OOS累计收益 (机动仓%)', data: alphaCurve, borderColor: '#22d3ee', backgroundColor: 'rgba(34,211,238,0.09)', borderWidth: 2, fill: true, pointRadius: 0 },
            { label: 'Fold切换点', data: foldMarkers, showLine: false, pointStyle: 'rectRot', pointRadius: 6, pointBackgroundColor: '#f59e0b', pointBorderColor: '#fff', pointBorderWidth: 1.2 },
          ],
        },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          plugins: { legend: { labels: { color: '#cbd5e1', boxWidth: 10, font: { size: 10 } } } },
          scales: {
            x: { grid: { color: 'rgba(148,163,184,0.04)' }, ticks: { color: '#64748b', font: { size: 10 }, maxTicksLimit: 10 } },
            y: { grid: { color: 'rgba(148,163,184,0.06)' }, ticks: { color: '#64748b', font: { size: 10 }, callback: (v) => `${v.toFixed(1)}%` } },
          },
        },
      });
    }
  }

  function renderConeChart(fc) {
    if (typeof Chart === 'undefined') return;
    const statEl = document.getElementById('wfConeStat');
    if (!fc) {
      if (statEl) statEl.textContent = 'OOS 样本少于 25 天，暂不绘制';
      return;
    }
    if (statEl) statEl.textContent = `${fc.block_len}日区块Bootstrap · 1年正收益概率 ${fc.win_prob_pct}% · P50 ¥${Number(fc.median_1y_pnl || 0).toLocaleString()} (+${fc.median_1y_roi_pct}%)`;
    const labels = (fc.x_days || []).map((d) => `T+${d}`);
    if (state.wfCone) {
      state.wfCone.data.labels = labels;
      state.wfCone.data.datasets[0].data = fc.p95;
      state.wfCone.data.datasets[1].data = fc.p75;
      state.wfCone.data.datasets[2].data = fc.p50;
      state.wfCone.data.datasets[3].data = fc.p25;
      state.wfCone.data.datasets[4].data = fc.p5;
      state.wfCone.update('none');
    } else {
      state.wfCone = new Chart(document.getElementById('wfConeChart').getContext('2d'), {
        type: 'line',
        data: {
          labels,
          datasets: [
            { label: 'P95 乐观', data: fc.p95, borderColor: 'rgba(16,185,129,0.6)', borderDash: [4, 4], borderWidth: 1.2, pointRadius: 0 },
            { label: 'P75', data: fc.p75, borderColor: 'rgba(34,211,238,0.45)', backgroundColor: 'rgba(34,211,238,0.06)', fill: '+2', borderWidth: 1, pointRadius: 0 },
            { label: 'P50 中位预期', data: fc.p50, borderColor: '#f59e0b', borderWidth: 2, pointRadius: 0 },
            { label: 'P25', data: fc.p25, borderColor: 'rgba(245,158,11,0.45)', borderWidth: 1, pointRadius: 0 },
            { label: 'P5 极端VaR', data: fc.p5, borderColor: 'rgba(244,63,94,0.65)', borderDash: [3, 3], borderWidth: 1.2, pointRadius: 0 },
          ],
        },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          plugins: { legend: { labels: { color: '#94a3b8', boxWidth: 9, font: { size: 9 } } } },
          scales: {
            x: { grid: { color: 'rgba(148,163,184,0.04)' }, ticks: { color: '#64748b', font: { size: 9 }, maxTicksLimit: 9 } },
            y: { grid: { color: 'rgba(148,163,184,0.06)' }, ticks: { color: '#64748b', font: { size: 9 }, callback: (v) => `¥${Math.round(v / 1000)}k` } },
          },
        },
      });
    }
  }

  function renderMatrixChart(matrix) {
    const items = [
      { name: '★ 紫金矿业', ret: matrix.zijin.ret_20_pct, grp: 'Z' },
      ...matrix.gold_10.map((x) => ({ name: x.name, ret: x.ret_20_pct, grp: 'G' })),
      ...matrix.copper_10.map((x) => ({ name: x.name, ret: x.ret_20_pct, grp: 'C' })),
    ].sort((a, b) => b.ret - a.ret);

    const labels = items.map((x) => x.name);
    const data = items.map((x) => x.ret);
    const colors = items.map((x) => (x.grp === 'Z' ? '#22d3ee' : x.grp === 'G' ? 'rgba(234,179,8,0.85)' : 'rgba(251,146,60,0.82)'));

    if (state.matrix) {
      state.matrix.data.labels = labels;
      state.matrix.data.datasets[0].data = data;
      state.matrix.data.datasets[0].backgroundColor = colors;
      state.matrix.update('none');
    } else {
      state.matrix = new Chart(document.getElementById('matrixBarChart').getContext('2d'), {
        type: 'bar',
        data: { labels, datasets: [{ label: '20日涨跌(%)', data, backgroundColor: colors, borderRadius: 4 }] },
        options: {
          animation: false, responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { grid: { display: false }, ticks: { color: '#cbd5e1', font: { size: 10 } } },
            y: { grid: { color: 'rgba(148,163,184,0.06)' }, ticks: { color: '#64748b', font: { size: 10 }, callback: (v) => `${v}%` } },
          },
        },
      });
    }
  }

  return {
    renderLiveCharts,
    renderWalkForwardChart,
    renderConeChart,
    renderMatrixChart,
    setTimeRange,
    onCustomWindowChange,
    resizeAll() {
      [state.main, state.vol, state.z, state.wfEq, state.wfCone, state.matrix].forEach((c) => {
        if (c && typeof c.resize === 'function') c.resize();
      });
    },
  };
})();
