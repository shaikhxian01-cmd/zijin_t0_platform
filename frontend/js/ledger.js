window.Ledger = (() => {
  let page = 0;
  const pageSize = 50;
  let lastTotal = 0;

  async function load(targetPage = page) {
    page = Math.max(0, Number(targetPage) || 0);
    const offset = page * pageSize;
    const res = await fetch(`/api/ledger?limit=${pageSize}&offset=${offset}`);
    if (!res.ok) return;
    const data = await res.json();
    const sm = data.summary || {};
    const pg = data.pagination || {};
    lastTotal = Number(pg.total_count || sm.total_count || 0);

    const prevBtn = document.getElementById('ledgerPrevBtn');
    const nextBtn = document.getElementById('ledgerNextBtn');
    const pageInfo = document.getElementById('ledgerPageInfo');
    const maxPage = Math.max(0, Math.ceil(lastTotal / pageSize) - 1);
    if (prevBtn) prevBtn.disabled = page <= 0;
    if (nextBtn) nextBtn.disabled = !pg.has_more;
    if (pageInfo) pageInfo.textContent = `第 ${page + 1}/${maxPage + 1} 页 · 全量 ${lastTotal} 条`;

    const sumBox = document.getElementById('ledgerSummaryBox');
    const baseInput = document.getElementById('ledBaseCostInput');
    if (baseInput && sm.base_cost_price) baseInput.value = sm.base_cost_price;
    if (sumBox) {
      const cls = sm.net_pnl_rmb > 0 ? 'text-up' : sm.net_pnl_rmb < 0 ? 'text-down' : 'text-slate-200';
      const wool = Number(sm.cum_wool_per_share || 0);
      sumBox.innerHTML = `
        <div class="flex justify-between"><span class="text-slate-400">全量闭环做T次数:</span><span>${sm.total_closed} 笔 (在途 ${sm.open_count})</span></div>
        <div class="flex justify-between"><span class="text-slate-400">全量做T胜率:</span><span class="text-amber-300 font-bold">${sm.win_rate_pct}%</span></div>
        <div class="flex justify-between"><span class="text-slate-400">累计净盈亏 (零佣金):</span><span class="font-bold ${cls}">¥${Number(sm.net_pnl_rmb || 0).toFixed(2)}</span></div>
        <div class="flex justify-between"><span class="text-slate-400">累计印花+过户税费:</span><span class="text-slate-300">¥${Number(sm.total_fees_rmb || 0).toFixed(2)}</span></div>
        <div class="flex justify-between pt-1 border-t border-slate-800/70"><span class="text-slate-400">每股摊薄 (${Number(sm.base_shares || 50000).toLocaleString()}底仓):</span><span class="text-cyan-300 font-bold">${wool >= 0 ? '-' : '+'}¥${Math.abs(wool).toFixed(4)}/股</span></div>
        <div class="flex justify-between"><span class="text-slate-400">摊薄后真实底仓成本:</span><span class="text-amber-300 font-bold">¥${Number(sm.diluted_cost_price || 20).toFixed(4)}/股</span></div>
      `;
    }

    const tbody = document.getElementById('ledgerTableBody');
    if (!tbody) return;
    tbody.innerHTML = (data.trades || [])
      .map((t) => {
        const isOpen = t.status === 'OPEN';
        const dirTag = t.direction === 'LONG_T' ? '<span class="px-1.5 py-0.5 rounded bg-up-soft text-[10px]">正T</span>' : '<span class="px-1.5 py-0.5 rounded bg-down-soft text-[10px]">反T</span>';
        const pnlCls = (t.net_pnl_rmb || 0) > 0 ? 'text-up' : (t.net_pnl_rmb || 0) < 0 ? 'text-down' : 'text-slate-400';
        const closeCell = isOpen
          ? `<button onclick="Ledger.promptClose(${t.id}, ${t.open_price})" class="px-2 py-0.5 rounded bg-cyan-500/20 border border-cyan-400/40 text-cyan-200 text-[10px]">平仓结算</button>`
          : `${t.close_time} @ ¥${Number(t.close_price).toFixed(2)}`;
        const pnlCell = isOpen ? '--' : `<b class="${pnlCls}">¥${Number(t.net_pnl_rmb).toFixed(2)}</b> (${Number(t.net_pnl_pct).toFixed(2)}%)`;
        return `<tr class="hover:bg-slate-800/35">
          <td class="py-1.5 text-slate-300">${t.trade_date}</td>
          <td class="py-1.5">${dirTag}</td>
          <td class="py-1.5 text-right text-slate-200">${Number(t.shares).toLocaleString()}</td>
          <td class="py-1.5 text-slate-200">${t.open_time} @ ¥${Number(t.open_price).toFixed(2)}</td>
          <td class="py-1.5 text-slate-300">${closeCell}</td>
          <td class="py-1.5 text-right text-slate-400">¥${Number(t.fee_rmb || 0).toFixed(1)}</td>
          <td class="py-1.5 text-right">${pnlCell}</td>
          <td class="py-1.5 text-right"><button onclick="Ledger.remove(${t.id})" class="text-slate-500 hover:text-rose-400 text-[11px]">删</button></td>
        </tr>`;
      })
      .join('');
  }

  async function openTrade() {
    const direction = document.getElementById('ledDir').value;
    const shares = Number(document.getElementById('ledShares').value || 10000);
    const open_time = document.getElementById('ledTime').value.trim() || new Date().toTimeString().slice(0, 5);
    const open_price = Number(document.getElementById('ledPrice').value);
    const sigRaw = document.getElementById('ledSigPrice').value;
    const model_signal_price = sigRaw ? Number(sigRaw) : null;
    const notes = document.getElementById('ledNotes').value.trim();

    if (!Number.isFinite(open_price) || open_price <= 0) {
      return App.toast('请输入有效的开仓成交价');
    }
    const res = await fetch('/api/ledger/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ direction, shares, open_time, open_price, model_signal_price, notes }),
    });
    if (!res.ok) return App.toast('开仓登记失败');
    App.toast('已登记开仓');
    await load();
  }

  async function promptClose(id, openPrice) {
    const closePriceStr = window.prompt('输入平仓成交价 (元):', String(openPrice));
    if (!closePriceStr) return;
    const close_price = Number(closePriceStr);
    if (!Number.isFinite(close_price) || close_price <= 0) return;
    const close_time = new Date().toTimeString().slice(0, 5);
    const res = await fetch(`/api/ledger/close/${id}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ close_time, close_price }),
    });
    if (res.ok) {
      const d = await res.json();
      App.toast(`已结算平仓：净盈亏 ¥${d.net_pnl_rmb} (${d.net_pnl_pct}%)`);
      await load();
      App.refreshSnapshot();
    }
  }

  async function quickFill(direction, price, shares) {
    const dirLabel = direction === 'LONG_T' ? '正T买入' : '反T卖出';
    if (!window.confirm(`确认按 ${dirLabel} ¥${Number(price).toFixed(2)} × ${shares} 股登记一笔在途 T+0，并在主图绘制持仓成本线吗？`)) return;
    const nowTime = new Date().toTimeString().slice(0, 5);
    const res = await fetch('/api/ledger/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        direction,
        shares: Number(shares),
        open_time: nowTime,
        open_price: Number(price),
        model_signal_price: Number(price),
        notes: `阶梯快捷成交 (${dirLabel})`,
      }),
    });
    if (!res.ok) return App.toast('快捷登记失败');
    App.toast(`已登记 ${dirLabel} ¥${Number(price).toFixed(2)}，主图已标注持仓线`);
    await load();
    App.refreshSnapshot();
  }

  async function saveBaseCost() {
    const v = Number(document.getElementById('ledBaseCostInput')?.value);
    if (!Number.isFinite(v) || v <= 0) return App.toast('请输入有效的底仓初始成本');
    const res = await fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ account: { base_cost_price: v } }),
    });
    if (!res.ok) return App.toast('底仓成本更新失败');
    App.toast(`底仓初始成本已更新为 ¥${v.toFixed(2)}/股`);
    await load();
  }

  async function remove(id) {
    const res = await fetch(`/api/ledger/${id}`, { method: 'DELETE' });
    if (res.ok) {
      await load();
      App.refreshSnapshot();
    }
  }

  async function loadReceipts() {
    const res = await fetch('/api/receipts?limit=50');
    if (!res.ok) return;
    const data = await res.json();
    const cal = data.calibration || {};
    const calEl = document.getElementById('recCalibrationSummary');
    if (calEl) {
      if (!cal.n_receipts) {
        calEl.textContent = '暂无实盘委托回执 · empirical_live_fill_rate_pct = null';
      } else {
        const bias = cal.live_calibration_bias_pct != null ? `${cal.live_calibration_bias_pct >= 0 ? '+' : ''}${cal.live_calibration_bias_pct}%` : '--';
        const br = cal.live_brier_score != null ? ` · Brier ${cal.live_brier_score}` : '';
        calEl.textContent = `实盘回执 ${cal.n_receipts}笔 · 实成率 ${cal.empirical_live_fill_rate_pct}% (股比 ${cal.empirical_share_fill_ratio_pct}%) · 模型均值 ${cal.mean_model_p_fill_forecast_pct ?? '--'}% (偏差 ${bias}${br})`;
      }
    }
    const rBody = document.getElementById('recTableBody');
    if (!rBody) return;
    rBody.innerHTML = (data.receipts || [])
      .map((r) => {
        const stCls = r.exec_status === 'FILLED' ? 'text-emerald-300' : (r.exec_status === 'PARTIAL_FILL' ? 'text-amber-300' : 'text-rose-300');
        const fillTxt = r.filled_shares > 0 && r.avg_fill_px ? `${r.filled_shares}/${r.ordered_shares} @ ¥${Number(r.avg_fill_px).toFixed(2)}` : `0/${r.ordered_shares}`;
        return `<tr>
          <td class="py-1 text-slate-300">${r.trade_date} ${r.signal_ts}</td>
          <td class="py-1">${r.setup_type} [${r.direction}]</td>
          <td class="py-1 text-right">¥${Number(r.submitted_limit_px).toFixed(2)}</td>
          <td class="py-1 text-right">${fillTxt}</td>
          <td class="py-1 text-right ${stCls}">${r.exec_status}</td>
          <td class="py-1 text-right text-cyan-200">${r.model_p_fill_forecast_pct != null ? r.model_p_fill_forecast_pct + '%' : '--'}</td>
          <td class="py-1 text-right"><button onclick="Ledger.removeReceipt(${r.id})" class="text-slate-500 hover:text-rose-400">删</button></td>
        </tr>`;
      })
      .join('');
  }

  function onReceiptStatusChange() {
    const status = document.getElementById('recStatus')?.value;
    const ordEl = document.getElementById('recOrdSh');
    const fillEl = document.getElementById('recFillSh');
    const pxEl = document.getElementById('recFillPx');
    const ordSh = Number(ordEl?.value || 10000);
    if (!fillEl) return;
    if (status === 'FILLED') {
      fillEl.value = String(ordSh);
    } else if (status === 'UNFILLED_CANCELLED') {
      fillEl.value = '0';
      if (pxEl) pxEl.value = '';
    } else if (status === 'PARTIAL_FILL') {
      const cur = Number(fillEl.value || 0);
      if (cur <= 0 || cur >= ordSh) {
        const half = Math.floor((ordSh / 2) / 100) * 100;
        fillEl.value = half > 0 && half < ordSh ? String(half) : '0';
      }
    }
  }

  async function submitReceipt() {
    const direction = document.getElementById('recDir').value;
    const setup_type = document.getElementById('recSetup').value;
    const exec_status = document.getElementById('recStatus').value;
    const submitted_limit_px = Number(document.getElementById('recLimitPx').value);
    const ordered_shares = Number(document.getElementById('recOrdSh').value || 10000);
    const filled_shares = exec_status === 'UNFILLED_CANCELLED' ? 0 : Number(document.getElementById('recFillSh').value || 0);
    const fillPxRaw = document.getElementById('recFillPx').value;
    const avg_fill_px = exec_status === 'UNFILLED_CANCELLED' ? null : (filled_shares > 0 && fillPxRaw ? Number(fillPxRaw) : null);
    if (!Number.isFinite(submitted_limit_px) || submitted_limit_px <= 0) {
      return App.toast('请输入合法的 0.01 元申报限价');
    }
    if (exec_status === 'FILLED' && filled_shares !== ordered_shares) {
      return App.toast('全成 (FILLED) 须保证实成股数等于委托股数');
    }
    if (exec_status === 'PARTIAL_FILL' && (filled_shares <= 0 || filled_shares >= ordered_shares)) {
      return App.toast('部分成 (PARTIAL_FILL) 须满足 0 < 实成股数 < 委托股数');
    }
    if (exec_status !== 'UNFILLED_CANCELLED' && (!Number.isFinite(avg_fill_px) || avg_fill_px <= 0)) {
      return App.toast('存在实际成交时须填写大于 0 的成交均价');
    }
    const res = await fetch('/api/receipts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ direction, setup_type, exec_status, submitted_limit_px, ordered_shares, filled_shares, avg_fill_px }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      return App.toast(err.detail || '回执提交失败');
    }
    App.toast('已记录实盘委托回执并更新校准统计');
    await loadReceipts();
    App.refreshSnapshot();
  }

  async function removeReceipt(id) {
    const res = await fetch(`/api/receipts/${id}`, { method: 'DELETE' });
    if (res.ok) {
      await loadReceipts();
      App.refreshSnapshot();
    }
  }

  async function loadAll(targetPage = page) {
    await Promise.all([load(targetPage), loadReceipts()]);
  }

  function prevPage() {
    if (page > 0) loadAll(page - 1);
  }

  function nextPage() {
    if ((page + 1) * pageSize < lastTotal) loadAll(page + 1);
  }

  return { load: loadAll, loadReceipts, prevPage, nextPage, openTrade, quickFill, saveBaseCost, promptClose, remove, onReceiptStatusChange, submitReceipt, removeReceipt };
})();
