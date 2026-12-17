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

  function prevPage() {
    if (page > 0) load(page - 1);
  }

  function nextPage() {
    if ((page + 1) * pageSize < lastTotal) load(page + 1);
  }

  return { load, prevPage, nextPage, openTrade, quickFill, saveBaseCost, promptClose, remove };
})();
