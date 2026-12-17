window.Ledger = (() => {
  async function load() {
    const res = await fetch('/api/ledger');
    if (!res.ok) return;
    const data = await res.json();
    const sm = data.summary || {};

    const sumBox = document.getElementById('ledgerSummaryBox');
    if (sumBox) {
      const cls = sm.net_pnl_rmb > 0 ? 'text-up' : sm.net_pnl_rmb < 0 ? 'text-down' : 'text-slate-200';
      sumBox.innerHTML = `
        <div class="flex justify-between"><span class="text-slate-400">已闭环做T次数:</span><span>${sm.total_closed} 笔 (在途 ${sm.open_count})</span></div>
        <div class="flex justify-between"><span class="text-slate-400">实盘做T胜率:</span><span class="text-amber-300 font-bold">${sm.win_rate_pct}%</span></div>
        <div class="flex justify-between"><span class="text-slate-400">累计净盈亏:</span><span class="font-bold ${cls}">¥${Number(sm.net_pnl_rmb || 0).toFixed(2)}</span></div>
        <div class="flex justify-between"><span class="text-slate-400">累计双边税费:</span><span class="text-slate-300">¥${Number(sm.total_fees_rmb || 0).toFixed(2)}</span></div>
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
    }
  }

  async function remove(id) {
    const res = await fetch(`/api/ledger/${id}`, { method: 'DELETE' });
    if (res.ok) await load();
  }

  return { load, openTrade, promptClose, remove };
})();
