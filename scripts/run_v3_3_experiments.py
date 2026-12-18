"""Run the controlled V3.3 single-variable experiment suite on the 1,687-day Zijin 5m DB.

All runs strictly enforce:
- fees_mode = ZERO_COMM_STATUTORY_TAX (no IGNORE_ALL substitution)
- purge_days = 2, embargo_days = 2, n_folds = 7 (2022-01-25 .. 2025-12-01)
- sealed holdout (2025-12-04 .. 2026-12-17) untouched by optimization/thresholding
- identical L2-free execution model (MODEL_ESTIMATED_CONSERVATIVE_NO_L2)
- paired fixed 200-seed CRN (seeds 42..241) + global DSR accounting for total trials
- 4-worker parallel execution with per-experiment checkpoint persistence
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import DB_PATH, AccountCostConfig, T0StrategyParams
from backend.research import compute_deflated_sharpe_ratio
from backend.storage import QuantStorage
from backend.trainer import run_walk_forward_training


def _extract_digest(name: str, res: Dict[str, Any]) -> Dict[str, Any]:
    rm = res["research_manifest"]
    ros = res.get("realistic_oos_summary") or {}
    os_theo = res.get("oos_summary") or {}
    ea = ros.get("execution_audit") or {}
    st = res.get("stress_test") or {}
    crn = st.get("execution_seed_sensitivity") or {}
    crn_cons = crn.get("conservative_cb") or {}
    crn_rel = crn.get("relaxed_cb") or {}
    tail = (ros.get("tail_audit") or {}).get("trimmed") or {}
    folds = res.get("folds") or []
    fold_real = [
        {
            "fold": fm["fold"],
            "oos_range": fm["oos_range"],
            "trades": (fm.get("realistic_cb_oos") or {}).get("trades", 0),
            "win_rate_pct": (fm.get("realistic_cb_oos") or {}).get("win_rate_pct", 0.0),
            "net_pnl_rmb": (fm.get("realistic_cb_oos") or {}).get("net_pnl_rmb", 0.0),
        }
        for fm in folds
    ]
    return {
        "experiment": name,
        "run_id": res["run_id"],
        "selection_mode": rm.get("selection_mode"),
        "long_t_mode": rm.get("long_t_mode"),
        "gapfade_mode": rm.get("gapfade_mode"),
        "hs300_filter_status": rm.get("hs300_filter_status"),
        "total_trials_evaluated": rm.get("total_trials_evaluated", 0),
        "theo_oos": {
            "trades": os_theo.get("total_trades", 0),
            "win_rate_pct": os_theo.get("win_rate_pct", 0.0),
            "pf": os_theo.get("profit_factor", 0.0),
            "net_pnl_rmb": os_theo.get("net_pnl_rmb", 0.0),
            "ct_rmb_per_share": os_theo.get("ct_rmb_per_share", 0.0),
        },
        "real_cb_seed42": {
            "candidates": ea.get("candidate_signals_cnt", 0),
            "permitted": ea.get("cb_permitted_cnt", 0),
            "trades": ros.get("total_trades", 0),
            "win_rate_pct": ros.get("win_rate_pct", 0.0),
            "pf": ros.get("profit_factor", 0.0),
            "net_pnl_rmb": ros.get("net_pnl_rmb", 0.0),
            "ct_rmb_per_share": ros.get("ct_rmb_per_share", 0.0),
            "sharpe": ros.get("sharpe", 0.0),
            "max_dd_pct": ros.get("max_drawdown_pct", 0.0),
            "positive_folds": rm.get("realistic_positive_folds"),
            "markout_1b_rmb": ea.get("total_markout_1b_rmb", 0.0),
            "markout_3b_rmb": ea.get("total_markout_3b_rmb", 0.0),
            "markout_6b_rmb": ea.get("total_markout_6b_rmb", 0.0),
        },
        "direction_breakdown": ros.get("direction_breakdown") or {},
        "setup_execution_breakdown": ea.get("setup_execution_breakdown") or {},
        "exit_diagnostics": res.get("exit_diagnostics") or {},
        "crn_200": {
            "conservative_profitable_seed_pct": crn_cons.get("crn_profitable_seed_pct"),
            "conservative_p05": (crn_cons.get("net_pnl_rmb") or {}).get("p5"),
            "conservative_p25": (crn_cons.get("net_pnl_rmb") or {}).get("p25"),
            "conservative_p50": (crn_cons.get("net_pnl_rmb") or {}).get("p50"),
            "conservative_pf_p50": (crn_cons.get("profit_factor") or {}).get("p50"),
            "relaxed_p50": (crn_rel.get("net_pnl_rmb") or {}).get("p50"),
        },
        "slippage_stress": st.get("slippage_stress") or [],
        "tail_trimmed_top5": tail.get("top5") or {},
        "pbo_cscv": res.get("pbo_cscv") or {},
        "dsr_local": res.get("deflated_sharpe_ratio") or {},
        "folds_realistic_cb": fold_real,
        "sealed_holdout_ref": {
            "status": (res.get("holdout_summary") or {}).get("holdout_status"),
            "range": (res.get("holdout_summary") or {}).get("holdout_range"),
            "real_cb_net_pnl_rmb": ((res.get("holdout_summary") or {}).get("realistic_cb") or {}).get("summary", {}).get("net_pnl_rmb"),
        },
    }


def _run_one_experiment(task: Tuple[int, str, Dict[str, Any], str, Dict[str, Any], Dict[str, Any], str]) -> Tuple[int, Dict[str, Any]]:
    idx, exp_name, overrides, sel_mode, base_p_dict, base_c_dict, ckpt_dir_str = task
    ckpt_path = pathlib.Path(ckpt_dir_str) / f"{exp_name}.json"
    if ckpt_path.exists():
        cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return idx, cached

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_db = pathlib.Path(tmp) / f"zijin_{exp_name}.db"
        shutil.copy2(DB_PATH, tmp_db)
        exp_st = QuantStorage(tmp_db)
        p_exp = T0StrategyParams.from_dict({**base_p_dict, **overrides})
        cost_cfg = AccountCostConfig.from_dict(base_c_dict)
        res = run_walk_forward_training(
            exp_st,
            timeframe="5m",
            lookback_days=0,
            n_folds=7,
            purge_days=2,
            embargo_days=2,
            base_params=p_exp,
            cost_cfg=cost_cfg,
            selection_mode=sel_mode,
        )
    d_obj = _extract_digest(exp_name, res)
    d_map: Dict[str, float] = {str(dc["trade_date"]): 0.0 for dc in (res.get("oos_daily_curve") or [])}
    for ev in res.get("realistic_event_ledger") or []:
        if ev.get("lifecycle_status") != "PAUSED_SHADOW" and int(ev.get("filled_shares") or 0) > 0:
            d_map[str(ev["trade_date"])] = d_map.get(str(ev["trade_date"]), 0.0) + float(ev.get("net_pnl_rmb", 0.0))
    d_obj["_daily_pnls"] = [d_map[k] for k in sorted(d_map.keys())]
    d_obj["elapsed_sec"] = round(time.monotonic() - t0, 1)
    ckpt_path.write_text(json.dumps(d_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return idx, d_obj


def main() -> None:
    src_st = QuantStorage(DB_PATH)
    active_cfg = src_st.get_active_config()
    base_p_dict = dict(active_cfg["strategy"])
    base_c_dict = {**active_cfg["account"], "fees_mode": "ZERO_COMM_STATUTORY_TAX", "exec_mode": "deterministic"}

    ckpt_dir = ROOT / "archives" / "v3-audit-reports" / "v3_3_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    experiments: List[tuple[str, Dict[str, Any], str]] = [
        ("00_V3_2_2_Base_HS300_Off", {"long_t_mode": "legacy_exhaust", "gapfade_mode": "legacy", "use_hs300_rs_filter": False}, "deterministic"),
        ("01_V3_2_2_Base_HS300_Proxy502d", {"long_t_mode": "legacy_exhaust", "gapfade_mode": "legacy", "use_hs300_rs_filter": True}, "deterministic"),
        ("02_ExpA_PausedLong_Det", {"long_t_mode": "paused_shadow", "gapfade_mode": "legacy", "use_hs300_rs_filter": True}, "deterministic"),
        ("03_ExpD_TwoStage_On_V3_2", {"long_t_mode": "legacy_exhaust", "gapfade_mode": "legacy", "use_hs300_rs_filter": True}, "realistic_two_stage"),
        ("04_ExpAD_PausedLong_TwoStage", {"long_t_mode": "paused_shadow", "gapfade_mode": "legacy", "use_hs300_rs_filter": True}, "realistic_two_stage"),
        ("05_ExpB1_Rev_HigherLow", {"long_t_mode": "v3_3_reversal", "long_rev_higher_low": True, "long_rev_vwap_reclaim": False, "long_rev_rs_turn": False, "long_rev_vol_exhaust": False, "gapfade_mode": "legacy"}, "deterministic"),
        ("06_ExpB2_Rev_VwapReclaim", {"long_t_mode": "v3_3_reversal", "long_rev_higher_low": False, "long_rev_vwap_reclaim": True, "long_rev_rs_turn": False, "long_rev_vol_exhaust": False, "gapfade_mode": "legacy"}, "deterministic"),
        ("07_ExpB3_Rev_RsTurn", {"long_t_mode": "v3_3_reversal", "long_rev_higher_low": False, "long_rev_vwap_reclaim": False, "long_rev_rs_turn": True, "long_rev_vol_exhaust": False, "gapfade_mode": "legacy"}, "deterministic"),
        ("08_ExpB4_Rev_VolExhaust", {"long_t_mode": "v3_3_reversal", "long_rev_higher_low": False, "long_rev_vwap_reclaim": False, "long_rev_rs_turn": False, "long_rev_vol_exhaust": True, "gapfade_mode": "legacy"}, "deterministic"),
        ("09_ExpB_Full_Reversal", {"long_t_mode": "v3_3_reversal", "long_rev_higher_low": True, "long_rev_vwap_reclaim": True, "long_rev_rs_turn": True, "long_rev_vol_exhaust": True, "gapfade_mode": "legacy"}, "deterministic"),
        ("10_ExpC_B_FailedBounce_PausedLong", {"long_t_mode": "paused_shadow", "gapfade_mode": "failed_bounce"}, "deterministic"),
        ("11_ExpC_C_OrderFlowProxy_PausedLong", {"long_t_mode": "paused_shadow", "gapfade_mode": "orderflow_proxy"}, "deterministic"),
        ("12_ExpC_B_FailedBounce_TwoStage", {"long_t_mode": "paused_shadow", "gapfade_mode": "failed_bounce"}, "realistic_two_stage"),
        ("13_ExpC_C_OrderFlowProxy_TwoStage", {"long_t_mode": "paused_shadow", "gapfade_mode": "orderflow_proxy"}, "realistic_two_stage"),
        ("14_Exit_PausedLong_Early3b", {"long_t_mode": "paused_shadow", "gapfade_mode": "legacy", "short_exit_early_fail_bars": 3}, "deterministic"),
        ("15_Exit_PausedLong_Early6b", {"long_t_mode": "paused_shadow", "gapfade_mode": "legacy", "short_exit_early_fail_bars": 6}, "deterministic"),
    ]

    t0_all = time.monotonic()
    tasks = [
        (idx, name, ov, mode, base_p_dict, base_c_dict, str(ckpt_dir))
        for idx, (name, ov, mode) in enumerate(experiments, start=1)
    ]
    results_map: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_one_experiment, t) for t in tasks]
        for fut in as_completed(futs):
            idx, d_obj = fut.result()
            results_map[idx] = d_obj
            rb = d_obj["real_cb_seed42"]
            cr = d_obj["crn_200"]
            print(
                f"[{idx:02d}/{len(experiments)}] {d_obj['experiment']} ({d_obj.get('elapsed_sec')}s): "
                f"real={rb['trades']}tr wr={rb['win_rate_pct']}% pf={rb['pf']} net={rb['net_pnl_rmb']:+.2f} "
                f"pos_folds={rb['positive_folds']} crn_p50={cr['conservative_p50']} ({cr['conservative_profitable_seed_pct']}%)",
                flush=True,
            )

    digests = [results_map[i] for i in range(1, len(experiments) + 1)]
    cum_trials = sum(int(d.get("total_trials_evaluated") or 0) for d in digests)
    for d in digests:
        pnls_d = d.pop("_daily_pnls", [])
        d["dsr_global_multi_exp"] = compute_deflated_sharpe_ratio(pnls_d, n_trials=max(1, cum_trials))

    out_path = ROOT / "archives" / "v3-audit-reports" / "v3_3_controlled_experiments.json"
    payload = {
        "suite_version": "V3.3-Controlled-Experiments",
        "elapsed_sec": round(time.monotonic() - t0_all, 1),
        "n_experiments": len(digests),
        "cumulative_trials_across_suite": cum_trials,
        "experiments": digests,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_sec']}s! Saved {out_path} (cumulative trials={cum_trials}).", flush=True)


if __name__ == "__main__":
    main()
