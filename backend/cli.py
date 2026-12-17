"""CLI entrypoint for offline/scheduled data backfill and Walk-Forward training."""

from __future__ import annotations

import argparse
import json

from backend.collectors import MarketDataCollector
from backend.config import DB_PATH
from backend.storage import QuantStorage
from backend.trainer import run_walk_forward_training


def main() -> None:
    parser = argparse.ArgumentParser(description="紫金矿业 (601899.SH) T+0 量化后端命令行工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill", help="回补历史分钟线与日线数据至 SQLite")
    p_bf.add_argument("--months", type=int, default=0, help="回补月数 (0=全量历史2019-至今)")
    p_bf.add_argument("--no-sector-5m", action="store_true", help="跳过金铜20强板块5m回补")

    p_tr = sub.add_parser("train", help="执行 Purged Walk-Forward 训练与 Bootstrap 压测")
    p_tr.add_argument("--timeframe", choices=["1m", "5m"], default="5m")
    p_tr.add_argument("--days", type=int, default=0, help="训练窗口交易日数 (0=全量已归档)")
    p_tr.add_argument("--folds", type=int, default=5)

    args = parser.parse_args()
    storage = QuantStorage(DB_PATH)

    if args.cmd == "backfill":
        collector = MarketDataCollector(storage)
        res = collector.backfill_history(
            months=args.months,
            include_sector_5m=not args.no_sector_5m,
            progress_cb=lambda msg, cur, tot: print(f"[{cur}/{tot}] {msg}"),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "train":
        res = run_walk_forward_training(
            storage,
            timeframe=args.timeframe,
            lookback_days=args.days,
            n_folds=args.folds,
            progress_cb=lambda msg, cur, tot: print(f"[{cur}/{tot}] {msg}"),
        )
        ho = {k: v for k, v in res.get("holdout_summary", {}).items() if k not in ("daily_curve", "recent_trades")}
        print(
            json.dumps(
                {
                    "run_id": res["run_id"],
                    "wf_range": res.get("wf_range"),
                    "selection_range": res.get("selection_range"),
                    "holdout_range": res.get("holdout_range"),
                    "data_snapshot": res.get("data_snapshot"),
                    "oos_summary": res["oos_summary"],
                    "holdout_summary": ho,
                    "stress_test": res["stress_test"],
                    "best_params": res["best_params"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
