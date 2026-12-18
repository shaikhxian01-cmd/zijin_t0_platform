# V4.3 4 × 100,000-Trial Monte Carlo Discovery Lab (`mc_400k_lab`)

## Artifacts Included
- [`mc_400k_engine.c`](./mc_400k_engine.c): C99 point-in-time non-overlapping T+0 backtester (`eval_batch_mc4` / `eval_daily_trace4`) with nominal-scale tick quantization (`quantize_order_price`), `CONSERVATIVE_PENETRATION` fill rules, `ZERO_COMM_STATUTORY_TAX`, and same-bar tie breaking in favor of SL.
- [`run_mc_400k.py`](./run_mc_400k.py): Reproducible driver generating and evaluating all 400,000 parameter tuples across `EXP1`–`EXP4`, Dev-OOS checks (`1.0T`, `1.5T`, `2.0T`), 81-point local plateau perturbation grids, Deflated Sharpe Ratio (`N=387,048`, `n_days=287`), and pairwise Dev-OOS correlation matrix.
- [`mc_400k_results.json`](./mc_400k_results.json): Exact unedited JSON output produced by the 400,000-trial run (`400,000` sampled, `387,048` cost-valid, `2,187` Dev-Train gate survivors across `151` distinct families, `5` plateau-verified families).
- [`MANIFEST.json`](./MANIFEST.json): SHA-256 digests and fixed NumPy RNG seeds (`ctx=20261222`, `trials=20261223`).

## Random Seeds & Split Discipline
- **Context sampling RNG**: `np.random.default_rng(20261222)` (`n_ctx=12`: default config + 11 sampled `win_bars`, `vwap_weight`, `vol_break`, `consec_bear_limit`, `sector_weight`, `sector_crash_pct`).
- **Trial sampling RNG**: `np.random.default_rng(20261223)` generating `100,000` trials per experiment sequentially (`EXP1` -> `EXP4`).
- **Strict Split Boundaries**:
  - `Dev-Train`: first 80% of pre-holdout days (`2019-07-16` .. `2024-09-25`, `1,148` days) — **only** region eligible for parameter selection and `train_gate`.
  - `Dev-OOS`: remaining 20% of pre-holdout days (`2024-09-26` .. `2025-12-03`, `287` days).
  - `Unblinded Historical`: `2025-12-04` .. `2026-12-17` (diagnostics only).
  - `Forward Shadow Start`: strictly `trade_date > "2026-12-17"`.

## Local Reproduction Command
Requires archived `data/zijin_t0.db` (`1,687` days of `601899.SH` + gold/copper sector constituents) and a C99 compiler (`cc`):

```bash
python3 research/mc_400k_lab/run_mc_400k.py
```
