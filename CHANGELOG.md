# Changelog

## 0.4.0
- Trade log in `Result.trades()` (entry/exit idx, prices, side, reason, bars held, PnL).
- Advanced kernel: trailing stop, breakeven trigger, time exit (`exit_after_bars`),
  sizing modes (`fixed`, `risk`, `notional`, `leverage`); default behaviour is
  bit-identical to the fast bitset kernel (parity tested).
- Multi-symbol `Strategy.run` / `sweep` / `random_sweep` (equal or custom weights).
- Result helpers: `returns()`, `drawdown()`, `monthly_returns()`, `drawdowns_table()`,
  `summary()`, `validation_report()`, `export(dir)`; HTML report includes trades.
- Sweeps: `random_sweep`, `SweepResult.robustness()` (plateau score),
  `top_configs()`, `validation_report()` (PBO + DSR), `to_parquet()`, `save()`.
- Metrics: `drawdowns_table`, `distribution_stats` (skew/kurtosis/VaR/CVaR),
  `alpha_beta`; `stats()` now also reports distribution stats.

## 0.3.0
- Rule DSL compiled with numba, indicator library, Strategy/Result/Sweep/WF API,
  metrics, validation (MC/DSR/PBO), IO, HTML report, plotting, docs, examples, tests.

## 0.2.3
- Exact-only micro-optimisations: fixed `to_bits` buffer size/copy, scalar
  day-end tracking, inline helpers, chunk size 16.

## 0.2.2
- Rank-bucket threshold scans (searchsorted), cached next-exit bit cursor.

## 0.2.1
- Bitset signals + chunked vectorised threshold scans.

## 0.2.0
- Fast path: fused sparse scans, block-summary barrier jumps, in-kernel drawdown,
  parallel threshold sweep.

## 0.1.0
- Initial event-sparse numba simulator + parity benchmark.
