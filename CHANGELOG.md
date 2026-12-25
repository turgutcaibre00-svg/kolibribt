# Changelog

## 0.9.0
- Strategy.sweep fast template path: detects `long: col > p, short: col < -p`
  with param-free exits and no advanced features; runs the batch threshold sweep
  (numba or Rust backend) instead of per-config rule eval + kernel. Parity with
  per-config path verified (including negative thresholds).
- Rust advanced kernel fast mode: when trailing/breakeven are disabled, the
  in-market loop jumps between events (block barrier summaries, time exit and
  exit-signal events) instead of bar-by-bar; parity across limit/stop/time/
  partial/sizing combinations verified.
- Docs site built with mkdocs-material and deployed to GitHub Pages
  (https://turgutcaibre00-svg.github.io/kolibribt/); docs/: index, quickstart,
  rules, api, benchmarks; mkdocs.yml; PyPI build (python -m build) checked with
  twine; release workflow template in ci/release-pypi.yml.
- Tests: 25 passed; parity 200/200.

## 0.8.0
- Fused rule -> bitset compilation (`CompiledExpression.eval_bits`): pure
  element-wise boolean rules (comparisons / `& | ~ and or not` / if-expressions
  without function calls) are JIT-compiled into a single numba loop that sets
  bitset words directly (no dense boolean array, no separate packbits pass).
  `Strategy._bits_for_rule` uses it for param-dependent rules. Bit-exact with
  `to_bits(eval(...))` (tests/test_rules.py).
- Bench (4M bars): `dev > thr` rule -> bitset 3.17 ms -> 2.69 ms; advanced
  Strategy.run (rust backend) ~46 ms vs ~56 ms numba; sweep still dominated by
  the advanced kernel + rule evaluation.

## 0.7.0
- Full Rust coverage of the advanced kernel: `kbt_simulate_advanced` in
  `rust/src/lib.rs` (trade log, trailing stop, breakeven, time exit, sizing
  modes, limit/stop entry orders, partial take-profit) with exact parity to the
  numba implementation across all feature combinations.
- `_rust.simulate_advanced` + dispatch in `_adv.simulate_advanced` (backend
  auto/rust/numba); `Strategy.run` with advanced features now uses Rust when
  available.
- Tests: `test_rust_advanced_matches_numba` (trades/day_eq/PnLs/trade-log
  fields). 22 passed; parity 200/200.
- Bench: fast batch sweep still 14.0 s vs 22.3 s numba (10k x 4M bars, 4
  threads). Advanced kernel parity timing is equal (~14.8 ms/run); advanced
  sweep 100 cfgs 13.5 s vs 15.3 s (rule evaluation dominates).

## 0.6.0
- Native Rust core (`rust/`, ctypes C ABI, no pyo3/wgpu deps): bitset simulator,
  AVX2 symmetric feature scans (f32/f64), parallel batch threshold sweep with
  Rust-side thread pool, parity with the numba kernels (tests/test_rust.py).
- Backend selection: `KOLIBRIBT_BACKEND=auto|rust|numba` (default auto: Rust when
  `kolibribt/_native/libkolibribt_core.so|dylib|dll` exists, else numba);
  build with `bash rust/build.sh`.
- `sweep_thresholds(..., on_result=callback)` streaming callback (exact, both
  backends).
- Bench (i7-5500U, 4 threads, 10k configs x 4M 1s bars): numba 22.3 s,
  Rust 14.0 s (~1.6x faster; ~1.40 ms/config). Parity first 20 exact.

## 0.5.0
- Limit/stop entry orders: `Strategy.entry_orders("limit"|"stop", pct=/ticks=/fraction=, ttl_bars=)`
  (gap-aware fills, limit without slippage, stop with slippage, order TTL in bars).
- Partial take-profit: `Strategy.partial_take_profit(fraction, second_target_...)`
  closes part of the position at TP1 (trade log reason `take_profit_partial`) and
  keeps the remainder with the same stop and optional second target.
- Advanced kernel defaults remain bit-identical to the fast bitset kernel
  (parity 200/200); trade log reasons extended with `take_profit_partial`.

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
