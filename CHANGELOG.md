# Changelog

## 0.13.0
- **Legacy JIT/Python backend removed**; the native Rust core is the only
  execution engine for bars, tick/L2 orderflow, indicators, rules, metrics,
  validation and options. `KOLIBRIBT_BACKEND` accepts `auto` or `rust`.
- Removed the legacy JIT dependency/extra from `pyproject.toml`; package size
  and import RSS are lower and CI only needs NumPy/pandas/arrow Rust crates.
- Public low-level API cleaned up: `simulate_sparse`, `simulate_fast_bits`,
  `run_threshold` replace the old `*_nb` names.
- Test suite rewritten for Rust-only kernels (46 tests) including independent
  NumPy/Black-Scholes checks and golden Strategy snapshots.
- CI template builds the Rust core (`bash rust/build.sh`), runs `cargo test`,
  pytest and builds wheel/sdist; release template publishes on tag.
- Version bump to 0.13.0. Historical entries below describe earlier releases
  that still had an optional JIT fallback.

## 0.12.0
- Pure-Rust CLI strategy execution: `kolibri_rs run <bars.csv> <strategy.json> [out.json]`
  and `kolibri_rs sweep <bars.csv> <strategy.json> [out.json]` (rule strings,
  params, risk/fees/slippage, day-end equity, trades summary, JSON output).
  Python API is now optional compatibility layer; server can run Rust binary only.
- Rust strategy runner (`kbt_strategy_run`) is the shared engine for CLI and
  thin Python bindings; full pipeline can run without Python.

## 0.11.13
- Binary IO format (`io_bin.rs`): header JSON (tiny) + raw contiguous f64/i64
  column bytes; CSV / Parquet / Feather Rust readers now return binary tables
  via C ABI instead of huge JSON strings. Python `_rust.io_table_to_arrays`
  parses only the tiny header, copies column views directly into numpy arrays,
  then frees the Rust buffer. Eliminates large JSON parse/list memory spikes.
- Existing CSV/Parquet/Feather parity tests pass through the binary path.

## 0.11.12
- Remove numba from default import/runtime path: `_lazy_numba.njit` shim uses
  real numba only when `KOLIBRIBT_BACKEND=numba`; default Rust backend never
  imports numba. `import kolibribt` RSS measured 93 MB -> 36 MB (~57 MB saved
  per Python worker); numba moved to optional extra `[numba]`.
- Late NumPy-only Python fallback functions remain plain Python if invoked.
- Binary/streaming IO replacement for JSON reader remains next step.

## 0.11.11
- RAM: IO table conversion pops raw JSON columns as it converts them (avoids
  retaining all Python lists + final arrays simultaneously); Stage2 signal cache
  LRU reduced to 2 and finalize avoids extra eq copy (orderflow repo).
- 47 tests pass.

## 0.11.10
- Rust `kbt_walk_forward_splits` (rolling/anchored window indices) + Python
  validation.walk_forward_splits dispatch.
- Strategy single-run + sweep/WF per-run are Rust; remaining outer loops are
  thin Python wrappers (kept for API object creation and pandas/NumPy glue).

## 0.11.9
- Rust strategy runner (`rust/src/strategy.rs`): single-symbol rule-string ->
  bitset -> advanced kernel orchestration via C ABI (`kbt_strategy_run`),
  Rust-managed output buffers + free functions. `Strategy._run_one` dispatches
  here when backend=rust (rules strings, full advanced/sizing/trade-log config);
  Python fallback retained. Sweep/walk-forward/multi-symbol now execute their
  per-config/per-symbol runs through the Rust strategy core; outer loops remain
  thin Python for now.
- Rust-vs-Python parity: golden snapshots and full 47-test suite pass on Rust
  and numba fallback.

## 0.11.8
- Strategy `from_signals` dispatches its fast bit kernel to the Rust core
  (`kbt_simulate_fast_bits`) when backend=rust; numba fallback retained.
- Phase 0 golden baseline + strategy migration plan committed; next phases port
  StrategySpec/Run/Sweep/WalkForward orchestration to Rust.

## 0.11.7
- Feather/Arrow-IPC Rust reader enabled with arrow-ipc lz4 feature; `io._read_table`
  dispatches parquet/feather/arrow/ipc to Rust with pandas fallback; parity test
  added. Remaining non-visual Python: Strategy/sweep/walk-forward orchestration.

## 0.11.6
- Pure-Rust Parquet reader (`rust/src/io_parquet.rs`, apache/arrow-rs 60.2):
  numeric/boolean/timestamp columns -> JSON arrays; `io.load_parquet` dispatches
  to Rust with pandas fallback. Feather/Arrow-IPC remains pandas fallback
  (FileReader integration needs a follow-up). Snappy support; zstd disabled due
  local cc-rs toolchain issue on this machine.
- Rust-vs-pandas Parquet parity check; remaining non-visual Python: Feather/Arrow
  IPC, Strategy/sweep/walk-forward orchestration.

## 0.11.5
- Pure-Rust CSV reader (`rust/src/io_csv.rs`) returning column arrays as JSON;
  `io.load_csv` dispatches to Rust (Parquet/Arrow still pandas). Rust-vs-pandas
  CSV parity test. Rust unit tests 10 passed.
- Remaining non-visual Python: Parquet/Arrow IO and Strategy/sweep/walk-forward
  orchestration.

## 0.11.4
- Pure-Rust validation core (`rust/src/validation.rs`): expected max Sharpe,
  deflated Sharpe ratio, PBO/CSCV, circular block-bootstrap Monte Carlo.
  Rust C ABI + Python dispatch in `validation.py` with NumPy fallback.
- Parity test for deterministic validation functions (expected max Sharpe + DSR).
  `walk_forward_splits` helper remains a tiny Python generator (index slicing).
- Tests: 43 passed Rust; Numba fallback; Rust unit tests 9 passed.

## 0.11.3
- Pure-Rust metrics core (`rust/src/metrics.rs`): daily returns, Sharpe, Sortino,
  max drawdown/duration, Calmar, total return, CAGR, profit factor, trade stats,
  distribution stats (VaR/CVaR) and alpha/beta. Python `kolibribt.metrics`
  dispatches to Rust when available; NumPy fallback retained.
- Rust-vs-Python metrics parity test (all values within 1e-9 / 1e-10).
- Tests: 42 passed on Rust and Numba fallback; Rust unit tests 8 passed.

## 0.11.2
- Pure-Rust rule DSL (`rust/src/rules.rs`): tokenizer, recursive-descent parser,
  name validation (columns/params/function whitelist), arithmetic/comparison/
  boolean/conditional expressions, chained comparisons, indicator/helper calls,
  evaluation to bool mask and fused bitset output.
- Python `compile_expression` dispatches to Rust when available; Numba/AST
  compiler retained as fallback. Rust-vs-Numba parity test covers 20 rule cases
  including indicators, if/else, clip, where, eval and eval_bits; error handling
  (unknown names/functions/unsafe syntax) preserved.
- Tests: 41 passed on Rust, Numba fallback verified; Rust unit tests 7 passed.

## 0.11.1
- Pure-Rust technical indicators (`rust/src/indicators.rs`): shift, diff, change,
  rolling mean/std/min/max, zscore, ema, wma, rsi, true_range, atr, vwap,
  Bollinger bands, cross_above/cross_below, clip. Python indicator API dispatches
  to Rust automatically (`KOLIBRIBT_BACKEND=auto`), Numba fallback retained.
- Rust vs Numba parity test for all indicators (NaN semantics included); all
  `true_range`/`atr` NaN propagation fixed to match NumPy.
- Tests: 40 passed on both Rust and Numba backends; Rust unit tests 6 passed.

## 0.11.0
- **Full Rust compute core**: the native crate now implements every hot engine:
  bar bitset/advanced/sweep (existing), tick/quote and L2 orderflow features,
  depth-sweep quote/L2 backtesters, Black-Scholes price/greeks, implied
  volatility, and the multi-leg options backtester. Python API (`kolibribt.tick`,
  `kolibribt.options`, `Strategy`) keeps the same signatures and dispatches to
  Rust automatically (`KOLIBRIBT_BACKEND=auto`); Numba remains an optional
  fallback (`KOLIBRIBT_BACKEND=numba`).
- New pure-Rust CLI binary `kolibri_rs` (`cargo run --release --bin kolibri_rs -- bench`)
  for standalone native benchmarks of tick/L2/options kernels.
- Golden-trace / parity tests: `tests/test_rust_tick_options_parity.py` compares
  Rust vs Numba tick/L2 features, simulations, BS/greeks/IV and option backtest;
  Rust unit tests cover quote simulation, BS parity, IV round-trip and options
  backtest.
- Rust Anything (v6.4.0) analysis workflow used for migration triage
  (`analyze --lang python`); PyO3-less C ABI bridge is already in place for the
  Python package. RAM/startup profile and deterministic parity remain the gates.
- Benchmarks (local Debian, Python 3.13): Rust options backtest 100k bars x 4
  legs 53 ms via Python API (Numba 244 ms, ~4.6x) and 2.0 ms pure Rust; pure
  Rust 1M BS prices 109 ms, 1M greeks 156 ms, 100k IV 70 ms; tick/L2 Rust and
  Numba are within ~1.2x (tick sim ~21 ms vs 18 ms per 1M events). Tests: 39 passed
  on both Rust and Numba backends.

## 0.10.0
- Tick/quote and L2 orderflow support (`kolibribt.tick`): numba microprice,
  spread, order-book / depth imbalance, best-level OFI, rolling trade-flow
  imbalance and cumulative delta; tick/quote backtester and L2 depth-sweep
  backtester with latency in events, slippage ticks, gap-aware stop/target,
  fixed per-contract fees, daily equity/trade log (`TickResult`).
- Options support (`kolibribt.options`): Numba Black-Scholes price/greeks with
  dividend yield (cancellation-safe OTM/parity evaluation), bracketed Newton
  implied volatility, payoff/diagram helpers, `OptionLeg` + straddles,
  strangles, vertical spreads, iron condor and collar factories, and a
  multi-leg cash-settled options backtester (`simulate_options`) using observed
  premiums or Black-Scholes marks with expiry settlement, fees and slippage.
- Data helpers: `ticks_from_dataframe`, `l2_from_dataframe`, `load_ticks`,
  `load_l2` (per-level or top-of-book Parquet/CSV snapshots).
- Benchmarks: `benchmarks/bench_tick_l2.py` (1M tick events: ~10 ms simulate,
  ~58 ms features; 200k x10 L2 snapshots: ~3 ms simulate, ~41 ms features) and
  `benchmarks/bench_options.py` (1M BS prices ~0.6 s, 100k IVs ~0.1 s,
  100k bars x4-leg iron condor ~0.2 s).
- Productization: proper PyPI metadata/URLs/keywords/classifiers, docs pages
  for tick/L2 and options, examples 06/07, expanded tests (37 passed).
- Tests: tick/L2 features, quote/L2 execution, latency/brackets/shorts,
  DataFrame/Parquet loaders; BS known values/parity/greeks/IV, structures,
  premium exactness, expiry/end-of-data, multi-leg model backtest.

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
