# KolibriBT

**A tiny, event-sparse, numba/Rust backtesting engine for bars, tick/L2
orderflow and options.** Built to sweep **10,000 parameter sets over 4,000,000
one-second bars in seconds** — on a dual-core laptop.

> Kolibri (Turkish: *hummingbird*) — fast, small, hovers in place.

## Why

Vectorbt's `Portfolio.from_order_func` (Python callback through a flexible order
processor) costs ~0.72 s per million bars per configuration. General-purpose Rust
engines land around ~10 ms per million bars per config (all cores) and often gate
1-second bars and large sweeps behind paid licences.

KolibriBT keeps only what a bar-by-bar TP/SL strategy needs and exploits the
structure of the problem:

* **Sparse signal scans** — signals are sorted bar-index lists (`scan_gt`,
  `scan_lt`, `scan_symmetric`, `prepare_signals_fast`), generated in a single
  fused numba pass with no boolean temp arrays. `float32` features halve the
  memory traffic.
* **Bitset signals + chunked vectorised scans** — `sweep_thresholds` groups
  thresholds into chunks, reads cache-sized feature blocks once per chunk and
  compares against every threshold with threshold-major numpy broadcasting,
  packing results to `uint64` bitsets (`bitsets_symmetric`, `to_bits`), which
  the kernel consumes via word-level bit scans (`simulate_fast_bits_nb`). No
  dense index lists and no per-bar order-keeping scan are needed. For grids of
  >= 4 thresholds the sweep precomputes exact rank buckets once with
  `searchsorted` (`_threshold_buckets`) so every threshold's bitsets come from
  integer bucket comparisons, and the bitset kernel caches each direction's
  next exit-signal bit across trades (j is monotonic). Both are exact by
  construction and covered by parity tests.
* **Event-sparse in-market loop** — while flat the engine jumps straight to the
  next entry signal; while in a position it jumps between *events* (a barrier
  touched or an exit signal) using per-block high/low summaries
  (`prepare_blocks`, 128-bar blocks). Quiet bars are only marked to market.
* **In-kernel drawdown** — max drawdown and its duration are computed inside
  the kernel from the exact in-market equity path; no per-bar equity arrays are
  allocated or copied. Division is only evaluated on new troughs.
* **Parallel sweeps** — one `@njit(nogil=True)` call per config and Python
  threads across configs (`sweep_thresholds(..., workers=N)`), no processes, no
  pickling.
* **Parity first** — every optimisation is checked against the reference
  simulator: daily equity, trade PnLs, trade count, max drawdown and drawdown
  duration match exactly (200/200 random scenarios, 4 stop/target settings).

## Semantics (Nautilus-like, identical to the vectorbt reference)

1. Signals are evaluated at bar close and filled at the **next bar's open**
   (long entry `open*(1+slip)`, short entry `open*(1-slip)`).
2. TP/SL protection is active from the entry bar's open. Stop-market is
   gap-aware and pays slippage; take-profit is a gap-aware limit order with no
   slippage. If both stop and target are touched in one bar, the **stop is
   assumed first** (conservative).
3. Exit signals fill at the next open. On a protection-exit bar signals are not
   evaluated; on a signal-exit bar the same close is evaluated again (a new
   entry may be armed for the next open); a same-bar entry + protection exit
   re-evaluates the close.
4. An open position at the last bar is closed at the last close (exit fee only),
   matching vectorbt's closing trade record.
5. Fees are `abs(size) * price * fee_frac` per fill.
6. Drawdown statistics are computed over the in-market equity samples: peak
   starts at `init_cash` at bar -1; a barrier-exit bar contributes a sample of
   post-trade cash; signal exits at the open contribute no sample; duration is
   the longest `bar - peak_bar` underwater span (extended to `n_bars` when the
   last sample is still underwater).

## Usage

Single simulation (fast path):

```python
import numpy as np
import kolibribt as kbt

blocks = kbt.prepare_blocks(h, l)        # once per symbol (shared across configs)
xl = kbt.scan_lt(f, 0.0)                 # exit signals can be shared across the grid
xs = kbt.scan_gt(f, 0.0)
out = kbt.simulate_fast(
    open_=o, high=h, low=l, close=c,
    long_entry=f > thr, long_exit=f < 0.0,
    short_entry=f < -thr, short_exit=f > 0.0,
    day_end=day_end, blocks=blocks,
    contracts=1, sl_stop=0.0005, tp_stop=0.001,
    fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0,
)
# out["day_eq"], out["pnls"], out["n_trades"],
# out["max_drawdown_pct"], out["max_drawdown_duration_bars"]
```

Parallel threshold sweep (`feature > thr` long / `feature < -thr` short):

```python
results = kbt.sweep_thresholds(
    f32_feature, np.linspace(1.5, 3.5, 10_000),
    exit_long_bars=xl, exit_short_bars=xs,
    open_=o, high=h, low=l, close=c, day_end=day_end, blocks=blocks,
    contracts=1, sl_stop=0.0005, tp_stop=0.001,
    fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0,
    workers=4,
)
```

Low-level primitives are exported too: `scan_gt`, `scan_lt`, `scan_symmetric`,
`prepare_signals_fast`, `prepare_blocks`, `simulate_fast_nb`,
`simulate_fast_bits_nb`, `to_bits`, `bits_from_indices`, `bitsets_symmetric`,
`run_threshold_nb`. For `float32` features the threshold is rounded to
`float32` before comparison so the result is exactly reproducible against the
reference with the same rounded threshold value. The reference implementation (`simulate`,
`simulate_sparse_nb`, which records the in-market equity path) remains
available for parity tests.

## Benchmark

1 symbol, 4,000,000 one-second bars (70 trading days), AR(1) feature, 1,000
parameter combinations spanning `thr` 1.5..3.5 (avg ~270 trades/config),
Intel i7-5500U (2 cores / 4 threads), Linux, Python 3.13, numba 0.68:

| workload | workers=1 | workers=4 |
|---|---|---|
| threshold sweep (optimised, chunked bitsets) | ~10 ms/config* | **~2.8 ms/config*** |
| **10,000 configs × 4M bars, end-to-end** | — | **~28 s** |
| — with bucket-rank scan + cached exit bit (0.2.2) | — | **~27.6 s** |
| worst case: signal on every bar (~1.1M trades/config) | ~305 ms/config | ~132 ms/config |

\* average across the full threshold range. The threshold scan is memory-bound
(~3.7 ms/config single thread for 4M float32 bars); parallel workers overlap
scans with simulations.

Run it yourself:

```bash
python benchmarks/bench_parity.py
python benchmarks/bench_sweep.py 200 4
```

Reference points measured on the same class of workload:

| engine | ms / million bars / config |
|---|---|
| vectorbt `from_order_func` (flexible, Python callback) | ~720 |
| Manifold-BT (all cores, Community tier: 1m bars, ≤256 combos) | ~10 |
| **KolibriBT fast path (4 threads, i7-5500U)** | **~0.7** |



## Library API (0.3)

Beyond the low-level kernels, KolibriBT ships a small vectorbt-style research layer:

```python
import kolibribt as kbt

strategy = (
    kbt.Strategy.create("microprice")
    .long_entry("microprice_dev > thr")          # rule DSL -> numba
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)

res = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
res.stats()            # dict: sharpe, sortino, calmar, PF, DD, win_rate, ...
res.equity()           # pandas Series (or numpy)
res.trades()           # DataFrame of closed trades
res.to_html("tearsheet.html")   # standalone HTML report (SVG, no deps)

sweep = strategy.sweep(data, day_end=day_end, workers=4)
sweep.best("net_sharpe")          # Result
sweep.to_dataframe()              # one row per parameter combo
sweep.heatmap("thr", "rr", metric="net_sharpe")

wf = strategy.walk_forward(data, day_end=day_end, train_days=20, test_days=5)
wf.summary()                      # positive_frac, combined_return_pct

mc = kbt.validation.monte_carlo(res.day_eq, n_paths=1000)
kbt.validation.deflated_sharpe_ratio(rets, n_trials=10, var_sr=0.01)
kbt.validation.pbo_cscv(returns_matrix, n_splits=10)

kbt.from_signals(open_=o, high=h, low=l, close=c,
                 long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
                 day_end=day_end, sl_stop=0.0005, tp_stop=0.001)
```

Additional 0.4 features:

- **Trade log** — `res.trades()` includes entry/exit bar indices, prices, side,
  exit reason (`stop`, `take_profit`, `signal`, `time`, `end_of_data`), bars
  held and PnL.
- **Order/position management** — `.trailing_stop(...)`, `.breakeven(trigger=...)`,
  `.exit_after_bars(n)`, `.entry_orders("market"|"limit"|"stop", pct=/ticks=/fraction=, ttl_bars=)`,
  `.partial_take_profit(fraction, second_target_pct=...)`, and
  `.sizing("fixed"|"risk"|"notional"|"leverage", value)` (risk sizing needs a stop-loss).
- **Multi-symbol** — `strategy.run({"MNQ": df1, "MES": df2}, day_end=...)` and
  `sweep`/`random_sweep` across symbols (equal or custom weights; combined
  daily-return equity, per-symbol trade log).
- **Rich results & export** — `res.equity()`, `res.returns()`, `res.drawdown()`,
  `res.monthly_returns()`, `res.drawdowns_table()`, `res.summary()`,
  `res.validation_report(...)`, `res.export(dir)` (equity/trades parquet,
  stats.json, tearsheet.html).
- **Sweeps** — `strategy.random_sweep(data, {"thr": (0.4, 1.4)}, n_samples=200)`;
  `SweepResult.robustness()` (plateau score via grid neighbours),
  `top_configs()`, `validation_report()` (PBO via CSCV + DSR across trials),
  `save(dir)`.
- **Metrics** — drawdown episodes table, distribution stats (skew/kurtosis,
  VaR95/CVaR95), alpha/beta/correlation/information ratio vs a benchmark.

What is included:

- **Rule DSL (`kolibribt.rules`)** — safe AST validation + numba compilation;
  comparisons, boolean ops, arithmetic, `if/else`, and indicators/rolling
  functions (`rolling_mean/std/min/max`, `ema`, `rsi`, `atr`, `vwap`, `zscore`,
  `bb_upper/lower`, `cross_above/below`, `shift`, `diff`, ...).
- **Indicators (`kolibribt.indicators`)** — numba implementations of the above
  plus `sma`, `wma`, `true_range`, `bollinger_bands`.
- **Strategy API (`kolibribt.strategy`)** — fluent builder, `Result`/`SweepResult`/
  `WalkForwardResult`, `from_signals`, parallel `sweep` over parameter grids,
  rolling/anchored `walk_forward` with per-window re-selection, tick/pct/fraction
  stop-loss and take-profit, fee/slippage fractions, price multiplier, arbitrary
  feature columns.
- **Metrics (`kolibribt.metrics`)** — Sharpe, Sortino, Calmar, max drawdown and
  duration, CAGR, profit factor, win rate, expectancy, trades/month, monthly
  returns table; `None` for undefined statistics.
- **Validation (`kolibribt.validation`)** — circular block-bootstrap Monte Carlo,
  Expected Max Sharpe / Deflated Sharpe Ratio, PBO via CSCV (with optional
  purge/embargo), walk-forward split helper.
- **IO (`kolibribt.io`)** — CSV/Parquet loaders (pandas optional), bar-frame
  normalization, CME-style trading-day inference from `ts_event` in a timezone.
- **Reports/plots (`kolibribt.report`, `kolibribt.plotting`)** — dependency-free
  HTML tearsheet with inline SVG equity/drawdown and monthly table; optional
  matplotlib helpers (`pip install "kolibribt[plot]"`).

See `examples/` (quickstart, sweep, validation, report, advanced, ticks/L2, options)
and `docs/` for details.
Documentation site: https://turgutcaibre00-svg.github.io/kolibribt/

**Fast sweep template:** when `sweep` is called with `long_entry = "<col> > p"`,
`short_entry = "<col> < -p"`, param-independent exits and no advanced features,
the sweep is routed through the batch threshold engine (numba/Rust), avoiding
per-config rule evaluation (~4 ms/config vs ~10-15 ms/config).

## Tick, L2 orderflow and options (0.10)

KolibriBT now also handles tick/quote data, L2 depth snapshots and multi-leg
options, with Numba kernels and the same `Result` API (`stats()`, `trades()`,
`equity()`, `export()`).

```python
import kolibribt as kbt

# L2 orderflow features (top-of-book or depth-level arrays)
f = kbt.l2_features(bid_px, bid_sz, ask_px, ask_sz, tick_size=0.25,
                    trade_size=trade_sz, trade_side=trade_side, window=100)
# f["microprice_dev"], f["ofi"], f["obi"], f["depth_imbalance"], f["trade_imbalance"], ...

# tick/quote backtest: signals fill at i + 1 + latency_events
res_tick = kbt.simulate_ticks(
    bid, ask, long_entry, long_exit, short_entry, short_exit,
    tick_size=0.25, stop_ticks=16, target_ticks=32, slippage_ticks=1,
    fee_per_side_usd=0.94, multiplier=2.0, day_end=day_end,
)

# L2 backtest: market orders sweep displayed bid/ask levels (VWAP impact)
res_l2 = kbt.simulate_l2(
    bid_px, bid_sz, ask_px, ask_sz,
    long_entry, long_exit, short_entry, short_exit,
    contracts=2.0, fee_per_side_usd=0.94, multiplier=2.0, day_end=day_end,
)

# options: Black-Scholes price/greeks/IV + structures + multi-leg backtest
price = kbt.bs_price(100, 100, 1.0, 0.03, 0.22, "call", 0.01)
iv = kbt.implied_volatility(price, 100, 100, 1.0, 0.03, "call", 0.01)
legs = kbt.iron_condor(85, 95, 105, 115, expiry_idx=59, vol=0.22)
res_opt = kbt.simulate_options(
    legs, spot, entry_signal, exit_signal,
    rate=0.03, default_vol=0.22, periods_per_year=252,
    fee_per_contract=0.75, slippage_frac=0.001, day_end=day_end,
)
```

Data helpers: `ticks_from_dataframe`, `l2_from_dataframe`, `load_ticks`,
`load_l2` (per-level `bid_px_0/bid_sz_0/...` or top-of-book Parquet/CSV).
See `docs/tick_l2.md`, `docs/options.md`, `examples/06_ticks_l2.py` and
`examples/07_options.py`.

Measured locally (Debian, Python 3.13, numba 0.68, deterministic synthetic data):

| benchmark | result |
|---|---|
| 1,000,000 tick events: features (`microprice`, `obi`, `ofi`, `trade_imbalance`) | ~58 ms |
| 1,000,000 tick events: `simulate_ticks` (stop/target/fees/slip) | ~10 ms (~100M events/s) |
| 200,000 L2 snapshots x 10 levels: `l2_features` | ~41 ms |
| 200,000 L2 snapshots x 10 levels: `simulate_l2` | ~3 ms (~67M events/s) |
| 1,000,000 Black-Scholes prices / greeks sets | ~0.6 s (~1.7M/s) |
| 100,000 implied volatilities (round-trip max err 1e-10) | ~0.1 s (~1M/s) |
| 100,000 bars x 4-leg iron condor backtest | ~0.2 s |

Run them with `python benchmarks/bench_tick_l2.py` and
`python benchmarks/bench_options.py`.

## Native Rust core (0.11)

A Rust core lives in `rust/` (cdylib with a C ABI, loaded via `ctypes`; no pyo3
or other crates needed). It implements the bitset simulator, AVX2 symmetric
feature scans and a Rust-side parallel batch threshold sweep.

```bash
bash rust/build.sh          # cargo build --release, copies lib into kolibribt/_native/
KOLIBRIBT_BACKEND=auto      # auto | rust | numba  (auto uses rust if the lib exists)
python benchmarks/bench_rust_vs_numba.py 10000
```

Measured on i7-5500U (2c/4t), 10,000 thresholds x 4,000,000 1s bars, 4 workers:

| backend | time | ms/config |
|---|---|---|
| numba | 22.3 s | 2.23 |
| **Rust (AVX2 + Rust thread pool)** | **14.0 s** | **1.40** (~1.6x faster) |
| Rust, 1 thread | 28.5 s | 2.85 |

The advanced kernel (trade log, trailing/breakeven, time exit, sizing modes,
limit/stop entries, partial take-profit) is ported to Rust as well and selected
automatically by `Strategy.run`. Exact parity with the numba kernels is covered by `tests/test_rust.py`
(bit-exact scan, day_eq, PnLs, drawdown and sweep results; also Strategy fast
path with the Rust backend).

**0.11 — every hot engine is also Rust:** `rust/src/tick.rs` implements the
tick/L2 orderflow features and depth-sweep backtester; `rust/src/options.rs`
implements cancellation-safe Black-Scholes price/greeks, bracketed Newton IV,
and the multi-leg options backtester. The Python API dispatches to the native
core automatically (`KOLIBRIBT_BACKEND=auto`); Numba is retained only as an
optional fallback (`KOLIBRIBT_BACKEND=numba`). Parity is checked by
`tests/test_rust_tick_options_parity.py` plus `cargo test --release`.

A standalone pure-Rust binary is included:

```bash
cargo build --release --manifest-path rust/Cargo.toml --bin kolibri_rs
./rust/target/release/kolibri_rs bench
# pure Rust: 1M BS prices ~109 ms, 1M greeks ~156 ms, 100k IV ~70 ms,
#            100k bars x4-leg iron condor backtest ~2 ms
```

The Python-API Rust path measured locally: options backtest **~53 ms** per
100k bars × 4-leg (Numba ~244 ms, ~4.6× faster); tick/L2 kernels remain within
~1.2× of Numba. Migration triage used `rust-anything analyze` (v6.4.0); see
`docs/rust-core.md` for architecture, parity gates and the 0.11 benchmark
matrix.

## Status

- [x] reference simulator + parity (daily equity, PnLs, drawdown, duration)
- [x] fused numba sparse signal scans (float32/float64)
- [x] block-summary barrier jumps + in-kernel drawdown
- [x] parallel threshold sweep (`workers`)
- [x] bitset signals + chunked vectorised threshold scans
- [x] orderflow Stage 1 integration (replaces vectorbt)
- [x] rule DSL -> numba (arbitrary element-wise rules + indicators)
- [x] Strategy / Result / SweepResult fluent API, from_signals
- [x] metrics, Monte Carlo, Deflated Sharpe, PBO (CSCV), walk-forward
- [x] indicator library, CSV/Parquet loaders, trading-day inference
- [x] HTML tearsheet (SVG), optional matplotlib plotting
- [x] trailing stops / breakeven / time exits / position sizing / partial TP / limit-stop entries
- [x] pytest suite (parity, rules, API, metrics/validation, tick/L2, options) + CI template
- [x] PyPI package (`kolibribt`), mkdocs docs site, examples 01–07
- [x] tick/quote + L2 depth orderflow features and backtesters
- [x] full Rust compute core for bar, tick/L2 and options (+ pure-Rust CLI benchmark)
- [x] Black-Scholes price/greeks/implied vol + multi-leg options backtester
- [ ] order-book queue-position / MBO replay (roadmap)
- [ ] American-exercise / full option-chain surface calibration (roadmap)

## License

MIT
