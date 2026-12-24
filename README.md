# KolibriBT

**A tiny, event-sparse, numba-jitted bar backtesting engine.** Built to sweep
**10,000 parameter sets over 4,000,000 one-second bars in seconds** — on a
dual-core laptop.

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

## Status

- [x] reference simulator + parity (daily equity, PnLs, drawdown, duration)
- [x] fused numba sparse signal scans (float32/float64)
- [x] block-summary barrier jumps + in-kernel drawdown
- [x] parallel threshold sweep (`workers`)
- [x] bitset signals + chunked vectorised threshold scans
- [x] orderflow Stage 1 integration (replaces vectorbt)
- [ ] tests as a pytest suite, CI
- [ ] general rule-expression scanner (arbitrary boolean rules, not only thresholds)

## License

MIT
