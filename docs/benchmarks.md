# Benchmarks

Environment: Intel i7-5500U (2 cores / 4 threads), Linux, Python 3.13,
numba 0.68. Workload: 4,000,000 one-second bars (70 trading days), AR(1)
order-flow feature, 10,000 thresholds (avg ~270 trades/config).

| engine | time | ms/config |
|---|---|---|
| numba bitset sweep (chunked rank-bucket scans) | 22.3 s | 2.23 |
| **Rust core (AVX2 scans + Rust thread pool)** | **14.0 s** | **1.40** |
| Rust, 1 thread | 28.5 s | 2.85 |

Defaults are bit-identical between numba and Rust (`benchmarks/bench_parity.py`
200/200, `tests/test_rust.py`). Reproduce with:

```bash
bash rust/build.sh
python benchmarks/bench_rust_vs_numba.py 10000
```


## Tick / L2 orderflow (0.10)

Deterministic synthetic data, same local environment (`python benchmarks/bench_tick_l2.py`):

| workload | time |
|---|---:|
| 1,000,000 tick events, features (`microprice`, `obi`, `ofi`, `trade_imbalance`) | ~58 ms |
| 1,000,000 tick events, `simulate_ticks` (brackets/fees/slip) | ~10 ms (~100M events/s) |
| 200,000 L2 snapshots × 10 levels, `l2_features` | ~41 ms |
| 200,000 L2 snapshots × 10 levels, `simulate_l2` (depth sweep) | ~3 ms (~67M events/s) |

## Options (0.10)

`python benchmarks/bench_options.py`:

| workload | time |
|---|---:|
| 1,000,000 Black-Scholes prices | ~0.59 s (~1.7M prices/s) |
| 1,000,000 greeks sets | ~0.64 s (~1.6M/s) |
| 100,000 implied volatilities (OTM liquid range, max round-trip error 1e-10) | ~0.10 s (~1M/s) |
| 100,000 bars × 4-leg iron condor multi-leg backtest | ~0.21 s |

All benchmark data is synthetic for timing only, not a research/data substitute.


## 0.11 Rust core vs Numba fallback (Python API and pure Rust CLI)

Same synthetic data; `KOLIBRIBT_BACKEND=auto` (Rust) vs `numba`:

| workload | Numba | Rust via Python API | Pure Rust CLI (`kolibri_rs`) |
|---|---:|---:|---:|
| 1M tick features | ~55 ms | ~49 ms | ~65 ms |
| 1M tick quote simulation | ~18 ms | ~23 ms | ~21 ms |
| 200k x10 L2 features | ~37 ms | ~42 ms | ~11 ms (depth imbalance) |
| 200k x10 L2 simulation | ~3.2 ms | ~4.8 ms | ~4.7 ms |
| 1M Black-Scholes prices | ~653 ms | ~592 ms | **~109 ms** |
| 1M greeks sets | ~668 ms | ~549 ms | **~156 ms** |
| 100k implied volatilities | ~123 ms | ~112 ms | **~70 ms** |
| 100k bars x 4-leg iron condor backtest | ~244 ms | **~53 ms** | **~2 ms** |

Pure-Rust CLI: `cargo run --release --bin kolibri_rs -- bench`. Tick/L2 are
already near-optimal in Numba (within ~1.2x); the largest gains are in options
kernels and in removing Python/Numba/Wrapper overhead for native deployments.
Parity: `tests/test_rust_tick_options_parity.py` (Rust vs Numba) + 5 Rust unit
tests.
