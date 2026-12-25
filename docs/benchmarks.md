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
