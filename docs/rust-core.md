# Rust core

KolibriBT's compute path is Rust-first. The Python package is the public API /
reporting / IO layer; all hot loops have a native Rust implementation behind a
C ABI shared library (`kolibribt/_native/libkolibribt_core.so|dylib|dll`).

## What lives in Rust

| Module | Contents |
|---|---|
| `rust/src/lib.rs` | bar bitset scan, fast simulator, parallel threshold sweep, advanced bar kernel (trailing/breakeven/time/partial/sizing/limit-stop) |
| `rust/src/tick.rs` | microprice, spread, OBI, depth imbalance, OFI, trade-flow imbalance, trade delta, depth VWAP, tick/quote & L2 depth-sweep simulators |
| `rust/src/indicators.rs` | technical indicators: shift/diff/change, rolling mean/std/min/max, zscore, ema/wma/rsi, true range/ATR, VWAP, Bollinger, cross, clip |
| `rust/src/metrics.rs` | daily returns, Sharpe/Sortino/Calmar, drawdown/duration, profit factor, trade & distribution stats, alpha/beta |
| `rust/src/io_parquet.rs` | pure-Rust Parquet reader (arrow-rs; numeric/bool/timestamp columns) |
| `rust/src/io_csv.rs` | pure-Rust CSV parser (numeric/ts columns -> JSON arrays) |
| `rust/src/validation.rs` | expected max Sharpe, Deflated Sharpe, PBO/CSCV, block-bootstrap Monte Carlo |
| `rust/src/strategy.rs` | single-symbol Strategy run: rule strings -> bitsets -> advanced kernel (C ABI, Rust-managed result buffers) |
| `rust/src/rules.rs` | safe rule DSL parser/validator/evaluator (float64 arrays, functions/indicators, bitset output) |
| `rust/src/options.rs` | Black-Scholes price/greeks (cancellation-safe OTM/parity), bracketed Newton implied volatility, multi-leg options backtester |
| `rust/src/bin/kolibri_rs.rs` | pure-Rust CLI: `bench`, `run <csv> <spec.json>`, `sweep <csv> <spec.json>` |

The Rust core is the only backend (`KOLIBRIBT_BACKEND=rust` or `auto`). The
legacy Python/JIT fallback was removed in 0.13; if the native library is missing
building with `bash rust/build.sh` is required.

## Build and verify

```bash
bash rust/build.sh
cargo test --release --manifest-path rust/Cargo.toml
cargo run --release --manifest-path rust/Cargo.toml --bin kolibri_rs -- bench
python -m pytest tests -q --no-header
```

Regression gates:

- `tests/test_rust.py`: Rust bar engines, sweep vs single-run parity, advanced
  kernels and Strategy orchestration.
- `tests/test_rust_tick_options_parity.py`: tick/L2 features and simulations,
  indicators, rules, metrics/validation and options against independent NumPy/
  Black-Scholes checks.
- Rust unit tests: quote simulation basics, BS known values + put-call parity,
  IV round-trip, options backtest.

## Migration workflow (Rust Anything)

`rust-anything` (v6.4.0) was run on the repository with
`rust-anything analyze . --lang python`. It flagged the dynamic rule
expression layer (`eval`/rule DSL) as a manual port and numpy array parameters
as needing explicit array contracts; the numeric kernels were ported manually
against recorded/golden expected values (the same fixture outputs as the Python
tests) and verified with the parity tests above. `rust-anything analyze` output
can be reproduced with the command in the repo root.

## Native benchmark snapshot

Local Debian, Python 3.13, release Rust:

- 100k bars × 4-leg iron condor: Rust Python API ~53 ms, pure Rust 2.0 ms.
- 1M BS prices: Python API ~0.6 s, pure Rust 109 ms; 100k IV pure Rust 70 ms.
- 1M tick events: features ~49–65 ms, quote sim ~18–23 ms; 200k ×10 L2 sim
  ~3–5 ms.

All hot paths now share one dependency-free Rust core; legacy JIT/Python fallback
code was removed in 0.13.
