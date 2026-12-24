# KolibriBT

**A tiny, event-sparse, numba-jitted bar backtesting engine.** Born from the need
to sweep **10,000 parameter sets over 4,000,000 one-second bars in under two
minutes**.

> Kolibri (Turkish: *hummingbird*) — fast, small, hovers in place.

## Why

Vectorbt's `Portfolio.from_order_func` (Python callback through a flexible order
processor) costs ~0.72 s per million bars per configuration. A general-purpose
Rust engine like Manifold-BT lands around ~10 ms per million bars per config
(all cores) and gates 1-second bars + sweeps >256 behind a paid licence.

KolibriBT keeps only what a bar-by-bar TP/SL strategy needs, in a single
numba kernel, and never visits a bar where nothing can happen:

* signals are stored as **sorted sparse index lists** (`flatnonzero`), not
  dense arrays;
* while flat, the engine **jumps directly to the next entry signal bar**;
* only **in-market bars** (where TP/SL protection must be checked) are walked;
* the whole simulation is one `@njit(nogil=True)` function, so Python threads
  scale it across cores without processes or pickling.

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

Parity against the dense vectorbt reference: **150/150 random scenarios match**
(daily equity difference `0.0`, trade PnL lists identical to `< 1e-6`).

## Usage

```python
import numpy as np
import kolibribt as kbt

out = kbt.simulate(
    open_=o, high=h, low=l, close=c,
    long_entry=f > thr, long_exit=f < 0.0,
    short_entry=f < -thr, short_exit=f > 0.0,
    day_end=day_end,          # int64 bar indices of trading-day ends
    contracts=1, sl_stop=0.0005, tp_stop=0.001,
    fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0,
)
# out["day_eq"], out["in_market_eq"], out["pnls"], out["n_trades"]
```

Lower-level, no dense signal arrays needed:

```python
long_bars = np.flatnonzero(f > thr)    # sorted int64 bar indices
short_bars = np.flatnonzero(f < -thr)
xl_bars = np.flatnonzero(f < 0.0)
xs_bars = np.flatnonzero(f > 0.0)
day_eq, in_market_eq, pnls, n_trades = kbt.simulate_sparse_nb(
    o, h, l, c, long_bars, short_bars, xl_bars, xs_bars, day_end,
    1.0, 0.0005, 0.001, 0.00002, 0.00001, 100_000.0,
)
```

## Benchmark (1 symbol, 4,000,000 one-second bars, 70 trading days)

Measured on an AMD Ryzen 5 7600X (6 cores / 12 threads), single process,
Python threads (`nogil` numba):

| workload | workers=1 | workers=6 |
|---|---|---|
| worst case: dense signals (~1.1M trades/config) | 43.8 ms/config | **13.3 ms/config** |
| realistic: AR(1) feature, ~950 trades/config | 12.9 ms/config | **5.2 ms/config** |

Extrapolated: **10,000 configs × 4M bars ≈ 50 s** on 6 threads (realistic), and
≈130 s in the pathological dense-signal case. On an i7-5600U (2c/4t, ~2–3×
slower per core) that is roughly **2 minutes**, the design target.

Run it yourself:

```bash
python benchmarks/bench_sweep.py 200 6
python benchmarks/bench_parity.py
```

## Status

- [x] event-sparse numba simulator, parity verified
- [x] benchmark harness
- [ ] metrics module (Sharpe, max DD, PF, win rate, daily returns from `day_eq` / `in_market_eq` / `pnls`)
- [ ] parallel sweep API with rule callables
- [ ] orderflow `screen.py` integration
- [ ] packaging, CI, docs

## License

MIT
