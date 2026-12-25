"""Benchmark option pricing, greeks, implied vol and multi-leg backtesting.

Run: python benchmarks/bench_options.py [pricing_points] [iv_points] [backtest_bars]
All data is synthetic for timing only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kolibribt as kbt  # noqa: E402


def main() -> None:
    n_price = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    n_iv = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    n_bt = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
    rng = np.random.default_rng(123)

    # warm up native kernels
    kbt.bs_price(100.0, 100.0, 1.0, 0.02, 0.2, "call")
    kbt.bs_greeks(100.0, 100.0, 1.0, 0.02, 0.2, "call")
    kbt.implied_volatility(8.0, 100.0, 100.0, 1.0, 0.0, "call")

    S = rng.uniform(50.0, 200.0, n_price)
    K = S * rng.uniform(0.85, 1.15, n_price)
    T = rng.uniform(1 / 252, 2.0, n_price)
    vol = rng.uniform(0.08, 0.8, n_price)
    right = np.where(rng.random(n_price) < 0.5, "call", "put")

    t0 = time.perf_counter()
    prices = kbt.bs_price(S, K, T, 0.03, vol, right, 0.01)
    t_price = time.perf_counter() - t0
    t0 = time.perf_counter()
    g = kbt.bs_greeks(S, K, T, 0.03, vol, right, 0.01)
    t_greeks = time.perf_counter() - t0

    # IV roundtrip on liquid near-the-money options (OTM side, 1 week..1 year)
    Si = rng.uniform(50.0, 200.0, n_iv)
    Ki = Si * rng.uniform(0.90, 1.10, n_iv)
    Ti = rng.uniform(7 / 252, 1.0, n_iv)
    vi = rng.uniform(0.10, 0.60, n_iv)
    ri = np.where(Ki >= Si, "call", "put")
    pi = kbt.bs_price(Si, Ki, Ti, 0.03, vi, ri, 0.01)
    t0 = time.perf_counter()
    iv = kbt.implied_volatility(pi, Si, Ki, Ti, 0.03, ri, 0.01)
    t_iv = time.perf_counter() - t0
    fin = np.isfinite(iv)
    err = np.abs(iv[fin] - vi[fin]) if np.any(fin) else np.array([np.nan])
    max_err = float(np.max(err))
    p99_err = float(np.percentile(err, 99))
    recovered = float(np.mean(fin))

    # multi-leg model-priced backtest
    spot = 100.0 + np.cumsum(rng.normal(0.0, 0.15, n_bt))
    ent = np.zeros(n_bt, dtype=bool)
    ext = np.zeros(n_bt, dtype=bool)
    ent[::5000] = True
    ext[2500::5000] = True
    legs = kbt.iron_condor(90.0, 97.0, 103.0, 110.0, vol=0.22)
    t0 = time.perf_counter()
    res = kbt.simulate_options(
        legs, spot, ent, ext, rate=0.03, periods_per_year=252,
        contracts=1, fee_per_contract=0.75, slippage_frac=0.001,
        init_cash=100_000.0, day_end=np.array([n_bt // 2, n_bt - 1]),
    )
    t_bt = time.perf_counter() - t0

    print("=== KolibriBT options benchmark (synthetic data) ===")
    print(f"BS price:    {n_price:,} points in {t_price:.3f}s ({n_price/t_price/1e6:.2f}M prices/s)")
    print(f"BS greeks:   {n_price:,} points in {t_greeks:.3f}s ({n_price/t_greeks/1e6:.2f}M greeks-sets/s)")
    print(f"Implied vol: {n_iv:,} points in {t_iv:.3f}s ({n_iv/t_iv/1e6:.2f}M IVs/s), recovered={recovered:.4f}, max_err={max_err:.2e}, p99_err={p99_err:.2e}")
    print(f"Backtest:    {n_bt:,} bars x {len(legs)} legs in {t_bt:.3f}s ({res.n_trades} trades, {n_bt/max(t_bt,1e-9):,.0f} bars/s)")


if __name__ == "__main__":
    main()
