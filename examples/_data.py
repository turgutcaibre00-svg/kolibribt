"""Synthetic bar data helper for the examples (not for research)."""
from __future__ import annotations
import numpy as np


def make_bars(n: int = 20_000, seed: int = 0, bars_per_day: int = 500):
    rng = np.random.default_rng(seed)
    close = 20_000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    # AR(1) orderflow-like feature
    eps = rng.normal(0, 1, n)
    dev = np.empty(n)
    s = 0.0
    for i in range(n):
        s = 0.999 * s + 0.045 * eps[i]
        dev[i] = s
    day_end = np.arange(bars_per_day - 1, n, bars_per_day, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)
    return {"open": open_, "high": high, "low": low, "close": close, "microprice_dev": dev}, day_end
