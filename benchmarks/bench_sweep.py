"""Benchmark KolibriBT: 10k configs x 4M 1s bars (single symbol)."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kolibribt as kbt  # noqa: E402

N = 4_000_000
N_CONFIGS = 10_000
THRS = np.linspace(0.4, 3.0, N_CONFIGS)


def make_data(seed=7, sparse=False):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, N))
    open_ = close + rng.normal(0, 0.05, N)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, N))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, N))
    if sparse:
        # Leptokurtic feature: extreme values are rare (realistic orderflow).
        f = rng.standard_t(df=3, size=N)
        f = np.clip(f, -12, 12)
    else:
        f = rng.normal(0, 1, N)
    day_end = np.arange(82_799, N, 82_800, dtype=np.int64)
    if day_end[-1] != N - 1:
        day_end = np.append(day_end, N - 1).astype(np.int64)
    return open_, high, low, close, np.ascontiguousarray(f), day_end


def make_realistic(seed=11):
    """AR(1) feature (1s bars, ~20 min half-life) + realistic thr range."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, 1, N)
    f = np.empty(N, dtype=np.float64)
    s = 0.0
    rho = 0.9995
    scale = np.sqrt(1.0 - rho * rho)
    # vectorised AR(1) via scipy-free lfilter-like loop in chunks is slow in
    # pure Python; approximate with a fast block filter using numpy only.
    import math

    # Use a simple recursive pass in numba for speed.
    from numba import njit

    @njit(cache=True)
    def _ar(eps, rho, scale):
        out = np.empty(eps.shape[0])
        s = 0.0
        for i in range(eps.shape[0]):
            s = rho * s + scale * eps[i]
            out[i] = s
        return out

    f = _ar(eps, rho, scale)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, N))
    open_ = close + rng.normal(0, 0.05, N)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, N))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, N))
    day_end = np.arange(82_799, N, 82_800, dtype=np.int64)
    if day_end[-1] != N - 1:
        day_end = np.append(day_end, N - 1).astype(np.int64)
    return open_, high, low, close, np.ascontiguousarray(f), day_end


REAL_THRS = np.linspace(1.5, 3.5, N_CONFIGS)


def run_one(args):
    thr, o, h, l, c, f, day_end, lx_bars, xs_bars = args
    long_bars = np.flatnonzero(f > thr)
    short_bars = np.flatnonzero(f < -thr)
    out = kbt.simulate_sparse_nb(
        o, h, l, c, long_bars, short_bars, lx_bars, xs_bars, day_end,
        1.0, 0.0005, 0.001, 0.00002, 0.00001, 100_000.0,
    )
    return int(out[3]), float(out[0][-1])


def bench(label, data, thr, n_configs, workers):
    o, h, l, c, f, day_end = data
    lx_bars = np.flatnonzero(f < 0.0)
    xs_bars = np.flatnonzero(f > 0.0)
    thr = thr[:n_configs]
    # warm up numba
    run_one((float(thr[0]), o, h, l, c, f, day_end, lx_bars, xs_bars))
    t0 = time.time()
    trades = 0
    if workers <= 1:
        for k in range(n_configs):
            nt, _ = run_one((float(thr[k]), o, h, l, c, f, day_end, lx_bars, xs_bars))
            trades += nt
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for nt, _ in ex.map(run_one, [(float(thr[k]), o, h, l, c, f, day_end, lx_bars, xs_bars) for k in range(n_configs)]):
                trades += nt
    dt = time.time() - t0
    print(f"{label}: {n_configs} configs x {N:,} bars, workers={workers}: {dt:.1f}s "
          f"({dt / n_configs * 1000:.2f} ms/config, {trades / n_configs:.0f} trades/config avg)", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    bench("worst-case (dense signals)", make_data(sparse=False), THRS, n, w)
    bench("realistic (AR(1) feature)  ", make_realistic(), REAL_THRS, n, w)
