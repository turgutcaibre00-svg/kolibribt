"""Benchmark KolibriBT: 10k configs x 4M 1s bars (single symbol)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kolibribt as kbt  # noqa: E402

N = 4_000_000
N_CONFIGS = 10_000
REAL_THRS = np.linspace(1.5, 3.5, N_CONFIGS)
DENSE_THRS = np.linspace(0.4, 3.0, N_CONFIGS)


def _day_end():
    de = np.arange(82_799, N, 82_800, dtype=np.int64)
    if de[-1] != N - 1:
        de = np.append(de, N - 1).astype(np.int64)
    return de


def make_realistic(seed=11):
    """AR(1) feature (1s bars) + random-walk prices; ~1k trades/config."""
    from numba import njit

    rng = np.random.default_rng(seed)
    eps = rng.normal(0, 1, N)

    @njit(cache=True)
    def _ar(eps, rho, scale):
        out = np.empty(eps.shape[0])
        s = 0.0
        for i in range(eps.shape[0]):
            s = rho * s + scale * eps[i]
            out[i] = s
        return out

    rho = 0.9995
    f = _ar(eps, rho, np.sqrt(1.0 - rho * rho))
    close = 20000 + np.cumsum(rng.normal(0, 0.25, N))
    open_ = close + rng.normal(0, 0.05, N)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, N))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, N))
    return open_, high, low, close, f.astype(np.float32), _day_end()


def make_dense(seed=7):
    """Worst case: every-bar signals (~1.1M trades/config)."""
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, N))
    open_ = close + rng.normal(0, 0.05, N)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, N))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, N))
    f = rng.normal(0, 1, N).astype(np.float32)
    return open_, high, low, close, f, _day_end()


def bench(label, data, thr, n_configs, workers):
    o, h, l, c, f, day_end = data
    lx = kbt.scan_lt(f, 0.0)
    xs = kbt.scan_gt(f, 0.0)
    blocks = kbt.prepare_blocks(h, l)
    # warm up numba
    kbt.sweep_thresholds(
        f, [float(thr[0])], exit_long_bars=lx, exit_short_bars=xs,
        open_=o, high=h, low=l, close=c, day_end=day_end, blocks=blocks,
        contracts=1, sl_stop=0.0005, tp_stop=0.001,
        fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0, workers=1,
    )
    t0 = time.perf_counter()
    res = kbt.sweep_thresholds(
        f, [float(x) for x in thr[:n_configs]], exit_long_bars=lx, exit_short_bars=xs,
        open_=o, high=h, low=l, close=c, day_end=day_end, blocks=blocks,
        contracts=1, sl_stop=0.0005, tp_stop=0.001,
        fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0, workers=workers,
    )
    dt = time.perf_counter() - t0
    trades = sum(int(r["n_trades"]) for r in res) / max(1, len(res))
    print(f"{label}: {n_configs} configs x {N:,} bars, workers={workers}: {dt:.2f}s "
          f"({dt / n_configs * 1000:.2f} ms/config, {trades:.0f} trades/config avg)", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    bench("realistic (AR(1), f32)", make_realistic(), REAL_THRS, n, w)
    bench("worst case (dense, f32) ", make_dense(), DENSE_THRS, n, w)
