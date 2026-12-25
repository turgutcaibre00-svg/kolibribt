"""Benchmark advanced Strategy kernel (trailing/breakeven/partial/limit/time/risk sizing)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import kolibribt as kbt  # noqa: E402
from kolibribt import _rust  # noqa: E402
from bench_sweep import make_realistic  # noqa: E402


def make_strategy():
    return (
        kbt.Strategy.create("adv")
        .long_entry("dev > thr")
        .short_entry("dev < -thr")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(fraction=0.0008)
        .take_profit(fraction=0.0016)
        .trailing_stop(fraction=0.0012)
        .breakeven(trigger=0.001)
        .exit_after_bars(240)
        .sizing("risk", 0.01)
        .partial_take_profit(0.5, second_target_fraction=0.003)
        .fees(frac=0.00002)
        .slippage(frac=0.00001)
    )


def main() -> None:
    o, h, l, c, f, de = make_realistic()
    data = {"open": o, "high": h, "low": l, "close": c, "dev": f}
    st = make_strategy()
    for backend in ("numba", "rust"):
        _rust.set_backend(backend)
        r = st.run(data, params={"thr": 1.6}, day_end=de, record_trades=True)
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            r = st.run(data, params={"thr": 1.6}, day_end=de, record_trades=True)
        dt = (time.perf_counter() - t0) / reps
        print(f"advanced single run [{backend:5s}]: {dt*1000:7.1f} ms, trades={r.n_trades}", flush=True)
        thrs = [1.5 + 0.002 * i for i in range(100)]
        t0 = time.perf_counter()
        sw = st.sweep(data, {"thr": thrs}, day_end=de, workers=4)
        dt = time.perf_counter() - t0
        print(f"advanced sweep 100 cfg [{backend:5s}]: {dt:6.2f} s ({dt/len(thrs)*1000:6.2f} ms/cfg)", flush=True)
    _rust.set_backend("auto")
    print("parity trades:", r.n_trades)


if __name__ == "__main__":
    main()
