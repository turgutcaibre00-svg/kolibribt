"""Benchmark Rust core vs numba backend on 10k configs x 4M 1s bars."""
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
from bench_sweep import REAL_THRS, make_realistic  # noqa: E402


def run(label, backend, thrs, workers):
    o, h, l, c, f, de = make_realistic()
    lx = kbt.scan_lt(f, 0.0)
    xs = kbt.scan_gt(f, 0.0)
    blocks = kbt.prepare_blocks(h, l)
    _rust.set_backend(backend)
    kw = dict(exit_long_bars=lx, exit_short_bars=xs, open_=o, high=h, low=l, close=c,
              day_end=de, blocks=blocks, contracts=1, sl_stop=0.0005, tp_stop=0.001,
              fees_frac=0.00002, slip_frac=0.00001, init_cash=100000.0, workers=workers)
    # warmup
    kbt.sweep_thresholds(f, [float(thrs[0])], **kw)
    t0 = time.perf_counter()
    res = kbt.sweep_thresholds(f, [float(x) for x in thrs], **kw)
    dt = time.perf_counter() - t0
    trades = sum(r["n_trades"] for r in res) / len(res)
    print(f"{label:28s} backend={_rust.backend():5s} workers={workers}: {dt:6.2f}s "
          f"({dt / len(thrs) * 1000:5.2f} ms/config, avg trades {trades:.0f})", flush=True)
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    thrs = REAL_THRS[:n]
    print(f"Rust available: {_rust.available()}")
    a = run("numba", "numba", thrs, 4)
    b = run("rust", "rust", thrs, 4)
    run("rust (1 thread)", "rust", thrs, 1)
    _rust.set_backend("auto")
    same = all(
        x["n_trades"] == y["n_trades"] and np.allclose(x["day_eq"], y["day_eq"], atol=1e-12)
        for x, y in zip(a[:20], b[:20])
    )
    print("parity first 20:", same)
