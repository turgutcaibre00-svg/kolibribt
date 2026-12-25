"""Golden baseline for the Python Strategy orchestration -> future Rust parity.

These snapshots were produced by the current Python Strategy/sweep implementation
(0.11.x). The Rust strategy core must reproduce exactly these values.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import kolibribt as kbt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _fixture():
    rng = np.random.default_rng(3)
    n = 1200
    close = 100 + np.cumsum(rng.normal(0, 0.2, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.2, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.2, n))
    dev = rng.normal(0, 1, n)
    data = {"open": open_, "high": high, "low": low, "close": close, "microprice_dev": dev}
    day_end = np.array([299, 599, 899, 1199], dtype=np.int64)
    strategy = (
        kbt.Strategy.create("golden")
        .long_entry("microprice_dev > thr")
        .short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .params(thr=[0.4, 0.8])
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
        .fees(frac=0.00002)
        .slippage(frac=0.00001)
    )
    return data, day_end, strategy


def test_golden_run_snapshot():
    data, de, st = _fixture()
    r = st.run(data, params={"thr": 0.4}, day_end=de)
    assert r.n_trades == 342
    assert float(r.day_eq[-1]) == np.float64(1.00005931022598)
    assert float(np.sum(r.pnls)) == np.float64(5.931023222864138)
    assert len(r.pnls) == 342
    assert float(r.max_drawdown_pct) == np.float64(0.0037087095560384142)
    assert int(r.max_drawdown_duration_bars) == 486


def test_golden_sweep_snapshot():
    data, de, st = _fixture()
    sw = st.sweep(data, day_end=de, workers=1)
    got = [(round(x.params["thr"], 2), x.n_trades, round(float(x.day_eq[-1]), 10)) for x in sw]
    assert got == [(0.4, 342, 1.0000593102), (0.8, 281, 0.9999773342)]
