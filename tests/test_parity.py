"""Quick parity tests for KolibriBT fast paths."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import kolibribt as kbt  # noqa: E402


def _gen(n, seed):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + rng.uniform(0, 0.6, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.6, n)
    feat = rng.normal(0, 1, n)
    return open_, high, low, close, feat


def test_fast_matches_reference():
    for seed in range(5):
        o, h, l, c, f = _gen(2000, seed)
        n = len(c)
        day_end = np.arange(499, n, 500, dtype=np.int64)
        if day_end[-1] != n - 1:
            day_end = np.append(day_end, n - 1)
        kw = dict(contracts=1, sl_stop=0.0005, tp_stop=0.001, fees_frac=0.00002,
                  slip_frac=0.00001, init_cash=100000.0)
        le, lx, se, sx = f > 0.4, f < 0.05, f < -0.4, f > -0.05
        ref = kbt.simulate(open_=o, high=h, low=l, close=c, long_entry=le, long_exit=lx,
                           short_entry=se, short_exit=sx, day_end=day_end, **kw)
        fast = kbt.simulate_fast(open_=o, high=h, low=l, close=c, long_entry=le, long_exit=lx,
                                 short_entry=se, short_exit=sx, day_end=day_end, **kw)
        assert fast["n_trades"] == ref["n_trades"]
        np.testing.assert_allclose(fast["day_eq"], ref["day_eq"], rtol=0, atol=1e-6)
        if ref["n_trades"]:
            np.testing.assert_allclose(np.sort(fast["pnls"]), np.sort(ref["pnls"]), atol=1e-6)


def test_sweep_matches_simulate_fast():
    o, h, l, c, f = _gen(3000, 99)
    n = len(c)
    day_end = np.arange(749, n, 750, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)
    xl = kbt.scan_lt(f, 0.0)
    xs = kbt.scan_gt(f, 0.0)
    # float32 features: thresholds are rounded to float32 for exact parity
    thrs = [float(np.float32(x)) for x in (0.2, 0.6, 1.0, 1.4)]
    res = kbt.sweep_thresholds(
        f.astype(np.float32), thrs, exit_long_bars=xl, exit_short_bars=xs,
        open_=o, high=h, low=l, close=c, day_end=day_end,
        contracts=1, sl_stop=0.0005, tp_stop=0.001, fees_frac=0.00002,
        slip_frac=0.00001, init_cash=100000.0, workers=2,
    )
    for k, thr in enumerate(thrs):
        f32 = f.astype(np.float32)
        lb, sb = kbt.scan_symmetric(f32, thr)
        one = kbt.simulate_fast(
            open_=o, high=h, low=l, close=c, long_bars=lb, short_bars=sb,
            exit_long_bars=xl, exit_short_bars=xs, day_end=day_end,
            contracts=1, sl_stop=0.0005, tp_stop=0.001, fees_frac=0.00002,
            slip_frac=0.00001, init_cash=100000.0,
        )
        assert res[k]["n_trades"] == one["n_trades"]
        assert abs(res[k]["max_drawdown_pct"] - one["max_drawdown_pct"]) < 1e-9
        assert res[k]["max_drawdown_duration_bars"] == one["max_drawdown_duration_bars"]
