"""Native Rust core tests (the only supported backend)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt import _rust  # noqa: E402

pytestmark = pytest.mark.skipif(not _rust.available(), reason="Rust core not built")


def _data(n=3000, seed=7):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    dev = rng.normal(0, 1, n).astype(np.float32)
    de = np.arange(499, n, 500, dtype=np.int64)
    if de[-1] != n - 1:
        de = np.append(de, n - 1)
    return open_, high, low, close, dev, de


def test_only_rust_backend_is_supported():
    assert _rust.backend() == "rust"
    _rust.set_backend("rust")
    _rust.set_backend("auto")
    assert _rust.backend() == "rust"
    with pytest.raises(ValueError):
        _rust.set_backend("legacy")


def test_scan_symmetric_matches_indices():
    _, _, _, _, f, _ = _data()
    for t in (0.3, 0.8, -0.2):
        thr = float(np.float32(t))
        l_idx, s_idx = kbt.scan_symmetric(f, thr)
        l_bits, s_bits = _rust.scan_symmetric(f, thr)
        np.testing.assert_array_equal(
            np.flatnonzero(np.unpackbits(l_bits.view(np.uint8), bitorder="little")[: len(f)]), l_idx
        )
        np.testing.assert_array_equal(
            np.flatnonzero(np.unpackbits(s_bits.view(np.uint8), bitorder="little")[: len(f)]), s_idx
        )
        exp_l = np.flatnonzero((f > np.float32(thr)) & ~(f < np.float32(-thr)))
        exp_s = np.flatnonzero((f < np.float32(-thr)) & ~(f > np.float32(thr)))
        np.testing.assert_array_equal(l_idx, exp_l)
        np.testing.assert_array_equal(s_idx, exp_s)


def test_sweep_matches_single_simulate_fast():
    o, h, l, c, f, de = _data()
    lx = kbt.scan_lt(f, 0.0)
    xs = kbt.scan_gt(f, 0.0)
    blocks = kbt.prepare_blocks(h, l)
    thrs = [float(np.float32(x)) for x in (0.2, 0.6, 1.0)]
    kw = dict(exit_long_bars=lx, exit_short_bars=xs, open_=o, high=h, low=l, close=c,
              day_end=de, blocks=blocks, contracts=1, sl_stop=0.0005, tp_stop=0.001,
              fees_frac=0.00002, slip_frac=0.00001, init_cash=100000.0, workers=2)
    sweep = kbt.sweep_thresholds(f, thrs, **kw)
    for thr, res in zip(thrs, sweep):
        lb, sb = kbt.scan_symmetric(f, thr)
        one = kbt.simulate_fast(
            open_=o, high=h, low=l, close=c, long_bars=lb, short_bars=sb,
            exit_long_bars=lx, exit_short_bars=xs, day_end=de,
            contracts=1, sl_stop=0.0005, tp_stop=0.001, fees_frac=0.00002,
            slip_frac=0.00001, init_cash=100000.0,
        )
        assert res["n_trades"] == one["n_trades"]
        np.testing.assert_allclose(res["day_eq"], one["day_eq"], atol=1e-12)
        np.testing.assert_allclose(res["pnls"], one["pnls"], atol=1e-12)
        assert abs(res["max_drawdown_pct"] - one["max_drawdown_pct"]) < 1e-12
        assert res["max_drawdown_duration_bars"] == one["max_drawdown_duration_bars"]


def test_strategy_fast_sweep_matches_single_run():
    o, h, l, c, f, de = _data()
    data = {"open": o, "high": h, "low": l, "close": c, "dev": f}
    st = (
        kbt.Strategy.create("rust")
        .long_entry("dev > thr")
        .short_entry("dev < -thr")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
    )
    a = st.run(data, params={"thr": 0.5}, day_end=de, record_trades=False)
    sw = st.sweep(data, {"thr": [0.3, 0.5]}, day_end=de, workers=1)
    b = sw.results[1]
    assert a.n_trades == b.n_trades
    np.testing.assert_allclose(a.day_eq, b.day_eq, atol=1e-12)
    np.testing.assert_allclose(a.pnls, b.pnls, atol=1e-12)


def test_advanced_kernel_trailing_breakeven_partial_limit():
    o, h, l, c, f, de = _data(4000, 77)
    data = {"open": o, "high": h, "low": l, "close": c, "dev": f}
    st = (
        kbt.Strategy.create("advrust")
        .long_entry("dev > 0.5")
        .short_entry("dev < -0.5")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
        .trailing_stop(fraction=0.001)
        .breakeven(trigger=0.0008)
        .exit_after_bars(60)
        .sizing("risk", 0.01)
        .fees(frac=0.00002)
        .slippage(frac=0.00001)
    )
    r = st.run(data, day_end=de)
    assert r.n_trades > 0
    assert np.isfinite(r.day_eq).all()
    assert r.max_drawdown_pct >= 0.0
    assert len(r.trades()) == r.n_trades

    st2 = (
        kbt.Strategy.create("partialrust")
        .long_entry("dev > 0.5")
        .short_entry("dev < -0.5")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(fraction=0.004)
        .take_profit(fraction=0.003)
        .partial_take_profit(0.5, second_target_fraction=0.006)
        .entry_orders("limit", fraction=-0.002, ttl_bars=3)
    )
    r2 = st2.run(data, day_end=de)
    assert r2.n_trades > 0
    assert np.isfinite(r2.day_eq).all()
    assert len(r2.trade_arrays["entry_idx"]) == r2.n_trades


def test_strategy_template_sweep_matches_per_config():
    o, h, l, c, f, de = _data(3000, 12)
    data = {"open": o, "high": h, "low": l, "close": c, "dev": f}
    st = (
        kbt.Strategy.create("tmpl")
        .long_entry("dev > thr")
        .short_entry("dev < -thr")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
    )
    thrs = [-0.3, 0.2, 0.7]
    sw = st.sweep(data, {"thr": thrs}, day_end=de, workers=2)
    for k, t in enumerate(thrs):
        r = st.run(data, params={"thr": t}, day_end=de, record_trades=False)
        assert sw.results[k].n_trades == r.n_trades
        np.testing.assert_allclose(sw.results[k].day_eq, r.day_eq, atol=1e-12)
        np.testing.assert_allclose(sw.results[k].pnls, r.pnls, atol=1e-12)
        assert abs(sw.results[k].max_drawdown_pct - r.max_drawdown_pct) < 1e-12
        assert sw.results[k].max_drawdown_duration_bars == r.max_drawdown_duration_bars
