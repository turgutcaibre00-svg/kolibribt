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


def test_rust_scan_matches_numba():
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


def test_rust_simulate_and_sweep_match_numba():
    o, h, l, c, f, de = _data()
    lx = kbt.scan_lt(f, 0.0)
    xs = kbt.scan_gt(f, 0.0)
    blocks = kbt.prepare_blocks(h, l)
    thrs = [float(np.float32(x)) for x in (0.2, 0.6, 1.0)]
    kw = dict(exit_long_bars=lx, exit_short_bars=xs, open_=o, high=h, low=l, close=c,
              day_end=de, blocks=blocks, contracts=1, sl_stop=0.0005, tp_stop=0.001,
              fees_frac=0.00002, slip_frac=0.00001, init_cash=100000.0, workers=2)
    _rust.set_backend("rust")
    try:
        res_rust = kbt.sweep_thresholds(f, thrs, **kw)
    finally:
        _rust.set_backend("numba")
    try:
        res_numba = kbt.sweep_thresholds(f, thrs, **kw)
    finally:
        _rust.set_backend("auto")
    for a, b in zip(res_rust, res_numba):
        assert a["n_trades"] == b["n_trades"]
        np.testing.assert_allclose(a["day_eq"], b["day_eq"], atol=1e-12)
        np.testing.assert_allclose(a["pnls"], b["pnls"], atol=1e-12)
        assert abs(a["max_drawdown_pct"] - b["max_drawdown_pct"]) < 1e-12
        assert a["max_drawdown_duration_bars"] == b["max_drawdown_duration_bars"]


def test_rust_strategy_fast_sweep_parity():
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
    _rust.set_backend("rust")
    try:
        a = st.run(data, params={"thr": 0.5}, day_end=de, record_trades=False)
    finally:
        _rust.set_backend("numba")
    try:
        b = st.run(data, params={"thr": 0.5}, day_end=de, record_trades=False)
    finally:
        _rust.set_backend("auto")
    assert a.n_trades == b.n_trades
    np.testing.assert_allclose(a.day_eq, b.day_eq, atol=1e-12)
    np.testing.assert_allclose(a.pnls, b.pnls, atol=1e-12)


def test_rust_advanced_matches_numba():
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
    _rust.set_backend("numba")
    try:
        a = st.run(data, day_end=de)
    finally:
        _rust.set_backend("rust")
    try:
        b = st.run(data, day_end=de)
    finally:
        _rust.set_backend("auto")
    assert a.n_trades == b.n_trades
    np.testing.assert_allclose(a.day_eq, b.day_eq, atol=1e-12)
    np.testing.assert_allclose(a.pnls, b.pnls, atol=1e-12)
    assert abs(a.max_drawdown_pct - b.max_drawdown_pct) < 1e-12
    assert a.max_drawdown_duration_bars == b.max_drawdown_duration_bars
    ta, tb = a.trades(), b.trades()
    for col in ("entry_idx", "exit_idx", "reason", "side"):
        assert list(ta[col]) == list(tb[col])
    np.testing.assert_allclose(ta["entry_price"], tb["entry_price"], atol=1e-12)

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
    _rust.set_backend("numba")
    try:
        c1 = st2.run(data, day_end=de)
    finally:
        _rust.set_backend("rust")
    try:
        c2 = st2.run(data, day_end=de)
    finally:
        _rust.set_backend("auto")
    assert c1.n_trades == c2.n_trades > 0
    np.testing.assert_allclose(c1.pnls, c2.pnls, atol=1e-12)
    for key in ("entry_idx", "exit_idx", "reason", "side"):
        np.testing.assert_array_equal(c1.trade_arrays[key], c2.trade_arrays[key])
    np.testing.assert_allclose(c1.trade_arrays["exit_price"], c2.trade_arrays["exit_price"], atol=1e-12)


def test_rust_advanced_fast_branch_no_trail_matches_numba():
    o, h, l, c, f, de = _data(4000, 91)
    data = {"open": o, "high": h, "low": l, "close": c, "dev": f}
    st = (
        kbt.Strategy.create("advfast")
        .long_entry("dev > 0.5")
        .short_entry("dev < -0.5")
        .long_exit("dev < 0.0")
        .short_exit("dev > 0.0")
        .stop_loss(fraction=0.004)
        .take_profit(fraction=0.003)
        .exit_after_bars(80)
        .partial_take_profit(0.5, second_target_fraction=0.006)
        .entry_orders("limit", fraction=0.00005, ttl_bars=5)
        .sizing("risk", 0.01)
        .fees(frac=0.00002)
        .slippage(frac=0.00001)
    )
    _rust.set_backend("numba")
    try:
        a = st.run(data, day_end=de)
    finally:
        _rust.set_backend("rust")
    try:
        b = st.run(data, day_end=de)
    finally:
        _rust.set_backend("auto")
    assert a.n_trades == b.n_trades > 0
    np.testing.assert_allclose(a.day_eq, b.day_eq, atol=1e-12)
    np.testing.assert_allclose(a.pnls, b.pnls, atol=1e-12)
    assert abs(a.max_drawdown_pct - b.max_drawdown_pct) < 1e-12
    assert a.max_drawdown_duration_bars == b.max_drawdown_duration_bars
    for key in ("entry_idx", "exit_idx", "reason", "side"):
        np.testing.assert_array_equal(a.trade_arrays[key], b.trade_arrays[key])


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
