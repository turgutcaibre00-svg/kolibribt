from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt import _rust  # noqa: E402


def _require_native():
    if not (_rust.available() and _rust.tick_opt_available()):
        pytest.skip("native Rust core with tick/options kernels not built")


def _with_backend(name: str, fn):
    old = _rust._BACKEND
    _rust.set_backend(name)
    try:
        return fn()
    finally:
        _rust.set_backend(old)


def test_tick_l2_rust_matches_numba():
    _require_native()
    rng = np.random.default_rng(77)
    n = 2500
    bid = 20000.0 + np.cumsum(rng.normal(0.0, 0.25, n))
    bid = np.round(bid / 0.25) * 0.25 - 0.125
    ask = bid + 0.25
    bsz = rng.integers(1, 50, n).astype(float)
    asz = rng.integers(1, 50, n).astype(float)
    tsz = rng.integers(1, 20, n).astype(float)
    tside = rng.choice(np.array([-1.0, 1.0]), n)
    feat = np.sin(np.arange(n) / 30.0) * 1.2
    le, se = feat > 0.7, feat < -0.7
    lx, sx = feat < 0.0, feat > 0.0
    day_end = np.array([999, 1999, n - 1], dtype=np.int64)

    # 2-level L2 arrays
    bid_px = np.column_stack([bid, bid - 0.25])
    ask_px = np.column_stack([ask, ask + 0.25])
    bid_sz = np.column_stack([bsz, bsz * 0.5])
    ask_sz = np.column_stack([asz, asz * 0.5])

    def run_features():
        return {
            "mp": kbt.microprice(bid, ask, bsz, asz),
            "obi": kbt.order_book_imbalance(bsz, asz),
            "di": kbt.depth_imbalance(bid_sz, ask_sz),
            "ofi": kbt.order_flow_imbalance(bid, ask, bsz, asz),
            "td": kbt.trade_delta(tsz, tside),
            "tfi": kbt.trade_flow_imbalance(tsz, tside, 50),
            "sp": kbt.spread_ticks(bid, ask, 0.25),
        }

    def run_sims():
        tick_res = kbt.simulate_ticks(
            bid, ask, le, lx, se, sx, bid_size=bsz, ask_size=asz, day_end=day_end,
            tick_size=0.25, contracts=1.0, stop_ticks=16, target_ticks=32,
            slippage_ticks=1, latency_events=0, fee_per_side_usd=0.94,
            multiplier=2.0, init_cash=100_000.0,
        )
        l2_res = kbt.simulate_l2(
            bid_px, bid_sz, ask_px, ask_sz, le, lx, se, sx, day_end=day_end,
            tick_size=0.25, contracts=2.0, stop_ticks=16, target_ticks=32,
            slippage_ticks=0, latency_events=1, fee_per_side_usd=0.94,
            multiplier=2.0, init_cash=100_000.0,
        )
        return tick_res, l2_res

    f_r = _with_backend("rust", run_features)
    f_n = _with_backend("numba", run_features)
    for k in f_r:
        np.testing.assert_allclose(f_r[k], f_n[k], rtol=1e-12, atol=1e-12, err_msg=k)

    r_r, l_r = _with_backend("rust", run_sims)
    r_n, l_n = _with_backend("numba", run_sims)
    for a, b, label in ((r_r, r_n, "ticks"), (l_r, l_n, "l2")):
        assert a.n_trades == b.n_trades, label
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a.pnls, b.pnls, rtol=1e-10, atol=1e-10)
        ta = a.trades(pandas=False)
        tb = b.trades(pandas=False)
        for ra, rb in zip(ta, tb):
            for field in ("entry_idx", "exit_idx", "side", "reason"):
                assert ra[field] == rb[field], (label, field)
            for field in ("entry_price", "exit_price", "pnl"):
                assert ra[field] == pytest.approx(rb[field], abs=1e-10)


def test_options_rust_matches_numba():
    _require_native()
    n = 300
    rng = np.random.default_rng(9)
    s = np.linspace(90, 115, n)
    k = 100.0
    t = np.linspace(0.5, 0.01, n)
    v = 0.22
    r = 0.03
    q = 0.01
    right = "call"

    def run_pricing():
        p = kbt.bs_price(s, k, t, r, v, right, q)
        g = kbt.bs_greeks(s, k, t, r, v, right, q)
        iv = kbt.implied_volatility(p, s, k, t, r, right, q)
        return p, g, iv

    p_r, g_r, iv_r = _with_backend("rust", run_pricing)
    p_n, g_n, iv_n = _with_backend("numba", run_pricing)
    np.testing.assert_allclose(p_r, p_n, rtol=1e-10, atol=1e-10)
    for key in ("delta", "gamma", "vega", "theta", "rho"):
        np.testing.assert_allclose(g_r[key], g_n[key], rtol=1e-10, atol=1e-10, err_msg=key)
    np.testing.assert_allclose(iv_r, iv_n, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(iv_r[t > 0.05], v, rtol=1e-4)

    ent = np.zeros(n, bool); ent[5] = True; ent[120] = True
    ext = np.zeros(n, bool); ext[60] = True; ext[200] = True
    legs = kbt.bull_call_spread(100, 110, expiry_idx=n - 1, vol=0.22)

    def run_bt():
        return kbt.simulate_options(
            legs, s, ent, ext, rate=r, periods_per_year=252, contracts=1,
            fee_per_contract=0.75, slippage_frac=0.001, init_cash=50_000.0,
            day_end=np.array([n // 2 - 1, n - 1]),
        )

    a = _with_backend("rust", run_bt)
    b = _with_backend("numba", run_bt)
    assert a.n_trades == b.n_trades
    np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(a.pnls, b.pnls, rtol=1e-8, atol=1e-8)
    ta = a.trades(pandas=False)
    tb = b.trades(pandas=False)
    for ra, rb in zip(ta, tb):
        assert ra["entry_idx"] == rb["entry_idx"]
        assert ra["exit_idx"] == rb["exit_idx"]
        assert ra["exit_reason"] == rb["exit_reason"]
        assert ra["pnl"] == pytest.approx(rb["pnl"], abs=1e-5)


def test_indicators_rust_matches_numba():
    _require_native()
    rng = np.random.default_rng(123)
    n = 5000
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    h = x + np.abs(rng.normal(0.0, 1.0, n))
    l = x - np.abs(rng.normal(0.0, 1.0, n))
    v = rng.uniform(1.0, 5.0, n)
    x[50] = np.nan
    x[2000] = np.nan
    cases = {
        "shift": lambda: kbt.indicators.shift(x, 1),
        "diff": lambda: kbt.indicators.diff(x, 2),
        "change": lambda: kbt.indicators.change(x, 2),
        "sma": lambda: kbt.indicators.sma(x, 20),
        "rolling_std": lambda: kbt.indicators.rolling_std(x, 20),
        "rolling_min": lambda: kbt.indicators.rolling_min(x, 20),
        "rolling_max": lambda: kbt.indicators.rolling_max(x, 20),
        "zscore": lambda: kbt.indicators.zscore(x, 20),
        "ema": lambda: kbt.indicators.ema(x, 20),
        "wma": lambda: kbt.indicators.wma(x, 20),
        "rsi": lambda: kbt.indicators.rsi(x, 14),
        "true_range": lambda: kbt.indicators.true_range(h, l, x),
        "atr": lambda: kbt.indicators.atr(h, l, x, 14),
        "vwap": lambda: kbt.indicators.vwap(x, v),
        "bb_upper": lambda: kbt.indicators.bb_upper(x, 20, 2.0),
        "bb_lower": lambda: kbt.indicators.bb_lower(x, 20, 2.0),
        "cross_above": lambda: kbt.indicators.cross_above(x, kbt.indicators.ema(x, 20)),
        "cross_below": lambda: kbt.indicators.cross_below(x, kbt.indicators.ema(x, 20)),
        "clip": lambda: kbt.indicators.clip(x, -1.0, 1.0),
    }
    r = _with_backend("rust", lambda: {k: f() for k, f in cases.items()})
    nn = _with_backend("numba", lambda: {k: f() for k, f in cases.items()})
    for k in cases:
        np.testing.assert_allclose(r[k], nn[k], rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=k)


def test_rules_rust_matches_numba():
    _require_native()
    from kolibribt.rules import compile_expression
    from kolibribt._fast import to_bits

    rng = np.random.default_rng(321)
    n = 4000
    cols = {
        "dev": rng.normal(0, 1, n),
        "d": rng.normal(0, 1, n),
        "close": 100 + np.cumsum(rng.normal(0, 1, n)),
        "high": 101 + np.cumsum(rng.normal(0, 1, n)),
        "low": 99 + np.cumsum(rng.normal(0, 1, n)),
        "vol": rng.uniform(1, 5, n),
    }
    cases = [
        ("(dev > thr) & (d > 0.0)", ["thr"], {"thr": 0.3}),
        ("(dev > 0.0) | (d < 0.0)", [], {}),
        ("not (dev > 0.0)", [], {}),
        ("(dev * 2.0 + d) > (thr / 2.0)", ["thr"], {"thr": 0.5}),
        ("dev > 0.0 if flag else d > 0.0", ["flag"], {"flag": 1.0}),
        ("clip(dev, -1.0, 1.0) > 0.5", [], {}),
        ("(close > sma(close, 10)) & (zscore(dev, 20) < 0.5)", [], {}),
        ("cross_above(close, ema(close, 10))", [], {}),
        ("close > bb_lower(close, 20, 2.0)", [], {}),
        ("(dev > a) & (dev < b)", ["a", "b"], {"a": -0.5, "b": 0.5}),
        ("shift(dev, 2) > 0.0", [], {}),
        ("change(close, 3) > 0.0", [], {}),
        ("rsi(close, 14) > 50.0", [], {}),
        ("atr(high, low, close, 14) > 0.0", [], {}),
        ("vwap(close, vol) > 0.0", [], {}),
        ("rolling_min(close, 20) > 0.0", [], {}),
        ("rolling_max(close, 20) > 0.0", [], {}),
        ("rolling_std(dev, 20) > 0.5", [], {}),
        ("ema(close, 10) > wma(close, 10)", [], {}),
        ("where(dev > 0.0, d, -d) > 0.0", [], {}),
    ]
    old = _rust._BACKEND
    try:
        _rust.set_backend("rust")
        r_results = [(compile_expression(e, cols.keys(), p).eval(cols, pv),
                      compile_expression(e, cols.keys(), p).eval_bits(cols, pv)) for e, p, pv in cases]
        _rust.set_backend("numba")
        n_results = [(compile_expression(e, cols.keys(), p).eval(cols, pv),
                      compile_expression(e, cols.keys(), p).eval_bits(cols, pv)) for e, p, pv in cases]
    finally:
        _rust.set_backend(old)
    for (e, _, _), (r_mask, r_bits), (n_mask, n_bits) in zip(cases, r_results, n_results):
        np.testing.assert_array_equal(r_mask, n_mask, err_msg=e)
        np.testing.assert_array_equal(r_bits, n_bits, err_msg=f"{e} bits")
    # error handling
    for bad in ("unknown > 1.0", "__import__('os').system('ls')", "dev > missing_param"):
        with pytest.raises(Exception):
            compile_expression(bad, cols.keys(), ["thr"])


def test_metrics_rust_matches_python():
    _require_native()
    rng = np.random.default_rng(55)
    eq = 1.0 + np.cumsum(rng.normal(0.001, 0.01, 500)) / 10.0
    eq = np.maximum(eq, 0.2)
    pnls = rng.normal(5.0, 20.0, 300)
    rets = kbt.metrics.daily_returns(eq)
    bench = 1.0 + np.cumsum(rng.normal(0.0005, 0.008, 500)) / 10.0
    brets = kbt.metrics.daily_returns(bench)
    keys = ["sharpe", "sortino", "max_drawdown", "drawdown_duration", "calmar", "total_return",
            "cagr", "profit_factor", "trade_stats", "distribution_stats"]
    def run():
        out = {
            "daily_returns": kbt.metrics.daily_returns(eq),
            "sharpe": kbt.metrics.sharpe(rets),
            "sortino": kbt.metrics.sortino(rets),
            "max_drawdown": kbt.metrics.max_drawdown(eq),
            "drawdown_duration": kbt.metrics.drawdown_duration(eq),
            "calmar": kbt.metrics.calmar(eq),
            "total_return": kbt.metrics.total_return(eq),
            "cagr": kbt.metrics.cagr(eq),
            "profit_factor": kbt.metrics.profit_factor(pnls),
            "trade_stats": kbt.metrics.trade_stats(pnls),
            "distribution_stats": kbt.metrics.distribution_stats(rets),
            "alpha_beta": kbt.metrics.alpha_beta(rets, brets),
        }
        return out
    r = _with_backend("rust", run)
    p = _with_backend("numba", run)
    np.testing.assert_allclose(r["daily_returns"], p["daily_returns"], rtol=1e-12, atol=1e-12)
    for k in ("sharpe", "sortino", "max_drawdown", "calmar", "total_return", "cagr", "profit_factor"):
        if p[k] is None:
            assert r[k] is None
        else:
            assert r[k] == pytest.approx(p[k], rel=1e-10, abs=1e-10), k
    assert r["drawdown_duration"] == p["drawdown_duration"]
    for k in ("trade_stats", "distribution_stats", "alpha_beta"):
        for kk, pv in p[k].items():
            rv = r[k][kk]
            if pv is None:
                assert rv is None, (k, kk, rv)
            else:
                assert rv == pytest.approx(pv, rel=1e-9, abs=1e-9), (k, kk, rv, pv)


def test_validation_rust_matches_python_deterministic():
    _require_native()
    rng = np.random.default_rng(5)
    rets = rng.normal(0.0005, 0.01, 500)
    r = _with_backend("rust", lambda: (
        kbt.validation.expected_max_sharpe(0.01, 10, 0.0),
        kbt.validation.deflated_sharpe_ratio(rets, n_trials=5, var_sr=0.01),
    ))
    p = _with_backend("numba", lambda: (
        kbt.validation.expected_max_sharpe(0.01, 10, 0.0),
        kbt.validation.deflated_sharpe_ratio(rets, n_trials=5, var_sr=0.01),
    ))
    assert r[0] == pytest.approx(p[0], rel=1e-7, abs=1e-9)
    for key in ("dsr", "sr_hat", "sr0", "skew", "kurtosis"):
        assert r[1][key] == pytest.approx(p[1][key], rel=1e-6, abs=1e-8), key
    assert r[1]["sufficient_sample"] == p[1]["sufficient_sample"]
