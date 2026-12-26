"""Native Rust kernel checks for bars, ticks/L2, indicators, rules and options."""
from __future__ import annotations

import math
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


def test_tick_l2_features_and_simulations():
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
    bid_px = np.column_stack([bid, bid - 0.25])
    ask_px = np.column_stack([ask, ask + 0.25])
    bid_sz = np.column_stack([bsz, bsz * 0.5])
    ask_sz = np.column_stack([asz, asz * 0.5])

    mp = kbt.microprice(bid, ask, bsz, asz)
    np.testing.assert_allclose(mp, (bid * asz + ask * bsz) / (bsz + asz), rtol=1e-12, atol=1e-12)
    obi = kbt.order_book_imbalance(bsz, asz)
    np.testing.assert_allclose(obi, (bsz - asz) / (bsz + asz), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(kbt.spread_ticks(bid, ask, 0.25), np.ones(n), atol=1e-12)
    di = kbt.depth_imbalance(bid_sz, ask_sz)
    bs = bid_sz.sum(axis=1); az = ask_sz.sum(axis=1)
    np.testing.assert_allclose(di, (bs - az) / (bs + az), rtol=1e-12, atol=1e-12)
    tdelta = kbt.trade_delta(tsz, tside)
    np.testing.assert_allclose(tdelta, np.cumsum(tsz * tside), rtol=1e-12, atol=1e-12)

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
    for res, label in ((tick_res, "ticks"), (l2_res, "l2")):
        assert res.n_trades > 0, label
        assert np.isfinite(res.day_eq).all()
        assert len(res.trades(pandas=False)) == res.n_trades


def test_options_pricing_and_backtest():
    _require_native()
    n = 300
    rng = np.random.default_rng(9)
    s = np.linspace(90, 115, n)
    k = 100.0
    t = np.linspace(0.5, 0.01, n)
    v = 0.22
    r = 0.03
    q = 0.01
    p = kbt.bs_price(s, k, t, r, v, "call", q)
    # Independent Black-Scholes check at one point.
    i = 10
    d1 = (math.log(s[i] / k) + (r - q + 0.5 * v * v) * t[i]) / (v * math.sqrt(t[i]))
    d2 = d1 - v * math.sqrt(t[i])
    ncdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    expected = s[i] * math.exp(-q * t[i]) * ncdf(d1) - k * math.exp(-r * t[i]) * ncdf(d2)
    assert p[i] == pytest.approx(expected, rel=1e-10, abs=1e-10)
    g = kbt.bs_greeks(s, k, t, r, v, "call", q)
    for key in ("delta", "gamma", "vega", "theta", "rho"):
        assert g[key].shape == (n,) and np.isfinite(g[key]).all()
    iv = kbt.implied_volatility(p, s, k, t, r, "call", q)
    np.testing.assert_allclose(iv[t > 0.05], v, rtol=1e-4, atol=1e-4)

    ent = np.zeros(n, bool); ent[5] = True; ent[120] = True
    ext = np.zeros(n, bool); ext[60] = True; ext[200] = True
    legs = kbt.bull_call_spread(100, 110, expiry_idx=n - 1, vol=0.22)
    res = kbt.simulate_options(
        legs, s, ent, ext, rate=r, periods_per_year=252, contracts=1,
        fee_per_contract=0.75, slippage_frac=0.001, init_cash=50_000.0,
        day_end=np.array([n // 2 - 1, n - 1]),
    )
    assert res.n_trades > 0
    assert np.isfinite(res.day_eq).all()
    assert len(res.trades(pandas=False)) == res.n_trades


def test_indicators_native_values():
    _require_native()
    rng = np.random.default_rng(123)
    n = 5000
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    h = x + np.abs(rng.normal(0.0, 1.0, n))
    l = x - np.abs(rng.normal(0.0, 1.0, n))
    v = rng.uniform(1.0, 5.0, n)
    xn = np.arange(10, dtype=float); xn[4] = np.nan
    smn = kbt.indicators.sma(xn, 3)
    assert np.isnan(smn[4]) and np.isnan(smn[5]) and np.isnan(smn[6])
    assert smn[7] == pytest.approx(np.mean([5.0, 6.0, 7.0]))
    np.testing.assert_allclose(kbt.indicators.shift(x, 1)[1:], x[:-1], equal_nan=True)
    np.testing.assert_allclose(kbt.indicators.diff(x, 2)[2:], x[2:] - x[:-2], equal_nan=True)
    sma = kbt.indicators.sma(x, 20)
    assert np.isfinite(sma[1000])
    assert abs(kbt.indicators.rolling_min(x, 20)[1000] - np.nanmin(x[981:1001])) < 1e-12
    assert abs(kbt.indicators.rolling_max(x, 20)[1000] - np.nanmax(x[981:1001])) < 1e-12
    z = kbt.indicators.zscore(x, 20)
    win = x[981:1001]
    assert z[1000] == pytest.approx((x[1000] - win.mean()) / win.std(ddof=0), rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(kbt.indicators.clip(x, -1.0, 1.0), np.clip(x, -1.0, 1.0), equal_nan=True)
    tr = kbt.indicators.true_range(h, l, x)
    assert tr.shape == (n,) and np.isfinite(tr[1000])
    for name, arr in {
        "change": kbt.indicators.change(x, 2),
        "rolling_std": kbt.indicators.rolling_std(x, 20),
        "ema": kbt.indicators.ema(x, 20),
        "wma": kbt.indicators.wma(x, 20),
        "rsi": kbt.indicators.rsi(x, 14),
        "atr": kbt.indicators.atr(h, l, x, 14),
        "vwap": kbt.indicators.vwap(x, v),
        "bb_upper": kbt.indicators.bb_upper(x, 20, 2.0),
        "bb_lower": kbt.indicators.bb_lower(x, 20, 2.0),
        "cross_above": kbt.indicators.cross_above(x, kbt.indicators.ema(x, 20)),
        "cross_below": kbt.indicators.cross_below(x, kbt.indicators.ema(x, 20)),
    }.items():
        assert arr.shape == (n,), name
        assert np.isfinite(arr[3000:]).all(), name


def test_rules_native_matches_numpy():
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
        ("(dev > thr) & (d > 0.0)", ["thr"], {"thr": 0.3}, (cols["dev"] > 0.3) & (cols["d"] > 0.0)),
        ("(dev > 0.0) | (d < 0.0)", [], {}, (cols["dev"] > 0.0) | (cols["d"] < 0.0)),
        ("not (dev > 0.0)", [], {}, ~(cols["dev"] > 0.0)),
        ("(dev * 2.0 + d) > (thr / 2.0)", ["thr"], {"thr": 0.5}, (cols["dev"] * 2.0 + cols["d"]) > 0.25),
        ("dev > 0.0 if flag else d > 0.0", ["flag"], {"flag": 1.0}, cols["dev"] > 0.0),
        ("clip(dev, -1.0, 1.0) > 0.5", [], {}, np.clip(cols["dev"], -1.0, 1.0) > 0.5),
        ("(close > sma(close, 10)) & (zscore(dev, 20) < 0.5)", [], {},
         (cols["close"] > kbt.indicators.sma(cols["close"], 10)) & (kbt.indicators.zscore(cols["dev"], 20) < 0.5)),
        ("cross_above(close, ema(close, 10))", [], {},
         kbt.indicators.cross_above(cols["close"], kbt.indicators.ema(cols["close"], 10))),
        ("(dev > a) & (dev < b)", ["a", "b"], {"a": -0.5, "b": 0.5}, (cols["dev"] > -0.5) & (cols["dev"] < 0.5)),
        ("where(dev > 0.0, d, -d) > 0.0", [], {}, np.where(cols["dev"] > 0.0, cols["d"], -cols["d"]) > 0.0),
    ]
    for expr, params, pv, expected in cases:
        ce = compile_expression(expr, cols.keys(), params)
        mask = ce.eval(cols, pv)
        np.testing.assert_array_equal(mask, expected, err_msg=expr)
        np.testing.assert_array_equal(ce.eval_bits(cols, pv), to_bits(expected), err_msg=expr + " bits")
    for bad in ("unknown > 1.0", "__import__('os').system('ls')", "dev > missing_param"):
        with pytest.raises(Exception):
            compile_expression(bad, cols.keys(), ["thr"])


def test_metrics_and_validation_native():
    _require_native()
    rng = np.random.default_rng(55)
    eq = 1.0 + np.cumsum(rng.normal(0.001, 0.01, 500)) / 10.0
    eq = np.maximum(eq, 0.2)
    pnls = rng.normal(5.0, 20.0, 300)
    rets = kbt.metrics.daily_returns(eq)
    bench = 1.0 + np.cumsum(rng.normal(0.0005, 0.008, 500)) / 10.0
    brets = kbt.metrics.daily_returns(bench)
    md = kbt.metrics.max_drawdown(eq)
    peak = np.maximum.accumulate(eq)
    assert md == pytest.approx(abs(float((eq / peak - 1.0).min())) * 100.0, rel=1e-8, abs=1e-8)
    assert kbt.metrics.total_return(eq) == pytest.approx(float((eq[-1] - 1.0) * 100.0), rel=1e-10)
    assert kbt.metrics.profit_factor(pnls) is not None
    ts = kbt.metrics.trade_stats(pnls)
    assert ts["trades"] == len(pnls)
    ds = kbt.metrics.distribution_stats(rets)
    assert ds["kurtosis"] is not None and ds["skew"] is not None
    ab = kbt.metrics.alpha_beta(rets, brets)
    assert "alpha_pct" in ab and "beta" in ab
    assert kbt.validation.expected_max_sharpe(0.01, 10, 0.0) > 0.0
    dsr = kbt.validation.deflated_sharpe_ratio(rets, n_trials=5, var_sr=0.01)
    assert dsr["sufficient_sample"] is True
    assert 0.0 <= dsr["dsr"] <= 1.0
    mat = rng.normal(0, 0.01, size=(60, 8))
    pbo = kbt.validation.pbo_cscv(mat, n_splits=4, max_combos=16, seed=1)
    assert 0.0 <= pbo["pbo"] <= 1.0
