from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt.rules import RuleError, compile_expression  # noqa: E402


def _cols(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "dev": rng.normal(0, 1, n),
        "d": rng.normal(0, 1, n),
        "close": 100 + np.cumsum(rng.normal(0, 1, n)),
        "high": 101 + np.cumsum(rng.normal(0, 1, n)),
        "low": 99 + np.cumsum(rng.normal(0, 1, n)),
        "vol": rng.uniform(1, 5, n),
    }


def test_simple_comparison_and_bool_ops():
    c = _cols()
    r = compile_expression("(dev > thr) & (d > 0.0)", c.keys(), ["thr"])
    got = r.eval(c, {"thr": 0.3})
    exp = (c["dev"] > 0.3) & (c["d"] > 0.0)
    assert got.dtype == np.bool_
    np.testing.assert_array_equal(got, exp)
    r2 = compile_expression("(dev > 0.0) | (d < 0.0)", c.keys(), [])
    np.testing.assert_array_equal(r2.eval(c), (c["dev"] > 0.0) | (c["d"] < 0.0))
    r3 = compile_expression("not (dev > 0.0)", c.keys(), [])
    np.testing.assert_array_equal(r3.eval(c), ~(c["dev"] > 0.0))


def test_arithmetic_and_ifexp():
    c = _cols()
    r = compile_expression("(dev * 2.0 + d) > (thr / 2.0)", c.keys(), ["thr"])
    np.testing.assert_array_equal(r.eval(c, {"thr": 0.5}), (c["dev"] * 2.0 + c["d"]) > 0.25)
    r2 = compile_expression("dev > 0.0 if flag else d > 0.0", c.keys(), ["flag"])
    np.testing.assert_array_equal(r2.eval(c, {"flag": 1.0}), c["dev"] > 0.0)
    r3 = compile_expression("clip(dev, -1.0, 1.0) > 0.5", c.keys(), [])
    np.testing.assert_array_equal(r3.eval(c), np.clip(c["dev"], -1.0, 1.0) > 0.5)


def test_indicators_inside_rules_match_python_impl():
    c = _cols()
    r = compile_expression("(close > sma(close, 10)) & (zscore(dev, 20) < 0.5)", c.keys(), [])
    exp = (c["close"] > kbt.indicators.sma(c["close"], 10)) & (kbt.indicators.zscore(c["dev"], 20) < 0.5)
    np.testing.assert_array_equal(r.eval(c), exp)
    r2 = compile_expression("cross_above(close, ema(close, 10))", c.keys(), [])
    exp2 = kbt.indicators.cross_above(c["close"], kbt.indicators.ema(c["close"], 10))
    np.testing.assert_array_equal(r2.eval(c), exp2)
    r3 = compile_expression("close > bb_lower(close, 20, 2.0)", c.keys(), [])
    exp3 = c["close"] > kbt.indicators.bb_lower(c["close"], 20, 2.0)
    np.testing.assert_array_equal(r3.eval(c), exp3)


def test_chained_comparison_and_errors():
    c = _cols()
    r = compile_expression("(dev > a) & (dev < b)", c.keys(), ["a", "b"])
    np.testing.assert_array_equal(r.eval(c, {"a": -0.5, "b": 0.5}), (c["dev"] > -0.5) & (c["dev"] < 0.5))
    with pytest.raises(RuleError):
        compile_expression("unknown > 1.0", c.keys(), [])
    with pytest.raises(RuleError):
        compile_expression("__import__('os').system('ls')", c.keys(), [])
    rr = compile_expression("dev > 0.0", c.keys(), [])
    with pytest.raises(RuleError):
        compile_expression("dev > missing_param", c.keys(), ["thr"])
    with pytest.raises(RuleError):
        rr.eval({"d": c["d"]})


def test_indicators_basic_values():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(kbt.indicators.shift(x, 1), [np.nan, 1, 2, 3, 4])
    np.testing.assert_allclose(kbt.indicators.sma(x, 3)[2:], [2.0, 3.0, 4.0])
    assert kbt.indicators.ema(x, 2)[0] == 1.0
    assert np.isnan(kbt.indicators.rsi(x, 3)[2])
    assert not np.isnan(kbt.indicators.rsi(x, 3)[3])
    hh = np.array([2.0, 3.0, 4.0])
    ll = np.array([1.0, 2.0, 3.0])
    cc = np.array([1.5, 2.5, 3.5])
    np.testing.assert_allclose(kbt.indicators.true_range(hh, ll, cc), [1.0, 1.5, 1.5])


def test_fused_eval_bits_matches_eval_and_to_bits():
    from kolibribt._fast import to_bits

    c = _cols(50_000, 3)
    cases = [
        ("dev > thr", ["thr"], {"thr": 0.25}),
        ("dev > thr", ["thr"], {"thr": -0.1}),
        ("(dev > 0.2) & (d < 0.4)", [], {}),
        ("(dev > 0.2) | (d < 0.0)", [], {}),
        ("not (dev > 0.0)", [], {}),
        ("dev * 2.0 > 0.5", [], {}),
    ]
    for expr, params, pv in cases:
        ce = compile_expression(expr, c.keys(), params)
        if not params and ce.bits_func is None:
            continue
        got = ce.eval_bits(c, pv, len(c["dev"]))
        exp = to_bits(ce.eval(c, pv, len(c["dev"])))
        np.testing.assert_array_equal(got, exp)
    with_fn = compile_expression("rolling_mean(dev, 10) > 0.0", c.keys(), [])
    assert with_fn.bits_func is None  # falls back to eval + packbits
    np.testing.assert_array_equal(with_fn.eval_bits(c), to_bits(with_fn.eval(c)))
