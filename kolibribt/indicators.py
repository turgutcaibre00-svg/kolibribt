"""Vectorised technical indicators and rolling utilities for KolibriBT.

All kernels execute in the native Rust core. Functions take 1-D numpy arrays
and return float64 arrays of the same length (NaN before enough history, except
where noted).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import _rust

__all__ = [
    "shift",
    "diff",
    "change",
    "sma",
    "ema",
    "wma",
    "rsi",
    "atr",
    "true_range",
    "vwap",
    "rolling_mean",
    "rolling_std",
    "rolling_min",
    "rolling_max",
    "zscore",
    "bollinger_bands",
    "bb_upper",
    "bb_lower",
    "cross_above",
    "cross_below",
    "clip",
    "abs_",
]


def _as_f64(x: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))


def shift(x: Any, period: int = 1) -> np.ndarray:
    """Lag ``x`` by ``period`` bars (NaN at the start)."""
    return _rust.ind_shift(_as_f64(x), int(period))


def diff(x: Any, period: int = 1) -> np.ndarray:
    """``x[i] - x[i-period]`` (NaN at the start)."""
    return _rust.ind_diff(_as_f64(x), int(period))


def change(x: Any, period: int = 1) -> np.ndarray:
    """Fractional change over ``period`` bars."""
    return _rust.ind_change(_as_f64(x), int(period))


def rolling_mean(x: Any, window: int) -> np.ndarray:
    return _rust.ind_rolling_mean(_as_f64(x), int(window))


def sma(x: Any, window: int) -> np.ndarray:
    """Simple moving average (alias of rolling_mean)."""
    return rolling_mean(x, window)


def rolling_std(x: Any, window: int, ddof: int = 0) -> np.ndarray:
    return _rust.ind_rolling_std(_as_f64(x), int(window), int(ddof))


def rolling_min(x: Any, window: int) -> np.ndarray:
    return _rust.ind_rolling_min(_as_f64(x), int(window))


def rolling_max(x: Any, window: int) -> np.ndarray:
    return _rust.ind_rolling_max(_as_f64(x), int(window))


def zscore(x: Any, window: int) -> np.ndarray:
    return _rust.ind_zscore(_as_f64(x), int(window))


def ema(x: Any, period: int) -> np.ndarray:
    return _rust.ind_ema(_as_f64(x), int(period))


def wma(x: Any, period: int) -> np.ndarray:
    return _rust.ind_wma(_as_f64(x), int(period))


def rsi(x: Any, period: int = 14) -> np.ndarray:
    return _rust.ind_rsi(_as_f64(x), int(period))


def true_range(high: Any, low: Any, close: Any) -> np.ndarray:
    return _rust.ind_true_range(_as_f64(high), _as_f64(low), _as_f64(close))


def atr(high: Any, low: Any, close: Any, period: int = 14) -> np.ndarray:
    """Wilder Average True Range."""
    return _rust.ind_atr(_as_f64(high), _as_f64(low), _as_f64(close), int(period))


def vwap(price: Any, volume: Any) -> np.ndarray:
    """Volume-weighted average price from the start of the series."""
    p = _as_f64(price)
    v = _as_f64(volume)
    if p.shape[0] != v.shape[0]:
        raise ValueError("price and volume must have the same length")
    return _rust.ind_vwap(p, v)


def bollinger_bands(x: Any, window: int = 20, num_std: float = 2.0):
    """Return ``(lower, middle, upper)`` arrays."""
    a = _as_f64(x)
    mid = rolling_mean(a, window)
    sd = rolling_std(a, window, 0)
    return mid - num_std * sd, mid, mid + num_std * sd


def bb_upper(x: Any, window: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Upper Bollinger band."""
    return _rust.ind_bb_upper(_as_f64(x), int(window), float(num_std))


def bb_lower(x: Any, window: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Lower Bollinger band."""
    return _rust.ind_bb_lower(_as_f64(x), int(window), float(num_std))


def cross_above(a: Any, b: Any) -> np.ndarray:
    """True on bars where ``a`` crosses above ``b`` (prev <=, now >)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 0:
        aa = np.full(bb.shape, float(aa))
    if bb.ndim == 0:
        bb = np.full(aa.shape, float(bb))
    return _rust.ind_cross(aa, bb, True)


def cross_below(a: Any, b: Any) -> np.ndarray:
    """True on bars where ``a`` crosses below ``b`` (prev >=, now <)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 0:
        aa = np.full(bb.shape, float(aa))
    if bb.ndim == 0:
        bb = np.full(aa.shape, float(bb))
    return _rust.ind_cross(aa, bb, False)


def clip(x: Any, lo: float, hi: float) -> np.ndarray:
    return _rust.ind_clip(_as_f64(x), float(lo), float(hi))


def abs_(x: Any) -> np.ndarray:
    return np.abs(_as_f64(x))
