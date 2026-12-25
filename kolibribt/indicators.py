"""Vectorised technical indicators and rolling utilities for KolibriBT.

All functions take 1-D numpy arrays and return float64 arrays of the same
length (NaN before enough history, except where noted). Simple rolling
statistics are O(n) with numba; periodic windows are supported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ._lazy_numba import njit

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


def _use_rust() -> bool:
    return _rust.backend() == "rust" and _rust.ind_available()


@njit(cache=True)
def _shift_nb(x, period):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 0:
        return out
    for i in range(period, n):
        out[i] = x[i - period]
    return out


def shift(x: Any, period: int = 1) -> np.ndarray:
    """Lag ``x`` by ``period`` bars (NaN at the start)."""
    a = _as_f64(x)
    return _rust.ind_shift(a, int(period)) if _use_rust() else _shift_nb(a, int(period))


def diff(x: Any, period: int = 1) -> np.ndarray:
    """``x[i] - x[i-period]`` (NaN at the start)."""
    a = _as_f64(x)
    return _rust.ind_diff(a, int(period)) if _use_rust() else a - shift(a, period)


def change(x: Any, period: int = 1) -> np.ndarray:
    """Fractional change over ``period`` bars."""
    a = _as_f64(x)
    if _use_rust():
        return _rust.ind_change(a, int(period))
    prev = shift(a, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev != 0.0, a / prev - 1.0, np.nan)


@njit(cache=True)
def _rolling_mean_nb(x, window):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 1 or window > n:
        return out
    s = 0.0
    cnt = 0
    for i in range(n):
        v = x[i]
        if np.isnan(v):
            s = 0.0
            cnt = 0
        else:
            s += v
            cnt += 1
        if i >= window:
            old = x[i - window]
            if not np.isnan(old):
                s -= old
                cnt -= 1
        if cnt == window:
            out[i] = s / window
    return out


def rolling_mean(x: Any, window: int) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_rolling_mean(a, int(window)) if _use_rust() else _rolling_mean_nb(a, int(window))


def sma(x: Any, window: int) -> np.ndarray:
    """Simple moving average (alias of rolling_mean)."""
    return rolling_mean(x, window)


@njit(cache=True)
def _rolling_std_nb(x, window, ddof):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 1 or window > n:
        return out
    for i in range(window - 1, n):
        s = 0.0
        ok = True
        for k in range(i - window + 1, i + 1):
            v = x[k]
            if np.isnan(v):
                ok = False
                break
            s += v
        if not ok:
            continue
        mean = s / window
        ss = 0.0
        for k in range(i - window + 1, i + 1):
            d = x[k] - mean
            ss += d * d
        denom = window - ddof
        if denom > 0:
            out[i] = np.sqrt(ss / denom)
    return out


def rolling_std(x: Any, window: int, ddof: int = 0) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_rolling_std(a, int(window), int(ddof)) if _use_rust() else _rolling_std_nb(a, int(window), int(ddof))


@njit(cache=True)
def _rolling_minmax_nb(x, window, is_max):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 1 or window > n:
        return out
    for i in range(window - 1, n):
        m = x[i - window + 1]
        ok = not np.isnan(m)
        for k in range(i - window + 2, i + 1):
            v = x[k]
            if np.isnan(v):
                ok = False
                break
            if (v > m) if is_max else (v < m):
                m = v
        if ok:
            out[i] = m
    return out


def rolling_min(x: Any, window: int) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_rolling_min(a, int(window)) if _use_rust() else _rolling_minmax_nb(a, int(window), False)


def rolling_max(x: Any, window: int) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_rolling_max(a, int(window)) if _use_rust() else _rolling_minmax_nb(a, int(window), True)


def zscore(x: Any, window: int) -> np.ndarray:
    """Rolling z-score: ``(x - mean) / std`` (population std, ddof=0)."""
    a = _as_f64(x)
    if _use_rust():
        return _rust.ind_zscore(a, int(window))
    mu = rolling_mean(a, window)
    sd = rolling_std(a, window, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0.0, (a - mu) / sd, np.nan)


@njit(cache=True)
def _ema_nb(x, period):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 1:
        return out
    alpha = 2.0 / (period + 1.0)
    started = False
    prev = 0.0
    for i in range(n):
        v = x[i]
        if np.isnan(v):
            continue
        if not started:
            prev = v
            started = True
        else:
            prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def ema(x: Any, period: int) -> np.ndarray:
    """Exponential moving average seeded with the first valid value."""
    a = _as_f64(x)
    return _rust.ind_ema(a, int(period)) if _use_rust() else _ema_nb(a, int(period))


@njit(cache=True)
def _wma_nb(x, period):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 1 or period > n:
        return out
    denom = period * (period + 1) / 2.0
    for i in range(period - 1, n):
        s = 0.0
        ok = True
        w = 1.0
        for k in range(i - period + 1, i + 1):
            v = x[k]
            if np.isnan(v):
                ok = False
                break
            s += v * w
            w += 1.0
        if ok:
            out[i] = s / denom
    return out


def wma(x: Any, period: int) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_wma(a, int(period)) if _use_rust() else _wma_nb(a, int(period))


@njit(cache=True)
def _rsi_nb(x, period):
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 1 or n <= period:
        return out
    gain = 0.0
    loss = 0.0
    for i in range(1, period + 1):
        d = x[i] - x[i - 1]
        if d > 0:
            gain += d
        else:
            loss -= d
    avg_gain = gain / period
    avg_loss = loss / period
    out[period] = 100.0 - 100.0 / (1.0 + (avg_gain / avg_loss if avg_loss > 0 else np.inf))
    for i in range(period + 1, n):
        d = x[i] - x[i - 1]
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        out[i] = 100.0 - 100.0 / (1.0 + (avg_gain / avg_loss if avg_loss > 0 else np.inf))
    return out


def rsi(x: Any, period: int = 14) -> np.ndarray:
    """Wilder RSI (0..100)."""
    a = _as_f64(x)
    return _rust.ind_rsi(a, int(period)) if _use_rust() else _rsi_nb(a, int(period))


def true_range(high: Any, low: Any, close: Any) -> np.ndarray:
    h = _as_f64(high)
    l = _as_f64(low)
    c = _as_f64(close)
    if _use_rust():
        return _rust.ind_true_range(h, l, c)
    prev = shift(c, 1)
    tr1 = h - l
    tr2 = np.abs(h - prev)
    tr3 = np.abs(l - prev)
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    tr[0] = tr1[0]
    return tr


@njit(cache=True)
def _atr_nb(tr, period):
    n = tr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if period < 1 or n < period:
        return out
    s = 0.0
    for i in range(period):
        s += tr[i]
    prev = s / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = (prev * (period - 1) + tr[i]) / period
        out[i] = prev
    return out


def atr(high: Any, low: Any, close: Any, period: int = 14) -> np.ndarray:
    """Wilder Average True Range."""
    if _use_rust():
        return _rust.ind_atr(_as_f64(high), _as_f64(low), _as_f64(close), int(period))
    return _atr_nb(true_range(high, low, close), int(period))


@njit(cache=True)
def _vwap_nb(price, volume):
    n = price.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    pv = 0.0
    vv = 0.0
    for i in range(n):
        p = price[i]
        v = volume[i]
        if not np.isnan(p) and not np.isnan(v):
            pv += p * v
            vv += v
        if vv != 0.0:
            out[i] = pv / vv
    return out


def vwap(price: Any, volume: Any) -> np.ndarray:
    """Volume-weighted average price from the start of the series."""
    p = _as_f64(price)
    v = _as_f64(volume)
    if p.shape[0] != v.shape[0]:
        raise ValueError("price and volume must have the same length")
    return _rust.ind_vwap(p, v) if _use_rust() else _vwap_nb(p, v)


def bollinger_bands(x: Any, window: int = 20, num_std: float = 2.0):
    """Return ``(lower, middle, upper)`` arrays."""
    a = _as_f64(x)
    mid = rolling_mean(a, window)
    sd = rolling_std(a, window, 0)
    return mid - num_std * sd, mid, mid + num_std * sd


def bb_upper(x: Any, window: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Upper Bollinger band."""
    if _use_rust():
        return _rust.ind_bb_upper(_as_f64(x), int(window), float(num_std))
    return bollinger_bands(x, int(window), float(num_std))[2]


def bb_lower(x: Any, window: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Lower Bollinger band."""
    if _use_rust():
        return _rust.ind_bb_lower(_as_f64(x), int(window), float(num_std))
    return bollinger_bands(x, int(window), float(num_std))[0]


def cross_above(a: Any, b: Any) -> np.ndarray:
    """True on bars where ``a`` crosses above ``b`` (prev <=, now >)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 0:
        aa = np.full(bb.shape, float(aa))
    if bb.ndim == 0:
        bb = np.full(aa.shape, float(bb))
    if _use_rust():
        return _rust.ind_cross(aa, bb, True)
    prev_a = shift(aa, 1)
    prev_b = shift(bb, 1)
    with np.errstate(invalid="ignore"):
        return (aa > bb) & (prev_a <= prev_b)


def cross_below(a: Any, b: Any) -> np.ndarray:
    """True on bars where ``a`` crosses below ``b`` (prev >=, now <)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 0:
        aa = np.full(bb.shape, float(aa))
    if bb.ndim == 0:
        bb = np.full(aa.shape, float(bb))
    if _use_rust():
        return _rust.ind_cross(aa, bb, False)
    prev_a = shift(aa, 1)
    prev_b = shift(bb, 1)
    with np.errstate(invalid="ignore"):
        return (aa < bb) & (prev_a >= prev_b)


def clip(x: Any, lo: float, hi: float) -> np.ndarray:
    a = _as_f64(x)
    return _rust.ind_clip(a, float(lo), float(hi)) if _use_rust() else np.clip(a, lo, hi)


def abs_(x: Any) -> np.ndarray:
    return np.abs(_as_f64(x))


# --------------------------------------------------------------------------- #
# Numba-callable kernels (used by kolibribt.rules generated code)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _clip_nb(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


@njit(cache=True)
def _diff_nb(x, period):
    return x - _shift_nb(x, period)


@njit(cache=True)
def _change_nb(x, period):
    prev = _shift_nb(x, period)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if prev[i] != 0.0 and not np.isnan(prev[i]):
            out[i] = x[i] / prev[i] - 1.0
    return out


@njit(cache=True)
def _zscore_nb(x, window):
    mu = _rolling_mean_nb(x, window)
    sd = _rolling_std_nb(x, window, 0)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not np.isnan(sd[i]) and sd[i] > 0.0:
            out[i] = (x[i] - mu[i]) / sd[i]
    return out


@njit(cache=True)
def _cross_above_nb(a, b):
    n = a.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in range(1, n):
        if a[i] > b[i] and a[i - 1] <= b[i - 1]:
            out[i] = True
    return out


@njit(cache=True)
def _cross_below_nb(a, b):
    n = a.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in range(1, n):
        if a[i] < b[i] and a[i - 1] >= b[i - 1]:
            out[i] = True
    return out


@njit(cache=True)
def _rmin_nb(x, window):
    return _rolling_minmax_nb(x, window, False)


@njit(cache=True)
def _rmax_nb(x, window):
    return _rolling_minmax_nb(x, window, True)


@njit(cache=True)
def _tr_nb(h, l, c):
    n = h.shape[0]
    out = np.empty(n, dtype=np.float64)
    out[0] = h[0] - l[0]
    for i in range(1, n):
        a = h[i] - l[i]
        b = h[i] - c[i - 1]
        if b < 0:
            b = -b
        d = l[i] - c[i - 1]
        if d < 0:
            d = -d
        m = a
        if b > m:
            m = b
        if d > m:
            m = d
        out[i] = m
    return out


@njit(cache=True)
def _atr_hlc_nb(h, l, c, period):
    return _atr_nb(_tr_nb(h, l, c), period)


@njit(cache=True)
def _rolling_std_d_nb(x, window):
    return _rolling_std_nb(x, window, 0)


@njit(cache=True)
def _bb_upper_nb(x, window, num_std):
    mu = _rolling_mean_nb(x, window)
    sd = _rolling_std_nb(x, window, 0)
    return mu + num_std * sd


@njit(cache=True)
def _bb_lower_nb(x, window, num_std):
    mu = _rolling_mean_nb(x, window)
    sd = _rolling_std_nb(x, window, 0)
    return mu - num_std * sd
