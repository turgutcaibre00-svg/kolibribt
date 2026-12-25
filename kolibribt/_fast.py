"""KolibriBT fast path: fused numba signal scanning + bar-level stat kernel.

Adds on top of the reference ``sim.py``:

* ``scan_gt`` / ``scan_lt`` / ``scan_symmetric``: single-pass numba scans that
  emit sorted sparse signal indices without materialising boolean arrays;
  float32 features are supported (half the memory traffic).
* ``prepare_blocks``: per-block summaries of high/low (shared across configs).
* ``simulate_fast_nb``: the same Nautilus-like semantics as
  ``simulate_sparse_nb`` but computes max drawdown and its duration inside the
  kernel (no per-bar equity path arrays) and jumps between "events" (barrier
  hit or exit signal) using the block summaries.
* ``sweep_thresholds``: parallel threshold sweep for the common
  ``feature > thr`` / ``feature < -thr`` rule family.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

import numpy as np
from ._lazy_numba import njit

__all__ = [
    "scan_gt",
    "scan_lt",
    "scan_symmetric",
    "prepare_blocks",
    "prepare_signals_fast",
    "simulate_fast_nb",
    "simulate_fast",
    "run_threshold_nb",
    "sweep_thresholds",
    "simulate_fast_bits_nb",
    "to_bits",
    "bits_from_indices",
    "bitsets_symmetric",
]

BLOCK_SIZE = 128


# --------------------------------------------------------------------------- #
# Fused sparse signal scans
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _scan_gt_nb(a, thr, out):
    k = 0
    for i in range(a.shape[0]):
        if a[i] > thr:
            out[k] = i
            k += 1
    return k


@njit(cache=True, nogil=True)
def _scan_lt_nb(a, thr, out):
    k = 0
    for i in range(a.shape[0]):
        if a[i] < thr:
            out[k] = i
            k += 1
    return k


@njit(cache=True, nogil=True)
def _count_gt_nb(a, thr):
    k = 0
    for i in range(a.shape[0]):
        if a[i] > thr:
            k += 1
    return k


@njit(cache=True, nogil=True)
def _count_lt_nb(a, thr):
    k = 0
    for i in range(a.shape[0]):
        if a[i] < thr:
            k += 1
    return k


@njit(cache=True, nogil=True)
def _scan_sym_nb(a, thr, lo_buf, so_buf):
    """Fill ``lo_buf`` / ``so_buf`` with ``a > thr`` / ``a < -thr`` in one pass."""
    nl = 0
    ns = 0
    for i in range(a.shape[0]):
        v = a[i]
        gt = v > thr
        lt = v < -thr
        if gt and not lt:
            lo_buf[nl] = i
            nl += 1
        elif lt and not gt:
            so_buf[ns] = i
            ns += 1
    return nl, ns


@njit(cache=True, nogil=True)
def _filter_gt_nb(a, prev, thr, out):
    """Keep ``prev`` indices (already sorted) whose ``a[idx] > thr``."""
    k = 0
    for t in range(prev.shape[0]):
        idx = prev[t]
        if a[idx] > thr:
            out[k] = idx
            k += 1
    return k


@njit(cache=True, nogil=True)
def _filter_lt_nb(a, prev, thr, out):
    """Keep ``prev`` indices (already sorted) whose ``a[idx] < thr``."""
    k = 0
    for t in range(prev.shape[0]):
        idx = prev[t]
        if a[idx] < thr:
            out[k] = idx
            k += 1
    return k


@njit(cache=True, nogil=True, inline='always')
def _lower_bound_nb(arr, n, j):
    """First index i in [0, n) with ``arr[i] >= j`` (or n)."""
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < j:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _prepare_signals_nb(le, lx, se, sx):
    """Fused ``prepare_signals``: one counting pass + one fill pass."""
    n = le.shape[0]
    nl = 0
    ns = 0
    nxl = 0
    nxs = 0
    for i in range(n):
        l = le[i]
        s = se[i]
        if l and not s:
            nl += 1
        elif s and not l:
            ns += 1
        if lx[i]:
            nxl += 1
        if sx[i]:
            nxs += 1
    long_b = np.empty(nl, dtype=np.int64)
    short_b = np.empty(ns, dtype=np.int64)
    xl_b = np.empty(nxl, dtype=np.int64)
    xs_b = np.empty(nxs, dtype=np.int64)
    il = 0
    is_ = 0
    ixl = 0
    ixs = 0
    for i in range(n):
        l = le[i]
        s = se[i]
        if l and not s:
            long_b[il] = i
            il += 1
        elif s and not l:
            short_b[is_] = i
            is_ += 1
        if lx[i]:
            xl_b[ixl] = i
            ixl += 1
        if sx[i]:
            xs_b[ixs] = i
            ixs += 1
    return long_b, short_b, xl_b, xs_b


# --------------------------------------------------------------------------- #
# Bitset signals (uint64 words, bit i = bar i, little bit order)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True, inline='always')
def _ctz64(x):
    n = 0
    if (x & np.uint64(0xFFFFFFFF)) == np.uint64(0):
        n += 32
        x = x >> np.uint64(32)
    if (x & np.uint64(0xFFFF)) == np.uint64(0):
        n += 16
        x = x >> np.uint64(16)
    if (x & np.uint64(0xFF)) == np.uint64(0):
        n += 8
        x = x >> np.uint64(8)
    if (x & np.uint64(0xF)) == np.uint64(0):
        n += 4
        x = x >> np.uint64(4)
    if (x & np.uint64(0x3)) == np.uint64(0):
        n += 2
        x = x >> np.uint64(2)
    if (x & np.uint64(0x1)) == np.uint64(0):
        n += 1
    return n


@njit(cache=True, nogil=True, inline='always')
def _next_set_bit(bits, n, start):
    """Smallest bar index >= start whose bit is set (or n)."""
    if start >= n:
        return n
    w = start >> 6
    nw = bits.shape[0]
    if w >= nw:
        return n
    shift = np.uint64(start & 63)
    mask = np.uint64(0xFFFFFFFFFFFFFFFF) << shift
    x = bits[w] & mask
    while True:
        if x != np.uint64(0):
            idx = (w << 6) + _ctz64(x)
            return idx if idx < n else n
        w += 1
        if w >= nw:
            return n
        x = bits[w]


@njit(cache=True, nogil=True)
def _bits_from_indices_nb(idx, n_words):
    bits = np.zeros(n_words, dtype=np.uint64)
    for t in range(idx.shape[0]):
        i = idx[t]
        if i >= 0:
            bits[i >> 6] = bits[i >> 6] | (np.uint64(1) << np.uint64(i & 63))
    return bits


def _as_1d(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a).reshape(-1))


def scan_gt(a: np.ndarray, thr: float) -> np.ndarray:
    """Sorted int64 indices where ``a > thr`` (single fused pass)."""
    a = _as_1d(a)
    out = np.empty(a.shape[0], dtype=np.int64)
    k = _scan_gt_nb(a, thr, out)
    return out[:k].copy()


def scan_lt(a: np.ndarray, thr: float) -> np.ndarray:
    """Sorted int64 indices where ``a < thr`` (single fused pass)."""
    a = _as_1d(a)
    out = np.empty(a.shape[0], dtype=np.int64)
    k = _scan_lt_nb(a, thr, out)
    return out[:k].copy()


def scan_symmetric(a: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """(indices of ``a > thr``, indices of ``a < -thr``): one fused pass."""
    a = _as_1d(a)
    n = a.shape[0]
    lo_buf = np.empty(n, dtype=np.int64)
    so_buf = np.empty(n, dtype=np.int64)
    nl, ns = _scan_sym_nb(a, float(thr), lo_buf, so_buf)
    return lo_buf[:nl].copy(), so_buf[:ns].copy()


def prepare_signals_fast(le, lx, se, sx) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused numba version of :func:`kolibribt.prepare_signals`."""
    le = np.ascontiguousarray(np.asarray(le, dtype=np.bool_).reshape(-1))
    lx = np.ascontiguousarray(np.asarray(lx, dtype=np.bool_).reshape(-1))
    se = np.ascontiguousarray(np.asarray(se, dtype=np.bool_).reshape(-1))
    sx = np.ascontiguousarray(np.asarray(sx, dtype=np.bool_).reshape(-1))
    n = le.shape[0]
    if lx.shape[0] != n or se.shape[0] != n or sx.shape[0] != n:
        raise ValueError("all signal arrays must have the same length")
    return _prepare_signals_nb(le, lx, se, sx)


# --------------------------------------------------------------------------- #
# Barrier block summaries (shared across configs)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _block_summary_nb(high_a, low_a, block_size):
    n = high_a.shape[0]
    nb = (n + block_size - 1) // block_size
    hi = np.empty(nb, dtype=np.float64)
    lo = np.empty(nb, dtype=np.float64)
    for b in range(nb):
        s = b * block_size
        e = s + block_size
        if e > n:
            e = n
        hm = high_a[s]
        lm = low_a[s]
        for i in range(s + 1, e):
            v = high_a[i]
            if v > hm:
                hm = v
            v = low_a[i]
            if v < lm:
                lm = v
        hi[b] = hm
        lo[b] = lm
    return hi, lo


def prepare_blocks(high, low, block_size: int = BLOCK_SIZE) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-block ``(high_max, low_min, block_size)`` to skip quiet in-market blocks."""
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    if h.shape[0] != l.shape[0]:
        raise ValueError("high and low must have the same length")
    hi, lo = _block_summary_nb(h, l, int(block_size))
    return hi, lo, int(block_size)


# --------------------------------------------------------------------------- #
# Fast kernel: event jumps + in-kernel drawdown
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True, inline='always')
def _next_barrier_nb(high_a, low_a, hi_max, lo_min, block_size, j, limit, pos, stop, tp):
    """First bar in [j, limit] whose high/low triggers stop or take-profit.

    Returns ``limit + 1`` if no barrier is touched in that range.
    """
    n = high_a.shape[0]
    if limit >= n:
        limit = n - 1
    if j > limit:
        return limit + 1
    if stop <= 0.0 and tp <= 0.0:
        return limit + 1
    b = j // block_size
    nb = hi_max.shape[0]
    while b < nb:
        bs = b * block_size
        be = bs + block_size - 1
        if be > limit:
            be = limit
        if bs > limit:
            return limit + 1
        if bs < j:
            bs = j
        if pos > 0:
            skip = (stop <= 0.0 or lo_min[b] > stop) and (tp <= 0.0 or hi_max[b] < tp)
        else:
            skip = (stop <= 0.0 or hi_max[b] < stop) and (tp <= 0.0 or lo_min[b] > tp)
        if not skip:
            for i in range(bs, be + 1):
                if pos > 0:
                    if stop > 0.0 and low_a[i] <= stop:
                        return i
                    if tp > 0.0 and high_a[i] >= tp:
                        return i
                else:
                    if stop > 0.0 and high_a[i] >= stop:
                        return i
                    if tp > 0.0 and low_a[i] <= tp:
                        return i
        b += 1
    return limit + 1


@njit(cache=True, nogil=True)
def simulate_fast_nb(
    open_a,
    high_a,
    low_a,
    close_a,
    e_long,
    e_short,
    xl_bar,
    xs_bar,
    day_end,
    hi_max,
    lo_min,
    block_size,
    contracts,
    sl_stop,
    tp_stop,
    fee_frac,
    slip_frac,
    init_cash,
):
    """Fast Nautilus-like simulation.

    Returns ``(day_eq, pnls, n_trades, max_dd_pct, max_dd_duration_bars)``.

    ``max_dd_pct`` / ``max_dd_duration_bars`` follow the exact same convention
    as orderflow's ``compute_metrics_sparse`` over the in-market equity samples
    (flat stretches carry constant equity and never deepen a drawdown):
    peak starts at ``init_cash`` at bar -1; a barrier-exit bar contributes a
    sample of post-trade cash; signal exits at the open contribute no sample;
    duration is the longest ``bar - peak_bar`` underwater span (and to
    ``n_bars`` when still underwater on the last sample).
    """
    n = close_a.shape[0]
    nd = day_end.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    max_trades = e_long.shape[0] + e_short.shape[0] + 2
    pnls = np.empty(max_trades, dtype=np.float64)
    nt = 0
    n_days_tracked = 1

    cash = float(init_cash)
    last_eq = float(init_cash)
    day_k = 0

    nle = e_long.shape[0]
    nse = e_short.shape[0]
    nxl = xl_bar.shape[0]
    nxs = xs_bar.shape[0]
    pl = 0
    ps = 0
    i = 0

    # drawdown state (equity space peak; price space within a trade)
    peak_eq = float(init_cash)
    peak_bar = -1
    max_dd_pct = 0.0
    max_dur = 0
    had_sample = False
    last_sample_eq = float(init_cash)

    finished = False
    while not finished:
        # ---- flat: next entry-signal bar >= i ----
        while pl < nle and e_long[pl] < i:
            pl += 1
        while ps < nse and e_short[ps] < i:
            ps += 1
        if pl >= nle and ps >= nse:
            break
        if ps >= nse or (pl < nle and e_long[pl] < e_short[ps]):
            e = e_long[pl]
            pl += 1
            direction = 1
        else:
            e = e_short[ps]
            ps += 1
            direction = -1
        g = e + 1
        if g >= n:
            break

        while day_k < nd and day_end[day_k] < g:
            day_eq[day_k] = last_eq
            day_k += 1

        # ---- entry fill at bar g open ----
        oj = open_a[g]
        if direction > 0:
            entry = oj * (1.0 + slip_frac)
            stop = entry * (1.0 - sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 + tp_stop) if tp_stop > 0.0 else 0.0
        else:
            entry = oj * (1.0 - slip_frac)
            stop = entry * (1.0 + sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 - tp_stop) if tp_stop > 0.0 else 0.0
        entry_fee = entry * contracts * fee_frac
        pos = direction
        # express the global equity peak as an equivalent close price
        peak_px = entry + (peak_eq - cash + entry_fee) / contracts if pos > 0 else entry - (peak_eq - cash + entry_fee) / contracts
        trough_px = np.inf if pos > 0 else -np.inf
        j = g
        exit_pending = False

        # ---- in-market: jump between barrier / exit-signal events ----
        while True:
            if exit_pending:
                oj2 = open_a[j]
                if pos > 0:
                    ex = oj2 * (1.0 - slip_frac)
                    gross = (ex - entry) * contracts
                else:
                    ex = oj2 * (1.0 + slip_frac)
                    gross = (entry - ex) * contracts
                p = gross - ex * contracts * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                nt += 1
                last_eq = cash
                if day_k < nd and day_end[day_k] == j:
                    day_eq[day_k] = last_eq
                    day_k += 1
                pos = 0
                i = j
                break

            # next exit-signal bar for the open direction (binary search)
            if pos > 0:
                q = _lower_bound_nb(xl_bar, nxl, j)
                sig_bar = xl_bar[q] if (q < nxl and xl_bar[q] < n) else n
            else:
                q = _lower_bound_nb(xs_bar, nxs, j)
                sig_bar = xs_bar[q] if (q < nxs and xs_bar[q] < n) else n

            barr_bar = _next_barrier_nb(high_a, low_a, hi_max, lo_min, block_size, j, sig_bar if sig_bar < n else n - 1, pos, stop, tp)
            if barr_bar > sig_bar:
                # quiet segment + exit-signal bar: mark-to-market every bar
                q_end = sig_bar if sig_bar < n else n
                if q_end > n:
                    q_end = n
            else:
                q_end = barr_bar

            # quiet bars [j, q_end): only mark-to-market (no barrier, no exit)
            while j < q_end:
                cj = close_a[j]
                if pos > 0:
                    if cj >= peak_px:
                        peak_eq = cash + contracts * (cj - entry) - entry_fee
                        peak_px = cj
                        peak_bar = j
                        trough_px = np.inf
                    else:
                        if cj < trough_px:
                            trough_px = cj
                            dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0
                            if dd < -max_dd_pct / 100.0:
                                max_dd_pct = -dd * 100.0
                        dur = j - peak_bar
                        if dur > max_dur:
                            max_dur = dur
                        last_sample_eq = cash + contracts * (cj - entry) - entry_fee
                        had_sample = True
                else:
                    if cj <= peak_px:
                        peak_eq = cash + contracts * (entry - cj) - entry_fee
                        peak_px = cj
                        peak_bar = j
                        trough_px = -np.inf
                    else:
                        if cj > trough_px:
                            trough_px = cj
                            dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0
                            if dd < -max_dd_pct / 100.0:
                                max_dd_pct = -dd * 100.0
                        dur = j - peak_bar
                        if dur > max_dur:
                            max_dur = dur
                        last_sample_eq = cash + contracts * (entry - cj) - entry_fee
                        had_sample = True
                if day_k < nd and day_end[day_k] == j:
                    if pos > 0:
                        last_eq = cash + contracts * (cj - entry) - entry_fee
                    else:
                        last_eq = cash + contracts * (entry - cj) - entry_fee
                    day_eq[day_k] = last_eq
                    day_k += 1
                j += 1

            if j >= n:
                # end of data with an open position
                cj2 = close_a[n - 1]
                if pos > 0:
                    gross = (cj2 - entry) * contracts
                else:
                    gross = (entry - cj2) * contracts
                p = gross - cj2 * contracts * fee_frac
                pnls[nt] = p
                nt += 1
                cash += p
                pos = 0
                finished = True
                break

            if j == barr_bar:
                # barrier check at bar j (barrier wins over a same-bar exit signal)
                oo = open_a[j]
                hh = high_a[j]
                ll = low_a[j]
                hit_px = 0.0
                is_stop = False
                hit = False
                if pos > 0:
                    if stop > 0.0 and ll <= stop:
                        hit = True
                        is_stop = True
                        hit_px = oo if oo < stop else stop
                    elif tp > 0.0 and hh >= tp:
                        hit = True
                        is_stop = False
                        hit_px = oo if oo > tp else tp
                else:
                    if stop > 0.0 and hh >= stop:
                        hit = True
                        is_stop = True
                        hit_px = oo if oo > stop else stop
                    elif tp > 0.0 and ll <= tp:
                        hit = True
                        is_stop = False
                        hit_px = oo if oo < tp else tp
                # (hit must be True here by construction of barr_bar)
                if pos > 0:
                    ex = hit_px * (1.0 - slip_frac) if is_stop else hit_px
                    gross = (ex - entry) * contracts
                else:
                    ex = hit_px * (1.0 + slip_frac) if is_stop else hit_px
                    gross = (entry - ex) * contracts
                p = gross - ex * contracts * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                nt += 1
                pos = 0
                last_eq = cash
                # barrier-exit bar contributes an equity sample of post-trade cash
                if cash >= peak_eq:
                    peak_eq = cash
                    peak_bar = j
                else:
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    dd = cash / peak_eq - 1.0
                    if dd < -max_dd_pct / 100.0:
                        max_dd_pct = -dd * 100.0
                last_sample_eq = cash
                had_sample = True
                if day_k < nd and day_end[day_k] == j:
                    day_eq[day_k] = last_eq
                    day_k += 1
                if j == g:
                    i = j
                else:
                    i = j + 1
                break

            # j == sig_bar < barr_bar: mark at close, then exit at next open
            cj = close_a[j]
            if pos > 0:
                if cj >= peak_px:
                    peak_eq = cash + contracts * (cj - entry) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = np.inf
                else:
                    if cj < trough_px:
                        trough_px = cj
                        dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + contracts * (cj - entry) - entry_fee
                    had_sample = True
            else:
                if cj <= peak_px:
                    peak_eq = cash + contracts * (entry - cj) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = -np.inf
                else:
                    if cj > trough_px:
                        trough_px = cj
                        dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + contracts * (entry - cj) - entry_fee
                    had_sample = True
            if day_k < nd and day_end[day_k] == j:
                if pos > 0:
                    last_eq = cash + contracts * (cj - entry) - entry_fee
                else:
                    last_eq = cash + contracts * (entry - cj) - entry_fee
                day_eq[day_k] = last_eq
                day_k += 1
            exit_pending = True
            j += 1
            if j >= n:
                cj2 = close_a[n - 1]
                if pos > 0:
                    gross = (cj2 - entry) * contracts
                else:
                    gross = (entry - cj2) * contracts
                p = gross - cj2 * contracts * fee_frac
                pnls[nt] = p
                nt += 1
                cash += p
                pos = 0
                finished = True
                break

    while day_k < nd:
        day_eq[day_k] = last_eq
        day_k += 1

    if had_sample and peak_bar >= 0 and last_sample_eq < peak_eq:
        dur_end = n - peak_bar
        if dur_end > max_dur:
            max_dur = dur_end

    return day_eq, pnls[:nt], nt, max_dd_pct, max_dur


@njit(cache=True, nogil=True)
def simulate_fast_bits_nb(
    open_a,
    high_a,
    low_a,
    close_a,
    long_bits,
    short_bits,
    xl_bits,
    xs_bits,
    day_end,
    hi_max,
    lo_min,
    block_size,
    contracts,
    sl_stop,
    tp_stop,
    fee_frac,
    slip_frac,
    init_cash,
):
    """Bitset-signal variant of :func:`simulate_fast_nb` (same semantics).

    Signal inputs are ``uint64`` bitsets (bit i = bar i, little bit order) as
    produced by :func:`to_bits` / the chunked threshold scanner. While flat the
    kernel finds the next entry bit with word-level skips; time is still spent
    only on in-market bars and events.
    """
    n = close_a.shape[0]
    nd = day_end.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    n_words = long_bits.shape[0]
    # conservative trade bound: every bar could enter
    pnls = np.empty(n // 2 + 2, dtype=np.float64)
    nt = 0

    cash = float(init_cash)
    last_eq = float(init_cash)
    day_k = 0
    next_de = day_end[0] if nd > 0 else n

    i = 0
    xl_c = -1
    xs_c = -1

    peak_eq = float(init_cash)
    peak_bar = -1
    max_dd_pct = 0.0
    max_dur = 0
    had_sample = False
    last_sample_eq = float(init_cash)

    finished = False
    while not finished:
        # ---- flat: next entry-signal bar >= i ----
        el = _next_set_bit(long_bits, n, i)
        es = _next_set_bit(short_bits, n, i)
        if el >= n and es >= n:
            break
        if es >= n or (el < n and el < es):
            e = el
            direction = 1
        else:
            e = es
            direction = -1
        g = e + 1
        if g >= n:
            break

        while next_de < g:
            day_eq[day_k] = last_eq
            day_k += 1
            next_de = day_end[day_k] if day_k < nd else n

        # ---- entry fill at bar g open ----
        oj = open_a[g]
        if direction > 0:
            entry = oj * (1.0 + slip_frac)
            stop = entry * (1.0 - sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 + tp_stop) if tp_stop > 0.0 else 0.0
        else:
            entry = oj * (1.0 - slip_frac)
            stop = entry * (1.0 + sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 - tp_stop) if tp_stop > 0.0 else 0.0
        entry_fee = entry * contracts * fee_frac
        pos = direction
        peak_px = entry + (peak_eq - cash + entry_fee) / contracts if pos > 0 else entry - (peak_eq - cash + entry_fee) / contracts
        trough_px = np.inf if pos > 0 else -np.inf
        j = g
        exit_pending = False

        while True:
            if exit_pending:
                oj2 = open_a[j]
                if pos > 0:
                    ex = oj2 * (1.0 - slip_frac)
                    gross = (ex - entry) * contracts
                else:
                    ex = oj2 * (1.0 + slip_frac)
                    gross = (entry - ex) * contracts
                p = gross - ex * contracts * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                nt += 1
                last_eq = cash
                if j == next_de:
                    day_eq[day_k] = last_eq
                    day_k += 1
                    next_de = day_end[day_k] if day_k < nd else n
                pos = 0
                i = j
                break

            if pos > 0:
                if xl_c < j:
                    xl_c = _next_set_bit(xl_bits, n, j)
                sig_bar = xl_c
            else:
                if xs_c < j:
                    xs_c = _next_set_bit(xs_bits, n, j)
                sig_bar = xs_c

            barr_bar = _next_barrier_nb(high_a, low_a, hi_max, lo_min, block_size, j, sig_bar if sig_bar < n else n - 1, pos, stop, tp)
            if barr_bar > sig_bar:
                q_end = sig_bar if sig_bar < n else n
                if q_end > n:
                    q_end = n
            else:
                q_end = barr_bar

            # quiet bars [j, q_end): only mark-to-market
            while j < q_end:
                cj = close_a[j]
                if pos > 0:
                    if cj >= peak_px:
                        peak_eq = cash + contracts * (cj - entry) - entry_fee
                        peak_px = cj
                        peak_bar = j
                        trough_px = np.inf
                    else:
                        if cj < trough_px:
                            trough_px = cj
                            dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0
                            if dd < -max_dd_pct / 100.0:
                                max_dd_pct = -dd * 100.0
                        dur = j - peak_bar
                        if dur > max_dur:
                            max_dur = dur
                        last_sample_eq = cash + contracts * (cj - entry) - entry_fee
                        had_sample = True
                else:
                    if cj <= peak_px:
                        peak_eq = cash + contracts * (entry - cj) - entry_fee
                        peak_px = cj
                        peak_bar = j
                        trough_px = -np.inf
                    else:
                        if cj > trough_px:
                            trough_px = cj
                            dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0
                            if dd < -max_dd_pct / 100.0:
                                max_dd_pct = -dd * 100.0
                        dur = j - peak_bar
                        if dur > max_dur:
                            max_dur = dur
                        last_sample_eq = cash + contracts * (entry - cj) - entry_fee
                        had_sample = True
                if j == next_de:
                    if pos > 0:
                        last_eq = cash + contracts * (cj - entry) - entry_fee
                    else:
                        last_eq = cash + contracts * (entry - cj) - entry_fee
                    day_eq[day_k] = last_eq
                    day_k += 1
                    next_de = day_end[day_k] if day_k < nd else n
                j += 1

            if j >= n:
                cj2 = close_a[n - 1]
                if pos > 0:
                    gross = (cj2 - entry) * contracts
                else:
                    gross = (entry - cj2) * contracts
                p = gross - cj2 * contracts * fee_frac
                pnls[nt] = p
                nt += 1
                cash += p
                pos = 0
                finished = True
                break

            if j == barr_bar:
                oo = open_a[j]
                hh = high_a[j]
                ll = low_a[j]
                hit_px = 0.0
                is_stop = False
                if pos > 0:
                    if stop > 0.0 and ll <= stop:
                        is_stop = True
                        hit_px = oo if oo < stop else stop
                    elif tp > 0.0 and hh >= tp:
                        is_stop = False
                        hit_px = oo if oo > tp else tp
                else:
                    if stop > 0.0 and hh >= stop:
                        is_stop = True
                        hit_px = oo if oo > stop else stop
                    elif tp > 0.0 and ll <= tp:
                        is_stop = False
                        hit_px = oo if oo < tp else tp
                if pos > 0:
                    ex = hit_px * (1.0 - slip_frac) if is_stop else hit_px
                    gross = (ex - entry) * contracts
                else:
                    ex = hit_px * (1.0 + slip_frac) if is_stop else hit_px
                    gross = (entry - ex) * contracts
                p = gross - ex * contracts * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                nt += 1
                pos = 0
                last_eq = cash
                if cash >= peak_eq:
                    peak_eq = cash
                    peak_bar = j
                else:
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    dd = cash / peak_eq - 1.0
                    if dd < -max_dd_pct / 100.0:
                        max_dd_pct = -dd * 100.0
                last_sample_eq = cash
                had_sample = True
                if j == next_de:
                    day_eq[day_k] = last_eq
                    day_k += 1
                    next_de = day_end[day_k] if day_k < nd else n
                if j == g:
                    i = j
                else:
                    i = j + 1
                break

            # j == sig_bar < barr_bar: mark close, then exit at next open
            cj = close_a[j]
            if pos > 0:
                if cj >= peak_px:
                    peak_eq = cash + contracts * (cj - entry) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = np.inf
                else:
                    if cj < trough_px:
                        trough_px = cj
                        dd = (cash + contracts * (cj - entry) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + contracts * (cj - entry) - entry_fee
                    had_sample = True
            else:
                if cj <= peak_px:
                    peak_eq = cash + contracts * (entry - cj) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = -np.inf
                else:
                    if cj > trough_px:
                        trough_px = cj
                        dd = (cash + contracts * (entry - cj) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + contracts * (entry - cj) - entry_fee
                    had_sample = True
            if j == next_de:
                if pos > 0:
                    last_eq = cash + contracts * (cj - entry) - entry_fee
                else:
                    last_eq = cash + contracts * (entry - cj) - entry_fee
                day_eq[day_k] = last_eq
                day_k += 1
                next_de = day_end[day_k] if day_k < nd else n
            exit_pending = True
            j += 1
            if j >= n:
                cj2 = close_a[n - 1]
                if pos > 0:
                    gross = (cj2 - entry) * contracts
                else:
                    gross = (entry - cj2) * contracts
                p = gross - cj2 * contracts * fee_frac
                pnls[nt] = p
                nt += 1
                cash += p
                pos = 0
                finished = True
                break

    while day_k < nd:
        day_eq[day_k] = last_eq
        day_k += 1

    if had_sample and peak_bar >= 0 and last_sample_eq < peak_eq:
        dur_end = n - peak_bar
        if dur_end > max_dur:
            max_dur = dur_end
    return day_eq, pnls[:nt], nt, max_dd_pct, max_dur


@njit(cache=True, nogil=True)
def run_threshold_nb(
    feature,
    thr,
    exit_long,
    exit_short,
    open_a,
    high_a,
    low_a,
    close_a,
    day_end,
    hi_max,
    lo_min,
    block_size,
    contracts,
    sl_stop,
    tp_stop,
    fee_frac,
    slip_frac,
    init_cash,
):
    """One ``feature > thr / feature < -thr`` config: scan + simulate, no GIL."""
    n = feature.shape[0]
    lo_buf = np.empty(n, dtype=np.int64)
    so_buf = np.empty(n, dtype=np.int64)
    nl, ns = _scan_sym_nb(feature, thr, lo_buf, so_buf)
    e_long = lo_buf[:nl]
    e_short = so_buf[:ns]
    return simulate_fast_nb(
        open_a, high_a, low_a, close_a,
        e_long, e_short, exit_long, exit_short, day_end,
        hi_max, lo_min, block_size,
        contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
    )


def _prep_data(open_, high, low, close, day_end, blocks):
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    if n == 0:
        raise ValueError("empty price arrays")
    if o.shape[0] != n or h.shape[0] != n or l.shape[0] != n:
        raise ValueError("price arrays must have the same length")
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    if de.shape[0] and (de.min() < 0 or de.max() >= n):
        raise ValueError("day_end indices out of range")
    if blocks is None:
        hi_max, lo_min, bs = prepare_blocks(h, l, BLOCK_SIZE)
    else:
        if len(blocks) == 2:
            hi_max, lo_min = blocks
            bs = BLOCK_SIZE
        else:
            hi_max, lo_min, bs = blocks
        hi_max = np.ascontiguousarray(np.asarray(hi_max, dtype=np.float64))
        lo_min = np.ascontiguousarray(np.asarray(lo_min, dtype=np.float64))
        bs = int(bs)
    return o, h, l, c, de, hi_max, lo_min, bs


def simulate_fast(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    long_bars: np.ndarray | None = None,
    short_bars: np.ndarray | None = None,
    long_entry: np.ndarray | None = None,
    long_exit: np.ndarray | None = None,
    short_entry: np.ndarray | None = None,
    short_exit: np.ndarray | None = None,
    exit_long_bars: np.ndarray | None = None,
    exit_short_bars: np.ndarray | None = None,
    day_end: np.ndarray,
    blocks: tuple | None = None,
    contracts: float = 1.0,
    sl_stop: float | None = None,
    tp_stop: float | None = None,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict:
    """Fast single simulation; signals either as sparse bar lists or bool arrays."""
    o, h, l, c, de, hi_max, lo_min, bs = _prep_data(open_, high, low, close, day_end, blocks)
    if long_bars is None or short_bars is None:
        if long_entry is None or short_entry is None:
            raise ValueError("provide (long_bars, short_bars) or (long_entry, short_entry)")
        n = c.shape[0]
        le = np.ascontiguousarray(np.asarray(long_entry, dtype=np.bool_).reshape(-1)) if long_entry is not None else np.zeros(n, dtype=np.bool_)
        se = np.ascontiguousarray(np.asarray(short_entry, dtype=np.bool_).reshape(-1)) if short_entry is not None else np.zeros(n, dtype=np.bool_)
        # build entry lists without touching exit arrays
        e_long = np.flatnonzero(le & ~se).astype(np.int64)
        e_short = np.flatnonzero(se & ~le).astype(np.int64)
    else:
        e_long = np.ascontiguousarray(np.asarray(long_bars, dtype=np.int64))
        e_short = np.ascontiguousarray(np.asarray(short_bars, dtype=np.int64))
    if exit_long_bars is None:
        if long_exit is None:
            xl = np.empty(0, dtype=np.int64)
        else:
            xl = np.flatnonzero(np.asarray(long_exit, dtype=np.bool_).reshape(-1)).astype(np.int64)
    else:
        xl = np.ascontiguousarray(np.asarray(exit_long_bars, dtype=np.int64))
    if exit_short_bars is None:
        if short_exit is None:
            xs = np.empty(0, dtype=np.int64)
        else:
            xs = np.flatnonzero(np.asarray(short_exit, dtype=np.bool_).reshape(-1)).astype(np.int64)
    else:
        xs = np.ascontiguousarray(np.asarray(exit_short_bars, dtype=np.int64))
    day_eq, pnls, nt, mdd, mdur = simulate_fast_nb(
        o, h, l, c, e_long, e_short, xl, xs, de, hi_max, lo_min, bs,
        float(contracts), float(sl_stop or 0.0), float(tp_stop or 0.0),
        float(fees_frac), float(slip_frac), float(init_cash),
    )
    return {
        "day_eq": day_eq,
        "pnls": pnls,
        "n_trades": int(nt),
        "max_drawdown_pct": float(mdd),
        "max_drawdown_duration_bars": int(mdur),
        "long_bars": e_long,
        "short_bars": e_short,
        "exit_long_bars": xl,
        "exit_short_bars": xs,
    }


def to_bits(mask: np.ndarray) -> np.ndarray:
    """Pack a boolean mask into ``uint64`` words (bit i = mask[i], little endian)."""
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_).reshape(-1))
    n = m.shape[0]
    n_bytes = (n + 7) // 8
    n_words = (n_bytes + 7) // 8
    packed = np.packbits(m, bitorder="little")
    need = n_words * 8
    if packed.shape[0] != need:
        out = np.zeros(need, dtype=np.uint8)
        out[:n_bytes] = packed
        packed = out
    return packed.view(np.uint64)


def bits_from_indices(idx: np.ndarray, n: int) -> np.ndarray:
    """Build a bitset from a sparse index list."""
    n_words = (n + 63) // 64
    return _bits_from_indices_nb(np.ascontiguousarray(np.asarray(idx, dtype=np.int64).reshape(-1)), n_words)


def _bits_pair_one(feature: np.ndarray, thr: float, block_bars: int = 65536):
    """Build (long_bits, short_bits) for one threshold in cache-sized blocks.

    ``feature`` may be float32 or float64; comparisons are done in float64 so
    they match the numba reference thresholds bit-for-bit.
    """
    n = feature.shape[0]
    n_words = (n + 63) // 64
    out_l = np.zeros(n_words * 8, dtype=np.uint8)
    out_s = np.zeros(n_words * 8, dtype=np.uint8)
    bb = block_bars
    if feature.dtype == np.float32:
        # round the threshold to the feature's dtype so comparisons are exactly
        # reproducible with the numba reference against the same rounded value
        thr = float(np.float32(thr))
    neg = -thr
    for b0 in range(0, n, bb):
        b1 = min(n, b0 + bb)
        fb = feature[b0:b1]
        gt = fb > thr
        lt = fb < neg
        if thr < 0.0:
            lo = gt & ~lt
            sh = lt & ~gt
        else:
            lo = gt
            sh = lt
        pl = np.packbits(lo, bitorder="little")
        ps = np.packbits(sh, bitorder="little")
        byte0 = b0 // 8
        out_l[byte0:byte0 + pl.shape[0]] = pl
        out_s[byte0:byte0 + ps.shape[0]] = ps
    return out_l.view(np.uint64).copy(), out_s.view(np.uint64).copy()


def bitsets_symmetric(feature: np.ndarray, thresholds, block_bars: int = 16384):
    """Batched bitsets for ``f > thr`` (long) and ``f < -thr`` (short).

    Thresholds are compared in chunks with threshold-major broadcasting over
    cache-sized bar blocks (feature block read once from RAM per chunk), then
    packed to bitsets. For float32 features the thresholds are rounded to
    float32 so the comparison is exactly reproducible (same value in the numba
    reference). Returns ``(long_bits, short_bits)`` each ``(m, n_words)`` uint64.
    """
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    n = f.shape[0]
    thrs_raw = [float(t) for t in thresholds]
    m = len(thrs_raw)
    n_words = (n + 63) // 64
    out_l = np.zeros((m, n_words * 8), dtype=np.uint8)
    out_s = np.zeros((m, n_words * 8), dtype=np.uint8)
    if m == 0 or n == 0:
        return (out_l.view(np.uint64).copy(), out_s.view(np.uint64).copy())
    if f.dtype == np.float32:
        thrs = np.asarray([float(np.float32(t)) for t in thrs_raw], dtype=np.float32)
        feature64 = None
    else:
        thrs = np.asarray(thrs_raw, dtype=np.float64)
        feature64 = f
    neg = -thrs
    has_neg = bool(np.any(thrs < 0.0))
    bb = block_bars
    for b0 in range(0, n, bb):
        b1 = min(n, b0 + bb)
        fb = f[b0:b1]
        L = b1 - b0
        gt = thrs[:, None] < fb[None, :]          # thr < f  ==  f > thr
        lt = neg[:, None] > fb[None, :]           # f < -thr
        if has_neg:
            lo = gt & ~lt
            sh = lt & ~gt
        else:
            lo = gt
            sh = lt
        pl = np.packbits(lo, axis=1, bitorder="little")
        ps = np.packbits(sh, axis=1, bitorder="little")
        nb = pl.shape[1]
        if nb % 8:
            pad = 8 - (nb % 8)
            pl = np.pad(pl, ((0, 0), (0, pad)))
            ps = np.pad(ps, ((0, 0), (0, pad)))
            nb = pl.shape[1]
        byte0 = b0 // 8
        out_l[:, byte0:byte0 + nb] = pl
        out_s[:, byte0:byte0 + nb] = ps
    return (np.ascontiguousarray(out_l).view(np.uint64).copy(),
            np.ascontiguousarray(out_s).view(np.uint64).copy())


def _threshold_buckets(feature: np.ndarray, thrs_sorted):
    """Exact rank buckets: count of thresholds strictly below each bar value.

    ``bucket_L[i] = #{t in thrs_sorted : t < f[i]}``; ``bucket_S`` is the same
    for ``-f`` (so ``f < -t`` becomes ``bucket_S > pos_last(t)``). Computed
    with ``np.searchsorted``, exact for all values including ties.
    """
    n = feature.shape[0]
    m = thrs_sorted.shape[0]
    dtype = np.uint16 if m <= 65535 else np.uint32
    if feature.dtype == np.float32:
        a = thrs_sorted.astype(np.float32)
        negf = -feature
    else:
        a = thrs_sorted.astype(np.float64)
        negf = -feature
    bl = np.searchsorted(a, feature, side="left").astype(dtype)
    bs = np.searchsorted(a, negf, side="left").astype(dtype)
    return bl, bs


def _bucket_bitsets_chunk(bl: np.ndarray, bs: np.ndarray, pos_arr: np.ndarray, thrs_chunk, block_bars: int = 16384):
    """Bitsets for a chunk of thresholds from precomputed bucket arrays.

    ``pos_arr[k]`` is the index of the last sorted threshold equal to
    ``thrs_chunk[k]``; ``f > t`` iff ``bucket_L > pos_arr[k]``.
    """
    m = pos_arr.shape[0]
    n = bl.shape[0]
    n_words = (n + 63) // 64
    out_l = np.zeros((m, n_words * 8), dtype=np.uint8)
    out_s = np.zeros((m, n_words * 8), dtype=np.uint8)
    pdtype = bl.dtype
    pos = pos_arr.astype(pdtype)
    has_neg = bool(np.any(np.asarray(thrs_chunk) < 0.0))
    bb = block_bars
    for b0 in range(0, n, bb):
        b1 = min(n, b0 + bb)
        gt = bl[b0:b1][None, :] > pos[:, None]
        lt = bs[b0:b1][None, :] > pos[:, None]
        if has_neg:
            lo = gt & ~lt
            sh = lt & ~gt
        else:
            lo = gt
            sh = lt
        pl = np.packbits(lo, axis=1, bitorder="little")
        ps = np.packbits(sh, axis=1, bitorder="little")
        nb = pl.shape[1]
        if nb % 8:
            pad = 8 - (nb % 8)
            pl = np.pad(pl, ((0, 0), (0, pad)))
            ps = np.pad(ps, ((0, 0), (0, pad)))
            nb = pl.shape[1]
        byte0 = b0 // 8
        out_l[:, byte0:byte0 + nb] = pl
        out_s[:, byte0:byte0 + nb] = ps
    return (np.ascontiguousarray(out_l).view(np.uint64).copy(),
            np.ascontiguousarray(out_s).view(np.uint64).copy())


def sweep_thresholds(
    feature: np.ndarray,
    thresholds: Sequence[float],
    *,
    exit_long_bars: np.ndarray,
    exit_short_bars: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple | None = None,
    contracts: float = 1.0,
    sl_stop: float | Sequence[float] | None = None,
    tp_stop: float | Sequence[float] | None = None,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    workers: int | None = None,
    chunk_size: int = 16,
    on_result=None,
) -> list[dict]:
    """Parallel ``feature > thr / feature < -thr`` sweep over ``thresholds``.

    Thresholds are grouped into chunks; each worker builds the chunk's signal
    bitsets with vectorised, threshold-major numpy comparisons + ``packbits``
    (feature blocks stay cache-resident and are read once per chunk) and runs
    the bitset kernel for every threshold in the chunk. Results keep input
    threshold order.
    """
    from . import _rust

    if _rust.backend() == "rust":
        res = _rust.sweep_thresholds(
            feature, thresholds, exit_long_bars=exit_long_bars,
            exit_short_bars=exit_short_bars, open_=open_, high=high, low=low,
            close=close, day_end=day_end, blocks=blocks, contracts=contracts,
            sl_stop=sl_stop, tp_stop=tp_stop, fees_frac=fees_frac,
            slip_frac=slip_frac, init_cash=init_cash, workers=workers,
            chunk_size=chunk_size,
        )
        if on_result is not None:
            for r in res:
                on_result(r)
        return res
    feat = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    o, h, l, c, de, hi_max, lo_min, bs = _prep_data(open_, high, low, close, day_end, blocks)
    n = c.shape[0]
    if feat.shape[0] != n:
        raise ValueError("feature and price arrays must have the same length")
    xl_bits = bits_from_indices(exit_long_bars, n)
    xs_bits = bits_from_indices(exit_short_bars, n)
    thrs = [float(x) for x in thresholds]
    m = len(thrs)
    if isinstance(sl_stop, (list, tuple, np.ndarray)):
        sls = [float(x or 0.0) for x in sl_stop]
    else:
        sls = [float(sl_stop or 0.0)] * m
    if isinstance(tp_stop, (list, tuple, np.ndarray)):
        tps = [float(x or 0.0) for x in tp_stop]
    else:
        tps = [float(tp_stop or 0.0)] * m
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    workers = max(1, min(int(workers), m)) if m else 1
    chunk = max(1, int(chunk_size))
    if feat.dtype == np.float32:
        thrs_eff = [float(np.float32(t)) for t in thrs]
    else:
        thrs_eff = list(thrs)

    results: list[dict | None] = [None] * m

    # A3: for grids with several thresholds precompute exact rank buckets once
    # (searchsorted) so each threshold's bitsets come from fast integer compares.
    use_buckets = m >= 4
    bucket_L = bucket_S = sorted_thrs = None
    if use_buckets:
        sorted_thrs = np.sort(np.asarray(thrs_eff, dtype=np.float32 if feat.dtype == np.float32 else np.float64))
        bucket_L, bucket_S = _threshold_buckets(feat, sorted_thrs)

    def _do_chunk(c0: int, c1: int):
        if use_buckets:
            chunk_thrs = thrs_eff[c0:c1]
            arr = np.asarray(chunk_thrs, dtype=sorted_thrs.dtype)
            pos = np.searchsorted(sorted_thrs, arr, side="right") - 1
            lbits, sbits = _bucket_bitsets_chunk(bucket_L, bucket_S, pos, chunk_thrs)
        else:
            lbits, sbits = bitsets_symmetric(feat, thrs_eff[c0:c1])
        out = []
        for kk in range(c1 - c0):
            k = c0 + kk
            day_eq, pnls, nt, mdd, mdur = simulate_fast_bits_nb(
                o, h, l, c, lbits[kk], sbits[kk], xl_bits, xs_bits, de,
                hi_max, lo_min, bs, float(contracts), sls[k], tps[k],
                float(fees_frac), float(slip_frac), float(init_cash),
            )
            out.append({
                "threshold": thrs[k],
                "day_eq": day_eq,
                "pnls": pnls,
                "n_trades": int(nt),
                "max_drawdown_pct": float(mdd),
                "max_drawdown_duration_bars": int(mdur),
            })
        return out

    chunks = [(c0, min(m, c0 + chunk)) for c0 in range(0, m, chunk)]
    if workers == 1 or len(chunks) <= 1:
        for c0, c1 in chunks:
            res = _do_chunk(c0, c1)
            for kk, r in enumerate(res):
                results[c0 + kk] = r
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            futs = [(c0, ex.submit(_do_chunk, c0, c1)) for c0, c1 in chunks]
        for c0, fut in futs:
            res = fut.result()
            for kk, r in enumerate(res):
                results[c0 + kk] = r
    if on_result is not None:
        for r in results:
            on_result(r)
    return results
