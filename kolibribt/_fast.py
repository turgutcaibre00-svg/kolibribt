"""KolibriBT fast path backed by the native Rust core.

All kernels are Rust (``kolibribt/_native``); no legacy JIT dependency.
The helper functions for sparse signal indices, bitsets and block summaries
stay in NumPy so the Python API is self-contained and easy to inspect.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _rust

__all__ = [
    "scan_gt",
    "scan_lt",
    "scan_symmetric",
    "prepare_blocks",
    "prepare_signals_fast",
    "simulate_fast",
    "simulate_fast_bits",
    "run_threshold",
    "sweep_thresholds",
    "to_bits",
    "bits_from_indices",
    "bitsets_symmetric",
]

BLOCK_SIZE = 128


def _as_1d(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a).reshape(-1))


def _scan_values(a: np.ndarray, thr: float) -> np.ndarray:
    if a.dtype == np.float32:
        thr_eff = np.float32(thr)
    else:
        thr_eff = float(thr)
    return np.flatnonzero(a > thr_eff).astype(np.int64)


def scan_gt(a: np.ndarray, thr: float) -> np.ndarray:
    """Sorted int64 indices where ``a > thr``."""
    return _scan_values(_as_1d(a), float(thr))


def scan_lt(a: np.ndarray, thr: float) -> np.ndarray:
    """Sorted int64 indices where ``a < thr``."""
    a = _as_1d(a)
    if a.dtype == np.float32:
        thr_eff = np.float32(thr)
    else:
        thr_eff = float(thr)
    return np.flatnonzero(a < thr_eff).astype(np.int64)


def scan_symmetric(a: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """``(indices of a > thr, indices of a < -thr)``; entries matching both are skipped."""
    a = _as_1d(a)
    if a.dtype == np.float32:
        thr_eff = np.float32(thr)
        neg = np.float32(-thr)
    else:
        thr_eff = float(thr)
        neg = -float(thr)
    gt = a > thr_eff
    lt = a < neg
    lo = np.flatnonzero(gt & ~lt).astype(np.int64)
    so = np.flatnonzero(lt & ~gt).astype(np.int64)
    return lo, so


def prepare_signals_fast(le, lx, se, sx) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised version of :func:`kolibribt.prepare_signals`."""
    le = np.ascontiguousarray(np.asarray(le, dtype=np.bool_).reshape(-1))
    lx = np.ascontiguousarray(np.asarray(lx, dtype=np.bool_).reshape(-1))
    se = np.ascontiguousarray(np.asarray(se, dtype=np.bool_).reshape(-1))
    sx = np.ascontiguousarray(np.asarray(sx, dtype=np.bool_).reshape(-1))
    n = le.shape[0]
    if lx.shape[0] != n or se.shape[0] != n or sx.shape[0] != n:
        raise ValueError("all signal arrays must have the same length")
    return (
        np.flatnonzero(le & ~se).astype(np.int64),
        np.flatnonzero(se & ~le).astype(np.int64),
        np.flatnonzero(lx).astype(np.int64),
        np.flatnonzero(sx).astype(np.int64),
    )


def prepare_blocks(high, low, block_size: int = BLOCK_SIZE) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-block ``(high_max, low_min, block_size)`` summaries."""
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    if h.shape[0] != l.shape[0]:
        raise ValueError("high and low must have the same length")
    bs = int(block_size)
    if bs < 1:
        raise ValueError("block_size must be >= 1")
    n = h.shape[0]
    nb = (n + bs - 1) // bs if n else 0
    hi = np.empty(nb, dtype=np.float64)
    lo = np.empty(nb, dtype=np.float64)
    for b in range(nb):
        s = b * bs
        e = min(n, s + bs)
        hi[b] = h[s:e].max()
        lo[b] = l[s:e].min()
    return hi, lo, bs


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
    arr = np.asarray(idx, dtype=np.int64).reshape(-1)
    mask = np.zeros(int(n), dtype=np.bool_)
    valid = arr[(arr >= 0) & (arr < int(n))]
    mask[valid] = True
    return to_bits(mask)


def simulate_fast_bits(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    long_bits: np.ndarray,
    short_bits: np.ndarray,
    exit_long_bits: np.ndarray,
    exit_short_bits: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple | None = None,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict:
    """Run the native bitset bar kernel."""
    o, h, l, c, de, hi_max, lo_min, bs = _prep_data(open_, high, low, close, day_end, blocks)
    return _rust.simulate_fast_bits(
        open_=o, high=h, low=l, close=c,
        long_bits=long_bits, short_bits=short_bits,
        exit_long_bits=exit_long_bits, exit_short_bits=exit_short_bits,
        day_end=de, blocks=(hi_max, lo_min, bs),
        contracts=float(contracts), sl_stop=float(sl_stop or 0.0),
        tp_stop=float(tp_stop or 0.0), fees_frac=float(fees_frac),
        slip_frac=float(slip_frac), init_cash=float(init_cash),
    )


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
    n = c.shape[0]
    if long_bars is None or short_bars is None:
        if long_entry is None or short_entry is None:
            raise ValueError("provide (long_bars, short_bars) or (long_entry, short_entry)")
        le = np.ascontiguousarray(np.asarray(long_entry, dtype=np.bool_).reshape(-1)) if long_entry is not None else np.zeros(n, dtype=np.bool_)
        se = np.ascontiguousarray(np.asarray(short_entry, dtype=np.bool_).reshape(-1)) if short_entry is not None else np.zeros(n, dtype=np.bool_)
        e_long = np.flatnonzero(le & ~se).astype(np.int64)
        e_short = np.flatnonzero(se & ~le).astype(np.int64)
    else:
        e_long = np.ascontiguousarray(np.asarray(long_bars, dtype=np.int64))
        e_short = np.ascontiguousarray(np.asarray(short_bars, dtype=np.int64))
    if exit_long_bars is None:
        xl = np.empty(0, dtype=np.int64) if long_exit is None else np.flatnonzero(np.asarray(long_exit, dtype=np.bool_).reshape(-1)).astype(np.int64)
    else:
        xl = np.ascontiguousarray(np.asarray(exit_long_bars, dtype=np.int64))
    if exit_short_bars is None:
        xs = np.empty(0, dtype=np.int64) if short_exit is None else np.flatnonzero(np.asarray(short_exit, dtype=np.bool_).reshape(-1)).astype(np.int64)
    else:
        xs = np.ascontiguousarray(np.asarray(exit_short_bars, dtype=np.int64))
    out = simulate_fast_bits(
        open_=o, high=h, low=l, close=c,
        long_bits=bits_from_indices(e_long, n), short_bits=bits_from_indices(e_short, n),
        exit_long_bits=bits_from_indices(xl, n), exit_short_bits=bits_from_indices(xs, n),
        day_end=de, blocks=(hi_max, lo_min, bs),
        contracts=float(contracts), sl_stop=float(sl_stop or 0.0),
        tp_stop=float(tp_stop or 0.0), fees_frac=float(fees_frac),
        slip_frac=float(slip_frac), init_cash=float(init_cash),
    )
    out["long_bars"] = e_long
    out["short_bars"] = e_short
    out["exit_long_bars"] = xl
    out["exit_short_bars"] = xs
    return out


def run_threshold(
    feature: np.ndarray,
    thr: float,
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    exit_long_bits: np.ndarray,
    exit_short_bits: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple | None = None,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict:
    """Scan ``feature`` symmetrically and simulate one threshold in Rust."""
    if blocks is None:
        blocks = prepare_blocks(high, low)
    return _rust.run_threshold(
        feature, float(thr), open_=open_, high=high, low=low, close=close,
        exit_long_bits=exit_long_bits, exit_short_bits=exit_short_bits,
        day_end=day_end, blocks=blocks, contracts=contracts, sl_stop=sl_stop,
        tp_stop=tp_stop, fees_frac=fees_frac, slip_frac=slip_frac,
        init_cash=init_cash,
    )


def bitsets_symmetric(feature: np.ndarray, thresholds, block_bars: int = 16384):
    """Batched bitsets for ``f > thr`` (long) and ``f < -thr`` (short)."""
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
    else:
        thrs = np.asarray(thrs_raw, dtype=np.float64)
    neg = -thrs
    has_neg = bool(np.any(thrs < 0.0))
    bb = max(1, int(block_bars))
    for b0 in range(0, n, bb):
        b1 = min(n, b0 + bb)
        fb = f[b0:b1]
        gt = thrs[:, None] < fb[None, :]
        lt = neg[:, None] > fb[None, :]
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
    """Native Rust threshold sweep preserving input order."""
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
