"""Optional native Rust backend (ctypes C ABI, no pyo3 dependency).

Build with ``bash rust/build.sh``. The backend is selected automatically when
the shared library is found (env ``KOLIBRIBT_BACKEND=rust|numba|auto``).
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "available",
    "backend",
    "set_backend",
    "load_library",
    "scan_symmetric",
    "simulate_fast_bits",
    "run_threshold",
    "sweep_thresholds",
]

_LIB: ctypes.CDLL | None = None
_LOAD_TRIED = False
_BACKEND = os.environ.get("KOLIBRIBT_BACKEND", "auto").strip().lower() or "auto"
_THREAD_BUFS = threading.local()


def _lib_candidates() -> list[Path]:
    env = os.environ.get("KOLIBRIBT_RUST_LIB")
    names = (
        ["kolibribt_core.dll", "kolibribt_core.dylib", "libkolibribt_core.dylib"]
        if sys.platform == "win32"
        else (["libkolibribt_core.dylib"] if sys.platform == "darwin" else ["libkolibribt_core.so"])
    )
    out: list[Path] = []
    if env:
        out.append(Path(env))
    pkg = Path(__file__).resolve().parent
    repo = pkg.parent
    for n in names:
        out.append(pkg / "_native" / n)
        out.append(pkg / "_lib" / n)
        out.append(repo / "rust" / "target" / "release" / n)
        out.append(repo / "rust" / "target" / "debug" / n)
    return out


def load_library() -> ctypes.CDLL | None:
    global _LIB, _LOAD_TRIED
    if _LIB is not None or _LOAD_TRIED:
        return _LIB
    _LOAD_TRIED = True
    for p in _lib_candidates():
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
                _configure(lib)
                _LIB = lib
                return lib
            except OSError:
                continue
    return None


def _configure(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    f64 = ctypes.c_double
    i64 = ctypes.c_int64
    scan_args = [vp, sz, f64, vp, vp, sz]
    lib.kbt_scan_sym_f64.argtypes = scan_args
    lib.kbt_scan_sym_f64.restype = None
    lib.kbt_scan_sym_f32.argtypes = scan_args
    lib.kbt_scan_sym_f32.restype = None
    sim_args = [
        vp, vp, vp, vp, sz,          # prices + n
        vp, vp, vp, vp, sz,          # bitsets + n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, f64, f64, f64, f64, f64,  # contracts..init_cash
        vp, vp, sz, vp, vp, vp,      # day_eq, pnls, cap, nt, dd, dur
    ]
    lib.kbt_simulate_fast_bits.argtypes = sim_args
    lib.kbt_simulate_fast_bits.restype = None
    run_args = [
        vp, f64,                     # feature, thr
        vp, vp, vp, vp, sz,          # prices + n
        vp, vp, sz,                  # xl_bits, xs_bits, n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, f64, f64, f64, f64, f64,
        vp, vp, sz, vp, vp, vp,
    ]
    lib.kbt_run_threshold_f64.argtypes = run_args
    lib.kbt_run_threshold_f64.restype = None
    lib.kbt_run_threshold_f32.argtypes = run_args
    lib.kbt_run_threshold_f32.restype = None
    sweep_args = [
        vp, vp, sz,                  # feature, thresholds, m
        vp, vp, vp, vp, sz,          # open, high, low, close, n
        vp, vp, sz,                  # xl_bits, xs_bits, n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, vp, vp, f64, f64, f64, sz,  # contracts, sls, tps, fee, slip, init, workers
    ]
    lib.kbt_sweep_create_f32.argtypes = sweep_args
    lib.kbt_sweep_create_f32.restype = vp
    lib.kbt_sweep_create_f64.argtypes = sweep_args
    lib.kbt_sweep_create_f64.restype = vp
    lib.kbt_sweep_len.argtypes = [vp]
    lib.kbt_sweep_len.restype = sz
    lib.kbt_sweep_meta.argtypes = [vp, sz, vp, vp, vp]
    lib.kbt_sweep_meta.restype = None
    lib.kbt_sweep_copy_day_eq.argtypes = [vp, sz, vp]
    lib.kbt_sweep_copy_day_eq.restype = None
    lib.kbt_sweep_copy_pnls.argtypes = [vp, sz, vp, sz]
    lib.kbt_sweep_copy_pnls.restype = sz
    lib.kbt_sweep_free.argtypes = [vp]
    lib.kbt_sweep_free.restype = None
    if hasattr(lib, "kbt_simulate_advanced"):
        adv_args = [
            vp, vp, vp, vp, sz,           # prices + n
            vp, vp, vp, vp, sz,           # bitsets + n_words
            vp, sz,                       # day_end, nd
            f64, f64, f64, f64, f64, f64,  # contracts..init_cash
            f64, f64, i64,                # trail, be, max_bars
            ctypes.c_int32, f64,          # sizing_mode, size_value
            ctypes.c_int32, f64, i64,     # order_type, offset, ttl
            f64, f64,                     # partial, tp2
            ctypes.c_int32, sz,           # record, max_trades
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,  # outputs
        ]
        lib.kbt_simulate_advanced.argtypes = adv_args
        lib.kbt_simulate_advanced.restype = None


def available() -> bool:
    return load_library() is not None


def backend() -> str:
    if _BACKEND == "numba":
        return "numba"
    if _BACKEND in ("rust", "auto") and available():
        return "rust"
    if _BACKEND == "rust":
        raise RuntimeError(
            "Rust backend requested but library not found; build with `bash rust/build.sh`"
        )
    return "numba"


def set_backend(name: str) -> None:
    global _BACKEND
    if name not in ("auto", "rust", "numba"):
        raise ValueError("backend must be 'auto', 'rust' or 'numba'")
    _BACKEND = name


def _ptr(a: np.ndarray) -> int:
    return int(a.ctypes.data)


def _u64_contig(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.uint64)


def scan_symmetric(feature: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Rust single-pass symmetric scan -> (long_bits, short_bits) uint64 words."""
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    n = f.shape[0]
    n_words = (n + 63) // 64
    out_l = np.zeros(n_words, dtype=np.uint64)
    out_s = np.zeros(n_words, dtype=np.uint64)
    if f.dtype == np.float32:
        lib.kbt_scan_sym_f32(f.ctypes.data, n, float(threshold), out_l.ctypes.data, out_s.ctypes.data, n_words)
    else:
        f64 = np.ascontiguousarray(f, dtype=np.float64)
        lib.kbt_scan_sym_f64(f64.ctypes.data, n, float(threshold), out_l.ctypes.data, out_s.ctypes.data, n_words)
    return out_l, out_s


def _cnt_bits(bits: np.ndarray) -> int:
    raw = np.ascontiguousarray(bits).view(np.uint8)
    return int(np.unpackbits(raw).sum())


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
    blocks: tuple,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict[str, Any]:
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    lb = _u64_contig(long_bits)
    sb = _u64_contig(short_bits)
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    n_words = lb.shape[0]
    hi_max, lo_min, bs = blocks
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    nd = de.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    cap = max(2, _cnt_bits(lb) + _cnt_bits(sb) + 2)
    pnls = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_fast_bits(
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        lb.ctypes.data, sb.ctypes.data, xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        day_eq.ctypes.data, pnls.ctypes.data, cap,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq,
        "pnls": pnls[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def _thread_buffers(nd: int, cap: int) -> tuple[np.ndarray, np.ndarray]:
    bufs = getattr(_THREAD_BUFS, "bufs", None)
    if bufs is None or bufs[0].shape[0] != nd or bufs[1].shape[0] < cap:
        bufs = (np.empty(nd, dtype=np.float64), np.empty(cap, dtype=np.float64))
        _THREAD_BUFS.bufs = bufs
    return bufs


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
    blocks: tuple,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict[str, Any]:
    """Scan ``feature`` symmetrically + simulate one threshold in Rust."""
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    n_words = (n + 63) // 64
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    hi_max, lo_min, bs = blocks
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    cap = n + 4
    day_eq, pnls_buf = _thread_buffers(nd, cap)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    run = lib.kbt_run_threshold_f32 if f.dtype == np.float32 else lib.kbt_run_threshold_f64
    run(
        f.ctypes.data, float(thr),
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        day_eq.ctypes.data, pnls_buf.ctypes.data, cap,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq.copy(),
        "pnls": pnls_buf[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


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
) -> list[dict[str, Any]]:
    """Rust batch sweep: scan + simulate in a Rust thread pool (one FFI call)."""
    from ._fast import _prep_data, bits_from_indices

    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    feat = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    o, h, l, c, de, hi_max, lo_min, bs = _prep_data(open_, high, low, close, day_end, blocks)
    n = c.shape[0]
    if feat.shape[0] != n:
        raise ValueError("feature and price arrays must have the same length")
    nd = de.shape[0]
    n_words = (n + 63) // 64
    xl_bits = bits_from_indices(exit_long_bars, n)
    xs_bits = bits_from_indices(exit_short_bars, n)
    thrs = np.ascontiguousarray(np.asarray(thresholds, dtype=np.float64))
    m = thrs.shape[0]
    if isinstance(sl_stop, (list, tuple, np.ndarray)):
        sls = np.ascontiguousarray(np.asarray(sl_stop, dtype=np.float64))
    else:
        sls = np.full(m, float(sl_stop or 0.0), dtype=np.float64)
    if isinstance(tp_stop, (list, tuple, np.ndarray)):
        tps = np.ascontiguousarray(np.asarray(tp_stop, dtype=np.float64))
    else:
        tps = np.full(m, float(tp_stop or 0.0), dtype=np.float64)
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    workers = max(1, min(int(workers), m)) if m else 1
    if m == 0:
        return []
    create = lib.kbt_sweep_create_f32 if feat.dtype == np.float32 else lib.kbt_sweep_create_f64
    handle = create(
        feat.ctypes.data, thrs.ctypes.data, m,
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        xl_bits.ctypes.data, xs_bits.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), sls.ctypes.data, tps.ctypes.data,
        float(fees_frac), float(slip_frac), float(init_cash), int(workers),
    )
    results: list[dict[str, Any]] = []
    try:
        nt = ctypes.c_int64(0)
        dd = ctypes.c_double(0.0)
        dur = ctypes.c_int64(0)
        for k in range(m):
            lib.kbt_sweep_meta(handle, k, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            ntr = int(nt.value)
            deq = np.empty(nd, dtype=np.float64)
            pn = np.empty(max(1, ntr), dtype=np.float64)
            lib.kbt_sweep_copy_day_eq(handle, k, deq.ctypes.data)
            if ntr:
                lib.kbt_sweep_copy_pnls(handle, k, pn.ctypes.data, ntr)
            results.append({
                "threshold": float(thrs[k]),
                "day_eq": deq,
                "pnls": pn,
                "n_trades": ntr,
                "max_drawdown_pct": float(dd.value),
                "max_drawdown_duration_bars": int(dur.value),
            })
    finally:
        lib.kbt_sweep_free(handle)
    return results


def simulate_advanced(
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
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    trail_frac: float = 0.0,
    be_trigger_frac: float = 0.0,
    max_bars: int = 0,
    sizing_mode: str = "fixed",
    size_value: float | None = None,
    entry_order_type: str = "market",
    entry_offset_frac: float = 0.0,
    entry_ttl_bars: int = 1,
    partial_frac: float = 0.0,
    tp2_frac: float = 0.0,
    record_trades: bool = True,
) -> dict[str, Any]:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_simulate_advanced"):
        raise RuntimeError("Rust library without advanced kernel")
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    lb = _u64_contig(long_bits)
    sb = _u64_contig(short_bits)
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    n_words = lb.shape[0]
    mode_map = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}
    order_map = {"market": 0, "limit": 1, "stop": 2}
    if sizing_mode not in mode_map:
        raise ValueError(f"unknown sizing_mode {sizing_mode!r}")
    if entry_order_type not in order_map:
        raise ValueError(f"unknown entry_order_type {entry_order_type!r}")
    if size_value is None:
        size_value = float(contracts)
    entries = _cnt_bits(lb) + _cnt_bits(sb)
    max_trades = max(2, entries * (2 if partial_frac > 0.0 else 1) + 2)
    day_eq = np.empty(nd, dtype=np.float64)
    pnls = np.empty(max_trades, dtype=np.float64)
    tr_entry = np.empty(max_trades, dtype=np.int64)
    tr_exit = np.empty(max_trades, dtype=np.int64)
    tr_epx = np.empty(max_trades, dtype=np.float64)
    tr_xpx = np.empty(max_trades, dtype=np.float64)
    tr_side = np.empty(max_trades, dtype=np.int32)
    tr_reason = np.empty(max_trades, dtype=np.int32)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_advanced(
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        lb.ctypes.data, sb.ctypes.data, xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        float(trail_frac), float(be_trigger_frac), int(max_bars),
        int(mode_map[sizing_mode]), float(size_value),
        int(order_map[entry_order_type]), float(entry_offset_frac), int(entry_ttl_bars),
        float(partial_frac), float(tp2_frac),
        1 if record_trades else 0, int(max_trades),
        day_eq.ctypes.data, pnls.ctypes.data, tr_entry.ctypes.data, tr_exit.ctypes.data,
        tr_epx.ctypes.data, tr_xpx.ctypes.data, tr_side.ctypes.data, tr_reason.ctypes.data,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    if record_trades:
        return {
            "day_eq": day_eq,
            "pnls": pnls[:k].copy(),
            "entry_idx": tr_entry[:k].copy(),
            "exit_idx": tr_exit[:k].copy(),
            "entry_price": tr_epx[:k].copy(),
            "exit_price": tr_xpx[:k].copy(),
            "side": tr_side[:k].astype(np.int8),
            "reason": tr_reason[:k].astype(np.int8),
            "n_trades": k,
            "max_drawdown_pct": float(dd.value),
            "max_drawdown_duration_bars": int(dur.value),
        }
    return {
        "day_eq": day_eq,
        "pnls": pnls[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }
