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
    if hasattr(lib, "kbt_microprice"):
        lib.kbt_microprice.argtypes = [vp, vp, vp, vp, sz, vp]
        lib.kbt_microprice.restype = None
        lib.kbt_obi.argtypes = [vp, vp, sz, vp]
        lib.kbt_obi.restype = None
        lib.kbt_depth_imbalance.argtypes = [vp, vp, sz, sz, vp]
        lib.kbt_depth_imbalance.restype = None
        lib.kbt_ofi.argtypes = [vp, vp, vp, vp, sz, vp]
        lib.kbt_ofi.restype = None
        lib.kbt_trade_delta.argtypes = [vp, vp, sz, vp]
        lib.kbt_trade_delta.restype = None
        lib.kbt_trade_flow_imbalance.argtypes = [vp, vp, sz, sz, vp]
        lib.kbt_trade_flow_imbalance.restype = None
        lib.kbt_spread_ticks.argtypes = [vp, vp, sz, f64, vp]
        lib.kbt_spread_ticks.restype = None
        lib.kbt_depth_vwap.argtypes = [vp, vp, sz, sz, f64, ctypes.c_int32, vp, vp]
        lib.kbt_depth_vwap.restype = None
        lib.kbt_simulate_quotes.argtypes = [
            vp, vp, vp, vp, sz, sz,
            vp, vp, vp, vp, vp, sz,
            f64, f64, f64, f64, ctypes.c_int32, ctypes.c_int32,
            f64, f64, f64,
            vp, vp, vp, vp, vp, vp, vp, vp,
            sz, vp, vp, vp,
        ]
        lib.kbt_simulate_quotes.restype = None
    if hasattr(lib, "kbt_bs_price"):
        lib.kbt_bs_price.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_bs_price.restype = None
        lib.kbt_bs_greeks.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_bs_greeks.restype = None
        lib.kbt_implied_vol.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_implied_vol.restype = None
        lib.kbt_option_simulate.argtypes = [
            sz, sz,
            vp, vp, vp, vp, vp,
            vp, vp, vp, sz,
            f64, f64, f64, ctypes.c_int32,
            vp, vp, vp, vp, vp, vp, vp, vp,
            sz, vp, vp, vp,
        ]
        lib.kbt_option_simulate.restype = None
    if hasattr(lib, "kbt_ind_shift"):
        lib.kbt_ind_shift.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_diff.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_change.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_mean.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_std.argtypes = [vp, sz, i64, i64, vp]
        lib.kbt_ind_rolling_min.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_max.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_zscore.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_ema.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_wma.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rsi.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_true_range.argtypes = [vp, vp, vp, sz, vp]
        lib.kbt_ind_atr.argtypes = [vp, vp, vp, sz, i64, vp]
        lib.kbt_ind_vwap.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_bb_upper.argtypes = [vp, sz, i64, f64, vp]
        lib.kbt_ind_bb_lower.argtypes = [vp, sz, i64, f64, vp]
        lib.kbt_ind_cross_above.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_cross_below.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_clip.argtypes = [vp, sz, f64, f64, vp]
        for _name in (
            "kbt_ind_shift", "kbt_ind_diff", "kbt_ind_change", "kbt_ind_rolling_mean",
            "kbt_ind_rolling_std", "kbt_ind_rolling_min", "kbt_ind_rolling_max",
            "kbt_ind_zscore", "kbt_ind_ema", "kbt_ind_wma", "kbt_ind_rsi",
            "kbt_ind_true_range", "kbt_ind_atr", "kbt_ind_vwap", "kbt_ind_bb_upper",
            "kbt_ind_bb_lower", "kbt_ind_cross_above", "kbt_ind_cross_below", "kbt_ind_clip",
        ):
            getattr(lib, _name).restype = None


def io_parquet_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_parquet_to_bin")


def io_table_to_json(path: str, fmt: str) -> str:
    lib = load_library()
    fn_name = {"parquet": "kbt_io_parquet_to_json", "feather": "kbt_io_feather_to_json",
               "arrow": "kbt_io_feather_to_json", "ipc": "kbt_io_feather_to_json"}.get(fmt)
    if lib is None or fn_name is None or not hasattr(lib, fn_name):
        raise RuntimeError(f"Rust {fmt} IO unavailable")
    fn = getattr(lib, fn_name)
    if not getattr(lib, "_kbt_io_pq_cfg", False):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib._kbt_io_pq_cfg = True
    pb = str(path).encode("utf-8")
    need = ctypes.c_size_t(0)
    rc = fn(pb, 0, 0, ctypes.byref(need))
    if rc not in (0, 2):
        raise ValueError(f"Rust {fmt} parse failed (code {rc})")
    buf = ctypes.create_string_buffer(int(need.value))
    rc = fn(pb, buf, int(need.value), ctypes.byref(need))
    if rc != 0:
        raise ValueError(f"Rust {fmt} parse failed (code {rc})")
    return buf.raw[: int(need.value)].decode("utf-8")


def wf_splits(n_days, train_days, test_days, anchored):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_walk_forward_splits"):
        return None
    if not getattr(lib, "_kbt_wf_cfg", False):
        vp, sz, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64
        lib.kbt_walk_forward_splits.argtypes = [i64, i64, i64, ctypes.c_int32, vp, vp, vp, vp, sz]
        lib.kbt_walk_forward_splits.restype = i64
        lib._kbt_wf_cfg = True
    cap = max(1, int(n_days))
    ts = np.empty(cap, dtype=np.int64); tl = np.empty(cap, dtype=np.int64)
    xs = np.empty(cap, dtype=np.int64); xl = np.empty(cap, dtype=np.int64)
    n = int(lib.kbt_walk_forward_splits(int(n_days), int(train_days), int(test_days), int(bool(anchored)),
        ts.ctypes.data, tl.ctypes.data, xs.ctypes.data, xl.ctypes.data, cap))
    if n < 0:
        raise ValueError("train_days and test_days must be >= 1")
    return [(int(ts[i]), int(ts[i] + tl[i]), int(xs[i]), int(xs[i] + xl[i])) for i in range(n)]


def strategy_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_strategy_run")


def _configure_strategy(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_strategy_run"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_strategy_run.argtypes = (
        [vp, sz] * 4 + [sz, sz, vp, vp, sz, vp, vp, vp, sz]
        + [f64] * 6 + [f64, f64, i64] + [ctypes.c_int32, f64, ctypes.c_int32, f64, i64]
        + [f64, f64, ctypes.c_int32] + [vp] * 8 + [vp, vp, vp, vp, vp, sz]
    )
    lib.kbt_strategy_run.restype = ctypes.c_int
    lib.kbt_free_f64.argtypes = [vp, sz]; lib.kbt_free_f64.restype = None
    lib.kbt_free_i64.argtypes = [vp, sz]; lib.kbt_free_i64.restype = None
    lib.kbt_free_i32.argtypes = [vp, sz]; lib.kbt_free_i32.restype = None


def _take_f64(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.float64)
    arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_double)), shape=(n,)).copy()
    return arr


def _take_i64(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.int64)
    return np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_int64)), shape=(n,)).copy()


def _take_i32(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.int32)
    return np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_int32)), shape=(n,)).copy()


def strategy_run(
    frame, columns, rule_strings, param_names, param_values, day_end,
    contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
    trail_frac, be_trigger_frac, max_bars, sizing_mode, size_value,
    entry_order_type, entry_offset_frac, entry_ttl, partial_frac, tp2_frac,
    record_trades,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_strategy_run"):
        raise RuntimeError("Rust strategy runner unavailable")
    _configure_strategy(lib)
    n = int(np.asarray(frame["close"]).reshape(-1).shape[0])
    base = ["open", "high", "low", "close"]
    names = base + [k for k in columns if k not in base]
    arrays = []
    for name in names:
        a = frame[name] if name in base else columns[name]
        arrays.append(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)))
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrays))(*[int(a.ctypes.data) for a in arrays])
    c_names = (ctypes.c_char_p * len(names))(*[nm.encode() for nm in names])
    p_names = [str(x) for x in param_names]
    p_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    p_vals = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64)) if param_values else np.zeros(0)
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    outs = [ctypes.c_void_p() for _ in range(8)]
    nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0); cap = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_strategy_run(
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        n, len(arrays), ctypes.cast(c_names, ctypes.c_void_p), ctypes.cast(ptrs, ctypes.c_void_p),
        len(p_names), ctypes.cast(p_arr, ctypes.c_void_p) if p_arr else 0,
        int(p_vals.ctypes.data) if len(p_vals) else 0,
        de.ctypes.data, nd,
        float(contracts), float(sl_stop), float(tp_stop), float(fee_frac), float(slip_frac), float(init_cash),
        float(trail_frac), float(be_trigger_frac), int(max_bars),
        int(sizing_mode), float(size_value), int(entry_order_type), float(entry_offset_frac), int(entry_ttl),
        float(partial_frac), float(tp2_frac), 1 if record_trades else 0,
        *[ctypes.byref(x) for x in outs],
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur), ctypes.byref(cap),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "strategy run error")
    k = int(nt.value); c = int(cap.value)
    day_eq = _take_f64(outs[0], nd)
    pnls = _take_f64(outs[1], c)[:k].copy()
    ei = _take_i64(outs[2], c)[:k].copy()
    xi = _take_i64(outs[3], c)[:k].copy()
    ep = _take_f64(outs[4], c)[:k].copy()
    xp = _take_f64(outs[5], c)[:k].copy()
    side = _take_i32(outs[6], c)[:k].copy().astype(np.int8)
    reason = _take_i32(outs[7], c)[:k].copy().astype(np.int8)
    lib.kbt_free_f64(outs[0], nd); lib.kbt_free_f64(outs[1], c)
    lib.kbt_free_i64(outs[2], c); lib.kbt_free_i64(outs[3], c)
    lib.kbt_free_f64(outs[4], c); lib.kbt_free_f64(outs[5], c)
    lib.kbt_free_i32(outs[6], c); lib.kbt_free_i32(outs[7], c)
    return {
        "day_eq": day_eq, "pnls": pnls, "entry_idx": ei, "exit_idx": xi,
        "entry_price": ep, "exit_price": xp, "side": side, "reason": reason,
        "n_trades": k, "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def io_csv_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_csv_to_bin")


def io_csv_to_json(path: str) -> str:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_io_csv_to_json"):
        raise RuntimeError("Rust CSV IO unavailable")
    if not getattr(lib, "_kbt_io_cfg", False):
        lib.kbt_io_csv_to_json.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.kbt_io_csv_to_json.restype = ctypes.c_int
        lib._kbt_io_cfg = True
    pb = str(path).encode("utf-8")
    need = ctypes.c_size_t(0)
    rc = lib.kbt_io_csv_to_json(pb, 0, 0, ctypes.byref(need))
    if rc not in (0, 2):
        raise ValueError(f"Rust CSV parse failed (code {rc})")
    buf = ctypes.create_string_buffer(int(need.value))
    rc = lib.kbt_io_csv_to_json(pb, buf, int(need.value), ctypes.byref(need))
    if rc != 0:
        raise ValueError(f"Rust CSV parse failed (code {rc})")
    return buf.raw[: int(need.value)].decode("utf-8")


def validation_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_val_dsr")


def _configure_validation(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_val_dsr"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_val_expected_max_sharpe.argtypes = [f64, i64, f64, vp]
    lib.kbt_val_dsr.argtypes = [vp, sz, i64, f64, f64, f64, ctypes.c_int32, ctypes.c_int32, vp]
    lib.kbt_val_monte_carlo.argtypes = [vp, sz, sz, sz, ctypes.c_uint64, sz, vp, vp]
    lib.kbt_val_pbo.argtypes = [vp, sz, sz, i64, sz, sz, sz, ctypes.c_uint64, vp]
    for n in ("kbt_val_expected_max_sharpe", "kbt_val_dsr", "kbt_val_monte_carlo", "kbt_val_pbo"):
        getattr(lib, n).restype = None


def _val_lib():
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_val_dsr"):
        raise RuntimeError("Rust validation unavailable")
    _configure_validation(lib)
    return lib


def val_expected_max_sharpe(var_sr, n_trials, mean_sharpe=0.0):
    lib = _val_lib()
    out = ctypes.c_double(0.0)
    lib.kbt_val_expected_max_sharpe(float(var_sr), int(n_trials), float(mean_sharpe), ctypes.byref(out))
    return float(out.value)


def val_dsr(returns, n_trials, var_sr, skew=None, kurtosis=None):
    lib = _val_lib()
    a = _f64(returns)
    out = np.empty(7, dtype=np.float64)
    use_skew = 0 if skew is None else 1
    use_kurt = 0 if kurtosis is None else 1
    lib.kbt_val_dsr(a.ctypes.data, a.shape[0], int(n_trials), float(var_sr),
                    float(skew) if skew is not None else 0.0,
                    float(kurtosis) if kurtosis is not None else 0.0,
                    use_skew, use_kurt, out.ctypes.data)
    return out


def val_monte_carlo(rets, n_paths, block_days, seed, sample_paths=0):
    lib = _val_lib()
    a = _f64(rets)
    n = a.shape[0]
    stats = np.empty(13, dtype=np.float64)
    k = min(int(sample_paths), int(n_paths)) if sample_paths else 0
    samples = np.empty((k, n), dtype=np.float64) if k > 0 else None
    lib.kbt_val_monte_carlo(
        a.ctypes.data, n, int(n_paths), int(block_days), ctypes.c_uint64(int(seed)),
        int(sample_paths), stats.ctypes.data,
        int(samples.ctypes.data) if samples is not None else 0,
    )
    return stats, samples


def val_pbo(mat, n_splits, purge_days, embargo_days, max_combos, seed):
    lib = _val_lib()
    a = np.ascontiguousarray(np.asarray(mat, dtype=np.float64))
    t, n_trials = a.shape
    out = np.empty(8, dtype=np.float64)
    lib.kbt_val_pbo(a.ctypes.data, t, n_trials, int(n_splits), int(purge_days), int(embargo_days),
                    int(max_combos), ctypes.c_uint64(int(seed)), out.ctypes.data)
    return out


def metrics_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_metric_sharpe")


def _configure_metrics(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_metric_sharpe"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_metric_daily_returns.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_sharpe.argtypes = [vp, sz, f64, f64, vp]
    lib.kbt_metric_sortino.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_max_drawdown.argtypes = [vp, sz, vp]
    lib.kbt_metric_drawdown_duration.argtypes = [vp, sz]
    lib.kbt_metric_drawdown_duration.restype = i64
    lib.kbt_metric_calmar.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_total_return.argtypes = [vp, sz, vp]
    lib.kbt_metric_cagr.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_profit_factor.argtypes = [vp, sz, vp]
    lib.kbt_metric_trade_stats.argtypes = [vp, sz, vp]
    lib.kbt_metric_distribution_stats.argtypes = [vp, sz, vp]
    lib.kbt_metric_alpha_beta.argtypes = [vp, sz, vp, sz, f64, vp]
    for n in (
        "kbt_metric_daily_returns", "kbt_metric_sharpe", "kbt_metric_sortino",
        "kbt_metric_max_drawdown", "kbt_metric_calmar", "kbt_metric_total_return",
        "kbt_metric_cagr", "kbt_metric_profit_factor", "kbt_metric_trade_stats",
        "kbt_metric_distribution_stats", "kbt_metric_alpha_beta",
    ):
        getattr(lib, n).restype = None


def _metric_lib():
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_metric_sharpe"):
        raise RuntimeError("Rust metrics unavailable")
    _configure_metrics(lib)
    return lib


def metric_daily_returns(eq, base=1.0):
    lib = _metric_lib()
    a = _f64(eq)
    n = a.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_metric_daily_returns(a.ctypes.data, n, float(base), out.ctypes.data)
    return out


def metric_scalar(name, arr, *scalars):
    lib = _metric_lib()
    a = _f64(arr)
    n = a.shape[0]
    out = ctypes.c_double(0.0)
    fn = getattr(lib, name)
    args = [a.ctypes.data, n]
    for sc in scalars:
        args.append(float(sc))
    args.append(ctypes.byref(out))
    fn(*args)
    return float(out.value)


def metric_drawdown_duration(eq):
    lib = _metric_lib()
    a = _f64(eq)
    return int(lib.kbt_metric_drawdown_duration(a.ctypes.data, a.shape[0]))


def metric_trade_stats(pnls):
    lib = _metric_lib()
    a = _f64(pnls)
    o = np.empty(11, dtype=np.float64)
    lib.kbt_metric_trade_stats(a.ctypes.data, a.shape[0], o.ctypes.data)
    keys = ("trades", "win_rate", "profit_factor", "expectancy_usd", "avg_trade_usd",
            "avg_win_usd", "avg_loss_usd", "gross_win_usd", "gross_loss_usd",
            "net_trade_pnl_usd", "top_trade_pnl_frac")
    out = {}
    for i, k in enumerate(keys):
        v = float(o[i])
        if k == "trades":
            out[k] = int(round(v))
        else:
            out[k] = None if np.isnan(v) else v
    return out


def metric_distribution_stats(ret):
    lib = _metric_lib()
    a = _f64(ret)
    o = np.empty(6, dtype=np.float64)
    lib.kbt_metric_distribution_stats(a.ctypes.data, a.shape[0], o.ctypes.data)
    keys = ("skew", "kurtosis", "var95_pct", "cvar95_pct", "best_day_pct", "worst_day_pct")
    return {k: (None if np.isnan(float(o[i])) else float(o[i])) for i, k in enumerate(keys)}


def metric_alpha_beta(r, b, periods):
    lib = _metric_lib()
    aa, bb = _f64(r), _f64(b)
    o = np.empty(4, dtype=np.float64)
    lib.kbt_metric_alpha_beta(aa.ctypes.data, aa.shape[0], bb.ctypes.data, bb.shape[0], float(periods), o.ctypes.data)
    keys = ("alpha_pct", "beta", "correlation", "information_ratio")
    return {k: (None if np.isnan(float(o[i])) else float(o[i])) for i, k in enumerate(keys)}


def rule_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_rule_eval")


if _LIB is not None and hasattr(_LIB, "kbt_rule_eval"):
    pass


def _configure_rules(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_rule_eval"):
        return
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    c_int = ctypes.c_int32
    lib.kbt_rule_info.argtypes = [
        vp, sz, sz, vp, sz, vp,
        vp, vp, vp, vp, vp, vp, sz,
    ]
    lib.kbt_rule_info.restype = ctypes.c_int
    lib.kbt_rule_eval.argtypes = [
        vp, sz, sz, sz, vp, vp, sz, vp, vp, vp, vp, sz, vp, sz,
    ]
    lib.kbt_rule_eval.restype = ctypes.c_int


def rule_info(expr: str, column_names, param_names):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_rule_info"):
        raise RuntimeError("Rust rule engine unavailable")
    _configure_rules(lib)
    cols = [str(c) for c in column_names]
    params = [str(p) for p in param_names]
    eb = expr.encode("utf-8")
    c_arr = (ctypes.c_char_p * len(cols))(*[c.encode("utf-8") for c in cols]) if cols else None
    p_arr = (ctypes.c_char_p * len(params))(*[p.encode("utf-8") for p in params]) if params else None
    out_c = (ctypes.c_int32 * max(1, len(cols)))()
    out_p = (ctypes.c_int32 * max(1, len(params)))()
    ncols = ctypes.c_int32(0)
    nparams = ctypes.c_int32(0)
    flags = ctypes.c_int32(0)
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_rule_info(
        eb, len(eb), len(cols),
        ctypes.cast(c_arr, ctypes.c_void_p) if cols else 0,
        len(params),
        ctypes.cast(p_arr, ctypes.c_void_p) if params else 0,
        out_c, ctypes.byref(ncols), out_p, ctypes.byref(nparams), ctypes.byref(flags),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "rule error")
    uc = [int(out_c[i]) for i in range(int(ncols.value))]
    up = [int(out_p[i]) for i in range(int(nparams.value))]
    return uc, up, int(flags.value)


def rule_eval(expr, col_arrays, col_names, param_values, param_names, n, *, bits=False):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_rule_eval"):
        raise RuntimeError("Rust rule engine unavailable")
    _configure_rules(lib)
    eb = expr.encode("utf-8")
    arrs = [np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)) for a in col_arrays]
    if arrs and any(a.shape[0] != n for a in arrs):
        raise ValueError("all rule columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrs))(*[int(a.ctypes.data) for a in arrs]) if arrs else None
    c_arr = (ctypes.c_char_p * len(col_names))(*[str(c).encode("utf-8") for c in col_names]) if col_names else None
    p_arr = (ctypes.c_char_p * len(param_names))(*[str(p).encode("utf-8") for p in param_names]) if param_names else None
    pvals = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64)) if param_values else np.zeros(0, dtype=np.float64)
    if bits:
        n_words = (n + 63) // 64
        out = np.zeros(n_words, dtype=np.uint64)
        mask_ptr = 0
        bits_ptr = int(out.ctypes.data)
    else:
        out = np.zeros(n, dtype=np.uint8)
        mask_ptr = int(out.ctypes.data)
        bits_ptr = 0
        n_words = 0
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_rule_eval(
        eb, len(eb), int(n), len(arrs),
        ctypes.cast(c_arr, ctypes.c_void_p) if arrs else 0,
        ctypes.cast(ptrs, ctypes.c_void_p) if arrs else 0,
        len(param_names),
        ctypes.cast(p_arr, ctypes.c_void_p) if param_names else 0,
        int(pvals.ctypes.data) if len(pvals) else 0,
        mask_ptr, bits_ptr, n_words, err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "rule error")
    return out if bits else out.astype(np.bool_)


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


def tick_opt_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_microprice") and hasattr(lib, "kbt_bs_price")


def _f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1))


def tick_microprice(bid, ask, bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_microprice"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a, bs, az = _f64(bid), _f64(ask), _f64(bsz), _f64(asz)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_microprice(b.ctypes.data, a.ctypes.data, bs.ctypes.data, az.ctypes.data, b.shape[0], out.ctypes.data)
    return out


def tick_obi(bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_obi"):
        raise RuntimeError("Rust tick kernel unavailable")
    bs, az = _f64(bsz), _f64(asz)
    out = np.empty(bs.shape[0], dtype=np.float64)
    lib.kbt_obi(bs.ctypes.data, az.ctypes.data, bs.shape[0], out.ctypes.data)
    return out


def tick_depth_imbalance(bid_sz, ask_sz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_depth_imbalance"):
        raise RuntimeError("Rust tick kernel unavailable")
    bs = np.ascontiguousarray(np.asarray(bid_sz, dtype=np.float64))
    az = np.ascontiguousarray(np.asarray(ask_sz, dtype=np.float64))
    n, levels = bs.shape
    out = np.empty(n, dtype=np.float64)
    lib.kbt_depth_imbalance(bs.ctypes.data, az.ctypes.data, n, levels, out.ctypes.data)
    return out


def tick_ofi(bid, ask, bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ofi"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a, bs, az = _f64(bid), _f64(ask), _f64(bsz), _f64(asz)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_ofi(b.ctypes.data, a.ctypes.data, bs.ctypes.data, az.ctypes.data, b.shape[0], out.ctypes.data)
    return out


def tick_trade_delta(size, side):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_trade_delta"):
        raise RuntimeError("Rust tick kernel unavailable")
    s, sd = _f64(size), _f64(side)
    out = np.empty(s.shape[0], dtype=np.float64)
    lib.kbt_trade_delta(s.ctypes.data, sd.ctypes.data, s.shape[0], out.ctypes.data)
    return out


def tick_trade_flow_imbalance(size, side, window):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_trade_flow_imbalance"):
        raise RuntimeError("Rust tick kernel unavailable")
    s, sd = _f64(size), _f64(side)
    out = np.empty(s.shape[0], dtype=np.float64)
    lib.kbt_trade_flow_imbalance(s.ctypes.data, sd.ctypes.data, s.shape[0], int(window), out.ctypes.data)
    return out


def tick_spread_ticks(bid, ask, tick_size):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_spread_ticks"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a = _f64(bid), _f64(ask)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_spread_ticks(b.ctypes.data, a.ctypes.data, b.shape[0], float(tick_size), out.ctypes.data)
    return out


def tick_depth_vwap(px, sz, n, levels, qty, side_buy):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_depth_vwap"):
        raise RuntimeError("Rust tick kernel unavailable")
    p = np.ascontiguousarray(np.asarray(px, dtype=np.float64))
    s = np.ascontiguousarray(np.asarray(sz, dtype=np.float64))
    out_px = np.empty(n, dtype=np.float64)
    out_fill = np.empty(n, dtype=np.float64)
    lib.kbt_depth_vwap(p.ctypes.data, s.ctypes.data, n, levels, float(qty), 1 if side_buy else 0, out_px.ctypes.data, out_fill.ctypes.data)
    return out_px, out_fill


def tick_simulate_quotes(
    bid_px, bid_sz, ask_px, ask_sz, n, levels,
    le, lx, se, sx, day_end,
    tick_size, contracts, stop_ticks, target_ticks, slippage_ticks, latency_events,
    fee_per_side_usd, multiplier, init_cash,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_simulate_quotes"):
        raise RuntimeError("Rust tick simulator unavailable")
    bpx = np.ascontiguousarray(np.asarray(bid_px, dtype=np.float64))
    bsz = np.ascontiguousarray(np.asarray(bid_sz, dtype=np.float64))
    apx = np.ascontiguousarray(np.asarray(ask_px, dtype=np.float64))
    asz = np.ascontiguousarray(np.asarray(ask_sz, dtype=np.float64))
    leb = np.ascontiguousarray(np.asarray(le, dtype=np.bool_))
    lxb = np.ascontiguousarray(np.asarray(lx, dtype=np.bool_))
    seb = np.ascontiguousarray(np.asarray(se, dtype=np.bool_))
    sxb = np.ascontiguousarray(np.asarray(sx, dtype=np.bool_))
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64))
    nd = de.shape[0]
    cap = n // 2 + 4
    day_eq = np.empty(nd, dtype=np.float64)
    pnls = np.empty(cap, dtype=np.float64)
    ei = np.empty(cap, dtype=np.int64)
    xi = np.empty(cap, dtype=np.int64)
    side = np.empty(cap, dtype=np.int32)
    reason = np.empty(cap, dtype=np.int32)
    epx = np.empty(cap, dtype=np.float64)
    xpx = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_quotes(
        bpx.ctypes.data, bsz.ctypes.data, apx.ctypes.data, asz.ctypes.data,
        n, levels, leb.ctypes.data, lxb.ctypes.data, seb.ctypes.data, sxb.ctypes.data,
        de.ctypes.data, nd, float(tick_size), float(contracts), float(stop_ticks),
        float(target_ticks), int(slippage_ticks), int(latency_events),
        float(fee_per_side_usd), float(multiplier), float(init_cash),
        day_eq.ctypes.data, pnls.ctypes.data, ei.ctypes.data, xi.ctypes.data,
        side.ctypes.data, reason.ctypes.data, epx.ctypes.data, xpx.ctypes.data,
        cap, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq, "pnls": pnls[:k].copy(), "entry_idx": ei[:k].copy(),
        "exit_idx": xi[:k].copy(), "side": side[:k].astype(np.int8),
        "reason": reason[:k].astype(np.int8), "entry_price": epx[:k].copy(),
        "exit_price": xpx[:k].copy(), "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def options_bs_price(S, K, T, R, V, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bs_price"):
        raise RuntimeError("Rust options kernel unavailable")
    s, k, t, r, v, q = _f64(S), _f64(K), _f64(T), _f64(R), _f64(V), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = s.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_bs_price(n, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, v.ctypes.data, q.ctypes.data, ic.ctypes.data, out.ctypes.data)
    return out


def options_bs_greeks(S, K, T, R, V, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bs_greeks"):
        raise RuntimeError("Rust options kernel unavailable")
    s, k, t, r, v, q = _f64(S), _f64(K), _f64(T), _f64(R), _f64(V), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = s.shape[0]
    delta = np.empty(n, dtype=np.float64)
    gamma = np.empty(n, dtype=np.float64)
    vega = np.empty(n, dtype=np.float64)
    theta = np.empty(n, dtype=np.float64)
    rho = np.empty(n, dtype=np.float64)
    lib.kbt_bs_greeks(n, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, v.ctypes.data, q.ctypes.data, ic.ctypes.data, delta.ctypes.data, gamma.ctypes.data, vega.ctypes.data, theta.ctypes.data, rho.ctypes.data)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def options_implied_vol(P, S, K, T, R, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_implied_vol"):
        raise RuntimeError("Rust options kernel unavailable")
    p, s, k, t, r, q = _f64(P), _f64(S), _f64(K), _f64(T), _f64(R), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = p.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_implied_vol(n, p.ctypes.data, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, q.ctypes.data, ic.ctypes.data, out.ctypes.data)
    return out


def options_simulate(
    premiums, signs, qty_abs, mults, expiries, ent, ext, day_end,
    init_cash, fee_one_side, slippage_frac, latency_events,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_option_simulate"):
        raise RuntimeError("Rust options simulator unavailable")
    prem = np.ascontiguousarray(np.asarray(premiums, dtype=np.float64))
    n_legs, n = prem.shape
    sg = np.ascontiguousarray(np.asarray(signs, dtype=np.int32))
    qa = np.ascontiguousarray(np.asarray(qty_abs, dtype=np.float64))
    mu = np.ascontiguousarray(np.asarray(mults, dtype=np.float64))
    ex = np.ascontiguousarray(np.asarray(expiries, dtype=np.int64))
    eb = np.ascontiguousarray(np.asarray(ent, dtype=np.bool_))
    xb = np.ascontiguousarray(np.asarray(ext, dtype=np.bool_))
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64))
    nd = de.shape[0]
    cap = n // 2 + 4
    day_eq = np.full(nd, np.nan, dtype=np.float64)
    pnls = np.empty(cap, dtype=np.float64)
    ei = np.empty(cap, dtype=np.int64)
    xi = np.empty(cap, dtype=np.int64)
    reason = np.empty(cap, dtype=np.int32)
    ev = np.empty(cap, dtype=np.float64)
    xv = np.empty(cap, dtype=np.float64)
    fees = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_option_simulate(
        n_legs, n, prem.ctypes.data, sg.ctypes.data, qa.ctypes.data, mu.ctypes.data, ex.ctypes.data,
        eb.ctypes.data, xb.ctypes.data, de.ctypes.data, nd,
        float(init_cash), float(fee_one_side), float(slippage_frac), int(latency_events),
        day_eq.ctypes.data, pnls.ctypes.data, ei.ctypes.data, xi.ctypes.data,
        reason.ctypes.data, ev.ctypes.data, xv.ctypes.data, fees.ctypes.data,
        cap, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq, "pnls": pnls[:k].copy(), "entry_idx": ei[:k].copy(),
        "exit_idx": xi[:k].copy(), "reason": reason[:k].astype(np.int8),
        "entry_value": ev[:k].copy(), "exit_value": xv[:k].copy(),
        "fees": fees[:k].copy(), "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def ind_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_ind_shift")


def _ind_unary(fn_name, x, *scalars):
    lib = load_library()
    if lib is None or not hasattr(lib, fn_name):
        raise RuntimeError("Rust indicator kernel unavailable")
    a = _f64(x)
    n = a.shape[0]
    out = np.empty(n, dtype=np.float64)
    fn = getattr(lib, fn_name)
    argtypes = fn.argtypes
    # Build ctypes arg list matching configured signature: array ptr, n, extra scalars..., out ptr
    args = [a.ctypes.data, n]
    for idx, sc in enumerate(scalars):
        at = argtypes[2 + idx]
        if at is ctypes.c_int64:
            args.append(int(sc))
        elif at is ctypes.c_double:
            args.append(float(sc))
        else:
            args.append(int(sc))
    args.append(out.ctypes.data)
    fn(*args)
    return out


def ind_shift(x, period):
    return _ind_unary("kbt_ind_shift", x, period)


def ind_diff(x, period):
    return _ind_unary("kbt_ind_diff", x, period)


def ind_change(x, period):
    return _ind_unary("kbt_ind_change", x, period)


def ind_rolling_mean(x, window):
    return _ind_unary("kbt_ind_rolling_mean", x, window)


def ind_rolling_std(x, window, ddof):
    return _ind_unary("kbt_ind_rolling_std", x, window, ddof)


def ind_rolling_min(x, window):
    return _ind_unary("kbt_ind_rolling_min", x, window)


def ind_rolling_max(x, window):
    return _ind_unary("kbt_ind_rolling_max", x, window)


def ind_zscore(x, window):
    return _ind_unary("kbt_ind_zscore", x, window)


def ind_ema(x, period):
    return _ind_unary("kbt_ind_ema", x, period)


def ind_wma(x, period):
    return _ind_unary("kbt_ind_wma", x, period)


def ind_rsi(x, period):
    return _ind_unary("kbt_ind_rsi", x, period)


def ind_bb_upper(x, window, num_std):
    return _ind_unary("kbt_ind_bb_upper", x, window, num_std)


def ind_bb_lower(x, window, num_std):
    return _ind_unary("kbt_ind_bb_lower", x, window, num_std)


def ind_clip(x, lo, hi):
    return _ind_unary("kbt_ind_clip", x, lo, hi)


def ind_true_range(high, low, close):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_true_range"):
        raise RuntimeError("Rust indicator kernel unavailable")
    h, l, c = _f64(high), _f64(low), _f64(close)
    n = h.shape[0]
    if l.shape[0] != n or c.shape[0] != n:
        raise ValueError("high, low and close must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_true_range(h.ctypes.data, l.ctypes.data, c.ctypes.data, n, out.ctypes.data)
    return out


def ind_atr(high, low, close, period):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_atr"):
        raise RuntimeError("Rust indicator kernel unavailable")
    h, l, c = _f64(high), _f64(low), _f64(close)
    n = h.shape[0]
    if l.shape[0] != n or c.shape[0] != n:
        raise ValueError("high, low and close must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_atr(h.ctypes.data, l.ctypes.data, c.ctypes.data, n, int(period), out.ctypes.data)
    return out


def ind_vwap(price, volume):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_vwap"):
        raise RuntimeError("Rust indicator kernel unavailable")
    p, v = _f64(price), _f64(volume)
    n = p.shape[0]
    if v.shape[0] != n:
        raise ValueError("price and volume must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_vwap(p.ctypes.data, v.ctypes.data, n, out.ctypes.data)
    return out


def ind_cross(a, b, above):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_cross_above"):
        raise RuntimeError("Rust indicator kernel unavailable")
    aa, bb = _f64(a), _f64(b)
    n = aa.shape[0]
    if bb.shape[0] != n:
        raise ValueError("cross_above/cross_below inputs must have the same length")
    out = np.empty(n, dtype=np.uint8)
    fn = lib.kbt_ind_cross_above if above else lib.kbt_ind_cross_below
    fn(aa.ctypes.data, bb.ctypes.data, n, out.ctypes.data)
    return out.astype(np.bool_)


def io_bin_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_csv_to_bin")


_FMT_FN = {"csv": "kbt_io_csv_to_bin", "parquet": "kbt_io_parquet_to_bin",
           "pq": "kbt_io_parquet_to_bin", "feather": "kbt_io_feather_to_bin",
           "arrow": "kbt_io_feather_to_bin", "ipc": "kbt_io_feather_to_bin"}


def io_table_to_arrays(path: str, fmt: str):
    import json
    lib = load_library()
    fn_name = _FMT_FN.get(fmt)
    if lib is None or fn_name is None or not hasattr(lib, fn_name):
        raise RuntimeError(f"Rust binary {fmt} IO unavailable")
    if not getattr(lib, "_kbt_bin_cfg", False):
        fn_args = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        for n in set(_FMT_FN.values()):
            if hasattr(lib, n):
                getattr(lib, n).argtypes = fn_args
                getattr(lib, n).restype = ctypes.c_int
        lib.kbt_io_free_bin.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.kbt_io_free_bin.restype = None
        lib._kbt_bin_cfg = True
    fn = getattr(lib, fn_name)
    ptr = ctypes.c_void_p(0); length = ctypes.c_size_t(0)
    rc = fn(str(path).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(length))
    if rc != 0 or not ptr.value:
        raise ValueError(f"Rust binary {fmt} read failed (code {rc})")
    try:
        base = int(ptr.value)
        hlen = int.from_bytes(ctypes.string_at(base, 4), "little")
        header = json.loads(ctypes.string_at(base + 4, hlen).decode("utf-8"))
        data0 = base + 4 + hlen
        out = {}
        for col in header["cols"]:
            n = int(col["n"]); off = data0 + int(col["off"])
            if col["type"] == "i64":
                arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(off), ctypes.POINTER(ctypes.c_int64)), shape=(n,)).copy()
                out[col["name"]] = arr.astype(np.int64, copy=False)
            else:
                arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(off), ctypes.POINTER(ctypes.c_double)), shape=(n,)).copy()
                out[col["name"]] = arr.astype(np.float64, copy=False)
        return out
    finally:
        lib.kbt_io_free_bin(ptr, length)
