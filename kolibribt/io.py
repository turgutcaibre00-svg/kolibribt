"""Data loading and bar-frame helpers for KolibriBT.

A bar frame is simply a dict of 1-D numpy arrays: ``open``, ``high``, ``low``,
``close`` are required; any extra numeric columns are features available to
rule expressions (e.g. ``microprice_dev``, ``delta_norm``). Optional
``ts_event`` holds int64 nanoseconds since epoch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json

import numpy as np

from . import _rust

__all__ = [
    "load_csv",
    "load_parquet",
    "to_frame",
    "trading_day_arrays",
    "day_end_from_day_ids",
]

_REQUIRED = ("open", "high", "low", "close")
_TS_NAMES = ("ts_event", "timestamp", "ts", "time", "datetime", "date")


def _normalize_columns(raw: dict[str, Any], *, drop: Iterable[str] = ()) -> dict[str, np.ndarray]:
    drop_set = set(drop)
    out: dict[str, np.ndarray] = {}
    for k, v in raw.items():
        name = str(k)
        if name in drop_set:
            continue
        lname = name.lower()
        if lname in _TS_NAMES and name != "ts_event":
            name = "ts_event"
        try:
            arr = np.asarray(v)
        except Exception:  # pragma: no cover
            continue
        if arr.ndim != 1:
            continue
        if arr.dtype.kind in ("i", "u", "f", "b"):
            if name == "ts_event":
                out[name] = np.asarray(arr, dtype=np.int64).reshape(-1)
            else:
                out[name] = np.ascontiguousarray(arr, dtype=np.float64)
        elif np.issubdtype(arr.dtype, np.datetime64) and name == "ts_event":
            out[name] = arr.astype("datetime64[ns]").astype(np.int64)
    return out


def to_frame(data: Any) -> dict[str, np.ndarray]:
    """Convert a pandas DataFrame / dict of arrays to a normalized bar frame."""
    if isinstance(data, dict):
        frame = _normalize_columns(data)
    elif hasattr(data, "columns") and hasattr(data, "to_dict"):
        raw = {str(c): data[c].to_numpy() for c in data.columns}
        frame = _normalize_columns(raw)
    else:
        raise TypeError("data must be a dict of arrays or a pandas DataFrame")
    if "ts_event" in frame and not np.issubdtype(frame["ts_event"].dtype, np.integer):
        frame["ts_event"] = frame["ts_event"].astype(np.int64)
    for key in _REQUIRED:
        if key not in frame:
            raise ValueError(f"bar frame is missing required column {key!r}")
        frame[key] = np.ascontiguousarray(frame[key], dtype=np.float64)
    n = frame["close"].shape[0]
    for key in _REQUIRED:
        if frame[key].shape[0] != n:
            raise ValueError(f"column {key!r} length {frame[key].shape[0]} != {n}")
    for key in list(frame.keys()):
        if frame[key].shape[0] != n:
            raise ValueError(f"column {key!r} length {frame[key].shape[0]} != {n}")
    return frame


def _use_rust_io() -> bool:
    return _rust.backend() == "rust" and _rust.io_csv_available()


def _read_table(path: str | Path, *, format: str | None = None, columns: Iterable[str] | None = None) -> dict[str, Any]:
    p = Path(path)
    fmt = (format or p.suffix.lstrip(".")).lower()
    if fmt == "csv" and _use_rust_io():
        raw = json.loads(_rust.io_csv_to_json(str(p)))
        if columns is not None:
            want = set(dict.fromkeys(list(columns)))
            raw = {k: v for k, v in raw.items() if k in want}
        out: dict[str, Any] = {}
        for k in list(raw.keys()):
            v = raw.pop(k)
            if str(k).lower() in _TS_NAMES:
                out["ts_event"] = np.asarray([0 if x is None else x for x in v], dtype=np.int64)
            else:
                out[str(k)] = np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
            del v
        return out
    if fmt in ("parquet", "pq", "arrow", "feather", "ipc") and _rust.backend() == "rust" and _rust.io_parquet_available():
        fmt2 = "parquet" if fmt in ("parquet", "pq") else "feather"
        raw = json.loads(_rust.io_table_to_json(str(p), fmt2))
        if columns is not None:
            want = set(dict.fromkeys(list(columns)))
            raw = {k: v for k, v in raw.items() if k in want}
        out = {}
        for k in list(raw.keys()):
            v = raw.pop(k)
            if str(k).lower() in _TS_NAMES:
                out["ts_event"] = np.asarray([0 if x is None else x for x in v], dtype=np.int64)
            else:
                out[str(k)] = np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
            del v
        return out
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for load_csv/load_parquet (pip install kolibribt[pandas])") from exc
    if columns is not None:
        want = list(dict.fromkeys(list(columns)))
    else:
        want = None
    if fmt in ("parquet", "pq"):
        df = pd.read_parquet(p, columns=want)
    elif fmt == "csv":
        df = pd.read_csv(p, usecols=want) if want else pd.read_csv(p)
    elif fmt in ("arrow", "feather", "ipc"):
        df = pd.read_feather(p, columns=want) if want else pd.read_feather(p)
    else:
        raise ValueError(f"unsupported file format: {fmt!r}")
    raw: dict[str, Any] = {}
    for c in df.columns:
        if str(c).lower() in _TS_NAMES:
            raw["ts_event"] = df[c].to_numpy()
        else:
            raw[str(c)] = df[c].to_numpy()
    return raw


def load_csv(path: str | Path, *, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load bars from a CSV file (timestamp column auto-detected)."""
    raw = _read_table(path, format="csv", columns=columns)
    return to_frame(raw)


def load_parquet(path: str | Path, *, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load bars from a Parquet file (optionally only the given columns)."""
    raw = _read_table(path, format="parquet", columns=columns)
    return to_frame(raw)


def trading_day_arrays(
    ts_event: Any,
    *,
    tz: str = "America/Chicago",
    roll_hour: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CME-style trading day grouping from epoch-ns timestamps.

    Returns ``(day_ids, day_end_idx, day_labels)`` where ``day_ids`` is an
    int64 per-bar trading-day number (0-based), ``day_end_idx`` the inclusive
    last bar index of each day and ``day_labels`` ISO date strings
    (``YYYY-MM-DD``).
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for timestamp-based trading days") from exc
    ts = np.asarray(ts_event, dtype=np.int64).reshape(-1)
    if len(ts) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), []
    dt = pd.to_datetime(ts, unit="ns", utc=True).tz_convert(tz)
    shifted = (dt - pd.Timedelta(hours=int(roll_hour))).tz_localize(None).normalize()
    codes, uniques = pd.factorize(shifted)
    day_ids = codes.astype(np.int64)
    labels = [str((pd.Timestamp(u) + pd.Timedelta(hours=int(roll_hour))).date()) for u in uniques]
    # ISO date of the session day itself (after roll shift it is already that day)
    labels = [str(pd.Timestamp(u).date()) for u in uniques]
    n_days = len(uniques)
    day_end = np.empty(n_days, dtype=np.int64)
    # last index per day in order
    change = np.flatnonzero(np.diff(day_ids) != 0)
    day_end[:-1] = change
    day_end[-1] = len(day_ids) - 1
    return day_ids, day_end, labels


def day_end_from_day_ids(day_ids: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(day_end_idx, day_labels)`` from per-bar day ids/labels."""
    ids = np.asarray(day_ids).reshape(-1)
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64), []
    change = np.flatnonzero(ids[1:] != ids[:-1])
    day_end = np.concatenate((change, [len(ids) - 1])).astype(np.int64)
    labels = []
    for idx in day_end:
        v = ids[idx]
        try:
            labels.append(str(np.datetime64(v, "D")) if isinstance(v, (np.datetime64,)) else str(v))
        except Exception:  # pragma: no cover
            labels.append(str(v))
    return day_end, labels
