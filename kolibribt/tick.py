"""Tick, quote and L2 depth orderflow backtesting for KolibriBT.

This module extends KolibriBT beyond OHLCV bars with:

* Native Rust orderflow features for top-of-book quotes, trades and L2 depth
  snapshots (microprice, spread, order-book / depth imbalance, OFI, trade flow
  imbalance / delta);
* a tick/quote backtester (market entries/exits, tick-anchored stop/target,
  deterministic latency in events and slippage ticks);
* an L2 depth backtester that walks multiple bid/ask levels to fill market
  orders with realistic depth impact;
* helpers to convert pandas DataFrames (Parquet/CSV) into the array inputs.

Semantics
---------
* Signals are evaluated at event ``i`` and market orders are executed at event
  ``i + 1 + latency_events`` (no same-event lookahead).
* Buy fills at the ask, sell fills at the bid. With L2 depth, the requested
  quantity is swept through ask levels (buy) or bid levels (sell) and the
  volume-weighted price is used; remaining quantity beyond the provided depth
  fills at the worst available level.
* Stop-market exits trigger when the current bid (long) / ask (short) crosses
  the stop level and fill at that quote +/- slippage ticks (gap-aware).
  Take-profit limit exits fill at the configured target price without
  slippage. Brackets are active from the event after the entry fill.
* On a pending signal exit at the same event as a stop/target, the pending
  market exit fills first; a stop/target that fires cancels a pending exit.
* An open position at the last event is marked out at the last mid price with
  exit fee only (``end_of_data`` reason), mirroring the bar engine's synthetic
  close convention.
* Fees are ``fee_per_side_usd * abs(contracts)`` per side; PnL is
  ``(exit - entry) * direction * multiplier * contracts`` minus both fees.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from . import _rust

__all__ = [
    "microprice",
    "order_book_imbalance",
    "depth_imbalance",
    "order_flow_imbalance",
    "trade_flow_imbalance",
    "trade_delta",
    "spread_ticks",
    "depth_vwap",
    "l2_features",
    "simulate_ticks",
    "simulate_l2",
    "TickResult",
    "ticks_from_dataframe",
    "l2_from_dataframe",
    "load_ticks",
    "load_l2",
]


# --------------------------------------------------------------------------- #
# Public feature wrappers (native Rust kernels)
# --------------------------------------------------------------------------- #
def _as_1d(x: Any, name: str) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _same_len(*arrays: np.ndarray) -> None:
    n = len(arrays[0])
    for a in arrays[1:]:
        if len(a) != n:
            raise ValueError("all input arrays must have the same length")


def microprice(bid: Any, ask: Any, bid_size: Any, ask_size: Any) -> np.ndarray:
    """Size-weighted microprice ``(bid*ask_size + ask*bid_size)/(bid_size+ask_size)``."""
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(b, a, bs, az)
    return _rust.tick_microprice(b, a, bs, az)


def order_book_imbalance(bid_size: Any, ask_size: Any) -> np.ndarray:
    """Best-level ``(bid_size - ask_size) / (bid_size + ask_size)`` in [-1, 1]."""
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(bs, az)
    return _rust.tick_obi(bs, az)


def depth_imbalance(bid_sizes: Any, ask_sizes: Any) -> np.ndarray:
    """Cumulative depth imbalance over all supplied levels."""
    bs = np.asarray(bid_sizes, dtype=np.float64)
    az = np.asarray(ask_sizes, dtype=np.float64)
    if bs.ndim == 1:
        bs = bs[:, None]
    if az.ndim == 1:
        az = az[:, None]
    if bs.shape != az.shape or bs.ndim != 2:
        raise ValueError("bid_sizes and ask_sizes must have the same (n, levels) shape")
    return _rust.tick_depth_imbalance(np.ascontiguousarray(bs), np.ascontiguousarray(az))


def order_flow_imbalance(bid: Any, ask: Any, bid_size: Any, ask_size: Any) -> np.ndarray:
    """Best-level order flow imbalance (OFI) from consecutive quote updates."""
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(b, a, bs, az)
    return _rust.tick_ofi(b, a, bs, az)


def trade_flow_imbalance(trade_size: Any, trade_side: Any, window: int = 100) -> np.ndarray:
    """Rolling signed volume / total volume over ``window`` trade events."""
    sz = _as_1d(trade_size, "trade_size")
    side = _as_1d(trade_side, "trade_side")
    _same_len(sz, side)
    if int(window) < 1:
        raise ValueError("window must be >= 1")
    return _rust.tick_trade_flow_imbalance(sz, side, int(window))


def trade_delta(trade_size: Any, trade_side: Any) -> np.ndarray:
    """Cumulative signed trade volume (buyer-initiated positive)."""
    sz = _as_1d(trade_size, "trade_size")
    side = _as_1d(trade_side, "trade_side")
    _same_len(sz, side)
    return _rust.tick_trade_delta(sz, side)


def spread_ticks(bid: Any, ask: Any, tick_size: float = 0.25) -> np.ndarray:
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    _same_len(b, a)
    return _rust.tick_spread_ticks(b, a, float(tick_size))


def depth_vwap(
    bid_px: Any,
    bid_sz: Any,
    ask_px: Any,
    ask_sz: Any,
    *,
    side: str = "buy",
    contracts: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Volume-weighted execution price and filled quantity for every snapshot."""
    bpx, bsz, apx, asz = _prepare_depth_arrays(bid_px, bid_sz, ask_px, ask_sz)
    n = bpx.shape[0]
    buy = str(side).lower() in ("buy", "bid_ask_buy", "long", "ask")
    px = apx if buy else bpx
    sz = asz if buy else bsz
    return _rust.tick_depth_vwap(px, sz, n, bpx.shape[1], float(contracts), buy)


def l2_features(
    bid_px: Any,
    bid_sz: Any,
    ask_px: Any,
    ask_sz: Any,
    *,
    tick_size: float = 0.25,
    trade_size: Any = None,
    trade_side: Any = None,
    window: int = 100,
) -> dict[str, np.ndarray]:
    """Convenience bundle of L2 orderflow features from snapshot arrays."""
    bpx, bsz, apx, asz = _prepare_depth_arrays(bid_px, bid_sz, ask_px, ask_sz)
    bid = bpx[:, 0]
    ask = apx[:, 0]
    bsz0 = bsz[:, 0]
    asz0 = asz[:, 0]
    mid = 0.5 * (bid + ask)
    mp = microprice(bid, ask, bsz0, asz0)
    out: dict[str, np.ndarray] = {
        "mid": mid,
        "microprice": mp,
        "microprice_dev": mp - mid,
        "spread": ask - bid,
        "spread_ticks": spread_ticks(bid, ask, float(tick_size)),
        "obi": order_book_imbalance(bsz0, asz0),
        "depth_imbalance": depth_imbalance(bsz, asz),
        "ofi": order_flow_imbalance(bid, ask, bsz0, asz0),
    }
    if trade_size is not None and trade_side is not None:
        tsz = _as_1d(trade_size, "trade_size")
        tside = _as_1d(trade_side, "trade_side")
        _same_len(mid, tsz, tside)
        out["trade_imbalance"] = trade_flow_imbalance(tsz, tside, int(window))
        out["cum_delta"] = trade_delta(tsz, tside)
    return out


# --------------------------------------------------------------------------- #
# Orderbook feature helpers
# --------------------------------------------------------------------------- #
def _prepare_depth_arrays(bid_px, bid_sz, ask_px, ask_sz):
    def prep_px(x, name):
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2:
            raise ValueError(f"{name} must be 1-D or 2-D (n, levels)")
        return np.ascontiguousarray(a)

    def prep_sz(x, name, shape):
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2:
            raise ValueError(f"{name} must be 1-D or 2-D (n, levels)")
        if a.shape != shape:
            raise ValueError(f"{name} shape {a.shape} does not match price shape {shape}")
        return np.ascontiguousarray(a)

    bpx = prep_px(bid_px, "bid_px")
    apx = prep_px(ask_px, "ask_px")
    if bpx.shape != apx.shape:
        raise ValueError("bid_px and ask_px must have the same shape")
    bsz = prep_sz(bid_sz, "bid_sz", bpx.shape)
    asz = prep_sz(ask_sz, "ask_sz", bpx.shape)
    return bpx, bsz, apx, asz


# --------------------------------------------------------------------------- #
# Backtest simulator (shared by tick / L2 wrappers)
# --------------------------------------------------------------------------- #
def _normalize_day_end(day_end: Any, n: int, timestamps: Any) -> np.ndarray:
    if n <= 0:
        raise ValueError("at least one event is required")
    if day_end is not None:
        de = np.asarray(day_end, dtype=np.int64).reshape(-1)
        if len(de) == 0:
            de = np.array([n - 1], dtype=np.int64)
        if np.any(de < 0) or np.any(de >= n) or np.any(np.diff(de) <= 0):
            raise ValueError("day_end must be strictly increasing indices in [0, n)")
        if de[-1] != n - 1:
            de = np.append(de, n - 1)
        return np.ascontiguousarray(de, dtype=np.int64)
    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.int64).reshape(-1)
        if len(ts) != n:
            raise ValueError("timestamps length must match event arrays")
        days = ts // 86_400_000_000_000
        changes = np.flatnonzero(days[1:] != days[:-1]) + 1
        ends = np.append(changes, n - 1).astype(np.int64)
        return np.ascontiguousarray(ends, dtype=np.int64)
    return np.array([n - 1], dtype=np.int64)


def _run_simulation(
    bid_px, bid_sz, ask_px, ask_sz,
    long_entry, long_exit, short_entry, short_exit,
    *,
    timestamps=None, day_end=None, tick_size=0.25, contracts=1.0,
    stop_ticks=None, target_ticks=None, slippage_ticks=1, latency_events=0,
    fee_per_side_usd=0.0, multiplier=1.0, init_cash=100_000.0, name="tick",
) -> "TickResult":
    bpx, bsz, apx, asz = _prepare_depth_arrays(bid_px, bid_sz, ask_px, ask_sz)
    n = bpx.shape[0]
    if n == 0:
        raise ValueError("at least one event is required")
    le = np.ascontiguousarray(np.asarray(long_entry, dtype=np.bool_).reshape(-1))
    lx = np.ascontiguousarray(np.asarray(long_exit, dtype=np.bool_).reshape(-1))
    se = np.ascontiguousarray(np.asarray(short_entry, dtype=np.bool_).reshape(-1))
    sx = np.ascontiguousarray(np.asarray(short_exit, dtype=np.bool_).reshape(-1))
    if not (len(le) == len(lx) == len(se) == len(sx) == n):
        raise ValueError("signal arrays must match the event length")
    if not (math.isfinite(float(tick_size)) and float(tick_size) > 0.0):
        raise ValueError("tick_size must be positive")
    if not (math.isfinite(float(init_cash)) and float(init_cash) > 0.0):
        raise ValueError("init_cash must be positive")
    if not (math.isfinite(float(contracts)) and float(contracts) > 0.0):
        raise ValueError("contracts must be positive")
    if int(latency_events) < 0:
        raise ValueError("latency_events must be >= 0")
    st = max(0.0, float(stop_ticks)) if stop_ticks is not None else 0.0
    tg = max(0.0, float(target_ticks)) if target_ticks is not None else 0.0
    de = _normalize_day_end(day_end, n, timestamps)
    out = _rust.tick_simulate_quotes(
        bpx, bsz, apx, asz, n, bpx.shape[1], le, lx, se, sx, de,
        float(tick_size), float(contracts), st, tg, int(slippage_ticks),
        int(latency_events), float(fee_per_side_usd), float(multiplier),
        float(init_cash),
    )
    res = TickResult(
        name=name,
        params={},
        day_eq=out["day_eq"],
        pnls=out["pnls"],
        n_trades=out["n_trades"],
        max_drawdown_pct=out["max_drawdown_pct"],
        max_drawdown_duration_bars=out["max_drawdown_duration_bars"],
        init_cash=float(init_cash),
        n_bars=n,
        trade_arrays={
            "entry_idx": out["entry_idx"],
            "exit_idx": out["exit_idx"],
            "side": out["side"],
            "reason": out["reason"],
            "entry_price": out["entry_price"],
            "exit_price": out["exit_price"],
        },
    )
    res.timestamps = np.asarray(timestamps, dtype=np.int64).reshape(-1) if timestamps is not None else None
    res.day_end = de
    return res


# Use a proper Result subclass after importing Result lazily to avoid circular imports.
def _make_tick_result_class():
    from .strategy import Result

    class _TickResultImpl(Result):
        timestamps: np.ndarray | None = None
        day_end: np.ndarray | None = None

        def trades(self, *, pandas: bool = True):
            r0 = super().trades(pandas=False)
            if self.timestamps is not None and isinstance(r0, list):
                for row in r0:
                    ei = int(row.get("entry_idx", -1))
                    xi = int(row.get("exit_idx", -1))
                    if 0 <= ei < len(self.timestamps):
                        row["entry_ts"] = int(self.timestamps[ei])
                    if 0 <= xi < len(self.timestamps):
                        row["exit_ts"] = int(self.timestamps[xi])
                    if "entry_ts" in row and "exit_ts" in row:
                        row["duration_ns"] = int(row["exit_ts"] - row["entry_ts"])
            if pandas:
                try:
                    import pandas as pd

                    return pd.DataFrame(r0)
                except ImportError:  # pragma: no cover
                    pass
            return r0

    return _TickResultImpl


TickResult = _make_tick_result_class()


def simulate_ticks(
    bid: Any,
    ask: Any,
    long_entry: Any,
    long_exit: Any,
    short_entry: Any,
    short_exit: Any,
    *,
    bid_size: Any = None,
    ask_size: Any = None,
    timestamps: Any = None,
    day_end: Any = None,
    tick_size: float = 0.25,
    contracts: float = 1.0,
    stop_ticks: float | None = None,
    target_ticks: float | None = None,
    slippage_ticks: int = 1,
    latency_events: int = 0,
    fee_per_side_usd: float = 0.0,
    multiplier: float = 1.0,
    init_cash: float = 100_000.0,
    name: str = "ticks",
) -> TickResult:
    """Backtest market entries/exits on quote/tick data (top-of-book fills)."""
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    _same_len(b, a)
    n = len(b)
    if bid_size is None:
        bsz = np.full((n, 1), 1e18, dtype=np.float64)
    else:
        bsz = np.asarray(bid_size, dtype=np.float64)
        if bsz.ndim == 1:
            bsz = bsz[:, None]
    if ask_size is None:
        asz = np.full((n, 1), 1e18, dtype=np.float64)
    else:
        asz = np.asarray(ask_size, dtype=np.float64)
        if asz.ndim == 1:
            asz = asz[:, None]
    return _run_simulation(
        b[:, None], bsz, a[:, None], asz,
        long_entry, long_exit, short_entry, short_exit,
        timestamps=timestamps, day_end=day_end, tick_size=tick_size,
        contracts=contracts, stop_ticks=stop_ticks, target_ticks=target_ticks,
        slippage_ticks=slippage_ticks, latency_events=latency_events,
        fee_per_side_usd=fee_per_side_usd, multiplier=multiplier,
        init_cash=init_cash, name=name,
    )


def simulate_l2(
    bid_px: Any,
    bid_sz: Any,
    ask_px: Any,
    ask_sz: Any,
    long_entry: Any,
    long_exit: Any,
    short_entry: Any,
    short_exit: Any,
    *,
    timestamps: Any = None,
    day_end: Any = None,
    tick_size: float = 0.25,
    contracts: float = 1.0,
    stop_ticks: float | None = None,
    target_ticks: float | None = None,
    slippage_ticks: int = 0,
    latency_events: int = 0,
    fee_per_side_usd: float = 0.0,
    multiplier: float = 1.0,
    init_cash: float = 100_000.0,
    name: str = "l2",
) -> TickResult:
    """Backtest on L2 depth snapshots; market orders sweep multiple levels."""
    return _run_simulation(
        bid_px, bid_sz, ask_px, ask_sz,
        long_entry, long_exit, short_entry, short_exit,
        timestamps=timestamps, day_end=day_end, tick_size=tick_size,
        contracts=contracts, stop_ticks=stop_ticks, target_ticks=target_ticks,
        slippage_ticks=slippage_ticks, latency_events=latency_events,
        fee_per_side_usd=fee_per_side_usd, multiplier=multiplier,
        init_cash=init_cash, name=name,
    )


# --------------------------------------------------------------------------- #
# Data loading helpers (pandas optional)
# --------------------------------------------------------------------------- #
def ticks_from_dataframe(
    df: Any,
    *,
    ts_col: str = "ts_event",
    bid_col: str = "bid_price",
    ask_col: str = "ask_price",
    bid_size_col: str | None = "bid_size",
    ask_size_col: str | None = "ask_size",
) -> dict[str, np.ndarray]:
    """Convert a pandas DataFrame to tick/quote arrays for :func:`simulate_ticks`."""
    if not all(c in df.columns for c in (bid_col, ask_col)):
        raise ValueError(f"dataframe must contain {bid_col!r} and {ask_col!r}")
    out: dict[str, np.ndarray] = {
        "bid": np.asarray(df[bid_col], dtype=np.float64),
        "ask": np.asarray(df[ask_col], dtype=np.float64),
    }
    if ts_col in df.columns:
        out["timestamps"] = np.asarray(df[ts_col], dtype=np.int64)
    if bid_size_col and bid_size_col in df.columns:
        out["bid_size"] = np.asarray(df[bid_size_col], dtype=np.float64)
    if ask_size_col and ask_size_col in df.columns:
        out["ask_size"] = np.asarray(df[ask_size_col], dtype=np.float64)
    return out


def l2_from_dataframe(
    df: Any,
    *,
    ts_col: str = "ts_event",
    levels: int | None = None,
) -> dict[str, np.ndarray]:
    """Convert a snapshot DataFrame into L2 depth arrays.

    Supports either explicit per-level columns
    (``bid_px_0, bid_sz_0, ask_px_0, ask_sz_0, ...``) or top-of-book columns
    (``bid_price/bid_size/ask_price/ask_size`` or ``bid/ask/bid_size/ask_size``).
    """
    def find_col(cands: Iterable[str]) -> str | None:
        for c in cands:
            if c in df.columns:
                return c
        return None

    # discover level columns
    level_cols = []
    l = 0
    while True:
        bp = find_col([f"bid_px_{l}", f"bid_price_{l}", f"bid_price_{l}_usd"])
        bs = find_col([f"bid_sz_{l}", f"bid_size_{l}", f"bid_size_{l}_contracts"])
        ap = find_col([f"ask_px_{l}", f"ask_price_{l}", f"ask_price_{l}_usd"])
        asz = find_col([f"ask_sz_{l}", f"ask_size_{l}", f"ask_size_{l}_contracts"])
        if not (bp and bs and ap and asz):
            break
        level_cols.append((bp, bs, ap, asz))
        l += 1
        if levels is not None and l >= levels:
            break
    if level_cols:
        bp = np.column_stack([np.asarray(df[c[0]], dtype=np.float64) for c in level_cols])
        bs = np.column_stack([np.asarray(df[c[1]], dtype=np.float64) for c in level_cols])
        ap = np.column_stack([np.asarray(df[c[2]], dtype=np.float64) for c in level_cols])
        asz = np.column_stack([np.asarray(df[c[3]], dtype=np.float64) for c in level_cols])
    else:
        bcol = find_col(["bid_price", "bid", "bid_px"])
        acol = find_col(["ask_price", "ask", "ask_px"])
        bscol = find_col(["bid_size", "bid_sz"])
        ascol = find_col(["ask_size", "ask_sz"])
        if not (bcol and acol and bscol and ascol):
            raise ValueError(
                "dataframe must contain per-level bid_px_0/... columns or "
                "bid_price/bid_size/ask_price/ask_size"
            )
        bp = np.asarray(df[bcol], dtype=np.float64)[:, None]
        bs = np.asarray(df[bscol], dtype=np.float64)[:, None]
        ap = np.asarray(df[acol], dtype=np.float64)[:, None]
        asz = np.asarray(df[ascol], dtype=np.float64)[:, None]
    out = {"bid_px": bp, "bid_sz": bs, "ask_px": ap, "ask_sz": asz}
    if ts_col in df.columns:
        out["timestamps"] = np.asarray(df[ts_col], dtype=np.int64)
    return out


def load_ticks(path: str, **kwargs: Any) -> dict[str, np.ndarray]:
    """Read a Parquet/CSV tick file via pandas and return simulator arrays."""
    import pandas as pd  # optional dependency

    p = str(path).lower()
    df = pd.read_parquet(path) if p.endswith(".parquet") else pd.read_csv(path)
    return ticks_from_dataframe(df, **kwargs)


def load_l2(path: str, **kwargs: Any) -> dict[str, np.ndarray]:
    """Read a Parquet/CSV L2 snapshot file via pandas and return depth arrays."""
    import pandas as pd  # optional dependency

    p = str(path).lower()
    df = pd.read_parquet(path) if p.endswith(".parquet") else pd.read_csv(path)
    return l2_from_dataframe(df, **kwargs)
