"""Advanced native bar kernel: trade log, trailing/breakeven stops, time exits,
position-sizing modes, limit/stop entry orders and partial take-profit.

All execution happens in the Rust core; Python only validates/normalises the
inputs and converts the result to a dict.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import _rust

__all__ = ["simulate_advanced"]

REASON_STOP = 1
REASON_TP = 2
REASON_SIGNAL = 3
REASON_TIME = 4
REASON_END = 5
REASON_PARTIAL = 6

SIZE_FIXED = 0
SIZE_RISK = 1
SIZE_NOTIONAL = 2
SIZE_LEVERAGE = 3

ORDER_MARKET = 0
ORDER_LIMIT = 1
ORDER_STOP = 2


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
    """Run the advanced Rust kernel; returns day_eq, pnls, trade records, DD."""
    if sizing_mode not in ("fixed", "risk", "notional", "leverage"):
        raise ValueError(f"unknown sizing_mode {sizing_mode!r}")
    if entry_order_type not in ("market", "limit", "stop"):
        raise ValueError(f"unknown entry_order_type {entry_order_type!r}")
    if partial_frac < 0.0 or partial_frac >= 1.0:
        raise ValueError("partial_frac must be in [0, 1)")
    if size_value is None:
        size_value = float(contracts)
    return _rust.simulate_advanced(
        open_=open_, high=high, low=low, close=close,
        long_bits=long_bits, short_bits=short_bits,
        exit_long_bits=exit_long_bits, exit_short_bits=exit_short_bits,
        day_end=day_end, contracts=contracts, sl_stop=sl_stop, tp_stop=tp_stop,
        fees_frac=fees_frac, slip_frac=slip_frac, init_cash=init_cash,
        trail_frac=trail_frac, be_trigger_frac=be_trigger_frac, max_bars=max_bars,
        sizing_mode=sizing_mode, size_value=size_value,
        entry_order_type=entry_order_type, entry_offset_frac=entry_offset_frac,
        entry_ttl_bars=entry_ttl_bars, partial_frac=partial_frac,
        tp2_frac=tp2_frac, record_trades=record_trades,
    )
