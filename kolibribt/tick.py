"""Tick, quote and L2 depth orderflow backtesting for KolibriBT.

This module extends KolibriBT beyond OHLCV bars with:

* Numba-jitted orderflow features for top-of-book quotes, trades and L2 depth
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
from ._lazy_numba import njit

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
# Orderflow features (Numba kernels)
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _microprice_nb(bid, ask, bid_size, ask_size):
    n = bid.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        bs = bid_size[i]
        azs = ask_size[i]
        denom = bs + azs
        if denom > 0.0 and math.isfinite(denom):
            out[i] = (bid[i] * azs + ask[i] * bs) / denom
        else:
            out[i] = 0.5 * (bid[i] + ask[i])
    return out


@njit(cache=True, nogil=True)
def _imbalance_nb(bid_size, ask_size):
    n = bid_size.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        bs = bid_size[i]
        azs = ask_size[i]
        denom = bs + azs
        out[i] = (bs - azs) / denom if denom > 0.0 and math.isfinite(denom) else 0.0
    return out


@njit(cache=True, nogil=True)
def _depth_imbalance_nb(bid_sz, ask_sz):
    n = bid_sz.shape[0]
    levels = bid_sz.shape[1]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        bs = 0.0
        azs = 0.0
        for l in range(levels):
            v = bid_sz[i, l]
            if math.isfinite(v) and v > 0.0:
                bs += v
            v = ask_sz[i, l]
            if math.isfinite(v) and v > 0.0:
                azs += v
        denom = bs + azs
        out[i] = (bs - azs) / denom if denom > 0.0 else 0.0
    return out


@njit(cache=True, nogil=True)
def _ofi_nb(bid, ask, bid_size, ask_size):
    """Best-level Order Flow Imbalance (Cont-Kukanov-Stoikov style)."""
    n = bid.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        pb = bid[i - 1]
        pa = ask[i - 1]
        b = bid[i]
        a = ask[i]
        bsz = bid_size[i]
        asz = ask_size[i]
        pbsz = bid_size[i - 1]
        pasz = ask_size[i - 1]
        # bid contribution: positive when bid size improves/refills at same price
        db = 0.0
        if b >= pb:
            db += bsz
        if b <= pb:
            db -= pbsz
        da = 0.0
        if a <= pa:
            da += asz
        if a >= pa:
            da -= pasz
        out[i] = db - da
    return out


@njit(cache=True, nogil=True)
def _trade_delta_nb(trade_size, trade_side):
    n = trade_size.shape[0]
    out = np.empty(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
        s = trade_size[i]
        side = trade_side[i]
        if math.isfinite(s) and s > 0.0:
            if side > 0:
                acc += s
            elif side < 0:
                acc -= s
        out[i] = acc
    return out


@njit(cache=True, nogil=True)
def _trade_flow_imbalance_nb(trade_size, trade_side, window):
    n = trade_size.shape[0]
    out = np.empty(n, dtype=np.float64)
    signed = np.zeros(n, dtype=np.float64)
    total = np.zeros(n, dtype=np.float64)
    for i in range(n):
        s = trade_size[i]
        side = trade_side[i]
        if math.isfinite(s) and s > 0.0:
            total[i] = s
            if side > 0:
                signed[i] = s
            elif side < 0:
                signed[i] = -s
    # prefix sums for O(n) rolling windows
    ps = np.zeros(n + 1, dtype=np.float64)
    pt = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        ps[i + 1] = ps[i] + signed[i]
        pt[i + 1] = pt[i] + total[i]
    w = max(1, int(window))
    for i in range(n):
        lo = i - w + 1
        if lo < 0:
            lo = 0
        denom = pt[i + 1] - pt[lo]
        out[i] = (ps[i + 1] - ps[lo]) / denom if denom > 0.0 else 0.0
    return out


@njit(cache=True, nogil=True)
def _spread_ticks_nb(bid, ask, tick_size):
    n = bid.shape[0]
    out = np.empty(n, dtype=np.float64)
    if tick_size <= 0.0:
        for i in range(n):
            out[i] = 0.0
        return out
    for i in range(n):
        out[i] = (ask[i] - bid[i]) / tick_size
    return out


@njit(cache=True, nogil=True)
def _depth_vwap_nb(px, sz, row, qty):
    """Walk levels of one snapshot; return (vwap, filled_qty)."""
    levels = px.shape[1]
    remaining = float(qty)
    notional = 0.0
    filled = 0.0
    last_px = 0.0
    for l in range(levels):
        p = px[row, l]
        s = sz[row, l]
        if not (math.isfinite(p) and p > 0.0):
            continue
        last_px = p
        if not (math.isfinite(s) and s > 0.0):
            continue
        take = s if s < remaining else remaining
        if take <= 0.0:
            continue
        notional += take * p
        filled += take
        remaining -= take
        if remaining <= 1e-12:
            break
    if remaining > 1e-12 and last_px > 0.0:
        notional += remaining * last_px
        filled += remaining
        remaining = 0.0
    if filled > 0.0:
        return notional / filled, filled
    return 0.0, 0.0


# --------------------------------------------------------------------------- #
# Public feature wrappers
# --------------------------------------------------------------------------- #
def _as_1d(x: Any, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return a


def _same_len(*arrays: np.ndarray) -> None:
    n = len(arrays[0])
    for a in arrays[1:]:
        if len(a) != n:
            raise ValueError("all input arrays must have the same length")


def _use_rust() -> bool:
    return _rust.backend() == "rust" and _rust.tick_opt_available()


def microprice(bid: Any, ask: Any, bid_size: Any, ask_size: Any) -> np.ndarray:
    """Size-weighted microprice ``(bid*ask_size + ask*bid_size)/(bid_size+ask_size)``."""
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(b, a, bs, az)
    if _use_rust():
        return _rust.tick_microprice(b, a, bs, az)
    return _microprice_nb(b, a, bs, az)


def order_book_imbalance(bid_size: Any, ask_size: Any) -> np.ndarray:
    """Best-level ``(bid_size - ask_size) / (bid_size + ask_size)`` in [-1, 1]."""
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(bs, az)
    if _use_rust():
        return _rust.tick_obi(bs, az)
    return _imbalance_nb(bs, az)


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
    bs = np.ascontiguousarray(bs)
    az = np.ascontiguousarray(az)
    if _use_rust():
        return _rust.tick_depth_imbalance(bs, az)
    return _depth_imbalance_nb(bs, az)


def order_flow_imbalance(bid: Any, ask: Any, bid_size: Any, ask_size: Any) -> np.ndarray:
    """Best-level order flow imbalance (OFI) from consecutive quote updates."""
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    bs = _as_1d(bid_size, "bid_size")
    az = _as_1d(ask_size, "ask_size")
    _same_len(b, a, bs, az)
    if _use_rust():
        return _rust.tick_ofi(b, a, bs, az)
    return _ofi_nb(b, a, bs, az)


def trade_flow_imbalance(
    trade_size: Any, trade_side: Any, window: int = 100
) -> np.ndarray:
    """Rolling signed volume / total volume over ``window`` trade events.

    ``trade_side`` is +1 for buyer-initiated, -1 for seller-initiated (0/trades
    with invalid size are ignored in the numerator/denominator).
    """
    sz = _as_1d(trade_size, "trade_size")
    side = _as_1d(trade_side, "trade_side")
    _same_len(sz, side)
    if int(window) < 1:
        raise ValueError("window must be >= 1")
    if _use_rust():
        return _rust.tick_trade_flow_imbalance(sz, side, int(window))
    return _trade_flow_imbalance_nb(sz, side, int(window))


def trade_delta(trade_size: Any, trade_side: Any) -> np.ndarray:
    """Cumulative signed trade volume (buyer-initiated positive)."""
    sz = _as_1d(trade_size, "trade_size")
    side = _as_1d(trade_side, "trade_side")
    _same_len(sz, side)
    if _use_rust():
        return _rust.tick_trade_delta(sz, side)
    return _trade_delta_nb(sz, side)


def spread_ticks(bid: Any, ask: Any, tick_size: float = 0.25) -> np.ndarray:
    b = _as_1d(bid, "bid")
    a = _as_1d(ask, "ask")
    _same_len(b, a)
    if _use_rust():
        return _rust.tick_spread_ticks(b, a, float(tick_size))
    return _spread_ticks_nb(b, a, float(tick_size))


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
    out_px = np.empty(n, dtype=np.float64)
    out_fill = np.empty(n, dtype=np.float64)
    buy = str(side).lower() in ("buy", "bid_ask_buy", "long", "ask")
    px = apx if buy else bpx
    sz = asz if buy else bsz
    if _use_rust():
        return _rust.tick_depth_vwap(px, sz, n, bpx.shape[1], float(contracts), buy)
    for i in range(n):
        p, f = _depth_vwap_nb(px, sz, i, float(contracts))
        out_px[i] = p
        out_fill[i] = f
    return out_px, out_fill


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
    """Convenience bundle of L2 orderflow features from snapshot arrays.

    Arrays may be 1-D top-of-book or 2-D ``(n_events, levels)`` depth snapshots.
    ``microprice_dev`` is ``microprice - mid`` (in price units); divide by
    ``tick_size`` for tick units.
    """
    bpx, bsz, apx, asz = _prepare_depth_arrays(bid_px, bid_sz, ask_px, ask_sz)
    bid = bpx[:, 0]
    ask = apx[:, 0]
    bsz0 = bsz[:, 0]
    asz0 = asz[:, 0]
    mid = 0.5 * (bid + ask)
    mp = _microprice_nb(bid, ask, bsz0, asz0)
    out: dict[str, np.ndarray] = {
        "mid": mid,
        "microprice": mp,
        "microprice_dev": mp - mid,
        "spread": ask - bid,
        "spread_ticks": _spread_ticks_nb(bid, ask, float(tick_size)),
        "obi": _imbalance_nb(bsz0, asz0),
        "depth_imbalance": _depth_imbalance_nb(bsz, asz),
        "ofi": _ofi_nb(bid, ask, bsz0, asz0),
    }
    if trade_size is not None and trade_side is not None:
        tsz = _as_1d(trade_size, "trade_size")
        tside = _as_1d(trade_side, "trade_side")
        _same_len(mid, tsz, tside)
        out["trade_imbalance"] = _trade_flow_imbalance_nb(tsz, tside, int(window))
        out["cum_delta"] = _trade_delta_nb(tsz, tside)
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
@njit(cache=True, nogil=True)
def _simulate_quotes_nb(
    bid_px,
    bid_sz,
    ask_px,
    ask_sz,
    le,
    lx,
    se,
    sx,
    day_end,
    tick_size,
    contracts,
    stop_ticks,
    target_ticks,
    slippage_ticks,
    latency_events,
    fee_per_side_usd,
    multiplier,
    init_cash,
    out_day_eq,
    out_pnls,
    out_entry_idx,
    out_exit_idx,
    out_side,
    out_reason,
    out_entry_px,
    out_exit_px,
):
    n = bid_px.shape[0]
    nd = day_end.shape[0]
    # trade buffers
    nt = 0
    max_trades = n // 2 + 4
    # state
    cash = float(init_cash)
    peak = float(init_cash)
    max_dd = 0.0
    max_dd_dur = 0
    peak_i = 0
    day_k = 0
    pos = 0
    entry_px = 0.0
    entry_idx = -1
    entry_fee = 0.0
    stop_px = 0.0
    target_px = 0.0
    pending_dir = 0
    pending_at = -1
    pending_exit = False
    pending_exit_at = -1
    qty = float(contracts)
    abs_contracts = abs(qty)
    slip = float(slippage_ticks) * float(tick_size)
    last_mid = 0.5 * (bid_px[0, 0] + ask_px[0, 0])

    for i in range(n):
        bid0 = bid_px[i, 0]
        ask0 = ask_px[i, 0]
        if math.isfinite(bid0) and math.isfinite(ask0) and bid0 > 0.0 and ask0 > 0.0:
            last_mid = 0.5 * (bid0 + ask0)
        exited_bracket = False
        filled_this_event = False

        # 1) pending entry fill
        if pending_dir != 0 and pending_at == i:
            if pending_dir > 0:
                p, _f = _depth_vwap_nb(ask_px, ask_sz, i, qty)
                if p > 0.0:
                    fill = p + slip
                else:
                    fill = ask0 + slip
            else:
                p, _f = _depth_vwap_nb(bid_px, bid_sz, i, qty)
                if p > 0.0:
                    fill = p - slip
                else:
                    fill = bid0 - slip
            pos = pending_dir
            entry_px = fill
            entry_idx = i
            pending_dir = 0
            pending_at = -1
            entry_fee = float(fee_per_side_usd) * abs_contracts
            cash -= entry_fee
            if stop_ticks > 0.0:
                stop_px = fill - stop_ticks * tick_size if pos > 0 else fill + stop_ticks * tick_size
            else:
                stop_px = 0.0
            if target_ticks > 0.0:
                target_px = fill + target_ticks * tick_size if pos > 0 else fill - target_ticks * tick_size
            else:
                target_px = 0.0
            filled_this_event = True

        # 2) pending exit fill (signal exit)
        elif pending_exit and pending_exit_at == i and pos != 0:
            if pos > 0:
                p, _f = _depth_vwap_nb(bid_px, bid_sz, i, abs(qty))
                fill = (p - slip) if p > 0.0 else (bid0 - slip)
            else:
                p, _f = _depth_vwap_nb(ask_px, ask_sz, i, abs(qty))
                fill = (p + slip) if p > 0.0 else (ask0 + slip)
            exit_fee = float(fee_per_side_usd) * abs_contracts
            gross = (fill - entry_px) * pos * multiplier * abs_contracts
            cash += gross - exit_fee
            out_entry_idx[nt] = entry_idx
            out_exit_idx[nt] = i
            out_side[nt] = pos
            out_reason[nt] = 3  # signal
            out_entry_px[nt] = entry_px
            out_exit_px[nt] = fill
            out_pnls[nt] = gross - entry_fee - exit_fee
            nt += 1
            pos = 0
            pending_exit = False
            pending_exit_at = -1
            filled_this_event = True

        # 3) bracket stop / target on existing position (not on entry event)
        if pos != 0 and i > entry_idx and not filled_this_event:
            if pos > 0:
                if stop_ticks > 0.0 and bid0 <= stop_px:
                    fill = bid0 - slip
                    reason = 1
                elif target_ticks > 0.0 and bid0 >= target_px:
                    fill = target_px
                    reason = 2
                else:
                    fill = 0.0
                    reason = 0
            else:
                if stop_ticks > 0.0 and ask0 >= stop_px:
                    fill = ask0 + slip
                    reason = 1
                elif target_ticks > 0.0 and ask0 <= target_px:
                    fill = target_px
                    reason = 2
                else:
                    fill = 0.0
                    reason = 0
            if reason != 0:
                exit_fee = float(fee_per_side_usd) * abs_contracts
                gross = (fill - entry_px) * pos * multiplier * abs_contracts
                cash += gross - exit_fee
                out_entry_idx[nt] = entry_idx
                out_exit_idx[nt] = i
                out_side[nt] = pos
                out_reason[nt] = reason
                out_entry_px[nt] = entry_px
                out_exit_px[nt] = fill
                out_pnls[nt] = gross - entry_fee - exit_fee
                nt += 1
                pos = 0
                pending_exit = False
                pending_exit_at = -1
                exited_bracket = True

        # 4) evaluate signals at event close (no signal on bracket-exit event)
        if pos == 0 and pending_dir == 0 and not exited_bracket:
            if le[i] and not se[i]:
                pending_dir = 1
                pending_at = i + 1 + int(latency_events)
            elif se[i] and not le[i]:
                pending_dir = -1
                pending_at = i + 1 + int(latency_events)
        elif pos != 0 and not pending_exit and not exited_bracket:
            if (pos > 0 and lx[i]) or (pos < 0 and sx[i]):
                pending_exit = True
                pending_exit_at = i + 1 + int(latency_events)

        # 5) mark equity at mid
        eq = cash
        if pos != 0:
            eq += (last_mid - entry_px) * pos * multiplier * abs_contracts
        if eq > peak:
            peak = eq
            peak_i = i
        else:
            dd = (peak - eq) / peak * 100.0 if peak > 0.0 else 0.0
            if dd > max_dd:
                max_dd = dd
            dur = i - peak_i
            if dur > max_dd_dur:
                max_dd_dur = dur
        if day_k < nd and i == day_end[day_k]:
            out_day_eq[day_k] = eq / init_cash
            day_k += 1

    # end-of-data synthetic close at last mid, exit fee only
    if pos != 0:
        exit_fee = float(fee_per_side_usd) * abs_contracts
        gross = (last_mid - entry_px) * pos * multiplier * abs_contracts
        cash += gross - exit_fee
        out_entry_idx[nt] = entry_idx
        out_exit_idx[nt] = n - 1
        out_side[nt] = pos
        out_reason[nt] = 5  # end_of_data
        out_entry_px[nt] = entry_px
        out_exit_px[nt] = last_mid
        out_pnls[nt] = gross - entry_fee - exit_fee
        nt += 1
        pos = 0
        eq = cash
        if eq > peak:
            peak = eq
            peak_i = n - 1
        else:
            dd = (peak - eq) / peak * 100.0 if peak > 0.0 else 0.0
            if dd > max_dd:
                max_dd = dd
        if nd > 0 and day_end[nd - 1] == n - 1:
            out_day_eq[nd - 1] = eq / init_cash
    return nt, float(max_dd), int(max_dd_dur)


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
    max_trades = n // 2 + 4
    if _use_rust():
        out = _rust.tick_simulate_quotes(
            bpx, bsz, apx, asz, n, bpx.shape[1], le, lx, se, sx, de,
            float(tick_size), float(contracts), st, tg, int(slippage_ticks),
            int(latency_events), float(fee_per_side_usd), float(multiplier),
            float(init_cash),
        )
        nt = out["n_trades"]
        mdd = out["max_drawdown_pct"]
        mdur = out["max_drawdown_duration_bars"]
        out_day_eq = out["day_eq"]
        out_pnls = out["pnls"]
        out_entry_idx = out["entry_idx"]
        out_exit_idx = out["exit_idx"]
        out_side = out["side"]
        out_reason = out["reason"]
        out_entry_px = out["entry_price"]
        out_exit_px = out["exit_price"]
    else:
        out_pnls = np.empty(max_trades, dtype=np.float64)
        out_entry_idx = np.empty(max_trades, dtype=np.int64)
        out_exit_idx = np.empty(max_trades, dtype=np.int64)
        out_side = np.empty(max_trades, dtype=np.int64)
        out_reason = np.empty(max_trades, dtype=np.int64)
        out_entry_px = np.empty(max_trades, dtype=np.float64)
        out_exit_px = np.empty(max_trades, dtype=np.float64)
        out_day_eq = np.empty(len(de), dtype=np.float64)
        nt, mdd, mdur = _simulate_quotes_nb(
            bpx, bsz, apx, asz, le, lx, se, sx, de,
            float(tick_size), float(contracts), st, tg, int(slippage_ticks),
            int(latency_events), float(fee_per_side_usd), float(multiplier),
            float(init_cash), out_day_eq, out_pnls, out_entry_idx, out_exit_idx,
            out_side, out_reason, out_entry_px, out_exit_px,
        )
        out_pnls = out_pnls[:nt]
        out_entry_idx = out_entry_idx[:nt]
        out_exit_idx = out_exit_idx[:nt]
        out_side = out_side[:nt]
        out_reason = out_reason[:nt]
        out_entry_px = out_entry_px[:nt]
        out_exit_px = out_exit_px[:nt]
    # Make the run inspectable as a normal Result (stats/trades/equity/export)
    res = TickResult(
        name=name,
        params={},
        day_eq=out_day_eq,
        pnls=out_pnls,
        n_trades=nt,
        max_drawdown_pct=mdd,
        max_drawdown_duration_bars=mdur,
        init_cash=float(init_cash),
        n_bars=n,
        trade_arrays={
            "entry_idx": out_entry_idx,
            "exit_idx": out_exit_idx,
            "side": out_side,
            "reason": out_reason,
            "entry_price": out_entry_px,
            "exit_price": out_exit_px,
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
