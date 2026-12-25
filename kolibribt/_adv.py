"""Advanced bar-by-bar kernel: trade log, trailing/breakeven stops, time exits
and position-sizing modes. Defaults reproduce ``simulate_fast_bits_nb`` exactly.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from ._fast import _next_set_bit

__all__ = ["simulate_advanced_nb", "simulate_advanced"]

REASON_STOP = 1
REASON_TP = 2
REASON_SIGNAL = 3
REASON_TIME = 4
REASON_END = 5

SIZE_FIXED = 0
SIZE_RISK = 1
SIZE_NOTIONAL = 2
SIZE_LEVERAGE = 3


@njit(cache=True, nogil=True)
def simulate_advanced_nb(
    open_a,
    high_a,
    low_a,
    close_a,
    long_bits,
    short_bits,
    xl_bits,
    xs_bits,
    day_end,
    contracts_arg,
    sl_stop,
    tp_stop,
    fee_frac,
    slip_frac,
    init_cash,
    trail_frac,
    be_trigger_frac,
    max_bars,
    sizing_mode,
    size_value,
    record_trades,
    max_trades,
):
    n = close_a.shape[0]
    nd = day_end.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    pnls = np.empty(max_trades if max_trades > 0 else 1, dtype=np.float64)
    if record_trades:
        tr_entry = np.empty(max_trades, dtype=np.int64)
        tr_exit = np.empty(max_trades, dtype=np.int64)
        tr_epx = np.empty(max_trades, dtype=np.float64)
        tr_xpx = np.empty(max_trades, dtype=np.float64)
        tr_side = np.empty(max_trades, dtype=np.int8)
        tr_reason = np.empty(max_trades, dtype=np.int8)
    else:
        tr_entry = np.empty(1, dtype=np.int64)
        tr_exit = np.empty(1, dtype=np.int64)
        tr_epx = np.empty(1, dtype=np.float64)
        tr_xpx = np.empty(1, dtype=np.float64)
        tr_side = np.empty(1, dtype=np.int8)
        tr_reason = np.empty(1, dtype=np.int8)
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

        oj = open_a[g]
        if direction > 0:
            entry = oj * (1.0 + slip_frac)
            stop = entry * (1.0 - sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 + tp_stop) if tp_stop > 0.0 else 0.0
        else:
            entry = oj * (1.0 - slip_frac)
            stop = entry * (1.0 + sl_stop) if sl_stop > 0.0 else 0.0
            tp = entry * (1.0 - tp_stop) if tp_stop > 0.0 else 0.0

        if sizing_mode == 1:
            if sl_stop > 0.0:
                c_trade = (size_value * float(init_cash)) / (sl_stop * entry)
            else:
                c_trade = float(contracts_arg)
        elif sizing_mode == 2:
            c_trade = size_value / entry
        elif sizing_mode == 3:
            c_trade = size_value * float(init_cash) / entry
        else:
            c_trade = float(contracts_arg)
        if c_trade <= 0.0:
            c_trade = float(contracts_arg)
        entry_fee = entry * c_trade * fee_frac
        pos = direction
        peak_px = entry + (peak_eq - cash + entry_fee) / c_trade if pos > 0 else entry - (peak_eq - cash + entry_fee) / c_trade
        trough_px = np.inf if pos > 0 else -np.inf
        best_px = entry
        j = g
        exit_pending = False

        while True:
            if exit_pending:
                oj2 = open_a[j]
                if pos > 0:
                    ex = oj2 * (1.0 - slip_frac)
                    gross = (ex - entry) * c_trade
                else:
                    ex = oj2 * (1.0 + slip_frac)
                    gross = (entry - ex) * c_trade
                p = gross - ex * c_trade * fee_frac - entry_fee
                cash += p
                if record_trades:
                    pnls[nt] = p
                    tr_entry[nt] = g
                    tr_exit[nt] = j
                    tr_epx[nt] = entry
                    tr_xpx[nt] = ex
                    tr_side[nt] = pos
                    tr_reason[nt] = REASON_SIGNAL
                else:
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

            # time exit at bar open
            if max_bars > 0 and (j - g) >= max_bars:
                oj3 = open_a[j]
                if pos > 0:
                    ex = oj3 * (1.0 - slip_frac)
                    gross = (ex - entry) * c_trade
                else:
                    ex = oj3 * (1.0 + slip_frac)
                    gross = (entry - ex) * c_trade
                p = gross - ex * c_trade * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                if record_trades:
                    tr_entry[nt] = g
                    tr_exit[nt] = j
                    tr_epx[nt] = entry
                    tr_xpx[nt] = ex
                    tr_side[nt] = pos
                    tr_reason[nt] = REASON_TIME
                nt += 1
                last_eq = cash
                if j == next_de:
                    day_eq[day_k] = last_eq
                    day_k += 1
                    next_de = day_end[day_k] if day_k < nd else n
                pos = 0
                i = j
                break

            oo = open_a[j]
            hh = high_a[j]
            ll = low_a[j]
            hit = False
            is_stop = False
            hit_px = 0.0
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
            if hit:
                if pos > 0:
                    ex = hit_px * (1.0 - slip_frac) if is_stop else hit_px
                    gross = (ex - entry) * c_trade
                else:
                    ex = hit_px * (1.0 + slip_frac) if is_stop else hit_px
                    gross = (entry - ex) * c_trade
                p = gross - ex * c_trade * fee_frac - entry_fee
                cash += p
                pnls[nt] = p
                if record_trades:
                    tr_entry[nt] = g
                    tr_exit[nt] = j
                    tr_epx[nt] = entry
                    tr_xpx[nt] = ex
                    tr_side[nt] = pos
                    tr_reason[nt] = REASON_STOP if is_stop else REASON_TP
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

            # mark-to-market close
            cj = close_a[j]
            if pos > 0:
                if cj >= peak_px:
                    peak_eq = cash + c_trade * (cj - entry) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = np.inf
                else:
                    if cj < trough_px:
                        trough_px = cj
                        dd = (cash + c_trade * (cj - entry) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + c_trade * (cj - entry) - entry_fee
                    had_sample = True
            else:
                if cj <= peak_px:
                    peak_eq = cash + c_trade * (entry - cj) - entry_fee
                    peak_px = cj
                    peak_bar = j
                    trough_px = -np.inf
                else:
                    if cj > trough_px:
                        trough_px = cj
                        dd = (cash + c_trade * (entry - cj) - entry_fee) / peak_eq - 1.0
                        if dd < -max_dd_pct / 100.0:
                            max_dd_pct = -dd * 100.0
                    dur = j - peak_bar
                    if dur > max_dur:
                        max_dur = dur
                    last_sample_eq = cash + c_trade * (entry - cj) - entry_fee
                    had_sample = True
            if j == next_de:
                if pos > 0:
                    last_eq = cash + c_trade * (cj - entry) - entry_fee
                else:
                    last_eq = cash + c_trade * (entry - cj) - entry_fee
                day_eq[day_k] = last_eq
                day_k += 1
                next_de = day_end[day_k] if day_k < nd else n

            # exit signal at this close -> fill next open
            if pos > 0:
                if xl_c < j:
                    xl_c = _next_set_bit(xl_bits, n, j)
                if xl_c == j:
                    exit_pending = True
            else:
                if xs_c < j:
                    xs_c = _next_set_bit(xs_bits, n, j)
                if xs_c == j:
                    exit_pending = True

            # trailing stop / breakeven update (active from next bar)
            if trail_frac > 0.0:
                if pos > 0:
                    if hh > best_px:
                        best_px = hh
                    ns = best_px * (1.0 - trail_frac)
                    if stop <= 0.0 or ns > stop:
                        stop = ns
                else:
                    if ll < best_px:
                        best_px = ll
                    ns = best_px * (1.0 + trail_frac)
                    if stop <= 0.0 or ns < stop:
                        stop = ns
            if be_trigger_frac > 0.0:
                if pos > 0:
                    if hh >= entry * (1.0 + be_trigger_frac):
                        if stop <= 0.0 or stop < entry:
                            stop = entry
                else:
                    if ll <= entry * (1.0 - be_trigger_frac):
                        if stop <= 0.0 or stop > entry:
                            stop = entry

            j += 1
            if j >= n:
                cj2 = close_a[n - 1]
                if pos > 0:
                    gross = (cj2 - entry) * c_trade
                else:
                    gross = (entry - cj2) * c_trade
                # reference semantics: end-of-data closing trade carries the exit fee only
                p = gross - cj2 * c_trade * fee_frac
                pnls[nt] = p
                if record_trades:
                    tr_entry[nt] = g
                    tr_exit[nt] = n - 1
                    tr_epx[nt] = entry
                    tr_xpx[nt] = cj2
                    tr_side[nt] = pos
                    tr_reason[nt] = REASON_END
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

    if record_trades:
        return (
            day_eq, pnls[:nt], tr_entry[:nt], tr_exit[:nt], tr_epx[:nt],
            tr_xpx[:nt], tr_side[:nt], tr_reason[:nt], nt, max_dd_pct, max_dur,
        )
    return (
        day_eq, pnls[:nt], tr_entry[:0], tr_exit[:0], tr_epx[:0],
        tr_xpx[:0], tr_side[:0], tr_reason[:0], nt, max_dd_pct, max_dur,
    )


def _count_entry_bits(bits: np.ndarray) -> int:
    raw = np.ascontiguousarray(bits).view(np.uint8)
    return int(np.unpackbits(raw).sum())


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
    record_trades: bool = True,
) -> dict[str, Any]:
    """Run the advanced kernel; returns dict with day_eq, pnls, trade records, DD."""
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    if o.shape[0] != n or h.shape[0] != n or l.shape[0] != n:
        raise ValueError("price arrays must have the same length")
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    mode_map = {"fixed": SIZE_FIXED, "risk": SIZE_RISK, "notional": SIZE_NOTIONAL, "leverage": SIZE_LEVERAGE}
    if sizing_mode not in mode_map:
        raise ValueError(f"unknown sizing_mode {sizing_mode!r}")
    smode = mode_map[sizing_mode]
    if size_value is None:
        size_value = float(contracts)
    # trades <= number of entry signal bits; pnls always needs this capacity
    max_trades = max(2, _count_entry_bits(long_bits) + _count_entry_bits(short_bits) + 2)
    res = simulate_advanced_nb(
        o, h, l, c,
        np.ascontiguousarray(long_bits, dtype=np.uint64),
        np.ascontiguousarray(short_bits, dtype=np.uint64),
        np.ascontiguousarray(exit_long_bits, dtype=np.uint64),
        np.ascontiguousarray(exit_short_bits, dtype=np.uint64),
        de, float(contracts), float(sl_stop), float(tp_stop),
        float(fees_frac), float(slip_frac), float(init_cash),
        float(trail_frac), float(be_trigger_frac), int(max_bars),
        int(smode), float(size_value), 1 if record_trades else 0, int(max_trades),
    )
    (day_eq, pnls, tr_entry, tr_exit, tr_epx, tr_xpx, tr_side, tr_reason, nt, mdd, mdur) = res
    return {
        "day_eq": day_eq,
        "pnls": pnls,
        "entry_idx": tr_entry,
        "exit_idx": tr_exit,
        "entry_price": tr_epx,
        "exit_price": tr_xpx,
        "side": tr_side,
        "reason": tr_reason,
        "n_trades": int(nt),
        "max_drawdown_pct": float(mdd),
        "max_drawdown_duration_bars": int(mdur),
    }
