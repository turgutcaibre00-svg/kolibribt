"""KolibriBT core: Nautilus-like bar simulation, event-sparse and numba-jitted.

Semantics (identical to orderflow's vectorbt order-function reference, see
``bar_sim.py``):

1. signals are evaluated at the bar close and executed at the NEXT bar's open
   (long entry fills at open*(1+slip), short entry at open*(1-slip));
2. TP/SL protection orders are active from the entry bar's open (stop-market:
   gap-aware fill + slippage; take-profit: gap-aware limit fill, no slippage);
   if both stop and target are touched inside one bar, the stop is assumed hit
   first (conservative);
3. an exit signal (long_exit while long / short_exit while short) is evaluated
   at the bar close and filled at the next open;
4. on the bar where a TP/SL exit happens, signals are NOT evaluated; on a bar
   where a pending signal exit fills, the same bar's close is evaluated again;
5. an open position at the last bar is closed at the last close (exit fee only),
   matching vectorbt's closing trade record;
6. fees are ``abs(size) * price * fee_frac`` per fill; slippage shifts the fill
   price.

The engine is *event-sparse*: bars where the book is flat and no entry signal
exists are never visited. Only in-market bars (where TP/SL must be checked) and
signal bars are walked, so a strategy that trades a few times a day over 4M
one-second bars only visits a tiny fraction of them.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from ._lazy_numba import njit

__all__ = [
    "prepare_signals",
    "simulate_sparse_nb",
    "simulate",
]


def prepare_signals(
    long_entry: np.ndarray,
    long_exit: np.ndarray,
    short_entry: np.ndarray,
    short_exit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert four boolean signal arrays into sorted sparse index lists.

    Returns `(long_bars, short_bars, xl_bar, xs_bar)`. A bar where both
    `long_entry` and `short_entry` are true is ignored (the reference
    engine enters neither direction there).
    """
    le = np.asarray(long_entry, dtype=np.bool_).reshape(-1)
    lx = np.asarray(long_exit, dtype=np.bool_).reshape(-1)
    se = np.asarray(short_entry, dtype=np.bool_).reshape(-1)
    sx = np.asarray(short_exit, dtype=np.bool_).reshape(-1)
    n = le.shape[0]
    if lx.shape[0] != n or se.shape[0] != n or sx.shape[0] != n:
        raise ValueError("all signal arrays must have the same length")
    long_bars = np.flatnonzero(le & ~se)
    short_bars = np.flatnonzero(se & ~le)
    xl_bar = np.flatnonzero(lx)
    xs_bar = np.flatnonzero(sx)
    return long_bars, short_bars, xl_bar, xs_bar


@njit(cache=True, nogil=True)
def simulate_sparse_nb(
    open_a,
    high_a,
    low_a,
    close_a,
    e_long,
    e_short,
    xl_bar,
    xs_bar,
    day_end,
    contracts,
    sl_stop,
    tp_stop,
    fee_frac,
    slip_frac,
    init_cash,
):
    """Event-sparse Nautilus-like bar simulation.

    Parameters
    ----------
    open_a, high_a, low_a, close_a : float64[:]
        Bar prices (contiguous).
    e_long, e_short, xl_bar, xs_bar : sparse signal index lists from
        :func:`prepare_signals`.
    day_end : int64[:]
        Bar indices of trading-day ends (inclusive, ascending). Daily equity is
        sampled exactly at these bars.
    contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash : scalars

    Returns
    -------
    day_eq : float64[:]
        Equity at each day end (same length as ``day_end``).
    im_eq : float64[:]
        Equity at every visited in-market bar close (plus final settlement
        values). Flat stretches are constant and therefore omitted; max
        drawdown over the full bar-by-bar equity curve equals max drawdown over
        ``im_eq`` (flat values never create or deepen a drawdown).
    pnls : float64[:]
        Net PnL of each closed trade.
    n_trades : int
    """
    n = close_a.shape[0]
    nd = day_end.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    # Upper bound on visited bars: every in-market bar, worst case all bars.
    im_eq = np.empty(n + 1, dtype=np.float64)
    im_idx = np.empty(n + 1, dtype=np.int64)
    # Plus a trailing settlement value per trade (at most n//2 + 1 trades).
    pnls = np.empty(n // 2 + 2, dtype=np.float64)
    nt = 0
    im_cnt = 0

    cash = float(init_cash)
    last_eq = float(init_cash)
    day_k = 0

    nle = e_long.shape[0]
    nse = e_short.shape[0]
    nxl = xl_bar.shape[0]
    nxs = xs_bar.shape[0]
    pl = 0
    ps = 0
    xli = 0
    xsi = 0
    i = 0

    hit_px = 0.0
    hit = False
    is_stop = False
    pos = 0
    finished = False
    entry = 0.0
    entry_fee = 0.0
    stop = 0.0
    tp = 0.0

    while not finished:
        # ---- flat: jump straight to the next entry-signal bar >= i ----
        while pl < nle and e_long[pl] < i:
            pl += 1
        while ps < nse and e_short[ps] < i:
            ps += 1
        if pl >= nle and ps >= nse:
            break
        if ps >= nse or (pl < nle and e_long[pl] < e_short[ps]):
            e = e_long[pl]
            direction = 1
            pl += 1
        else:
            e = e_short[ps]
            direction = -1
            ps += 1
        g = e + 1
        if g >= n:
            break

        # Day ends strictly before the entry bar keep the flat equity value.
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
        exit_pending = False
        j = g

        # ---- in-market loop: TP/SL are checked on every bar ----
        while True:
            if exit_pending:
                # Signal exit submitted at the previous close: fill at this open.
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
                # The exit bar's close is evaluated again: a signal at bar j
                # can start a new entry at j+1 (handled by the flat branch).
                i = j
                break

            oo = open_a[j]
            hh = high_a[j]
            ll = low_a[j]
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
                    hit = False
            else:
                if stop > 0.0 and hh >= stop:
                    hit = True
                    is_stop = True
                    hit_px = oo if oo > stop else stop
                elif tp > 0.0 and ll <= tp:
                    hit = True
                    is_stop = False
                    hit_px = oo if oo < tp else tp
                else:
                    hit = False

            if hit:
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
                im_eq[im_cnt] = cash
                im_idx[im_cnt] = j
                im_cnt += 1
                if day_k < nd and day_end[day_k] == j:
                    day_eq[day_k] = last_eq
                    day_k += 1
                if j == g:
                    # Same-bar entry + protection exit (reference: k==1 hit ->
                    # k==2): this bar's close IS evaluated for a new entry.
                    i = j
                else:
                    # Protection exit of an existing position: signals on this
                    # bar are not evaluated.
                    i = j + 1
                break

            # Mark-to-market at this bar's close.
            cj = close_a[j]
            if pos > 0:
                eqv = cash + contracts * (cj - entry) - entry_fee
            else:
                eqv = cash + contracts * (entry - cj) - entry_fee
            im_eq[im_cnt] = eqv
            im_idx[im_cnt] = j
            im_cnt += 1
            last_eq = eqv
            if day_k < nd and day_end[day_k] == j:
                day_eq[day_k] = last_eq
                day_k += 1

            # Exit signal evaluated at this close -> pending for next open.
            if pos > 0:
                while xli < nxl and xl_bar[xli] < j:
                    xli += 1
                if xli < nxl and xl_bar[xli] == j:
                    exit_pending = True
            else:
                while xsi < nxs and xs_bar[xsi] < j:
                    xsi += 1
                if xsi < nxs and xs_bar[xsi] == j:
                    exit_pending = True

            j += 1
            if j >= n:
                # End of data with an open position: vbt-compatible closing
                # trade at the last close (exit fee only, no extra slippage).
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

    return day_eq, im_eq[:im_cnt], im_idx[:im_cnt], pnls[:nt], nt


def simulate(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    long_entry: np.ndarray,
    long_exit: np.ndarray,
    short_entry: np.ndarray,
    short_exit: np.ndarray,
    day_end: np.ndarray,
    contracts: float = 1.0,
    sl_stop: float | None = None,
    tp_stop: float | None = None,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict[str, np.ndarray | int]:
    """Run one configuration. Arrays must be 1-D and contiguous (float64)."""
    close_a = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = close_a.shape[0]
    if n == 0:
        raise ValueError("empty price arrays")
    open_a = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    high_a = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    low_a = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    if open_a.shape[0] != n or high_a.shape[0] != n or low_a.shape[0] != n:
        raise ValueError("price arrays must have the same length")
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    if de.shape[0] and (de.min() < 0 or de.max() >= n):
        raise ValueError("day_end indices out of range")
    e_long, e_short, xl_bar, xs_bar = prepare_signals(
        long_entry, long_exit, short_entry, short_exit
    )
    day_eq, im_eq, im_idx, pnls, nt = simulate_sparse_nb(
        open_a,
        high_a,
        low_a,
        close_a,
        e_long,
        e_short,
        xl_bar,
        xs_bar,
        de,
        float(contracts),
        float(sl_stop or 0.0),
        float(tp_stop or 0.0),
        float(fees_frac),
        float(slip_frac),
        float(init_cash),
    )
    return {
        "day_eq": day_eq,
        "in_market_eq": im_eq,
        "in_market_idx": im_idx,
        "pnls": pnls,
        "n_trades": int(nt),
        "long_bars": e_long,
        "short_bars": e_short,
        "exit_long_bars": xl_bar,
        "exit_short_bars": xs_bar,
    }
