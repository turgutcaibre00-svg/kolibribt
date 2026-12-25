"""Options pricing, payoff structures and multi-leg options backtesting.

Pure NumPy + Numba (no SciPy dependency):

* Black-Scholes price and greeks for European calls/puts, with continuous
  dividend yield;
* robust implied-volatility solver (bracketed Newton with bisection fallback);
* dataclass ``OptionLeg`` plus ready-made multi-leg structures (straddles,
  strangles, vertical/credit spreads, iron condor, collar);
* expiry payoff computation and a cash-settled multi-leg backtester on an
  underlying price series (bar or tick/L2 mid), using either observed option
  premiums or Black-Scholes marks;
* fees, adverse premium slippage, per-leg expiry settlement, next-event
  entry/exit fills (no same-event lookahead) and standard KolibriBT Result
  statistics/export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from ._lazy_numba import njit

from .strategy import Result
from . import _rust

__all__ = [
    "OptionLeg",
    "OptionResult",
    "bs_price",
    "bs_greeks",
    "implied_volatility",
    "option_payoff",
    "expiry_payoff",
    "simulate_options",
    "long_call",
    "short_call",
    "long_put",
    "short_put",
    "long_straddle",
    "short_straddle",
    "long_strangle",
    "short_strangle",
    "bull_call_spread",
    "bear_call_spread",
    "bull_put_spread",
    "bear_put_spread",
    "iron_condor",
    "collar",
]

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------- #
# Black-Scholes kernels
# --------------------------------------------------------------------------- #
@njit(cache=True, nogil=True)
def _norm_cdf_nb(x):
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


@njit(cache=True, nogil=True)
def _bs_price_one_nb(S, K, T, r, sigma, q, is_call):
    if not (math.isfinite(S) and math.isfinite(K) and math.isfinite(T) and math.isfinite(r) and math.isfinite(sigma)):
        return np.nan
    if S <= 0.0 or K <= 0.0:
        return np.nan
    if T <= 0.0 or sigma <= 0.0:
        if is_call:
            return max(S * math.exp(-q * max(T, 0.0)) - K, 0.0) if T <= 0.0 else max(S - K, 0.0)
        return max(K * math.exp(-r * max(T, 0.0)) - S * math.exp(-q * max(T, 0.0)), 0.0) if T <= 0.0 else max(K - S, 0.0)
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    fwd_s = S * disc_q
    fwd_k = K * disc_r
    # Compute the out-of-the-money leg first and use put-call parity for the
    # in-the-money leg. This avoids catastrophic cancellation for deep ITM
    # options with short maturities where both N(d1) and N(d2) are ~1.
    if is_call:
        if fwd_s > fwd_k:
            put = fwd_k * _norm_cdf_nb(-d2) - fwd_s * _norm_cdf_nb(-d1)
            return put + fwd_s - fwd_k
        return fwd_s * _norm_cdf_nb(d1) - fwd_k * _norm_cdf_nb(d2)
    if fwd_k > fwd_s:
        call = fwd_s * _norm_cdf_nb(d1) - fwd_k * _norm_cdf_nb(d2)
        return call - fwd_s + fwd_k
    return fwd_k * _norm_cdf_nb(-d2) - fwd_s * _norm_cdf_nb(-d1)


@njit(cache=True, nogil=True)
def _bs_price_flat_nb(S, K, T, r, sigma, q, is_call, out):
    for i in range(S.shape[0]):
        out[i] = _bs_price_one_nb(S[i], K[i], T[i], r[i], sigma[i], q[i], is_call[i])


@njit(cache=True, nogil=True)
def _bs_greeks_flat_nb(S, K, T, r, sigma, q, is_call, delta, gamma, vega, theta, rho):
    for i in range(S.shape[0]):
        s = S[i]
        k = K[i]
        t = T[i]
        rr = r[i]
        v = sigma[i]
        qq = q[i]
        ic = is_call[i]
        if not (math.isfinite(s) and math.isfinite(k) and math.isfinite(t) and math.isfinite(rr) and math.isfinite(v)):
            delta[i] = gamma[i] = vega[i] = theta[i] = rho[i] = np.nan
            continue
        if s <= 0.0 or k <= 0.0:
            delta[i] = gamma[i] = vega[i] = theta[i] = rho[i] = np.nan
            continue
        if t <= 0.0 or v <= 0.0:
            if ic:
                delta[i] = 1.0 if s > k else 0.0
            else:
                delta[i] = -1.0 if s < k else 0.0
            gamma[i] = 0.0
            vega[i] = 0.0
            theta[i] = 0.0
            rho[i] = 0.0
            continue
        sqrt_t = math.sqrt(t)
        d1 = (math.log(s / k) + (rr - qq + 0.5 * v * v) * t) / (v * sqrt_t)
        d2 = d1 - v * sqrt_t
        nd1 = _norm_cdf_nb(d1)
        nd2 = _norm_cdf_nb(d2)
        pdf = math.exp(-0.5 * d1 * d1) / _SQRT2PI
        disc_q = math.exp(-qq * t)
        disc_r = math.exp(-rr * t)
        if ic:
            delta[i] = disc_q * nd1
            theta[i] = (-s * disc_q * pdf * v / (2.0 * sqrt_t) - rr * k * disc_r * nd2 + qq * s * disc_q * nd1)
            rho[i] = k * t * disc_r * nd2
        else:
            delta[i] = disc_q * (nd1 - 1.0)
            theta[i] = (-s * disc_q * pdf * v / (2.0 * sqrt_t) + rr * k * disc_r * _norm_cdf_nb(-d2) - qq * s * disc_q * _norm_cdf_nb(-d1))
            rho[i] = -k * t * disc_r * _norm_cdf_nb(-d2)
        gamma[i] = disc_q * pdf / (s * v * sqrt_t)
        vega[i] = s * disc_q * pdf * sqrt_t


@njit(cache=True, nogil=True)
def _bs_price_one_scalar_nb(S, K, T, r, sigma, q, is_call):
    return _bs_price_one_nb(S, K, T, r, sigma, q, is_call)


@njit(cache=True, nogil=True)
def _bs_vega_scalar_nb(S, K, T, r, sigma, q):
    if not (math.isfinite(S) and math.isfinite(K) and math.isfinite(T) and math.isfinite(r) and math.isfinite(sigma)) or S <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return 0.0
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    return S * math.exp(-q * T) * math.exp(-0.5 * d1 * d1) / _SQRT2PI * sqrt_t


@njit(cache=True, nogil=True)
def _iv_one_nb(price, S, K, T, r, q, is_call):
    if not (math.isfinite(price) and math.isfinite(S) and math.isfinite(K) and math.isfinite(T) and math.isfinite(r)):
        return np.nan
    if price <= 0.0 or S <= 0.0 or K <= 0.0 or T <= 0.0:
        return np.nan
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    if is_call:
        intrinsic = max(S * disc_q - K * disc_r, 0.0)
        upper = S * disc_q
    else:
        intrinsic = max(K * disc_r - S * disc_q, 0.0)
        upper = K * disc_r
    if price < intrinsic - 1e-9 or price > upper + 1e-9:
        return np.nan
    if price <= intrinsic + 1e-12:
        return 0.0
    lo = 1e-5
    hi = 5.0
    f_hi = _bs_price_one_nb(S, K, T, r, hi, q, is_call)
    while f_hi < price and hi < 20.0:
        hi *= 2.0
        f_hi = _bs_price_one_nb(S, K, T, r, hi, q, is_call)
    # initial guess (Brenner-Subrahmanyam approximation) then bracket Newton
    vol = math.sqrt(2.0 * math.pi / T) * price / S
    if not (math.isfinite(vol) and vol > lo):
        vol = 0.5 * (lo + hi)
    if vol >= hi:
        vol = 0.5 * (lo + hi)
    tol = 1e-12 * max(price, 1e-12)
    for _ in range(80):
        val = _bs_price_one_nb(S, K, T, r, vol, q, is_call)
        diff = val - price
        if abs(diff) <= tol:
            return vol
        if diff > 0.0:
            hi = vol
        else:
            lo = vol
        if hi - lo <= 1e-10:
            break
        vega = _bs_vega_scalar_nb(S, K, T, r, vol, q)
        if vega > 1e-12:
            nxt = vol - diff / vega
            if lo < nxt < hi:
                vol = nxt
            else:
                vol = 0.5 * (lo + hi)
        else:
            vol = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


@njit(cache=True, nogil=True)
def _iv_flat_nb(price, S, K, T, r, q, is_call, out):
    for i in range(price.shape[0]):
        out[i] = _iv_one_nb(price[i], S[i], K[i], T[i], r[i], q[i], is_call[i])


# --------------------------------------------------------------------------- #
# Wrappers
# --------------------------------------------------------------------------- #
def _use_rust() -> bool:
    return _rust.backend() == "rust" and _rust.tick_opt_available()


def _normalize_right_scalar(right: str) -> str:
    if not isinstance(right, str):
        raise ValueError("right must be 'call'/'put' (or 'c'/'p')")
    r = right.strip().lower()
    if r in ("call", "c"):
        return "call"
    if r in ("put", "p"):
        return "put"
    raise ValueError(f"invalid option right: {right!r}")


def _right_mask(right: Any, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(right, str):
        return np.full(shape, _normalize_right_scalar(right) == "call", dtype=np.bool_)
    arr = np.asarray(right)
    if arr.dtype.kind in ("U", "S"):
        low = np.char.lower(np.char.strip(arr.astype(str)))
        is_call = (low == "call") | (low == "c")
        is_put = (low == "put") | (low == "p")
        if not np.all(is_call | is_put):
            raise ValueError("right array must contain only call/put (or c/p)")
        return np.broadcast_to(is_call, shape).copy()
    if arr.dtype.kind == "O":
        mapped = np.empty(arr.shape, dtype=np.bool_)
        flat = arr.reshape(-1)
        out_flat = mapped.reshape(-1)
        for i, v in enumerate(flat):
            out_flat[i] = _normalize_right_scalar(str(v)) == "call"
        return np.broadcast_to(mapped, shape).copy()
    return np.broadcast_to(arr.astype(np.bool_), shape).copy()


def _broadcast_bs(spot, strike, t, rate, vol, right, dividend):
    arrays = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(dividend, dtype=np.float64),
    )
    shape = arrays[0].shape
    scalar = shape == ()
    S, K, T, R, V, Q = (np.ascontiguousarray(a.reshape(-1)) for a in arrays)
    is_call = np.ascontiguousarray(_right_mask(right, shape).reshape(-1))
    return S, K, T, R, V, Q, is_call, shape, scalar


def _bs_return(out: np.ndarray, shape: tuple[int, ...], scalar: bool):
    out = out.reshape(shape)
    return float(out) if scalar else out


def bs_price(spot: Any, strike: Any, t: Any, rate: Any, vol: Any, right: str = "call", dividend: Any = 0.0):
    """Black-Scholes European option price (broadcasts over all inputs)."""
    S, K, T, R, V, Q, is_call, shape, scalar = _broadcast_bs(spot, strike, t, rate, vol, right, dividend)
    if _use_rust():
        out = _rust.options_bs_price(S, K, T, R, V, Q, is_call)
    else:
        out = np.empty_like(S)
        _bs_price_flat_nb(S, K, T, R, V, Q, is_call, out)
    return _bs_return(out, shape, scalar)


def bs_greeks(spot: Any, strike: Any, t: Any, rate: Any, vol: Any, right: str = "call", dividend: Any = 0.0) -> dict[str, Any]:
    """Greek letters per 1 unit of spot / vol / rate (theta per year)."""
    S, K, T, R, V, Q, is_call, shape, scalar = _broadcast_bs(spot, strike, t, rate, vol, right, dividend)
    if _use_rust():
        g = _rust.options_bs_greeks(S, K, T, R, V, Q, is_call)
        out = {}
        for name in ("delta", "gamma", "vega", "theta", "rho"):
            arr = g[name].reshape(shape)
            out[name] = float(arr) if scalar else arr
        return out
    n = S.shape[0]
    delta = np.empty(n, dtype=np.float64)
    gamma = np.empty(n, dtype=np.float64)
    vega = np.empty(n, dtype=np.float64)
    theta = np.empty(n, dtype=np.float64)
    rho = np.empty(n, dtype=np.float64)
    _bs_greeks_flat_nb(S, K, T, R, V, Q, is_call, delta, gamma, vega, theta, rho)
    out = {}
    for name, arr in (("delta", delta), ("gamma", gamma), ("vega", vega), ("theta", theta), ("rho", rho)):
        arr = arr.reshape(shape)
        out[name] = float(arr) if scalar else arr
    return out


def implied_volatility(
    price: Any,
    spot: Any,
    strike: Any,
    t: Any,
    rate: Any,
    right: str = "call",
    dividend: Any = 0.0,
):
    """Implied volatility from option price (NaN if no no-arbitrage solution)."""
    arrays = np.broadcast_arrays(
        np.asarray(price, dtype=np.float64),
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(dividend, dtype=np.float64),
    )
    shape = arrays[0].shape
    scalar = shape == ()
    P, S, K, T, R, Q = (np.ascontiguousarray(a.reshape(-1)) for a in arrays)
    is_call = np.ascontiguousarray(_right_mask(right, shape).reshape(-1))
    if _use_rust():
        out = _rust.options_implied_vol(P, S, K, T, R, Q, is_call)
    else:
        out = np.empty_like(P)
        _iv_flat_nb(P, S, K, T, R, Q, is_call, out)
    return _bs_return(out, shape, scalar)


# --------------------------------------------------------------------------- #
# Option legs and structures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OptionLeg:
    """One option leg of a structure.

    ``quantity`` is signed: positive = long option, negative = short option.
    ``multiplier`` is the contract multiplier (100 for standard equity options,
    e.g. 50 for ES options). ``expiry_idx`` is the event index where the option
    expires (defaults to the last event in :func:`simulate_options`). ``vol``
    optionally overrides the Black-Scholes volatility for model-priced legs.
    """

    right: str
    strike: float
    quantity: float = 1.0
    expiry_idx: int | None = None
    multiplier: float = 100.0
    vol: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "right", _normalize_right_scalar(self.right))
        k = float(self.strike)
        if not (math.isfinite(k) and k > 0.0):
            raise ValueError("strike must be a positive finite number")
        q = float(self.quantity)
        if not math.isfinite(q) or q == 0.0:
            raise ValueError("quantity must be non-zero and finite")
        m = float(self.multiplier)
        if not (math.isfinite(m) and m > 0.0):
            raise ValueError("multiplier must be positive")
        if self.vol is not None:
            v = float(self.vol)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError("vol must be positive")
            object.__setattr__(self, "vol", v)
        object.__setattr__(self, "strike", k)
        object.__setattr__(self, "quantity", q)
        object.__setattr__(self, "multiplier", m)

    @property
    def sign(self) -> int:
        return 1 if self.quantity > 0 else -1


def _mk_legs(specs: Sequence[tuple[str, float, float]], *, expiry_idx=None, multiplier=100.0, vol=None) -> list[OptionLeg]:
    return [
        OptionLeg(right=r, strike=float(k), quantity=float(q), expiry_idx=expiry_idx, multiplier=multiplier, vol=vol)
        for r, k, q in specs
    ]


def long_call(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, 1.0)], **kw)


def short_call(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, -1.0)], **kw)


def long_put(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", strike, 1.0)], **kw)


def short_put(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", strike, -1.0)], **kw)


def long_straddle(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, 1.0), ("put", strike, 1.0)], **kw)


def short_straddle(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, -1.0), ("put", strike, -1.0)], **kw)


def long_strangle(put_strike: float, call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", put_strike, 1.0), ("call", call_strike, 1.0)], **kw)


def short_strangle(put_strike: float, call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", put_strike, -1.0), ("call", call_strike, -1.0)], **kw)


def bull_call_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", long_strike, 1.0), ("call", short_strike, -1.0)], **kw)


def bear_call_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", long_strike, -1.0), ("call", short_strike, 1.0)], **kw)


def bull_put_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    # long lower-strike put, short higher-strike put (credit spread)
    return _mk_legs([("put", long_strike, 1.0), ("put", short_strike, -1.0)], **kw)


def bear_put_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", long_strike, -1.0), ("put", short_strike, 1.0)], **kw)


def iron_condor(put_long: float, put_short: float, call_short: float, call_long: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs(
        [
            ("put", put_long, 1.0),
            ("put", put_short, -1.0),
            ("call", call_short, -1.0),
            ("call", call_long, 1.0),
        ],
        **kw,
    )


def collar(long_put_strike: float, short_call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", long_put_strike, 1.0), ("call", short_call_strike, -1.0)], **kw)


def _normalize_legs(legs: Sequence[OptionLeg | dict[str, Any]]) -> list[OptionLeg]:
    out: list[OptionLeg] = []
    for leg in legs:
        if isinstance(leg, OptionLeg):
            out.append(leg)
        elif isinstance(leg, dict):
            out.append(OptionLeg(**leg))
        else:
            raise TypeError(f"invalid option leg: {leg!r}")
    if not out:
        raise ValueError("at least one option leg is required")
    return out


def _intrinsic_scalar(spot: float, strike: float, right: str) -> float:
    if right == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def expiry_payoff(
    legs: Sequence[OptionLeg | dict[str, Any]],
    spot: Any,
    *,
    premiums: Sequence[Any] | None = None,
) -> Any:
    """Expiry payoff (or net PnL when ``premiums`` are given) of a leg set.

    Returns ``sum(quantity * multiplier * (intrinsic - premium))`` over legs.
    ``spot`` may be a scalar or array; ``premiums`` is a sequence of scalars or
    arrays matching ``legs``.
    """
    legs_n = _normalize_legs(legs)
    s = np.asarray(spot, dtype=np.float64)
    scalar = s.shape == ()
    s_arr = np.atleast_1d(s)
    total = np.zeros_like(s_arr)
    prem_seq = None if premiums is None else list(premiums)
    if prem_seq is not None and len(prem_seq) != len(legs_n):
        raise ValueError("premiums length must match legs length")
    for i, leg in enumerate(legs_n):
        if leg.right == "call":
            intrinsic = np.maximum(s_arr - leg.strike, 0.0)
        else:
            intrinsic = np.maximum(leg.strike - s_arr, 0.0)
        val = intrinsic
        if prem_seq is not None:
            p = np.asarray(prem_seq[i], dtype=np.float64)
            val = intrinsic - p
        total = total + val * leg.quantity * leg.multiplier
    return float(total[0]) if scalar else total.reshape(s.shape)


# Backwards-friendly alias
option_payoff = expiry_payoff


# --------------------------------------------------------------------------- #
# Backtester
# --------------------------------------------------------------------------- #
@dataclass
class _OptionTrade:
    entry_idx: int
    exit_idx: int
    exit_reason: str
    entry_value: float
    exit_value: float
    fees: float
    pnl: float


class OptionResult(Result):
    """Result of an options backtest (standard Result + options trade log)."""

    def __init__(self, *args: Any, option_trades: list[dict[str, Any]] | None = None,
                 timestamps: np.ndarray | None = None, legs: list[OptionLeg] | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.option_trades = list(option_trades or [])
        self.timestamps = timestamps
        self.legs = list(legs or [])

    def trades(self, *, pandas: bool = True):
        rows = [dict(r) for r in self.option_trades]
        if pandas:
            try:
                import pandas as pd

                return pd.DataFrame(rows)
            except ImportError:  # pragma: no cover
                pass
        return rows


def simulate_options(
    legs: Sequence[OptionLeg | dict[str, Any]],
    spot: Any,
    entry_signal: Any = None,
    exit_signal: Any = None,
    *,
    timestamps: Any = None,
    day_end: Any = None,
    premiums: Sequence[Any] | np.ndarray | None = None,
    rate: float = 0.0,
    dividend: float = 0.0,
    default_vol: float | None = 0.20,
    time_to_expiry: Any = None,
    periods_per_year: float = 252.0,
    contracts: float = 1.0,
    fee_per_contract: float = 0.0,
    slippage_frac: float = 0.0,
    init_cash: float = 100_000.0,
    latency_events: int = 0,
    name: str = "options",
) -> OptionResult:
    """Backtest a multi-leg option structure over an underlying price series.

    Entry/exit signals at event ``i`` execute at ``i + 1 + latency_events``
    (no same-event lookahead). A structure auto-settles at expiry (intrinsic,
    no premium slippage, exit fee applied); an open position at the end of data
    is marked out at the last modelled premium (``end_of_data``). Equity is
    marked to market using the raw option premiums; entry/exit fills apply
    adverse ``slippage_frac`` and ``fee_per_contract`` per leg side.
    """
    legs_n = _normalize_legs(legs)
    s = np.asarray(spot, dtype=np.float64).reshape(-1)
    n = len(s)
    if n == 0:
        raise ValueError("spot must contain at least one price")
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("spot prices must be finite and positive")
    if not (math.isfinite(float(contracts)) and float(contracts) > 0.0):
        raise ValueError("contracts must be positive")
    if not (math.isfinite(float(init_cash)) and float(init_cash) > 0.0):
        raise ValueError("init_cash must be positive")
    if float(periods_per_year) <= 0.0:
        raise ValueError("periods_per_year must be positive")
    if float(slippage_frac) < 0.0 or float(fee_per_contract) < 0.0:
        raise ValueError("slippage_frac and fee_per_contract must be non-negative")
    if int(latency_events) < 0:
        raise ValueError("latency_events must be >= 0")

    # normalize signals
    if entry_signal is None:
        ent = np.zeros(n, dtype=np.bool_)
        ent[0] = True
    else:
        ent = np.asarray(entry_signal, dtype=np.bool_).reshape(-1)
        if len(ent) != n:
            raise ValueError("entry_signal length must match spot")
    if exit_signal is None:
        ext = np.zeros(n, dtype=np.bool_)
    else:
        ext = np.asarray(exit_signal, dtype=np.bool_).reshape(-1)
        if len(ext) != n:
            raise ValueError("exit_signal length must match spot")

    # resolve per-leg expiry
    expiries = []
    for leg in legs_n:
        e = (n - 1) if leg.expiry_idx is None else int(leg.expiry_idx)
        if e < 0 or e >= n:
            raise ValueError(f"expiry_idx {e} out of range [0, {n})")
        expiries.append(e)
    max_expiry = max(expiries)

    # resolve per-leg premium paths
    prem_list: list[np.ndarray] = []
    if premiums is not None:
        if isinstance(premiums, np.ndarray) and premiums.ndim == 1 and len(legs_n) == 1:
            prem_arr = [premiums]
        elif isinstance(premiums, np.ndarray) and premiums.ndim == 2:
            if premiums.shape[0] != len(legs_n) or premiums.shape[1] != n:
                raise ValueError("premiums must have shape (n_legs, n_events)")
            prem_arr = [premiums[k] for k in range(len(legs_n))]
        else:
            prem_list_input = list(premiums)
            if len(prem_list_input) != len(legs_n):
                raise ValueError("premiums must have one series per leg")
            prem_arr = prem_list_input
        for k, leg in enumerate(legs_n):
            arr = np.broadcast_to(np.asarray(prem_arr[k], dtype=np.float64), (n,)).copy()
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError("premiums must be finite and non-negative")
            e = expiries[k]
            iv = _intrinsic_scalar(float(s[e]), leg.strike, leg.right)
            arr[e:] = iv
            prem_list.append(arr)
    else:
        t_arr = None
        if time_to_expiry is not None:
            t_arr = np.broadcast_to(np.asarray(time_to_expiry, dtype=np.float64), (n,)).copy()
        for k, leg in enumerate(legs_n):
            vol = leg.vol if leg.vol is not None else default_vol
            if vol is None:
                raise ValueError(f"leg {k}: vol is None and default_vol is None and no premiums given")
            if t_arr is None:
                t_leg = np.maximum((float(expiries[k]) - np.arange(n, dtype=np.float64)) / float(periods_per_year), 0.0)
            else:
                t_leg = t_arr
            arr = np.asarray(
                bs_price(s, leg.strike, t_leg, float(rate), float(vol), leg.right, float(dividend)),
                dtype=np.float64,
            ).reshape(n)
            e = expiries[k]
            iv = _intrinsic_scalar(float(s[e]), leg.strike, leg.right)
            arr[e:] = iv
            prem_list.append(arr)

    # fee per leg side (per structure instance)
    leg_fee = [float(fee_per_contract) * abs(float(leg.quantity)) * float(contracts) for leg in legs_n]
    total_fee_one_side = float(sum(leg_fee))
    signs = [leg.sign for leg in legs_n]
    qty_abs = [abs(float(leg.quantity)) * float(contracts) for leg in legs_n]
    mults = [float(leg.multiplier) for leg in legs_n]
    entry_eff = []
    exit_eff = []
    for k, leg in enumerate(legs_n):
        raw = prem_list[k]
        if int(signs[k]) > 0:
            entry_eff.append(raw * (1.0 + float(slippage_frac)))
            exit_eff.append(raw * (1.0 - float(slippage_frac)))
        else:
            entry_eff.append(raw * (1.0 - float(slippage_frac)))
            exit_eff.append(raw * (1.0 + float(slippage_frac)))

    # day boundaries
    if day_end is not None:
        de = np.asarray(day_end, dtype=np.int64).reshape(-1)
        if len(de) == 0:
            de = np.array([n - 1], dtype=np.int64)
        if np.any(de < 0) or np.any(de >= n) or np.any(np.diff(de) <= 0):
            raise ValueError("day_end must be strictly increasing indices in [0, n)")
        if de[-1] != n - 1:
            de = np.append(de, n - 1)
        de = np.ascontiguousarray(de, dtype=np.int64)
    elif timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.int64).reshape(-1)
        if len(ts) != n:
            raise ValueError("timestamps length must match spot")
        days = ts // 86_400_000_000_000
        changes = np.flatnonzero(days[1:] != days[:-1]) + 1
        de = np.append(changes, n - 1).astype(np.int64)
    else:
        de = np.array([n - 1], dtype=np.int64)

    ts_arr = np.asarray(timestamps, dtype=np.int64).reshape(-1) if timestamps is not None else None
    if ts_arr is not None and len(ts_arr) != n:
        raise ValueError("timestamps length must match spot")

    if _use_rust():
        prem_arr = np.ascontiguousarray(np.stack(prem_list, axis=0))
        outs = _rust.options_simulate(
            prem_arr, signs, qty_abs, mults, np.asarray(expiries, dtype=np.int64),
            ent.astype(np.uint8), ext.astype(np.uint8), de,
            float(init_cash), float(total_fee_one_side), float(slippage_frac),
            int(latency_events),
        )
        reason_map = {1: "signal", 2: "expiry", 3: "end_of_data"}
        option_trades: list[dict[str, Any]] = []
        for j in range(int(outs["n_trades"])):
            row = {
                "trade": j + 1,
                "entry_idx": int(outs["entry_idx"][j]),
                "exit_idx": int(outs["exit_idx"][j]),
                "exit_reason": reason_map[int(outs["reason"][j])],
                "entry_value": round(float(outs["entry_value"][j]), 6),
                "exit_value": round(float(outs["exit_value"][j]), 6),
                "fees": round(float(outs["fees"][j]), 6),
                "pnl": round(float(outs["pnls"][j]), 6),
            }
            if ts_arr is not None:
                row["entry_ts"] = int(ts_arr[row["entry_idx"]])
                row["exit_ts"] = int(ts_arr[row["exit_idx"]])
                row["duration_ns"] = int(row["exit_ts"] - row["entry_ts"])
            option_trades.append(row)
        pnls = np.array([t["pnl"] for t in option_trades], dtype=np.float64)
        return OptionResult(
            name=name,
            params={"legs": len(legs_n), "contracts": float(contracts)},
            day_eq=outs["day_eq"],
            pnls=pnls,
            n_trades=len(option_trades),
            max_drawdown_pct=float(outs["max_drawdown_pct"]),
            max_drawdown_duration_bars=int(outs["max_drawdown_duration_bars"]),
            init_cash=float(init_cash),
            day_labels=None,
            n_bars=n,
            option_trades=option_trades,
            timestamps=ts_arr,
            legs=legs_n,
        )

    # simulation state
    closed_pnl = 0.0
    position = False
    entry_idx = -1
    entry_prices_eff: list[float] = []
    entry_fees = 0.0
    pending_entry_at = -1
    pending_exit_at = -1
    option_trades: list[dict[str, Any]] = []
    day_eq = np.empty(len(de), dtype=np.float64)
    day_k = 0
    peak = float(init_cash)
    peak_i = 0
    max_dd = 0.0
    max_dd_dur = 0
    eq = float(init_cash)
    de_set = {int(v): idx for idx, v in enumerate(de)}

    def _unrealized(i: int, entry_eff_vals: list[float], fees_in: float) -> float:
        u = 0.0
        for k in range(len(legs_n)):
            raw = float(prem_list[k][i])
            u += (raw - entry_eff_vals[k]) * signs[k] * qty_abs[k] * mults[k]
        return u - fees_in

    def _open(i: int) -> None:
        nonlocal position, entry_idx, entry_prices_eff, entry_fees
        entry_idx = i
        entry_prices_eff = [float(entry_eff[k][i]) for k in range(len(legs_n))]
        entry_fees = total_fee_one_side
        position = True

    def _close(i: int, reason: str, *, settle: bool = False) -> None:
        nonlocal position, closed_pnl, entry_idx, entry_prices_eff, entry_fees, peak, peak_i, max_dd, max_dd_dur
        exit_fee = total_fee_one_side
        exit_vals: list[float] = []
        pnl = 0.0
        net_entry = 0.0
        net_exit = 0.0
        for k in range(len(legs_n)):
            if settle:
                ex = float(prem_list[k][i])
            else:
                ex = float(exit_eff[k][i])
            exit_vals.append(ex)
            net_entry += entry_prices_eff[k] * signs[k] * qty_abs[k] * mults[k]
            net_exit += ex * signs[k] * qty_abs[k] * mults[k]
            pnl += (ex - entry_prices_eff[k]) * signs[k] * qty_abs[k] * mults[k]
        pnl -= entry_fees + exit_fee
        closed_pnl += pnl
        row = {
            "trade": len(option_trades) + 1,
            "entry_idx": int(entry_idx),
            "exit_idx": int(i),
            "exit_reason": reason,
            "entry_value": round(float(net_entry), 6),
            "exit_value": round(float(net_exit), 6),
            "fees": round(float(entry_fees + exit_fee), 6),
            "pnl": round(float(pnl), 6),
        }
        if ts_arr is not None:
            row["entry_ts"] = int(ts_arr[entry_idx])
            row["exit_ts"] = int(ts_arr[i])
            row["duration_ns"] = int(ts_arr[i] - ts_arr[entry_idx])
        option_trades.append(row)
        position = False
        entry_idx = -1
        entry_prices_eff = []
        entry_fees = 0.0
        # update drawdown at realized close
        eqn = float(init_cash) + closed_pnl
        if eqn > peak:
            peak = eqn
            peak_i = i
        else:
            if peak > 0.0:
                dd = (peak - eqn) / peak * 100.0
                if dd > max_dd:
                    max_dd = dd
            dur = i - peak_i
            if dur > max_dd_dur:
                max_dd_dur = dur

    for i in range(n):
        # 1) pending exit fill (signal exit) takes precedence over expiry
        just_closed = False
        if pending_exit_at == i and position:
            _close(i, "signal", settle=False)
            pending_exit_at = -1
            just_closed = True
        # 2) pending entry fill
        if pending_entry_at == i and not position:
            _open(i)
            pending_entry_at = -1
        # 3) expiry settlement (if still open at final structure expiry)
        if position and not just_closed and i >= max_expiry and i > entry_idx:
            _close(i, "expiry", settle=True)
            pending_exit_at = -1
        # 4) evaluate signals at event close
        if not position and pending_entry_at < 0:
            if ent[i]:
                pending_entry_at = i + 1 + int(latency_events)
        if position and pending_exit_at < 0:
            if ext[i]:
                pending_exit_at = i + 1 + int(latency_events)
        # 5) mark equity
        if position:
            eq = float(init_cash) + closed_pnl + _unrealized(i, entry_prices_eff, entry_fees)
        else:
            eq = float(init_cash) + closed_pnl
        if eq > peak:
            peak = eq
            peak_i = i
        else:
            if peak > 0.0:
                dd = (peak - eq) / peak * 100.0
                if dd > max_dd:
                    max_dd = dd
            dur = i - peak_i
            if dur > max_dd_dur:
                max_dd_dur = dur
        if i in de_set:
            day_eq[de_set[i]] = eq / float(init_cash)
        # 6) end-of-data: close at last modelled premium, no slippage
        if i == n - 1 and position:
            _close(i, "end_of_data", settle=True)
            eq = float(init_cash) + closed_pnl
            day_eq[de_set[i]] = eq / float(init_cash)

    # guarantee day snapshots for day_end indices before first trade etc
    last = 1.0
    for j in range(len(day_eq)):
        if not np.isfinite(day_eq[j]):
            day_eq[j] = last
        last = day_eq[j]

    pnls = np.array([t["pnl"] for t in option_trades], dtype=np.float64)
    return OptionResult(
        name=name,
        params={"legs": len(legs_n), "contracts": float(contracts)},
        day_eq=day_eq,
        pnls=pnls,
        n_trades=len(option_trades),
        max_drawdown_pct=float(max_dd),
        max_drawdown_duration_bars=int(max_dd_dur),
        init_cash=float(init_cash),
        day_labels=None,
        n_bars=n,
        option_trades=option_trades,
        timestamps=ts_arr,
        legs=legs_n,
    )
