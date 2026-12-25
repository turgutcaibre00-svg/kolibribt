"""Performance metrics for KolibriBT results (pure numpy, no extra deps).

Inputs follow the engine conventions:

* ``day_eq``: equity at each trading-day end, normalised to 1.0 at the start;
* ``pnls``: net PnL (USD) of each closed trade;
* daily returns are simple returns of ``day_eq``;
* statistics are annualised with 252 trading days (values are ``None`` when
  undefined — zero volatility, no losing trades, too few observations — instead
  of invented boundary numbers).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from . import _rust

__all__ = [
    "daily_returns",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "drawdown_duration",
    "total_return",
    "cagr",
    "profit_factor",
    "trade_stats",
    "monthly_returns",
    "drawdowns_table",
    "distribution_stats",
    "alpha_beta",
    "stats",
    "TRADING_DAYS_PER_MONTH",
    "TRADING_DAYS_PER_YEAR",
]

TRADING_DAYS_PER_MONTH = 21.0
TRADING_DAYS_PER_YEAR = 252.0


def _none(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _round(x: Any, digits: int = 4) -> float | None:
    v = _none(x)
    return round(v, digits) if v is not None else None


def _use_rust() -> bool:
    return _rust.backend() == "rust" and _rust.metrics_available()


def daily_returns(day_eq: Any, base: float = 1.0) -> np.ndarray:
    """Simple returns of day-end equity (first return against ``base``)."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_daily_returns(eq, float(base))
    if len(eq) == 0:
        return np.zeros(0, dtype=np.float64)
    prev = np.concatenate(([base], eq[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(prev != 0.0, eq / prev - 1.0, 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _is_constant(x: np.ndarray) -> bool:
    fin = x[np.isfinite(x)]
    return len(fin) == 0 or bool(np.all(fin == fin[0]))


def sharpe(returns: Any, periods_per_year: float = TRADING_DAYS_PER_YEAR, rf: float = 0.0) -> float | None:
    """Annualised Sharpe ratio (sample std ddof=1)."""
    x = np.asarray(returns, dtype=np.float64).reshape(-1)
    if _use_rust():
        v = _rust.metric_scalar("kbt_metric_sharpe", x, periods_per_year, rf)
        return None if math.isnan(v) else v
    x = x[np.isfinite(x)] - rf
    if len(x) < 2:
        return None
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    if std == 0.0 or _is_constant(x):
        return 0.0 if mean == 0.0 else None
    return mean / std * math.sqrt(periods_per_year)


def sortino(returns: Any, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float | None:
    """Annualised Sortino ratio (downside deviation below 0)."""
    x = np.asarray(returns, dtype=np.float64).reshape(-1)
    if _use_rust():
        v = _rust.metric_scalar("kbt_metric_sortino", x, periods_per_year)
        return None if math.isnan(v) else v
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    mean = float(np.mean(x))
    downside = float(math.sqrt(float(np.mean(np.minimum(x, 0.0) ** 2)))) * math.sqrt(periods_per_year)
    if downside == 0.0:
        return 0.0 if mean == 0.0 else None
    return mean * periods_per_year / downside


def max_drawdown(day_eq: Any) -> float:
    """Maximum drawdown of the day-end equity curve as a positive percentage."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_scalar("kbt_metric_max_drawdown", eq)
    if len(eq) == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    mdd = abs(float(np.nanmin(dd))) * 100.0
    return mdd if math.isfinite(mdd) else 0.0


def drawdown_duration(day_eq: Any) -> int:
    """Longest peak-to-recovery span in daily observations."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_drawdown_duration(eq)
    if len(eq) == 0:
        return 0
    peak = np.maximum.accumulate(eq)
    n = len(eq)
    best = 0
    i = 1
    while i < n:
        if eq[i] >= peak[i - 1]:
            i += 1
            continue
        start = i - 1
        j = i
        while j < n and eq[j] < peak[start]:
            j += 1
        best = max(best, j - start)
        i = j + 1 if j == n else j
    return int(best)


def calmar(day_eq: Any, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float | None:
    """CAGR / max drawdown of the day-end equity curve."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        v = _rust.metric_scalar("kbt_metric_calmar", eq, periods_per_year)
        return None if math.isnan(v) else v
    if len(eq) < 2 or eq[-1] <= 0 or eq[0] <= 0:
        return None
    mdd = max_drawdown(eq) / 100.0
    if mdd == 0.0:
        return None
    try:
        ann = (eq[-1] / eq[0]) ** (periods_per_year / max(1, len(eq) - 1)) - 1.0
    except (OverflowError, ValueError):
        return None
    return float(ann / mdd) if math.isfinite(ann) else None


def total_return(day_eq: Any) -> float:
    """Total return of the day-end equity curve in percent."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_scalar("kbt_metric_total_return", eq)
    if len(eq) == 0:
        return 0.0
    return float((eq[-1] - 1.0) * 100.0)


def cagr(day_eq: Any, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float | None:
    """Compound annual growth rate (fraction) from day-end equity."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if _use_rust():
        v = _rust.metric_scalar("kbt_metric_cagr", eq, periods_per_year)
        return None if math.isnan(v) else v
    if len(eq) < 2 or eq[-1] <= 0 or eq[0] <= 0:
        return None
    try:
        return float((eq[-1] / eq[0]) ** (periods_per_year / (len(eq) - 1)) - 1.0)
    except (OverflowError, ValueError):
        return None


def profit_factor(pnls: Any) -> float | None:
    arr = np.asarray(pnls, dtype=np.float64).reshape(-1)
    if _use_rust():
        v = _rust.metric_scalar("kbt_metric_profit_factor", arr)
        return None if math.isnan(v) else v
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    gw = float(arr[arr > 0.0].sum())
    gl = float(-arr[arr < 0.0].sum())
    if gl > 0.0:
        return gw / gl
    return 0.0 if gw <= 0.0 else None


def trade_stats(pnls: Any) -> dict[str, Any]:
    arr = np.asarray(pnls, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_trade_stats(arr)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "trades": 0,
            "win_rate": None,
            "profit_factor": None,
            "expectancy_usd": None,
            "avg_trade_usd": None,
            "avg_win_usd": None,
            "avg_loss_usd": None,
            "gross_win_usd": 0.0,
            "gross_loss_usd": 0.0,
            "net_trade_pnl_usd": 0.0,
            "top_trade_pnl_frac": None,
        }
    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    net = float(arr.sum())
    gw = float(wins.sum())
    gl = float(-losses.sum())
    mean = float(arr.mean())
    top = float(arr.max())
    return {
        "trades": n,
        "win_rate": float(len(wins) / n),
        "profit_factor": profit_factor(arr),
        "expectancy_usd": mean,
        "avg_trade_usd": mean,
        "avg_win_usd": float(wins.mean()) if len(wins) else None,
        "avg_loss_usd": float(losses.mean()) if len(losses) else None,
        "gross_win_usd": gw,
        "gross_loss_usd": gl,
        "net_trade_pnl_usd": net,
        "top_trade_pnl_frac": float(top / net) if net > 0 else None,
    }


def monthly_returns(day_eq: Any, day_labels: Sequence[str] | None = None):
    """Monthly compounded returns in percent as a list of dicts (or DataFrame).

    ``day_labels`` must be ISO date strings (``YYYY-MM-DD``) aligned to
    ``day_eq``; if omitted, ``None`` is returned.
    """
    if day_labels is None:
        return None
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if len(eq) != len(day_labels):
        raise ValueError("day_labels must match day_eq length")
    months: list[str] = []
    out: list[dict[str, Any]] = []
    prev_end = 1.0
    cur_month = None
    cur_last = None
    for v, d in zip(eq, day_labels):
        m = str(d)[:7]
        if cur_month is None:
            cur_month = m
        elif m != cur_month:
            out.append({"month": cur_month, "return_pct": round(float((cur_last / prev_end - 1.0) * 100.0), 4)})
            prev_end = float(cur_last)
            cur_month = m
        cur_last = float(v)
    if cur_month is not None and cur_last is not None:
        out.append({"month": cur_month, "return_pct": round(float((cur_last / prev_end - 1.0) * 100.0), 4)})
    try:
        import pandas as pd

        return pd.DataFrame(out)
    except Exception:  # pragma: no cover - pandas optional
        return out




def drawdowns_table(day_eq: Any, day_labels: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """List of drawdown episodes: peak, trough, recovery, depth % and length."""
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    n = len(eq)
    if n == 0:
        return []
    peak = np.maximum.accumulate(eq)
    out: list[dict[str, Any]] = []
    i = 1
    while i < n:
        if eq[i] >= peak[i - 1]:
            i += 1
            continue
        peak_i = i - 1
        # trough until recovery above peak
        j = i
        trough_i = i
        while j < n and eq[j] < eq[peak_i]:
            if eq[j] < eq[trough_i]:
                trough_i = j
            j += 1
        recovery_i = j if j < n else None
        depth = (1.0 - float(eq[trough_i] / eq[peak_i])) * 100.0 if eq[peak_i] > 0 else 0.0
        row: dict[str, Any] = {
            "peak_idx": int(peak_i),
            "trough_idx": int(trough_i),
            "recovery_idx": int(recovery_i) if recovery_i is not None else None,
            "depth_pct": round(depth, 4),
            "length_days": int((recovery_i if recovery_i is not None else n - 1) - peak_i),
            "recovered": recovery_i is not None,
        }
        if day_labels is not None and len(day_labels) == n:
            row["peak"] = str(day_labels[peak_i])
            row["trough"] = str(day_labels[trough_i])
            row["recovery"] = str(day_labels[recovery_i]) if recovery_i is not None else None
        out.append(row)
        i = (j + 1) if j < n else n
    out.sort(key=lambda r: r["depth_pct"], reverse=True)
    return out


def distribution_stats(returns: Any) -> dict[str, Any]:
    """Skewness, kurtosis (non-excess), VaR/CVaR 95% and best/worst day (%) of returns."""
    x = np.asarray(returns, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_distribution_stats(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"skew": None, "kurtosis": None, "var95_pct": None, "cvar95_pct": None, "best_day_pct": None, "worst_day_pct": None}
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    if len(x) > 1 and sd > 0:
        d = x - mean
        skew = float(np.mean(d**3) / sd**3)
        kurt = float(np.mean(d**4) / sd**4)
    else:
        skew = None
        kurt = None
    q5 = float(np.percentile(x, 5))
    tail = x[x <= q5]
    cvar = float(np.mean(tail)) if len(tail) else q5
    return {
        "skew": skew,
        "kurtosis": kurt,
        "var95_pct": q5 * 100.0,
        "cvar95_pct": cvar * 100.0,
        "best_day_pct": float(np.max(x)) * 100.0,
        "worst_day_pct": float(np.min(x)) * 100.0,
    }


def alpha_beta(returns: Any, benchmark_returns: Any, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> dict[str, Any]:
    """CAPM alpha (annualised %, rf=0), beta, correlation and information ratio."""
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if _use_rust():
        return _rust.metric_alpha_beta(r, np.asarray(benchmark_returns, dtype=np.float64).reshape(-1), periods_per_year)
    b = np.asarray(benchmark_returns, dtype=np.float64).reshape(-1)
    n = min(len(r), len(b))
    r, b = r[:n], b[:n]
    mask = np.isfinite(r) & np.isfinite(b)
    r, b = r[mask], b[mask]
    if len(r) < 3:
        return {"alpha_pct": None, "beta": None, "correlation": None, "information_ratio": None}
    var_b = float(np.var(b, ddof=1))
    if var_b <= 0:
        return {"alpha_pct": None, "beta": None, "correlation": None, "information_ratio": None}
    beta = float(np.cov(r, b, ddof=1)[0, 1] / var_b)
    alpha_daily = float(np.mean(r) - beta * np.mean(b))
    alpha_ann = ((1.0 + alpha_daily) ** periods_per_year - 1.0) * 100.0 if alpha_daily > -1 else None
    corr = float(np.corrcoef(r, b)[0, 1]) if np.std(r) > 0 and np.std(b) > 0 else None
    active = r - b
    sd_a = float(np.std(active, ddof=1))
    ir = float(np.mean(active) / sd_a * math.sqrt(periods_per_year)) if sd_a > 0 else None
    return {"alpha_pct": alpha_ann, "beta": beta, "correlation": corr, "information_ratio": ir}


def stats(
    day_eq: Any,
    pnls: Any = (),
    *,
    day_labels: Sequence[str] | None = None,
    trading_days_per_year: float = TRADING_DAYS_PER_YEAR,
    trading_days_per_month: float = TRADING_DAYS_PER_MONTH,
    max_drawdown_pct: float | None = None,
    max_drawdown_duration_bars: int | None = None,
) -> dict[str, Any]:
    """Full statistics dictionary for a strategy result.

    If ``max_drawdown_pct`` / ``max_drawdown_duration_bars`` (the kernel's
    bar-level drawdown) are supplied they are used; otherwise drawdowns are
    computed from the daily equity curve.
    """
    eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
    if len(eq) == 0:
        eq = np.ones(1)
    d_ret = daily_returns(eq, base=1.0)
    ts = trade_stats(pnls)
    n_days = int(len(d_ret))
    tpm = round(ts["trades"] / (n_days / trading_days_per_month), 4) if n_days > 0 else None
    mdd = float(max_drawdown_pct) if max_drawdown_pct is not None else max_drawdown(eq)
    mdur = int(max_drawdown_duration_bars) if max_drawdown_duration_bars is not None else drawdown_duration(eq)

    out: dict[str, Any] = {
        "trades": ts["trades"],
        "trades_per_month": tpm,
        "net_return_pct": _round(total_return(eq), 4),
        "cagr_pct": _round((cagr(eq, trading_days_per_year) or 0.0) * 100.0, 4) if n_days > 1 else None,
        "net_sharpe": _round(sharpe(d_ret, trading_days_per_year), 4),
        "sortino": _round(sortino(d_ret, trading_days_per_year), 4),
        "calmar": _round(calmar(eq, trading_days_per_year), 4),
        "profit_factor": _round(ts["profit_factor"], 4),
        "max_drawdown_pct": round(mdd, 4),
        "max_drawdown_duration_bars": int(mdur),
        "win_rate": _round(ts["win_rate"], 4),
        "avg_trade_usd": _round(ts["avg_trade_usd"], 4),
        "avg_win_usd": _round(ts["avg_win_usd"], 4),
        "avg_loss_usd": _round(ts["avg_loss_usd"], 4),
        "expectancy_usd": _round(ts["expectancy_usd"], 4),
        "gross_win_usd": _round(ts["gross_win_usd"], 4) or 0.0,
        "gross_loss_usd": _round(ts["gross_loss_usd"], 4) or 0.0,
        "net_trade_pnl_usd": _round(ts["net_trade_pnl_usd"], 4) or 0.0,
        "top_trade_pnl_frac": _round(ts["top_trade_pnl_frac"], 4),
        "n_days": n_days,
    }
    ds = distribution_stats(d_ret)
    out.update({k: _round(v, 6) if v is not None else None for k, v in ds.items()})
    return out
