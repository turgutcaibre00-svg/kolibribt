"""Validation utilities: Monte Carlo bootstrap, Deflated Sharpe, PBO (CSCV).

Pure numpy (+ stdlib ``statistics``) so the core package needs no SciPy.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np

from .metrics import TRADING_DAYS_PER_YEAR, max_drawdown, sharpe
from . import _rust

__all__ = [
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "pbo_cscv",
    "monte_carlo",
    "walk_forward_splits",
]

_STD_NORMAL = NormalDist()


def _use_rust() -> bool:
    return _rust.backend() == "rust" and _rust.validation_available()


def expected_max_sharpe(var_sr: float, n_trials: int, mean_sharpe: float = 0.0) -> float:
    """Expected maximum Sharpe ratio under the null (Bailey & Lopez de Prado)."""
    if _use_rust():
        return _rust.val_expected_max_sharpe(var_sr, n_trials, mean_sharpe)
    if n_trials <= 1 or var_sr <= 0.0:
        return float(mean_sharpe)
    gamma = 0.5772156649015329  # Euler-Mascheroni
    q1 = _STD_NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    q2 = _STD_NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(mean_sharpe + math.sqrt(var_sr) * ((1.0 - gamma) * q1 + gamma * q2))


def deflated_sharpe_ratio(
    returns: Any,
    *,
    n_trials: int,
    var_sr: float,
    skew: float | None = None,
    kurtosis: float | None = None,
) -> dict[str, Any]:
    """Deflated Sharpe Ratio from per-period returns.

    ``returns`` should be per-period (e.g. daily) simple returns of the
    selected strategy. ``var_sr`` is the cross-trial variance of the
    (non-annualised) Sharpe ratio estimates; ``n_trials`` the number of trials.
    Returns a dict with ``dsr``, ``sr_hat``, ``sr0``, ``skew``, ``kurtosis``,
    ``variance_sr`` and ``sufficient_sample``.
    """
    x = np.asarray(returns, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    base: dict[str, Any] = {
        "n_obs": int(len(x)),
        "n_trials": int(n_trials),
        "variance_sr": float(var_sr),
        "dsr": None,
        "sr_hat": None,
        "sr0": None,
        "skew": None,
        "kurtosis": None,
        "sufficient_sample": False,
    }
    if len(x) < 3:
        return base
    if _use_rust():
        out = _rust.val_dsr(x, n_trials, var_sr, skew=skew, kurtosis=kurtosis)
        base.update({
            "dsr": float(out[0]) if np.isfinite(out[0]) else None,
            "sr_hat": float(out[1]) if np.isfinite(out[1]) else None,
            "sr0": float(out[2]) if np.isfinite(out[2]) else None,
            "skew": float(out[3]) if np.isfinite(out[3]) else None,
            "kurtosis": float(out[4]) if np.isfinite(out[4]) else None,
            "sufficient_sample": bool(out[6] >= 1.0),
        })
        return base
    sd = float(np.std(x, ddof=1))
    if sd <= 1e-12:
        base["sr_hat"] = 0.0
        return base
    mean = float(np.mean(x))
    sr_hat = mean / sd  # per-period Sharpe
    if skew is None:
        d = x - mean
        skew = float(np.mean(d**3) / (sd**3)) if sd > 0 else 0.0
    if kurtosis is None:
        d = x - mean
        kurtosis = float(np.mean(d**4) / (sd**4))  # non-excess (3 for normal)
    sr0 = expected_max_sharpe(float(var_sr), int(n_trials)) if var_sr > 0 and n_trials > 1 else 0.0
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat**2))
    z = (sr_hat - sr0) * math.sqrt(max(1, len(x) - 1)) / denom
    dsr = _STD_NORMAL.cdf(z)
    base.update(
        {
            "dsr": float(min(max(dsr, 0.0), 1.0)),
            "sr_hat": float(sr_hat),
            "sr0": float(sr0),
            "skew": float(skew),
            "kurtosis": float(kurtosis),
            "sufficient_sample": True,
        }
    )
    return base


def _column_sharpes(mat: np.ndarray) -> np.ndarray:
    """Per-column Sharpe (per-period) of a T x N return matrix (nan-safe)."""
    n = mat.shape[1]
    out = np.full(n, np.nan, dtype=np.float64)
    for j in range(n):
        col = mat[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 2:
            continue
        sd = float(np.std(col, ddof=1))
        if sd > 0:
            out[j] = float(np.mean(col) / sd)
    return out


def pbo_cscv(
    returns_matrix: Any,
    *,
    n_splits: int = 10,
    purge_days: int = 0,
    embargo_days: int = 0,
    max_combos: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Probability of Backtest Overfitting via CSCV (Bailey & Lopez de Prado).

    ``returns_matrix`` has shape ``(n_days, n_trials)`` of daily returns.
    Splits days into ``n_splits`` contiguous blocks (even number), uses every
    combination of half the blocks as in-sample and evaluates the IS-best
    strategy's OOS rank. ``pbo`` = fraction of combinations where the IS-best
    lands at or below the median OOS (logit <= 0).
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("returns_matrix must be 2-D (n_days x n_trials)")
    T, N = mat.shape
    S = int(n_splits)
    if S % 2 != 0:
        S -= 1
    if S < 2 or S > T or N < 2:
        return {
            "pbo": None,
            "n_trials": int(N),
            "n_days": int(T),
            "n_splits": S,
            "n_combos": 0,
            "note": "insufficient data for CSCV",
        }
    if _use_rust():
        out = _rust.val_pbo(mat, S, purge_days, embargo_days, max_combos, seed)
        n_combos = int(round(float(out[4]))) if np.isfinite(out[4]) else 0
        if n_combos == 0 or not np.isfinite(out[0]):
            return {
                "pbo": None,
                "n_trials": int(N),
                "n_days": int(T),
                "n_splits": S,
                "n_combos": 0,
                "note": "no valid CSCV combinations",
            }
        return {
            "pbo": float(out[0]),
            "n_trials": int(N),
            "n_days": int(T),
            "n_splits": S,
            "n_combos": n_combos,
            "mean_logit": float(out[5]) if np.isfinite(out[5]) else None,
            "median_logit": float(out[6]) if np.isfinite(out[6]) else None,
            "lambda_median": float(out[7]) if np.isfinite(out[7]) else None,
        }
    edges = np.linspace(0, T, S + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(S)]

    from itertools import combinations

    combos = list(combinations(range(S), S // 2))
    if len(combos) > max_combos:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(combos), size=max_combos, replace=False)
        combos = [combos[int(i)] for i in sorted(pick)]

    logits: list[float] = []
    lambda_c: list[float] = []
    for combo in combos:
        is_set = set(combo)
        is_days = np.concatenate([blocks[i] for i in combo])
        oos_days = np.concatenate([blocks[i] for i in range(S) if i not in is_set])
        if purge_days > 0 or embargo_days > 0:
            keep_is = np.ones(len(is_days), dtype=bool)
            # drop IS days adjacent to OOS segments (simple nearest-block rule)
            for i in is_set:
                start, end = blocks[i][0], blocks[i][-1]
                if purge_days > 0:
                    keep_is &= ~((is_days < start) & (is_days >= start - purge_days))
                if embargo_days > 0:
                    keep_is &= ~((is_days > end) & (is_days <= end + embargo_days))
            is_days = is_days[keep_is]
        if len(is_days) < 2 or len(oos_days) < 2:
            continue
        sr_is = _column_sharpes(mat[is_days])
        if np.all(~np.isfinite(sr_is)):
            continue
        best = int(np.nanargmax(sr_is))
        sr_oos = _column_sharpes(mat[oos_days])
        oos_val = sr_oos[best]
        if not np.isfinite(oos_val):
            continue
        rank = int(np.sum(sr_oos <= oos_val))
        n_ok = int(np.sum(np.isfinite(sr_oos)))
        omega = rank / (n_ok + 1.0)
        omega = min(max(omega, 1e-9), 1.0 - 1e-9)
        logit = math.log(omega / (1.0 - omega))
        logits.append(logit)
        lambda_c.append(float(sr_oos[best] - np.nanmedian(sr_oos)))
    if not logits:
        return {
            "pbo": None,
            "n_trials": int(N),
            "n_days": int(T),
            "n_splits": S,
            "n_combos": 0,
            "note": "no valid CSCV combinations",
        }
    arr = np.asarray(logits)
    return {
        "pbo": float(np.mean(arr <= 0.0)),
        "n_trials": int(N),
        "n_days": int(T),
        "n_splits": S,
        "n_combos": int(len(logits)),
        "mean_logit": float(np.mean(arr)),
        "median_logit": float(np.median(arr)),
        "lambda_median": float(np.median(lambda_c)),
    }


def monte_carlo(
    day_eq_or_returns: Any,
    *,
    is_returns: bool = False,
    n_paths: int = 1000,
    block_days: int | None = None,
    seed: int = 42,
    sample_paths: int = 0,
) -> dict[str, Any]:
    """Circular block-bootstrap Monte Carlo of daily returns.

    Returns percentiles of annualised Sharpe and total return, plus optionally
    ``sample_paths`` equity curves (normalised to 1.0) for plotting.
    """
    x = np.asarray(day_eq_or_returns, dtype=np.float64).reshape(-1)
    if is_returns:
        rets = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        from .metrics import daily_returns

        rets = daily_returns(x, base=1.0)
    n = len(rets)
    if n < 2 or n_paths < 1:
        return {
            "n_paths": 0,
            "n_days": int(n),
            "note": "insufficient daily returns for Monte Carlo",
        }
    block = int(block_days) if block_days and block_days > 0 else max(1, int(round(math.sqrt(n))))
    block = max(1, min(block, n))
    if _use_rust():
        stats, samples = _rust.val_monte_carlo(rets, n_paths, block, int(seed), int(sample_paths or 0))
        out = {
            "n_paths": int(round(float(stats[0]))),
            "n_days": int(n),
            "block_days": int(round(float(stats[2]))),
            "seed": int(seed),
            "sharpe_p05": float(stats[4]),
            "sharpe_p50": float(stats[5]),
            "sharpe_p95": float(stats[6]),
            "return_pct_p05": float(stats[7]),
            "return_pct_p50": float(stats[8]),
            "return_pct_p95": float(stats[9]),
            "max_dd_pct_p50": float(stats[10]),
            "max_dd_pct_p95": float(stats[11]),
            "prob_positive": float(stats[12]),
        }
        if sample_paths and sample_paths > 0 and samples is not None:
            out["sample_paths"] = samples
            out["band_days"] = n
        return out
    rng = np.random.default_rng(int(seed))
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    # build indices for circular blocks
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n  # (paths, blocks, block)
    idx = idx.reshape(n_paths, n_blocks * block)[:, :n]
    paths = rets[idx]  # (paths, n)
    means = np.mean(paths, axis=1)
    stds = np.std(paths, axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(stds > 0, means / stds * math.sqrt(TRADING_DAYS_PER_YEAR), 0.0)
    eq = np.cumprod(1.0 + paths, axis=1)
    total = eq[:, -1] - 1.0
    mdds = np.array([max_drawdown(row) for row in eq]) if n_paths <= 500 else _mdd_rows(eq)
    out: dict[str, Any] = {
        "n_paths": int(n_paths),
        "n_days": int(n),
        "block_days": int(block),
        "seed": int(seed),
        "sharpe_p05": float(np.percentile(sharpes, 5)),
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
        "return_pct_p05": float(np.percentile(total, 5) * 100.0),
        "return_pct_p50": float(np.percentile(total, 50) * 100.0),
        "return_pct_p95": float(np.percentile(total, 95) * 100.0),
        "max_dd_pct_p50": float(np.percentile(mdds, 50)),
        "max_dd_pct_p95": float(np.percentile(mdds, 95)),
        "prob_positive": float(np.mean(total > 0.0)),
    }
    if sample_paths and sample_paths > 0:
        k = min(int(sample_paths), n_paths)
        take = rng.choice(n_paths, size=k, replace=False)
        out["sample_paths"] = eq[take]
        out["band_days"] = n
    return out


def _mdd_rows(eq: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(eq, axis=1)
    dd = eq / peak - 1.0
    return np.abs(np.min(dd, axis=1)) * 100.0


def walk_forward_splits(n_days: int, train_days: int, test_days: int, *, anchored: bool = False):
    """Yield ``(train_day_indices, test_day_indices)`` non-overlapping test windows.

    Rolling mode (default): train window slides by ``test_days`` each step;
    anchored mode: train always starts at day 0 and grows.
    """
    if train_days < 1 or test_days < 1:
        raise ValueError("train_days and test_days must be >= 1")
    if _use_rust():
        try:
            pairs = _rust.wf_splits(n_days, train_days, test_days, anchored)
        except Exception:
            pairs = None
        if pairs is not None:
            for a, b, c, d in pairs:
                yield np.arange(a, b, dtype=int), np.arange(c, d, dtype=int)
            return
    start = 0
    for test_start in range(train_days, n_days, test_days):
        test_end = min(n_days, test_start + test_days)
        if test_start >= test_end:
            break
        if anchored:
            train_idx = np.arange(0, test_start, dtype=int)
        else:
            train_start = max(0, test_start - train_days)
            train_idx = np.arange(train_start, test_start, dtype=int)
        test_idx = np.arange(test_start, test_end, dtype=int)
        yield train_idx, test_idx
        start += test_days
        if test_end >= n_days:
            break
