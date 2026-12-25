"""Optional matplotlib visualisations (install ``kolibribt[plot]``)."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["plot_equity", "plot_drawdown", "plot_tearsheet", "plot_param_heatmap", "plot_mc"]


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib is required for plotting (pip install kolibribt[plot])") from exc
    return plt


def _eq_of(result_or_array: Any) -> np.ndarray:
    if hasattr(result_or_array, "day_eq"):
        return np.asarray(result_or_array.day_eq, dtype=np.float64)
    return np.asarray(result_or_array, dtype=np.float64)


def plot_equity(result_or_array: Any, ax=None):
    plt = _plt()
    eq = _eq_of(result_or_array)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    ax.plot(eq, color="#2563eb", lw=1.4)
    ax.set_title("Equity")
    ax.grid(alpha=0.25)
    return ax


def plot_drawdown(result_or_array: Any, ax=None):
    plt = _plt()
    eq = _eq_of(result_or_array)
    peak = np.maximum.accumulate(eq) if len(eq) else eq
    dd = (eq / peak - 1.0) * 100.0 if len(eq) else eq
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 2.5))
    ax.fill_between(np.arange(len(dd)), dd, 0.0, color="#dc2626", alpha=0.35)
    ax.plot(dd, color="#dc2626", lw=1.0)
    ax.set_title("Drawdown %")
    ax.grid(alpha=0.25)
    return ax


def plot_tearsheet(result: Any, *, path: str | None = None):
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    plot_equity(result, ax=axes[0])
    plot_drawdown(result, ax=axes[1])
    fig.suptitle(f"{getattr(result, 'name', 'strategy')} — trades={getattr(result, 'n_trades', '?')}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_param_heatmap(sweep: Any, x: str, y: str, metric: str = "net_sharpe", *, ax=None, path: str | None = None):
    plt = _plt()
    hm = sweep.heatmap(x, y, metric=metric)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    try:
        import pandas as pd

        if isinstance(hm, pd.DataFrame):
            arr = hm.to_numpy(dtype=float)
            ax.imshow(arr, aspect="auto", origin="lower")
            ax.set_xticks(range(len(hm.columns)), [str(c) for c in hm.columns], rotation=45, fontsize=7)
            ax.set_yticks(range(len(hm.index)), [str(i) for i in hm.index], fontsize=7)
    except Exception:  # pragma: no cover
        pass
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(metric)
    if path:
        ax.figure.savefig(path, dpi=140, bbox_inches="tight")
    return ax


def plot_mc(mc: dict[str, Any], *, ax=None, path: str | None = None):
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    paths = np.asarray(mc.get("sample_paths", []), dtype=np.float64)
    for row in paths:
        ax.plot(row, color="#2563eb", alpha=0.12, lw=0.8)
    ax.set_title("Monte Carlo sample paths")
    ax.grid(alpha=0.25)
    if path:
        ax.figure.savefig(path, dpi=140, bbox_inches="tight")
    return ax
