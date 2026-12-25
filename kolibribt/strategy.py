"""Strategy builder, results and sweeps for KolibriBT."""

from __future__ import annotations

import ast
import itertools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Sequence

import numpy as np

import kolibribt as kbt
from . import io as _io
from . import metrics as _metrics
from . import validation as _val
from .rules import CompiledExpression, RuleError, compile_expression
from ._adv import simulate_advanced
from . import _rust

REASON_LABELS = {1: "stop", 2: "take_profit", 3: "signal", 4: "time", 5: "end_of_data", 6: "take_profit_partial"}

__all__ = ["Strategy", "Result", "SweepResult", "WalkForwardResult", "from_signals"]


def _to_bits(mask: np.ndarray) -> np.ndarray:
    return kbt.to_bits(mask)


def _n_params_for_rule(expr: str, columns: Iterable[str], param_names: Iterable[str]) -> CompiledExpression:
    return compile_expression(expr, columns, param_names)


class Result:
    """Output of a single backtest run."""

    def __init__(
        self,
        *,
        name: str,
        params: dict[str, Any],
        day_eq: np.ndarray,
        pnls: np.ndarray,
        n_trades: int,
        max_drawdown_pct: float,
        max_drawdown_duration_bars: int,
        init_cash: float,
        day_labels: Sequence[str] | None = None,
        n_bars: int = 0,
        extra: dict[str, Any] | None = None,
        trade_arrays: dict[str, np.ndarray] | None = None,
        symbol: str | None = None,
    ) -> None:
        self.name = name
        self.params = dict(params)
        self.day_eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
        self.pnls = np.asarray(pnls, dtype=np.float64).reshape(-1)
        self.n_trades = int(n_trades)
        self.max_drawdown_pct = float(max_drawdown_pct)
        self.max_drawdown_duration_bars = int(max_drawdown_duration_bars)
        self.init_cash = float(init_cash)
        self.day_labels = list(day_labels) if day_labels is not None else None
        self.n_bars = int(n_bars)
        self.extra = dict(extra or {})
        self.trade_arrays = trade_arrays
        self.symbol = symbol
        self._stats: dict[str, Any] | None = None

    def stats(self) -> dict[str, Any]:
        if self._stats is None:
            st = _metrics.stats(
                self.day_eq,
                self.pnls,
                day_labels=self.day_labels,
                max_drawdown_pct=self.max_drawdown_pct,
                max_drawdown_duration_bars=self.max_drawdown_duration_bars,
            )
            st["params"] = dict(self.params)
            self._stats = st
        return self._stats

    def equity(self, *, pandas: bool = True):
        """Normalised equity curve (pandas Series if pandas is installed)."""
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(self.day_eq) else None
                return pd.Series(self.day_eq, index=idx, name="equity")
            except ImportError:  # pragma: no cover
                pass
        return self.day_eq.copy()

    def returns(self, *, pandas: bool = True):
        """Daily simple returns of the equity curve."""
        r = _metrics.daily_returns(self.day_eq, base=1.0)
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(r) else None
                return pd.Series(r, index=idx, name="return")
            except ImportError:  # pragma: no cover
                pass
        return r

    def drawdown(self, *, pandas: bool = True):
        """Drawdown percentage series of the day-end equity curve."""
        eq = self.day_eq
        peak = np.maximum.accumulate(eq) if len(eq) else eq
        dd = (eq / peak - 1.0) * 100.0 if len(eq) else eq
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(dd) else None
                return pd.Series(dd, index=idx, name="drawdown_pct")
            except ImportError:  # pragma: no cover
                pass
        return dd

    def trades(self, *, pandas: bool = True):
        """Closed trades as a DataFrame (or list of dicts).

        When the run recorded a trade log the frame contains entry/exit bar
        indices, prices, side, exit reason and bars held; otherwise only PnLs.
        """
        rows: list[dict[str, Any]] = []
        ta = self.trade_arrays
        if ta is not None and len(self.pnls) == len(ta.get("entry_idx", ())):
            for i in range(len(self.pnls)):
                side = int(ta["side"][i])
                reason = int(ta["reason"][i])
                entry_idx = int(ta["entry_idx"][i])
                exit_idx = int(ta["exit_idx"][i])
                row = {
                    "trade": i + 1,
                    "symbol": self.symbol,
                    "side": "long" if side > 0 else "short",
                    "entry_idx": entry_idx,
                    "exit_idx": exit_idx,
                    "entry_price": float(ta["entry_price"][i]),
                    "exit_price": float(ta["exit_price"][i]),
                    "reason": REASON_LABELS.get(reason, str(reason)),
                    "bars_held": exit_idx - entry_idx,
                    "pnl": float(self.pnls[i]),
                }
                syms = ta.get("symbol")
                if syms is not None:
                    row["symbol"] = str(syms[i])
                rows.append(row)
        else:
            rows = [{"trade": i + 1, "pnl": float(p)} for i, p in enumerate(self.pnls)]
        if pandas:
            try:
                import pandas as pd

                return pd.DataFrame(rows)
            except ImportError:  # pragma: no cover
                pass
        return rows

    def summary(self) -> str:
        """One-line formatted summary of the main statistics."""
        st = self.stats()
        return (
            f"{self.name} | trades={st.get('trades')} | sharpe={st.get('net_sharpe')} | "
            f"return%={st.get('net_return_pct')} | PF={st.get('profit_factor')} | "
            f"DD%={st.get('max_drawdown_pct')} | win%={(st.get('win_rate') or 0) * 100:.1f}"
        )

    def export(self, directory: str, *, include_html: bool = True) -> dict[str, str]:
        """Export equity/trades/stats (parquet/json/csv) and tearsheet to a folder."""
        import json
        import os

        os.makedirs(directory, exist_ok=True)
        out: dict[str, str] = {}
        stats_path = os.path.join(directory, "stats.json")
        with open(stats_path, "w", encoding="utf-8") as fh:
            json.dump({"name": self.name, "params": self.params, "stats": self.stats()}, fh, indent=2, default=str)
        out["stats"] = stats_path
        try:
            eq_df = self.equity(pandas=True)
            if hasattr(eq_df, "to_frame"):
                eq_path = os.path.join(directory, "equity.parquet")
                eq_df.to_frame("equity").to_parquet(eq_path)
                out["equity"] = eq_path
            tr_df = self.trades(pandas=True)
            if hasattr(tr_df, "to_parquet"):
                tr_path = os.path.join(directory, "trades.parquet")
                tr_df.to_parquet(tr_path)
                out["trades"] = tr_path
        except Exception:  # pragma: no cover - optional pandas/pyarrow
            pass
        if include_html:
            html_path = os.path.join(directory, "tearsheet.html")
            with open(html_path, "w", encoding="utf-8") as fh:
                fh.write(self.to_html())
            out["html"] = html_path
        return out

    def monthly_returns(self):
        return _metrics.monthly_returns(self.day_eq, self.day_labels)

    def drawdowns_table(self):
        """Drawdown episodes sorted by depth (list of dicts, or DataFrame)."""
        rows = _metrics.drawdowns_table(self.day_eq, self.day_labels)
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:  # pragma: no cover
            return rows

    def validation_report(
        self,
        *,
        n_trials: int = 1,
        var_sr: float = 0.0,
        n_paths: int = 1000,
        block_days: int | None = None,
        seed: int = 42,
        benchmark_returns: Any = None,
    ) -> dict[str, Any]:
        """Monte Carlo + Deflated Sharpe + optional benchmark alpha/beta."""
        rets = _metrics.daily_returns(self.day_eq, base=1.0)
        rep: dict[str, Any] = {
            "summary": self.stats(),
            "monte_carlo": _val.monte_carlo(
                rets, is_returns=True, n_paths=n_paths, block_days=block_days, seed=seed
            ),
            "dsr": _val.deflated_sharpe_ratio(rets, n_trials=n_trials, var_sr=var_sr),
        }
        if benchmark_returns is not None:
            rep["benchmark"] = _metrics.alpha_beta(rets, benchmark_returns)
        return rep

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": dict(self.params),
            "stats": self.stats(),
            "n_bars": self.n_bars,
            "day_eq": self.day_eq.tolist(),
            "day_labels": self.day_labels,
            "pnls": self.pnls.tolist(),
        }

    def plot(self, **kwargs):
        from . import plotting

        return plotting.plot_tearsheet(self, **kwargs)

    def to_html(self, path: str | None = None) -> str:
        from . import report

        html = report.tearsheet_html(self)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        st = self.stats()
        return (
            f"Result({self.name!r}, trades={self.n_trades}, "
            f"net_sharpe={st.get('net_sharpe')}, net_return_pct={st.get('net_return_pct')}, "
            f"max_drawdown_pct={st.get('max_drawdown_pct')})"
        )


class SweepResult:
    """Collection of results for a parameter grid."""

    def __init__(self, results: list[Result], param_names: Sequence[str], grid: dict[str, list[Any]]):
        self.results = results
        self.param_names = list(param_names)
        self.grid = {k: list(v) for k, v in grid.items()}

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def to_records(self) -> list[dict[str, Any]]:
        rows = []
        for r in self.results:
            st = r.stats()
            row: dict[str, Any] = {
                "name": r.name,
                **{f"param_{k}": v for k, v in r.params.items()},
                **{k: v for k, v in st.items() if k != "params"},
            }
            rows.append(row)
        return rows

    def to_dataframe(self):
        try:
            import pandas as pd

            return pd.DataFrame(self.to_records())
        except ImportError:  # pragma: no cover
            return self.to_records()

    def best(self, metric: str = "net_sharpe", *, minimize: bool = False) -> Result | None:
        if not self.results:
            return None
        def key(r: Result):
            v = r.stats().get(metric)
            if v is None:
                return float("inf") if minimize else float("-inf")
            return float(v)
        return min(self.results, key=key) if minimize else max(self.results, key=key)

    def heatmap(self, x: str, y: str, metric: str = "net_sharpe"):
        xs = self.grid.get(x, [])
        ys = self.grid.get(y, [])
        grid = {xv: {} for xv in xs}
        for r in self.results:
            xv = r.params.get(x)
            yv = r.params.get(y)
            if xv is None or yv is None:
                continue
            grid.setdefault(xv, {})[yv] = r.stats().get(metric)
        try:
            import pandas as pd

            return pd.DataFrame([[grid[xv].get(yv) for xv in xs] for yv in ys], index=ys, columns=xs)
        except ImportError:  # pragma: no cover
            return grid

    def top(self, n: int = 10, metric: str = "net_sharpe", *, minimize: bool = False) -> list[Result]:
        return sorted(
            self.results,
            key=lambda r: (
                float(r.stats().get(metric) if r.stats().get(metric) is not None else (-1e18 if minimize else -1e18))
            ),
            reverse=not minimize,
        )[: int(n)]


    def _row_key(self, r: Result) -> tuple:
        return tuple(r.params.get(k) for k in self.param_names)

    def robustness(self, metric: str = "net_sharpe") -> list[dict[str, Any]]:
        """Plateau score: mean metric of self + immediate grid neighbours."""
        if not self.results:
            return []
        idx_map: dict[tuple, int] = {self._row_key(r): i for i, r in enumerate(self.results)}
        rows: list[dict[str, Any]] = []
        vals = [r.stats().get(metric) for r in self.results]
        for i, r in enumerate(self.results):
            v = vals[i]
            nb_vals: list[float] = []
            for dim, name in enumerate(self.param_names):
                key = list(self._row_key(r))
                grid_vals = self.grid.get(name, [])
                if key[dim] not in grid_vals:
                    continue
                pos = grid_vals.index(key[dim])
                for delta in (-1, 1):
                    nj = pos + delta
                    if 0 <= nj < len(grid_vals):
                        nk = list(key)
                        nk[dim] = grid_vals[nj]
                        j = idx_map.get(tuple(nk))
                        if j is not None and vals[j] is not None:
                            nb_vals.append(float(vals[j]))
            self_v = float(v) if v is not None else None
            nb_mean = float(np.mean(nb_vals)) if nb_vals else None
            pool = ([self_v] if self_v is not None else []) + nb_vals
            score = float(np.mean(pool)) if pool else None
            rows.append(
                {
                    "params": dict(r.params),
                    **{f"param_{k}": r.params.get(k) for k in self.param_names},
                    "metric": self_v,
                    "neighbor_mean": nb_mean,
                    "plateau_score": score,
                    "n_neighbors": len(nb_vals),
                }
            )
        rows.sort(key=lambda x: (x["plateau_score"] is not None, x["plateau_score"] or float("-inf")), reverse=True)
        return rows

    def top_configs(self, n: int = 10, metric: str = "net_sharpe", *, by: str = "metric") -> list[dict[str, Any]]:
        """Top parameter combos by metric or plateau score (``by='plateau'``)."""
        if by == "plateau":
            rows = self.robustness(metric)
        else:
            rows = [
                {
                    "params": dict(r.params),
                    **{f"param_{k}": r.params.get(k) for k in self.param_names},
                    "metric": r.stats().get(metric),
                }
                for r in self.results
            ]
            rows.sort(key=lambda x: (x["metric"] is not None, x["metric"] if x["metric"] is not None else float("-inf")), reverse=True)
        return rows[: int(n)]

    def validation_report(
        self,
        *,
        metric: str = "net_sharpe",
        n_splits: int = 10,
        max_combos: int = 256,
        purge_days: int = 0,
        embargo_days: int = 0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """PBO (CSCV) across the sweep's daily return matrix + DSR of the best result."""
        rets = []
        for r in self.results:
            rets.append(_metrics.daily_returns(r.day_eq, base=1.0))
        if not rets:
            return {"pbo": None, "note": "empty sweep"}
        ln = min(len(x) for x in rets)
        mat = np.stack([x[:ln] for x in rets], axis=1)
        pbo = _val.pbo_cscv(
            mat, n_splits=n_splits, purge_days=purge_days,
            embargo_days=embargo_days, max_combos=max_combos, seed=seed,
        )
        per_trial = []
        for j in range(mat.shape[1]):
            col = mat[:, j]
            col = col[np.isfinite(col)]
            sd = float(np.std(col, ddof=1)) if len(col) > 1 else 0.0
            per_trial.append(float(np.mean(col) / sd) if sd > 0 else 0.0)
        var_sr = float(np.var(per_trial, ddof=1)) if len(per_trial) > 1 else 0.0
        best = self.best(metric)
        dsr = None
        if best is not None:
            dsr = _val.deflated_sharpe_ratio(
                _metrics.daily_returns(best.day_eq, base=1.0),
                n_trials=max(1, len(self.results)), var_sr=var_sr,
            )
        return {
            "pbo": pbo,
            "dsr": dsr,
            "var_sr": var_sr,
            "n_trials": len(self.results),
            "best_params": dict(best.params) if best is not None else None,
        }

    def to_parquet(self, path: str) -> None:
        df = self.to_dataframe()
        if hasattr(df, "to_parquet"):
            df.to_parquet(path)
        else:  # pragma: no cover
            import pandas as pd

            pd.DataFrame(df).to_parquet(path)

    def save(self, directory: str, *, metric: str = "net_sharpe") -> dict[str, str]:
        import json
        import os

        os.makedirs(directory, exist_ok=True)
        out: dict[str, str] = {}
        try:
            pth = os.path.join(directory, "sweep.parquet")
            self.to_parquet(pth)
            out["sweep"] = pth
        except Exception:  # pragma: no cover
            pass
        best = self.best(metric)
        if best is not None:
            out.update(best.export(os.path.join(directory, "best")))
        rob_path = os.path.join(directory, "robustness.json")
        with open(rob_path, "w", encoding="utf-8") as fh:
            json.dump(self.robustness(metric), fh, indent=2, default=str)
        out["robustness"] = rob_path
        return out


class WalkForwardResult:
    def __init__(self, windows: list[dict[str, Any]], combined_equity: np.ndarray, params: Sequence[str]):
        self.windows = windows
        self.combined_equity = np.asarray(combined_equity, dtype=np.float64)
        self.param_names = list(params)

    @property
    def positive_frac(self) -> float | None:
        if not self.windows:
            return None
        return float(sum(1 for w in self.windows if w.get("test_return_pct", 0.0) > 0.0) / len(self.windows))

    def to_dataframe(self):
        try:
            import pandas as pd

            return pd.DataFrame(self.windows)
        except ImportError:  # pragma: no cover
            return self.windows

    def summary(self) -> dict[str, Any]:
        return {
            "n_windows": len(self.windows),
            "positive_frac": self.positive_frac,
            "mean_test_return_pct": (
                float(np.mean([w["test_return_pct"] for w in self.windows])) if self.windows else None
            ),
            "combined_return_pct": float((self.combined_equity[-1] - 1.0) * 100.0) if len(self.combined_equity) else None,
        }


class Strategy:
    """Fluent strategy definition for KolibriBT."""

    def __init__(self, name: str = "strategy") -> None:
        self.name = str(name)
        self._rules: dict[str, Any] = {
            "long_entry": None,
            "short_entry": None,
            "long_exit": None,
            "short_exit": None,
        }
        self.params_spec: dict[str, list[Any]] = {}
        self.stop_spec: dict[str, Any] = {}
        self.tp_spec: dict[str, Any] = {}
        self.contracts: float = 1.0
        self.fee_spec: dict[str, Any] = {}
        self.slip_spec: dict[str, Any] = {}
        self.init_cash: float = 100_000.0
        self.multiplier: float = 1.0
        self.trail_spec: dict[str, Any] = {}
        self.be_spec: dict[str, Any] = {}
        self.max_bars: int = 0
        self.sizing_mode: str = "fixed"
        self.sizing_value: float | None = None
        self.entry_order_spec: dict[str, Any] = {"type": "market"}
        self.partial_spec: dict[str, Any] = {}
        self._compiled: dict[tuple, CompiledExpression] = {}

    @classmethod
    def create(cls, name: str = "strategy") -> "Strategy":
        return cls(name)

    # ---- rule builders ----
    def long_entry(self, rule: Any) -> "Strategy":
        self._rules["long_entry"] = rule
        return self

    def short_entry(self, rule: Any) -> "Strategy":
        self._rules["short_entry"] = rule
        return self

    def long_exit(self, rule: Any) -> "Strategy":
        self._rules["long_exit"] = rule
        return self

    def short_exit(self, rule: Any) -> "Strategy":
        self._rules["short_exit"] = rule
        return self

    def params(self, **grid: Any) -> "Strategy":
        for k, v in grid.items():
            if isinstance(v, (list, tuple, np.ndarray)):
                vals = list(v)
            else:
                vals = [v]
            self.params_spec[str(k)] = vals
        return self

    def param(self, name: str, values: Any) -> "Strategy":
        return self.params(**{name: values})

    # ---- risk & costs ----
    def stop_loss(self, *, ticks: float | None = None, tick_size: float | None = None, pct: float | None = None, fraction: float | None = None) -> "Strategy":
        self.stop_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def take_profit(self, *, ticks: float | None = None, tick_size: float | None = None, pct: float | None = None, fraction: float | None = None) -> "Strategy":
        self.tp_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def size(self, contracts: float = 1.0) -> "Strategy":
        if contracts <= 0:
            raise ValueError("contracts must be positive")
        self.contracts = float(contracts)
        return self

    def fees(self, *, frac: float | None = None, per_side: float | None = None) -> "Strategy":
        self.fee_spec = {"frac": frac, "per_side": per_side}
        return self

    def slippage(self, *, frac: float | None = None, ticks: float | None = None, tick_size: float | None = None) -> "Strategy":
        self.slip_spec = {"frac": frac, "ticks": ticks, "tick_size": tick_size}
        return self

    def trailing_stop(
        self,
        *,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
    ) -> "Strategy":
        """Trailing stop distance (from the best price since entry)."""
        self.trail_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def breakeven(
        self,
        *,
        trigger: float | None = None,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
    ) -> "Strategy":
        """Move the stop to entry once price moves ``trigger`` (fraction) in favour."""
        self.be_spec = {"trigger": trigger, "ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def exit_after_bars(self, n: int) -> "Strategy":
        """Time exit at the open of entry_bar + ``n`` bars."""
        if int(n) <= 0:
            raise ValueError("n must be >= 1")
        self.max_bars = int(n)
        return self

    def sizing(self, mode: str = "fixed", value: float | None = None) -> "Strategy":
        """Position sizing: fixed contracts, risk fraction (needs stop), notional, leverage."""
        if mode not in ("fixed", "risk", "notional", "leverage"):
            raise ValueError(f"unknown sizing mode {mode!r}")
        self.sizing_mode = mode
        self.sizing_value = None if value is None else float(value)
        return self

    def entry_orders(
        self,
        type: str = "market",
        *,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
        ttl_bars: int = 1,
    ) -> "Strategy":
        """Entry order type: ``market`` (next open), ``limit`` or ``stop``.

        For limit/stop the order level is offset from the signal bar's close by
        ``ticks``/``pct``/``fraction`` (default 0). ``ttl_bars`` = validity in
        bars (0 = until the end of data).
        """
        if type not in ("market", "limit", "stop"):
            raise ValueError(f"unknown entry order type {type!r}")
        self.entry_order_spec = {
            "type": type, "ticks": ticks, "tick_size": tick_size,
            "pct": pct, "fraction": fraction, "ttl_bars": int(ttl_bars),
        }
        return self

    def partial_take_profit(
        self,
        fraction: float = 0.5,
        *,
        second_target_ticks: float | None = None,
        second_target_pct: float | None = None,
        second_target_fraction: float | None = None,
        tick_size: float | None = None,
    ) -> "Strategy":
        """Close ``fraction`` of the position at the take-profit and keep the rest.

        The remainder keeps the same stop; if a second target is given it is
        used for the remainder, otherwise the remainder has no take-profit.
        """
        if not (0.0 < float(fraction) < 1.0):
            raise ValueError("fraction must be in (0, 1)")
        self.partial_spec = {
            "fraction": float(fraction),
            "second_target_ticks": second_target_ticks,
            "second_target_pct": second_target_pct,
            "second_target_fraction": second_target_fraction,
            "tick_size": tick_size,
        }
        return self

    def initial_cash(self, value: float) -> "Strategy":
        if value <= 0:
            raise ValueError("initial_cash must be positive")
        self.init_cash = float(value)
        return self

    def price_multiplier(self, value: float) -> "Strategy":
        if value <= 0:
            raise ValueError("price_multiplier must be positive")
        self.multiplier = float(value)
        return self

    # ---- context ----
    def _param_names(self, extra: Iterable[str] = ()) -> list[str]:
        names = list(self.params_spec.keys())
        for n in extra:
            if n not in names:
                names.append(n)
        return names

    def _compile_rule(self, key: str, columns: Sequence[str], param_names: Sequence[str]) -> CompiledExpression | None:
        rule = self._rules.get(key)
        if rule is None:
            return None
        if not isinstance(rule, str):
            return None  # precomputed boolean array
        ck = (key, rule, tuple(columns), tuple(param_names))
        ce = self._compiled.get(ck)
        if ce is None:
            ce = compile_expression(rule, columns, param_names)
            self._compiled[ck] = ce
        return ce

    def _context(
        self,
        data: Any,
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        blocks: tuple | None = None,
    ) -> dict[str, Any]:
        frame = _io.to_frame(data)
        n = frame["close"].shape[0]
        mult = float(self.multiplier)
        if mult != 1.0:
            frame = dict(frame)
            for k in ("open", "high", "low", "close"):
                frame[k] = np.ascontiguousarray(frame[k] * mult, dtype=np.float64)
        if day_end is None:
            if day_ids is not None:
                ids = np.asarray(day_ids).reshape(-1)
                if ids.shape[0] != n:
                    raise ValueError("day_ids must match number of bars")
                change = np.flatnonzero(ids[1:] != ids[:-1])
                day_end = np.concatenate((change, [n - 1])).astype(np.int64)
                if day_labels is None:
                    day_labels = [str(ids[i]) for i in day_end]
            elif "ts_event" in frame:
                _, de, lab = _io.trading_day_arrays(frame["ts_event"], tz=tz, roll_hour=roll_hour)
                day_end = de
                if day_labels is None:
                    day_labels = lab
            else:
                day_end = np.array([n - 1], dtype=np.int64)
                if day_labels is None:
                    day_labels = ["day-1"]
        de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
        if de.shape[0] and (int(de.min()) < 0 or int(de.max()) >= n):
            raise ValueError("day_end indices out of range")
        if de.shape[0] > 1 and np.any(np.diff(de) <= 0):
            raise ValueError("day_end must be strictly increasing")
        if blocks is None:
            blocks = kbt.prepare_blocks(frame["high"], frame["low"])
        med_close = float(np.median(frame["close"][: max(1, int(de[0]) + 1)])) if de.shape[0] else float(np.median(frame["close"]))
        if not math.isfinite(med_close) or med_close <= 0:
            med_close = float(np.median(frame["close"]))
        return {
            "frame": frame,
            "n": n,
            "day_end": de,
            "day_labels": list(day_labels) if day_labels is not None else None,
            "blocks": blocks,
            "med_close": med_close,
            "columns": {k: v for k, v in frame.items() if k != "ts_event"},
            "static_bits": {},
        }

    def _fractions(self, ctx: dict[str, Any], params: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        med = float(ctx["med_close"])
        mult = float(self.multiplier)

        def _frac(spec: dict[str, Any], param_name: str, default_key: str = "ticks") -> float:
            if not spec:
                return 0.0
            for key in ("fraction", "pct", "trigger"):
                if spec.get(key) is not None:
                    v = float(spec[key])
                    return v / 100.0 if key == "pct" else v
            ticks = spec.get("ticks")
            if ticks is None and param_name in params:
                ticks = params.get(param_name)
            if ticks is None:
                return 0.0
            ts = spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            return float(ticks) * ts * mult / med

        sl = _frac(self.stop_spec, "stop_ticks")
        tp = _frac(self.tp_spec, "target_ticks")
        trail = _frac(self.trail_spec, "trail_ticks")
        be = _frac(self.be_spec, "be_trigger", default_key="trigger")
        if self.fee_spec.get("frac") is not None:
            fee_frac = float(self.fee_spec["frac"])
        elif self.fee_spec.get("per_side") is not None:
            fee_frac = float(self.fee_spec["per_side"]) / med
        else:
            fee_frac = 0.0
        if self.slip_spec.get("frac") is not None:
            slip_frac = float(self.slip_spec["frac"])
        elif self.slip_spec.get("ticks") is not None:
            ts = self.slip_spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            slip_frac = float(self.slip_spec["ticks"]) * ts * mult / med
        else:
            slip_frac = 0.0
        return float(sl), float(tp), float(fee_frac), float(slip_frac), float(trail), float(be)

    def _bits_for_rule(
        self,
        key: str,
        ctx: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
    ) -> np.ndarray:
        rule = self._rules.get(key)
        n = int(ctx["n"])
        if rule is None:
            return _to_bits(np.zeros(n, dtype=np.bool_))
        if not isinstance(rule, str):
            arr = np.asarray(rule, dtype=np.bool_).reshape(-1)
            if arr.shape[0] != n:
                raise ValueError(f"rule {key!r} array length {arr.shape[0]} != {n}")
            return _to_bits(arr)
        ce = self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        assert ce is not None
        if not ce.params:
            cache = ctx["static_bits"]
            b = cache.get((key, ce.expr))
            if b is None:
                b = ce.eval_bits(ctx["columns"], params, n)
                cache[(key, ce.expr)] = b
            return b
        return ce.eval_bits(ctx["columns"], params, n)

    def _use_advanced(self, trail: float, be: float) -> bool:
        return (
            trail > 0.0
            or be > 0.0
            or self.max_bars > 0
            or self.sizing_mode != "fixed"
            or self.entry_order_spec.get("type", "market") != "market"
            or bool(self.partial_spec)
        )

    def _order_and_partial(self, ctx: dict[str, Any]) -> tuple[str, float, int, float, float]:
        med = float(ctx["med_close"])
        mult = float(self.multiplier)
        spec = self.entry_order_spec or {"type": "market"}
        otype = str(spec.get("type", "market"))
        off = 0.0
        if spec.get("fraction") is not None:
            off = float(spec["fraction"])
        elif spec.get("pct") is not None:
            off = float(spec["pct"]) / 100.0
        elif spec.get("ticks") is not None:
            ts = spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            off = float(spec["ticks"]) * ts * mult / med
        ttl = int(spec.get("ttl_bars", 1)) if otype != "market" else 1
        ps = self.partial_spec or {}
        pfrac = float(ps.get("fraction", 0.0)) if ps else 0.0
        tp2 = 0.0
        if ps:
            if ps.get("second_target_fraction") is not None:
                tp2 = float(ps["second_target_fraction"])
            elif ps.get("second_target_pct") is not None:
                tp2 = float(ps["second_target_pct"]) / 100.0
            elif ps.get("second_target_ticks") is not None:
                ts = ps.get("tick_size")
                ts = float(ts) if ts is not None else 1.0
                tp2 = float(ps["second_target_ticks"]) * ts * mult / med
        return otype, float(off), ttl, pfrac, float(tp2)

    def _run_one(
        self,
        ctx: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
        *,
        name: str | None = None,
        record_trades: bool = True,
        symbol: str | None = None,
    ) -> Result:
        n = int(ctx["n"])
        if _rust.backend() == "rust" and _rust.strategy_available() and all(
            self._rules.get(k) is None or isinstance(self._rules.get(k), str)
            for k in ("long_entry", "short_entry", "long_exit", "short_exit")
        ):
            sl_r, tp_r, fee_r, slip_r, trail_r, be_r = self._fractions(ctx, params)
            otype_r, off_r, ttl_r, pfrac_r, tp2_r = self._order_and_partial(ctx)
            size_val_r = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            size_mode_map = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}
            order_map = {"market": 0, "limit": 1, "stop": 2}
            rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
            p_values = []
            missing = None
            for pn in param_names:
                if pn not in params:
                    missing = pn
                    break
                p_values.append(float(params[pn]))
            if missing is None:
                try:
                    out_r = _rust.strategy_run(
                        ctx["frame"], ctx["columns"], rule_strings, param_names, p_values, ctx["day_end"],
                        float(self.contracts), float(sl_r), float(tp_r), float(fee_r), float(slip_r), float(self.init_cash),
                        float(trail_r), float(be_r), int(self.max_bars),
                        size_mode_map.get(self.sizing_mode, 0), float(size_val_r),
                        order_map.get(otype_r, 0), float(off_r), int(ttl_r),
                        float(pfrac_r), float(tp2_r), bool(record_trades),
                    )
                    trade_arrays = None
                    if record_trades:
                        trade_arrays = {k2: out_r[k2] for k2 in ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason")}
                    return Result(
                        name=name or self.name, params=params,
                        day_eq=out_r["day_eq"] / float(self.init_cash), pnls=out_r["pnls"],
                        n_trades=out_r["n_trades"], max_drawdown_pct=float(out_r["max_drawdown_pct"]),
                        max_drawdown_duration_bars=int(out_r["max_drawdown_duration_bars"]),
                        init_cash=float(self.init_cash), day_labels=ctx.get("day_labels"),
                        n_bars=n,
                        extra={"sl_stop": sl_r, "tp_stop": tp_r, "fee_frac": fee_r, "slip_frac": slip_r, "trail_frac": trail_r, "be_trigger_frac": be_r},
                        trade_arrays=trade_arrays, symbol=symbol,
                    )
                except Exception as exc:
                    if "RuleError" in type(exc).__name__ or "missing" in str(exc):
                        raise
        bits = {k: self._bits_for_rule(k, ctx, params, param_names) for k in ("long_entry", "short_entry", "long_exit", "short_exit")}
        le = bits["long_entry"]
        se = bits["short_entry"]
        e_long = le & ~se
        e_short = se & ~le
        sl, tp, fee_frac, slip_frac, trail, be = self._fractions(ctx, params)
        otype, off, ttl, pfrac, tp2 = self._order_and_partial(ctx)
        fr = ctx["frame"]
        adv = self._use_advanced(trail, be)
        if adv or record_trades:
            size_value = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            out = simulate_advanced(
                open_=fr["open"],
                high=fr["high"],
                low=fr["low"],
                close=fr["close"],
                long_bits=e_long,
                short_bits=e_short,
                exit_long_bits=bits["long_exit"],
                exit_short_bits=bits["short_exit"],
                day_end=ctx["day_end"],
                contracts=float(self.contracts),
                sl_stop=sl,
                tp_stop=tp,
                fees_frac=fee_frac,
                slip_frac=slip_frac,
                init_cash=float(self.init_cash),
                trail_frac=trail,
                be_trigger_frac=be,
                max_bars=int(self.max_bars),
                sizing_mode=self.sizing_mode,
                size_value=float(size_value),
                entry_order_type=otype,
                entry_offset_frac=off,
                entry_ttl_bars=ttl,
                partial_frac=pfrac,
                tp2_frac=tp2,
                record_trades=bool(record_trades),
            )
            day_eq_usd = out["day_eq"]
            pnls = out["pnls"]
            nt = out["n_trades"]
            mdd = out["max_drawdown_pct"]
            mdur = out["max_drawdown_duration_bars"]
            trade_arrays = None
            if record_trades:
                trade_arrays = {
                    "entry_idx": out["entry_idx"],
                    "exit_idx": out["exit_idx"],
                    "entry_price": out["entry_price"],
                    "exit_price": out["exit_price"],
                    "side": out["side"],
                    "reason": out["reason"],
                }
        else:
            hi, lo, bs = ctx["blocks"]
            if _rust.backend() == "rust":
                rr = _rust.simulate_fast_bits(
                    open_=fr["open"], high=fr["high"], low=fr["low"], close=fr["close"],
                    long_bits=e_long, short_bits=e_short,
                    exit_long_bits=bits["long_exit"], exit_short_bits=bits["short_exit"],
                    day_end=ctx["day_end"], blocks=(hi, lo, bs),
                    contracts=float(self.contracts), sl_stop=float(sl), tp_stop=float(tp),
                    fees_frac=float(fee_frac), slip_frac=float(slip_frac),
                    init_cash=float(self.init_cash),
                )
                day_eq_usd = rr["day_eq"]
                pnls = rr["pnls"]
                nt = rr["n_trades"]
                mdd = rr["max_drawdown_pct"]
                mdur = rr["max_drawdown_duration_bars"]
            else:
                day_eq_usd, pnls, nt, mdd, mdur = kbt.simulate_fast_bits_nb(
                    fr["open"],
                    fr["high"],
                    fr["low"],
                    fr["close"],
                    e_long,
                    e_short,
                    bits["long_exit"],
                    bits["short_exit"],
                    ctx["day_end"],
                    hi,
                    lo,
                    bs,
                    float(self.contracts),
                    float(sl),
                    float(tp),
                    float(fee_frac),
                    float(slip_frac),
                    float(self.init_cash),
                )
            trade_arrays = None
        return Result(
            name=name or self.name,
            params=params,
            day_eq=day_eq_usd / float(self.init_cash),
            pnls=pnls,
            n_trades=nt,
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=ctx.get("day_labels"),
            n_bars=n,
            extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac, "trail_frac": trail, "be_trigger_frac": be},
            trade_arrays=trade_arrays,
            symbol=symbol,
        )

    # ---- multi-symbol helpers ----
    @staticmethod
    def _is_multi(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        if any(k in data for k in ("open", "high", "low", "close")):
            return False
        return len(data) > 0 and all(isinstance(v, (dict,)) or hasattr(v, "columns") for v in data.values())

    def _run_multi(
        self,
        data: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        record_trades: bool = True,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        weights: dict[str, float] | None = None,
    ) -> Result:
        symbols = list(data.keys())
        parts: list[tuple[str, Result]] = []
        for sym in symbols:
            ctx = self._context(data[sym], day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
            parts.append((sym, self._run_one(ctx, params, param_names, record_trades=record_trades, symbol=sym)))
        n_days = len(parts[0][1].day_eq)
        for _, r in parts:
            if len(r.day_eq) != n_days:
                raise ValueError("multi-symbol runs must share the same number of trading days")
        if weights is None:
            w = {sym: 1.0 / len(symbols) for sym in symbols}
        else:
            tot = float(sum(float(weights.get(sym, 0.0)) for sym in symbols))
            if tot <= 0:
                raise ValueError("weights must sum to a positive value")
            w = {sym: float(weights.get(sym, 0.0)) / tot for sym in symbols}
        rets = []
        for sym, r in parts:
            rets.append(_metrics.daily_returns(r.day_eq, base=1.0) * w[sym])
        port_d = np.sum(np.stack(rets, axis=0), axis=0)
        port_eq = np.cumprod(1.0 + port_d)
        port_eq = port_eq / port_eq[0] if port_eq[0] != 0 else port_eq
        pnls = np.concatenate([r.pnls for _, r in parts]) if parts else np.empty(0)
        ta: dict[str, np.ndarray] | None = None
        if record_trades and all(r.trade_arrays is not None for _, r in parts):
            fields = ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason")
            ta = {f: np.concatenate([r.trade_arrays[f] for _, r in parts]) for f in fields}
            ta["symbol"] = np.array([sym for sym, r in parts for _ in range(len(r.pnls))], dtype=object)
        mdd = _metrics.max_drawdown(port_eq)
        mdur = _metrics.drawdown_duration(port_eq)
        return Result(
            name=self.name,
            params=params,
            day_eq=port_eq,
            pnls=pnls,
            n_trades=int(sum(r.n_trades for _, r in parts)),
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=parts[0][1].day_labels,
            n_bars=parts[0][1].n_bars,
            extra={"symbols": symbols, "weights": w},
            trade_arrays=ta,
            symbol=None,
        )

    # ---- public run/sweep ----
    def run(
        self,
        data: Any,
        *,
        params: dict[str, Any] | None = None,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        record_trades: bool = True,
        weights: dict[str, float] | None = None,
    ) -> Result:
        """Run the strategy once on ``data`` (frame/dict or ``{symbol: frame}``)."""
        p = dict(params or {})
        param_names = self._param_names(list(p.keys()))
        if self._is_multi(data):
            for key in self._rules:
                first = next(iter(data.values()))
                cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
                self._compile_rule(key, cols, param_names)
            return self._run_multi(
                data, p, param_names, day_end=day_end, day_ids=day_ids,
                day_labels=day_labels, record_trades=record_trades, tz=tz,
                roll_hour=roll_hour, weights=weights,
            )
        cols_all = tuple(k for k in _io.to_frame(data).keys() if k != "ts_event")
        for key in self._rules:
            self._compile_rule(key, cols_all, param_names)
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
        return self._run_one(ctx, p, param_names, record_trades=record_trades)

    def sweep(
        self,
        data: Any,
        params_grid: dict[str, Sequence[Any]] | None = None,
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        workers: int | None = None,
        day_slice: tuple[int, int] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        weights: dict[str, float] | None = None,
    ) -> SweepResult:
        """Run every combination of ``params_grid`` (default: declared params)."""
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        param_names = self._param_names(names)
        multi = self._is_multi(data)
        if multi:
            first = next(iter(data.values()))
            cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
            for key in self._rules:
                self._compile_rule(key, cols, param_names)
            ctx = None
        else:
            ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
            ctx = self._slice_context(ctx, day_slice) if day_slice is not None else ctx
            for key in self._rules:
                self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        # Fast batch path for the common threshold template:
        # long_entry: col > p, short_entry: col < -p, param-independent exits,
        # no advanced features. Equivalent to the per-config path (numba/Rust
        # batch sweep over the same feature with the same semantics).
        tmpl = self._threshold_template(ctx if not multi else None, grid, names, multi)
        if tmpl is not None:
            col, pname, thrs, xl_bits, xs_bits, sl, tp, fee_frac, slip_frac = tmpl
            if workers is None:
                workers = min(4, os.cpu_count() or 1)
            res = kbt.sweep_thresholds(
                ctx["columns"][col], [float(t) for t in thrs],
                exit_long_bars=self._bits_to_indices(xl_bits, ctx["n"]),
                exit_short_bars=self._bits_to_indices(xs_bits, ctx["n"]),
                open_=ctx["frame"]["open"], high=ctx["frame"]["high"],
                low=ctx["frame"]["low"], close=ctx["frame"]["close"],
                day_end=ctx["day_end"], blocks=ctx["blocks"], contracts=float(self.contracts),
                sl_stop=float(sl), tp_stop=float(tp), fees_frac=float(fee_frac),
                slip_frac=float(slip_frac), init_cash=float(self.init_cash),
                workers=int(workers),
            )
            out: list[Result] = []
            for r in res:
                out.append(Result(
                    name=self.name,
                    params={pname: r["threshold"]},
                    day_eq=r["day_eq"] / float(self.init_cash),
                    pnls=r["pnls"],
                    n_trades=r["n_trades"],
                    max_drawdown_pct=float(r["max_drawdown_pct"]),
                    max_drawdown_duration_bars=int(r["max_drawdown_duration_bars"]),
                    init_cash=float(self.init_cash),
                    day_labels=ctx.get("day_labels"),
                    n_bars=int(ctx["n"]),
                    extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac},
                    trade_arrays=None,
                    symbol=None,
                ))
            return SweepResult(out, [pname], {pname: thrs})

        if names:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))]
        else:
            combos = [{}]
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        workers = max(1, min(int(workers), len(combos))) if combos else 1

        def _job(p: dict[str, Any]) -> Result:
            if multi:
                return self._run_multi(
                    data, p, param_names, day_end=day_end, day_ids=day_ids,
                    day_labels=day_labels, record_trades=False, tz=tz,
                    roll_hour=roll_hour, weights=weights,
                )
            return self._run_one(ctx, p, param_names, record_trades=False)

        if workers == 1 or len(combos) <= 1:
            results = [_job(p) for p in combos]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_job, combos))
        return SweepResult(results, names, grid)

    def random_sweep(
        self,
        data: Any,
        param_space: dict[str, Any],
        n_samples: int = 100,
        *,
        seed: int = 42,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        workers: int | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
    ) -> SweepResult:
        """Randomly sample ``n_samples`` parameter combos from ``param_space``.

        Each entry is either a list/tuple of discrete values, or ``(low, high)``
        (numeric tuple with low < high) for a uniform continuous range.
        """
        rng = np.random.default_rng(int(seed))
        names = list(param_space.keys())
        sampled: dict[str, list[Any]] = {k: [] for k in names}
        combos: list[dict[str, Any]] = []
        for _ in range(int(n_samples)):
            p: dict[str, Any] = {}
            for k in names:
                spec = param_space[k]
                if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(x, (int, float)) for x in spec) and spec[0] != spec[1]:
                    lo, hi = float(spec[0]), float(spec[1])
                    if lo > hi:
                        lo, hi = hi, lo
                    p[k] = float(rng.uniform(lo, hi))
                else:
                    vals = list(spec) if isinstance(spec, (list, tuple, np.ndarray)) else [spec]
                    p[k] = vals[int(rng.integers(0, len(vals)))]
                sampled[k].append(p[k])
            combos.append(p)
        grid = {k: sorted(set(v)) if all(isinstance(x, (int, float)) for x in v) else list(dict.fromkeys(v)) for k, v in sampled.items()}
        param_names = self._param_names(names)
        multi = self._is_multi(data)
        if multi:
            first = next(iter(data.values()))
            cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
            for key in self._rules:
                self._compile_rule(key, cols, param_names)
            ctx = None
        else:
            ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
            for key in self._rules:
                self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        workers = max(1, min(int(workers), len(combos))) if combos else 1

        def _job(p: dict[str, Any]) -> Result:
            if multi:
                return self._run_multi(
                    data, p, param_names, day_end=day_end, day_ids=day_ids,
                    day_labels=day_labels, record_trades=False, tz=tz,
                    roll_hour=roll_hour,
                )
            return self._run_one(ctx, p, param_names, record_trades=False)

        if workers == 1 or len(combos) <= 1:
            results = [_job(p) for p in combos]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_job, combos))
        return SweepResult(results, names, grid)

    @staticmethod
    def _bits_to_indices(bits: np.ndarray, n: int) -> np.ndarray:
        raw = np.ascontiguousarray(bits).view(np.uint8)
        arr = np.unpackbits(raw, bitorder="little")[:n]
        return np.flatnonzero(arr).astype(np.int64)

    def _threshold_template(self, ctx: dict[str, Any] | None, grid: dict[str, list[Any]], names: list[str], multi: bool):
        """Detect ``long: col > p, short: col < -p`` with param-free exits.

        Returns ``(col, pname, thresholds, xl_bits, xs_bits, sl, tp, fee_frac,
        slip_frac)`` when the strategy is exactly this template and no advanced
        feature is enabled, else ``None``.
        """
        if multi or ctx is None or len(names) != 1:
            return None
        if self.trail_spec or self.be_spec or self.max_bars > 0 or self.sizing_mode != "fixed":
            return None
        if bool(self.partial_spec) or self.entry_order_spec.get("type", "market") != "market":
            return None
        pname = names[0]
        if pname in ("stop_ticks", "target_ticks", "rr"):
            return None
        thr_vals = grid.get(pname, [])
        if not thr_vals or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in thr_vals):
            return None
        rules = self._rules
        if not all(isinstance(rules.get(k), (str, type(None))) for k in ("long_entry", "short_entry", "long_exit", "short_exit")):
            return None
        try:
            long_tree = ast.parse(str(rules.get("long_entry")), mode="eval").body
            short_tree = ast.parse(str(rules.get("short_entry")), mode="eval").body
        except SyntaxError:
            return None

        def is_col_op_param(node: ast.AST, col_op: type) -> str | None:
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
                return None
            if not isinstance(node.ops[0], col_op):
                return None
            left, right = node.left, node.comparators[0]
            if isinstance(left, ast.Name) and left.id in ctx["columns"]:
                if isinstance(right, ast.Name) and right.id == pname:
                    return left.id
            return None

        def is_col_op_neg_param(node: ast.AST) -> str | None:
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
                return None
            if not isinstance(node.ops[0], ast.Lt):
                return None
            left, right = node.left, node.comparators[0]
            if not (isinstance(left, ast.Name) and left.id in ctx["columns"]):
                return None
            if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub) and isinstance(right.operand, ast.Name) and right.operand.id == pname:
                return left.id
            return None

        col = is_col_op_param(long_tree, ast.Gt)
        col_s = is_col_op_neg_param(short_tree)
        if col is None or col_s is None or col != col_s:
            return None
        # exits must be param-independent
        param_names = [pname]
        try:
            for key in ("long_exit", "short_exit"):
                rule = rules.get(key)
                if isinstance(rule, str):
                    ce = self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
                    if ce is not None and pname in ce.params:
                        return None
        except RuleError:
            return None
        # risk fractions must not depend on the swept param
        sl, tp, fee_frac, slip_frac, trail, be = self._fractions(ctx, {})
        if trail > 0.0 or be > 0.0:
            return None
        dummy = {pname: float(thr_vals[0])}
        params_any = dummy
        xl_bits = self._bits_for_rule("long_exit", ctx, params_any, param_names)
        xs_bits = self._bits_for_rule("short_exit", ctx, params_any, param_names)
        return col, pname, list(thr_vals), xl_bits, xs_bits, sl, tp, fee_frac, slip_frac

    def _slice_context(self, ctx: dict[str, Any], day_slice: tuple[int, int] | None) -> dict[str, Any]:
        if day_slice is None:
            return ctx
        de_orig = ctx["day_end"]
        ndays = len(de_orig)
        d0, d1 = int(day_slice[0]), min(int(day_slice[1]), ndays)
        if d0 < 0 or d0 >= d1:
            raise ValueError("invalid day slice")
        bar_start = 0 if d0 == 0 else int(de_orig[d0 - 1]) + 1
        bar_end = int(de_orig[d1 - 1]) + 1
        frame = ctx["frame"]
        new_frame = {k: np.ascontiguousarray(v[bar_start:bar_end]) for k, v in frame.items()}
        new_de = (de_orig[d0:d1] - bar_start).astype(np.int64)
        new_labels = ctx["day_labels"][d0:d1] if ctx.get("day_labels") is not None else None
        med_close = float(np.median(new_frame["close"])) if len(new_frame["close"]) else ctx["med_close"]
        return {
            "frame": new_frame,
            "n": int(bar_end - bar_start),
            "day_end": new_de,
            "day_labels": new_labels,
            "blocks": kbt.prepare_blocks(new_frame["high"], new_frame["low"]),
            "med_close": med_close,
            "columns": {k: v for k, v in new_frame.items() if k != "ts_event"},
            "static_bits": {},
        }

    def walk_forward(
        self,
        data: Any,
        params_grid: dict[str, Sequence[Any]] | None = None,
        *,
        train_days: int,
        test_days: int,
        anchored: bool = False,
        objective: str = "net_sharpe",
        workers: int | None = None,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
    ) -> WalkForwardResult:
        """Rolling/anchored walk-forward with parameter re-selection per window."""
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels)
        n_days = len(ctx["day_end"])
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        param_names = self._param_names(names)
        for key in self._rules:
            self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        windows: list[dict[str, Any]] = []
        eq_parts: list[np.ndarray] = []
        for space_idx, (train_days_idx, test_days_idx) in enumerate(
            _val.walk_forward_splits(n_days, train_days, test_days, anchored=anchored)
        ):
            train_ctx = self._slice_context(ctx, (int(train_days_idx[0]), int(train_days_idx[-1]) + 1))
            test_ctx = self._slice_context(ctx, (int(test_days_idx[0]), int(test_days_idx[-1]) + 1))
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))] if names else [{}]
            if workers is None:
                w = min(4, os.cpu_count() or 1)
            else:
                w = max(1, int(workers))
            w = max(1, min(w, len(combos))) if combos else 1

            def _job_train(p: dict[str, Any]) -> Result:
                return self._run_one(train_ctx, p, param_names, record_trades=False)

            if w == 1 or len(combos) <= 1:
                train_res = [_job_train(p) for p in combos]
            else:
                with ThreadPoolExecutor(max_workers=w) as ex:
                    train_res = list(ex.map(_job_train, combos))
            best_train = max(
                train_res,
                key=lambda r: (
                    float(r.stats().get(objective)) if r.stats().get(objective) is not None else float("-inf")
                ),
            )
            selected = dict(best_train.params)
            test_res = self._run_one(test_ctx, selected, param_names, record_trades=False)
            tst = test_res.stats()
            windows.append(
                {
                    "window": space_idx + 1,
                    "train_days": [int(train_days_idx[0]), int(train_days_idx[-1])],
                    "test_days": [int(test_days_idx[0]), int(test_days_idx[-1])],
                    "selected_params": selected,
                    "train_objective": best_train.stats().get(objective),
                    "test_return_pct": float(tst.get("net_return_pct") or 0.0),
                    "test_sharpe": tst.get("net_sharpe"),
                    "test_trades": tst.get("trades"),
                }
            )
            eq = test_res.day_eq
            if len(eq_parts):
                start_val = eq_parts[-1][-1]
                eq_parts.append(eq / eq[0] * start_val if eq[0] not in (0, np.nan) else eq)
            else:
                eq_parts.append(eq)
        combined = np.concatenate(eq_parts) if eq_parts else np.zeros(0, dtype=np.float64)
        return WalkForwardResult(windows, combined, names)


def from_signals(
    *,
    open_: Any,
    high: Any,
    low: Any,
    close: Any,
    long_entry: Any,
    long_exit: Any,
    short_entry: Any,
    short_exit: Any,
    day_end: Any,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    name: str = "signals",
    day_labels: Sequence[str] | None = None,
) -> Result:
    """Vectorbt-style convenience entry point from four boolean signal arrays."""
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    le = kbt.to_bits(np.asarray(long_entry, dtype=np.bool_).reshape(-1))
    lx = kbt.to_bits(np.asarray(long_exit, dtype=np.bool_).reshape(-1))
    se = kbt.to_bits(np.asarray(short_entry, dtype=np.bool_).reshape(-1))
    sx = kbt.to_bits(np.asarray(short_exit, dtype=np.bool_).reshape(-1))
    blocks = kbt.prepare_blocks(h, l)
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    if _rust.backend() == "rust":
        rr = _rust.simulate_fast_bits(
            open_=o, high=h, low=l, close=c,
            long_bits=le & ~se, short_bits=se & ~le,
            exit_long_bits=lx, exit_short_bits=sx,
            day_end=de, blocks=blocks,
            contracts=float(contracts), sl_stop=float(sl_stop or 0.0),
            tp_stop=float(tp_stop or 0.0), fees_frac=float(fees_frac),
            slip_frac=float(slip_frac), init_cash=float(init_cash),
        )
        day_eq = rr["day_eq"]
        pnls = rr["pnls"]
        nt = rr["n_trades"]
        mdd = rr["max_drawdown_pct"]
        mdur = rr["max_drawdown_duration_bars"]
    else:
        day_eq, pnls, nt, mdd, mdur = kbt.simulate_fast_bits_nb(
            o, h, l, c, le & ~se, se & ~le, lx, sx, de,
            blocks[0], blocks[1], blocks[2],
            float(contracts), float(sl_stop or 0.0), float(tp_stop or 0.0),
            float(fees_frac), float(slip_frac), float(init_cash),
        )
    return Result(
        name=name,
        params={},
        day_eq=day_eq / float(init_cash),
        pnls=pnls,
        n_trades=nt,
        max_drawdown_pct=float(mdd),
        max_drawdown_duration_bars=int(mdur),
        init_cash=float(init_cash),
        day_labels=day_labels,
        n_bars=n,
    )
