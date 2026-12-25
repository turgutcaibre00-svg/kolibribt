"""Strategy builder, results and sweeps for KolibriBT."""

from __future__ import annotations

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

    def trades(self, *, pandas: bool = True):
        """Closed-trade PnLs as a DataFrame (or list of dicts)."""
        rows = [{"trade": i + 1, "pnl": float(p)} for i, p in enumerate(self.pnls)]
        if pandas:
            try:
                import pandas as pd

                return pd.DataFrame(rows)
            except ImportError:  # pragma: no cover
                pass
        return rows

    def monthly_returns(self):
        return _metrics.monthly_returns(self.day_eq, self.day_labels)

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

    def _fractions(self, ctx: dict[str, Any], params: dict[str, Any]) -> tuple[float, float, float, float]:
        med = float(ctx["med_close"])
        mult = float(self.multiplier)

        def _frac(spec: dict[str, Any], param_name: str) -> float:
            if not spec:
                return 0.0
            if spec.get("fraction") is not None:
                return float(spec["fraction"])
            if spec.get("pct") is not None:
                return float(spec["pct"]) / 100.0
            ticks = spec.get("ticks")
            if ticks is None and param_name in params:
                ticks = params.get(param_name)
            if ticks is None:
                return 0.0
            ticks = float(ticks)
            ts = spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            return float(ticks) * ts * mult / med

        sl = _frac(self.stop_spec, "stop_ticks")
        tp = _frac(self.tp_spec, "target_ticks")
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
        return float(sl), float(tp), float(fee_frac), float(slip_frac)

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
                b = _to_bits(ce.eval(ctx["columns"], params, n))
                cache[(key, ce.expr)] = b
            return b
        return _to_bits(ce.eval(ctx["columns"], params, n))

    def _run_one(
        self,
        ctx: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
        *,
        name: str | None = None,
    ) -> Result:
        n = int(ctx["n"])
        bits = {k: self._bits_for_rule(k, ctx, params, param_names) for k in ("long_entry", "short_entry", "long_exit", "short_exit")}
        le = bits["long_entry"]
        se = bits["short_entry"]
        e_long = le & ~se
        e_short = se & ~le
        sl, tp, fee_frac, slip_frac = self._fractions(ctx, params)
        fr = ctx["frame"]
        hi, lo, bs = ctx["blocks"]
        day_eq, pnls, nt, mdd, mdur = kbt.simulate_fast_bits_nb(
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
        return Result(
            name=name or self.name,
            params=params,
            day_eq=day_eq / float(self.init_cash),
            pnls=pnls,
            n_trades=nt,
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=ctx.get("day_labels"),
            n_bars=n,
            extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac},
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
    ) -> Result:
        """Run the strategy once on ``data`` (DataFrame or dict of arrays)."""
        extra_params = list(params.keys()) if params else []
        param_names = self._param_names(extra_params)
        for key in self._rules:
            self._compile_rule(key, tuple(k for k in _io.to_frame(data).keys() if k != "ts_event"), param_names)
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
        return self._run_one(ctx, dict(params or {}), param_names)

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
    ) -> SweepResult:
        """Run every combination of ``params_grid`` (default: declared params)."""
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
        ctx = self._slice_context(ctx, day_slice) if day_slice is not None else ctx
        param_names = self._param_names(names)
        for key in self._rules:
            self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        if names:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))]
        else:
            combos = [{}]
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        workers = max(1, min(int(workers), len(combos))) if combos else 1

        def _job(p: dict[str, Any]) -> Result:
            return self._run_one(ctx, p, param_names)

        if workers == 1 or len(combos) <= 1:
            results = [_job(p) for p in combos]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_job, combos))
        return SweepResult(results, names, grid)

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
                return self._run_one(train_ctx, p, param_names)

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
            test_res = self._run_one(test_ctx, selected, param_names)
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
