"""Safe rule expression DSL parsed and evaluated by the Rust rule engine.

Supported syntax: numeric/boolean constants, column names, parameter names,
arithmetic (``+ - * / % **``), comparisons (``> >= < <= == !=``, chained
comparisons), boolean operators (``& | ~`` and ``and or not``), conditional
expressions (``x if cond else y``) and whitelisted indicator/helper calls
(``abs``, ``clip``, ``shift``, ``diff``, ``change``, ``rolling_mean``,
``rolling_std``, ``rolling_min``, ``rolling_max``, ``sma``, ``ema``, ``wma``,
``rsi``, ``atr``, ``vwap``, ``zscore``, ``cross_above``, ``cross_below``,
``sqrt``, ``exp``, ``log``, ``floor``, ``ceil``, ``round``, ``isnan``,
``where``, ``min``, ``max``, ``bb_upper``, ``bb_lower``).
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from . import _rust

__all__ = ["RuleError", "CompiledExpression", "compile_expression"]


class RuleError(ValueError):
    """Raised for invalid rule expressions or missing inputs."""


class CompiledExpression:
    """A validated rule expression evaluated by the Rust engine."""

    def __init__(
        self,
        expr: str,
        columns: list[str],
        params: list[str],
        func,
        code: str,
        bits_func=None,
    ) -> None:
        self.expr = expr
        self.columns = tuple(columns)
        self.params = tuple(params)
        self.func = func
        self.code = code
        self.bits_func = bits_func
        self.rust_rule = True

    def _eval_native(
        self,
        columns: dict[str, Any],
        params: dict[str, Any] | None,
        n: int | None,
        *,
        bits: bool,
    ):
        params = params or {}
        if not self.columns and not self.params:
            raise RuleError("rule expression does not reference any column or parameter")
        col_arrays = []
        for name in self.columns:
            if name not in columns:
                raise RuleError(f"missing column {name!r} for rule {self.expr!r}")
            col_arrays.append(np.ascontiguousarray(np.asarray(columns[name], dtype=np.float64).reshape(-1)))
        param_vals = []
        for name in self.params:
            if name not in params:
                raise RuleError(f"missing parameter {name!r} for rule {self.expr!r}")
            param_vals.append(float(params[name]))
        if bits and not col_arrays:
            raise RuleError("fused bitset evaluation needs at least one column")
        n_eff = int(col_arrays[0].shape[0]) if col_arrays else int(n or 1)
        if col_arrays and any(a.shape[0] != n_eff for a in col_arrays):
            raise RuleError(f"rule {self.expr!r} columns must have the same length")
        if n is not None and col_arrays and n_eff != int(n):
            raise RuleError(f"rule {self.expr!r} column length {n_eff}, expected {n}")
        try:
            arr = _rust.rule_eval(
                self.expr, col_arrays, list(self.columns),
                param_vals, list(self.params), n_eff, bits=bits,
            )
        except Exception as exc:
            raise RuleError(str(exc)) from exc
        if not bits and n is not None and arr.shape[0] != n:
            raise RuleError(f"rule {self.expr!r} returned length {arr.shape[0]}, expected {n}")
        return arr

    def eval(self, columns: dict[str, Any], params: dict[str, Any] | None = None, n: int | None = None) -> np.ndarray:
        return self._eval_native(columns, params, n, bits=False)

    def eval_bits(self, columns: dict[str, Any], params: dict[str, Any] | None = None, n: int | None = None) -> np.ndarray:
        """Evaluate directly to a bitset (uint64 words, little bit order)."""
        return self._eval_native(columns, params, n, bits=True)


_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...]], CompiledExpression] = {}


def compile_expression(
    expr: str,
    column_names: Iterable[str],
    param_names: Iterable[str] = (),
) -> CompiledExpression:
    """Parse, validate and compile a rule expression in the Rust rule engine.

    ``column_names`` and ``param_names`` must list every name that may be used
    in ``expr``. Unknown names raise :class:`RuleError`.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise RuleError("rule expression must be a non-empty string")
    column_names_list = list(column_names)
    param_names_list = list(param_names)
    key = (expr, tuple(column_names_list), tuple(param_names_list))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    try:
        uc, up, flags = _rust.rule_info(expr, column_names_list, param_names_list)
    except Exception as exc:
        raise RuleError(str(exc)) from exc
    used_cols = [column_names_list[i] for i in uc]
    used_params = [param_names_list[i] for i in up]
    is_bool_root = bool(flags & 1)
    has_call = bool(flags & 2)
    has_col = bool(flags & 4)
    bits_marker = (lambda *a, **k: None) if (is_bool_root and not has_call and has_col) else None
    ce = CompiledExpression(
        expr=expr,
        columns=used_cols,
        params=used_params,
        func=None,
        code=expr,
        bits_func=bits_marker,
    )
    _CACHE[key] = ce
    return ce
