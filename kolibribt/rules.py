"""Safe rule expression DSL compiled to numba kernels.

Examples
--------
>>> from kolibribt.rules import compile_expression
>>> rule = compile_expression("microprice_dev > thr & delta_norm > 0.0")
>>> mask = rule.eval({"microprice_dev": dev, "delta_norm": dn}, {"thr": 0.2})

Supported syntax: numeric/boolean constants, column names, parameter names,
arithmetic (``+ - * / % **``), comparisons (``> >= < <= == !=``, chained
comparisons), boolean operators (``& | ~`` and ``and or not``), conditional
expressions (``x if cond else y``) and whitelisted indicator/helper calls
(``abs``, ``clip``, ``shift``, ``diff``, ``change``, ``rolling_mean``,
``rolling_std``, ``rolling_min``, ``rolling_max``, ``sma``, ``ema``, ``wma``,
``rsi``, ``atr``, ``vwap``, ``zscore``, ``cross_above``, ``cross_below``,
``sqrt``, ``exp``, ``log``, ``floor``, ``ceil``, ``round``, ``isnan``,
``where``, ``min``, ``max``, ``bb_upper``, ``bb_lower``).

Expressions are parsed with ``ast``, validated against a node whitelist, turned
into a small Python function and JIT-compiled with numba (element-wise float64
semantics, no Python eval of arbitrary code). Results are boolean masks.
"""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Iterable

import numpy as np
from ._lazy_numba import njit

from . import indicators as _ind
from . import _rust

__all__ = ["RuleError", "CompiledExpression", "compile_expression"]


def _use_rust_rule() -> bool:
    return _rust.backend() == "rust" and _rust.rule_available()

_FUNCS: dict[str, str] = {
    "abs": "np.abs",
    "clip": "_clip_nb",
    "shift": "_shift_nb",
    "diff": "_diff_nb",
    "change": "_change_nb",
    "rolling_mean": "_rolling_mean_nb",
    "rolling_std": "_rolling_std_d_nb",
    "rolling_min": "_rmin_nb",
    "rolling_max": "_rmax_nb",
    "sma": "_rolling_mean_nb",
    "ema": "_ema_nb",
    "wma": "_wma_nb",
    "rsi": "_rsi_nb",
    "atr": "_atr_hlc_nb",
    "vwap": "_vwap_nb",
    "zscore": "_zscore_nb",
    "bb_upper": "_bb_upper_nb",
    "bb_lower": "_bb_lower_nb",
    "cross_above": "_cross_above_nb",
    "cross_below": "_cross_below_nb",
    "sqrt": "np.sqrt",
    "exp": "np.exp",
    "log": "np.log",
    "floor": "np.floor",
    "ceil": "np.ceil",
    "round": "np.round",
    "isnan": "np.isnan",
    "where": "np.where",
    "min": "min",
    "max": "max",
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.IfExp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.USub,
    ast.UAdd,
    ast.Invert,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)

_CMP = {
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


class RuleError(ValueError):
    """Raised for invalid rule expressions or missing inputs."""


class _Generator:
    def __init__(self, column_names: Iterable[str], param_names: Iterable[str]):
        self.columns = set(column_names)
        self.params = set(param_names)
        self.used_columns: list[str] = []
        self.used_params: list[str] = []
        self._arg_names: dict[str, str] = {}

    def _register(self, name: str) -> str:
        if name in self._arg_names:
            return self._arg_names[name]
        if name in self.columns:
            arg = f"c_{len(self.used_columns)}"
            self.used_columns.append(name)
        elif name in self.params:
            arg = f"p_{len(self.used_params)}"
            self.used_params.append(name)
        else:
            raise RuleError(f"unknown name in rule expression: {name!r}")
        self._arg_names[name] = arg
        return arg

    def visit(self, node: ast.AST) -> str:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise RuleError(f"unsupported syntax in rule expression: {type(node).__name__}")
        return method(node)

    def visit_Expression(self, node: ast.Expression) -> str:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> str:
        if isinstance(node.value, bool):
            return "True" if node.value else "False"
        if isinstance(node.value, bool):
            return "True" if node.value else "False"
        if isinstance(node.value, int):
            return str(int(node.value))
        if isinstance(node.value, float):
            return repr(float(node.value))
        raise RuleError(f"unsupported constant in rule expression: {node.value!r}")

    def visit_Name(self, node: ast.Name) -> str:
        if not isinstance(node.ctx, ast.Load):
            raise RuleError("only reading names is supported in rules")
        return self._register(node.id)

    def visit_BinOp(self, node: ast.BinOp) -> str:
        op = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
        }.get(type(node.op))
        if op is None:
            raise RuleError(f"unsupported operator: {type(node.op).__name__}")
        return f"({self.visit(node.left)} {op} {self.visit(node.right)})"

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        if isinstance(node.op, ast.USub):
            return f"(-{self.visit(node.operand)})"
        if isinstance(node.op, ast.UAdd):
            return self.visit(node.operand)
        if isinstance(node.op, (ast.Invert, ast.Not)):
            return f"(~{self.visit(node.operand)})"
        raise RuleError(f"unsupported unary operator: {type(node.op).__name__}")

    def visit_BoolOp(self, node: ast.BoolOp) -> str:
        sep = " & " if isinstance(node.op, ast.And) else " | "
        parts = [f"({self.visit(v)})" for v in node.values]
        if len(parts) < 2:
            raise RuleError("boolean operator needs at least two operands")
        return "(" + sep.join(parts) + ")"

    def visit_Compare(self, node: ast.Compare) -> str:
        parts: list[str] = []
        cur = node.left
        for op, comp in zip(node.ops, node.comparators):
            op_s = _CMP.get(type(op))
            if op_s is None:
                raise RuleError(f"unsupported comparison: {type(op).__name__}")
            left_s = self.visit(cur)
            right_s = self.visit(comp)
            parts.append(f"(({left_s}) {op_s} ({right_s}))")
            cur = comp
        if len(parts) == 1:
            return parts[0]
        return "(" + " & ".join(parts) + ")"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        return f"np.where({self.visit(node.test)}, {self.visit(node.body)}, {self.visit(node.orelse)})"

    def visit_Call(self, node: ast.Call) -> str:
        if not isinstance(node.func, ast.Name):
            raise RuleError("only direct indicator/helper function calls are allowed")
        fname = node.func.id
        target = _FUNCS.get(fname)
        if target is None:
            raise RuleError(f"unknown function in rule expression: {fname!r}")
        if node.keywords:
            raise RuleError("keyword arguments are not supported in rule expressions")
        args_list = [self.visit(a) for a in node.args]
        if fname in ("bb_upper", "bb_lower") and len(args_list) == 2:
            args_list.append("2.0")
        args = ", ".join(args_list)
        return f"{target}({args})"


class CompiledExpression:
    """A validated, numba-compiled rule expression returning a boolean mask."""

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
        self.rust_rule = False

    def eval(self, columns: dict[str, Any], params: dict[str, Any] | None = None, n: int | None = None) -> np.ndarray:
        params = params or {}
        if self.rust_rule:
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
                v = params[name]
                param_vals.append(float(v))
            n_eff = int(col_arrays[0].shape[0]) if col_arrays else int(n or 1)
            if col_arrays and any(a.shape[0] != n_eff for a in col_arrays):
                raise RuleError(f"rule {self.expr!r} columns must have the same length")
            if n is not None and col_arrays and n_eff != int(n):
                raise RuleError(f"rule {self.expr!r} column length {n_eff}, expected {n}")
            try:
                arr = _rust.rule_eval(self.expr, col_arrays, list(self.columns), param_vals, list(self.params), n_eff, bits=False)
            except Exception as exc:
                raise RuleError(str(exc)) from exc
            if n is not None and arr.shape[0] != n:
                raise RuleError(f"rule {self.expr!r} returned length {arr.shape[0]}, expected {n}")
            return arr
        args = []
        for name in self.columns:
            if name not in columns:
                raise RuleError(f"missing column {name!r} for rule {self.expr!r}")
            args.append(np.ascontiguousarray(np.asarray(columns[name], dtype=np.float64).reshape(-1)))
        for name in self.params:
            if name not in params:
                raise RuleError(f"missing parameter {name!r} for rule {self.expr!r}")
            v = params[name]
            if isinstance(v, (bool, np.bool_)):
                args.append(float(v))
            elif isinstance(v, (int, np.integer)):
                args.append(int(v))
            else:
                args.append(float(v))
        if not args:
            raise RuleError("rule expression does not reference any column or parameter")
        res = self.func(*args)
        arr = np.asarray(res)
        if arr.ndim == 0:
            raise RuleError("rule expression must produce a bar-aligned array")
        if arr.dtype != np.bool_:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.nan_to_num(arr.astype(np.float64), nan=0.0).astype(bool)
            else:
                arr = arr.astype(bool)
        if n is not None and arr.shape[0] != n:
            raise RuleError(f"rule {self.expr!r} returned length {arr.shape[0]}, expected {n}")
        return arr

    def eval_bits(self, columns: dict[str, Any], params: dict[str, Any] | None = None, n: int | None = None) -> np.ndarray:
        """Evaluate directly to a bitset (uint64 words) when possible.

        Pure element-wise boolean rules (no function calls, root is a
        comparison/boolean expression) use a fused numba loop that sets bits in
        one pass without materialising a dense boolean array. Semantics are
        identical to ``to_bits(eval(...))`` (float64 comparisons, bit i = bar i,
        little bit order). Otherwise falls back to ``to_bits(eval(...))``.
        """
        if self.rust_rule:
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
            if not col_arrays:
                raise RuleError("fused bitset evaluation needs at least one column")
            n_eff = int(col_arrays[0].shape[0])
            if any(a.shape[0] != n_eff for a in col_arrays):
                raise RuleError(f"rule {self.expr!r} columns must have the same length")
            if n is not None and n_eff != int(n):
                raise RuleError(f"rule {self.expr!r} column length {n_eff}, expected {n}")
            try:
                return _rust.rule_eval(self.expr, col_arrays, list(self.columns), param_vals, list(self.params), n_eff, bits=True)
            except Exception as exc:
                raise RuleError(str(exc)) from exc
        if self.bits_func is None:
            from ._fast import to_bits

            arr = self.eval(columns, params, n)
            return to_bits(arr)
        params = params or {}
        col_args = []
        first_n = None
        for name in self.columns:
            if name not in columns:
                raise RuleError(f"missing column {name!r} for rule {self.expr!r}")
            a = np.ascontiguousarray(np.asarray(columns[name], dtype=np.float64).reshape(-1))
            if first_n is None:
                first_n = a.shape[0]
            col_args.append(a)
        if first_n is None:
            raise RuleError("fused bitset evaluation needs at least one column")
        if n is not None and first_n != n:
            raise RuleError(f"rule {self.expr!r} column length {first_n}, expected {n}")
        pargs = []
        for name in self.params:
            if name not in params:
                raise RuleError(f"missing parameter {name!r} for rule {self.expr!r}")
            v = params[name]
            if isinstance(v, (bool, np.bool_)):
                pargs.append(float(v))
            elif isinstance(v, (int, np.integer)):
                pargs.append(int(v))
            else:
                pargs.append(float(v))
        out = np.zeros((first_n + 63) // 64, dtype=np.uint64)
        self.bits_func(*col_args, *pargs, out)
        return out


_CACHE: dict[str, CompiledExpression] = {}


def compile_expression(
    expr: str,
    column_names: Iterable[str],
    param_names: Iterable[str] = (),
) -> CompiledExpression:
    """Parse, validate and JIT-compile a rule expression.

    ``column_names`` and ``param_names`` must list every name that may be used
    in ``expr``. Unknown names raise :class:`RuleError`.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise RuleError("rule expression must be a non-empty string")
    column_names_list = list(column_names)
    param_names_list = list(param_names)
    if _use_rust_rule():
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
        ce.rust_rule = True
        return ce
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise RuleError(f"invalid rule syntax: {exc}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise RuleError(f"unsupported syntax in rule expression: {type(node).__name__}")
    gen = _Generator(column_names_list, param_names_list)
    body_src = gen.visit(tree)
    arg_list = [f"c_{i}" for i in range(len(gen.used_columns))] + [f"p_{i}" for i in range(len(gen.used_params))]
    code = f"def _rule({', '.join(arg_list)}):\n    return {body_src}\n"
    key = hashlib.sha1(code.encode("utf-8")).hexdigest()
    cached = _CACHE.get(key)
    if cached is not None and cached.columns == tuple(gen.used_columns) and cached.params == tuple(gen.used_params):
        return cached
    ns: dict[str, Any] = {
        "np": np,
        "_clip_nb": _ind._clip_nb,
        "_shift_nb": _ind._shift_nb,
        "_diff_nb": _ind._diff_nb,
        "_change_nb": _ind._change_nb,
        "_rolling_mean_nb": _ind._rolling_mean_nb,
        "_rolling_std_nb": _ind._rolling_std_nb,
        "_rolling_std_d_nb": _ind._rolling_std_d_nb,
        "_rmin_nb": _ind._rmin_nb,
        "_rmax_nb": _ind._rmax_nb,
        "_ema_nb": _ind._ema_nb,
        "_wma_nb": _ind._wma_nb,
        "_rsi_nb": _ind._rsi_nb,
        "_atr_hlc_nb": _ind._atr_hlc_nb,
        "_vwap_nb": _ind._vwap_nb,
        "_zscore_nb": _ind._zscore_nb,
        "_bb_upper_nb": _ind._bb_upper_nb,
        "_bb_lower_nb": _ind._bb_lower_nb,
        "_cross_above_nb": _ind._cross_above_nb,
        "_cross_below_nb": _ind._cross_below_nb,
    }
    is_bool_root = (
        isinstance(tree.body, (ast.Compare, ast.BoolOp))
        or (isinstance(tree.body, ast.BinOp) and isinstance(tree.body.op, (ast.BitAnd, ast.BitOr, ast.BitXor)))
        or (isinstance(tree.body, ast.UnaryOp) and isinstance(tree.body.op, (ast.Not, ast.Invert)))
    )
    has_call = any(isinstance(node, ast.Call) for node in ast.walk(tree))
    bits_fn = None
    if is_bool_root and not has_call and gen.used_columns:
        scalar_body = re.sub(r"\bc_([0-9]+)\b", r"c_\1[i]", body_src)
        bits_src = (
            f"def _rule_bits({', '.join(arg_list)}, out_bits):\n"
            f"    n = c_0.shape[0]\n"
            f"    for i in range(n):\n"
            f"        if {scalar_body}:\n"
            f"            out_bits[i >> 6] = out_bits[i >> 6] | (np.uint64(1) << np.uint64(i & 63))\n"
        )
        try:
            ns_b = dict(ns)
            exec(compile(bits_src, "<kolibribt.rule.bits>", "exec"), ns_b)  # noqa: S102
            bits_fn = njit(cache=False)(ns_b["_rule_bits"])
        except Exception:  # noqa: BLE001 - fall back to array evaluation + packbits
            bits_fn = None
    try:
        exec(compile(code, "<kolibribt.rule>", "exec"), ns)  # noqa: S102 - generated from validated AST
        raw = ns["_rule"]
        fn = njit(cache=False)(raw)
    except RuleError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuleError(f"could not compile rule {expr!r}: {type(exc).__name__}: {exc}") from exc
    ce = CompiledExpression(
        expr=expr,
        columns=list(gen.used_columns),
        params=list(gen.used_params),
        func=fn,
        code=body_src,
        bits_func=bits_fn,
    )
    _CACHE[key] = ce
    return ce
