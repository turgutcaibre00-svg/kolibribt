# Rule expressions

Rules are plain strings: `long_entry`, `short_entry`, `long_exit`, `short_exit`.
They are parsed with `ast`, validated against a whitelist, turned into a small
function and compiled with numba (float64 element-wise semantics). Boolean results
are packed into bitsets and fed to the event-sparse kernel.

> Use parentheses around comparisons when combining with `&` / `|`:
> `(dev > thr) & (delta > 0.0)`. `and` / `or` / `not` are also accepted and
> rewritten to bitwise operators.

Supported syntax:

- column names (anything except `ts_event` in the bar frame) and parameter names
- numbers, booleans
- arithmetic: `+ - * / % **`
- comparisons: `> >= < <= == !=` (chainable)
- boolean: `& | ~ and or not`
- conditional: `x if cond else y`
- calls: `abs`, `clip(x, lo, hi)`, `shift(x, n)`, `diff(x, n)`, `change(x, n)`,
  `rolling_mean`, `rolling_std`, `rolling_min`, `rolling_max`, `sma`, `ema`,
  `wma`, `rsi`, `atr`, `vwap`, `zscore`, `bb_upper`, `bb_lower`,
  `cross_above`, `cross_below`, `sqrt`, `exp`, `log`, `floor`, `ceil`, `round`,
  `isnan`, `where`, `min`, `max`

Window arguments must be integer literals (or integer parameters). Unknown
names, attribute access, subscripts and arbitrary calls raise `RuleError`.
