# API overview

## Strategy builder

| method | purpose |
|---|---|
| `long_entry / short_entry / long_exit / short_exit(rule)` | rule expression string or boolean array |
| `params(**grid)` / `param(name, values)` | parameter grid for `sweep` |
| `stop_loss` / `take_profit(ticks=, tick_size=, pct=, fraction=)` | risk brackets |
| `trailing_stop(...)`, `breakeven(trigger=...)`, `exit_after_bars(n)` | exit management |
| `entry_orders("market"|"limit"|"stop", ..., ttl_bars=)` | entry order type |
| `partial_take_profit(fraction, second_target_...)` | scale-out at first target |
| `sizing("fixed"|"risk"|"notional"|"leverage", value)` | position sizing |
| `fees(frac=/per_side=)`, `slippage(frac=/ticks=)` | costs |
| `price_multiplier(x)`, `initial_cash(x)` | contract multiplier / capital |

## Running

- `strategy.run(data, params=..., day_end=..., record_trades=True) -> Result`
- `strategy.sweep(data, grid, workers=N) -> SweepResult`
- `strategy.random_sweep(data, {"thr": (lo, hi)}, n_samples=...) -> SweepResult`
- `strategy.walk_forward(data, train_days=..., test_days=...) -> WalkForwardResult`
- `kbt.from_signals(open_=..., high=..., low=..., close=..., long_entry=..., ...) -> Result`

## Result

`stats()`, `summary()`, `equity()`, `returns()`, `drawdown()`, `trades()`,
`monthly_returns()`, `drawdowns_table()`, `validation_report()`, `to_dict()`,
`to_html(path=...)`, `export(dir)`, `plot()`.

## SweepResult

`best(metric)`, `to_dataframe()`, `heatmap(x, y)`, `top_configs(by="plateau")`,
`robustness(metric)`, `validation_report()` (PBO + DSR), `to_parquet(path)`,
`save(dir)`.

## Validation (`kbt.validation`)

`monte_carlo`, `deflated_sharpe_ratio`, `expected_max_sharpe`, `pbo_cscv`,
`walk_forward_splits`.

## Metrics (`kbt.metrics`)

`sharpe`, `sortino`, `calmar`, `max_drawdown`, `drawdown_duration`, `cagr`,
`profit_factor`, `trade_stats`, `drawdowns_table`, `distribution_stats`,
`alpha_beta`, `monthly_returns`, `stats`.


## Tick / L2 (`kbt.tick`)

`microprice`, `spread_ticks`, `order_book_imbalance`, `depth_imbalance`,
`order_flow_imbalance`, `trade_flow_imbalance`, `trade_delta`, `depth_vwap`,
`l2_features`, `simulate_ticks`, `simulate_l2`, `TickResult`,
`ticks_from_dataframe`, `l2_from_dataframe`, `load_ticks`, `load_l2`.

## Options (`kbt.options`)

`bs_price`, `bs_greeks`, `implied_volatility`, `expiry_payoff`/`option_payoff`,
`OptionLeg`, `OptionResult`, `simulate_options`; structures: `long_call`,
`short_call`, `long_put`, `short_put`, `long_straddle`, `short_straddle`,
`long_strangle`, `short_strangle`, `bull_call_spread`, `bear_call_spread`,
`bull_put_spread`, `bear_put_spread`, `iron_condor`, `collar`.
