# Options

`kolibribt.options` provides pure NumPy/Numba Black-Scholes analytics, option
structures and a cash-settled multi-leg options backtester.

## Pricing, greeks and implied volatility

```python
import kolibribt as kbt

price = kbt.bs_price(spot, strike, t_years, rate, vol, "call", dividend=0.0)
greeks = kbt.bs_greeks(spot, strike, t_years, rate, vol, "put", dividend=0.0)
# delta, gamma, vega, theta (per year), rho - supports arrays/broadcasting

iv = kbt.implied_volatility(price, spot, strike, t_years, rate, "call", dividend=0.0)
```

The Black-Scholes kernel computes the out-of-the-money leg first and uses
put-call parity for the in-the-money leg, avoiding cancellation on deep ITM /
short-dated contracts. Implied volatility uses bracketed Newton with bisection
fallback and returns `nan` when a price violates no-arbitrage bounds.

## Legs and structures

```python
legs = kbt.long_call(100, expiry_idx=120, multiplier=100, vol=0.22)
spread = kbt.bull_call_spread(100, 110, expiry_idx=120, vol=0.22)
straddle = kbt.long_straddle(100, expiry_idx=120, vol=0.22)
condor = kbt.iron_condor(85, 95, 105, 115, expiry_idx=120, vol=0.22)
collar = kbt.collar(90, 110, expiry_idx=120, vol=0.22)
```

`OptionLeg(right, strike, quantity, expiry_idx=None, multiplier=100, vol=None)`
accepts signed `quantity` (positive long, negative short). Ready-made factories:
`long_call`, `short_call`, `long_put`, `short_put`, `long_straddle`,
`short_straddle`, `long_strangle`, `short_strangle`, `bull_call_spread`,
`bear_call_spread`, `bull_put_spread`, `bear_put_spread`, `iron_condor`, `collar`.

Expiry payoff (or net PnL when `premiums` are supplied):

```python
kbt.expiry_payoff(legs, spot_grid)
kbt.expiry_payoff(legs, spot_grid, premiums=[5.0])
```

## Multi-leg backtest

```python
res = kbt.simulate_options(
    legs, spot,
    entry_signal, exit_signal,
    timestamps=ts, day_end=day_end,
    rate=0.03, dividend=0.0, default_vol=0.22,
    periods_per_year=252,
    contracts=1, fee_per_contract=0.75, slippage_frac=0.001,
    init_cash=100_000.0,
)
print(res.summary())
res.trades()   # entry_idx, exit_idx, exit_reason, entry_value, exit_value, fees, pnl
```

Price source: pass `premiums` (per-leg arrays / 2-D array), or let the engine
price each leg with Black-Scholes from `spot`, `time_to_expiry` (or expiry
indices / `periods_per_year`), `rate`, `dividend` and leg/default volatility.
Signals at event `i` execute at `i + 1 + latency_events` (no same-event
lookahead). Structures auto-settle at expiry at intrinsic value (no premium
slippage, exit fee applied); an open position at the last event settles at the
last modelled premium (`end_of_data`). Equity is marked to market with raw
premiums, so `stats()`, `equity()` and export work as with the bar engine.
