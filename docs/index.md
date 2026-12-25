# KolibriBT

Fast, event-sparse backtesting engine with a Nautilus-like execution model for
**bars, tick/L2 orderflow and options**. Built for sweeping thousands of
parameter sets over millions of one-second bars in seconds.

**Highlights**

- **full Rust compute core** for bars, tick/L2 orderflow and options (same
  semantics, bit-exact / golden-trace parity tests) + optional Numba fallback
- RS/TP/SL style bar strategies, limit/stop entries, partial take-profit,
  trailing/breakeven, time exits, position-sizing modes
- safe rule DSL compiled to numba (or fused directly to bitsets)
- Strategy / Result / SweepResult / WalkForwardResult API, `from_signals`
- Monte Carlo, Deflated Sharpe, PBO (CSCV), walk-forward re-selection
- multi-symbol portfolios, metrics, monthly/drawdown tables, HTML tearsheet
- optional matplotlib plotting; CSV/Parquet loaders with CME trading days
- tick/quote and L2 depth orderflow features (microprice, imbalance, OFI,
  trade flow) + depth-sweep simulators (`kolibribt.tick`)
- Black-Scholes price/greeks/implied volatility + option structures + multi-leg
  backtester (`kolibribt.options`)

```python
import kolibribt as kbt

res = (
    kbt.Strategy.create("microprice")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .run(data, params={"thr": 1.0}, day_end=day_end)
)
print(res.summary())
```
