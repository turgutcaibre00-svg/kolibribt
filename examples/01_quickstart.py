"""Quickstart: define a strategy with the rule DSL and run one backtest."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kolibribt as kbt
from _data import make_bars

data, day_end = make_bars(20_000)

strategy = (
    kbt.Strategy.create("microprice_reversion")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)

res = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
print(res)
print("stats:", {k: res.stats()[k] for k in ("trades", "net_sharpe", "net_return_pct", "max_drawdown_pct", "profit_factor")})
