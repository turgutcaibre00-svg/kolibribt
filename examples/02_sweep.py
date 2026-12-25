"""Parameter sweep with the fluent API (+ heatmap data)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kolibribt as kbt
from _data import make_bars

data, day_end = make_bars(20_000)
strategy = (
    kbt.Strategy.create("sweep")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)
sweep = strategy.sweep(data, {"thr": [0.5, 0.75, 1.0, 1.25, 1.5]}, day_end=day_end, workers=4)
print(sweep.to_dataframe()[["param_thr", "trades", "net_sharpe", "max_drawdown_pct"]].to_string(index=False))
best = sweep.best("net_sharpe")
print("best:", best.params)
