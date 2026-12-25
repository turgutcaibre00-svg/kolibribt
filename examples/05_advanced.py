"""Trailing stop, breakeven, time exit, risk sizing, multi-symbol, export."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kolibribt as kbt
from _data import make_bars

data, day_end = make_bars(20_000)
data2, _ = make_bars(20_000, seed=7)
strategy = (
    kbt.Strategy.create("advanced")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0])
    .stop_loss(ticks=20, tick_size=0.25)
    .trailing_stop(fraction=0.0015)
    .breakeven(trigger=0.001)
    .exit_after_bars(120)
    .sizing("risk", 0.01)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)
res = strategy.run({"MNQ": data, "MES": data2}, params={"thr": 1.0}, day_end=day_end)
print(res.summary())
print(res.trades().head())
sw = strategy.sweep(data, {"thr": [0.5, 0.75, 1.0]}, day_end=day_end, workers=4)
print("plateau:", sw.top_configs(3, by="plateau"))
print("validation:", {k: (v if not isinstance(v, dict) else "dict") for k, v in sw.validation_report(n_splits=6, max_combos=16).items()})
