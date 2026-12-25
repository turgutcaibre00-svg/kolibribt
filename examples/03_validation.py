"""Walk-forward, Monte Carlo and Deflated Sharpe."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kolibribt as kbt
from _data import make_bars

data, day_end = make_bars(40_000, bars_per_day=500)
strategy = (
    kbt.Strategy.create("validation")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 0.75, 1.0, 1.25])
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)
wf = strategy.walk_forward(data, day_end=day_end, train_days=40, test_days=10, workers=4)
print("walk-forward:", wf.summary())
res = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
mc = kbt.validation.monte_carlo(res.day_eq, n_paths=1000, seed=42)
print("MC sharpe p05/p50/p95:", round(mc["sharpe_p05"], 3), round(mc["sharpe_p50"], 3), round(mc["sharpe_p95"], 3))
dsr = kbt.validation.deflated_sharpe_ratio(kbt.metrics.daily_returns(res.day_eq), n_trials=4, var_sr=0.01)
print("DSR:", dsr["dsr"])
