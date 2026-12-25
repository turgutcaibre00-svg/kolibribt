"""Tick quote and L2 depth orderflow features + backtests (synthetic demo data)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import kolibribt as kbt

rng = np.random.default_rng(7)
n, levels = 10_000, 5
mid = 20_000.0 + np.cumsum(rng.normal(0.0, 0.25, n))
base_bid = np.round(mid / 0.25) * 0.25 - 0.25
step = np.arange(levels, dtype=float) * 0.25
bid_px = base_bid[:, None] - step[None, :]
ask_px = (base_bid + 0.25)[:, None] + step[None, :]
bid_sz = rng.integers(1, 50, (n, levels)).astype(float)
ask_sz = rng.integers(1, 50, (n, levels)).astype(float)
trade_sz = rng.integers(1, 20, n).astype(float)
trade_side = rng.choice(np.array([-1.0, 1.0]), n)
feat = kbt.l2_features(bid_px, bid_sz, ask_px, ask_sz, tick_size=0.25,
                       trade_size=trade_sz, trade_side=trade_side, window=100)
signal = feat["microprice_dev"] / 0.25 + 0.3 * feat["ofi"]
le, se = signal > 1.0, signal < -1.0
lx, sx = signal < 0.0, signal > 0.0
day_end = np.array([n // 2 - 1, n - 1], dtype=np.int64)
res_l2 = kbt.simulate_l2(
    bid_px, bid_sz, ask_px, ask_sz, le, lx, se, sx,
    day_end=day_end, tick_size=0.25, contracts=2.0,
    stop_ticks=20, target_ticks=40, fee_per_side_usd=0.94, multiplier=2.0,
)
print("L2:", res_l2.summary())
res_tick = kbt.simulate_ticks(
    bid_px[:, 0], ask_px[:, 0], le, lx, se, sx,
    day_end=day_end, tick_size=0.25, stop_ticks=20, target_ticks=40,
    slippage_ticks=1, fee_per_side_usd=0.94, multiplier=2.0,
)
print("ticks:", res_tick.summary())
print(res_l2.trades().head())
