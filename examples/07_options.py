"""Black-Scholes analytics + multi-leg options backtest (synthetic demo data)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import kolibribt as kbt

# pricing / greeks / IV
price = kbt.bs_price(100, 100, 1.0, 0.03, 0.22, "call", 0.01)
greeks = kbt.bs_greeks(100, 100, 1.0, 0.03, 0.22, "call", 0.01)
iv = kbt.implied_volatility(price, 100, 100, 1.0, 0.03, "call", 0.01)
print(f"BS call={price:.4f}, delta={greeks['delta']:.4f}, gamma={greeks['gamma']:.4f}, iv={iv:.4f}")

# payoff diagram
spots = np.linspace(80, 120, 9)
condor = kbt.iron_condor(85, 95, 105, 115, expiry_idx=59, vol=0.22)
print("condor payoff:", kbt.expiry_payoff(condor, spots).round(1))

# multi-leg backtest on an underlying path
n = 60
spot = 100.0 + np.cumsum(np.random.default_rng(3).normal(0.0, 0.25, n))
ent = np.zeros(n, bool); ent[1] = True
ext = np.zeros(n, bool); ext[45] = True
res = kbt.simulate_options(
    condor, spot, ent, ext, rate=0.03, default_vol=0.22,
    periods_per_year=252, contracts=1, fee_per_contract=0.75,
    slippage_frac=0.001, init_cash=100_000.0, day_end=np.array([n - 1]),
)
print(res.summary())
print(res.trades())
