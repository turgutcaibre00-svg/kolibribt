"""Parity check: KolibriBT sparse engine vs the dense numba reference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, r"C:\orderflow-backtest\python\shared")

import kolibribt as kbt
from bar_sim import simulate_nautilus_bars_fast


def gen(n, seed):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + rng.uniform(0, 0.6, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.6, n)
    feat = rng.normal(0, 1, n)
    return (
        open_,
        high,
        low,
        close,
        feat > 0.4,
        feat < 0.05,
        feat < -0.4,
        feat > -0.05,
    )


def main() -> int:
    bad = 0
    total = 0
    for seed in range(1, 31):
        o, h, l, c, le, lx, se, sx = gen(2500, seed)
        n = len(c)
        day_end = np.array([min(n - 1, k * 250 + 249) for k in range(n // 250 + 1)], dtype=np.int64)
        day_end = np.unique(day_end)
        for sl, tp in ((0.0005, 0.001), (0.001, 0.0005), (0.0, 0.0), (0.0008, 0.0), (0.0, 0.0006)):
            total += 1
            kw = dict(contracts=1, sl_stop=sl, tp_stop=tp, fees_frac=0.00002, slip_frac=0.00001, init_cash=100000)
            eq, pn, nt = simulate_nautilus_bars_fast(open_=o, high=h, low=l, close=c, long_entry=le, long_exit=lx, short_entry=se, short_exit=sx, **kw)
            ref_day = eq[day_end]
            ref_im = np.empty(0)
            ref_pnl = pn
            out = kbt.simulate(open_=o, high=h, low=l, close=c, long_entry=le, long_exit=lx, short_entry=se, short_exit=sx, day_end=day_end, **kw)
            d_day = float(np.max(np.abs(ref_day - out["day_eq"])))
            same_pnl = len(ref_pnl) == len(out["pnls"]) and float(np.max(np.abs(np.sort(ref_pnl) - np.sort(out["pnls"])))) < 1e-6
            if d_day > 1e-6 or not same_pnl:
                bad += 1
                print("MISMATCH", seed, sl, tp, "day", d_day, "trades", len(ref_pnl), len(out["pnls"]))
    print(f"parity: {total - bad}/{total} ok")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
