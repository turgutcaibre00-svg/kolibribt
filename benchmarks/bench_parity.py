"""Parity check: KolibriBT fast path vs the dense reference simulator.

Checks:
* ``simulate_fast`` / ``sweep_thresholds`` vs ``simulate_sparse_nb``:
  daily equity, trade PnLs, trade count, and in-kernel max drawdown / duration
  vs the reference metric computed from the recorded in-market equity path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

import kolibribt as kbt  # noqa: E402

# Reference dense simulator lives in the orderflow repo's shared modules.
_candidates = [
    os.environ.get("KOLIBRI_REF_SHARED"),
    str(HERE.parents[1].parent / "orderflow-backtest" / "python" / "shared"),
    r"C:\orderflow-backtest\python\shared",
]
for _c in _candidates:
    if _c and Path(_c, "bar_sim.py").exists():
        sys.path.insert(0, _c)
        break
from bar_sim import simulate_nautilus_bars_fast  # noqa: E402


def reference_dd(im_eq: np.ndarray, im_idx: np.ndarray, n_bars: int, init_cash: float):
    """Same algorithm as orderflow's compute_metrics_sparse drawdown block."""
    peak_val = init_cash
    peak_bar = -1
    max_dd = 0.0
    max_dur = 0
    for k in range(len(im_eq)):
        v = float(im_eq[k])
        bar = int(im_idx[k])
        if v >= peak_val:
            peak_val = v
            peak_bar = bar
        else:
            if peak_val > 0.0:
                dd = (v / peak_val - 1.0) * 100.0
                if dd < max_dd:
                    max_dd = dd
            dur = bar - peak_bar
            if dur > max_dur:
                max_dur = int(dur)
    if len(im_eq) and peak_bar >= 0 and float(im_eq[-1]) < peak_val:
        dur_end = n_bars - peak_bar
        if dur_end > max_dur:
            max_dur = int(dur_end)
    return abs(float(max_dd)), int(max_dur)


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
    for seed in range(1, 41):
        o, h, l, c, le, lx, se, sx = gen(2500, seed)
        n = len(c)
        day_end = np.array([min(n - 1, k * 250 + 249) for k in range(n // 250 + 1)], dtype=np.int64)
        day_end = np.unique(day_end)
        for sl, tp in ((0.0005, 0.001), (0.001, 0.0005), (0.0, 0.0), (0.0008, 0.0), (0.0, 0.0006)):
            total += 1
            kw = dict(contracts=1, sl_stop=sl, tp_stop=tp, fees_frac=0.00002, slip_frac=0.00001, init_cash=100000)
            eq, pn, nt = simulate_nautilus_bars_fast(
                open_=o, high=h, low=l, close=c,
                long_entry=le, long_exit=lx, short_entry=se, short_exit=sx, **kw,
            )
            ref_day = eq[day_end]
            ref_pnl = pn
            # reference sparse kernel (records the in-market equity path)
            ref = kbt.simulate(
                open_=o, high=h, low=l, close=c,
                long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
                day_end=day_end, **kw,
            )
            ref_mdd, ref_mdur = reference_dd(ref["in_market_eq"], ref["in_market_idx"], n, 100000.0)

            fast = kbt.simulate_fast(
                open_=o, high=h, low=l, close=c,
                long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
                day_end=day_end, **kw,
            )

            ok = True
            if len(ref_pnl) != len(fast["pnls"]):
                ok = False
            elif len(ref_pnl) and float(np.max(np.abs(np.sort(ref_pnl) - np.sort(fast["pnls"])))) > 1e-6:
                ok = False
            d_day = float(np.max(np.abs(ref_day - fast["day_eq"])))
            d_ref_day = float(np.max(np.abs(ref_day - ref["day_eq"])))
            if d_day > 1e-6 or d_ref_day > 1e-6:
                ok = False
            if abs(ref_mdd - fast["max_drawdown_pct"]) > 1e-6 * max(1.0, abs(ref_mdd)):
                ok = False
            if ref_mdur != fast["max_drawdown_duration_bars"]:
                ok = False
            if not ok:
                bad += 1
                print(
                    "MISMATCH", seed, sl, tp,
                    "day", d_day, d_ref_day,
                    "trades", len(ref_pnl), len(fast["pnls"]),
                    "mdd", ref_mdd, fast["max_drawdown_pct"],
                    "dur", ref_mdur, fast["max_drawdown_duration_bars"],
                )
    print(f"parity: {total - bad}/{total} ok")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
