"""Benchmark tick/quote and L2 orderflow features + backtesters.

Run: python benchmarks/bench_tick_l2.py [n_events] [l2_events] [levels]
All data is deterministic synthetic data for timing only (not a strategy test).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kolibribt as kbt  # noqa: E402


def _signals_from_feature(f: np.ndarray, thr: float = 0.8) -> tuple[np.ndarray, ...]:
    le = f > thr
    se = f < -thr
    lx = f < 0.0
    sx = f > 0.0
    return le, lx, se, sx


def bench_ticks(n: int) -> dict[str, float]:
    rng = np.random.default_rng(42)
    # warm up native kernels
    b0 = np.full(64, 100.0); a0 = np.full(64, 100.25)
    s0 = np.zeros(64, bool); s0[5] = True
    kbt.simulate_ticks(b0, a0, s0, ~s0, np.zeros(64, bool), np.zeros(64, bool), tick_size=0.25)
    kbt.microprice(b0, a0, np.ones(64), np.ones(64))
    kbt.order_book_imbalance(np.ones(64), np.ones(64))
    kbt.order_flow_imbalance(b0, a0, np.ones(64), np.ones(64))
    kbt.spread_ticks(b0, a0, 0.25)
    kbt.trade_flow_imbalance(np.ones(64), s0.astype(float) * 2 - 1, 10)
    kbt.trade_delta(np.ones(64), s0.astype(float) * 2 - 1)

    step = rng.normal(0.0, 0.25, n)
    mid = 20000.0 + np.cumsum(step)
    half = 0.125
    bid = np.round((mid - half) / 0.25) * 0.25
    ask = bid + 0.25
    bid_sz = rng.integers(1, 50, n).astype(np.float64)
    ask_sz = rng.integers(1, 50, n).astype(np.float64)
    feat = np.sin(np.arange(n) / 150.0) * 1.2
    le, lx, se, sx = _signals_from_feature(feat)
    trade_size = rng.integers(1, 20, n).astype(np.float64)
    trade_side = rng.choice(np.array([-1.0, 1.0]), n)
    day_end = np.arange(99_999, n, 100_000, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)

    t0 = time.perf_counter()
    mp = kbt.microprice(bid, ask, bid_sz, ask_sz)
    obi = kbt.order_book_imbalance(bid_sz, ask_sz)
    ofi = kbt.order_flow_imbalance(bid, ask, bid_sz, ask_sz)
    tfi = kbt.trade_flow_imbalance(trade_size, trade_side, 100)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    res = kbt.simulate_ticks(
        bid, ask, le, lx, se, sx,
        bid_size=bid_sz, ask_size=ask_sz,
        day_end=day_end, tick_size=0.25, contracts=1.0,
        stop_ticks=16, target_ticks=32, slippage_ticks=1,
        fee_per_side_usd=0.94, multiplier=2.0, init_cash=100_000.0,
    )
    t_sim = time.perf_counter() - t0
    return {
        "events": float(n),
        "feature_s": t_feat,
        "sim_s": t_sim,
        "trades": float(res.n_trades),
        "features_ms_per_1m": t_feat * 1000.0 / (n / 1_000_000),
        "sim_ms_per_1m": t_sim * 1000.0 / (n / 1_000_000),
        "sim_mevents_per_s": (n / 1e6) / max(t_sim, 1e-9),
    }


def bench_l2(n: int, levels: int) -> dict[str, float]:
    rng = np.random.default_rng(7)
    # warm up native kernels with small arrays
    wb = np.tile(np.arange(10, dtype=float)[::-1], (32, 1)) + 100.0
    wa = wb[:, ::-1] + 0.25
    ws = np.ones((32, 10), dtype=float) * 5.0
    kbt.simulate_l2(wb, ws, wa, ws, np.zeros(32, bool), np.zeros(32, bool), np.zeros(32, bool), np.zeros(32, bool))
    kbt.depth_imbalance(ws, ws)
    kbt.l2_features(wb, ws, wa, ws, tick_size=0.25, trade_size=ws[:, 0], trade_side=np.ones(32), window=10)

    mid = 20000.0 + np.cumsum(rng.normal(0.0, 0.25, n))
    base_bid = np.round(mid / 0.25) * 0.25 - 0.25
    step = np.arange(levels, dtype=float) * 0.25
    bid_px = base_bid[:, None] - step[None, :]
    ask_px = (base_bid + 0.25)[:, None] + step[None, :]
    bid_sz = rng.integers(1, 100, (n, levels)).astype(np.float64)
    ask_sz = rng.integers(1, 100, (n, levels)).astype(np.float64)
    feat = np.sin(np.arange(n) / 150.0) * 1.2
    le, lx, se, sx = _signals_from_feature(feat)
    day_end = np.arange(99_999, n, 100_000, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)

    trade_side_l2 = rng.choice(np.array([-1.0, 1.0]), n)
    t0 = time.perf_counter()
    f = kbt.l2_features(bid_px, bid_sz, ask_px, ask_sz, tick_size=0.25, trade_size=bid_sz[:, 0], trade_side=trade_side_l2)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    res = kbt.simulate_l2(
        bid_px, bid_sz, ask_px, ask_sz, le, lx, se, sx,
        day_end=day_end, tick_size=0.25, contracts=2.0,
        stop_ticks=16, target_ticks=32, slippage_ticks=0,
        fee_per_side_usd=0.94, multiplier=2.0, init_cash=100_000.0,
    )
    t_sim = time.perf_counter() - t0
    return {
        "events": float(n),
        "levels": float(levels),
        "feature_s": t_feat,
        "sim_s": t_sim,
        "trades": float(res.n_trades),
        "features_ms_per_1m": t_feat * 1000.0 / (n / 1_000_000),
        "sim_ms_per_1m": t_sim * 1000.0 / (n / 1_000_000),
        "sim_mevents_per_s": (n / 1e6) / max(t_sim, 1e-9),
    }


def main() -> None:
    n_tick = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    n_l2 = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    levels = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    t = bench_ticks(n_tick)
    l2 = bench_l2(n_l2, levels)
    print("=== KolibriBT tick/L2 benchmark (deterministic synthetic data) ===")
    print(f"ticks: {t['events']:.0f} events | features {t['feature_s']*1000:.2f} ms | "
          f"simulate_ticks {t['sim_s']*1000:.2f} ms ({t['sim_mevents_per_s']:.2f}M events/s) | trades {t['trades']:.0f}")
    print(f"       features {t['features_ms_per_1m']:.2f} ms/1M events | sim {t['sim_ms_per_1m']:.2f} ms/1M events")
    print(f"L2:    {l2['events']:.0f} snapshots x {levels} levels | features {l2['feature_s']*1000:.2f} ms | "
          f"simulate_l2 {l2['sim_s']*1000:.2f} ms ({l2['sim_mevents_per_s']:.2f}M events/s) | trades {l2['trades']:.0f}")
    print(f"       features {l2['features_ms_per_1m']:.2f} ms/1M snapshots | sim {l2['sim_ms_per_1m']:.2f} ms/1M snapshots")


if __name__ == "__main__":
    main()
