from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402


def _flat_quotes(n=12, bid=100.0, ask=100.25):
    return np.full(n, bid), np.full(n, ask)


def test_orderflow_features():
    bid = np.array([100.0, 100.0, 100.25])
    ask = np.array([100.5, 100.5, 100.75])
    bsz = np.array([10.0, 15.0, 15.0])
    asz = np.array([10.0, 8.0, 8.0])
    mp = kbt.microprice(bid, ask, bsz, asz)
    assert mp[0] == pytest.approx(100.25)
    np.testing.assert_allclose(kbt.order_book_imbalance(bsz, asz), [0.0, (15 - 8) / 23, (15 - 8) / 23])
    np.testing.assert_allclose(kbt.order_flow_imbalance(bid, ask, bsz, asz), [0.0, 7.0, 23.0])
    np.testing.assert_allclose(kbt.spread_ticks(bid, ask, 0.25), [2.0, 2.0, 2.0])
    # depth imbalance sums all levels
    b2 = np.column_stack([bsz, np.ones(3)])
    a2 = np.column_stack([asz, np.full(3, 3.0)])
    exp = [(b2[i].sum() - a2[i].sum()) / (b2[i].sum() + a2[i].sum()) for i in range(3)]
    np.testing.assert_allclose(kbt.depth_imbalance(b2, a2), exp)
    # trade features
    sizes = np.array([5.0, 3.0, 2.0])
    sides = np.array([1.0, -1.0, 1.0])
    np.testing.assert_allclose(kbt.trade_delta(sizes, sides), [5.0, 2.0, 4.0])
    np.testing.assert_allclose(kbt.trade_flow_imbalance(sizes, sides, 2), [1.0, 2.0 / 8.0, -1.0 / 5.0])
    # l2_features bundle
    feats = kbt.l2_features(
        np.column_stack([bid, bid - 0.25]),
        np.column_stack([bsz, bsz]),
        np.column_stack([ask, ask + 0.25]),
        np.column_stack([asz, asz]),
        tick_size=0.25,
        trade_size=sizes,
        trade_side=sides,
        window=2,
    )
    for key in ("mid", "microprice", "microprice_dev", "spread", "spread_ticks", "obi", "depth_imbalance", "ofi", "trade_imbalance", "cum_delta"):
        assert key in feats and len(feats[key]) == 3
    assert feats["microprice_dev"][0] == pytest.approx(100.25 - 100.25)


def test_simulate_ticks_entry_exit_slippage_fees():
    n = 12
    bid, ask = _flat_quotes(n)
    le = np.zeros(n, bool); le[2] = True
    lx = np.zeros(n, bool); lx[6] = True
    se = np.zeros(n, bool)
    sx = np.zeros(n, bool)
    ts = np.arange(n, dtype=np.int64) * 1_000_000_000
    res = kbt.simulate_ticks(
        bid, ask, le, lx, se, sx,
        timestamps=ts, day_end=np.array([5, n - 1]),
        tick_size=0.25, contracts=1, slippage_ticks=1,
        fee_per_side_usd=0.5, multiplier=2.0, init_cash=10_000.0,
    )
    assert res.n_trades == 1
    # entry signal at 2 -> fill at 3 ask 100.25 + 0.25 slip = 100.50
    # exit signal at 6 -> fill at 7 bid 100.0 - 0.25 slip = 99.75
    tr = res.trades(pandas=False)[0]
    assert tr["entry_idx"] == 3 and tr["exit_idx"] == 7 and tr["reason"] == "signal"
    assert tr["side"] == "long"
    assert tr["entry_price"] == pytest.approx(100.5)
    assert tr["exit_price"] == pytest.approx(99.75)
    assert tr["pnl"] == pytest.approx(-2.5)
    assert tr["entry_ts"] == int(ts[3]) and tr["exit_ts"] == int(ts[7])
    assert res.stats()["trades"] == 1
    assert len(res.equity(pandas=False)) == 2
    assert res.equity(pandas=False)[-1] == pytest.approx(1 + (-2.5) / 10_000.0)


def test_simulate_ticks_latency_brackets_and_short():
    n = 10
    bid, ask = _flat_quotes(n)
    le = np.zeros(n, bool); le[0] = True
    lx = np.zeros(n, bool)
    se = np.zeros(n, bool)
    sx = np.zeros(n, bool)
    # latency 1 -> fill at event 2; entry ask 100.25 (no slip)
    bid2 = bid.copy(); ask2 = ask.copy()
    bid2[2] = 90.0  # should NOT trigger the bracket on the entry event itself
    res = kbt.simulate_ticks(
        bid2, ask2, le, lx, se, sx, tick_size=0.25,
        stop_ticks=4, target_ticks=8, slippage_ticks=0,
        latency_events=1, init_cash=1000.0,
    )
    assert res.n_trades == 1
    tr = res.trades(pandas=False)[0]
    # stop = 100.25 - 1.0 = 99.25; first eligible event 3 has bid 100 -> no stop;
    # end_of_data closes at last mid on event 9 (not a stop)
    assert tr["entry_idx"] == 2 and tr["reason"] == "end_of_data"

    # stop hit on event 3, gap-aware fill at bid
    bid3 = bid.copy(); bid3[3] = 99.0
    res_stop = kbt.simulate_ticks(
        bid3, ask, le, lx, se, sx, tick_size=0.25, stop_ticks=4, target_ticks=8,
        slippage_ticks=0, latency_events=1, init_cash=1000.0,
        fee_per_side_usd=0.0, multiplier=1.0,
    )
    trs = res_stop.trades(pandas=False)[0]
    assert trs["exit_idx"] == 3 and trs["reason"] == "stop"
    assert trs["exit_price"] == pytest.approx(99.0)
    assert trs["pnl"] == pytest.approx(99.0 - 100.25)

    # target hit on event 3
    bid4 = bid.copy(); bid4[3] = 103.0
    res_tp = kbt.simulate_ticks(
        bid4, ask, le, lx, se, sx, tick_size=0.25, stop_ticks=4, target_ticks=8,
        slippage_ticks=0, latency_events=1, init_cash=1000.0,
        fee_per_side_usd=0.0, multiplier=1.0,
    )
    trt = res_tp.trades(pandas=False)[0]
    assert trt["exit_idx"] == 3 and trt["reason"] == "take_profit"
    assert trt["exit_price"] == pytest.approx(102.25)
    assert trt["pnl"] == pytest.approx(2.0)

    # short entry: fill at bid, target below fills at target, stop above at ask+slip
    se2 = np.zeros(n, bool); se2[0] = True
    bid5 = bid.copy(); ask5 = ask.copy()
    bid5[1] = 99.5  # short entry at event 1: bid 99.5 (no slip)
    ask5[3] = 98.0  # short TP target = 99.5 - 2.0 = 97.5 -> not yet
    res_short = kbt.simulate_ticks(
        bid5, ask5, np.zeros(n, bool), lx, se2, sx, tick_size=0.25,
        stop_ticks=8, target_ticks=8, slippage_ticks=0, init_cash=1000.0,
    )
    st = res_short.trades(pandas=False)[0]
    assert st["side"] == "short" and st["entry_idx"] == 1
    assert st["entry_price"] == pytest.approx(99.5)


def test_simulate_l2_depth_sweep():
    n = 5
    bid_px = np.array([[99.75, 99.50]] * n)
    bid_sz = np.array([[2.0, 3.0]] * n)
    ask_px = np.array([[100.0, 100.25]] * n)
    ask_sz = np.array([[1.0, 4.0]] * n)
    le = np.zeros(n, bool); le[0] = True
    lx = np.zeros(n, bool); lx[2] = True
    se = np.zeros(n, bool); sx = np.zeros(n, bool)
    res = kbt.simulate_l2(
        bid_px, bid_sz, ask_px, ask_sz, le, lx, se, sx,
        tick_size=0.25, contracts=2.0, slippage_ticks=0,
        fee_per_side_usd=0.0, multiplier=1.0, init_cash=10_000.0,
        day_end=np.array([n - 1]),
    )
    assert res.n_trades == 1
    tr = res.trades(pandas=False)[0]
    # entry at idx1: buy 2 -> 1@100.0 + 1@100.25 = 100.125 VWAP
    assert tr["entry_idx"] == 1 and tr["exit_idx"] == 3
    assert tr["entry_price"] == pytest.approx(100.125)
    # exit at idx3: sell 2 -> 2@99.75 bid => 99.75
    assert tr["exit_price"] == pytest.approx(99.75)
    assert tr["pnl"] == pytest.approx((99.75 - 100.125) * 2.0)

    # remaining quantity beyond displayed depth fills at worst level
    px, filled = kbt.depth_vwap(
        bid_px[:1], bid_sz[:1], ask_px[:1], ask_sz[:1], side="buy", contracts=5.0
    )
    # 1@100.0 + 4@100.25 = 5, exactly within depth actually; use 7 -> 1+4 + 2@100.25
    px2, filled2 = kbt.depth_vwap(
        bid_px[:1], bid_sz[:1], ask_px[:1], ask_sz[:1], side="buy", contracts=7.0
    )
    assert filled2[0] == pytest.approx(7.0)
    assert px2[0] == pytest.approx((1 * 100.0 + 4 * 100.25 + 2 * 100.25) / 7.0)


def test_tick_l2_dataframe_helpers(tmp_path):
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({
        "ts_event": np.arange(4, dtype=np.int64) * 1_000_000_000,
        "bid_price": [100.0, 100.25, 100.25, 100.5],
        "ask_price": [100.25, 100.5, 100.5, 100.75],
        "bid_size": [10, 11, 12, 13],
        "ask_size": [9, 8, 7, 6],
    })
    t = kbt.ticks_from_dataframe(df)
    assert t["bid"].shape == (4,) and t["timestamps"][-1] == 3_000_000_000
    path = tmp_path / "ticks.parquet"
    df.to_parquet(path, index=False)
    t2 = kbt.load_ticks(path)
    np.testing.assert_allclose(t2["ask"], t["ask"])

    l2_df = pd.DataFrame({
        "ts_event": np.arange(3, dtype=np.int64) * 1_000_000_000,
        "bid_px_0": [100.0, 100.0, 100.0], "bid_sz_0": [5, 5, 5],
        "ask_px_0": [100.25, 100.25, 100.25], "ask_sz_0": [4, 4, 4],
        "bid_px_1": [99.75, 99.75, 99.75], "bid_sz_1": [6, 6, 6],
        "ask_px_1": [100.5, 100.5, 100.5], "ask_sz_1": [7, 7, 7],
    })
    d = kbt.l2_from_dataframe(l2_df)
    assert d["bid_px"].shape == (3, 2) and d["ask_sz"].shape == (3, 2)
    path2 = tmp_path / "l2.parquet"
    l2_df.to_parquet(path2, index=False)
    d2 = kbt.load_l2(path2)
    np.testing.assert_allclose(d2["bid_sz"], d["bid_sz"])


def test_io_csv_rust_matches(tmp_path):
    import kolibribt.io as kio
    from kolibribt import _rust
    pandas = pytest.importorskip("pandas")
    p = tmp_path / "bars.csv"
    pandas.DataFrame({
        "ts_event": [1_700_000_000_000_000_000, 1_700_000_001_000_000_000],
        "open": [100.0, 100.5], "high": [101.0, 101.5], "low": [99.5, 100.0],
        "close": [100.5, 101.0], "feat": [0.1, 0.2],
    }).to_csv(p, index=False)
    if not (_rust.available() and _rust.io_csv_available()):
        pytest.skip("Rust CSV IO unavailable")
    old = _rust._BACKEND
    try:
        _rust.set_backend("rust")
        fr = kio.load_csv(p)
        _rust.set_backend("numba")
        fn = kio.load_csv(p)
    finally:
        _rust.set_backend(old)
    assert set(fr) == set(fn)
    for k in fr:
        np.testing.assert_allclose(fr[k], fn[k], rtol=1e-12, atol=1e-12, equal_nan=True)
        assert fr[k].dtype == fn[k].dtype


def test_io_parquet_feather_rust_matches(tmp_path):
    import kolibribt.io as kio
    from kolibribt import _rust
    pd = pytest.importorskip("pandas")
    if not (_rust.available() and _rust.io_parquet_available()):
        pytest.skip("Rust Parquet IO unavailable")
    df = pd.DataFrame({
        "ts_event": np.array([1_700_000_000_000_000_000], dtype=np.int64),
        "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5], "feat": [0.1],
    })
    for suffix in ("parquet", "feather"):
        p = tmp_path / f"x.{suffix}"
        df.to_parquet(p, index=False) if suffix == "parquet" else df.to_feather(p)
        old = _rust._BACKEND
        try:
            _rust.set_backend("rust")
            fr = kio.load_parquet(p) if suffix == "parquet" else kio._read_table(p, format="feather")
            _rust.set_backend("numba")
            fn = kio.load_parquet(p) if suffix == "parquet" else kio._read_table(p, format="feather")
        finally:
            _rust.set_backend(old)
        assert set(fr) == set(fn)
        for k in fr:
            np.testing.assert_allclose(fr[k], fn[k], rtol=1e-12, atol=1e-12, equal_nan=True)
            assert fr[k].dtype == fn[k].dtype
