from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import kolibribt as kbt  # noqa: E402


def _data(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    dev = rng.normal(0, 1, n)
    day_end = np.arange(499, n, 500, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)
    return {"open": open_, "high": high, "low": low, "close": close, "microprice_dev": dev}, day_end


def test_strategy_run_matches_from_signals_and_sweep():
    data, de = _data()
    st = (
        kbt.Strategy.create("t")
        .long_entry("microprice_dev > thr")
        .short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .params(thr=[0.4, 0.8])
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
        .fees(frac=0.00002)
        .slippage(frac=0.00001)
    )
    r = st.run(data, params={"thr": 0.4}, day_end=de)
    dev = data["microprice_dev"]
    med = float(np.median(data["close"][:500]))
    r2 = kbt.from_signals(
        open_=data["open"], high=data["high"], low=data["low"], close=data["close"],
        long_entry=dev > 0.4, long_exit=dev < 0.0, short_entry=dev < -0.4, short_exit=dev > 0.0,
        day_end=de, sl_stop=20 * 0.25 / med, tp_stop=40 * 0.25 / med,
        fees_frac=0.00002, slip_frac=0.00001,
    )
    assert r.n_trades == r2.n_trades
    np.testing.assert_allclose(r.day_eq, r2.day_eq, atol=1e-12)
    np.testing.assert_allclose(np.sort(r.pnls), np.sort(r2.pnls), atol=1e-9)
    assert r.stats()["trades"] == r.n_trades
    sw = st.sweep(data, day_end=de, workers=2)
    assert len(sw) == 2
    assert {round(x.params["thr"], 2) for x in sw} == {0.4, 0.8}
    best = sw.best("net_sharpe")
    assert best is not None
    recs = sw.to_records()
    assert len(recs) == 2
    hm = sw.heatmap("thr", "thr", metric="net_sharpe")
    assert hm is not None


def test_walk_forward_and_validation():
    data, de = _data(4000, 5)
    st = (
        kbt.Strategy.create("wf")
        .long_entry("microprice_dev > thr")
        .short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .params(thr=[0.5, 1.0])
        .fees(frac=0.00001)
    )
    wf = st.walk_forward(data, day_end=de, train_days=4, test_days=2, workers=2)
    assert len(wf.windows) >= 1
    assert wf.positive_frac is not None
    r = st.run(data, params={"thr": 0.5}, day_end=de)
    mc = kbt.validation.monte_carlo(r.day_eq, n_paths=100, seed=7, sample_paths=5)
    assert mc["n_paths"] == 100
    assert "sharpe_p05" in mc and mc["sample_paths"].shape[0] == 5
    rets = kbt.metrics.daily_returns(r.day_eq)
    dsr = kbt.validation.deflated_sharpe_ratio(rets, n_trials=2, var_sr=0.01)
    assert dsr["sufficient_sample"] is True
    assert 0.0 <= dsr["dsr"] <= 1.0
    assert kbt.validation.expected_max_sharpe(0.01, 10) > 0.0


def test_pbo_cscv_sanity():
    rng = np.random.default_rng(11)
    mat = rng.normal(0, 0.01, size=(200, 12))
    out = kbt.validation.pbo_cscv(mat, n_splits=10, max_combos=64, seed=1)
    assert out["n_combos"] > 0
    assert 0.0 <= out["pbo"] <= 1.0


def test_metrics_basic():
    eq = np.array([1.0, 1.1, 1.05, 1.2])
    st = kbt.metrics.stats(eq, pnls=[10.0, -5.0, 20.0])
    assert st["trades"] == 3
    assert st["win_rate"] == round(2 / 3, 4)
    assert abs(st["max_drawdown_pct"] - 4.5455) < 0.01
    assert kbt.metrics.sharpe(np.zeros(10)) == 0.0
    assert kbt.metrics.profit_factor([1.0, -1.0]) == 1.0
    assert kbt.metrics.profit_factor([1.0, 2.0]) is None
    assert kbt.metrics.profit_factor([-1.0]) == 0.0
    mr = kbt.metrics.monthly_returns([1.0, 1.1, 1.21], ["2026-01-02", "2026-01-30", "2026-02-02"])
    recs = mr.to_dict("records") if hasattr(mr, "to_dict") else mr
    assert round(recs[0]["return_pct"], 2) == 10.0
    assert round(recs[1]["return_pct"], 2) == 10.0


def test_result_html_and_report():
    data, de = _data(1200, 9)
    r = (
        kbt.Strategy.create("html")
        .long_entry("microprice_dev > 0.5")
        .short_entry("microprice_dev < -0.5")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .run(data, day_end=de)
    )
    html = r.to_html()
    assert "html" in html and "<svg" in html
    eq = r.equity()
    assert len(eq) == len(de)
    trades = r.trades()
    assert len(trades) == r.n_trades
    d = r.to_dict()
    assert d["stats"]["trades"] == r.n_trades


def test_trade_log_exit_reasons_and_trailing_be_time():
    data, de = _data(3000, 21)
    base = (
        kbt.Strategy.create("adv")
        .long_entry("microprice_dev > 0.8")
        .short_entry("microprice_dev < -0.8")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .stop_loss(ticks=50, tick_size=0.25)
        .take_profit(ticks=30, tick_size=0.25)
    )
    r = base.run(data, day_end=de)
    tr = r.trades()
    assert len(tr) == r.n_trades > 0
    for col in ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason", "bars_held"):
        assert col in tr.columns
    assert set(tr["reason"]).issubset({"stop", "take_profit", "signal", "time", "end_of_data"})

    r_trail = base.trailing_stop(fraction=0.001).run(data, day_end=de)
    assert r_trail.n_trades > 0
    assert r_trail.stats()["max_drawdown_pct"] >= 0.0

    r_be = base.breakeven(trigger=0.0008).run(data, day_end=de)
    assert r_be.n_trades > 0

    r_time = base.exit_after_bars(15).run(data, day_end=de)
    reasons = set(r_time.trades()["reason"])
    assert "time" in reasons
    assert (r_time.trades()["bars_held"] <= 15).all()


def test_sizing_modes_and_export(tmp_path):
    data, de = _data(2500, 33)
    st = (
        kbt.Strategy.create("sizing")
        .long_entry("microprice_dev > 0.7")
        .short_entry("microprice_dev < -0.7")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
    )
    fixed = st.run(data, day_end=de)
    risk = st.sizing("risk", 0.01).run(data, day_end=de)
    notional = st.sizing("notional", 500_000.0).run(data, day_end=de)
    lev = st.sizing("leverage", 2.0).run(data, day_end=de)
    for rr in (risk, notional, lev):
        assert rr.n_trades == fixed.n_trades
        assert np.isfinite(rr.day_eq).all()
    out = fixed.export(str(tmp_path / "exp"))
    assert "stats" in out and "html" in out
    assert (tmp_path / "exp" / "stats.json").exists()


def test_multi_symbol_portfolio():
    d1, de = _data(2500, 41)
    d2, de2 = _data(2500, 42)
    assert len(de) == len(de2)
    st = (
        kbt.Strategy.create("multi")
        .long_entry("microprice_dev > 0.7")
        .short_entry("microprice_dev < -0.7")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
    )
    r1 = st.run(d1, day_end=de)
    r2 = st.run(d2, day_end=de)
    rm = st.run({"AAA": d1, "BBB": d2}, day_end=de)
    assert rm.n_trades == r1.n_trades + r2.n_trades
    expected_eq = np.cumprod(1.0 + 0.5 * kbt.metrics.daily_returns(r1.day_eq) + 0.5 * kbt.metrics.daily_returns(r2.day_eq))
    np.testing.assert_allclose(rm.day_eq, expected_eq / expected_eq[0], atol=1e-12)
    tr = rm.trades()
    assert set(tr["symbol"]) == {"AAA", "BBB"}
    sw = st.sweep({"AAA": d1, "BBB": d2}, {"thr": [0.6, 0.9]} if False else {}, day_end=de, workers=1)
    assert len(sw) == 1


def test_robustness_random_sweep_and_validation_report():
    data, de = _data(3000, 51)
    st = (
        kbt.Strategy.create("rob")
        .long_entry("microprice_dev > thr")
        .short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0")
        .short_exit("microprice_dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
    )
    sw = st.sweep(data, {"thr": [0.5, 0.75, 1.0, 1.25]}, day_end=de, workers=2)
    rob = sw.robustness("net_sharpe")
    assert len(rob) == 4 and all("plateau_score" in row for row in rob)
    top = sw.top_configs(2, by="plateau")
    assert len(top) == 2
    rep = sw.validation_report(n_splits=6, max_combos=16)
    assert "pbo" in rep and "dsr" in rep
    rs = st.random_sweep(data, {"thr": (0.4, 1.4)}, n_samples=5, seed=3, day_end=de, workers=2)
    assert len(rs) == 5
    r = st.run(data, params={"thr": 0.75}, day_end=de)
    vr = r.validation_report(n_trials=4, var_sr=0.01, n_paths=50, seed=1)
    assert "monte_carlo" in vr and "dsr" in vr
    dd = r.drawdowns_table()
    assert dd is not None
    ab = kbt.metrics.alpha_beta(kbt.metrics.daily_returns(r.day_eq), kbt.metrics.daily_returns(r.day_eq))
    assert abs(ab["beta"] - 1.0) < 1e-6


def test_limit_and_stop_entry_orders():
    # signal bar 0 long; bar 1 low touches a limit level below close[0]
    # bars: idx0 close=100; idx1 open=100, high=101, low=98, close=99.5
    o = np.array([100.0, 100.0, 99.5, 99.5])
    h = np.array([100.5, 101.0, 99.8, 99.6])
    l = np.array([99.8, 98.0, 99.2, 99.4])
    c = np.array([100.0, 99.5, 99.5, 99.5])
    dev = np.array([1.0, 0.0, 0.0, 0.0])
    data = {"open": o, "high": h, "low": l, "close": c, "dev": dev}
    de = np.array([3], dtype=np.int64)
    base = (
        kbt.Strategy.create("limit")
        .long_entry("dev > 0.5")
        .short_entry("dev < -0.5")
        .long_exit("dev < -0.5")
        .short_exit("dev > 0.5")
        .take_profit(fraction=0.02)
        .stop_loss(fraction=0.02)
    )
    # limit 1% below signal close: level = 99.0 -> filled at bar 1 level (since open 100 > level)
    r_lim = base.entry_orders("limit", fraction=0.01, ttl_bars=1).run(data, day_end=de)
    tr = r_lim.trades()
    assert r_lim.n_trades == 1
    assert int(tr.iloc[0]["entry_idx"]) == 1
    assert abs(float(tr.iloc[0]["entry_price"]) - 99.0) < 1e-9

    # stop 0.5% above signal close: level = 100.5 -> bar 1 high 101 fills at max(open, level)=100.5
    r_stop = base.entry_orders("stop", fraction=0.005, ttl_bars=1).run(data, day_end=de)
    tr2 = r_stop.trades()
    assert r_stop.n_trades == 1
    assert int(tr2.iloc[0]["entry_idx"]) == 1
    assert abs(float(tr2.iloc[0]["entry_price"]) - 100.5) < 1e-9

    # limit far below (no touch) with ttl=1 expires -> no trades
    r_miss = base.entry_orders("limit", fraction=0.05, ttl_bars=1).run(data, day_end=de)
    assert r_miss.n_trades == 0


def test_partial_take_profit_and_second_target():
    # long entry at bar1 open=100; TP1=102 (2%), stop=99 (1%); bar2 high reaches 103
    # -> partial half at 102; TP2=104 (4%) reached bar3 -> remainder at 104
    o = np.array([100.0, 100.0, 100.0, 101.0, 104.0, 104.0])
    h = np.array([100.2, 100.5, 103.0, 104.5, 104.5, 104.5])
    l = np.array([99.9, 99.8, 99.9, 100.5, 103.0, 103.5])
    c = np.array([100.0, 100.2, 102.5, 103.5, 104.0, 104.0])
    dev = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    data = {"open": o, "high": h, "low": l, "close": c, "dev": dev}
    de = np.array([5], dtype=np.int64)
    st = (
        kbt.Strategy.create("partial")
        .long_entry("dev > 0.5")
        .short_entry("dev < -0.5")
        .long_exit("dev < -0.5")
        .short_exit("dev > 0.5")
        .stop_loss(fraction=0.01)
        .take_profit(fraction=0.02)
        .partial_take_profit(0.5, second_target_fraction=0.04)
        .fees(frac=0.0)
    )
    r = st.run(data, day_end=de)
    tr = r.trades()
    assert r.n_trades == 2
    assert list(tr["reason"]) == ["take_profit_partial", "take_profit"]
    assert abs(float(tr.iloc[0]["exit_price"]) - 102.0) < 1e-9
    assert abs(float(tr.iloc[1]["exit_price"]) - 104.0) < 1e-9
    # half at +2, half at +4 -> total pnl 3.0 per contract
    assert abs(float(r.pnls.sum()) - 3.0) < 1e-9
    assert abs(float(r.day_eq[-1] - (1.0 + 3.0 / 100_000.0))) < 1e-12
