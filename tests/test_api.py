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
