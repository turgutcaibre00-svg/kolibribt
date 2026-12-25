from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402


def test_black_scholes_known_values_and_parity():
    # At-the-money call, S=K=100, T=1, r=0, vol=0.2 -> 7.965567...
    c = kbt.bs_price(100, 100, 1.0, 0.0, 0.2, "call")
    p = kbt.bs_price(100, 100, 1.0, 0.0, 0.2, "put")
    assert c == pytest.approx(7.9655674554, rel=1e-8)
    assert c == pytest.approx(p, rel=1e-12)
    S, K, T, r, q, vol = 103.0, 98.0, 0.75, 0.04, 0.015, 0.27
    cc = kbt.bs_price(S, K, T, r, vol, "call", q)
    pp = kbt.bs_price(S, K, T, r, vol, "put", q)
    assert cc - pp == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), rel=1e-10)
    # expiry intrinsic
    assert kbt.bs_price(110, 100, 0.0, 0.05, 0.2, "call") == pytest.approx(10.0)
    assert kbt.bs_price(90, 100, 0.0, 0.05, 0.2, "put") == pytest.approx(10.0)
    # vectorized + dividend
    spots = np.linspace(80, 120, 5)
    out = kbt.bs_price(spots, 100, 1.0, 0.03, 0.25, "call")
    assert isinstance(out, np.ndarray) and out.shape == (5,)
    assert out[0] < out[2] < out[4]


def test_greeks_finite_difference():
    S, K, T, r, q, v = 100.0, 100.0, 0.75, 0.03, 0.01, 0.25
    for right in ("call", "put"):
        g = kbt.bs_greeks(S, K, T, r, v, right, q)
        eps = 1e-5
        dS = 1e-3
        dv = 1e-4
        dT = 1e-4
        dr = 1e-5
        price = kbt.bs_price(S, K, T, r, v, right, q)
        delta_fd = (kbt.bs_price(S + dS, K, T, r, v, right, q) - kbt.bs_price(S - dS, K, T, r, v, right, q)) / (2 * dS)
        gamma_fd = (
            kbt.bs_price(S + dS, K, T, r, v, right, q)
            - 2 * price
            + kbt.bs_price(S - dS, K, T, r, v, right, q)
        ) / (dS * dS)
        vega_fd = (kbt.bs_price(S, K, T, r, v + dv, right, q) - kbt.bs_price(S, K, T, r, v - dv, right, q)) / (2 * dv)
        theta_fd = -(kbt.bs_price(S, K, T + dT, r, v, right, q) - kbt.bs_price(S, K, T - dT, r, v, right, q)) / (2 * dT)
        rho_fd = (kbt.bs_price(S, K, T, r + dr, v, right, q) - kbt.bs_price(S, K, T, r - dr, v, right, q)) / (2 * dr)
        assert g["delta"] == pytest.approx(delta_fd, abs=2e-4)
        assert g["gamma"] == pytest.approx(gamma_fd, abs=2e-4)
        assert g["vega"] == pytest.approx(vega_fd, abs=2e-3)
        assert g["theta"] == pytest.approx(theta_fd, abs=2e-3)
        assert g["rho"] == pytest.approx(rho_fd, abs=2e-3)


def test_implied_volatility_roundtrip():
    cases = [
        (100, 100, 1.0, 0.05, 0.02, 0.20),
        (100, 120, 0.5, 0.03, 0.0, 0.35),
        (100, 80, 2.0, 0.01, 0.01, 0.15),
        (50, 50, 0.1, 0.0, 0.0, 0.60),
    ]
    for right in ("call", "put"):
        for S, K, T, r, q, vol in cases:
            price = kbt.bs_price(S, K, T, r, vol, right, q)
            iv = kbt.implied_volatility(price, S, K, T, r, right, q)
            assert iv == pytest.approx(vol, rel=1e-4, abs=1e-5)
    # invalid price -> nan
    assert math.isnan(kbt.implied_volatility(1e9, 100, 100, 1, 0.0, "call"))
    # vectorised spot prices
    spots = np.linspace(90, 110, 5)
    prices = kbt.bs_price(spots, 100, 1.0, 0.0, 0.25, "call")
    iv_arr = kbt.implied_volatility(prices, spots, 100, 1.0, 0.0, "call")
    np.testing.assert_allclose(iv_arr, 0.25, rtol=1e-4)


def test_option_structures_and_payoffs():
    spot = np.array([80.0, 100.0, 120.0])
    # long call payoff
    lc = kbt.long_call(100)
    np.testing.assert_allclose(kbt.expiry_payoff(lc, spot), [0.0, 0.0, 2000.0])
    # long call PnL with premium 5 (per share) -> *100 multiplier
    np.testing.assert_allclose(kbt.expiry_payoff(lc, spot, premiums=[5.0]), [-500.0, -500.0, 1500.0])
    # spreads
    bc = kbt.bull_call_spread(100, 110)
    # at 120: long 100 call 20*100 - short 110 call 10*100 = 1000
    np.testing.assert_allclose(kbt.expiry_payoff(bc, spot), [0.0, 0.0, 1000.0])
    # straddle: max loss premium at 100, payoff |S-K|*100
    st = kbt.long_straddle(100)
    np.testing.assert_allclose(kbt.expiry_payoff(st, spot), [2000.0, 0.0, 2000.0])
    # iron condor: defined risk; at 80/120 capped
    ic = kbt.iron_condor(85, 95, 105, 115)
    pay = kbt.expiry_payoff(ic, spot)
    assert pay[0] == pytest.approx(-1000.0)
    assert pay[1] == pytest.approx(0.0)
    assert pay[2] == pytest.approx(-1000.0)
    # factories return valid legs
    assert len(kbt.short_strangle(90, 110)) == 2
    assert len(kbt.collar(90, 110)) == 2
    with pytest.raises(ValueError):
        kbt.OptionLeg("bad", 100)
    with pytest.raises(ValueError):
        kbt.OptionLeg("call", 100, quantity=0)


def test_simulate_options_premium_path_exact():
    n = 10
    spot = np.full(n, 100.0)
    # premiums per share for one long call leg; expiry index 8
    prem = np.array([5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0])
    ent = np.zeros(n, bool); ent[1] = True
    ext = np.zeros(n, bool); ext[4] = True
    legs = [kbt.OptionLeg("call", 100, quantity=1, expiry_idx=8, multiplier=100)]
    res = kbt.simulate_options(
        legs, spot, ent, ext, premiums=[prem], contracts=1,
        fee_per_contract=1.0, slippage_frac=0.01, init_cash=10_000.0,
        day_end=np.array([n - 1]),
    )
    assert res.n_trades == 1
    tr = res.trades(pandas=False)[0]
    # entry signal idx1 -> fill idx2 at 6*(1+0.01)=6.06; exit idx4 -> fill idx5 at 7*(1-0.01)=6.93
    exp_pnl = (6.93 - 6.06) * 100 * 1 - 2 * 1.0
    assert tr["entry_idx"] == 2 and tr["exit_idx"] == 5 and tr["exit_reason"] == "signal"
    assert tr["entry_value"] == pytest.approx(6.06 * 100)
    assert tr["exit_value"] == pytest.approx(6.93 * 100)
    assert tr["fees"] == pytest.approx(2.0)
    assert tr["pnl"] == pytest.approx(exp_pnl)
    assert res.stats()["trades"] == 1
    assert res.equity(pandas=False)[-1] == pytest.approx(1 + exp_pnl / 10_000.0)

    # expiry auto-settlement at intrinsic; no exit signal
    ext2 = np.zeros(n, bool)
    res2 = kbt.simulate_options(
        [kbt.OptionLeg("call", 100, quantity=1, expiry_idx=8, multiplier=100)],
        np.linspace(100, 110, n), ent, ext2,
        premiums=[prem], contracts=1, fee_per_contract=0.0, slippage_frac=0.0,
        init_cash=10_000.0,
    )
    tr2 = res2.trades(pandas=False)[0]
    assert tr2["exit_reason"] == "expiry"
    assert tr2["exit_idx"] == 8
    expected = (max(float(np.linspace(100, 110, n)[8]) - 100.0, 0.0) - 6.0) * 100
    assert tr2["pnl"] == pytest.approx(expected)


def test_simulate_options_model_priced_multileg_and_equity_mtm():
    n = 60
    spot = np.linspace(100.0, 108.0, n)
    ent = np.zeros(n, bool); ent[1] = True
    ext = np.zeros(n, bool); ext[50] = True
    legs = kbt.bull_call_spread(100, 110, expiry_idx=55, vol=0.25)
    res = kbt.simulate_options(
        legs, spot, ent, ext, rate=0.02, periods_per_year=252,
        contracts=1, fee_per_contract=0.75, slippage_frac=0.0005,
        init_cash=50_000.0, day_end=np.array([29, n - 1]),
    )
    assert res.n_trades == 1
    tr = res.trades(pandas=False)[0]
    # entry signal idx1 -> fill idx2; exit idx50 -> fill idx51
    assert tr["entry_idx"] == 2 and tr["exit_idx"] == 51
    # long call deeper ITM than short call; spot rose => positive PnL
    assert tr["pnl"] > 0
    assert res.stats()["max_drawdown_pct"] >= 0.0
    # open until expiry settles at intrinsic
    res_exp = kbt.simulate_options(
        legs, spot, ent, None, rate=0.02, periods_per_year=252,
        contracts=1, fee_per_contract=0.0, slippage_frac=0.0,
        init_cash=50_000.0,
    )
    tr_e = res_exp.trades(pandas=False)[0]
    assert tr_e["exit_reason"] == "expiry"
    # at expiry spot >110 -> spread max value 10*100; entry premium was lower
    assert tr_e["pnl"] > 0
    # no same-event lookahead: signal at 1 fills at 2
    assert tr_e["entry_idx"] == 2


def test_simulate_options_end_of_data_close():
    n = 8
    spot = np.full(n, 100.0)
    ent = np.zeros(n, bool); ent[n - 2] = True  # fills on the last event
    res = kbt.simulate_options(
        kbt.long_put(100, expiry_idx=n - 1, vol=0.2),
        spot, ent, None, rate=0.0, periods_per_year=252,
        init_cash=1000.0, fee_per_contract=0.0, slippage_frac=0.0,
    )
    assert res.n_trades == 1
    tr = res.trades(pandas=False)[0]
    assert tr["entry_idx"] == n - 1 and tr["exit_idx"] == n - 1
    assert tr["exit_reason"] == "end_of_data"
    assert tr["pnl"] == pytest.approx(0.0)
