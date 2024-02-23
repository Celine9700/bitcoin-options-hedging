"""Prices, Greeks and profit in dollars and bitcoin, checked by hand or by a second method."""
import numpy as np
import pytest
from scipy.integrate import quad

import panel
from hedge import model_deltas, run_path
from model import black, implied, implied_forward, option_pnl_usd, perp_pnl_btc

GRID = [(s, k, t, v) for s in (1, -1) for k in (70_000, 100_000, 130_000) for t in (0.01, 0.1, 0.8) for v in (0.3, 0.9)]


@pytest.mark.parametrize("sign,strike,years,vol", GRID)
def test_black_by_integration_and_differences(sign, strike, years, vol):
    f = 100_000.0
    price, delta, gamma, vega, theta = black(sign, f, strike, years, vol)
    dev = vol * years**0.5
    edge = (np.log(strike / f) + dev * dev / 2) / dev
    pay = lambda z: max(sign * (f * np.exp(dev * z - dev * dev / 2) - strike), 0) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    edge = np.clip(edge, -10, 12)
    assert price == pytest.approx(quad(pay, -10, edge, limit=200)[0] + quad(pay, edge, 12, limit=200)[0], abs=1e-3)
    h = 5.0
    up, down = black(sign, f + h, strike, years, vol)[0], black(sign, f - h, strike, years, vol)[0]
    assert delta == pytest.approx((up - down) / (2 * h), abs=1e-5)
    assert gamma == pytest.approx((up - 2 * price + down) / h**2, abs=1e-7)
    assert vega == pytest.approx((black(sign, f, strike, years, vol + 1e-5)[0] - black(sign, f, strike, years, vol - 1e-5)[0]) / 2e-5, rel=1e-4, abs=1e-2)
    assert theta == pytest.approx((black(sign, f, strike, years - 1e-6, vol)[0] - black(sign, f, strike, years + 1e-6, vol)[0]) / 2e-6, rel=1e-3, abs=1)


def test_parity_and_implied_values():
    f, t, k = 100_000.0, 0.2, np.array([60_000.0, 95_000, 100_000, 170_000])
    call, put = black(1, f, k, t, 0.7)[0], black(-1, f, k, t, 0.7)[0]
    np.testing.assert_allclose(call - put, f - k, atol=1e-9)
    np.testing.assert_allclose(implied(1, f, k, t, call), 0.7, atol=1e-8)
    np.testing.assert_allclose(implied(-1, f, k, t, put), 0.7, atol=1e-8)
    np.testing.assert_allclose(implied_forward(-1.0, k, t, 0.7, put / f, 98_000.0 * np.ones(4)), f, rtol=1e-8)
    assert np.isnan(implied(1, f, 90_000.0, t, 9_000.0))  # below intrinsic value


def test_python_and_cpp_agree():
    rows = [(s, k, t, v) for s, k, t, v in GRID]
    out = panel.engine("black", "\n".join(f"{'C' if s > 0 else 'P'} 100000 {k} {t} {v}" for s, k, t, v in rows))
    for (s, k, t, v), got in zip(rows, out.iter_rows()):
        p, d, _, vega, _ = black(s, 100_000.0, k, t, v)
        np.testing.assert_allclose(got, (p, d, vega), rtol=1e-9, atol=1e-7)


def heston_call_reference(p, strike, t):
    """Heston's own two-probability formula with adaptive integration. Shares nothing with the C++ code."""
    v0, kappa, theta, xi, rho = p
    def phi(u):
        b = kappa - rho * xi * 1j * u
        d = np.sqrt(b * b + xi * xi * (1j * u + u * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * t)
        return np.exp(kappa * theta / xi**2 * ((b - d) * t - 2 * np.log((1 - g * e) / (1 - g))) + v0 / xi**2 * (b - d) * (1 - e) / (1 - g * e))
    k = np.log(strike)
    p2 = 0.5 + quad(lambda u: (np.exp(-1j * u * k) * phi(u) / (1j * u)).real, 1e-9, 400, limit=2000, epsabs=1e-11)[0] / np.pi
    p1 = 0.5 + quad(lambda u: (np.exp(-1j * u * k) * phi(u - 1j) / (1j * u)).real, 1e-9, 400, limit=2000, epsabs=1e-11)[0] / np.pi
    return p1 - strike * p2, p1


def test_heston_matches_a_second_formula():
    p = (0.3, 4.0, 0.35, 2.0, -0.25)
    for t in (7 / 365, 0.25):
        for k in (-0.15, 0.0, 0.2):
            got = panel.engine("heston", " ".join(map(str, (*p, t, k)))).row(0)
            price, delta = heston_call_reference(p, np.exp(k), t)
            assert got[0] == pytest.approx(price, abs=1e-8)
            assert got[1] == pytest.approx(delta, abs=1e-7)


def test_inverse_option_by_hand():
    """One call bought for 0.05 bitcoin at 100,000 and worth 0.07 at 104,000.

    Dollars: 0.07 * 104,000 - 0.05 * 100,000 = 7,280 - 5,000 = 2,280.
    Selling 0.55 bitcoin of perpetual (55,000 dollars) gains 55,000 * (1/104,000 - 1/100,000) = -0.0211538 bitcoin,
    which is -2,200 dollars at 104,000. The hedged gain is 80 dollars.
    """
    assert option_pnl_usd(0.05, 100_000, 0.07, 104_000) == pytest.approx(2_280)
    perp = perp_pnl_btc(-0.55, 100_000, 104_000)
    assert perp == pytest.approx(-0.02115385, abs=1e-8)
    assert perp * 104_000 == pytest.approx(-2_200)
    assert 2_280 + perp * 104_000 == pytest.approx(80)


@pytest.mark.parametrize("sign", [1, -1])
def test_each_delta_removes_first_order_risk_in_its_own_currency(sign):
    s, basis, k, t, vol, h = 100_000.0, 1.02, 105_000.0, 0.1, 0.6, 1.0
    btc = lambda spot: black(sign, spot * basis, k, t, vol)[0] / (spot * basis)
    n_d1 = black(sign, s * basis, k, t, vol)[1]
    usd = (btc(s + h) * (s + h) - btc(s - h) * (s - h)) / (2 * h)
    assert usd == pytest.approx(n_d1, abs=1e-6)
    in_btc = s * (btc(s + h) - btc(s - h)) / (2 * h)
    assert in_btc == pytest.approx(n_d1 - btc(s), abs=1e-6)  # premium-adjusted
    move = 1.0
    for unit_delta, gain in ((n_d1, lambda s1: option_pnl_usd(btc(s), s, btc(s1), s1) + perp_pnl_btc(-n_d1, s, s1) * s1),
                             (n_d1 - btc(s), lambda s1: btc(s1) - btc(s) + perp_pnl_btc(-(n_d1 - btc(s)), s, s1))):
        scale = 1 if unit_delta == n_d1 else s
        assert abs(gain(s + move) * scale) < 1e-4 and abs(gain(s - move) * scale) < 1e-4


def path(prices, settle, strike, sign=1.0, premium=3_000.0):
    p = np.array(prices[:-1], float)
    return {"index": p, "perp": p, "funding": np.zeros(len(p)), "settle": settle, "settle_perp": float(prices[-1]), "premium": premium, "sign": sign, "strike": strike}


@pytest.mark.parametrize("sign,settle", [(1.0, 112_000.0), (-1.0, 112_000.0), (1.0, 91_000.0), (-1.0, 91_000.0)])
def test_settlement_identity(sign, settle):
    """Held fully hedged as if certain to be exercised, a call becomes a put: only strike and premium remain."""
    p = path([100_000, 97_000, 105_000, settle], settle, 100_000.0, sign)
    r = run_path(p, np.full(3, sign), 1, 0.0, 0.0)
    other_side = max(-sign * (settle - 100_000), 0)
    assert r["net"] == pytest.approx(sign * (settle - 100_000) + other_side - 3_000 - sign * (settle - 100_000), abs=1e-6)
    assert r["option"] + r["hedge"] == pytest.approx(r["net"])


def test_costs_and_funding_by_hand():
    p = path([100_000, 110_000, 110_000], 110_000.0, 100_000.0)
    p["funding"] = np.array([0.0001, 0.0])
    r = run_path(p, np.array([0.5, 0.5]), 1, 0.0, 0.001)
    # Short 0.5 at 100,000: loses 5,000 and receives 0.0001 * 50,000 = 5. The notional is now 0.4545 bitcoin, so 0.04545 more is sold.
    assert r["hedge"] == pytest.approx(-5_000)
    assert r["funding"] == pytest.approx(5)
    assert r["fees"] == pytest.approx(0.001 * (50_000 + (0.5 - 0.5 / 1.1) * 110_000 + 55_000))
    assert r["net"] == pytest.approx(10_000 - 3_000 - 5_000 + 5 - r["fees"])
    assert run_path(p, np.array([0.5, 0.5]), 1, 0.1, 0.001)["trades"] == 1  # inside the no-trade band


def test_bitcoin_and_dollar_books_agree_for_one_step():
    p = path([100_000, 108_000], 108_000.0, 100_000.0)
    usd, btc = (run_path(p, np.array([0.5]), 1, 0.0, 0.0, u) for u in ("usd", "btc"))
    assert btc["hedge"] * 108_000 == pytest.approx(usd["hedge"])
    # The dollar book starts with premium dollars, the bitcoin book with premium bitcoin. The gap is the move on that bitcoin.
    assert btc["net"] * 108_000 == pytest.approx(usd["net"] - 3_000 * 0.08)


def test_smile_delta_equals_a_moved_smile():
    """Reprice with a smile that travels with the forward (or stays, tilted the local-volatility way) and difference it."""
    f, k, t = 100_000.0, 110_000.0, 0.1
    smile = lambda x: 0.6 - 0.2 * x + 0.5 * x * x
    x = np.log(k / f)
    vol, slope = smile(x), -0.2 + x
    _, delta, _, vega, _ = black(1, f, k, t, vol)
    c = {n: np.array([v]) for n, v in dict(delta=delta, vega=vega, slope=slope, strike=k, k=x, heston_delta=0, heston_mv_delta=0).items()}
    d = model_deltas(c)
    h = 1.0
    moved = (black(1, f + h, k, t, smile(np.log(k / (f + h))))[0] - black(1, f - h, k, t, smile(np.log(k / (f - h))))[0]) / (2 * h)
    assert d["svi_moneyness"][0] == pytest.approx(moved, abs=1e-6)
    assert d["svi_local"][0] == pytest.approx(2 * delta - moved, abs=1e-6)
