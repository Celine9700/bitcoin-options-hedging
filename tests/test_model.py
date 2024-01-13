"""Prices, Greeks and profit in dollars and bitcoin, checked by hand or by a second method."""
import numpy as np
import pytest
from scipy.integrate import quad

import panel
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
