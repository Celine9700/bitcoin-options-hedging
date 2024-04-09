"""The study itself on an invented market: no use of the future, and statistics that behave as claimed."""

import numpy as np
import pytest

import hedge
import volatility

from hedge import HOUR, DAY


def outcomes(n=3000, seed=1):
    """Invented one-day outcomes in which volatility falls when the price rises, by a known amount."""
    rng = np.random.default_rng(seed)
    f = {"s0": np.full(n, 1e5), "delta": rng.uniform(0.1, 0.9, n), "vega": rng.uniform(5e3, 1.5e4, n), "years": rng.uniform(0.02, 0.4, n), "sign": np.ones(n)}
    f["at"] = np.sort(rng.integers(0, 300, n)) * DAY
    f["exit_at"] = f["at"] + DAY + HOUR
    move = rng.normal(0, 0.025, n)
    f["s1"], f["v0"] = f["s0"] * (1 + move), np.full(n, 3e3)
    extra = hedge.features(f["delta"], f["vega"], f["s0"], f["years"]) @ np.array([-0.2, 0.1, 0.05])
    f["v1"] = f["v0"] + (f["delta"] + extra) * move * f["s0"] + rng.normal(0, 1, n)
    f["spot"] = f["s0"]
    return f, f["delta"] + extra


def test_regression_finds_a_known_delta_from_the_past_only():
    f, truth = outcomes()
    d = hedge.Regression(f, 90).deltas(f)
    late = f["at"] > 100 * DAY
    assert np.isnan(d[f["at"] < 5 * DAY]).all()
    np.testing.assert_allclose(d[late], truth[late], atol=2e-3)
    changed = {k: v.copy() for k, v in f.items()}
    changed["v1"][f["exit_at"] >= 200 * DAY] *= 3
    again = hedge.Regression(changed, 90).deltas(changed)
    before = f["at"] <= 200 * DAY
    np.testing.assert_array_equal(d[before], again[before])
    assert not np.allclose(d[~before], again[~before])


def test_bootstrap_interval_covers_and_holm():
    rng = np.random.default_rng(5)
    hits = 0
    for i in range(200):
        b = rng.chisquare(3, 200)
        hits += (r := hedge.gain(b, 0.9 * b + rng.normal(0, 0.3, 200), 7, 500, i))["low"] <= 0.1 <= r["high"]
    assert 0.86 <= hits / 200 <= 1
    assert hedge.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert hedge.tail_mean(np.arange(100.0)) == 2.0
    names, means = hedge.day_means(np.array([1.0, 3, 10]), np.array(["a", "a", "b"]))
    assert list(means) == [2, 10]


def test_variance_forecasts_use_finished_targets():
    rng = np.random.default_rng(2)
    rv = np.exp(rng.normal(-1.5, 0.5, 400))
    x = np.stack([rv, volatility.average(rv, 7), volatility.average(rv, 30)], 1)
    y = volatility.future(rv, 7)
    assert y[10] == pytest.approx(rv[11:18].mean()) and np.isnan(y[-7:]).all()
    a = volatility.rolling_ols(x, y, 7, 200)
    later = rv.copy()
    later[301:] *= 5
    b = volatility.rolling_ols(np.stack([later, volatility.average(later, 7), volatility.average(later, 30)], 1), volatility.future(later, 7), 7, 200)
    np.testing.assert_allclose(a[200:301], b[200:301])
    assert not np.isclose(a[302], b[302])
    r = rng.normal(0, 0.02, 260)
    g = volatility.garch(r, 200)
    r2 = r.copy()
    r2[231:] *= 4
    np.testing.assert_allclose(g[200:231], volatility.garch(r2, 200)[200:231])
