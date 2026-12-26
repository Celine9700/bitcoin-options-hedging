"""The study itself on an invented market: no use of the future, and statistics that behave as claimed."""
from datetime import date

import numpy as np
import polars as pl
import pytest

import hedge
import panel
import volatility
from model import black

FIRST = date(2025, 3, 3)
HOUR, DAY = panel.HOUR, panel.DAY


def market(folder, change_after=None, seed=3):
    """Three days of invented trades. After `change_after`, prices and volatilities differ from the unchanged market."""
    rng = np.random.default_rng(seed)
    start = panel.ms(FIRST)
    times = np.sort(rng.integers(start, start + 3 * DAY, 9000))
    spot = 90_000 * np.exp(np.cumsum(rng.normal(0, 0.0004, len(times))))
    terms = {"7MAR25": panel.ms("2025-03-07"), "14MAR25": panel.ms("2025-03-14"), "28MAR25": panel.ms("2025-03-28"), "25APR25": panel.ms("2025-04-25"), "27JUN25": panel.ms("2025-06-27")}
    name, strikes = np.array(list(terms))[rng.integers(0, 5, len(times))], rng.integers(70, 115, len(times)) * 1000.0
    years = (np.array([terms[n] for n in name]) + 8 * HOUR - times) / panel.YEAR_MS
    late = times > (change_after or 10**15)
    spot = np.where(late, spot * 1.07, spot)
    forward = spot * (1 + 0.08 * years)
    k = np.log(strikes / forward)
    vol = 0.55 - 0.1 * k + 0.6 * k * k + np.where(late, 0.2, 0)
    sign = np.where(strikes >= forward, 1.0, -1.0)
    price = black(sign, forward, strikes, years, vol)[0] / forward
    f = pl.DataFrame({"timestamp": times, "trade_seq": np.arange(len(times)), "instrument_name": [f"BTC-{n}-{int(s)}-{'C' if g > 0 else 'P'}" for n, s, g in zip(name, strikes, sign)],
                      "price": price, "mark_price": price, "iv": 100 * vol, "index_price": spot, "amount": 1.0, "direction": "buy"})
    (folder / "options").mkdir(parents=True)
    for i in range(3):
        day = date(2025, 3, 3 + i)
        f.filter((pl.col("timestamp") >= panel.ms(day)) & (pl.col("timestamp") < panel.ms(day) + DAY)).write_parquet(folder / "options" / f"{day}.parquet")
    index = {start + h * HOUR: float(spot[max(np.searchsorted(times, start + h * HOUR, side="right") - 1, 0)]) for h in range(73)}
    return index


def run(folder, monkeypatch, change_after=None):
    index = market(folder, change_after)
    monkeypatch.setattr(panel, "DATA", folder)
    quotes = panel.quotes_for(FIRST, date(2025, 3, 5))
    fitted = panel.fit_surfaces(pl.concat(quotes.values()), 2)
    rows = panel.one_day([date(2025, 3, 4)], quotes, panel.Surfaces(fitted), index, panel.ms("2025-03-07"))
    return quotes, fitted, rows


def test_nothing_after_the_decision_changes_it(tmp_path, monkeypatch):
    decision = panel.ms("2025-03-04") + 16 * HOUR
    q0, f0, r0 = run(tmp_path / "a", monkeypatch)
    q1, f1, r1 = run(tmp_path / "b", monkeypatch, decision)
    q2, f2, r2 = run(tmp_path / "c", monkeypatch, decision + 2 * HOUR)
    assert len(r0) > 20 and r0["exit_at"].is_not_null().sum() > 5
    assert q0[decision].equals(q1[decision]) and not q0[decision + 8 * HOUR].equals(q1[decision + 8 * HOUR])
    early = pl.col("time") <= decision
    assert f0.filter(early).equals(f1.filter(early)) and not f0.filter(~early).equals(f1.filter(~early))
    known = ["instrument_name", "at", "rank", "ratio", "r_vol", "r_delta", "r_slope", "r_heston_delta", "r_heston_mv_delta"]
    assert r0.select(known).equals(r1.select(known))
    # Entries happen up to two hours later at the then current price. What follows them may not matter.
    at_entry = [*known, "entry_at", "s0", "v0", "vol", "delta", "slope", "heston_delta", "heston_mv_delta"]
    assert r0.select(at_entry).equals(r2.select(at_entry))
    assert not r0["v1"].equals(r2["v1"])


def test_surface_recovers_the_invented_smile(tmp_path, monkeypatch):
    quotes, fitted, _ = run(tmp_path, monkeypatch)
    at = max(quotes)
    surfaces = panel.Surfaces(fitted)
    for years in (10 / 365, 24 / 365):
        for k in (-0.1, 0.0, 0.08):
            vol, slope = surfaces.smile(at, years, k)
            assert vol == pytest.approx(0.55 - 0.1 * k + 0.6 * k * k, abs=0.01)
            assert slope == pytest.approx(-0.1 + 1.2 * k, abs=0.08)
    assert surfaces.heston_at(at + HOUR) is None  # nothing is returned for a time that was never fitted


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


def test_simulated_hedging_error_shrinks_with_the_square_root_of_trades():
    import subprocess
    program = next(p for b in ("build", "build-linux") for p in (panel.HERE / b / "engine.exe", panel.HERE / b / "engine") if p.exists())
    rows = [list(map(float, r.split(","))) for r in subprocess.run([program, "simulate", "4000"], capture_output=True, text=True, check=True).stdout.split()[1:]]
    r = {int(x[0]): x for x in rows}
    assert r[30][1] / r[120][1] == pytest.approx(2, rel=0.1)  # four times the trades, half the error
    assert r[120][1] == pytest.approx(r[120][3], rel=0.06) and r[120][4] == pytest.approx(r[120][5], rel=0.03)
    assert r[480][4] > r[120][4] > r[30][4]
