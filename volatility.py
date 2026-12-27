"""Forecast bitcoin's realised variance one, seven and thirty days ahead.

  python volatility.py development
  python volatility.py test

Realised variance is the sum of squared five-minute BTCUSDT returns over a UTC day, times 365.
A forecast made at midnight uses nothing after midnight, and a model is trained only on targets already complete.
"""
from datetime import UTC, datetime
import json
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize

from hedge import DAY, HOUR, block_indices, holm
from panel import DATA, HERE, P, Surfaces, committed, ms

HORIZONS = (1, 7, 30)
NAMES = {"har": "HAR", "har_dvol": "HAR with DVOL", "ewma": "EWMA", "garch": "GARCH(1,1)", "dvol": "DVOL squared", "dvol_scaled": "DVOL, scaled on the past", "implied": "Option surface"}


def daily():
    """Day start, realised variance (yearly) and close-to-close return for each complete UTC day."""
    f = pl.read_parquet(DATA / "btcusdt_5m.parquet").with_columns(day=pl.col("timestamp") // DAY * DAY, r=pl.col("close").log().diff())
    g = f.group_by("day").agg(pl.len().alias("n"), (pl.col("r") ** 2).sum().alias("rv"), pl.col("r").sum()).sort("day").filter(pl.col("n") >= 280)
    return g["day"].to_numpy(), 365 * g["rv"].to_numpy(), g["r"].to_numpy()


def average(x, n):
    """Mean of the last n values up to and including each position."""
    c = np.cumsum(np.append(0.0, x))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def future(x, h):
    out = np.full(len(x), np.nan)
    out[: len(x) - h] = average(x, h)[h:]
    return out


def rolling_ols(x, y, h, start):
    """Regression in logs, refitted daily on rows whose target ended by position i. Half the residual variance undoes the log.

    An earlier version in levels could forecast almost no variance on a quiet day. Logs keep every forecast positive.
    """
    x, y, out = np.column_stack([np.ones(len(x)), np.log(x)]), np.log(y), np.full(len(y), np.nan)
    good = np.isfinite(x).all(1)
    for i in range(start, len(y)):
        past = np.flatnonzero(good[: i - h + 1])
        if good[i] and len(past) > 100:
            b = np.linalg.lstsq(x[past], y[past], rcond=None)[0]
            out[i] = np.exp(x[i] @ b + (y[past] - x[past] @ b).var() / 2)
    return out


def garch(r, start, every=30):
    """Expanding maximum likelihood, refitted every `every` days. Returns the filtered next-day variance and persistence."""
    r2 = (100 * r) ** 2
    def run(p):
        w, a, b = p
        v = np.empty(len(r2) + 1)
        v[0] = r2[:100].mean()
        for i, x in enumerate(r2):
            v[i + 1] = w + a * x + b * v[i]
        return v
    out, theta = np.full((len(r), 3), np.nan), np.array([0.5, 0.05, 0.9])
    for i in range(start, len(r)):
        if (i - start) % every == 0:
            sample = r2[: i + 1]
            def loss(p):
                w, a, b = p
                v = [sample[:100].mean()]
                for x in sample[:-1]:
                    v.append(w + a * x + b * v[-1])
                v = np.array(v)
                return float((np.log(v) + sample / v).mean())
            theta = minimize(loss, theta, method="L-BFGS-B", bounds=[(1e-3, 20), (1e-3, 0.5), (0.3, 0.985)]).x
            path = run(theta)
        w, a, b = theta
        out[i] = path[i + 1], min(a + b, 0.999), w / (1 - min(a + b, 0.999))
    return out


def surface_variance(at, h):
    s = _surfaces.smile(at, h / 365, 0.0)
    return s[0] ** 2 if s else np.nan


def forecasts(period):
    global _surfaces
    day, rv, r = daily()
    end = ms(P["periods"][period]["last_day"]) + DAY
    keep = day < end
    day, rv, r = day[keep], rv[keep], r[keep]
    dvol = pl.read_parquet(DATA / "dvol.parquet")
    close = dict(zip(dvol["timestamp"].to_list(), dvol["dvol_close"].to_list()))
    # An hourly bar is stamped with its start, so the bar known at midnight is the one that began at 23:00.
    implied30 = np.array([(close.get(int(d) + 23 * HOUR, np.nan) / 100) ** 2 for d in day])
    _surfaces = Surfaces(pl.read_parquet(DATA / f"{period}_surfaces.parquet"))
    start = int(np.searchsorted(day, ms(P["periods"][period]["volatility_from"]))) - 1
    har = np.stack([rv, average(rv, 7), average(rv, 30)], 1)
    ewma = np.empty(len(r))
    ewma[0] = r[:30].var()
    for i in range(1, len(r)):
        ewma[i] = 0.94 * ewma[i - 1] + 0.06 * r[i] ** 2
    g = garch(r, start)
    out = {}
    for h in HORIZONS:
        y = future(rv, h)
        rate = (1 - g[:, 1] ** h) / (h * (1 - g[:, 1]))
        f = {"har": rolling_ols(har, y, h, start), "har_dvol": rolling_ols(np.column_stack([har, implied30]), y, h, start), "ewma": 365 * ewma,
             "garch": 365e-4 * (g[:, 2] + (g[:, 0] - g[:, 2]) * rate), "dvol": implied30, "dvol_scaled": rolling_ols(implied30[:, None], y, h, start),
             "implied": np.array([surface_variance(int(d) + DAY, h) if i >= start else np.nan for i, d in enumerate(day)])}
        use = np.arange(len(y)) >= start
        use &= np.isfinite(y) & np.all([np.isfinite(x) & (x > 0) for x in f.values()], 0)
        out[h] = (day[use] + DAY, y[use], {n: x[use] for n, x in f.items()})
    return out


def qlike(y, f):
    return y / f - np.log(y / f) - 1


def score(period):
    report = {}
    for h, (made, y, f) in forecasts(period).items():
        block = max(7, 2 * h)
        pick = block_indices(len(y), block, P["statistics"]["draws"], P["statistics"]["seed"])
        rows = {}
        for name, x in f.items():
            rows[name] = {"qlike": float(qlike(y, x).mean()), "mse": float(((y - x) ** 2).mean()), "mean_forecast_vol": float(np.sqrt(x.mean()))}
            if name != "har":
                for label, loss in (("qlike", qlike), ("mse", lambda a, b: (a - b) ** 2)):
                    d = loss(y, x) - loss(y, f["har"])
                    b = d[pick].mean(1)
                    rows[name][f"{label}_minus_har"] = {"mean": float(d.mean()), "low": float(np.quantile(b, 0.025)), "high": float(np.quantile(b, 0.975)),
                                                       "p": float((1 + (np.abs(b - d.mean()) >= abs(d.mean())).sum()) / (len(b) + 1))}
        report[str(h)] = {"forecasts": len(y), "non_overlapping": len(y) // h, "block_days": block, "realised_vol": float(np.sqrt(y.mean())),
                          "first": str(datetime.fromtimestamp(made[0] / 1000, UTC).date()), "last": str(datetime.fromtimestamp(made[-1] / 1000, UTC).date()), "models": rows}
    keys = [(h, m) for h in report for m in report[h]["models"] if m != "har"]
    for (h, m), q in zip(keys, holm([report[h]["models"][m]["qlike_minus_har"]["p"] for h, m in keys])):
        report[h]["models"][m]["qlike_minus_har"]["holm"] = q
    return report


if __name__ == "__main__":
    period = sys.argv[1]
    target = HERE / "reports" / f"volatility_{period}.json"
    if period == "test" and (not committed() or target.exists()):
        raise SystemExit("The protocol is not committed, or the test was already scored")
    out = score(period)
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for h, r in out.items():
        print(h, r["forecasts"], f"{r['realised_vol']:.3f}", {m: round(x["qlike"], 4) for m, x in r["models"].items()})
