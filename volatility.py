"""Forecast bitcoin's realised variance one, seven and thirty days ahead.

Realised variance is the sum of squared five-minute BTCUSDT returns over a UTC day, times 365.
A forecast made at midnight uses nothing after midnight, and a model is trained only on targets already complete.
"""
import numpy as np
from scipy.optimize import minimize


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
