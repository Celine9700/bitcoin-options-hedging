"""Forecast bitcoin's realised variance one, seven and thirty days ahead.

Realised variance is the sum of squared five-minute BTCUSDT returns over a UTC day, times 365.
A forecast made at midnight uses nothing after midnight, and a model is trained only on targets already complete.
"""
import numpy as np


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
