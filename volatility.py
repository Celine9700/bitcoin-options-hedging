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
