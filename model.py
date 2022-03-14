import numpy as np
from scipy.special import ndtr

YEAR_MS = 365 * 86_400_000


def black(sign, forward, strike, years, vol):
    """Undiscounted price, delta, gamma, vega and theta (per year). sign is +1 for calls and -1 for puts."""
    root = np.sqrt(years)
    dev = vol * root
    d1 = np.log(forward / strike) / dev + dev / 2
    n = np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi)
    price = sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * (d1 - dev)))
    return price, sign * ndtr(sign * d1), n / (forward * dev), forward * n * root, -forward * n * vol / (2 * root)
