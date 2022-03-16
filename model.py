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


def implied(sign, forward, strike, years, price):
    """Implied volatility by bisection and Newton on the option without intrinsic value. NaN where none exists."""
    sign, forward, strike, years, price = np.broadcast_arrays(*(np.asarray(x, float) for x in (sign, forward, strike, years, price)))
    side = np.where(strike >= forward, 1.0, -1.0)
    target = price - np.where(sign == side, 0.0, sign * (forward - strike))  # parity: C - P = F - K
    low, high = np.full(target.shape, 1e-4), np.full(target.shape, 20.0)
    vol = np.full(target.shape, 0.6)
    with np.errstate(all="ignore"):
        for _ in range(60):
            p, _, _, vega, _ = black(side, forward, strike, years, vol)
            low, high = np.where(p < target, vol, low), np.where(p < target, high, vol)
            step = vol - (p - target) / vega
            vol = np.where((step > low) & (step < high), step, (low + high) / 2)
        p = black(side, forward, strike, years, vol)[0]
    return np.where((target > 0) & (np.abs(p - target) < 1e-7 * forward), vol, np.nan)
