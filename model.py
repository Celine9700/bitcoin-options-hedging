"""Black-76 in numpy, SVI, and the profit and loss of Deribit's bitcoin-settled options.

An option pays max(S - K, 0) / S bitcoin and its price is quoted in bitcoin. With F the forward for its expiry,
the bitcoin price is Black(F, K) / F. Its dollar value is that times the index S.

Two hedges follow, one for each way of keeping score:
  dollars: dV_usd/dS = N(d1), so hold -N(d1) bitcoin of exposure.
  bitcoin: S dV_btc/dS = N(d1) - V_btc, the premium-adjusted delta. The premium itself is bitcoin the holder has already spent.
A perpetual future with a notional of n dollars pays n (1/S0 - 1/S1) bitcoin, which is n (S1/S0 - 1) dollars at S1.
"""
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


def implied_forward(sign, strike, years, vol, price_btc, near):
    """The forward that makes Black's bitcoin price match, found by Newton's method starting from `near`."""
    f = np.asarray(near, float).copy()
    with np.errstate(all="ignore"):
        for _ in range(12):
            p, delta, _, _, _ = black(sign, f, strike, years, vol)
            slope = (delta - p / f) / f  # the premium-adjusted delta again
            f = np.clip(f - (p / f - price_btc) / slope, 0.7 * near, 1.5 * near)
        p = black(sign, f, strike, years, vol)[0]
    return np.where(np.abs(p / f - price_btc) < 1e-8, f, np.nan)


def svi_variance(p, k):
    a, b, rho, m, sigma = p
    return a + b * (rho * (k - m) + np.hypot(k - m, sigma))


def svi_slope(p, k):
    _, b, rho, m, sigma = p
    return b * (rho + (k - m) / np.hypot(k - m, sigma))


def option_pnl_usd(v0, s0, v1, s1):
    """Dollar gain on one long option bought with v0 bitcoin and worth v1 bitcoin later."""
    return v1 * s1 - v0 * s0


def perp_pnl_btc(btc, s0, s1):
    """Bitcoin gain on an inverse perpetual whose exposure was `btc` bitcoin (notional btc * s0 dollars) when opened."""
    return btc * s0 * (1 / s0 - 1 / s1)
