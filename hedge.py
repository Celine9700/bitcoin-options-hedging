"""Hedge ratios, hedged profit and loss, and the statistics used to compare them.

Every ratio is a dollar delta: the bitcoin exposure that offsets one long option. All of them share the contract's
own volatility, forward and time, so only the model of how volatility moves with price differs.
"""
import numpy as np

HOUR, DAY = 3_600_000, 86_400_000
MODELS = {
    "black": "Black, own volatility",
    "svi_moneyness": "SVI, smile moves with price",
    "svi_local": "SVI, local-volatility rule",
    "heston": "Heston",
    "heston_mv": "Heston, minimum variance",
}


def model_deltas(f):
    """Deltas that need no training. `slope` is d vol / d log(strike) of the fitted SVI curve at the contract's strike.

    If the smile is fixed in K/F, vol changes by -slope dF/F. The local-volatility rule says the opposite sign.
    Vega and slope share the forward F, so vega * slope / F is already a change in delta.
    """
    shift = f["vega"] * f["slope"] / (f["strike"] * np.exp(-f["k"]))
    return {"black": f["delta"], "svi_moneyness": f["delta"] - shift, "svi_local": f["delta"] + shift, "heston": f["heston_delta"], "heston_mv": f["heston_mv_delta"]}


def run_path(path, deltas, step, band, cost, unit="usd"):
    """Hold one long option to settlement against an inverse perpetual. Returns parts of the profit in dollars, or in bitcoin.

    path: arrays index, perp, funding (rate summed from each time to the next) plus scalars settle, settle_perp, premium (dollars),
    strike and sign. deltas: target dollar delta at each time. step: how many eight-hour intervals between looks.
    A trade happens only when the target has moved by more than `band` from what is held.
    """
    n = len(path["index"])
    prices = np.append(path["perp"], path["settle_perp"])
    held = hedge = fees = funding = 0.0
    trades = 0
    for i in range(n):
        p0, p1 = prices[i], prices[i + 1]
        if i % step == 0 and (i == 0 or abs(-deltas[i] - held) > band):
            fees += cost * abs(-deltas[i] - held) * (p0 if unit == "usd" else 1)
            held = -deltas[i]
            trades += 1
        # `held` is bitcoin exposure at p0, so the contract's notional is held * p0 dollars until the next look.
        hedge += held * (p1 - p0) if unit == "usd" else held * p0 * (1 / p0 - 1 / p1)
        funding -= held * path["funding"][i] * (p0 if unit == "usd" else 1)
        held *= p0 / p1  # a fixed dollar notional is less bitcoin after a rise
    fees += cost * abs(held) * (prices[-1] if unit == "usd" else 1)
    payoff = max(path["sign"] * (path["settle"] - path["strike"]), 0.0)
    if unit == "usd":
        option = payoff - path["premium"]
    else:
        option = payoff / path["settle"] - path["premium"] / path["index"][0]
    return {"option": option, "hedge": hedge, "funding": funding, "fees": fees, "net": option + hedge + funding - fees, "trades": trades}
