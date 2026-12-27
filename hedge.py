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
    "regression_90": "Regression, last 90 days",
    "regression_all": "Regression, all past days",
}


def model_deltas(f):
    """Deltas that need no training. `slope` is d vol / d log(strike) of the fitted SVI curve at the contract's strike.

    If the smile is fixed in K/F, vol changes by -slope dF/F. The local-volatility rule says the opposite sign.
    Vega and slope share the forward F, so vega * slope / F is already a change in delta.
    """
    shift = f["vega"] * f["slope"] / (f["strike"] * np.exp(-f["k"]))
    return {"black": f["delta"], "svi_moneyness": f["delta"] - shift, "svi_local": f["delta"] + shift, "heston": f["heston_delta"], "heston_mv": f["heston_mv_delta"]}


def features(delta, vega, spot, years):
    """Hull and White (2017): the extra delta is vega / (S sqrt(T)) times a quadratic in Black's delta."""
    base = vega / spot / np.sqrt(years)
    return np.stack([base, base * delta, base * delta**2], 1)


class Regression:
    """Minimum-variance delta fitted only on one-day outcomes already finished at the time of use."""

    def __init__(self, f, window_days, least=200):
        r = (f["s1"] / f["s0"] - 1)[:, None]
        self.x = features(f["delta"], f["vega"], f["s0"], f["years"]) * r
        self.y = (f["v1"] - f["v0"]) / f["s0"] - f["delta"] * r[:, 0]
        self.done, self.sign, self.window, self.least, self.memo = f["exit_at"], f["sign"], window_days, least, {}

    def coefficients(self, at, sign):
        key = (int(at), sign)
        if key not in self.memo:
            use = (self.done < at) & (self.sign == sign)
            if self.window:
                use &= self.done >= at - self.window * DAY
            self.memo[key] = np.linalg.lstsq(self.x[use], self.y[use], rcond=None)[0] if use.sum() >= self.least else None
        return self.memo[key]

    def deltas(self, f):
        x, out = features(f["delta"], f["vega"], f["spot"], f["years"]), np.full(len(f["delta"]), np.nan)
        for at in np.unique(f["at"]):
            for sign in (-1.0, 1.0):
                rows = (f["at"] == at) & (f["sign"] == sign)
                c = self.coefficients(at, sign) if rows.any() else None
                if c is not None:
                    out[rows] = f["delta"][rows] + x[rows] @ c
        return out


def day_means(values, days):
    """Average within each day first, so a busy day counts once."""
    names, where = np.unique(days, return_inverse=True)
    return names, np.bincount(where, values) / np.bincount(where)


def block_indices(n, block, draws, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, -(-n // block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def gain(baseline, model, block, draws=10_000, seed=20261225):
    """Share of the baseline's mean squared error removed, with a block-bootstrap interval and two-sided p-value.

    Inputs are paired daily means. Blocks of consecutive days are drawn together because neighbouring days are alike.
    """
    pick = block_indices(len(baseline), block, draws, seed)
    b, m = baseline[pick].mean(1), model[pick].mean(1)
    point, sample = 1 - model.mean() / baseline.mean(), 1 - m / b
    centred = np.abs(sample - point)
    return {"gain": float(point), "low": float(np.quantile(sample, 0.025)), "high": float(np.quantile(sample, 0.975)),
            "p": float((1 + (centred >= abs(point)).sum()) / (draws + 1)), "se": float(sample.std()), "days": len(baseline)}


def holm(p):
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - i) * p[j]))
        out[j] = worst
    return [float(x) for x in out]


def tail_mean(pnl, share=0.05):
    """Average of the worst outcomes. Negative numbers are losses."""
    x = np.sort(pnl)
    return float(x[: max(1, int(np.ceil(share * len(x))))].mean())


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
