"""Score every hedge on one period.

  python evaluate.py development
  python evaluate.py test        needs the committed protocol, and refuses to overwrite an earlier test report

Writes reports/<period>.json.
"""
import json
import sys

import numpy as np
import polars as pl

import panel
from hedge import DAY, HOUR, MODELS, Regression, day_means, gain, holm, model_deltas, run_path, tail_mean
from panel import DATA, HERE, P, committed

S = P["statistics"]
COST = (P["costs"]["perp_fee_bp"] + P["costs"]["perp_half_spread_bp"]) / 1e4
MOVING = [m for m in MODELS if m != "black"]
DAYS = ["2 to 10 days", "10 to 35 days", "35 to 100 days", "100 to 370 days"]
SIDES = ["far below", "below", "at the money", "above", "far above"]


def columns(frame, names):
    return {n: frame[n].to_numpy().astype(float) if frame[n].dtype != pl.String else frame[n].to_numpy() for n in names}


NEED = ["at", "exit_at", "sign", "strike", "k", "vol", "years", "delta", "gamma", "vega", "theta", "slope", "heston_delta", "heston_mv_delta",
        "s0", "v0", "s1", "v1", "vol1", "entry_at", "days_bucket", "z_bucket", "expiry", "half_spread"]


def one_day_frame(period):
    """The scored rows, plus all rows for the regressions, which may use finished outcomes from before the period."""
    all_rows = pl.concat([pl.read_parquet(DATA / f"{p}_oneday.parquet") for p in (["development"] if period == "development" else ["development", "test"])], how="diagonal_relaxed")
    done = all_rows.filter(pl.col("exit_at").is_not_null() & pl.col("slope").is_not_null())
    train = columns(done, NEED)
    regressions = {"regression_90": Regression(train, 90), "regression_all": Regression(train, None)}
    first, last = panel.ms(P["periods"][period]["score_from"]), panel.ms(P["periods"][period]["last_day"]) + DAY
    return all_rows.filter((pl.col("at") >= first) & (pl.col("at") < last)), regressions


def deltas_for(c, spot, regressions):
    return model_deltas(c) | {n: r.deltas(c | {"spot": spot}) for n, r in regressions.items()}


def compare(errors, days, names=MOVING):
    base = day_means(errors["black"] ** 2, days)[1]
    return {m: gain(base, day_means(errors[m] ** 2, days)[1], S["block_days"], S["draws"], S["seed"]) for m in names}


def one_day(period):
    rows, regressions = one_day_frame(period)
    seen = rows.filter(pl.col("exit_at").is_not_null() & pl.col("slope").is_not_null())
    c = columns(seen, NEED)
    days, spot = seen["day"].to_numpy(), c["s0"]
    d = deltas_for(c, spot, regressions)
    whole = np.isfinite(np.stack(list(d.values()))).all(0)
    c, d, days, spot = {n: v[whole] for n, v in c.items()}, {n: v[whole] for n, v in d.items()}, days[whole], spot[whole]
    d["unhedged"] = np.zeros(len(spot))
    move, change = c["s1"] / spot - 1, (c["v1"] - c["v0"]) / spot
    bp = {n: 1e4 * (change - x * move) for n, x in d.items()}
    out = {"contracts": len(spot), "days": len(np.unique(days)), "first": days.min(), "last": days.max(),
           "rows_lost_to_a_missing_model": int((~whole).sum())}
    out["rms_bp"] = {n: float(np.sqrt(day_means(e**2, days)[1].mean())) for n, e in bp.items()}
    out["mean_absolute_bp"] = {n: float(day_means(np.abs(e), days)[1].mean()) for n, e in bp.items()}
    out["mean_delta_change"] = {n: float((d[n] - d["black"]).mean()) for n in MOVING}
    out["gain_over_black"] = compare(bp, days)
    base = day_means(np.abs(bp["black"]), days)[1]
    out["absolute_error_gain"] = {m: gain(base, day_means(np.abs(bp[m]), days)[1], S["block_days"], S["draws"], S["seed"]) for m in MOVING}
    net = {n: e - 1e4 * 2 * COST * np.abs(d[n]) for n, e in bp.items()}
    out["net_bp"] = {n: {"mean": float(e.mean()), "sd": float(e.std()), "worst_5pct_buyer": tail_mean(e),
                         "worst_5pct_seller": tail_mean(-bp[n] - 1e4 * 2 * COST * np.abs(d[n])),
                         "hedge_cost": float((bp[n] - e).mean())} for n, e in net.items()}
    out["cells"] = []
    for i in range(len(DAYS)):
        for j in range(len(SIDES)):
            u = (c["days_bucket"] == i) & (c["z_bucket"] == j)
            if u.sum() < 30:
                continue
            g = compare({n: bp[n][u] for n in ["black", *MOVING]}, days[u])
            out["cells"].append({"days": DAYS[i], "strike": SIDES[j], "contracts": int(u.sum()), "black_rms_bp": float(np.sqrt((bp["black"][u] ** 2).mean())), "gain": g})
    for key, names in (("days_bucket", DAYS), ("z_bucket", SIDES)):
        out[f"by_{key}"] = [{"bucket": n, "contracts": int((c[key] == i).sum()),
                             "gain": compare({m: bp[m][c[key] == i] for m in ["black", *MOVING]}, days[c[key] == i])} for i, n in enumerate(names)]
    out["attribution"] = attribute(c, bp["black"])
    out["vega_hedge"] = vega_hedge(c, days, period)
    out["selection"] = selection(rows, regressions)
    return out


def attribute(c, error):
    """Split Black's hedged change into gamma, vega and theta, using the volatility the exchange marked at exit."""
    known = np.isfinite(c["vol1"])  # a mark at intrinsic value has no volatility, so it can't be split
    c, error = {n: v[known] for n, v in c.items()}, error[known]
    f0 = c["strike"] * np.exp(-c["k"])
    move = f0 * (c["s1"] / c["s0"] - 1)
    unit = 1e4 / f0
    parts = {"gamma": 0.5 * c["gamma"] * move**2 * unit, "vega": c["vega"] * (c["vol1"] - c["vol"]) * unit,
             "theta": c["theta"] * (c["exit_at"] - c["entry_at"]) / panel.YEAR_MS * unit}
    parts["left over"] = error - sum(parts.values())
    var = error.var()
    return {n: {"mean_bp": float(x.mean()), "sd_bp": float(x.std()), "share_of_variance": float(np.cov(x, error, bias=True)[0, 1] / var)} for n, x in parts.items()}


def vega_hedge(c, days, period):
    """Offset vega with the most central option of the same expiry, then offset the delta that remains."""
    keys = np.array([f"{d}|{e:.0f}" for d, e in zip(days, c["expiry"])])
    z = np.abs(c["k"] / (c["vol"] * np.sqrt(c["years"])))
    spread = P["costs"].get("option_half_spread_bp") or {n: float(np.median(1e4 * c["half_spread"][c["days_bucket"] == i] / c["s0"][c["days_bucket"] == i])) for i, n in enumerate(DAYS)}
    plain, hedged, paid, when = [], [], [], []
    for key in np.unique(keys):
        i = np.flatnonzero(keys == key)
        h = i[np.argmin(z[i])]
        if z[h] > 0.5:
            continue
        for j in i:
            if j == h:
                continue
            n = -c["vega"][j] / c["vega"][h]
            s, move = c["s0"][j], c["s1"][j] / c["s0"][j] - 1
            own = (c["v1"][j] - c["v0"][j]) / s
            other = (c["v1"][h] - c["v0"][h]) / c["s0"][h] - c["delta"][h] * (c["s1"][h] / c["s0"][h] - 1)
            plain.append(1e4 * (own - c["delta"][j] * move))
            hedged.append(plain[-1] + 1e4 * n * other)
            premium = c["v0"][h] / c["s0"][h]
            fee = min(P["costs"]["option_fee_bp"], 1250 * premium)
            paid.append(2 * abs(n) * (fee + spread[DAYS[int(c["days_bucket"][h])]] + 1e4 * COST * abs(c["delta"][h])))
            when.append(days[j])
    plain, hedged, paid, when = map(np.array, (plain, hedged, paid, when))
    g = gain(day_means(plain**2, when)[1], day_means(hedged**2, when)[1], S["block_days"], S["draws"], S["seed"])
    after = gain(day_means(plain**2, when)[1], day_means((hedged - paid) ** 2, when)[1], S["block_days"], S["draws"], S["seed"])
    return {"contracts": len(plain), "option_half_spread_bp": spread, "rms_delta_only_bp": float(np.sqrt((plain**2).mean())), "rms_delta_and_vega_bp": float(np.sqrt((hedged**2).mean())),
            "mean_extra_cost_bp": float(paid.mean()), "gain": g, "gain_after_costs": after}


def selection(rows, regressions):
    """How much does it matter that some contracts never trade again? Marks rebuilt at 16:00 exist for nearly all of them."""
    ok = rows.filter(pl.col("r_v1").is_not_null() & pl.col("r_slope").is_not_null())
    c = columns(ok, ["at", "sign", "strike", *(f"r_{n}" for n in ("k", "vol", "years", "delta", "gamma", "vega", "theta", "slope", "heston_delta", "heston_mv_delta", "s0", "s1", "v0", "v1"))])
    c = {n.removeprefix("r_"): v for n, v in c.items()}
    d = deltas_for(c, c["s0"], regressions)
    fine = np.isfinite(np.stack(list(d.values()))).all(0)
    days, again = ok["day"].to_numpy()[fine], ok["exit_at"].is_not_null().to_numpy()[fine]
    e = {n: (1e4 * ((c["v1"] - c["v0"]) / c["s0"] - x * (c["s1"] / c["s0"] - 1)))[fine] for n, x in d.items()}
    both = rows.filter(pl.col("r_v1").is_not_null() & pl.col("r_model_v1").is_not_null() & pl.col("exit_at").is_not_null())
    gap = 1e4 * (both["r_v1"] - both["r_model_v1"]) / both["r_s1"]
    rate = lambda f: {"eligible": len(f), "entered": int(f["entry_at"].is_not_null().sum()), "traded_again": int(f["exit_at"].is_not_null().sum())}
    return {**rate(rows), "by_expiry": {n: rate(rows.filter(pl.col("days_bucket") == i)) for i, n in enumerate(DAYS)},
            "by_strike": {n: rate(rows.filter(pl.col("z_bucket") == i)) for i, n in enumerate(SIDES)},
            "rebuilt": {"contracts": int(fine.sum()), "gain_all": compare(e, days), "gain_traded_again": compare({n: x[again] for n, x in e.items()}, days[again]),
                        "gain_not_traded_again": compare({n: x[~again] for n, x in e.items()}, days[~again]),
                        "black_rms_bp": {"traded_again": float(np.sqrt((e["black"][again] ** 2).mean())), "not": float(np.sqrt((e["black"][~again] ** 2).mean()))},
                        "surface_mark_minus_own_mark_bp": {"median": float(gap.median()), "sd": float(gap.std())}}}


def paths(period, regressions):
    f = pl.read_parquet(DATA / f"{period}_expiry.parquet").with_columns(pl.col("slope").fill_null(0.0)).sort("trade", "at")
    f = f.filter(pl.col("day") >= P["periods"][period]["score_from"])
    fund = pl.read_parquet(DATA / "funding.parquet")
    stamp, total = fund["timestamp"].to_numpy(), np.append(0.0, np.cumsum(fund["funding"].to_numpy()))
    upto = lambda t: total[np.searchsorted(stamp, t + 60_000, side="right")]  # each rate covers the hour that ends at its stamp
    c = columns(f, ["at", "sign", "strike", "k", "vol", "years", "delta", "vega", "slope", "heston_delta", "heston_mv_delta", "index", "perp", "settle", "settle_perp", "premium", "tenor", "ratio"])
    d = deltas_for(c, c["index"], regressions) | {"unhedged": np.zeros(len(f))}
    funding = upto(c["at"] + 8 * HOUR) - upto(c["at"])
    out = []
    trade = f["trade"].to_numpy()
    edges = np.flatnonzero(np.diff(trade, prepend=-1, append=-1))
    for a, b in zip(edges[:-1], edges[1:]):
        one = {n: c[n][a:b] for n in ("index", "perp")} | {"funding": funding[a:b]} | {n: c[n][a] for n in ("settle", "settle_perp", "premium", "sign", "strike")}
        v_btc = option_value_btc(c, a, b)
        out.append({"path": one, "deltas": {n: x[a:b] for n, x in d.items()}, "value_btc": v_btc, "day": f["day"][int(a)], "tenor": int(c["tenor"][a]),
                    "z": f["z_target"][int(a)], "fresh": float(f["fresh"][int(a):int(b)].mean())})
    whole = [x for x in out if all(np.isfinite(v).all() for v in x["deltas"].values())]
    return whole, len(out) - len(whole)


def option_value_btc(c, a, b):
    f = c["strike"][a:b] * np.exp(-c["k"][a:b])
    return panel.black(c["sign"][a:b], f, c["strike"][a:b], c["years"][a:b], c["vol"][a:b])[0] / f


def to_expiry(period):
    _, regressions = one_day_frame(period)
    trades, dropped = paths(period, regressions)
    out = {"trades": len(trades), "dropped_for_a_missing_model": dropped, "first": min(t["day"] for t in trades), "last": max(t["day"] for t in trades),
           "share_of_times_with_a_fresh_own_trade": float(np.mean([t["fresh"] for t in trades])), "bands": {}, "results": {}}
    tenor, days = np.array([t["tenor"] for t in trades]), np.array([t["day"] for t in trades])

    def score(model, step, band, unit="usd", adjust=False):
        parts = []
        for t in trades:
            x = t["deltas"][model] - (t["value_btc"] if adjust else 0)
            r = run_path(t["path"], x, step, band, COST, unit)
            scale = 1e4 / t["path"]["index"][0] if unit == "usd" else 1e4
            parts.append([r["net"] * scale, r["fees"] * scale, r["funding"] * scale, r["trades"]])
        return np.array(parts)

    for name, step in (("daily", 3), ("eight_hours", 1)):
        out["bands"][name] = {}
        for band in P["to_expiry"]["bands"]:
            r = score("black", step, band)
            out["bands"][name][str(band)] = {"net_sd_bp": float(r[:, 0].std()), "cost_bp": float(r[:, 1].mean()), "trades": float(r[:, 3].mean()),
                                             "sd_plus_cost": float(r[:, 0].std() + r[:, 1].mean())}
    band = P["selected"].get("band")
    if band is None:
        band = min(P["to_expiry"]["bands"], key=lambda b: out["bands"]["eight_hours"][str(b)]["sd_plus_cost"])
    out["band_used"] = band
    for name, step in (("daily", 3), ("eight_hours", 1)):
        nets = {m: score(m, step, band) for m in [*MODELS, "unhedged"]}
        out["results"][name] = {}
        for i, label in enumerate(("one week", "one month")):
            u = tenor == i
            table = {}
            for m, r in nets.items():
                x = r[u, 0]
                table[m] = {"mean_bp": float(x.mean()), "sd_bp": float(x.std()), "rms_bp": float(np.sqrt((x**2).mean())), "worst_5pct_buyer": tail_mean(x),
                            "worst_5pct_seller": tail_mean(-(x + 2 * r[u, 1])), "cost_bp": float(r[u, 1].mean()), "funding_bp": float(r[u, 2].mean()), "rebalances": float(r[u, 3].mean())}
            block = S["expiry_block_days"][i]
            base = day_means((nets["black"][u, 0] - nets["black"][u, 0].mean()) ** 2, days[u])[1]
            for m in MOVING:
                x = nets[m][u, 0]
                table[m]["variance_gain"] = gain(base, day_means((x - x.mean()) ** 2, days[u])[1], block, S["draws"], S["seed"])
            out["results"][name][label] = {"trades": int(u.sum()), "days": len(np.unique(days[u])), "models": table}
    # The same black hedge scored in bitcoin, with and without subtracting the premium.
    btc = {n: score("black", 3, band, "btc", adjust)[:, 0] for n, adjust in (("premium_adjusted", True), ("dollar_delta", False))}
    out["bitcoin_score_sd_bp"] = {n: {label: float(x[tenor == i].std()) for i, label in enumerate(("one week", "one month"))} for n, x in btc.items()}
    return out


def power(daily_days, result):
    n = P["periods"]["test"]["expected_days"]
    return {m: {"smallest_gain_found_80pct": float(2.8 * r["se"] * np.sqrt(daily_days / n))} for m, r in result.items()}


def main(period):
    target = HERE / "reports" / f"{period}.json"
    if period == "test":
        if not committed():
            raise SystemExit("Commit protocol.json first")
        if target.exists():
            raise SystemExit("The test period was already scored. Keep that report.")
    out = {"period": period, "one_day": one_day(period), "to_expiry": to_expiry(period)}
    s = pl.read_parquet(DATA / f"{period}_surfaces.parquet")
    svi, heston = s.filter(pl.col("model") == "svi"), s.filter(pl.col("model") == "heston")
    ok = lambda f: float((f["ok"].cast(pl.String).is_in(["1", "true"])).mean())
    out["surfaces"] = {"svi_curves": len(svi), "svi_free_of_arbitrage": ok(svi), "svi_median_error_vol": float(svi["rmse_vol"].median()), "heston_fits": len(heston),
                       "heston_inside_bounds": ok(heston), "heston_median_error_vol": float(heston["rmse_vol"].median()),
                       "heston_median": dict(zip(("v0", "kappa", "theta", "xi", "rho"), (float(heston[f"p{i}"].median()) for i in range(1, 6))))}
    gains = out["one_day"]["gain_over_black"]
    if period == "development":
        out["best_model"] = max(MOVING, key=lambda m: gains[m]["gain"])
        out["power"] = power(out["one_day"]["days"], gains)
    else:
        best = P["selected"]["model"]
        out["primary"] = {"model": best, **gains[best], "useful": gains[best]["low"] > 0 and gains[best]["gain"] >= P["primary"]["useful_gain"]}
        others = [m for m in MOVING if m != best]
        family = {f"one day, {m}": gains[m]["p"] for m in others}
        family |= {f"to expiry, daily, {label}, {best}": r["models"][best]["variance_gain"]["p"] for label, r in out["to_expiry"]["results"]["daily"].items()}
        family |= {"one day, vega hedge after costs": out["one_day"]["vega_hedge"]["gain_after_costs"]["p"]}
        out["holm_secondary"] = {n: {"p": p, "adjusted": q} for (n, p), q in zip(family.items(), holm(list(family.values())))}
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    r = main(sys.argv[1])
    print(json.dumps({k: r["one_day"][k] for k in ("contracts", "days", "rms_bp", "gain_over_black", "net_bp", "attribution")}, indent=1))
