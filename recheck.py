"""Recompute the main numbers a second way, straight from the raw trades.

  python recheck.py test

Uses Brent's method for volatility, the C++ Black formula for delta, and bumped prices from Heston's own two-integral
formula for a sample of the Heston deltas. Shares no pricing code with the Python used for the study.
"""
import json
import sys

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import norm

import panel
from hedge import day_means
from tests.test_model import heston_call_reference


def main(period):
    r = pl.read_parquet(panel.DATA / f"{period}_oneday.parquet").filter(pl.col("exit_at").is_not_null() & pl.col("slope").is_not_null() & (pl.col("day") >= panel.P["periods"][period]["score_from"]))
    error, mv_error, rows = [], [], []
    for (day,), g in r.partition_by("day", as_dict=True, maintain_order=True).items():
        d = panel.date.fromisoformat(day)
        raw = pl.concat([pl.read_parquet(panel.DATA / "options" / f"{d + panel.timedelta(days=i)}.parquet") for i in (0, 1)]).filter(pl.col("instrument_name").is_in(g["instrument_name"].to_list()))
        book = {}
        for name, t, mark, index in raw.sort("timestamp", "trade_seq").select("instrument_name", "timestamp", "mark_price", "index_price").iter_rows():
            book.setdefault((name, t), []).append((mark, index))
        for x in g.iter_rows(named=True):
            (m0, s0), (m1, s1) = book[x["instrument_name"], x["entry_at"]][0], book[x["instrument_name"], x["exit_at"]][0]
            years, k, f = (x["expiry"] - x["entry_at"]) / (365 * 86_400_000), x["strike"], s0 * x["ratio"]
            def price(v):
                d1 = np.log(f / k) / (v * years**0.5) + v * years**0.5 / 2
                call = f * norm.cdf(d1) - k * norm.cdf(d1 - v * years**0.5)
                return (call if x["sign"] > 0 else call - f + k) / f
            vol = brentq(lambda v: price(v) - m0, 1e-3, 20, xtol=1e-12)
            rows.append(f"{'C' if x['sign'] > 0 else 'P'} {f!r} {k!r} {years!r} {vol!r}")
            error.append((m1 * s1 - m0 * s0, s0, s1, x["heston_mv_delta"], day))
    delta = panel.engine("black", "\n".join(rows))["delta"].to_numpy()
    change, s0, s1, mv = (np.array([e[i] for e in error]) for i in range(4))
    days = np.array([e[4] for e in error])
    (names, each_b), (_, each_m) = (day_means((1e4 * (change - d * (s1 - s0)) / s0) ** 2, days) for d in (delta, mv))
    b, m, rest = each_b.mean(), each_m.mean(), np.argsort(-each_b)[5:]
    surfaces, worst = panel.Surfaces(pl.read_parquet(panel.DATA / f"{period}_surfaces.parquet")), 0.0
    for x in r.sample(40, seed=1).iter_rows(named=True):
        p, h = surfaces.heston_at(x["at"]), 1e-3
        moved = lambda e: (1 + e) * heston_call_reference((p[0] + p[3] * p[4] * e, *p[1:]), np.exp(x["k"]) / (1 + e), x["years"])[0]
        worst = max(worst, abs((moved(h) - moved(-h)) / (2 * h) - (x["sign"] < 0) - x["heston_mv_delta"]))
    saved = json.loads((panel.HERE / "reports" / f"{period}.json").read_text(encoding="utf-8"))["one_day"]
    out = {"contracts": len(days), "black_rms_bp": b**0.5, "saved_black_rms_bp": saved["rms_bp"]["black"], "heston_mv_gain": 1 - m / b,
           "saved_heston_mv_gain": saved["gain_over_black"]["heston_mv"]["gain"], "largest_heston_delta_gap_in_40": worst,
           "worst_five_days": sorted(names[np.argsort(-each_b)[:5]].tolist()), "their_share_of_black_squared_error": 1 - each_b[rest].sum() / each_b.sum(),
           "heston_mv_gain_without_them": 1 - each_m[rest].sum() / each_b[rest].sum(), "share_of_days_heston_mv_is_better": float((each_m < each_b).mean())}
    (panel.HERE / "reports" / f"recheck_{period}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
