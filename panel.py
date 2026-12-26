"""Turn raw trades into what a trader could have known, and what happened next.

  python panel.py development
  python panel.py test          refuses to run until protocol.json is committed

Writes data/<period>_{quotes,surfaces,oneday,expiry}.parquet.
"""
from datetime import UTC, date, datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl

from model import YEAR_MS, black, implied, implied_forward, svi_slope, svi_variance

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
HOUR, DAY = 3_600_000, 86_400_000
WINDOW = P["surface"]["window_hours"] * HOUR


def ms(day):
    day = date.fromisoformat(day) if isinstance(day, str) else day
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def parse(frame):
    """Add strike, side, expiry (08:00 UTC) and years to expiry from the instrument name."""
    g = pl.col("instrument_name").str.extract_groups(r"^BTC-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")
    frame = frame.with_columns(g.alias("g")).drop_nulls(["mark_price", "index_price", "iv"])
    if frame["g"].struct.field("1").null_count():
        raise ValueError("An instrument name has an unexpected form")
    return frame.with_columns(
        strike=pl.col("g").struct.field("2").cast(pl.Float64),
        sign=pl.when(pl.col("g").struct.field("3") == "C").then(1.0).otherwise(-1.0),
        expiry=pl.col("g").struct.field("1").str.pad_start(7, "0").str.to_titlecase().str.strptime(pl.Date, "%d%b%y")
        .cast(pl.Datetime("ms")).dt.epoch("ms") + 8 * HOUR,
    ).drop("g").with_columns(years=(pl.col("expiry") - pl.col("timestamp")) / YEAR_MS)


def load(day):
    return parse(pl.read_parquet(DATA / "options" / f"{day}.parquet"))


def snapshot(trades, at):
    """The last trade of every contract in the window ending at `at`, with its forward and volatility.

    A trade carries the exchange's volatility for its own price, so the forward behind it can be solved for.
    The median over the window gives one forward-to-index ratio per expiry.
    """
    w = trades.filter((pl.col("timestamp") > at - WINDOW) & (pl.col("timestamp") <= at) & (pl.col("expiry") > at + 6 * HOUR))
    good = w.filter((pl.col("price") > 0.002) & (pl.col("iv") > 5) & (pl.col("iv") < 400))
    if not len(good):
        return None
    c = {n: good[n].to_numpy() for n in ("sign", "strike", "years", "iv", "price", "index_price")}
    f = implied_forward(c["sign"], c["strike"], c["years"], c["iv"] / 100, c["price"], c["index_price"])
    ratio = (good.with_columns(ratio=pl.Series(f / c["index_price"])).filter(pl.col("ratio").is_finite())
             .group_by("expiry").agg(pl.col("ratio").median()))
    last = (w.sort("timestamp", "trade_seq").group_by("instrument_name", maintain_order=True)
            .agg(pl.len().alias("trades"), pl.col("amount").sum(), pl.col("timestamp", "mark_price", "index_price", "strike", "sign", "expiry", "years").last())
            .join(ratio, on="expiry"))
    forward = last["index_price"] * last["ratio"]
    vol = implied(last["sign"], forward, last["strike"], last["years"], last["mark_price"] * forward)
    return last.with_columns(at=pl.lit(at), k=(last["strike"] / forward).log(), vol=pl.Series(vol)).filter(pl.col("vol").is_finite())


def points(quotes):
    """Rows for the surface fit: one per strike, near or out of the money, fresher trades counting more."""
    q = quotes.with_columns(delta=pl.Series(black(quotes["sign"].to_numpy(), 1.0, np.exp(quotes["k"].to_numpy()), quotes["years"].to_numpy(), quotes["vol"].to_numpy())[1]).abs())
    s = P["surface"]
    q = q.filter((pl.col("delta") >= s["min_abs_delta"]) & (pl.col("delta") <= s["max_abs_delta"]) & (pl.col("k").abs() <= 1.2))
    q = q.sort("at", "expiry", "strike", "timestamp").unique(["at", "expiry", "strike"], keep="last", maintain_order=True)
    return q.select("at", "expiry", ((pl.col("expiry") - pl.col("at")) / YEAR_MS).alias("years"), "k", "vol",
                    (0.5 ** ((pl.col("at") - pl.col("timestamp")) / HOUR / s["half_life_hours"])).alias("weight"))


def engine(mode, text, *args):
    program = next(p for b in ("build", "build-linux") for p in (HERE / b / "engine.exe", HERE / b / "engine") if p.exists())
    done = subprocess.run([program, mode, *map(str, args)], input=text, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return pl.read_csv(io.StringIO(done.stdout), infer_schema_length=None)


def fit_surfaces(quotes, threads=3):
    """Fit in batches. A finished batch is kept under a name made from its input and the program, so a stopped run can resume."""
    rows, folder, parts = points(quotes), DATA / "fits", []
    folder.mkdir(exist_ok=True)
    source = b"".join((HERE / "cpp" / n).read_bytes() for n in ("engine.cpp", "heston.hpp", "svi.hpp", "black76.hpp"))
    times = rows["at"].unique().sort()
    for i in range(0, len(times), 60):
        text = rows.filter(pl.col("at").is_in(times[i:i + 60].to_list())).write_csv(include_header=False, separator=" ")
        path = folder / f"{hashlib.sha256(source + text.encode()).hexdigest()[:24]}.parquet"
        if not path.exists():
            engine("surfaces", text, threads).write_parquet(path)
            print(f"surfaces {min(i + 60, len(times))}/{len(times)}", flush=True)
        parts.append(pl.read_parquet(path))
    return pl.concat(parts, how="vertical_relaxed")


class Surfaces:
    """Look up fitted models by time. Nothing after `at` is ever returned."""

    def __init__(self, frame):
        self.svi, self.heston = {}, {}
        for r in frame.iter_rows(named=True):
            p = tuple(float(r[f"p{i}"]) for i in range(1, 6))
            if r["model"] == "svi":
                self.svi.setdefault(r["time"], []).append((r["years"], p))
            elif np.isfinite(p).all():
                self.heston[r["time"]] = p
        for v in self.svi.values():
            v.sort()

    def heston_at(self, at):
        for back in range(4):  # a failed calibration falls back on the last good one, up to a day old
            if at - back * 8 * HOUR in self.heston:
                return self.heston[at - back * 8 * HOUR]
        return None

    def smile(self, at, years, k):
        """Total variance over time to expiry (vol) and its slope in k, linear in total variance between expiries."""
        curves = self.svi.get(at)
        if not curves:
            return None
        t = np.array([c[0] for c in curves])
        w = np.array([svi_variance(c[1], k) for c in curves])
        s = np.array([svi_slope(c[1], k) for c in curves])
        if years <= t[0]:
            w, s = w[0] * years / t[0], s[0] * years / t[0]
        elif years >= t[-1]:
            w, s = w[-1] * years / t[-1], s[-1] * years / t[-1]
        else:
            w, s = np.interp(years, t, w), np.interp(years, t, s)
        vol = np.sqrt(w / years)
        return vol, s / (2 * vol * years)


def cell(days, z):
    e = P["one_day"]
    i, j = np.searchsorted(e["days_edges"], days, side="right") - 1, np.searchsorted(e["z_edges"], z, side="right") - 1
    inside = 0 <= i < len(e["days_edges"]) - 1 and 0 <= j < len(e["z_edges"]) - 1
    return (int(i), int(j)) if inside else None


def eligible(quotes, at):
    """At most a few contracts per expiry and moneyness bucket, the most traded before `at`."""
    chosen = {}
    rows = quotes.sort(["trades", "amount", "instrument_name"], descending=[True, True, False]).iter_rows(named=True)
    for r in rows:
        years = (r["expiry"] - at) / YEAR_MS
        c = cell(years * 365, r["k"] / (r["vol"] * np.sqrt(years)))
        if c is not None and len(chosen.setdefault(c, [])) < P["one_day"]["per_cell"]:
            chosen[c].append({**r, "days_bucket": c[0], "z_bucket": c[1], "rank": len(chosen[c])})
    return [r for rows in chosen.values() for r in rows]


def greeks_row(r, forward, years, vol, surfaces, at):
    """Inputs every delta needs, from the forward and volatility of one contract at one moment."""
    k = float(np.log(r["strike"] / forward))
    smile = surfaces.smile(at, years, k)
    _, delta, gamma, vega, theta = (float(x) for x in black(r["sign"], forward, r["strike"], years, vol))
    return {"k": k, "vol": vol, "years": years, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta,
            "slope": smile[1] if smile else None, "surface_vol": smile[0] if smile else None}


def heston_deltas(rows):
    """Heston call delta and variance sensitivity from the C++ engine, turned into put deltas by parity where needed."""
    text = "\n".join(" ".join(f"{x:.12g}" for x in (*r["heston"], r["years"], r["k"])) for r in rows)
    out = engine("heston", text)
    rho_xi = np.array([r["heston"][3] * r["heston"][4] for r in rows])
    delta = out["delta"].to_numpy() - np.array([r["sign"] < 0 for r in rows])
    return delta, delta + rho_xi * out["dv"].to_numpy()  # forward is 1, so rho xi dC/dv is already per unit of forward


def attach_heston(rows):
    delta, mv = heston_deltas(rows)
    for r, a, b in zip(rows, delta, mv):
        r["heston_delta"], r["heston_mv_delta"] = float(a), float(b)
        del r["heston"]


def one_day(days, quotes_by_time, surfaces, index, end):
    """Every eligible contract, its first trade after the decision and its trade nearest a day later."""
    rule, rows = P["one_day"], []
    for day in days:
        at = ms(day) + rule["decision_hour_utc"] * HOUR
        quotes, params = quotes_by_time.get(at), surfaces.heston_at(at)
        if quotes is None or params is None or at + DAY + 4 * HOUR > end:
            continue
        chosen = eligible(quotes, at)
        names = {r["instrument_name"] for r in chosen}
        near = pl.concat([load(day), load(day + timedelta(days=1))]).filter(pl.col("instrument_name").is_in(names) & (pl.col("timestamp") > at)).sort("timestamp", "trade_seq")
        trades = {k[0]: v for k, v in near.partition_by("instrument_name", as_dict=True).items()}
        later = quotes_by_time.get(at + DAY)
        later = {r["instrument_name"]: r for r in later.iter_rows(named=True)} if later is not None else {}
        ratios = {r["expiry"]: r["ratio"] for r in later.values()}
        for r in chosen:
            row = {n: r[n] for n in ("instrument_name", "expiry", "strike", "sign", "days_bucket", "z_bucket", "rank", "ratio", "trades")}
            row |= {"day": str(day), "at": at, "entry_at": None, "exit_at": None}
            years = (r["expiry"] - at) / YEAR_MS
            # Reconstructed marks at exactly 16:00 on both days exist whether or not the contract trades again.
            row |= {f"r_{n}": v for n, v in greeks_row(r, index[at] * r["ratio"], years, r["vol"], surfaces, at).items()}
            row |= {"r_s0": index[at], "r_s1": index[at + DAY]}
            row["r_v0"] = float(black(r["sign"], index[at] * r["ratio"], r["strike"], years, r["vol"])[0]) / r["ratio"]
            f1, y1 = index[at + DAY] * ratios.get(r["expiry"], r["ratio"]), years - 1 / 365
            smile = surfaces.smile(at + DAY, y1, float(np.log(r["strike"] / f1)))
            seen = later.get(r["instrument_name"])
            v1 = seen["vol"] if seen else smile[0] if smile else None
            row["r_v1"] = float(black(r["sign"], f1, r["strike"], y1, v1)[0]) * index[at + DAY] / f1 if v1 else None
            row["r_model_v1"] = float(black(r["sign"], f1, r["strike"], y1, smile[0])[0]) * index[at + DAY] / f1 if smile else None
            t = trades.get(r["instrument_name"])
            first = t.head(1).to_dicts() if t is not None else []
            if first and first[0]["timestamp"] <= at + rule["entry_hours"] * HOUR:
                a = first[0]
                forward = a["index_price"] * r["ratio"]
                vol = float(implied(r["sign"], forward, r["strike"], a["years"], a["mark_price"] * forward))
                if np.isfinite(vol):
                    row |= greeks_row(r, forward, a["years"], vol, surfaces, at)
                    row |= {"entry_at": a["timestamp"], "s0": a["index_price"], "v0": a["mark_price"] * a["index_price"],
                            "half_spread": abs(a["price"] - a["mark_price"]) * a["index_price"], "heston": params}
                    target = a["timestamp"] + DAY
                    b = t.with_columns(gap=(pl.col("timestamp") - target).abs()).filter(pl.col("gap") <= rule["exit_tolerance_hours"] * HOUR).sort("gap", maintain_order=True).head(1).to_dicts()
                    if b:
                        b = b[0]
                        f1 = b["index_price"] * ratios.get(r["expiry"], r["ratio"])
                        v = float(implied(r["sign"], f1, r["strike"], b["years"], b["mark_price"] * f1))
                        row |= {"exit_at": b["timestamp"], "s1": b["index_price"], "v1": b["mark_price"] * b["index_price"], "vol1": v}
            row["r_heston"] = params
            rows.append(row)
    entered = [r for r in rows if r["entry_at"]]
    attach_heston(entered)
    shadow = [{"heston": r.pop("r_heston"), "years": r["r_years"], "k": r["r_k"], "sign": r["sign"]} for r in rows]
    attach_heston(shadow)
    for r, s in zip(rows, shadow):
        r["r_heston_delta"], r["r_heston_mv_delta"] = s["heston_delta"], s["heston_mv_delta"]
    return pl.DataFrame(rows, infer_schema_length=None)


def held_to_expiry(days, quotes_by_time, surfaces, index, perp, delivery, last_expiry):
    """Options chosen at 08:00 and followed every eight hours to settlement. No later trade is needed."""
    rule, rows, trade = P["to_expiry"], [], 0
    for day in days:
        at = ms(day) + 8 * HOUR
        for old in [t for t in _names if t < at]:
            del _names[old]
        quotes = quotes_by_time.get(at)
        if quotes is None or surfaces.heston_at(at) is None:
            continue
        quotes = quotes.to_dicts()
        for tenor, (low, high) in enumerate(rule["days_windows"]):
            terms = {q["expiry"] for q in quotes if low <= (q["expiry"] - at) / DAY <= high and q["expiry"] <= last_expiry}
            if not terms:
                continue
            expiry = min(terms, key=lambda e: (abs((e - at) / DAY - rule["days_targets"][tenor]), e))
            years = (expiry - at) / YEAR_MS
            for goal in rule["z_targets"]:
                side = -1.0 if goal < 0 else 1.0
                near = [(abs(q["k"] / (q["vol"] * np.sqrt(years)) - goal), q["instrument_name"], q) for q in quotes if q["expiry"] == expiry and q["sign"] == side]
                near = [x for x in near if x[0] <= rule["z_tolerance"]]
                if not near:
                    continue
                q = min(near, key=lambda x: x[:2])[2]
                path, vol, ratio = [], q["vol"], q["ratio"]
                for t in range(at, expiry, 8 * HOUR):
                    params = surfaces.heston_at(t)
                    now = by_name(quotes_by_time, t)
                    seen = now.get(q["instrument_name"])
                    ratio = now.get(("ratio", expiry), ratio)
                    y, forward = (expiry - t) / YEAR_MS, index[t] * ratio
                    smile = surfaces.smile(t, y, float(np.log(q["strike"] / forward)))
                    # Without a fresh trade the last own volatility is kept.
                    vol = seen["vol"] if seen else vol
                    if params is None:
                        break
                    g = greeks_row(q, forward, y, vol, surfaces, t)
                    path.append({"trade": trade, "day": str(day), "tenor": tenor, "z_target": goal, "instrument_name": q["instrument_name"], "sign": q["sign"],
                                 "strike": q["strike"], "expiry": expiry, "at": t, "index": index[t], "perp": perp[t], "ratio": ratio, "fresh": bool(seen),
                                 "has_smile": smile is not None, "heston": params, **g})
                if len(path) != (expiry - at) // (8 * HOUR):
                    continue
                settle = delivery[str(datetime.fromtimestamp(expiry / 1000, UTC).date())]
                premium = float(black(q["sign"], index[at] * q["ratio"], q["strike"], years, q["vol"])[0]) / q["ratio"]
                for p in path:
                    p |= {"settle": settle, "settle_perp": perp[expiry], "premium": premium}
                rows += path
                trade += 1
    attach_heston(rows)
    return pl.DataFrame(rows, infer_schema_length=None)


_names = {}


def by_name(quotes_by_time, t):
    if t not in _names:
        q = quotes_by_time.get(t)
        _names[t] = {} if q is None else {r["instrument_name"]: r for r in q.iter_rows(named=True)} | {("ratio", r["expiry"]): r["ratio"] for r in q.iter_rows(named=True)}
    return _names[t]


def quotes_for(first, last):
    """Snapshots every eight hours from the day after `first` to the end of `last`."""
    out, day, before = {}, first, None
    while day <= last:
        today = load(day)
        both = today if before is None else pl.concat([before.filter(pl.col("timestamp") > ms(day) - WINDOW), today])
        for hour in (0, 8, 16):
            at = ms(day) + hour * HOUR
            if at - WINDOW >= ms(first) and (q := snapshot(both, at)) is not None:
                out[at] = q
        before, day = today, day + timedelta(days=1)
    return out


def committed():
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()
    return bool(git("log", "--format=%H", "--", "protocol.json")) and not git("status", "--porcelain", "protocol.json")


def main(period):
    if period == "test" and not committed():
        raise SystemExit("Commit protocol.json before building the test period")
    span = P["periods"][period]
    first, last = date.fromisoformat(span["first_day"]), date.fromisoformat(span["last_day"])
    start = first if period == "development" else first - timedelta(days=2)
    quotes = quotes_for(start, last)
    every = pl.concat(quotes.values())
    every.write_parquet(DATA / f"{period}_quotes.parquet")
    print(f"{len(quotes)} snapshots", flush=True)
    fitted = fit_surfaces(every)
    fitted.write_parquet(DATA / f"{period}_surfaces.parquet")
    surfaces = Surfaces(fitted)
    f = pl.read_parquet(DATA / "funding.parquet")
    index = dict(zip((round(t / HOUR) * HOUR for t in f["timestamp"]), f["index"]))
    c = pl.read_parquet(DATA / "perp.parquet")
    perp = dict(zip(c["timestamp"] + HOUR, c["close"]))  # a bar is stamped with its start
    d = pl.read_parquet(DATA / "delivery.parquet")
    end = ms(last) + DAY
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    one_day(days, quotes, surfaces, index, end).write_parquet(DATA / f"{period}_oneday.parquet")
    held_to_expiry(days, quotes, surfaces, index, perp, dict(d.iter_rows()), ms(last) + 8 * HOUR).write_parquet(DATA / f"{period}_expiry.parquet")


if __name__ == "__main__":
    main(sys.argv[1])
