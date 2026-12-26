"""Download the public Deribit and Binance data into data/. No account is needed.

  python download.py            everything
  python download.py options    only the option trades (one compressed file per UTC day)
  python download.py options 2026-01-01    start at a later day, so a second copy can work on another stretch

A finished day is never fetched twice. Requests are sequential and back off when the server says so.
"""
from datetime import UTC, date, datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parent / "data"
FIRST, LAST = date(2024, 11, 21), date(2026, 11, 30)  # the public history of trades starts on the first date
HOUR, DAY = 3_600_000, 86_400_000
FIELDS = {"timestamp": pl.Int64, "trade_seq": pl.Int64, "instrument_name": pl.String, "price": pl.Float64, "mark_price": pl.Float64,
          "iv": pl.Float64, "index_price": pl.Float64, "amount": pl.Float64, "direction": pl.String}


def ms(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def read(url, tries=7):
    for i in range(tries):
        try:
            return urlopen(Request(url, headers={"User-Agent": "research-client/1.0"}), timeout=60).read()
        except HTTPError as e:
            if e.code == 404 or (e.code < 500 and e.code != 429) or i == tries - 1:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if i == tries - 1:
                raise
        time.sleep(2 ** i)


def api(path, host="www", **query):
    text = "&".join(f"{k}={v}" for k, v in query.items())
    return json.loads(read(f"https://{host}.deribit.com/api/v2/public/{path}?{text}"))["result"]


def option_day(day):
    """All option trades of one UTC day. Pages overlap by one millisecond and duplicates are dropped."""
    start, end, rows = ms(day), ms(day) + DAY - 1, {}
    while True:
        page = api("get_last_trades_by_currency_and_time", host="history", currency="BTC", kind="option",
                   start_timestamp=start, end_timestamp=end, count=10000, sorting="asc")
        for t in page["trades"]:
            rows[t["trade_id"]] = tuple(t.get(f) for f in FIELDS)
        if not page["has_more"]:
            break
        after = page["trades"][-1]["timestamp"]
        if after <= start:
            raise RuntimeError(f"No progress on {day}")
        start = after
    columns = list(zip(*rows.values()))
    frame = pl.DataFrame({f: pl.Series(f, c, dtype=t, strict=False) for (f, t), c in zip(FIELDS.items(), columns)})
    return frame.sort("timestamp", "instrument_name", "trade_seq")


def options(day=FIRST):
    folder = DATA / "options"
    folder.mkdir(parents=True, exist_ok=True)
    while day <= LAST:
        path = folder / f"{day}.parquet"
        if not path.exists():
            frame = option_day(day)
            temporary = path.with_suffix(".part")
            frame.write_parquet(temporary, compression="zstd", compression_level=9)
            temporary.replace(path)
            print(day, len(frame), flush=True)
            time.sleep(0.1)
        day += timedelta(days=1)


def series():
    """Hourly perpetual prices and funding, hourly volatility index, daily delivery prices."""
    end = ms(LAST) + DAY
    out = DATA / "perp.parquet"
    if not out.exists():
        parts, t = [], ms(FIRST)
        while t < end:
            r = api("get_tradingview_chart_data", instrument_name="BTC-PERPETUAL", start_timestamp=t,
                    end_timestamp=min(t + 4000 * HOUR, end) - 1, resolution=60)
            parts.append(pl.DataFrame({"timestamp": r["ticks"], "open": np.array(r["open"], float), "close": np.array(r["close"], float)}))
            t += 4000 * HOUR
        pl.concat(parts).unique("timestamp").sort("timestamp").write_parquet(out)
    out = DATA / "funding.parquet"
    if not out.exists():
        parts, t = [], ms(FIRST)
        while t < end:
            r = api("get_funding_rate_history", instrument_name="BTC-PERPETUAL", start_timestamp=t, end_timestamp=min(t + 700 * HOUR, end))
            parts.append(pl.DataFrame([{"timestamp": x["timestamp"], "index": float(x["index_price"]), "funding": float(x["interest_1h"])} for x in r]))
            t += 700 * HOUR
            time.sleep(0.1)
        pl.concat(parts).unique("timestamp").sort("timestamp").write_parquet(out)
    out = DATA / "dvol.parquet"
    if not out.exists():
        parts, t = [], ms(date(2021, 4, 1))
        while t < end:
            r = api("get_volatility_index_data", currency="BTC", start_timestamp=t, end_timestamp=min(t + 900 * HOUR, end) - 1, resolution=3600)
            parts.append(pl.DataFrame({"timestamp": [x[0] for x in r["data"]], "dvol_close": [float(x[4]) for x in r["data"]]}))
            t += 900 * HOUR
            time.sleep(0.1)
        pl.concat(parts).unique("timestamp").sort("timestamp").write_parquet(out)
    out = DATA / "delivery.parquet"
    if not out.exists():
        rows, offset = [], 0
        while True:
            r = api("get_delivery_prices", index_name="btc_usd", offset=offset, count=1000)["data"]
            rows += [(x["date"], float(x["delivery_price"])) for x in r]
            offset += len(r)
            if not r or rows[-1][0] < str(FIRST):
                break
        pl.DataFrame(rows, schema=["date", "price"], orient="row").filter(pl.col("date") <= str(LAST)).unique("date").sort("date").write_parquet(out)


def klines():
    """Five-minute BTCUSDT closes from Binance, used only for realised variance. Every zip is checked against its published digest."""
    out = DATA / "btcusdt_5m.parquet"
    if out.exists():
        return
    parts = []
    for year in range(2021, 2027):
        for month in range(1, 13):
            if (year, month) > (2026, 11):
                break
            url = f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-{year}-{month:02}.zip"
            raw = read(url)
            if hashlib.sha256(raw).hexdigest() != read(url + ".CHECKSUM").decode().split()[0]:
                raise RuntimeError(f"Digest does not match: {url}")
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                text = z.read(z.namelist()[0])
            header = text[:1].isalpha()
            f = pl.read_csv(io.BytesIO(text), has_header=header, new_columns=None)
            f = f.select(pl.nth(0).cast(pl.Int64).alias("timestamp"), pl.nth(4).cast(pl.Float64).alias("close"))
            # Opening times switch from milliseconds to microseconds in 2025.
            parts.append(f.with_columns(pl.when(pl.col("timestamp") > 10**14).then(pl.col("timestamp") // 1000).otherwise(pl.col("timestamp")).alias("timestamp")))
    pl.concat(parts).unique("timestamp").sort("timestamp").write_parquet(out)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if len(sys.argv) == 3:
        options(date.fromisoformat(sys.argv[2]))
    else:
        for name in sys.argv[1:] or ["series", "klines", "options"]:
            globals()[name]()
