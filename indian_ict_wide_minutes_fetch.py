"""Fetch a checkpointed NSE minute-bar sample using the existing Upstox token."""

import argparse
import calendar
import csv
from datetime import date
import gzip
import json
import os
from pathlib import Path
import time
from urllib.parse import quote

import requests
from dotenv import dotenv_values


BASKET = ("NIFTYBEES", "RELIANCE", "SBIN", "TCS", "SUNPHARMA", "BHARTIARTL",
          "ITC", "HDFCBANK", "CROMPTON", "DEEPAKNTR")
FIELDS = ("timestamp", "open", "high", "low", "close", "volume", "open_interest")
API = "https://api.upstox.com/v3/historical-candle"


def months(first, last):
    start = first
    while start <= last:
        end = min(last, start.replace(day=calendar.monthrange(start.year, start.month)[1]))
        yield start, end
        if end == last:
            return
        start = date(end.year + (end.month == 12), end.month % 12 + 1, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=date.fromisoformat, default=date(2022, 10, 1))
    ap.add_argument("--last", type=date.fromisoformat, default=date(2026, 12, 17))
    ap.add_argument("--symbols", default=",".join(BASKET))
    args = ap.parse_args()
    token = os.environ.get("UPSTOX_ACCESS_TOKEN") or dotenv_values(".env").get("UPSTOX_ACCESS_TOKEN")
    if not token:
        raise SystemExit("The workspace has no current Upstox token.")
    with Path("indian_data/instruments_filtered.csv").open(encoding="utf-8-sig", newline="") as source:
        keys = {row["trading_symbol"]: row["instrument_key"] for row in csv.DictReader(source)
                if row["exchange"] == "NSE" and row["instrument_key"].startswith("NSE_EQ|")}
    symbols = tuple(dict.fromkeys(s.strip().upper() for s in args.symbols.split(",") if s.strip()))
    missing = set(symbols) - keys.keys()
    if missing:
        raise SystemExit(f"Unknown NSE symbols {', '.join(sorted(missing))}")
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {s: 0 for s in symbols}
    skips = failures = requests_made = 0
    parts = tuple(months(args.first, args.last))
    expected = len(symbols) * len(parts)
    status = "completed"
    with requests.Session() as session:
        session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})
        # Date first gives the basket overlapping history even if the token expires mid-run.
        for start, end in parts:
            for symbol in symbols:
                folder = args.out / symbol
                folder.mkdir(exist_ok=True)
                target = folder / f"{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv.gz"
                if target.exists():
                    skips += 1
                    continue
                url = f"{API}/{quote(keys[symbol], safe='')}/minutes/1/{end.isoformat()}/{start.isoformat()}"
                for pause in (0.6, 2.0, 8.0):
                    time.sleep(pause)
                    requests_made += 1
                    try:
                        response = session.get(url, timeout=(8, 45))
                        if response.status_code in (401, 403):
                            status = "authentication_required"
                            break
                        response.raise_for_status()
                        candles = response.json()["data"]["candles"]
                        times = [row[0] for row in candles]
                        if len(times) != len(set(times)) or any(
                            len(row) != len(FIELDS) or not (start.isoformat() <= row[0][:10] <= end.isoformat())
                            for row in candles
                        ):
                            raise ValueError("Unexpected candle shape, date or duplicate timestamp")
                    except (requests.RequestException, KeyError, TypeError, ValueError):
                        continue
                    temp = target.with_suffix(".tmp")
                    with gzip.open(temp, "wt", encoding="utf-8", newline="") as output:
                        writer = csv.writer(output)
                        writer.writerow(FIELDS)
                        writer.writerows(sorted(candles, key=lambda row: row[0]))
                    os.replace(temp, target)
                    counts[symbol] += len(candles)
                    break
                else:
                    failures += 1
                    print(f"Download gap {symbol} {start} through {end}", flush=True)
                if status == "authentication_required":
                    break
            done = sum(len(list((args.out / symbol).glob("*.csv.gz"))) for symbol in symbols)
            checkpoint = args.out / "progress.json"
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "status": status if status != "completed" else ("completed" if done == expected else "running"),
                "first": args.first.isoformat(), "last": args.last.isoformat(),
                "symbols": symbols, "through_this_pass": end.isoformat(), "partitions": done,
                "expected_partitions": expected, "new_bars": counts, "resumed_partitions": skips,
                "failed_partitions": failures, "requests": requests_made,
            }, indent=2), encoding="utf-8")
            os.replace(temporary, checkpoint)
            print(f"{end}: {done}/{expected} partitions, {sum(counts.values()):,} new bars", flush=True)
            if status == "authentication_required":
                return 2
    if failures:
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
        data["status"] = "completed_with_gaps"
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temporary, checkpoint)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
