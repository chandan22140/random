"""
Fetch daily (1d) historical OHLCV data for all NSE equity stocks from Upstox API v3.

Uses one API call per stock for 2016-01-01..2021-12-31 (2016 is warm-up for 2017-2021).
Respects Upstox sliding rate limits (<=450/min, <=1900/30min) + 429 backoff.
Resumable via indian_data/daily_fetch_state.json.

Usage:
    python fetch_upstox_daily.py
    python fetch_upstox_daily.py --from-date 2016-01-01 --to-date 2021-12-31
    python fetch_upstox_daily.py --limit 10
    python fetch_upstox_daily.py --symbols RELIANCE,TCS,NIFTYBEES
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.parse
from collections import deque
from datetime import date
from pathlib import Path
from typing import Any

import requests

import upstox_auth as ua

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "indian_data"
INSTRUMENTS_CSV = DATA_DIR / "instruments_filtered.csv"
DEFAULT_OUT_DIR = DATA_DIR / "daily_1d"
STATE_PATH = DATA_DIR / "daily_fetch_state.json"
CANDLE_V3_URL = "https://api.upstox.com/v3/historical-candle"
CSV_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInterest"]


class TokenExpiredError(RuntimeError):
    """Raised when Upstox returns HTTP 401."""


class SlidingRateLimiter:
    def __init__(
        self,
        per_sec: int = 35,
        per_min: int = 440,
        per_30min: int = 1880,
    ) -> None:
        self.limits = ((1.0, per_sec), (60.0, per_min), (1800.0, per_30min))
        self.timestamps: deque[float] = deque()

    def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self.timestamps and now - self.timestamps[0] > 1800.0:
                self.timestamps.popleft()

            sleep_for = 0.0
            for window, cap in self.limits:
                cutoff = now - window
                count = sum(1 for ts in self.timestamps if ts > cutoff)
                if count >= cap:
                    oldest = next(ts for ts in self.timestamps if ts > cutoff)
                    sleep_for = max(sleep_for, (oldest + window) - now + 0.05)

            if sleep_for <= 0.0:
                self.timestamps.append(time.monotonic())
                return

            if sleep_for >= 5.0:
                print(
                    f"[rate-limit] Pausing {sleep_for:.1f}s to stay within Upstox quota...",
                    flush=True,
                )
            time.sleep(sleep_for)


def sanitize_filename(symbol: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", symbol.strip())


def load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"completed": {}, "errors": {}}


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def fetch_daily_candles(
    session: requests.Session,
    limiter: SlidingRateLimiter,
    instrument_key: str,
    from_date: str,
    to_date: str,
    max_retries: int = 5,
) -> list[list[Any]]:
    encoded_key = urllib.parse.quote(instrument_key, safe="")
    url = f"{CANDLE_V3_URL}/{encoded_key}/days/1/{to_date}/{from_date}"

    for attempt in range(1, max_retries + 1):
        limiter.wait()
        try:
            resp = session.get(url, timeout=30)
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise
            time.sleep(min(2**attempt, 20))
            print(f"  retry {attempt}/{max_retries} after network error: {exc}", flush=True)
            continue

        if resp.status_code == 401:
            raise TokenExpiredError("Upstox access token expired (HTTP 401).")

        if resp.status_code == 429:
            wait_s = min(5 * attempt, 30)
            print(f"  HTTP 429 rate-limited; backing off {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue

        if resp.status_code >= 500:
            if attempt == max_retries:
                resp.raise_for_status()
            time.sleep(min(2**attempt, 20))
            continue

        if resp.status_code == 400:
            # Some newly listed/special symbols may return 400 for older ranges
            return []

        resp.raise_for_status()
        payload = resp.json()
        return payload.get("data", {}).get("candles", []) or []

    return []


def write_candles_csv(out_path: Path, candles: list[list[Any]]) -> int:
    # Upstox returns newest-first; deduplicate by date string and sort ascending.
    by_date: dict[str, list[Any]] = {}
    for row in candles:
        if len(row) < 6:
            continue
        ts = str(row[0])
        by_date[ts] = row

    if not by_date:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for ts in sorted(by_date.keys()):
            r = by_date[ts]
            oi = r[6] if len(r) > 6 else 0
            writer.writerow([ts, r[1], r[2], r[3], r[4], r[5], oi])
    tmp.replace(out_path)
    return len(by_date)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch daily 1d NSE data from Upstox V3.")
    parser.add_argument("--from-date", default="2016-01-01")
    parser.add_argument("--to-date", default="2021-12-31")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--state", type=Path, default=STATE_PATH)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--symbols", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # Validate dates
    date.fromisoformat(args.from_date)
    date.fromisoformat(args.to_date)

    env = ua.load_env()
    token = env.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("UPSTOX_ACCESS_TOKEN missing in .env")

    with INSTRUMENTS_CSV.open(encoding="utf-8") as f:
        instruments = list(csv.DictReader(f))

    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        instruments = [r for r in instruments if r["trading_symbol"].upper() in wanted]

    if args.limit > 0:
        instruments = instruments[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(args.state)
    completed: dict[str, Any] = state.setdefault("completed", {})
    errors: dict[str, Any] = state.setdefault("errors", {})
    run_key = f"{args.from_date}:{args.to_date}"

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})
    limiter = SlidingRateLimiter()

    total = len(instruments)
    fetched = 0
    skipped = 0
    empty = 0
    err_count = 0
    t0 = time.monotonic()

    print(
        f"Starting daily fetch for {total} symbols ({args.from_date} -> {args.to_date}) "
        f"into {args.out_dir}",
        flush=True,
    )

    try:
        for idx, row in enumerate(instruments, start=1):
            sym = row["trading_symbol"].strip()
            ik = row["instrument_key"].strip()
            state_id = f"{sym}|{run_key}"

            if not args.force and state_id in completed:
                skipped += 1
                continue

            try:
                candles = fetch_daily_candles(
                    session, limiter, ik, args.from_date, args.to_date
                )
                out_path = args.out_dir / f"{sanitize_filename(sym)}.csv"
                n_rows = write_candles_csv(out_path, candles)
                completed[state_id] = n_rows
                errors.pop(state_id, None)
                if n_rows > 0:
                    fetched += 1
                else:
                    empty += 1
            except TokenExpiredError:
                save_state(args.state, state)
                print("ERROR: Upstox token expired (401). State saved.", flush=True)
                raise
            except Exception as exc:
                err_count += 1
                errors[state_id] = str(exc)
                print(f"[{idx}/{total}] {sym} ERROR: {exc}", flush=True)

            if idx % 100 == 0 or idx == total:
                save_state(args.state, state)
                elapsed = time.monotonic() - t0
                print(
                    f"[{idx}/{total}] fetched={fetched} empty={empty} skipped={skipped} "
                    f"errors={err_count} elapsed={elapsed:.1f}s",
                    flush=True,
                )
    finally:
        save_state(args.state, state)

    elapsed = time.monotonic() - t0
    print(
        f"DONE: total={total} fetched={fetched} empty={empty} skipped={skipped} "
        f"errors={err_count} elapsed={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
