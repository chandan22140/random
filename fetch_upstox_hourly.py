"""
Fetch 1-hour historical OHLCV data for all Indian equity stocks from Upstox API v3.

Features:
- Downloads and caches the Upstox NSE (and optional BSE) instrument master.
- Filters equity stocks (default: NSE_EQ with instrument_type='EQ', ~2,814 stocks).
- Fetches 1-hour candles via Upstox Historical Candle Data V3 in safe 89-day chunks.
- Respects Upstox rate limits (sliding window <= 450/min and <= 1,900/30min) + 429 backoff.
- Saves one CSV per stock in indian_data/hourly_1h/<SYMBOL>.csv using
  Date,Open,High,Low,Close,Volume,OpenInterest (sorted ascending, compatible with scanner.py).
- Resumable via indian_data/fetch_state.json; stops cleanly and notifies Telegram on 401 expiry.

Usage:
    python fetch_upstox_hourly.py                    # Fetch all NSE EQ stocks from 2022-01-01
    python fetch_upstox_hourly.py --limit 10         # Test on first 10 stocks
    python fetch_upstox_hourly.py --symbols RELIANCE,TCS
    python fetch_upstox_hourly.py --from-date 2024-01-01
    python fetch_upstox_hourly.py --update           # Append only new candles to existing CSVs
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import time
import urllib.parse
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

import upstox_auth as ua

IST = timezone(timedelta(hours=5, minutes=30))
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "indian_data"
DEFAULT_OUT_DIR = DATA_DIR / "hourly_1h"
STATE_PATH = DATA_DIR / "fetch_state.json"

NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
BSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz"
CANDLE_V3_URL = "https://api.upstox.com/v3/historical-candle"

MIN_HOURLY_DATE = date(2022, 1, 1)
CHUNK_DAYS = 89  # Upstox V3 hours/1 allows up to 1 quarter (~90 days) per call.
CSV_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInterest"]


class TokenExpiredError(RuntimeError):
    """Raised when Upstox returns HTTP 401."""


class SlidingRateLimiter:
    """Enforce per-second, per-minute, and per-30-minute Upstox API limits."""

    def __init__(
        self,
        per_sec: int = 40,
        per_min: int = 450,
        per_30min: int = 1900,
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
                    oldest_in_window = next(ts for ts in self.timestamps if ts > cutoff)
                    sleep_for = max(sleep_for, (oldest_in_window + window) - now + 0.05)

            if sleep_for <= 0.0:
                self.timestamps.append(time.monotonic())
                return

            if sleep_for >= 5.0:
                print(
                    f"[rate-limit] Pausing {sleep_for:.1f}s to stay within Upstox 30-min quota...",
                    flush=True,
                )
            time.sleep(sleep_for)


def sanitize_filename(symbol: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", symbol.strip())


def download_or_load_instruments(
    url: str, cache_path: Path, refresh: bool = False
) -> list[dict[str, Any]]:
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"Downloading instrument master from {url} ...", flush=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    raw = gzip.decompress(resp.content).decode("utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(raw, encoding="utf-8")
    return json.loads(raw)


def load_equity_universe(
    allowed_types: set[str],
    include_bse: bool = False,
    refresh: bool = False,
) -> list[dict[str, str]]:
    """Return deduplicated list of Indian equity stocks from Upstox instrument files."""
    nse_data = download_or_load_instruments(
        NSE_INSTRUMENTS_URL, DATA_DIR / "instruments_nse.json", refresh=refresh
    )
    stocks: list[dict[str, str]] = []
    seen_isins: set[str] = set()
    seen_keys: set[str] = set()

    def collect(records: list[dict[str, Any]], segment: str) -> None:
        for item in records:
            if item.get("segment") != segment:
                continue
            if item.get("instrument_type") not in allowed_types:
                continue
            key = item.get("instrument_key", "")
            isin = item.get("isin", "")
            if not key or key in seen_keys:
                continue
            if isin and isin in seen_isins:
                continue
            seen_keys.add(key)
            if isin:
                seen_isins.add(isin)
            stocks.append(
                {
                    "trading_symbol": item.get("trading_symbol", key),
                    "name": item.get("name", ""),
                    "isin": isin,
                    "instrument_key": key,
                    "instrument_type": item.get("instrument_type", ""),
                    "security_type": item.get("security_type", ""),
                    "exchange": item.get("exchange", ""),
                }
            )

    collect(nse_data, "NSE_EQ")
    if include_bse:
        bse_data = download_or_load_instruments(
            BSE_INSTRUMENTS_URL, DATA_DIR / "instruments_bse.json", refresh=refresh
        )
        collect(bse_data, "BSE_EQ")

    stocks.sort(key=lambda x: x["trading_symbol"])
    manifest_path = DATA_DIR / "instruments_filtered.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "trading_symbol",
                "name",
                "isin",
                "instrument_key",
                "instrument_type",
                "security_type",
                "exchange",
            ],
        )
        writer.writeheader()
        writer.writerows(stocks)
    return stocks


def build_date_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Build (chunk_start, chunk_end) pairs newest-first, each <= CHUNK_DAYS apart."""
    chunks: list[tuple[date, date]] = []
    cur_end = end
    while cur_end >= start:
        cur_start = max(start, cur_end - timedelta(days=CHUNK_DAYS))
        chunks.append((cur_start, cur_end))
        cur_end = cur_start - timedelta(days=1)
    return chunks


def fetch_chunk(
    session: requests.Session,
    limiter: SlidingRateLimiter,
    access_token: str,
    instrument_key: str,
    from_date: date,
    to_date: date,
    max_retries: int = 4,
) -> list[list[Any]]:
    encoded_key = urllib.parse.quote(instrument_key, safe="")
    url = (
        f"{CANDLE_V3_URL}/{encoded_key}/hours/1/"
        f"{to_date.isoformat()}/{from_date.isoformat()}"
    )
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}",
    }

    for attempt in range(max_retries):
        limiter.wait()
        try:
            resp = session.get(url, headers=headers, timeout=30)
        except requests.RequestException as exc:
            wait_s = 2 ** (attempt + 1)
            print(f"  [retry] network error ({exc}); sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue

        if resp.status_code == 200:
            payload = resp.json()
            return payload.get("data", {}).get("candles", []) or []

        if resp.status_code == 401:
            raise TokenExpiredError("Upstox access token expired (HTTP 401).")

        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "60") or "60")
            wait_s = max(retry_after, 30 * (attempt + 1))
            print(f"  [429] Rate limited; sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue

        if resp.status_code in (500, 502, 503, 504):
            wait_s = 2 ** (attempt + 1)
            print(f"  [{resp.status_code}] Server error; sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue

        raise RuntimeError(f"HTTP {resp.status_code} for {instrument_key}: {resp.text[:300]}")

    raise RuntimeError(f"Failed after {max_retries} retries for {instrument_key} ({from_date}..{to_date})")


def save_candles_csv(
    csv_path: Path,
    new_candles: list[list[Any]],
    append_existing: bool = False,
) -> int:
    """Merge (optional), sort ascending, deduplicate by Date, and write CSV."""
    if new_candles:
        new_df = pd.DataFrame(new_candles, columns=CSV_COLUMNS)
    else:
        new_df = pd.DataFrame(columns=CSV_COLUMNS)

    if append_existing and csv_path.exists():
        old_df = pd.read_csv(csv_path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    if combined.empty:
        return 0

    combined.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    combined["_sort_dt"] = pd.to_datetime(combined["Date"], utc=True, errors="coerce")
    combined.sort_values("_sort_dt", inplace=True)
    combined.drop(columns=["_sort_dt"], inplace=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(csv_path, index=False)
    return len(combined)


def get_last_saved_date(csv_path: Path) -> date | None:
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path, usecols=["Date"])
    except Exception:
        return None
    if df.empty:
        return None
    dt = pd.to_datetime(df["Date"].iloc[-1], errors="coerce")
    if pd.isna(dt):
        return None
    return dt.date()


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"completed": {}, "failed": {}}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    today_ist = datetime.now(IST).date()
    parser = argparse.ArgumentParser(
        description="Fetch 1-hour historical OHLCV candles for all Upstox Indian stocks."
    )
    parser.add_argument(
        "--from-date",
        default=MIN_HOURLY_DATE.isoformat(),
        help="Start date YYYY-MM-DD (Upstox hourly data starts 2022-01-01).",
    )
    parser.add_argument(
        "--to-date",
        default=today_ist.isoformat(),
        help="End date YYYY-MM-DD (default: today IST).",
    )
    parser.add_argument(
        "--types",
        default="EQ",
        help="Comma-separated instrument_type values to include (default: EQ).",
    )
    parser.add_argument(
        "--include-bse",
        action="store_true",
        help="Also include BSE_EQ stocks not listed on NSE.",
    )
    parser.add_argument(
        "--symbols",
        default="",
        help="Optional comma-separated trading symbols to fetch (e.g. RELIANCE,TCS).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of stocks to process (0 = all).",
    )
    parser.add_argument(
        "--stop-on-empty",
        type=int,
        default=2,
        help="Stop fetching older quarters after N consecutive empty chunks (0 = disable).",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Incremental mode: fetch only candles since the last saved date per CSV.",
    )
    parser.add_argument(
        "--refresh-instruments",
        action="store_true",
        help="Re-download Upstox instrument master JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Directory for per-stock CSV files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ua.load_env()
    access_token = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
    if not ua.verify_token(access_token):
        print(
            "UPSTOX_ACCESS_TOKEN is missing or expired. Run `python upstox_auth.py` first.",
            flush=True,
        )
        return 1

    start_date = max(MIN_HOURLY_DATE, date.fromisoformat(args.from_date))
    end_date = date.fromisoformat(args.to_date)
    if end_date < start_date:
        raise ValueError("--to-date must be >= --from-date")

    allowed_types = {t.strip().upper() for t in args.types.split(",") if t.strip()}
    stocks = load_equity_universe(
        allowed_types=allowed_types,
        include_bse=args.include_bse,
        refresh=args.refresh_instruments,
    )

    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        stocks = [s for s in stocks if s["trading_symbol"].upper() in wanted]

    if args.limit > 0:
        stocks = stocks[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = load_state()

    if not args.update:
        pending = [
            s
            for s in stocks
            if not (
                s["instrument_key"] in state["completed"]
                and state["completed"][s["instrument_key"]].get("from_date") == start_date.isoformat()
                and state["completed"][s["instrument_key"]].get("to_date") == end_date.isoformat()
                and (out_dir / f"{sanitize_filename(s['trading_symbol'])}.csv").exists()
            )
        ]
    else:
        pending = stocks

    print(
        f"Universe: {len(stocks)} stocks | Pending: {len(pending)} | "
        f"Range: {start_date} -> {end_date} | Output: {out_dir}",
        flush=True,
    )
    if not pending:
        print("Nothing to fetch — all requested stocks are already up to date.", flush=True)
        return 0

    limiter = SlidingRateLimiter()
    session = requests.Session()
    t0 = time.monotonic()

    try:
        for idx, stock in enumerate(pending, start=1):
            symbol = stock["trading_symbol"]
            key = stock["instrument_key"]
            csv_path = out_dir / f"{sanitize_filename(symbol)}.csv"

            eff_start = start_date
            if args.update:
                last_dt = get_last_saved_date(csv_path)
                if last_dt is not None:
                    eff_start = max(start_date, last_dt)
            if eff_start > end_date:
                continue

            chunks = build_date_chunks(eff_start, end_date)
            all_candles: list[list[Any]] = []
            empty_streak = 0

            try:
                for c_start, c_end in chunks:
                    candles = fetch_chunk(
                        session=session,
                        limiter=limiter,
                        access_token=access_token,
                        instrument_key=key,
                        from_date=c_start,
                        to_date=c_end,
                    )
                    if candles:
                        all_candles.extend(candles)
                        empty_streak = 0
                    else:
                        empty_streak += 1
                        if args.stop_on_empty > 0 and empty_streak >= args.stop_on_empty:
                            break

                rows = save_candles_csv(csv_path, all_candles, append_existing=args.update)
                state["completed"][key] = {
                    "symbol": symbol,
                    "from_date": start_date.isoformat(),
                    "to_date": end_date.isoformat(),
                    "rows": rows,
                }
                state["failed"].pop(key, None)

            except TokenExpiredError:
                save_state(state)
                msg = (
                    f"Upstox token expired at stock {idx}/{len(pending)} ({symbol}). "
                    "Re-auth with `python upstox_auth.py` and re-run `python fetch_upstox_hourly.py` to resume."
                )
                print(msg, flush=True)
                ua.send_telegram_message(msg)
                return 2

            except Exception as exc:
                state["failed"][key] = {"symbol": symbol, "error": str(exc)}
                print(f"[{idx}/{len(pending)}] {symbol} FAILED: {exc}", flush=True)

            if idx % 10 == 0 or idx == len(pending):
                save_state(state)
                elapsed = time.monotonic() - t0
                rate = idx / elapsed if elapsed > 0 else 0.0
                eta_min = ((len(pending) - idx) / rate / 60.0) if rate > 0 else 0.0
                print(
                    f"[{idx}/{len(pending)}] {symbol} saved ({len(all_candles)} new candles) | "
                    f"ETA: {eta_min:.1f} min",
                    flush=True,
                )
    except KeyboardInterrupt:
        save_state(state)
        print("\nInterrupted — progress saved to indian_data/fetch_state.json.", flush=True)
        return 130
    finally:
        save_state(state)
        session.close()

    done_msg = (
        f"Upstox hourly download finished: {len(pending)} stocks processed, "
        f"{len(state['failed'])} failures."
    )
    print(done_msg, flush=True)
    ua.send_telegram_message(done_msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
