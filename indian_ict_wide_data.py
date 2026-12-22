"""Full-universe NSE hourly OHLCV data store and panel loader for ICT research.

Designed for memory- and disk-constrained workstations (8 GB RAM / 20 GB disk):
- No pandas or pyarrow dependency; uses stdlib CSV parsing + NumPy arrays only.
- Fast date/clock parsing via fixed-position slicing (first 10 chars + clock).
- Stores compact sharded raw arrays once in ``cache_dir`` with lock + resume:
  each complete symbol-day has exactly 7 regular NSE session bars
  (09:15, 10:15, 11:15, 12:15, 13:15, 14:15, 15:15 IST -> minutes
  555, 615, 675, 735, 795, 855, 915), stored as ``dates[D] int32`` and
  ``ohlcv[D, 7, 5] float32`` inside 64-symbol shards.
- Streams shards one at a time in ``load_panel`` so peak RAM stays close to the
  returned panel itself.

Public API
----------
- ``prepare_raw(data_dir: Path, cache_dir: Path) -> None``
- ``load_panel(data_dir: Path, cache_dir: Path, year: int, tf: str, *, ...) -> dict``
- ``load_coverage_summary(cache_dir: Path) -> dict``
- ``list_available_years(cache_dir: Path, cohort: str = "equity") -> list[int]``

Cohorts & lookahead policy
--------------------------
- ``equity`` (default): NSE ``INE`` stocks with ``security_type`` in
  ``("NORMAL", "IPO", "PCA")`` (excludes ``INF`` ETFs/funds and ``IN9`` other).
- ``etf``: NSE ``INF`` ETFs/funds with at least ``min_etf_sessions`` (default 150)
  observed complete sessions on or before ``year`` end (never mislabeled equity).
- ``other``: ``IN9`` and any other valid non-INE/non-INF instruments.
- ``all``: all valid instruments across cohorts.
- Benchmark ``NIFTYBEES`` is aligned as ``bench_o, bench_h, bench_l, bench_c`` in
  every panel; it stays in the ``etf`` cohort and is not placed in ``equity``.
- ``prior_turnover`` is the median daily typical rupee turnover
  ``((H + L + C) / 3) * V`` strictly over calendar year ``year - 1`` only.
- ``prior_days`` is the count of complete symbol-days strictly in ``year - 1``.
- Symbols are ordered descending by ``prior_turnover``; symbols lacking prior
  history (``prior_days == 0``) are retained and sorted last, gated via ``age``.
- ``age[t, s]`` is the exact count of completed daily sessions for symbol ``s``
  strictly before ``dates[t]`` across all raw history (zero lookahead).
- Weekly (``1w``) bars are calendar-Monday anchored and never cross a calendar
  year boundary; each weekly timestamp is the actual first observed session date
  in that bucket (never a future date beyond the window).
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
SHARD_SIZE = 64
BENCHMARK_SYMBOL = "NIFTYBEES"
DEFAULT_WARMUP_DAYS = 250
DEFAULT_MIN_ETF_SESSIONS = 150
INSTRUMENTS_FILENAME = "instruments_filtered.csv"

# 7 regular NSE hourly session bars (start times in minutes from midnight IST)
# 09:15, 10:15, 11:15, 12:15, 13:15, 14:15, 15:15 (last is 15-min partial candle)
REGULAR_MINUTES: tuple[int, ...] = (555, 615, 675, 735, 795, 855, 915)
REGULAR_MINUTE_TO_SLOT: dict[int, int] = {m: i for i, m in enumerate(REGULAR_MINUTES)}
BARS_PER_DAY = 7
FULL_DAY_MASK = (1 << BARS_PER_DAY) - 1  # 0b1111111 = 127

# 2h session-anchored bars: [09:15-11:15, 11:15-13:15, 13:15-15:15, 15:15-15:30]
TWO_HOUR_MINUTES: tuple[int, ...] = (555, 675, 795, 915)
TWO_HOUR_SLICES: tuple[tuple[int, int], ...] = ((0, 2), (2, 4), (4, 6), (6, 7))

VALID_TIMEFRAMES: tuple[str, ...] = ("1h", "2h", "1d", "1w")
VALID_COHORTS: tuple[str, ...] = ("equity", "etf", "other", "all")
EQUITY_SECURITY_TYPES: frozenset[str] = frozenset({"NORMAL", "IPO", "PCA"})

LOCK_FILENAME = ".prepare_raw.lock"
MANIFEST_FILENAME = "manifest.json"
COVERAGE_FILENAME = "coverage_summary.json"

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_ISIN_TOKEN_RE = re.compile(r"(?<![A-Z0-9])(IN[A-Z0-9]{10})(?![A-Z0-9])")
_TEST_SYMBOL_EXACT: frozenset[str] = frozenset(
    {"TEST", "TESTEQ", "TEST1", "TEST2", "DUMMY", "FAKE", "MOCK", "SAMPLE", "DEMO"}
)
_TEST_SYMBOL_PREFIX_RE = re.compile(r"^(?:TEST|DUMMY|MOCK|FAKE|NSE_TEST)[-_0-9]")
_TEST_SYMBOL_SUFFIX_RE = re.compile(r"[-_](?:TEST|DUMMY|FAKE|MOCK)$")
_SUFFIX_STRIP_RE = re.compile(
    r"(?:_(?:1h|1hour|hour|hourly|60m|60min|eq|ns|nse|data|ohlcv|candles|bars))+$"
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Canonical column aliases (lowercased, stripped)
_DATE_COLS: tuple[str, ...] = (
    "timestamp",
    "datetime",
    "date_time",
    "time_stamp",
    "date",
    "dt",
    "day",
)
_CLOCK_COLS: tuple[str, ...] = ("clock", "time", "bar_time", "hhmm", "hour_time")
_OPEN_COLS: tuple[str, ...] = ("open", "o")
_HIGH_COLS: tuple[str, ...] = ("high", "h")
_LOW_COLS: tuple[str, ...] = ("low", "l")
_CLOSE_COLS: tuple[str, ...] = ("close", "c", "last", "ltp")
_VOL_COLS: tuple[str, ...] = ("volume", "vol", "v", "qty", "quantity")

RESTRICTIONS_NOTES: tuple[str, ...] = (
    "Only instruments referenced in instruments_filtered.csv inside data_dir are retained.",
    "Trivially known test/fake records or malformed ISINs are excluded and audited.",
    "Equity cohort contains NSE INE instruments with security_type in (NORMAL, IPO, PCA) only.",
    "INF ETFs/funds are kept in a separate 'etf' cohort (default threshold >=150 observed complete sessions), never mislabeled equity.",
    "IN9 and other non-INE/non-INF instruments are kept in a separate 'other' cohort.",
    "NIFTYBEES benchmark OHLC is aligned into bench_o/h/l/c in every panel and remains in the 'etf' cohort.",
    "Only regular NSE hourly bars starting at 09:15, 10:15, 11:15, 12:15, 13:15, 14:15, 15:15 IST (minutes 555..915) are retained.",
    "Every symbol-day must contain all 7 well-formed, positive-price, positive-volume, OHLC-consistent regular bars to be included in 1h, 2h, 1d, or 1w.",
    "Conflicting duplicate (date, minute) bars invalidate the bar and cause the incomplete symbol-day to be dropped; exact duplicates are deduplicated and counted.",
    "Zero-volume, non-finite, non-positive, or OHLC-inconsistent candles are excluded without synthetic/faked prices.",
    "Future delistings or trading halts are truthfully represented as NaN after a symbol's last observed complete session.",
    "Selection, symbol sorting, prior_turnover, prior_days, and age use market-data dates only without future performance lookahead.",
    "prior_turnover and prior_days are computed strictly from calendar year (year - 1) complete days; symbols lacking prior history are retained, sorted last, and gated via age.",
    "No sector or market-cap classification is inferred in this module.",
    "1h includes the 15:15 partial squareoff bar; 2h is session-anchored with the 15:15 partial bar; 1d aggregates the 7 regular bars only.",
    "1w is calendar-Monday anchored without cross-year bars; each weekly timestamp is the actual first observed session date in that bucket.",
)


# ---------------------------------------------------------------------------
# Fast date / clock parsing (no pandas)
# ---------------------------------------------------------------------------

def _parse_date_int(s: str) -> int:
    """Parse YYYY-MM-DD / YYYY/MM/DD / YYYYMMDD from first 10 chars -> YYYYMMDD int32.

    Returns 0 if invalid.
    """
    n = len(s)
    if n < 8:
        return 0
    if s[0].isdigit() and s[1].isdigit() and s[2].isdigit() and s[3].isdigit():
        c4 = s[4]
        if c4 in ("-", "/", "."):
            if n < 10:
                return 0
            c7 = s[7]
            if c7 != c4:
                return 0
            m0, m1, d0, d1 = s[5], s[6], s[8], s[9]
            if not (m0.isdigit() and m1.isdigit() and d0.isdigit() and d1.isdigit()):
                return 0
            y = int(s[0:4])
            m = int(s[5:7])
            d = int(s[8:10])
        elif c4.isdigit() and s[5].isdigit() and s[6].isdigit() and s[7].isdigit():
            y = int(s[0:4])
            m = int(s[4:6])
            d = int(s[6:8])
        else:
            return 0
    else:
        return 0
    if y < 1990 or y > 2100 or m < 1 or m > 12 or d < 1 or d > 31:
        return 0
    return y * 10000 + m * 100 + d


def _parse_clock_minute(clock_str: str) -> int:
    """Parse HH:MM[:SS...] or HHMM into minutes since midnight. Returns -1 if invalid."""
    s = clock_str.strip()
    n = len(s)
    if n < 4:
        return -1
    if n >= 5 and s[2] == ":":
        if not (s[0].isdigit() and s[1].isdigit() and s[3].isdigit() and s[4].isdigit()):
            return -1
        hh = int(s[0:2])
        mm = int(s[3:5])
    elif n >= 4 and s[0].isdigit() and s[1].isdigit() and s[2].isdigit() and s[3].isdigit():
        hh = int(s[0:2])
        mm = int(s[2:4])
    elif n >= 4 and s[1] == ":" and s[0].isdigit() and s[2].isdigit() and s[3].isdigit():
        hh = int(s[0:1])
        mm = int(s[2:4])
    else:
        return -1
    if hh < 0 or hh > 23 or mm < 0 or mm > 59:
        return -1
    return hh * 60 + mm


def _parse_timestamp_pair(ts_str: str, clock_str: str | None) -> tuple[int, int]:
    """Return ``(date_int, minute_int)`` or ``(0, -1)`` if malformed."""
    s = ts_str.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    d = _parse_date_int(s)
    if d == 0:
        return 0, -1
    if clock_str is not None:
        m = _parse_clock_minute(clock_str)
        return (d, m) if m >= 0 else (0, -1)
    # Extract clock substring from timestamp after date (position 10 or 8)
    tail = s[10:] if (len(s) > 10 and s[4] in ("-", "/", ".")) else s[8:]
    tail = tail.lstrip(" Tt")
    if not tail:
        return 0, -1
    m = _parse_clock_minute(tail)
    return (d, m) if m >= 0 else (0, -1)


def _week_monday_int(date_int: int) -> int:
    """Return ISO calendar Monday ``YYYYMMDD`` for ``date_int``."""
    y = date_int // 10000
    m = (date_int // 100) % 100
    d = date_int % 100
    dt = _dt.date(y, m, d)
    mon = dt - _dt.timedelta(days=dt.weekday())
    return mon.year * 10000 + mon.month * 100 + mon.day


# ---------------------------------------------------------------------------
# Filesystem / locking / atomic JSON helpers
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False))


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npy")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr, allow_pickle=False)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            process_query_limited_info = 0x1000
            handle = kernel32.OpenProcess(process_query_limited_info, False, int(pid))
            if not handle:
                # Error 5 (ERROR_ACCESS_DENIED) means process exists but inaccessible.
                return ctypes.get_last_error() == 5 or kernel32.GetLastError() == 5
            try:
                exit_code = ctypes.c_ulong()
                still_active = 259
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class _CacheLock:
    """Exclusive PID-tracked lock file for ``prepare_raw``."""

    def __init__(self, cache_dir: Path) -> None:
        self.lock_path = cache_dir / LOCK_FILENAME
        self._acquired = False
        self._cache_dir = cache_dir

    def __enter__(self) -> "_CacheLock":
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        host = socket.gethostname()
        pid = os.getpid()
        payload = json.dumps(
            {
                "pid": pid,
                "hostname": host,
                "started_at": _dt.datetime.now().astimezone().isoformat(),
            }
        )
        for _attempt in range(2):
            try:
                fd = os.open(
                    str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY
                )
                try:
                    os.write(fd, payload.encode("utf-8"))
                finally:
                    os.close(fd)
                self._acquired = True
                return self
            except FileExistsError:
                info: dict[str, Any] = {}
                try:
                    info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                except Exception:
                    info = {}
                lock_pid = int(info.get("pid", -1) or -1)
                lock_host = str(info.get("hostname", ""))
                if lock_host == host and lock_pid > 0 and not _is_pid_alive(lock_pid):
                    # Stale lock from a dead local process: safely reclaim.
                    try:
                        self.lock_path.unlink()
                    except OSError:
                        pass
                    continue
                raise RuntimeError(
                    f"prepare_raw lock held at {self.lock_path} by "
                    f"pid={lock_pid} host={lock_host!r}"
                )
        raise RuntimeError(f"Could not acquire lock at {self.lock_path}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._acquired:
            try:
                self.lock_path.unlink()
            except OSError:
                pass
            self._acquired = False


# ---------------------------------------------------------------------------
# Instrument curation & cohort assignment
# ---------------------------------------------------------------------------

def _is_test_or_fake_instrument(row: dict[str, str]) -> str | None:
    """Return reason string if row is a trivially known test/fake/invalid record."""
    sym = row["trading_symbol"].upper()
    isin = row["isin"].upper()
    name = row["name"].upper()
    sec = row["security_type"].upper()
    itype = row["instrument_type"].upper()
    if not sym:
        return "empty_trading_symbol"
    if not isin or not _ISIN_RE.match(isin):
        return "invalid_or_empty_isin"
    if sec in ("TEST", "DUMMY", "MOCK", "FAKE") or itype in ("TEST", "DUMMY", "MOCK", "FAKE"):
        return "test_security_or_instrument_type"
    if (
        sym in _TEST_SYMBOL_EXACT
        or _TEST_SYMBOL_PREFIX_RE.search(sym)
        or _TEST_SYMBOL_SUFFIX_RE.search(sym)
    ):
        return "test_trading_symbol"
    if name in ("TEST", "DUMMY", "MOCK", "FAKE") or name.startswith(("TEST ", "DUMMY ", "MOCK ", "FAKE ")):
        return "test_name"
    return None


def _assign_cohort(isin: str, security_type: str, exchange: str) -> str:
    """Assign cohort strictly from instrument metadata (no inferred sector/cap)."""
    isin_u = isin.upper()
    sec_u = security_type.upper()
    exch_u = exchange.upper()
    if exch_u == "NSE" and isin_u.startswith("INE") and sec_u in EQUITY_SECURITY_TYPES:
        return "equity"
    if isin_u.startswith("INF"):
        return "etf"
    return "other"


def _load_instruments(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool, dict[str, Any]]:
    """Read instruments_filtered.csv inside ``data_dir``.

    Returns ``(retained_instruments, excluded_records, has_lot_size, source_fingerprint)``.
    """
    inst_path = data_dir / INSTRUMENTS_FILENAME
    if not inst_path.is_file():
        raise FileNotFoundError(f"Missing required instruments file: {inst_path}")

    st = inst_path.stat()
    fingerprint = {
        "instruments_path": str(inst_path.name),
        "instruments_size": int(st.st_size),
        "instruments_mtime_ns": int(st.st_mtime_ns),
    }

    retained: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    seen_isins: set[str] = set()
    has_lot_size = False

    with open(inst_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty header in {inst_path}")
        norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f is not None}
        lot_col = norm_fields.get("lot_size") or norm_fields.get("lot") or norm_fields.get("market_lot")
        has_lot_size = lot_col is not None

        def _get(raw: dict[str, str], key: str) -> str:
            orig = norm_fields.get(key)
            if orig is None:
                return ""
            return (raw.get(orig) or "").strip()

        for raw in reader:
            rec = {
                "trading_symbol": _get(raw, "trading_symbol").upper(),
                "name": _get(raw, "name"),
                "isin": _get(raw, "isin").upper(),
                "instrument_key": _get(raw, "instrument_key"),
                "instrument_type": _get(raw, "instrument_type").upper(),
                "security_type": _get(raw, "security_type").upper(),
                "exchange": _get(raw, "exchange").upper(),
            }
            if lot_col is not None:
                raw_lot = (raw.get(lot_col) or "").strip()
                try:
                    rec_lot = int(float(raw_lot)) if raw_lot else 0
                except ValueError:
                    rec_lot = 0
                rec["lot_size"] = rec_lot

            reason = _is_test_or_fake_instrument(rec)
            if reason is not None:
                excluded.append(
                    {
                        "trading_symbol": rec["trading_symbol"],
                        "isin": rec["isin"],
                        "reason": reason,
                    }
                )
                continue

            if rec["isin"] in seen_isins:
                excluded.append(
                    {
                        "trading_symbol": rec["trading_symbol"],
                        "isin": rec["isin"],
                        "reason": "duplicate_isin",
                    }
                )
                continue
            seen_isins.add(rec["isin"])

            rec["cohort"] = _assign_cohort(
                rec["isin"], rec["security_type"], rec["exchange"]
            )
            rec["is_benchmark"] = rec["trading_symbol"] == BENCHMARK_SYMBOL
            retained.append(rec)

    # Deterministic order by (trading_symbol, isin) for stable sharding & resume.
    retained.sort(key=lambda r: (r["trading_symbol"], r["isin"]))
    return retained, excluded, has_lot_size, fingerprint


# ---------------------------------------------------------------------------
# CSV discovery & matching
# ---------------------------------------------------------------------------

def _norm_key(s: str) -> str:
    return _NON_ALNUM_RE.sub("_", s.strip().lower()).strip("_")


def _discover_csv_files(data_dir: Path, cache_dir: Path) -> list[Path]:
    """Discover candidate OHLCV CSV files under ``data_dir`` (skipping cache/instruments)."""
    data_resolved = data_dir.resolve()
    try:
        cache_resolved = cache_dir.resolve()
    except OSError:
        cache_resolved = cache_dir

    found: list[Path] = []
    for root, dirs, files in os.walk(data_resolved):
        root_p = Path(root)
        # Prune hidden directories and cache_dir if nested inside data_dir
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d.startswith(".") or d == "__pycache__":
                continue
            cand = (root_p / d).resolve()
            if cand == cache_resolved:
                continue
            try:
                cand.relative_to(cache_resolved)
                continue
            except ValueError:
                pass
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fn in sorted(files):
            if not fn.lower().endswith(".csv"):
                continue
            if fn.lower() == INSTRUMENTS_FILENAME.lower() and root_p == data_resolved:
                continue
            found.append(root_p / fn)
    return found


def _path_priority(p: Path, data_dir: Path) -> tuple[int, int, str]:
    """Lower tuple sorts first when multiple CSVs match the same instrument."""
    rel = str(p.relative_to(data_dir)).replace("\\", "/").lower()
    # Prefer paths explicitly mentioning 1h / hourly / nse
    score = 2
    if any(tok in rel for tok in ("1h", "hour", "60m")):
        score = 0
    elif "nse" in rel:
        score = 1
    depth = rel.count("/")
    return (score, depth, rel)


def _match_csvs_to_instruments(
    instruments: list[dict[str, Any]],
    csv_files: list[Path],
    data_dir: Path,
) -> tuple[dict[str, Path], list[Path], list[dict[str, Any]]]:
    """Match discovered CSV paths to instruments by key / ISIN / trading_symbol.

    Returns ``(isin_to_path, unreferenced_csvs, duplicate_matches)``.
    """
    by_exact_norm: dict[str, list[Path]] = {}
    by_stripped_norm: dict[str, list[Path]] = {}
    by_isin_token: dict[str, list[Path]] = {}

    for p in csv_files:
        stem_norm = _norm_key(p.stem)
        by_exact_norm.setdefault(stem_norm, []).append(p)
        stripped = _SUFFIX_STRIP_RE.sub("", stem_norm).strip("_")
        if stripped and stripped != stem_norm:
            by_stripped_norm.setdefault(stripped, []).append(p)
        for m in _ISIN_TOKEN_RE.finditer(p.stem.upper()):
            by_isin_token.setdefault(m.group(1), []).append(p)

    isin_to_path: dict[str, Path] = {}
    used_paths: set[Path] = set()
    duplicates: list[dict[str, Any]] = []

    for inst in instruments:
        isin = inst["isin"]
        sym = inst["trading_symbol"]
        ikey = inst["instrument_key"]

        candidates: list[Path] = []
        search_tiers = (
            (by_exact_norm, _norm_key(ikey)) if ikey else None,
            (by_exact_norm, _norm_key(isin)),
            (by_exact_norm, _norm_key(sym)),
            (by_stripped_norm, _norm_key(ikey)) if ikey else None,
            (by_stripped_norm, _norm_key(isin)),
            (by_stripped_norm, _norm_key(sym)),
            (by_isin_token, isin),
        )
        for tier in search_tiers:
            if tier is None:
                continue
            bucket, key = tier
            hits = bucket.get(key)
            if hits:
                # Filter out already-claimed files unless it's the only hit
                avail = [h for h in hits if h not in used_paths]
                candidates = avail if avail else hits
                break

        if not candidates:
            continue

        candidates = sorted(set(candidates), key=lambda p: _path_priority(p, data_dir))
        chosen = candidates[0]
        isin_to_path[isin] = chosen
        used_paths.add(chosen)
        if len(candidates) > 1:
            duplicates.append(
                {
                    "trading_symbol": sym,
                    "isin": isin,
                    "chosen": str(chosen.relative_to(data_dir)),
                    "alternatives": [str(c.relative_to(data_dir)) for c in candidates[1:5]],
                }
            )

    unreferenced = [p for p in csv_files if p not in used_paths]
    return isin_to_path, unreferenced, duplicates


# ---------------------------------------------------------------------------
# Fast single-symbol CSV reader
# ---------------------------------------------------------------------------

def _find_col_index(norm_header: list[str], aliases: tuple[str, ...]) -> int:
    for alias in aliases:
        try:
            return norm_header.index(alias)
        except ValueError:
            continue
    return -1


def _parse_symbol_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Parse one hourly OHLCV CSV into complete 7-bar regular days.

    Returns ``(dates_int32[D], ohlcv_float32[D, 7, 5], stats_dict)``.
    """
    stats: dict[str, Any] = {
        "raw_rows_read": 0,
        "valid_regular_bars_retained": 0,
        "dropped_non_regular_bars": 0,
        "dropped_zero_volume_bars": 0,
        "dropped_malformed_price_or_ohlc_bars": 0,
        "dropped_malformed_timestamp_bars": 0,
        "dropped_duplicate_conflict_bars": 0,
        "deduplicated_exact_bars": 0,
        "incomplete_symbol_days_dropped": 0,
        "complete_symbol_days_retained": 0,
        "incomplete_days_by_year": {},
        "malformed_or_zero_vol_by_year": {},
    }

    empty_dates = np.empty(0, dtype=np.int32)
    empty_ohlcv = np.empty((0, BARS_PER_DAY, 5), dtype=np.float32)

    # day_int -> [slot_mask, conflict_mask, [tuple_or_None]*7]
    # Storing packed lists keeps parsing fast and RAM low for one symbol at a time.
    days_map: dict[int, list[Any]] = {}
    inc_by_year: dict[int, int] = stats["incomplete_days_by_year"]
    bad_by_year: dict[int, int] = stats["malformed_or_zero_vol_by_year"]

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        header_line = fh.readline()
        if not header_line:
            return empty_dates, empty_ohlcv, stats
        raw_header = next(csv.reader([header_line]))
        norm_header = [h.strip().lower() for h in raw_header]

        date_idx = _find_col_index(norm_header, _DATE_COLS)
        clock_idx = _find_col_index(norm_header, _CLOCK_COLS)
        o_idx = _find_col_index(norm_header, _OPEN_COLS)
        h_idx = _find_col_index(norm_header, _HIGH_COLS)
        l_idx = _find_col_index(norm_header, _LOW_COLS)
        c_idx = _find_col_index(norm_header, _CLOSE_COLS)
        v_idx = _find_col_index(norm_header, _VOL_COLS)

        if date_idx < 0 or min(o_idx, h_idx, l_idx, c_idx, v_idx) < 0:
            raise ValueError(
                f"Unrecognized OHLCV header in {csv_path.name}: {raw_header}"
            )

        max_needed = max(date_idx, clock_idx, o_idx, h_idx, l_idx, c_idx, v_idx)
        use_clock = clock_idx >= 0 and clock_idx != date_idx
        reg_map = REGULAR_MINUTE_TO_SLOT
        isfinite = math.isfinite

        # Fast path: split on ',' when no quotes are present in a line.
        for line in fh:
            if not line or line == "\n" or line == "\r\n":
                continue
            stats["raw_rows_read"] += 1
            if '"' in line:
                parts = next(csv.reader([line]))
            else:
                parts = line.rstrip("\r\n").split(",")
            if len(parts) <= max_needed:
                stats["dropped_malformed_timestamp_bars"] += 1
                continue

            d_int, m_int = _parse_timestamp_pair(
                parts[date_idx], parts[clock_idx] if use_clock else None
            )
            if d_int == 0:
                stats["dropped_malformed_timestamp_bars"] += 1
                continue

            slot = reg_map.get(m_int)
            if slot is None:
                stats["dropped_non_regular_bars"] += 1
                continue

            yr = d_int // 10000
            try:
                o = float(parts[o_idx])
                h = float(parts[h_idx])
                l = float(parts[l_idx])
                c = float(parts[c_idx])
                v = float(parts[v_idx])
            except ValueError:
                stats["dropped_malformed_price_or_ohlc_bars"] += 1
                bad_by_year[yr] = bad_by_year.get(yr, 0) + 1
                continue

            if not (isfinite(o) and isfinite(h) and isfinite(l) and isfinite(c) and isfinite(v)):
                stats["dropped_malformed_price_or_ohlc_bars"] += 1
                bad_by_year[yr] = bad_by_year.get(yr, 0) + 1
                continue

            if v <= 0.0:
                stats["dropped_zero_volume_bars"] += 1
                bad_by_year[yr] = bad_by_year.get(yr, 0) + 1
                continue

            if (
                o <= 0.0
                or h <= 0.0
                or l <= 0.0
                or c <= 0.0
                or h < l
                or h < o
                or h < c
                or l > o
                or l > c
            ):
                stats["dropped_malformed_price_or_ohlc_bars"] += 1
                bad_by_year[yr] = bad_by_year.get(yr, 0) + 1
                continue

            bar = (o, h, l, c, v)
            bit = 1 << slot
            rec = days_map.get(d_int)
            if rec is None:
                slots = [None, None, None, None, None, None, None]
                slots[slot] = bar
                days_map[d_int] = [bit, 0, slots]
            else:
                if rec[0] & bit:
                    existing = rec[2][slot]
                    if existing == bar:
                        stats["deduplicated_exact_bars"] += 1
                    else:
                        # Conflicting duplicate bar -> invalidate this slot
                        rec[1] |= bit
                        stats["dropped_duplicate_conflict_bars"] += 1
                        bad_by_year[yr] = bad_by_year.get(yr, 0) + 1
                else:
                    rec[0] |= bit
                    rec[2][slot] = bar

    if not days_map:
        return empty_dates, empty_ohlcv, stats

    complete_dates: list[int] = []
    for d_int in sorted(days_map.keys()):
        mask, conflict, _slots = days_map[d_int]
        if mask == FULL_DAY_MASK and conflict == 0:
            complete_dates.append(d_int)
        else:
            stats["incomplete_symbol_days_dropped"] += 1
            yr = d_int // 10000
            inc_by_year[yr] = inc_by_year.get(yr, 0) + 1

    num_days = len(complete_dates)
    if num_days == 0:
        return empty_dates, empty_ohlcv, stats

    dates_arr = np.asarray(complete_dates, dtype=np.int32)
    ohlcv_arr = np.empty((num_days, BARS_PER_DAY, 5), dtype=np.float32)
    for i, d_int in enumerate(complete_dates):
        slots = days_map[d_int][2]
        for slot in range(BARS_PER_DAY):
            b = slots[slot]
            ohlcv_arr[i, slot, 0] = b[0]
            ohlcv_arr[i, slot, 1] = b[1]
            ohlcv_arr[i, slot, 2] = b[2]
            ohlcv_arr[i, slot, 3] = b[3]
            ohlcv_arr[i, slot, 4] = b[4]

    stats["complete_symbol_days_retained"] = num_days
    stats["valid_regular_bars_retained"] = num_days * BARS_PER_DAY
    stats["incomplete_days_by_year"] = {str(k): int(v) for k, v in inc_by_year.items()}
    stats["malformed_or_zero_vol_by_year"] = {str(k): int(v) for k, v in bad_by_year.items()}
    return dates_arr, ohlcv_arr, stats


# ---------------------------------------------------------------------------
# Shard cache helpers
# ---------------------------------------------------------------------------

def _shard_dir(cache_dir: Path, shard_idx: int) -> Path:
    return cache_dir / "raw" / "shards" / f"shard_{shard_idx:04d}"


def _is_shard_valid(
    sdir: Path,
    expected_isins: list[str],
    source_fingerprint: dict[str, Any],
) -> dict[str, Any] | None:
    """Return loaded shard meta.json if complete and matching, else None."""
    meta_path = sdir / "meta.json"
    dates_path = sdir / "dates.npy"
    ohlcv_path = sdir / "ohlcv.npy"
    offsets_path = sdir / "sym_offsets.npy"
    if not (
        meta_path.is_file()
        and dates_path.is_file()
        and ohlcv_path.is_file()
        and offsets_path.is_file()
    ):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("schema_version") != SCHEMA_VERSION:
            return None
        if meta.get("source_fingerprint") != source_fingerprint:
            return None
        if meta.get("isins") != expected_isins:
            return None
        total_days = int(meta.get("total_days", -1))
        if total_days < 0:
            return None
        if len(meta.get("symbols", [])) != len(expected_isins):
            return None
        # Cheap header sanity check on offsets size without loading full ohlcv
        offsets = np.load(offsets_path, mmap_mode="r", allow_pickle=False)
        if offsets.shape != (len(expected_isins) + 1,) or int(offsets[-1]) != total_days:
            return None
        return meta
    except Exception:
        return None


def _per_year_counts(dates_arr: np.ndarray) -> dict[str, int]:
    if dates_arr.size == 0:
        return {}
    years, counts = np.unique(dates_arr // 10000, return_counts=True)
    return {str(int(y)): int(c) for y, c in zip(years, counts)}


def _build_shard(
    shard_idx: int,
    shard_insts: list[dict[str, Any]],
    isin_to_path: dict[str, Path],
    data_dir: Path,
    cache_dir: Path,
    source_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """Parse all symbols in one shard and commit atomically."""
    sdir = _shard_dir(cache_dir, shard_idx)
    sdir.mkdir(parents=True, exist_ok=True)

    dates_parts: list[np.ndarray] = []
    ohlcv_parts: list[np.ndarray] = []
    offsets = np.zeros(len(shard_insts) + 1, dtype=np.int64)
    sym_metas: list[dict[str, Any]] = []

    cursor = 0
    for i, inst in enumerate(shard_insts):
        isin = inst["isin"]
        csv_path = isin_to_path.get(isin)
        entry: dict[str, Any] = {
            "trading_symbol": inst["trading_symbol"],
            "isin": isin,
            "security_type": inst["security_type"],
            "instrument_type": inst["instrument_type"],
            "exchange": inst["exchange"],
            "cohort": inst["cohort"],
            "is_benchmark": bool(inst["is_benchmark"]),
            "csv_found": csv_path is not None,
            "csv_relpath": str(csv_path.relative_to(data_dir)) if csv_path is not None else None,
            "parse_error": None,
            "complete_days": 0,
            "min_date": None,
            "max_date": None,
            "per_year_days": {},
            "stats": {},
        }
        if "lot_size" in inst:
            entry["lot_size"] = int(inst["lot_size"])

        if csv_path is not None:
            try:
                d_arr, x_arr, st = _parse_symbol_csv(csv_path)
                n_days = int(d_arr.size)
                entry["stats"] = st
                entry["complete_days"] = n_days
                if n_days > 0:
                    entry["min_date"] = int(d_arr[0])
                    entry["max_date"] = int(d_arr[-1])
                    entry["per_year_days"] = _per_year_counts(d_arr)
                    dates_parts.append(d_arr)
                    ohlcv_parts.append(x_arr)
                    cursor += n_days
            except Exception as exc:
                entry["parse_error"] = f"{type(exc).__name__}: {exc}"
        offsets[i + 1] = cursor
        sym_metas.append(entry)

    if dates_parts:
        all_dates = np.concatenate(dates_parts)
        all_ohlcv = np.concatenate(ohlcv_parts, axis=0)
    else:
        all_dates = np.empty(0, dtype=np.int32)
        all_ohlcv = np.empty((0, BARS_PER_DAY, 5), dtype=np.float32)

    # Free part lists before writing to disk
    del dates_parts, ohlcv_parts

    _atomic_write_npy(sdir / "dates.npy", all_dates)
    _atomic_write_npy(sdir / "ohlcv.npy", all_ohlcv)
    _atomic_write_npy(sdir / "sym_offsets.npy", offsets)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "shard_idx": shard_idx,
        "source_fingerprint": source_fingerprint,
        "isins": [inst["isin"] for inst in shard_insts],
        "total_days": int(cursor),
        "symbols": sym_metas,
    }
    # Write meta.json LAST so it serves as the atomic commit marker for resume.
    _atomic_write_json(sdir / "meta.json", meta)
    return meta


def _build_coverage_summary(
    data_dir: Path,
    instruments: list[dict[str, Any]],
    excluded_records: list[dict[str, Any]],
    csv_files_discovered: int,
    unreferenced_csvs: list[Path],
    duplicate_matches: list[dict[str, Any]],
    shard_metas: list[dict[str, Any]],
    has_lot_size: bool,
) -> dict[str, Any]:
    """Aggregate comprehensive coverage summary across all shards."""
    by_cohort: dict[str, int] = {}
    by_security: dict[str, int] = {}
    by_prefix: dict[str, int] = {}
    missing_csv: list[str] = []
    parse_errors: list[dict[str, str]] = []
    empty_or_no_complete = 0
    with_valid_data = 0
    etf_ge_150 = 0
    referenced_count = 0

    bar_totals = {
        "raw_rows_read": 0,
        "valid_regular_bars_retained": 0,
        "dropped_non_regular_bars": 0,
        "dropped_zero_volume_bars": 0,
        "dropped_malformed_price_or_ohlc_bars": 0,
        "dropped_malformed_timestamp_bars": 0,
        "dropped_duplicate_conflict_bars": 0,
        "deduplicated_exact_bars": 0,
        "incomplete_symbol_days_dropped": 0,
        "complete_symbol_days_retained": 0,
    }

    bench_info: dict[str, Any] = {
        "symbol": BENCHMARK_SYMBOL,
        "found": False,
        "complete_days": 0,
        "min_date": None,
        "max_date": None,
        "per_year_days": {},
    }

    # Per-year accumulators
    all_years: set[int] = set()
    sym_year_maps: list[tuple[dict[str, Any], dict[int, int]]] = []

    for sm in shard_metas:
        for entry in sm["symbols"]:
            cohort = entry["cohort"]
            sec = entry["security_type"]
            prefix = entry["isin"][:3]
            by_cohort[cohort] = by_cohort.get(cohort, 0) + 1
            by_security[sec] = by_security.get(sec, 0) + 1
            by_prefix[prefix] = by_prefix.get(prefix, 0) + 1

            if entry["csv_found"]:
                referenced_count += 1
            else:
                missing_csv.append(entry["trading_symbol"])

            if entry["parse_error"]:
                parse_errors.append(
                    {
                        "symbol": entry["trading_symbol"],
                        "isin": entry["isin"],
                        "path": str(entry["csv_relpath"]),
                        "error": str(entry["parse_error"]),
                    }
                )
            elif entry["csv_found"]:
                if entry["complete_days"] > 0:
                    with_valid_data += 1
                else:
                    empty_or_no_complete += 1

            st = entry.get("stats") or {}
            for k in bar_totals:
                bar_totals[k] += int(st.get(k, 0))

            if cohort == "etf" and entry["complete_days"] >= DEFAULT_MIN_ETF_SESSIONS:
                etf_ge_150 += 1

            yd = {int(y): int(c) for y, c in (entry.get("per_year_days") or {}).items()}
            all_years.update(yd.keys())
            for y_k in (st.get("incomplete_days_by_year") or {}):
                all_years.add(int(y_k))
            for y_k in (st.get("malformed_or_zero_vol_by_year") or {}):
                all_years.add(int(y_k))
            sym_year_maps.append((entry, yd))

            if entry["is_benchmark"]:
                bench_info = {
                    "symbol": entry["trading_symbol"],
                    "isin": entry["isin"],
                    "found": entry["complete_days"] > 0,
                    "complete_days": int(entry["complete_days"]),
                    "min_date": entry["min_date"],
                    "max_date": entry["max_date"],
                    "per_year_days": entry.get("per_year_days") or {},
                }

    sorted_years = sorted(all_years)
    per_year: dict[str, dict[str, Any]] = {}
    cum_etf_days: dict[str, int] = {}

    for yr in sorted_years:
        eq_syms = eq_days = 0
        etf_syms = etf_days = etf_cum_ge = 0
        oth_syms = oth_days = 0
        eq_no_prior = 0
        eq_first_in_yr = 0
        eq_last_in_yr = 0
        inc_yr = 0
        bad_yr = 0
        bench_yr = 0

        for entry, yd in sym_year_maps:
            cohort = entry["cohort"]
            cnt = yd.get(yr, 0)
            st = entry.get("stats") or {}
            inc_yr += int((st.get("incomplete_days_by_year") or {}).get(str(yr), 0))
            bad_yr += int((st.get("malformed_or_zero_vol_by_year") or {}).get(str(yr), 0))

            if entry["is_benchmark"]:
                bench_yr = cnt

            if cohort == "equity":
                if cnt > 0:
                    eq_syms += 1
                    eq_days += cnt
                    if yd.get(yr - 1, 0) == 0:
                        eq_no_prior += 1
                    min_d = entry["min_date"]
                    max_d = entry["max_date"]
                    if min_d is not None and min_d // 10000 == yr:
                        eq_first_in_yr += 1
                    if max_d is not None and max_d // 10000 == yr:
                        eq_last_in_yr += 1
            elif cohort == "etf":
                prev_cum = cum_etf_days.get(entry["isin"], 0)
                new_cum = prev_cum + cnt
                cum_etf_days[entry["isin"]] = new_cum
                if cnt > 0:
                    etf_syms += 1
                    etf_days += cnt
                if new_cum >= DEFAULT_MIN_ETF_SESSIONS:
                    etf_cum_ge += 1
            else:
                if cnt > 0:
                    oth_syms += 1
                    oth_days += cnt

        per_year[str(yr)] = {
            "equity_symbols_with_data": eq_syms,
            "equity_complete_days": eq_days,
            "equity_symbols_without_prior_year_data": eq_no_prior,
            "equity_symbols_first_seen_in_year": eq_first_in_yr,
            "equity_symbols_last_seen_in_year_informational": eq_last_in_yr,
            "etf_symbols_with_data": etf_syms,
            "etf_complete_days": etf_days,
            "etf_symbols_ge_150_cum_sessions": etf_cum_ge,
            "other_symbols_with_data": oth_syms,
            "other_complete_days": oth_days,
            "benchmark_complete_days": bench_yr,
            "incomplete_days_dropped": inc_yr,
            "malformed_or_zero_vol_bars_dropped": bad_yr,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now().astimezone().isoformat(),
        "data_dir": str(data_dir),
        "has_lot_size": has_lot_size,
        "instruments_total_rows": len(instruments) + len(excluded_records),
        "instruments_retained": len(instruments),
        "instruments_excluded_test_fake_or_dup": len(excluded_records),
        "excluded_records_sample": excluded_records[:50],
        "instruments_by_cohort": by_cohort,
        "instruments_by_security_type": by_security,
        "instruments_by_isin_prefix": by_prefix,
        "instruments_missing_csv_count": len(missing_csv),
        "instruments_missing_csv_sample": missing_csv[:50],
        "csv_files_discovered": csv_files_discovered,
        "csv_files_referenced": referenced_count,
        "csv_files_unreferenced_count": len(unreferenced_csvs),
        "csv_files_unreferenced_sample": [str(p.relative_to(data_dir)) for p in unreferenced_csvs[:50]],
        "csv_files_duplicate_matches_count": len(duplicate_matches),
        "csv_files_duplicate_matches_sample": duplicate_matches[:50],
        "csv_files_with_valid_data": with_valid_data,
        "csv_files_empty_or_no_complete_days": empty_or_no_complete,
        "csv_files_parse_error_count": len(parse_errors),
        "csv_files_parse_errors": parse_errors[:100],
        "etf_cohort_min_sessions": DEFAULT_MIN_ETF_SESSIONS,
        "etf_ge_150_sessions_total_count": etf_ge_150,
        "bar_stats": bar_totals,
        "benchmark": bench_info,
        "available_years": sorted_years,
        "per_year": per_year,
        "restrictions": list(RESTRICTIONS_NOTES),
    }


# ---------------------------------------------------------------------------
# Public API: prepare_raw
# ---------------------------------------------------------------------------

def prepare_raw(data_dir: Path, cache_dir: Path) -> None:
    """Prepare compact sharded raw arrays once with lock, resume, and coverage.

    Safe to re-run after interruption: completed shards whose source fingerprint
    and ISIN list match are skipped automatically.
    """
    data_dir = Path(data_dir).resolve()
    cache_dir = Path(cache_dir).resolve()

    with _CacheLock(cache_dir):
        instruments, excluded_records, has_lot_size, source_fingerprint = _load_instruments(data_dir)
        csv_files = _discover_csv_files(data_dir, cache_dir)
        isin_to_path, unreferenced_csvs, duplicate_matches = _match_csvs_to_instruments(
            instruments, csv_files, data_dir
        )

        # Partition instruments into fixed-size shards for bounded RAM and cheap resume.
        shards: list[list[dict[str, Any]]] = [
            instruments[i : i + SHARD_SIZE]
            for i in range(0, len(instruments), SHARD_SIZE)
        ]

        shards_root = cache_dir / "raw" / "shards"
        shards_root.mkdir(parents=True, exist_ok=True)

        # Remove stale extra shard directories if shard count decreased.
        for child in shards_root.iterdir():
            if child.is_dir() and child.name.startswith("shard_"):
                try:
                    idx = int(child.name.split("_", 1)[1])
                except ValueError:
                    continue
                if idx >= len(shards):
                    shutil.rmtree(child, ignore_errors=True)

        shard_metas: list[dict[str, Any]] = []
        t0 = time.monotonic()
        reused = 0
        built = 0

        for shard_idx, shard_insts in enumerate(shards):
            expected_isins = [inst["isin"] for inst in shard_insts]
            sdir = _shard_dir(cache_dir, shard_idx)
            existing_meta = _is_shard_valid(sdir, expected_isins, source_fingerprint)
            if existing_meta is not None:
                shard_metas.append(existing_meta)
                reused += 1
                continue
            meta = _build_shard(
                shard_idx=shard_idx,
                shard_insts=shard_insts,
                isin_to_path=isin_to_path,
                data_dir=data_dir,
                cache_dir=cache_dir,
                source_fingerprint=source_fingerprint,
            )
            shard_metas.append(meta)
            built += 1

        coverage = _build_coverage_summary(
            data_dir=data_dir,
            instruments=instruments,
            excluded_records=excluded_records,
            csv_files_discovered=len(csv_files),
            unreferenced_csvs=unreferenced_csvs,
            duplicate_matches=duplicate_matches,
            shard_metas=shard_metas,
            has_lot_size=has_lot_size,
        )
        _atomic_write_json(cache_dir / COVERAGE_FILENAME, coverage)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "shard_size": SHARD_SIZE,
            "num_shards": len(shards),
            "source_fingerprint": source_fingerprint,
            "has_lot_size": has_lot_size,
            "instruments_retained": len(instruments),
            "benchmark_symbol": BENCHMARK_SYMBOL,
            "available_years": coverage["available_years"],
            "built_shards_last_run": built,
            "reused_shards_last_run": reused,
            "elapsed_seconds_last_run": round(time.monotonic() - t0, 3),
            "completed_at": _dt.datetime.now().astimezone().isoformat(),
        }
        _atomic_write_json(cache_dir / MANIFEST_FILENAME, manifest)


# ---------------------------------------------------------------------------
# Helpers for coverage / manifest inspection
# ---------------------------------------------------------------------------

def load_coverage_summary(cache_dir: Path) -> dict[str, Any]:
    """Load the persisted ``coverage_summary.json`` from ``cache_dir``."""
    path = Path(cache_dir) / COVERAGE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Coverage summary not found: {path}. Run prepare_raw first.")
    return json.loads(path.read_text(encoding="utf-8"))


def list_available_years(cache_dir: Path, cohort: str = "equity") -> list[int]:
    """Return sorted calendar years with at least one complete day for ``cohort``."""
    cohort_l = cohort.lower()
    if cohort_l not in VALID_COHORTS:
        raise ValueError(f"Invalid cohort {cohort!r}; expected one of {VALID_COHORTS}")
    cov = load_coverage_summary(cache_dir)
    if cohort_l == "all":
        return [int(y) for y in cov.get("available_years", [])]
    key = f"{cohort_l}_complete_days"
    years: list[int] = []
    for y_str, info in cov.get("per_year", {}).items():
        if int(info.get(key, 0)) > 0:
            years.append(int(y_str))
    return sorted(years)


def _ensure_cache_ready(data_dir: Path, cache_dir: Path) -> dict[str, Any]:
    manifest_path = cache_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        prepare_raw(data_dir, cache_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        prepare_raw(data_dir, cache_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest


def _daily_ohlcv_from_7bar(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate ``[D, 7, 5]`` float32 regular bars into daily float32 arrays."""
    d_o = x[:, 0, 0]
    d_h = x[:, :, 1].max(axis=1)
    d_l = x[:, :, 2].min(axis=1)
    d_c = x[:, 6, 3]
    d_v = x[:, :, 4].sum(axis=1, dtype=np.float64).astype(np.float32)
    return d_o, d_h, d_l, d_c, d_v


def _compute_prior_stats(
    sym_dates: np.ndarray,
    sym_ohlcv: np.ndarray,
    prior_year: int,
) -> tuple[float, int]:
    """Compute ``(prior_turnover, prior_days)`` strictly over ``prior_year``."""
    p_start = prior_year * 10000 + 101
    p_end = prior_year * 10000 + 1231
    lo = int(np.searchsorted(sym_dates, p_start, side="left"))
    hi = int(np.searchsorted(sym_dates, p_end, side="right"))
    cnt = hi - lo
    if cnt <= 0:
        return float("nan"), 0
    sub = sym_ohlcv[lo:hi]
    # Compute typical turnover in float64 to avoid float32 overflow on liquid stocks.
    d_h = sub[:, :, 1].max(axis=1).astype(np.float64)
    d_l = sub[:, :, 2].min(axis=1).astype(np.float64)
    d_c = sub[:, 6, 3].astype(np.float64)
    d_v = sub[:, :, 4].sum(axis=1, dtype=np.float64)
    typ_turnover = ((d_h + d_l + d_c) / 3.0) * d_v
    med = float(np.median(typ_turnover))
    return med, int(cnt)


def _cohort_matches(entry_cohort: str, requested: str) -> bool:
    return requested == "all" or entry_cohort == requested


# ---------------------------------------------------------------------------
# Public API: load_panel
# ---------------------------------------------------------------------------

def load_panel(
    data_dir: Path,
    cache_dir: Path,
    year: int,
    tf: str,
    *,
    cohort: str = "equity",
    warmup_days: int = DEFAULT_WARMUP_DAYS,
    min_etf_sessions: int = DEFAULT_MIN_ETF_SESSIONS,
) -> dict[str, Any]:
    """Load an aligned wide OHLCV panel for ``year`` and timeframe ``tf``.

    Parameters
    ----------
    data_dir : Path
        Directory containing ``instruments_filtered.csv`` and hourly OHLCV CSVs.
    cache_dir : Path
        Persistent cache directory built by ``prepare_raw``.
    year : int
        Target calendar year (e.g. 2024).
    tf : str
        One of ``'1h'``, ``'2h'``, ``'1d'``, ``'1w'``.
    cohort : str, optional
        One of ``'equity'`` (default), ``'etf'``, ``'other'``, ``'all'``.
    warmup_days : int, optional
        Max preceding observed trading days included before ``year`` (default 250).
    min_etf_sessions : int, optional
        Minimum observed complete sessions (<= ``year`` end) for ``etf`` cohort
        inclusion (default 150).

    Returns
    -------
    dict
        Exact keys: ``o, h, l, c, v, dates, minutes, trade_start, symbols, isin,
        security, prior_turnover, prior_days, age, bench_o, bench_h, bench_l,
        bench_c``, plus optional ``lot_size`` when present in
        ``instruments_filtered.csv``.
    """
    data_dir = Path(data_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    tf_l = tf.strip().lower()
    if tf_l not in VALID_TIMEFRAMES:
        raise ValueError(f"Unsupported tf {tf!r}; expected one of {VALID_TIMEFRAMES}")
    cohort_l = cohort.strip().lower()
    if cohort_l not in VALID_COHORTS:
        raise ValueError(f"Unsupported cohort {cohort!r}; expected one of {VALID_COHORTS}")
    if warmup_days < 0:
        raise ValueError(f"warmup_days must be >= 0, got {warmup_days}")

    year = int(year)
    prior_year = year - 1
    year_start = year * 10000 + 101
    year_end = year * 10000 + 1231

    manifest = _ensure_cache_ready(data_dir, cache_dir)
    num_shards = int(manifest["num_shards"])
    has_lot_size = bool(manifest.get("has_lot_size", False))

    # ------------------------------------------------------------------
    # Pass 1: Stream shard metadata + year-1 slices only (tiny RAM).
    # Collect candidate symbols, prior_turnover/prior_days, and market dates.
    # ------------------------------------------------------------------
    candidates: list[dict[str, Any]] = []
    prior_dates_set: set[int] = set()
    year_dates_set: set[int] = set()
    bench_loc: tuple[int, int] | None = None

    for shard_idx in range(num_shards):
        sdir = _shard_dir(cache_dir, shard_idx)
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        offsets = np.load(sdir / "sym_offsets.npy", allow_pickle=False)
        s_dates = np.load(sdir / "dates.npy", allow_pickle=False)
        s_ohlcv = None  # Load lazily only if this shard has a candidate needing year-1 stats.

        for local_i, entry in enumerate(meta["symbols"]):
            if entry["is_benchmark"] and entry["complete_days"] > 0:
                bench_loc = (shard_idx, local_i)

            if not _cohort_matches(entry["cohort"], cohort_l):
                continue

            lo = int(offsets[local_i])
            hi = int(offsets[local_i + 1])
            if hi <= lo:
                continue

            sym_dates = s_dates[lo:hi]
            # Restrict strictly to <= year_end (zero future lookahead).
            hi_yr = int(np.searchsorted(sym_dates, year_end, side="right"))
            if hi_yr <= 0:
                continue

            if entry["cohort"] == "etf" and hi_yr < min_etf_sessions:
                continue

            sym_dates_le = sym_dates[:hi_yr]
            split_idx = int(np.searchsorted(sym_dates_le, year_start, side="left"))

            if s_ohlcv is None:
                s_ohlcv = np.load(sdir / "ohlcv.npy", allow_pickle=False)
            p_turnover, p_days = _compute_prior_stats(
                sym_dates_le, s_ohlcv[lo : lo + hi_yr], prior_year
            )

            candidates.append(
                {
                    "shard_idx": shard_idx,
                    "local_i": local_i,
                    "trading_symbol": entry["trading_symbol"],
                    "isin": entry["isin"],
                    "security_type": entry["security_type"],
                    "lot_size": int(entry.get("lot_size", 0)),
                    "prior_turnover": p_turnover,
                    "prior_days": p_days,
                    "has_target_year": split_idx < hi_yr,
                    "last_prior_date": int(sym_dates_le[split_idx - 1]) if split_idx > 0 else 0,
                }
            )
            if split_idx > 0:
                prior_dates_set.update(int(d) for d in sym_dates_le[:split_idx].tolist())
            if split_idx < hi_yr:
                year_dates_set.update(int(d) for d in sym_dates_le[split_idx:].tolist())

    if not year_dates_set:
        raise ValueError(
            f"No complete market sessions found for cohort={cohort_l!r} in year={year}"
        )

    # Keep symbols that either have prior_year history (preserving delisted marks)
    # or appear inside the warmup..year_end window.
    all_prior_sorted = sorted(prior_dates_set)
    warmup_list = (
        all_prior_sorted[-warmup_days:] if warmup_days > 0 else []
    )
    year_list = sorted(year_dates_set)
    market_dates_list = warmup_list + year_list
    market_dates = np.asarray(market_dates_list, dtype=np.int32)
    num_days = int(market_dates.size)
    warmup_count = len(warmup_list)
    warmup_start_date = int(market_dates[0])

    # Keep symbols with prior_year history (preserving delisted marks), target-year
    # bars, or any bar falling inside the warmup window (zero lookahead).
    selected: list[dict[str, Any]] = [
        c
        for c in candidates
        if c["prior_days"] > 0
        or c["has_target_year"]
        or c["last_prior_date"] >= warmup_start_date
    ]

    if not selected:
        raise ValueError(
            f"No symbols retained for cohort={cohort_l!r} in year={year}"
        )

    # Sort descending by known prior_turnover; lacking prior history sorts LAST.
    def _sort_key(c: dict[str, Any]) -> tuple[int, float, str, str]:
        if c["prior_days"] > 0 and math.isfinite(c["prior_turnover"]):
            return (0, -c["prior_turnover"], c["trading_symbol"], c["isin"])
        return (1, 0.0, c["trading_symbol"], c["isin"])

    selected.sort(key=_sort_key)

    n_sym = len(selected)
    symbols_arr = np.asarray([c["trading_symbol"] for c in selected], dtype=str)
    isin_arr = np.asarray([c["isin"] for c in selected], dtype=str)
    security_arr = np.asarray([c["security_type"] for c in selected], dtype=str)
    prior_turnover_arr = np.asarray(
        [c["prior_turnover"] for c in selected], dtype=np.float64
    )
    prior_days_arr = np.asarray([c["prior_days"] for c in selected], dtype=np.int32)
    lot_size_arr = (
        np.asarray([c["lot_size"] for c in selected], dtype=np.int32)
        if has_lot_size
        else None
    )

    # ------------------------------------------------------------------
    # Build output time axis & weekly buckets (no cross-year bars!)
    # ------------------------------------------------------------------
    if tf_l == "1h":
        t_len = num_days * BARS_PER_DAY
        out_dates = np.repeat(market_dates, BARS_PER_DAY).astype(np.int32)
        out_minutes = np.tile(np.asarray(REGULAR_MINUTES, dtype=np.int32), num_days)
        trade_start = int(warmup_count * BARS_PER_DAY)
        week_starts: np.ndarray | None = None
        week_ends: np.ndarray | None = None
    elif tf_l == "2h":
        bpd = len(TWO_HOUR_MINUTES)  # 4
        t_len = num_days * bpd
        out_dates = np.repeat(market_dates, bpd).astype(np.int32)
        out_minutes = np.tile(np.asarray(TWO_HOUR_MINUTES, dtype=np.int32), num_days)
        trade_start = int(warmup_count * bpd)
        week_starts = None
        week_ends = None
    elif tf_l == "1d":
        t_len = num_days
        out_dates = market_dates.copy()
        out_minutes = np.full(t_len, 555, dtype=np.int32)
        trade_start = int(warmup_count)
        week_starts = None
        week_ends = None
    else:  # "1w"
        # Group strictly by (calendar_year, iso_monday) -> NO cross-year bar.
        bucket_starts: list[int] = []
        bucket_ends: list[int] = []
        bucket_dates: list[int] = []
        prev_key: tuple[int, int] | None = None
        for idx, d_int in enumerate(market_dates_list):
            key = (d_int // 10000, _week_monday_int(d_int))
            if key != prev_key:
                if prev_key is not None:
                    bucket_ends.append(idx)
                bucket_starts.append(idx)
                # Actual interval start date = first observed session in this bucket.
                bucket_dates.append(d_int)
                prev_key = key
        if prev_key is not None:
            bucket_ends.append(num_days)
        week_starts = np.asarray(bucket_starts, dtype=np.int32)
        week_ends = np.asarray(bucket_ends, dtype=np.int32)
        out_dates = np.asarray(bucket_dates, dtype=np.int32)
        t_len = int(out_dates.size)
        out_minutes = np.full(t_len, 555, dtype=np.int32)
        trade_start = int(np.searchsorted(out_dates, year_start, side="left"))

    # Pre-allocate output panel arrays ONCE (NaN for absent, 0 for age).
    o_mat = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    h_mat = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    l_mat = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    c_mat = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    v_mat = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    age_mat = np.zeros((t_len, n_sym), dtype=np.int32)

    bench_o = np.full(t_len, np.nan, dtype=np.float32)
    bench_h = np.full(t_len, np.nan, dtype=np.float32)
    bench_l = np.full(t_len, np.nan, dtype=np.float32)
    bench_c = np.full(t_len, np.nan, dtype=np.float32)

    # Group selected columns by shard so each shard is read only once in Pass 2.
    shard_to_cols: dict[int, list[tuple[int, int]]] = {}
    for col_idx, c in enumerate(selected):
        shard_to_cols.setdefault(c["shard_idx"], []).append((c["local_i"], col_idx))

    needed_shards = set(shard_to_cols.keys())
    if bench_loc is not None:
        needed_shards.add(bench_loc[0])

    # Helper to scatter one symbol's [D, 7, 5] into 1-D arrays of length t_len.
    def _fill_target_from_symbol(
        sym_dates: np.ndarray,
        sym_ohlcv: np.ndarray,
        dst_o: np.ndarray,
        dst_h: np.ndarray,
        dst_l: np.ndarray,
        dst_c: np.ndarray,
        dst_v: np.ndarray | None,
    ) -> None:
        w_lo = int(np.searchsorted(sym_dates, warmup_start_date, side="left"))
        w_hi = int(np.searchsorted(sym_dates, year_end, side="right"))
        if w_hi <= w_lo:
            return
        sub_d = sym_dates[w_lo:w_hi]
        sub_x = sym_ohlcv[w_lo:w_hi]
        day_pos = np.searchsorted(market_dates, sub_d, side="left")

        if tf_l == "1h":
            row_idx = (day_pos[:, None] * BARS_PER_DAY + np.arange(BARS_PER_DAY)[None, :]).ravel()
            dst_o[row_idx] = sub_x[:, :, 0].ravel()
            dst_h[row_idx] = sub_x[:, :, 1].ravel()
            dst_l[row_idx] = sub_x[:, :, 2].ravel()
            dst_c[row_idx] = sub_x[:, :, 3].ravel()
            if dst_v is not None:
                dst_v[row_idx] = sub_x[:, :, 4].ravel()
        elif tf_l == "2h":
            bpd = 4
            n_sub = sub_x.shape[0]
            b_o = np.empty((n_sub, bpd), dtype=np.float32)
            b_h = np.empty((n_sub, bpd), dtype=np.float32)
            b_l = np.empty((n_sub, bpd), dtype=np.float32)
            b_c = np.empty((n_sub, bpd), dtype=np.float32)
            b_v = np.empty((n_sub, bpd), dtype=np.float32) if dst_v is not None else None
            for k, (s0, s1) in enumerate(TWO_HOUR_SLICES):
                blk = sub_x[:, s0:s1, :]
                b_o[:, k] = blk[:, 0, 0]
                b_h[:, k] = blk[:, :, 1].max(axis=1)
                b_l[:, k] = blk[:, :, 2].min(axis=1)
                b_c[:, k] = blk[:, -1, 3]
                if b_v is not None:
                    b_v[:, k] = blk[:, :, 4].sum(axis=1, dtype=np.float64).astype(np.float32)
            row_idx = (day_pos[:, None] * bpd + np.arange(bpd)[None, :]).ravel()
            dst_o[row_idx] = b_o.ravel()
            dst_h[row_idx] = b_h.ravel()
            dst_l[row_idx] = b_l.ravel()
            dst_c[row_idx] = b_c.ravel()
            if dst_v is not None and b_v is not None:
                dst_v[row_idx] = b_v.ravel()
        elif tf_l == "1d":
            d_o, d_h, d_l, d_c, d_v = _daily_ohlcv_from_7bar(sub_x)
            dst_o[day_pos] = d_o
            dst_h[day_pos] = d_h
            dst_l[day_pos] = d_l
            dst_c[day_pos] = d_c
            if dst_v is not None:
                dst_v[day_pos] = d_v
        else:  # "1w"
            assert week_starts is not None and week_ends is not None
            d_o, d_h, d_l, d_c, d_v = _daily_ohlcv_from_7bar(sub_x)
            # Assign each observed day_pos to its weekly bucket index.
            wk_idx = np.searchsorted(week_ends, day_pos, side="right")
            # Find runs of consecutive equal wk_idx (day_pos is strictly increasing).
            change = np.empty(wk_idx.size, dtype=bool)
            change[0] = True
            change[1:] = wk_idx[1:] != wk_idx[:-1]
            run_starts = np.flatnonzero(change)
            run_ends = np.append(run_starts[1:], wk_idx.size)
            for rs, re_ in zip(run_starts.tolist(), run_ends.tolist()):
                w = int(wk_idx[rs])
                dst_o[w] = d_o[rs]
                dst_h[w] = d_h[rs:re_].max()
                dst_l[w] = d_l[rs:re_].min()
                dst_c[w] = d_c[re_ - 1]
                if dst_v is not None:
                    dst_v[w] = np.float32(d_v[rs:re_].sum(dtype=np.float64))

    # ------------------------------------------------------------------
    # Pass 2: Stream needed shards once and fill output arrays in-place.
    # ------------------------------------------------------------------
    for shard_idx in sorted(needed_shards):
        sdir = _shard_dir(cache_dir, shard_idx)
        offsets = np.load(sdir / "sym_offsets.npy", allow_pickle=False)
        s_dates = np.load(sdir / "dates.npy", allow_pickle=False)
        s_ohlcv = np.load(sdir / "ohlcv.npy", allow_pickle=False)

        for local_i, col_idx in shard_to_cols.get(shard_idx, ()):
            lo = int(offsets[local_i])
            hi = int(offsets[local_i + 1])
            if hi <= lo:
                continue
            sym_dates = s_dates[lo:hi]
            sym_ohlcv = s_ohlcv[lo:hi]

            # Exact count of completed daily sessions strictly BEFORE each bar's date.
            age_mat[:, col_idx] = np.searchsorted(
                sym_dates, out_dates, side="left"
            ).astype(np.int32)

            _fill_target_from_symbol(
                sym_dates,
                sym_ohlcv,
                o_mat[:, col_idx],
                h_mat[:, col_idx],
                l_mat[:, col_idx],
                c_mat[:, col_idx],
                v_mat[:, col_idx],
            )

        if bench_loc is not None and bench_loc[0] == shard_idx:
            b_local = bench_loc[1]
            lo = int(offsets[b_local])
            hi = int(offsets[b_local + 1])
            if hi > lo:
                _fill_target_from_symbol(
                    s_dates[lo:hi],
                    s_ohlcv[lo:hi],
                    bench_o,
                    bench_h,
                    bench_l,
                    bench_c,
                    None,
                )

    result: dict[str, Any] = {
        "o": o_mat,
        "h": h_mat,
        "l": l_mat,
        "c": c_mat,
        "v": v_mat,
        "dates": out_dates,
        "minutes": out_minutes,
        "trade_start": int(trade_start),
        "symbols": symbols_arr,
        "isin": isin_arr,
        "security": security_arr,
        "prior_turnover": prior_turnover_arr,
        "prior_days": prior_days_arr,
        "age": age_mat,
        "bench_o": bench_o,
        "bench_h": bench_h,
        "bench_l": bench_l,
        "bench_c": bench_c,
    }
    if lot_size_arr is not None:
        result["lot_size"] = lot_size_arr
    return result


# ---------------------------------------------------------------------------
# Self-test (--self-test)
# ---------------------------------------------------------------------------

def _write_synthetic_csv(
    path: Path,
    rows: list[tuple[str, int, float, float, float, float, float]],
    *,
    separate_clock: bool = False,
    reverse: bool = False,
    tz_suffix: str = "+05:30",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seq = list(reversed(rows)) if reverse else list(rows)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if separate_clock:
            fh.write("date,clock,open,high,low,close,volume\n")
            for d_str, minute, o, h, l, c, v in seq:
                hh, mm = divmod(minute, 60)
                fh.write(f"{d_str},{hh:02d}:{mm:02d}:00,{o:.2f},{h:.2f},{l:.2f},{c:.2f},{v:.1f}\n")
        else:
            fh.write("timestamp,open,high,low,close,volume\n")
            for d_str, minute, o, h, l, c, v in seq:
                hh, mm = divmod(minute, 60)
                fh.write(f"{d_str}T{hh:02d}:{mm:02d}:00{tz_suffix},{o:.2f},{h:.2f},{l:.2f},{c:.2f},{v:.1f}\n")


def _make_full_day_rows(
    d_str: str,
    base_price: float,
    base_vol: float,
) -> list[tuple[str, int, float, float, float, float, float]]:
    out: list[tuple[str, int, float, float, float, float, float]] = []
    for k, m in enumerate(REGULAR_MINUTES):
        o = base_price + k * 1.0
        c = o + 0.5
        h = c + 1.0
        l = o - 0.5
        v = base_vol * (1.0 if k < 6 else 0.5)
        out.append((d_str, m, o, h, l, c, v))
    return out


def _trading_days_between(start: _dt.date, end: _dt.date) -> list[_dt.date]:
    days: list[_dt.date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur)
        cur += _dt.timedelta(days=1)
    return days


def _probe_real_workspace() -> None:
    """Read-only layout probe of sibling indian_data directory if present."""
    data_dir = Path(__file__).resolve().parent / "indian_data"
    if not data_dir.is_dir():
        print("[probe] indian_data directory not found alongside module; skipped.")
        return
    print(f"[probe] Inspecting real workspace (read-only): {data_dir}")
    inst_path = data_dir / INSTRUMENTS_FILENAME
    if inst_path.is_file():
        insts, excl, has_lot, _ = _load_instruments(data_dir)
        cohorts: dict[str, int] = {}
        secs: dict[str, int] = {}
        prefixes: dict[str, int] = {}
        for r in insts:
            cohorts[r["cohort"]] = cohorts.get(r["cohort"], 0) + 1
            secs[r["security_type"]] = secs.get(r["security_type"], 0) + 1
            p3 = r["isin"][:3]
            prefixes[p3] = prefixes.get(p3, 0) + 1
        print(
            f"[probe] instruments_filtered.csv: retained={len(insts)} excluded={len(excl)} "
            f"has_lot_size={has_lot} cohorts={cohorts} security={secs} prefix={prefixes}"
        )
    else:
        print(f"[probe] Missing {inst_path}")
        return

    subdirs = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    print(f"[probe] subdirs={subdirs[:20]}")

    csvs = _discover_csv_files(data_dir, data_dir / "__nonexistent_cache__")
    print(f"[probe] discovered_csvs={len(csvs)}")
    if csvs:
        sample = csvs[0]
        print(f"[probe] sample_csv={sample.relative_to(data_dir)}")
        with open(sample, "r", encoding="utf-8-sig", newline="") as fh:
            for i in range(4):
                line = fh.readline()
                if not line:
                    break
                print(f"[probe]   line[{i}]: {line.rstrip()}")
        matched, unref, dups = _match_csvs_to_instruments(insts, csvs, data_dir)
        print(
            f"[probe] matched={len(matched)}/{len(insts)} "
            f"unreferenced={len(unref)} duplicate_matches={len(dups)}"
        )
        # Smoke parse the first matched CSV + NIFTYBEES without caching.
        for label, key_sym in (("first_matched", None), ("NIFTYBEES", BENCHMARK_SYMBOL)):
            target_path: Path | None = None
            target_sym = ""
            for r in insts:
                if key_sym is None and r["isin"] in matched:
                    target_path = matched[r["isin"]]
                    target_sym = r["trading_symbol"]
                    break
                if key_sym is not None and r["trading_symbol"] == key_sym and r["isin"] in matched:
                    target_path = matched[r["isin"]]
                    target_sym = r["trading_symbol"]
                    break
            if target_path is not None:
                d_arr, x_arr, st = _parse_symbol_csv(target_path)
                d_min = int(d_arr[0]) if d_arr.size else None
                d_max = int(d_arr[-1]) if d_arr.size else None
                print(
                    f"[probe] parse({label}={target_sym}): complete_days={d_arr.size} "
                    f"range={d_min}..{d_max} raw_rows={st['raw_rows_read']} "
                    f"non_reg={st['dropped_non_regular_bars']} zero_v={st['dropped_zero_volume_bars']} "
                    f"bad_px={st['dropped_malformed_price_or_ohlc_bars']} "
                    f"inc_days={st['incomplete_symbol_days_dropped']} "
                    f"dup_exact={st['deduplicated_exact_bars']} dup_conf={st['dropped_duplicate_conflict_bars']}"
                )


def _run_self_test() -> None:
    print("[self-test] Starting synthetic verification suite...")
    expected_keys_no_lot = {
        "o", "h", "l", "c", "v",
        "dates", "minutes", "trade_start",
        "symbols", "isin", "security",
        "prior_turnover", "prior_days", "age",
        "bench_o", "bench_h", "bench_l", "bench_c",
    }

    with tempfile.TemporaryDirectory(prefix="ict_wide_test_") as td:
        root = Path(td)
        data_dir = root / "data"
        cache_dir = root / "cache"
        csv_dir = data_dir / "NSE"
        csv_dir.mkdir(parents=True, exist_ok=True)

        # Build ~265 trading days in 2024 (to test 250-day warmup cap) + Jan 2025.
        days_2024 = _trading_days_between(_dt.date(2024, 1, 1), _dt.date(2024, 12, 31))
        days_2025 = _trading_days_between(_dt.date(2025, 1, 1), _dt.date(2025, 1, 17))
        assert len(days_2024) > 250

        # Ensure cross-year week exists: 2024-12-30 (Mon), 2024-12-31 (Tue), 2025-01-01 (Wed)
        assert _dt.date(2024, 12, 30) in days_2024
        assert _dt.date(2024, 12, 31) in days_2024
        assert _dt.date(2025, 1, 1) in days_2025

        # Write instruments_filtered.csv covering all cohorts + fake test row.
        inst_rows = [
            ("HIGHLIQ", "HIGH LIQUID LTD", "INE000A01010", "NSE_EQ|INE000A01010", "EQ", "NORMAL", "NSE"),
            ("LOWLIQ", "LOW LIQUID LTD", "INE000B01018", "NSE_EQ|INE000B01018", "EQ", "NORMAL", "NSE"),
            ("NEWIPO", "NEW IPO LTD", "INE000C01016", "NSE_EQ|INE000C01016", "EQ", "IPO", "NSE"),
            ("PCADEL", "PCA DELIST LTD", "INE000D01014", "NSE_EQ|INE000D01014", "EQ", "PCA", "NSE"),
            ("NIFTYBEES", "NIPPON NIFTY BEES", "INF204KB14I2", "NSE_EQ|INF204KB14I2", "EQ", "NORMAL", "NSE"),
            ("SHORTETF", "SHORT ETF FUND", "INF204KB1999", "NSE_EQ|INF204KB1999", "EQ", "NORMAL", "NSE"),
            ("PARTLY", "PARTLY PAID", "IN9000E01012", "NSE_EQ|IN9000E01012", "EQ", "NORMAL", "NSE"),
            ("TESTEQ", "TEST FAKE STOCK", "INE999Z99999", "NSE_EQ|INE999Z99999", "EQ", "NORMAL", "NSE"),
        ]
        with open(data_dir / INSTRUMENTS_FILENAME, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["trading_symbol", "name", "isin", "instrument_key", "instrument_type", "security_type", "exchange"])
            w.writerows(inst_rows)

        # HIGHLIQ: full 2024 + 2025, reverse-ordered timestamp CSV, plus injected junk:
        #   - 2024-06-03 missing 11:15 bar (incomplete -> dropped)
        #   - 2024-06-04 zero volume on 10:15 (dropped -> incomplete day)
        #   - 2024-06-05 malformed high<low on 12:15 (dropped -> incomplete day)
        #   - 2024-06-06 conflicting duplicate on 09:15 (dropped -> incomplete day)
        #   - 2024-06-07 exact duplicate on 09:15 + extra 15:30 off-session bar (kept!)
        high_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024 + days_2025:
            ds = dt.isoformat()
            # Keep 2024 price/vol constant at 1000 / 10000 for exact prior_turnover check,
            # and bump 2025 hugely to prove target-year data NEVER leaks into prior_turnover!
            bp = 1000.0 if dt.year == 2024 else 9999.0
            bv = 10000.0 if dt.year == 2024 else 999999.0
            day_r = _make_full_day_rows(ds, bp, bv)
            if ds == "2024-06-03":
                day_r = [r for r in day_r if r[1] != 675]
            elif ds == "2024-06-04":
                day_r = [(r[0], r[1], r[2], r[3], r[4], r[5], 0.0 if r[1] == 615 else r[6]) for r in day_r]
            elif ds == "2024-06-05":
                day_r = [(r[0], r[1], r[2], 1.0 if r[1] == 735 else r[3], r[4], r[5], r[6]) for r in day_r]
            elif ds == "2024-06-06":
                bad_dup = (ds, 555, day_r[0][2] + 5.0, day_r[0][3] + 5.0, day_r[0][4] + 5.0, day_r[0][5] + 5.0, day_r[0][6])
                day_r.append(bad_dup)
            elif ds == "2024-06-07":
                day_r.append(day_r[0])  # exact duplicate
                day_r.append((ds, 930, bp, bp + 1, bp - 1, bp, 500.0))  # 15:30 off-session
            high_rows.extend(day_r)
        _write_synthetic_csv(csv_dir / "HIGHLIQ.csv", high_rows, reverse=True)

        # LOWLIQ: separate date + clock columns, lower turnover than HIGHLIQ.
        low_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024 + days_2025:
            low_rows.extend(_make_full_day_rows(dt.isoformat(), 100.0, 500.0))
        _write_synthetic_csv(csv_dir / "LOWLIQ_1h.csv", low_rows, separate_clock=True)

        # NEWIPO: starts 2025-01-08 (no prior history -> sorted last, age gated).
        ipo_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2025:
            if dt >= _dt.date(2025, 1, 8):
                ipo_rows.extend(_make_full_day_rows(dt.isoformat(), 50.0, 2000.0))
        _write_synthetic_csv(csv_dir / "NSE_EQ_INE000C01016.csv", ipo_rows)

        # PCADEL: full 2024 + delists after 2025-01-06 (truthful NaNs afterwards).
        pca_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024 + days_2025:
            if dt <= _dt.date(2025, 1, 6):
                pca_rows.extend(_make_full_day_rows(dt.isoformat(), 250.0, 1000.0))
        _write_synthetic_csv(csv_dir / "PCADEL.csv", pca_rows)

        # NIFTYBEES benchmark (>200 days) + SHORTETF (<150 days).
        bench_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024 + days_2025:
            bench_rows.extend(_make_full_day_rows(dt.isoformat(), 200.0, 50000.0))
        _write_synthetic_csv(csv_dir / "NIFTYBEES.csv", bench_rows)

        short_etf_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024[-40:] + days_2025:
            short_etf_rows.extend(_make_full_day_rows(dt.isoformat(), 150.0, 1000.0))
        _write_synthetic_csv(csv_dir / "SHORTETF.csv", short_etf_rows)

        partly_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2024[-100:] + days_2025:
            partly_rows.extend(_make_full_day_rows(dt.isoformat(), 80.0, 300.0))
        _write_synthetic_csv(csv_dir / "PARTLY.csv", partly_rows)

        fake_rows: list[tuple[str, int, float, float, float, float, float]] = []
        for dt in days_2025:
            fake_rows.extend(_make_full_day_rows(dt.isoformat(), 10.0, 100.0))
        _write_synthetic_csv(csv_dir / "TESTEQ.csv", fake_rows)

        # 1) prepare_raw + coverage summary
        prepare_raw(data_dir, cache_dir)
        cov = load_coverage_summary(cache_dir)
        assert cov["instruments_retained"] == 7, cov
        assert cov["instruments_excluded_test_fake_or_dup"] == 1, cov
        assert cov["instruments_by_cohort"] == {"equity": 4, "etf": 2, "other": 1}, cov["instruments_by_cohort"]
        assert cov["bar_stats"]["incomplete_symbol_days_dropped"] == 4, cov["bar_stats"]
        assert cov["bar_stats"]["deduplicated_exact_bars"] == 1, cov["bar_stats"]
        assert cov["bar_stats"]["dropped_non_regular_bars"] == 1, cov["bar_stats"]
        assert cov["bar_stats"]["dropped_zero_volume_bars"] == 1, cov["bar_stats"]
        assert cov["bar_stats"]["dropped_malformed_price_or_ohlc_bars"] == 1, cov["bar_stats"]
        assert cov["bar_stats"]["dropped_duplicate_conflict_bars"] == 1, cov["bar_stats"]
        assert cov["benchmark"]["found"] is True

        # 2) Verify resume after removing shard commit marker
        shard0_meta = _shard_dir(cache_dir, 0) / "meta.json"
        shard0_meta.unlink()
        prepare_raw(data_dir, cache_dir)
        manifest = json.loads((cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["built_shards_last_run"] == 1

        # Verify idempotent no-op re-run
        prepare_raw(data_dir, cache_dir)
        manifest2 = json.loads((cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest2["built_shards_last_run"] == 0

        # 3) Test 1h panel
        p1h = load_panel(data_dir, cache_dir, 2025, "1h")
        assert set(p1h.keys()) == expected_keys_no_lot
        assert list(p1h["symbols"]) == ["HIGHLIQ", "PCADEL", "LOWLIQ", "NEWIPO"]
        assert list(p1h["security"]) == ["NORMAL", "PCA", "NORMAL", "IPO"]
        assert p1h["o"].dtype == np.float32
        assert p1h["dates"].dtype == np.int32
        assert p1h["minutes"].dtype == np.int32
        assert p1h["age"].dtype == np.int32
        assert p1h["prior_days"].dtype == np.int32
        assert isinstance(p1h["trade_start"], int)
        assert np.all(np.diff(p1h["dates"]) >= 0)
        assert list(np.unique(p1h["minutes"])) == list(REGULAR_MINUTES)
        assert p1h["dates"][p1h["trade_start"]] == 20250101
        assert p1h["dates"][p1h["trade_start"] - 1] == 20241231
        # Warmup capped at 250 days
        assert p1h["trade_start"] == 250 * 7
        # Exact prior_turnover check for HIGHLIQ (strictly 2024 data: bp=1000, bv=10000)
        ex_day_h = 1007.5
        ex_day_l = 999.5
        ex_day_c = 1006.5
        ex_day_v = 10000.0 * 6.5
        ex_typ_turn = ((ex_day_h + ex_day_l + ex_day_c) / 3.0) * ex_day_v
        assert math.isclose(p1h["prior_turnover"][0], ex_typ_turn, rel_tol=1e-5)
        assert int(p1h["prior_days"][0]) == len(days_2024) - 4  # 4 dropped bad days in 2024
        assert int(p1h["prior_days"][3]) == 0
        assert math.isnan(p1h["prior_turnover"][3])

        # Verify dropped days are NaN for HIGHLIQ in 2024
        for bad_d in (20240603, 20240604, 20240605, 20240606):
            mask = p1h["dates"] == bad_d
            assert mask.sum() == 7
            assert np.all(np.isnan(p1h["c"][mask, 0]))
        # Verify 2024-06-07 was retained cleanly
        mask_ok = p1h["dates"] == 20240607
        assert np.all(np.isfinite(p1h["c"][mask_ok, 0]))

        # Verify 15:15 partial candle values on 2025-01-02 for HIGHLIQ
        m_1515 = (p1h["dates"] == 20250102) & (p1h["minutes"] == 915)
        assert int(m_1515.sum()) == 1
        assert math.isclose(float(p1h["o"][m_1515, 0][0]), 9999.0 + 6.0, rel_tol=1e-5)
        assert math.isclose(float(p1h["v"][m_1515, 0][0]), 999999.0 * 0.5, rel_tol=1e-5)

        # Verify age: zero lookahead, counts full raw history before dates[t]
        t_ipo_first = int(np.flatnonzero(p1h["dates"] == 20250108)[0])
        t_ipo_second = int(np.flatnonzero(p1h["dates"] == 20250109)[0])
        assert p1h["age"][t_ipo_first, 3] == 0
        assert p1h["age"][t_ipo_first + 6, 3] == 0  # still 0 during first day!
        assert p1h["age"][t_ipo_second, 3] == 1
        # HIGHLIQ had >250 prior days in 2024, so age at row 0 (> warmup start) is > 0
        assert p1h["age"][0, 0] > 0

        # Verify PCA delisting leaves NaNs truthfully after 2025-01-06
        assert np.all(np.isfinite(p1h["c"][p1h["dates"] == 20250106, 1]))
        assert np.all(np.isnan(p1h["c"][p1h["dates"] == 20250107, 1]))

        # Verify NIFTYBEES benchmark alignment
        assert np.all(np.isfinite(p1h["bench_c"]))
        assert math.isclose(float(p1h["bench_c"][m_1515][0]), 206.5, rel_tol=1e-5)

        # 4) Test 2h panel
        p2h = load_panel(data_dir, cache_dir, 2025, "2h")
        assert set(p2h.keys()) == expected_keys_no_lot
        assert list(np.unique(p2h["minutes"])) == list(TWO_HOUR_MINUTES)
        assert p2h["trade_start"] == 250 * 4
        m2_0915 = (p2h["dates"] == 20250102) & (p2h["minutes"] == 555)
        m2_1515 = (p2h["dates"] == 20250102) & (p2h["minutes"] == 915)
        assert math.isclose(float(p2h["o"][m2_0915, 0][0]), 9999.0, rel_tol=1e-5)
        assert math.isclose(float(p2h["c"][m2_0915, 0][0]), 10000.5, rel_tol=1e-5)
        assert math.isclose(float(p2h["v"][m2_0915, 0][0]), 999999.0 * 2.0, rel_tol=1e-5)
        assert math.isclose(float(p2h["v"][m2_1515, 0][0]), 999999.0 * 0.5, rel_tol=1e-5)

        # 5) Test 1d panel
        p1d = load_panel(data_dir, cache_dir, 2025, "1d")
        assert set(p1d.keys()) == expected_keys_no_lot
        assert list(np.unique(p1d["minutes"])) == [555]
        assert p1d["trade_start"] == 250
        md = p1d["dates"] == 20250102
        assert math.isclose(float(p1d["o"][md, 0][0]), 9999.0, rel_tol=1e-5)
        assert math.isclose(float(p1d["h"][md, 0][0]), 10006.5, rel_tol=1e-5)
        assert math.isclose(float(p1d["l"][md, 0][0]), 9998.5, rel_tol=1e-5)
        assert math.isclose(float(p1d["c"][md, 0][0]), 10005.5, rel_tol=1e-5)
        assert math.isclose(float(p1d["v"][md, 0][0]), 999999.0 * 6.5, rel_tol=1e-5)

        # 6) Test 1w panel (no cross-year bar, actual interval start date!)
        p1w = load_panel(data_dir, cache_dir, 2025, "1w")
        assert set(p1w.keys()) == expected_keys_no_lot
        assert list(np.unique(p1w["minutes"])) == [555]
        ts = p1w["trade_start"]
        assert int(p1w["dates"][ts - 1]) == 20241230  # Mon+Tue of cross-year week stayed in 2024!
        assert int(p1w["dates"][ts]) == 20250101      # Wed+Thu+Fri started at actual 2025-01-01!
        # Volume of 20241230 weekly bar = 2 days (Mon + Tue), NOT 5 days!
        assert math.isclose(float(p1w["v"][ts - 1, 0]), 2.0 * 10000.0 * 6.5, rel_tol=1e-5)
        # Volume of 20250101 weekly bar = 3 days (Wed + Thu + Fri)!
        assert math.isclose(float(p1w["v"][ts, 0]), 3.0 * 999999.0 * 6.5, rel_tol=1e-5)
        # Verify age strictly matches completed sessions before bucket start date
        idx_20250101_1d = int(np.flatnonzero(p1d["dates"] == 20250101)[0])
        assert p1w["age"][ts, 0] == p1d["age"][idx_20250101_1d, 0]

        # 7) Test ETF cohort separation (>=150 sessions) & other cohort
        petf = load_panel(data_dir, cache_dir, 2025, "1d", cohort="etf")
        assert list(petf["symbols"]) == ["NIFTYBEES"]
        poth = load_panel(data_dir, cache_dir, 2025, "1d", cohort="other")
        assert list(poth["symbols"]) == ["PARTLY"]

        # 8) Optional lot_size column test
        data_lot = root / "data_lot"
        cache_lot = root / "cache_lot"
        (data_lot / "NSE").mkdir(parents=True, exist_ok=True)
        with open(data_lot / INSTRUMENTS_FILENAME, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["trading_symbol", "name", "isin", "instrument_key", "instrument_type", "security_type", "exchange", "lot_size"])
            w.writerow(["AAA", "AAA LTD", "INE111A01010", "NSE_EQ|INE111A01010", "EQ", "NORMAL", "NSE", "25"])
        _write_synthetic_csv(
            data_lot / "NSE" / "AAA.csv",
            _make_full_day_rows("2025-01-02", 100.0, 500.0),
        )
        plot = load_panel(data_lot, cache_lot, 2025, "1d")
        assert "lot_size" in plot
        assert list(plot["lot_size"]) == [25]

    print("[self-test] ALL synthetic checks PASSED.")
    _probe_real_workspace()


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        _run_self_test()
    else:
        print("Usage: python -u indian_ict_wide_data.py --self-test")
