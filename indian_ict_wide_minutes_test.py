#!/usr/bin/env python3
"""Focused real-NSE higher-resolution (1m / 5m / 1h) causal ICT/SMC test runner.

Reads already-downloaded Upstox 1-minute partitioned ``*.csv.gz`` files under
``<out>/upstox_1m/<SYMBOL>/`` (no network access, no authentication, never
touches the live collector). Reuses ``indian_ict_wide_signals`` feature and
signal builders, ``indian_joint_engine.simulate``, and packing/metrics helpers
from ``indian_ict_wide_run``.

Key disclosures & constraints:
- 1-minute NSE cash-equity OHLCV is NOT sub-minute, NOT CME/ES/NQ futures,
  and NOT FX. No canonical ICT Silver Bullet claim is made (``silver_bullet_nse``
  is intentionally excluded).
- ``NIFTYBEES`` is used strictly as aligned benchmark context and excluded from
  all tradable cash-equity positions.
- Intraday shorting is modeled as theoretically available with full-notional
  collateral reservation and mandatory 15:15 IST square-off; borrow, circuit,
  and ban restrictions are not evidenced locally.
- Coverage is bounded to the collector basket and downloaded partitions only;
  there is NO independent out-of-sample holdout.
- ``1h`` bars anchored at 09:15 IST are coarse: the final bar (15:15-15:30 IST)
  is a 15-minute partial candle, and bar-native feature windows (ATR14, 2L2R
  swings, 3-candle FVG, 20-bar Turtle Soup) operate natively per timeframe
  while session bounds (09:15-15:30 IST), square-off (15:15 IST), limit expiry
  minutes, and holding timeout minutes are matched in clock time.
- Incomplete sessions (<375 valid 1-minute bars in 09:15..15:29 IST) are
  strictly excluded without fabricating missing minutes; true calendar gaps
  are preserved.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date as _date, datetime, timedelta, timezone
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import indian_ict_wide_run as wide_run
import indian_ict_wide_signals as wide_sig
import indian_joint_engine as engine


# ---------------------------------------------------------------------------
# Constants & fixed prechosen configuration
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "1.0.0"
IST_TZ = timezone(timedelta(hours=5, minutes=30))

BENCHMARK_SYMBOL = "NIFTYBEES"
COLLECTOR_BASKET: Tuple[str, ...] = (
    "NIFTYBEES",
    "RELIANCE",
    "SBIN",
    "TCS",
    "SUNPHARMA",
    "BHARTIARTL",
    "ITC",
    "HDFCBANK",
    "CROMPTON",
    "DEEPAKNTR",
)
CASH_EQUITY_BASKET: Tuple[str, ...] = tuple(
    s for s in COLLECTOR_BASKET if s != BENCHMARK_SYMBOL
)

REQUIRED_COLUMNS: Tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")

SESSION_START_MIN = 555   # 09:15 IST
SESSION_CLOSE_MIN = 930   # 15:30 IST (exclusive; last 1m bar starts 15:29 = 929)
SQUAREOFF_MIN = int(engine.INTRADAY_SQUAREOFF_MINUTE)  # 915 = 15:15 IST
BARS_1M = SESSION_CLOSE_MIN - SESSION_START_MIN        # 375
BARS_5M = BARS_1M // 5                                 # 75
BARS_1H = 7

MINUTES_1M = np.arange(SESSION_START_MIN, SESSION_CLOSE_MIN, 1, dtype=np.int32)
MINUTES_5M = np.arange(SESSION_START_MIN, SESSION_CLOSE_MIN, 5, dtype=np.int32)
MINUTES_1H = np.array((555, 615, 675, 735, 795, 855, 915), dtype=np.int32)
SLICES_1H: Tuple[Tuple[int, int], ...] = (
    (0, 60),
    (60, 120),
    (120, 180),
    (180, 240),
    (240, 300),
    (300, 360),
    (360, 375),
)

TIMEFRAMES: Tuple[str, ...] = ("1m", "5m", "1h")
TF_BAR_MINUTES: Dict[str, int] = {"1m": 1, "5m": 5, "1h": 60}
TF_BARS_PER_DAY: Dict[str, int] = {"1m": BARS_1M, "5m": BARS_5M, "1h": BARS_1H}

# 4 already-implemented causal families (all verified free of int16 bar-index overflow).
ALLOWED_STRATEGIES: Tuple[str, ...] = ("fvg_retest", "mss", "turtle_soup", "amd_session")
FIXED_PROFILE = 0  # Prechosen baseline profile; no profile sweeping.

SIDE_MODES: Tuple[int, ...] = (0, 1, 2)  # 0=long, 1=short (theoretical), 2=long_short
SIDE_LABELS: Dict[int, str] = {0: "long", 1: "short", 2: "long_short"}

DEFAULT_COSTS_BPS: Tuple[float, ...] = (5.0, 10.0, 20.0)
DEFAULT_HOLD_MINUTES: Tuple[int, ...] = (0, 120)  # 0 = canonical 15:15 IST square-off
DEFAULT_LIMIT_EXPIRY_MINUTES = 180  # Matches indian_ict_wide_run 1h entry_expiry=3 (3h)
DEFAULT_TP1_R = 2.0
DEFAULT_RISK = 0.005
DEFAULT_PARTICIPATION = 0.0  # Uncapped across TFs to avoid 1m vs 1h bar-volume distortion
DEFAULT_SLOTS = 10
DEFAULT_MAX_WEIGHT = 0.15
DEFAULT_MAX_NEW_DAY = 5
DEFAULT_WARMUP_SESSIONS = 20
SMOKE_WEEK_SESSIONS = 5
SMOKE_STOCK_COUNT = 2
SMOKE_STRATEGY = "fvg_retest"
SMOKE_SIDE_MODE = 2
SMOKE_COST_BPS = 10.0
SMOKE_HOLD_MINUTES = 0

PARTITION_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv\.gz$")
STOP_EVENT = threading.Event()

DISCLOSURES: Tuple[str, ...] = (
    "1m NSE cash-equity OHLCV is NOT sub-minute, NOT CME/ES/NQ futures, and NOT FX.",
    "No canonical ICT Silver Bullet claim; silver_bullet_nse is excluded.",
    "NIFTYBEES is used strictly for aligned benchmark features and excluded from equity positions.",
    "Intraday shorting is theoretical with full-notional collateral reservation and 15:15 IST square-off; borrow/circuit/ban restrictions are not evidenced locally.",
    "Bounded coverage (collector basket and downloaded partitions only); NO independent out-of-sample holdout.",
    "1h bars are coarse (15:15-15:30 IST is a 15m partial candle; amd_session acc_end=615 covers through 11:14 IST on 1h vs 10:15 IST on 1m and 10:19 IST on 5m).",
    "Bar-native signal windows (atr14, 2L2R swings, 3-bar FVG, 20-bar Turtle Soup) are evaluated natively per timeframe while clock-time bounds, square-off, limit expiry, and hold timeout are matched in minutes.",
    "Incomplete sessions (<375 valid 1m bars in 09:15-15:29 IST) are excluded without fabricating minutes; true calendar gaps are preserved.",
    "Default participation=0.0 avoids distorting 1m vs 1h sizing via bar-level vavg; fees and slippage bps per side match indian_joint_engine.",
)


# ---------------------------------------------------------------------------
# Signals & utilities
# ---------------------------------------------------------------------------

def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        STOP_EVENT.set()
        print(f"\n[signal {signum}] Stop requested; checkpointing cleanly...", flush=True)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handler)
            except Exception:
                pass


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_deadline_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _deadline_reached(deadline_utc: Optional[datetime], reserve_sec: float = 15.0) -> bool:
    if STOP_EVENT.is_set():
        return True
    if deadline_utc is None:
        return False
    return (deadline_utc - _utc_now()).total_seconds() <= reserve_sec


def _date_to_int(d: _date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def _int_to_iso(ymd: int) -> str:
    y = int(ymd // 10000)
    m = int((ymd // 100) % 100)
    d = int(ymd % 100)
    return f"{y:04d}-{m:02d}-{d:02d}"


def _parse_timestamp_ist(raw: str) -> Optional[Tuple[int, int]]:
    """Parse ISO-8601 timestamp into (YYYYMMDD int, minute_of_day IST int)."""
    s = raw.strip()
    # Fast path for canonical Upstox IST strings: YYYY-MM-DDTHH:MM:00+05:30
    if (
        len(s) == 25
        and s[4] == "-"
        and s[7] == "-"
        and s[10] in ("T", " ")
        and s[13] == ":"
        and s[16] == ":"
        and s[19:] == "+05:30"
    ):
        try:
            ymd = int(s[0:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])
            hh = int(s[11:13])
            mm = int(s[14:16])
            if 0 <= hh < 24 and 0 <= mm < 60:
                return ymd, hh * 60 + mm
        except ValueError:
            return None
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(IST_TZ)
    return dt.year * 10000 + dt.month * 100 + dt.day, dt.hour * 60 + dt.minute


def _safe_float(x: Any) -> Optional[float]:
    return wide_run._safe_float(x)


def _canonical_json(obj: Any) -> str:
    return wide_run._canonical_json(obj)


def _sha256_text(text: str) -> str:
    return wide_run._sha256_text(text)


def _atomic_write_text(path: Path, text: str) -> None:
    wide_run._atomic_write_text(path, text)


def _atomic_write_json(path: Path, payload: Any) -> None:
    wide_run._atomic_write_json(path, payload)


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Partition discovery & strict 1-minute session loader (no fabrication)
# ---------------------------------------------------------------------------

def _list_symbol_partitions(
    raw_dir: Path,
    symbol: str,
    first_cutoff: Optional[int],
    last_cutoff: Optional[int],
) -> List[Tuple[Path, Optional[int], Optional[int]]]:
    """Return completed ``*.csv.gz`` partitions overlapping optional date cutoffs."""
    sym_dir = raw_dir / symbol
    if not sym_dir.exists() or not sym_dir.is_dir():
        return []
    out: List[Tuple[Path, Optional[int], Optional[int]]] = []
    for p in sorted(sym_dir.glob("*.csv.gz")):
        if not p.is_file():
            continue
        m = PARTITION_RE.match(p.name)
        p_start: Optional[int] = None
        p_end: Optional[int] = None
        if m:
            p_start = _date_to_int(_date.fromisoformat(m.group(1)))
            p_end = _date_to_int(_date.fromisoformat(m.group(2)))
            if first_cutoff is not None and p_end < first_cutoff:
                continue
            if last_cutoff is not None and p_start > last_cutoff:
                continue
        out.append((p, p_start, p_end))
    return out


def _discover_years(
    raw_dir: Path,
    symbols: Sequence[str],
    first_cutoff: Optional[int],
    last_cutoff: Optional[int],
) -> List[int]:
    years: set[int] = set()
    for sym in symbols:
        for _p, ps, pe in _list_symbol_partitions(raw_dir, sym, first_cutoff, last_cutoff):
            if ps is not None and pe is not None:
                for y in range(ps // 10000, pe // 10000 + 1):
                    years.add(y)
    return sorted(years)


def _load_symbol_year_1m(
    raw_dir: Path,
    symbol: str,
    year: int,
    first_cutoff: Optional[int],
    last_cutoff: Optional[int],
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Load and validate all 1-minute sessions for one ``(symbol, year)``.

    Returns:
      - ``complete_days``: mapping ``YYYYMMDD -> ndarray[375, 5] float32``
        containing ONLY strictly complete (375/375 valid bars) NSE regular
        sessions (09:15..15:29 IST). Incomplete sessions are NEVER fabricated.
      - ``stats``: detailed coverage & data-quality counters for this symbol-year.
    """
    yr_first = year * 10000 + 101
    yr_last = year * 10000 + 1231
    eff_first = max(yr_first, first_cutoff) if first_cutoff is not None else yr_first
    eff_last = min(yr_last, last_cutoff) if last_cutoff is not None else yr_last

    parts = _list_symbol_partitions(raw_dir, symbol, eff_first, eff_last)
    raw_rows = 0
    off_session_rows = 0
    invalid_rows = 0
    dup_rows = 0
    read_errors: List[str] = []
    has_oi_col = False

    day_data: Dict[int, np.ndarray] = {}
    day_mask: Dict[int, np.ndarray] = {}

    for path, _ps, _pe in parts:
        try:
            with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                if reader.fieldnames is None:
                    read_errors.append(f"{path.name}: empty header")
                    continue
                cols = {c.strip().lower(): c for c in reader.fieldnames}
                missing = [c for c in REQUIRED_COLUMNS if c not in cols]
                if missing:
                    read_errors.append(f"{path.name}: missing columns {','.join(missing)}")
                    continue
                if "open_interest" in cols:
                    has_oi_col = True

                c_ts = cols["timestamp"]
                c_o = cols["open"]
                c_h = cols["high"]
                c_l = cols["low"]
                c_c = cols["close"]
                c_v = cols["volume"]

                for row in reader:
                    raw_rows += 1
                    ts_parsed = _parse_timestamp_ist(row[c_ts])
                    if ts_parsed is None:
                        invalid_rows += 1
                        continue
                    ymd, mod = ts_parsed
                    if ymd < eff_first or ymd > eff_last:
                        continue
                    if mod < SESSION_START_MIN or mod >= SESSION_CLOSE_MIN:
                        off_session_rows += 1
                        continue

                    try:
                        ov = float(row[c_o])
                        hv = float(row[c_h])
                        lv = float(row[c_l])
                        cv = float(row[c_c])
                        vv = float(row[c_v])
                    except (TypeError, ValueError):
                        invalid_rows += 1
                        continue

                    if not (
                        math.isfinite(ov)
                        and math.isfinite(hv)
                        and math.isfinite(lv)
                        and math.isfinite(cv)
                        and math.isfinite(vv)
                    ):
                        invalid_rows += 1
                        continue
                    if ov <= 0.0 or hv <= 0.0 or lv <= 0.0 or cv <= 0.0 or vv < 0.0:
                        invalid_rows += 1
                        continue
                    tol = 1e-5 * max(hv, 1.0)
                    if hv < lv or hv + tol < max(ov, cv) or lv - tol > min(ov, cv):
                        invalid_rows += 1
                        continue

                    slot = mod - SESSION_START_MIN
                    arr = day_data.get(ymd)
                    if arr is None:
                        arr = np.full((BARS_1M, 5), np.nan, dtype=np.float32)
                        msk = np.zeros(BARS_1M, dtype=bool)
                        day_data[ymd] = arr
                        day_mask[ymd] = msk
                    else:
                        msk = day_mask[ymd]

                    if msk[slot]:
                        dup_rows += 1
                        continue
                    arr[slot, 0] = np.float32(ov)
                    arr[slot, 1] = np.float32(hv)
                    arr[slot, 2] = np.float32(lv)
                    arr[slot, 3] = np.float32(cv)
                    arr[slot, 4] = np.float32(vv)
                    msk[slot] = True
        except (EOFError, OSError, gzip.BadGzipFile, csv.Error, UnicodeDecodeError) as exc:
            read_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")

    complete_days: Dict[int, np.ndarray] = {}
    incomplete_dates: List[int] = []
    for ymd in sorted(day_data.keys()):
        if int(day_mask[ymd].sum()) == BARS_1M:
            complete_days[ymd] = day_data[ymd]
        else:
            incomplete_dates.append(ymd)

    stats: Dict[str, Any] = {
        "year": int(year),
        "symbol": symbol,
        "is_benchmark": int(symbol == BENCHMARK_SYMBOL),
        "partitions_found": len(parts),
        "has_open_interest_col": int(has_oi_col),
        "raw_rows": raw_rows,
        "off_session_rows": off_session_rows,
        "invalid_rows": invalid_rows,
        "dup_rows": dup_rows,
        "observed_sessions": len(day_data),
        "complete_sessions": len(complete_days),
        "incomplete_sessions": len(incomplete_dates),
        "first_complete_date": _int_to_iso(min(complete_days)) if complete_days else "",
        "last_complete_date": _int_to_iso(max(complete_days)) if complete_days else "",
        "read_errors": "; ".join(read_errors),
    }
    return complete_days, stats


def _find_smoke_week_and_basket(
    raw_dir: Path,
    candidate_years: Sequence[int],
    first_cutoff: Optional[int],
    last_cutoff: Optional[int],
) -> Tuple[int, List[str], List[int], Dict[str, Dict[int, np.ndarray]], List[Dict[str, Any]]]:
    """Select earliest overlapping 1-week (5 matched complete sessions) for 2 equities + NIFTYBEES."""
    preferred_years = [y for y in candidate_years]
    if not preferred_years:
        disc = _discover_years(raw_dir, COLLECTOR_BASKET, first_cutoff, last_cutoff)
        preferred_years = [y for y in (2022, 2023) if y in disc] + [
            y for y in disc if y not in (2022, 2023)
        ]

    all_cov: List[Dict[str, Any]] = []
    for yr in preferred_years:
        bench_days, b_stats = _load_symbol_year_1m(raw_dir, BENCHMARK_SYMBOL, yr, first_cutoff, last_cutoff)
        all_cov.append(b_stats)
        if len(bench_days) < SMOKE_WEEK_SESSIONS:
            continue

        # Load equities sequentially until 2 share >= 5 complete sessions with NIFTYBEES
        # inside the same ISO week (or earliest 5 consecutive matched sessions if holiday week).
        loaded_eq: Dict[str, Dict[int, np.ndarray]] = {}
        for sym in CASH_EQUITY_BASKET:
            eq_days, e_stats = _load_symbol_year_1m(raw_dir, sym, yr, first_cutoff, last_cutoff)
            all_cov.append(e_stats)
            if len(eq_days) < SMOKE_WEEK_SESSIONS:
                continue
            loaded_eq[sym] = eq_days
            if len(loaded_eq) >= SMOKE_STOCK_COUNT:
                # Check overlap of bench + current pair
                eq_syms = list(loaded_eq.keys())
                for i in range(len(eq_syms)):
                    for j in range(i + 1, len(eq_syms)):
                        s1, s2 = eq_syms[i], eq_syms[j]
                        common = sorted(set(bench_days) & set(loaded_eq[s1]) & set(loaded_eq[s2]))
                        if len(common) >= SMOKE_WEEK_SESSIONS:
                            # Prefer a 5-session single ISO calendar week; else earliest 5 matched sessions.
                            by_week: Dict[Tuple[int, int], List[int]] = {}
                            for ymd in common:
                                d_obj = _date(ymd // 10000, (ymd // 100) % 100, ymd % 100)
                                iw = d_obj.isocalendar()[:2]
                                by_week.setdefault(iw, []).append(ymd)
                            chosen: Optional[List[int]] = None
                            for wk in sorted(by_week.keys()):
                                if len(by_week[wk]) >= SMOKE_WEEK_SESSIONS:
                                    chosen = by_week[wk][:SMOKE_WEEK_SESSIONS]
                                    break
                            if chosen is None:
                                chosen = common[:SMOKE_WEEK_SESSIONS]
                            chosen_data = {
                                BENCHMARK_SYMBOL: {d: bench_days[d] for d in chosen},
                                s1: {d: loaded_eq[s1][d] for d in chosen},
                                s2: {d: loaded_eq[s2][d] for d in chosen},
                            }
                            return yr, [s1, s2], chosen, chosen_data, all_cov

    raise RuntimeError(
        "No overlapping complete 1-week window (5 sessions with 375/375 valid 1m bars) found "
        f"for NIFTYBEES + {SMOKE_STOCK_COUNT} cash equities across years {preferred_years}."
    )


# ---------------------------------------------------------------------------
# Exact NSE-native 09:15-anchored resampling & panel builder
# ---------------------------------------------------------------------------

def _resample_days(arr_1m: np.ndarray, tf: str) -> Tuple[np.ndarray, np.ndarray]:
    """Resample complete session array ``[D, 375, 5]`` to ``tf`` anchored at 09:15 IST."""
    d_cnt = arr_1m.shape[0]
    if tf == "1m":
        return arr_1m, MINUTES_1M
    if tf == "5m":
        reshaped = arr_1m.reshape(d_cnt, BARS_5M, 5, 5)
        out = np.empty((d_cnt, BARS_5M, 5), dtype=np.float32)
        out[:, :, 0] = reshaped[:, :, 0, 0]
        out[:, :, 1] = np.max(reshaped[:, :, :, 1], axis=2)
        out[:, :, 2] = np.min(reshaped[:, :, :, 2], axis=2)
        out[:, :, 3] = reshaped[:, :, -1, 3]
        out[:, :, 4] = np.sum(reshaped[:, :, :, 4], axis=2)
        return out, MINUTES_5M
    if tf == "1h":
        out = np.empty((d_cnt, BARS_1H, 5), dtype=np.float32)
        for k, (a, b) in enumerate(SLICES_1H):
            seg = arr_1m[:, a:b, :]
            out[:, k, 0] = seg[:, 0, 0]
            out[:, k, 1] = np.max(seg[:, :, 1], axis=1)
            out[:, k, 2] = np.min(seg[:, :, 2], axis=1)
            out[:, k, 3] = seg[:, -1, 3]
            out[:, k, 4] = np.sum(seg[:, :, 4], axis=1)
        return out, MINUTES_1H
    raise ValueError(f"Unsupported timeframe: {tf!r}")


def _build_panel_for_tf(
    tf: str,
    equity_symbols: Sequence[str],
    all_dates: Sequence[int],
    trade_start_day_idx: int,
    symbol_days: Mapping[str, Mapping[int, np.ndarray]],
    prior_session_offset: Mapping[str, int],
) -> Dict[str, Any]:
    """Build compact ``indian_ict_wide_signals`` panel strictly on matched complete sessions."""
    if BENCHMARK_SYMBOL in equity_symbols:
        raise AssertionError("NIFTYBEES benchmark must never appear in tradable equity symbols")

    n_days = len(all_dates)
    n_sym = len(equity_symbols)
    bpd = TF_BARS_PER_DAY[tf]
    t_full = n_days * bpd
    trade_start = int(trade_start_day_idx) * bpd

    o = np.empty((t_full, n_sym), dtype=np.float32)
    h = np.empty((t_full, n_sym), dtype=np.float32)
    l = np.empty((t_full, n_sym), dtype=np.float32)
    c = np.empty((t_full, n_sym), dtype=np.float32)
    v = np.empty((t_full, n_sym), dtype=np.float32)
    age = np.empty((t_full, n_sym), dtype=np.float32)

    bench_stack = np.stack([symbol_days[BENCHMARK_SYMBOL][d] for d in all_dates], axis=0)
    bench_tf, tf_minutes = _resample_days(bench_stack, tf)
    bench_o = np.ascontiguousarray(bench_tf[:, :, 0].reshape(t_full), dtype=np.float32)
    bench_h = np.ascontiguousarray(bench_tf[:, :, 1].reshape(t_full), dtype=np.float32)
    bench_l = np.ascontiguousarray(bench_tf[:, :, 2].reshape(t_full), dtype=np.float32)
    bench_c = np.ascontiguousarray(bench_tf[:, :, 3].reshape(t_full), dtype=np.float32)

    for j, sym in enumerate(equity_symbols):
        eq_stack = np.stack([symbol_days[sym][d] for d in all_dates], axis=0)
        eq_tf, _ = _resample_days(eq_stack, tf)
        o[:, j] = eq_tf[:, :, 0].reshape(t_full)
        h[:, j] = eq_tf[:, :, 1].reshape(t_full)
        l[:, j] = eq_tf[:, :, 2].reshape(t_full)
        c[:, j] = eq_tf[:, :, 3].reshape(t_full)
        v[:, j] = eq_tf[:, :, 4].reshape(t_full)
        base_age = float(prior_session_offset.get(sym, 0))
        day_ages = np.arange(n_days, dtype=np.float32) + np.float32(base_age)
        age[:, j] = np.repeat(day_ages, bpd)

    dates_arr = np.repeat(np.asarray(all_dates, dtype=np.int64), bpd)
    minutes_arr = np.tile(tf_minutes.astype(np.int32), n_days)

    return {
        "o": np.ascontiguousarray(o, dtype=np.float32),
        "h": np.ascontiguousarray(h, dtype=np.float32),
        "l": np.ascontiguousarray(l, dtype=np.float32),
        "c": np.ascontiguousarray(c, dtype=np.float32),
        "v": np.ascontiguousarray(v, dtype=np.float32),
        "age": np.ascontiguousarray(age, dtype=np.float32),
        "dates": np.ascontiguousarray(dates_arr, dtype=np.int64),
        "minutes": np.ascontiguousarray(minutes_arr, dtype=np.int32),
        "trade_start": trade_start,
        "symbols": list(equity_symbols),
        "prior_turnover": np.zeros(n_sym, dtype=np.float32),
        "bench_o": bench_o,
        "bench_h": bench_h,
        "bench_l": bench_l,
        "bench_c": bench_c,
    }


# ---------------------------------------------------------------------------
# Clock-time parameter translation
# ---------------------------------------------------------------------------

def _translate_bars(minutes: int, tf: str) -> Tuple[int, str]:
    """Translate clock minutes to integer bar count on ``tf``, noting coarseness."""
    if minutes <= 0:
        return 0, ""
    bar_min = TF_BAR_MINUTES[tf]
    bars = max(1, int(round(float(minutes) / float(bar_min))))
    actual_min = bars * bar_min
    note = ""
    if actual_min != minutes:
        note = f"rounded {minutes}m->{bars} bars ({actual_min}m) on {tf}"
    elif tf == "1h":
        note = f"coarse 1h bar grid ({bars}x60m)"
    return bars, note


def _build_params_dict(
    tf: str,
    side_mode: int,
    entry_policy: int,
    tp1_r: float,
    limit_expiry_minutes: int,
    hold_minutes: int,
    risk_frac: float,
) -> Tuple[Dict[str, Any], int, int, str]:
    p = dict(wide_run._core_params_for("intraday", tf if tf in ("1h", "2h") else "1h", side_mode, entry_policy))
    p["tp1"] = float(tp1_r)
    p["tp2"] = 0.0
    p["partial"] = 1.0
    p["risk"] = float(risk_frac)
    p["slots"] = DEFAULT_SLOTS
    p["max_weight"] = DEFAULT_MAX_WEIGHT
    p["max_new_day"] = DEFAULT_MAX_NEW_DAY

    notes: List[str] = []
    if entry_policy == 3:
        expiry_bars = 1
        expiry_note = ""
    else:
        expiry_bars, expiry_note = _translate_bars(limit_expiry_minutes, tf)
        if expiry_note:
            notes.append(f"expiry:{expiry_note}")
    p["entry_expiry"] = int(expiry_bars)

    timeout_bars, timeout_note = _translate_bars(hold_minutes, tf)
    if timeout_note:
        notes.append(f"hold:{timeout_note}")
    p["timeout"] = int(timeout_bars)

    return p, int(expiry_bars), int(timeout_bars), "; ".join(notes)


# ---------------------------------------------------------------------------
# Audit extraction: exact realized long/short breakdown + causality checks
# ---------------------------------------------------------------------------

def _summarize_audit(
    audit: np.ndarray,
    dates: np.ndarray,
    minutes: np.ndarray,
    tf: str,
) -> Tuple[List[Dict[str, Any]], int]:
    """Compute exact realized trade stats for ALL, LONG, and SHORT from exit audit."""
    valid_mask = np.isfinite(audit[:, 0])
    rows = audit[valid_mask]
    causality_violations = 0
    if rows.shape[0] > 0:
        bar_exit = rows[:, 0].astype(np.int64)
        bar_entry = rows[:, 2].astype(np.int64)
        bar_sig = rows[:, 3].astype(np.int64)
        v_sig = bar_entry <= bar_sig
        v_exit = bar_exit < bar_entry
        v_ovnight = dates[bar_exit] != dates[bar_entry]
        v_late = minutes[bar_entry] >= SQUAREOFF_MIN
        causality_violations = int(np.sum(v_sig | v_exit | v_ovnight | v_late))

    def _subset_stats(label: str, sub: np.ndarray) -> Dict[str, Any]:
        n = int(sub.shape[0])
        if n == 0:
            return {
                "bucket": label,
                "trades": 0,
                "win_rate_pct": 0.0,
                "gross_pnl": 0.0,
                "net_pnl": 0.0,
                "total_fees": 0.0,
                "profit_factor": 0.0,
                "pf_infinite": 0,
                "mean_r": None,
                "median_r": None,
                "mean_hold_min": None,
                "median_hold_min": None,
                "exit_tp1": 0,
                "exit_stop": 0,
                "exit_sqoff_1515": 0,
                "exit_timeout": 0,
                "exit_other": 0,
                "bar_min": TF_BAR_MINUTES[tf],
            }
        side = sub[:, 4]
        qty = sub[:, 5]
        entry_exec = sub[:, 7]
        exit_exec = sub[:, 9]
        entry_fee = sub[:, 10]
        exit_fee = sub[:, 11]
        reason = sub[:, 12].astype(np.int64)
        risk_r = sub[:, 13]

        gross = side * qty * (exit_exec - entry_exec)
        fees = entry_fee + exit_fee
        net = gross - fees
        wins = net > 0.0
        gp = float(np.sum(net[net > 0.0]))
        gl = float(-np.sum(net[net < 0.0]))
        pf_inf = int(gl == 0.0 and gp > 0.0)
        pf = (gp / gl) if gl > 0.0 else None if pf_inf else 0.0

        denom = qty * risk_r
        r_ok = np.isfinite(denom) & (denom > 0.0)
        r_vals = net[r_ok] / denom[r_ok]

        b_exit = sub[:, 0].astype(np.int64)
        b_entry = sub[:, 2].astype(np.int64)
        same_day = dates[b_exit] == dates[b_entry]
        hold_mins = (minutes[b_exit[same_day]] - minutes[b_entry[same_day]]).astype(np.float64)

        exit_tp1 = int(np.sum(reason == 5))
        exit_stop = int(np.sum(np.isin(reason, (3, 4, 9, 10))))
        exit_sqoff = int(np.sum(np.isin(reason, (1, 8))))
        exit_timeout = int(np.sum(reason == 7))
        exit_other = n - (exit_tp1 + exit_stop + exit_sqoff + exit_timeout)

        return {
            "bucket": label,
            "trades": n,
            "win_rate_pct": float(np.mean(wins) * 100.0),
            "gross_pnl": float(np.sum(gross)),
            "net_pnl": float(np.sum(net)),
            "total_fees": float(np.sum(fees)),
            "profit_factor": _safe_float(pf),
            "pf_infinite": pf_inf,
            "mean_r": _safe_float(np.mean(r_vals)) if r_vals.size > 0 else None,
            "median_r": _safe_float(np.median(r_vals)) if r_vals.size > 0 else None,
            "mean_hold_min": _safe_float(np.mean(hold_mins)) if hold_mins.size > 0 else None,
            "median_hold_min": _safe_float(np.median(hold_mins)) if hold_mins.size > 0 else None,
            "exit_tp1": exit_tp1,
            "exit_stop": exit_stop,
            "exit_sqoff_1515": exit_sqoff,
            "exit_timeout": exit_timeout,
            "exit_other": exit_other,
            "bar_min": TF_BAR_MINUTES[tf],
        }

    out = [
        _subset_stats("all", rows),
        _subset_stats("long", rows[rows[:, 4] > 0.0] if rows.shape[0] > 0 else rows),
        _subset_stats("short", rows[rows[:, 4] < 0.0] if rows.shape[0] > 0 else rows),
    ]
    return out, causality_violations


# ---------------------------------------------------------------------------
# SQLite WAL checkpoint store
# ---------------------------------------------------------------------------

class MinuteTestDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS coverage (
                year INTEGER,
                symbol TEXT,
                is_benchmark INTEGER,
                partitions_found INTEGER,
                has_open_interest_col INTEGER,
                raw_rows INTEGER,
                off_session_rows INTEGER,
                invalid_rows INTEGER,
                dup_rows INTEGER,
                observed_sessions INTEGER,
                complete_sessions INTEGER,
                incomplete_sessions INTEGER,
                matched_basket_sessions INTEGER,
                excluded_vs_matched INTEGER,
                first_complete_date TEXT,
                last_complete_date TEXT,
                status TEXT,
                read_errors TEXT,
                PRIMARY KEY (year, symbol)
            );
            CREATE TABLE IF NOT EXISTS matched_sessions (
                year INTEGER,
                date_int INTEGER,
                date_iso TEXT,
                role TEXT,
                gap_calendar_days INTEGER,
                PRIMARY KEY (year, date_int, role)
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                sim_id TEXT PRIMARY KEY,
                run_mode TEXT,
                year INTEGER,
                tf TEXT,
                strategy TEXT,
                family_status TEXT,
                profile INTEGER,
                side_mode INTEGER,
                side_label TEXT,
                cost_bps REAL,
                hold_minutes INTEGER,
                timeout_bars INTEGER,
                limit_expiry_minutes INTEGER,
                entry_expiry_bars INTEGER,
                tp1_r REAL,
                risk_frac REAL,
                participation REAL,
                entry_policy INTEGER,
                equity_count INTEGER,
                equity_symbols_json TEXT,
                matched_sessions_count INTEGER,
                warmup_sessions_count INTEGER,
                matched_dates_hash TEXT,
                first_trade_date TEXT,
                last_trade_date TEXT,
                eligible_stock_bars INTEGER,
                signal_count_long INTEGER,
                signal_count_short INTEGER,
                invalid_geom_signals INTEGER,
                active_signal_stocks INTEGER,
                signal_fingerprint TEXT,
                net_return_pct REAL,
                cagr_pct REAL,
                max_drawdown_pct REAL,
                trades INTEGER,
                long_trades INTEGER,
                short_trades INTEGER,
                win_rate_pct REAL,
                profit_factor REAL,
                pf_infinite INTEGER,
                total_fees REAL,
                charges_pct_cap REAL,
                avg_fee_per_trade REAL,
                annualized_sharpe REAL,
                sortino REAL,
                calmar REAL,
                daily_vol_pct REAL,
                days_in_fold INTEGER,
                active_eq_days_pct REAL,
                positive_days_pct REAL,
                worst_day_pct REAL,
                best_day_pct REAL,
                bench_ret_pct REAL,
                excess_vs_bench_pct REAL,
                causality_violations INTEGER,
                coarse_note TEXT,
                params_json TEXT,
                status TEXT,
                error_msg TEXT,
                runtime_ms REAL,
                created_utc TEXT
            );
            CREATE TABLE IF NOT EXISTS side_breakdown (
                sim_id TEXT,
                bucket TEXT,
                year INTEGER,
                tf TEXT,
                strategy TEXT,
                side_mode INTEGER,
                cost_bps REAL,
                hold_minutes INTEGER,
                trades INTEGER,
                win_rate_pct REAL,
                gross_pnl REAL,
                net_pnl REAL,
                total_fees REAL,
                profit_factor REAL,
                pf_infinite INTEGER,
                mean_r REAL,
                median_r REAL,
                mean_hold_min REAL,
                median_hold_min REAL,
                exit_tp1 INTEGER,
                exit_stop INTEGER,
                exit_sqoff_1515 INTEGER,
                exit_timeout INTEGER,
                exit_other INTEGER,
                bar_min INTEGER,
                PRIMARY KEY (sim_id, bucket)
            );
            CREATE INDEX IF NOT EXISTS idx_eval_cmp ON evaluations(year, strategy, side_mode, cost_bps, hold_minutes, tf);
            """
        )
        self.conn.commit()

    def set_meta(self, key: str, value: Any) -> None:
        txt = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=True)
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, txt),
        )
        self.conn.commit()

    def upsert_coverage(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "year", "symbol", "is_benchmark", "partitions_found", "has_open_interest_col",
            "raw_rows", "off_session_rows", "invalid_rows", "dup_rows",
            "observed_sessions", "complete_sessions", "incomplete_sessions",
            "matched_basket_sessions", "excluded_vs_matched",
            "first_complete_date", "last_complete_date", "status", "read_errors",
        )
        self.conn.executemany(
            f"INSERT OR REPLACE INTO coverage({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
            [[r.get(c) for c in cols] for r in rows],
        )
        self.conn.commit()

    def upsert_matched_sessions(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = ("year", "date_int", "date_iso", "role", "gap_calendar_days")
        self.conn.executemany(
            f"INSERT OR REPLACE INTO matched_sessions({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
            [[r.get(c) for c in cols] for r in rows],
        )
        self.conn.commit()

    def load_done_ids(self, retry_errors: bool = False) -> set[str]:
        if retry_errors:
            cur = self.conn.execute("SELECT sim_id FROM evaluations WHERE status != 'error'")
        else:
            cur = self.conn.execute("SELECT sim_id FROM evaluations")
        return {str(r[0]) for r in cur.fetchall()}

    def insert_results(
        self,
        eval_rows: Sequence[Mapping[str, Any]],
        side_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        if eval_rows:
            ecols = (
                "sim_id", "run_mode", "year", "tf", "strategy", "family_status",
                "profile", "side_mode", "side_label", "cost_bps", "hold_minutes",
                "timeout_bars", "limit_expiry_minutes", "entry_expiry_bars", "tp1_r",
                "risk_frac", "participation", "entry_policy", "equity_count",
                "equity_symbols_json", "matched_sessions_count", "warmup_sessions_count",
                "matched_dates_hash", "first_trade_date", "last_trade_date",
                "eligible_stock_bars", "signal_count_long", "signal_count_short",
                "invalid_geom_signals", "active_signal_stocks", "signal_fingerprint",
                "net_return_pct", "cagr_pct", "max_drawdown_pct", "trades",
                "long_trades", "short_trades", "win_rate_pct", "profit_factor",
                "pf_infinite", "total_fees", "charges_pct_cap", "avg_fee_per_trade",
                "annualized_sharpe", "sortino", "calmar", "daily_vol_pct",
                "days_in_fold", "active_eq_days_pct", "positive_days_pct",
                "worst_day_pct", "best_day_pct", "bench_ret_pct", "excess_vs_bench_pct",
                "causality_violations", "coarse_note", "params_json", "status",
                "error_msg", "runtime_ms", "created_utc",
            )
            self.conn.executemany(
                f"INSERT OR REPLACE INTO evaluations({','.join(ecols)}) VALUES({','.join('?' for _ in ecols)})",
                [[r.get(c) for c in ecols] for r in eval_rows],
            )
        if side_rows:
            scols = (
                "sim_id", "bucket", "year", "tf", "strategy", "side_mode", "cost_bps",
                "hold_minutes", "trades", "win_rate_pct", "gross_pnl", "net_pnl",
                "total_fees", "profit_factor", "pf_infinite", "mean_r", "median_r",
                "mean_hold_min", "median_hold_min", "exit_tp1", "exit_stop",
                "exit_sqoff_1515", "exit_timeout", "exit_other", "bar_min",
            )
            self.conn.executemany(
                f"INSERT OR REPLACE INTO side_breakdown({','.join(scols)}) VALUES({','.join('?' for _ in scols)})",
                [[r.get(c) for c in scols] for r in side_rows],
            )
        self.conn.commit()

    def export_all_and_summarize(self, out_dir: Path) -> Dict[str, Any]:
        cov_rows = [dict(r) for r in self.conn.execute("SELECT * FROM coverage ORDER BY year, is_benchmark DESC, symbol").fetchall()]
        ms_rows = [dict(r) for r in self.conn.execute("SELECT * FROM matched_sessions ORDER BY year, role, date_int").fetchall()]
        eval_rows = [dict(r) for r in self.conn.execute("SELECT * FROM evaluations ORDER BY year, strategy, side_mode, cost_bps, hold_minutes, tf").fetchall()]
        side_rows = [dict(r) for r in self.conn.execute("SELECT * FROM side_breakdown ORDER BY year, strategy, side_mode, cost_bps, hold_minutes, tf, bucket").fetchall()]

        if cov_rows:
            _atomic_write_csv(out_dir / "coverage.csv", list(cov_rows[0].keys()), cov_rows)
        if ms_rows:
            _atomic_write_csv(out_dir / "matched_sessions.csv", list(ms_rows[0].keys()), ms_rows)
        if eval_rows:
            _atomic_write_csv(out_dir / "evaluations.csv", list(eval_rows[0].keys()), eval_rows)
        if side_rows:
            _atomic_write_csv(out_dir / "side_breakdown.csv", list(side_rows[0].keys()), side_rows)

        cmp_rows = _build_matched_comparisons(eval_rows)
        if cmp_rows:
            _atomic_write_csv(out_dir / "timeframe_comparisons.csv", list(cmp_rows[0].keys()), cmp_rows)

        meta_map = {
            str(r[0]): str(r[1])
            for r in self.conn.execute("SELECT key, value FROM meta").fetchall()
        }
        md = _render_summary_markdown(meta_map, cov_rows, eval_rows, side_rows, cmp_rows)
        _atomic_write_text(out_dir / "summary.md", md)

        status_counts: Dict[str, int] = {}
        for r in eval_rows:
            st = str(r["status"])
            status_counts[st] = status_counts.get(st, 0) + 1
        return {
            "total_evals": len(eval_rows),
            "status_counts": status_counts,
            "comparisons": len(cmp_rows),
            "coverage_rows": len(cov_rows),
        }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Matched timeframe comparison & Markdown report
# ---------------------------------------------------------------------------

def _build_matched_comparisons(eval_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Pair 1m vs 5m vs 1h strictly on identical equity/session/hash groups."""
    groups: Dict[Tuple[Any, ...], Dict[str, Mapping[str, Any]]] = {}
    for r in eval_rows:
        if r.get("status") not in ("ok", "sparse_zero_signals"):
            continue
        key = (
            r["year"],
            r["strategy"],
            r["profile"],
            r["side_mode"],
            r["side_label"],
            r["cost_bps"],
            r["hold_minutes"],
            r["tp1_r"],
            r["matched_dates_hash"],
            r["equity_symbols_json"],
        )
        groups.setdefault(key, {})[str(r["tf"])] = r

    out: List[Dict[str, Any]] = []
    for key, by_tf in sorted(groups.items()):
        (yr, strat, prof, sm, slabel, bps, hold_m, tp1_r, dhash, eq_json) = key
        r1m = by_tf.get("1m")
        r5m = by_tf.get("5m")
        r1h = by_tf.get("1h")
        if sum(x is not None for x in (r1m, r5m, r1h)) < 2:
            continue

        def _delta(a: Optional[Mapping[str, Any]], b: Optional[Mapping[str, Any]], field: str) -> Optional[float]:
            if a is None or b is None:
                return None
            va = _safe_float(a.get(field))
            vb = _safe_float(b.get(field))
            if va is None or vb is None:
                return None
            return float(va - vb)

        ref = r1m or r5m or r1h
        out.append(
            {
                "year": yr,
                "strategy": strat,
                "profile": prof,
                "side_mode": sm,
                "side_label": slabel,
                "cost_bps": bps,
                "hold_minutes": hold_m,
                "tp1_r": tp1_r,
                "matched_sessions": ref["matched_sessions_count"],
                "equity_count": ref["equity_count"],
                "matched_dates_hash": dhash,
                "ret_1m_pct": _safe_float(r1m["net_return_pct"]) if r1m else None,
                "ret_5m_pct": _safe_float(r5m["net_return_pct"]) if r5m else None,
                "ret_1h_pct": _safe_float(r1h["net_return_pct"]) if r1h else None,
                "d_1m_minus_5m_pct": _delta(r1m, r5m, "net_return_pct"),
                "d_1m_minus_1h_pct": _delta(r1m, r1h, "net_return_pct"),
                "d_5m_minus_1h_pct": _delta(r5m, r1h, "net_return_pct"),
                "dd_1m_pct": _safe_float(r1m["max_drawdown_pct"]) if r1m else None,
                "dd_5m_pct": _safe_float(r5m["max_drawdown_pct"]) if r5m else None,
                "dd_1h_pct": _safe_float(r1h["max_drawdown_pct"]) if r1h else None,
                "trades_1m": int(r1m["trades"]) if r1m else None,
                "trades_5m": int(r5m["trades"]) if r5m else None,
                "trades_1h": int(r1h["trades"]) if r1h else None,
                "fees_1m": _safe_float(r1m["total_fees"]) if r1m else None,
                "fees_5m": _safe_float(r5m["total_fees"]) if r5m else None,
                "fees_1h": _safe_float(r1h["total_fees"]) if r1h else None,
                "sharpe_1m": _safe_float(r1m["annualized_sharpe"]) if r1m else None,
                "sharpe_5m": _safe_float(r5m["annualized_sharpe"]) if r5m else None,
                "sharpe_1h": _safe_float(r1h["annualized_sharpe"]) if r1h else None,
                "bench_ret_pct": _safe_float(ref["bench_ret_pct"]),
                "equity_symbols_json": eq_json,
            }
        )
    return out


def _fmt(val: Any, digits: int = 2, suffix: str = "") -> str:
    v = _safe_float(val)
    return "NA" if v is None else f"{v:.{digits}f}{suffix}"


def _render_summary_markdown(
    meta: Mapping[str, str],
    cov_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    side_rows: Sequence[Mapping[str, Any]],
    cmp_rows: Sequence[Mapping[str, Any]],
) -> str:
    lines: List[str] = [
        "# NSE Higher-Resolution (1m / 5m / 1h) ICT/SMC Test Summary",
        "",
        f"- **Run mode**: `{meta.get('run_mode', 'unknown')}`",
        f"- **Updated (UTC)**: `{meta.get('updated_utc', '')}`",
        f"- **Date cutoff**: `{meta.get('first_cutoff', 'none')}` to `{meta.get('last_cutoff', 'none')}`",
        f"- **Fixed profile**: `{FIXED_PROFILE}` | **TP1**: `{meta.get('tp1_r', '')}R` | **Risk**: `{meta.get('risk_frac', '')}` | **Limit expiry**: `{meta.get('limit_expiry_minutes', '')}m`",
        "",
        "## Disclosures & Limitations",
        "",
    ]
    for item in DISCLOSURES:
        lines.append(f"- {item}")

    lines.extend(["", "## Basket Coverage & Excluded Incomplete Sessions", ""])
    if cov_rows:
        lines.append("| Year | Symbol | Bench | Partitions | Obs Sess | Complete (375/375) | Incomplete Excl | Matched | Excl vs Matched | First | Last | Status |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for r in cov_rows:
            lines.append(
                f"| {r['year']} | {r['symbol']} | {r['is_benchmark']} | {r['partitions_found']} "
                f"| {r['observed_sessions']} | {r['complete_sessions']} | {r['incomplete_sessions']} "
                f"| {r['matched_basket_sessions']} | {r['excluded_vs_matched']} "
                f"| {r['first_complete_date'] or '-'} | {r['last_complete_date'] or '-'} | {r['status']} |"
            )
    else:
        lines.append("_No coverage rows recorded._")

    lines.extend(["", "## Matched Timeframe Comparisons (1m vs 5m vs 1h)", ""])
    if cmp_rows:
        lines.append("| Year | Strategy | Side | bps | Hold(m) | Sess | Ret 1m | Ret 5m | Ret 1h | 1m-5m | 1m-1h | Tr 1m/5m/1h | Bench |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in cmp_rows[:120]:
            tr_txt = f"{r['trades_1m'] if r['trades_1m'] is not None else '-'}/{r['trades_5m'] if r['trades_5m'] is not None else '-'}/{r['trades_1h'] if r['trades_1h'] is not None else '-'}"
            lines.append(
                f"| {r['year']} | {r['strategy']} | {r['side_label']} | {r['cost_bps']:.0f} | {r['hold_minutes']} | {r['matched_sessions']} "
                f"| {_fmt(r['ret_1m_pct'], 2, '%')} | {_fmt(r['ret_5m_pct'], 2, '%')} | {_fmt(r['ret_1h_pct'], 2, '%')} "
                f"| {_fmt(r['d_1m_minus_5m_pct'], 2, '%')} | {_fmt(r['d_1m_minus_1h_pct'], 2, '%')} | {tr_txt} | {_fmt(r['bench_ret_pct'], 2, '%')} |"
            )
    else:
        lines.append("_No matched multi-timeframe rows yet._")

    lines.extend(["", "## Realized Long / Short Breakdown (Selected Audit Summary)", ""])
    non_empty_sides = [r for r in side_rows if r["trades"] > 0 and r["bucket"] in ("long", "short")]
    if non_empty_sides:
        lines.append("| Year | TF | Strategy | Mode | bps | Hold(m) | Side | Trades | Win% | Net PnL | Fees | PF | Mean R | Mean Hold(m) | TP1/SL/SQ/TO |")
        lines.append("|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in non_empty_sides[:120]:
            pf_s = "inf" if r["pf_infinite"] else _fmt(r["profit_factor"], 2)
            ex_s = f"{r['exit_tp1']}/{r['exit_stop']}/{r['exit_sqoff_1515']}/{r['exit_timeout']}"
            lines.append(
                f"| {r['year']} | {r['tf']} | {r['strategy']} | {SIDE_LABELS.get(int(r['side_mode']), str(r['side_mode']))} "
                f"| {r['cost_bps']:.0f} | {r['hold_minutes']} | {r['bucket']} | {r['trades']} "
                f"| {_fmt(r['win_rate_pct'], 1, '%')} | {_fmt(r['net_pnl'], 0)} | {_fmt(r['total_fees'], 0)} | {pf_s} "
                f"| {_fmt(r['mean_r'], 2)} | {_fmt(r['mean_hold_min'], 1)} | {ex_s} |"
            )
    else:
        lines.append("_No closed trades recorded yet._")

    viol_total = sum(int(r.get("causality_violations") or 0) for r in eval_rows)
    err_total = sum(1 for r in eval_rows if r.get("status") == "error")
    lines.extend([
        "",
        "## Hygiene Checks",
        "",
        f"- Total evaluation rows: `{len(eval_rows)}` | Errors: `{err_total}` | Audit causality violations: `{viol_total}`",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Engine warmup & task execution
# ---------------------------------------------------------------------------

def _warmup_engine() -> None:
    o = np.full((2, 2), 100.0, dtype=np.float32)
    h = np.full((2, 2), 101.0, dtype=np.float32)
    l = np.full((2, 2), 99.0, dtype=np.float32)
    c = np.full((2, 2), 100.5, dtype=np.float32)
    v = np.full((2, 2), 10000.0, dtype=np.float32)
    vavg = np.full((2, 2), 10000.0, dtype=np.float32)
    atr = np.full((1, 2, 2), 1.0, dtype=np.float32)
    trend = np.zeros((1, 2, 2), dtype=np.int8)
    ob = np.zeros((2, 2), dtype=np.int8)
    ob_h = np.full((2, 2), np.nan, dtype=np.float32)
    ob_l = np.full((2, 2), np.nan, dtype=np.float32)
    z = np.zeros((2, 2), dtype=np.int8)
    rm = np.full((2, 2), np.nan, dtype=np.float32)
    mkt = np.full((2, 3), np.nan, dtype=np.float64)
    dates = np.array([20230102, 20230103], dtype=np.int64)
    minutes = np.array([555, 915], dtype=np.int64)
    audit = np.full((16, 14), np.nan, dtype=np.float64)
    p = wide_run._pack_param_vec(wide_run._core_params_for("intraday", "1h", 2, 0), 2)
    engine.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p, 1, 10.0, 1.0, audit, 0, 0, 0.0, 0.0, None, 0,
    )
    engine.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p, 1, 10.0, 1.0, audit, 3, 0, 0.0, 0.0, None, 0,
    )


def _make_sim_id(
    run_mode: str,
    year: int,
    tf: str,
    strategy: str,
    profile: int,
    side_mode: int,
    cost_bps: float,
    hold_minutes: int,
    limit_expiry_minutes: int,
    tp1_r: float,
    risk_frac: float,
    participation: float,
    dates_hash: str,
    eq_symbols: Sequence[str],
) -> str:
    payload = {
        "v": SCRIPT_VERSION,
        "mode": run_mode,
        "year": int(year),
        "tf": tf,
        "strategy": strategy,
        "profile": int(profile),
        "side_mode": int(side_mode),
        "cost_bps": round(float(cost_bps), 6),
        "hold_minutes": int(hold_minutes),
        "limit_expiry_minutes": int(limit_expiry_minutes),
        "tp1_r": round(float(tp1_r), 6),
        "risk_frac": round(float(risk_frac), 6),
        "participation": round(float(participation), 6),
        "dates_hash": dates_hash,
        "symbols": list(eq_symbols),
    }
    return _sha256_text(_canonical_json(payload))[:32]


def _run_one_sim(
    task: Mapping[str, Any],
    base_arrays: Mapping[str, Any],
    sig_arrays: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.perf_counter()
    row = dict(task["eval_template"])
    side_rows: List[Dict[str, Any]] = []
    try:
        n_sym = int(row["equity_count"])
        p_vec = wide_run._pack_param_vec(task["params"], n_sym)
        n_days = int(row["days_in_fold"])
        # Upper bound for full-exit (partial=1.0) intraday trades + safety margin.
        audit_cap = max(256, n_days * (DEFAULT_MAX_NEW_DAY + 2) + n_sym + 64)
        metrics = None
        equity_daily = None
        audit = None
        target = sig_arrays.get("target")
        room = base_arrays["nans_f32"] if target is None else target
        for _attempt in range(4):
            audit = np.full((audit_cap, 14), np.nan, dtype=np.float64)
            try:
                metrics, equity_daily = engine.simulate(
                    base_arrays["o"],
                    base_arrays["h"],
                    base_arrays["l"],
                    base_arrays["c"],
                    base_arrays["v"],
                    base_arrays["vavg"],
                    base_arrays["atr"],
                    sig_arrays["trend"],
                    sig_arrays["ob"],
                    sig_arrays["ob_high"],
                    sig_arrays["ob_low"],
                    base_arrays["zeros_i8"],
                    base_arrays["zeros_i8"],
                    room,
                    room,
                    base_arrays["market"],
                    base_arrays["dates"],
                    base_arrays["minutes"],
                    p_vec,
                    1,
                    float(row["cost_bps"]),
                    1.0,
                    audit,
                    int(row["entry_policy"]),
                    0,
                    0.0,
                    float(row["participation"]),
                    None,
                    1 if target is not None else 0,
                    sig_arrays.get("entry_cutoffs"),
                    float(sig_arrays.get("break_even_r", 0.0)),
                )
                break
            except ValueError as ve:
                if "audit buffer is full" in str(ve) and audit_cap < 250_000:
                    audit_cap *= 2
                    continue
                raise

        extra = wide_run._derive_extra_metrics(
            metrics,
            equity_daily,
            base_arrays["daily_regime"],
            str(row["tf"]),
            base_arrays["bench_ret_pct"],
        )
        row.update(extra)
        side_stats, violations = _summarize_audit(
            audit, base_arrays["dates"], base_arrays["minutes"], str(row["tf"])
        )
        row["causality_violations"] = int(violations)
        row["status"] = "ok"
        for s in side_stats:
            s_rec = dict(s)
            s_rec.update(
                {
                    "sim_id": row["sim_id"],
                    "year": row["year"],
                    "tf": row["tf"],
                    "strategy": row["strategy"],
                    "side_mode": row["side_mode"],
                    "cost_bps": row["cost_bps"],
                    "hold_minutes": row["hold_minutes"],
                }
            )
            side_rows.append(s_rec)
    except Exception as exc:
        row["status"] = "error"
        row["error_msg"] = f"{type(exc).__name__}: {exc}"
    row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    row["created_utc"] = _iso_utc(_utc_now())
    return row, side_rows


# ---------------------------------------------------------------------------
# Per-year / timeframe orchestration
# ---------------------------------------------------------------------------

def _process_year_tf(
    *,
    tf: str,
    year: int,
    run_mode: str,
    equity_symbols: Sequence[str],
    all_dates: Sequence[int],
    trade_start_day_idx: int,
    symbol_days: Mapping[str, Mapping[int, np.ndarray]],
    prior_session_offset: Mapping[str, int],
    strategies: Sequence[str],
    side_modes: Sequence[int],
    costs_bps: Sequence[float],
    hold_minutes_list: Sequence[int],
    limit_expiry_minutes: int,
    tp1_r: float,
    risk_frac: float,
    participation: float,
    workers: int,
    db: MinuteTestDB,
    done_ids: set[str],
    deadline_utc: Optional[datetime],
    signals_module: Any = wide_sig,
) -> bool:
    """Build one (year, tf) panel, run pending configs, checkpoint, and free memory."""
    if _deadline_reached(deadline_utc):
        return True
    execution = getattr(signals_module, "MINUTE_EXECUTION", {})
    strategies = tuple(slug for slug in strategies if slug not in execution or tf in signals_module.FAMILIES[slug]["timeframes"])
    if not strategies:
        return False

    trade_dates = list(all_dates[trade_start_day_idx:])
    warmup_count = int(trade_start_day_idx)
    dates_hash = _sha256_text(",".join(str(d) for d in trade_dates))[:12]
    eq_json = _canonical_json(list(equity_symbols))
    first_trade_iso = _int_to_iso(trade_dates[0])
    last_trade_iso = _int_to_iso(trade_dates[-1])

    # Check if every simulation for this (year, tf) is already done before building features.
    any_pending = False
    for strat in strategies:
        for sm in side_modes:
            for bps in costs_bps:
                for hm in hold_minutes_list:
                    sid = _make_sim_id(
                        run_mode, year, tf, strat, FIXED_PROFILE, sm, bps, hm,
                        limit_expiry_minutes, tp1_r, risk_frac, participation,
                        dates_hash, equity_symbols,
                    )
                    if sid not in done_ids:
                        any_pending = True
                        break
    if not any_pending:
        print(f"[skip] {year}/{tf}: all configs already checkpointed", flush=True)
        return False

    t_build = time.perf_counter()
    panel = _build_panel_for_tf(
        tf, equity_symbols, all_dates, trade_start_day_idx, symbol_days, prior_session_offset
    )
    o_full = panel["o"]
    h_full = panel["h"]
    l_full = panel["l"]
    c_full = panel["c"]
    v_full = panel["v"]
    age_full = panel["age"]
    dates_full = panel["dates"]
    minutes_full = panel["minutes"]
    bench_c_full = panel["bench_c"]
    trade_start = int(panel["trade_start"])

    atr_full = wide_run._calc_atr14_causal_numba(h_full, l_full, c_full)
    vavg_full = wide_run._calc_vavg20_prev_observed_numba(v_full)
    ord_idx = np.arange(len(equity_symbols), dtype=np.int32)
    market_full, _sess_tr, _reg_info = wide_run._build_lagged_market_regime(
        dates_full, bench_c_full, c_full, ord_idx, "1h"
    )

    o_tr = np.ascontiguousarray(o_full[trade_start:], dtype=np.float32)
    h_tr = np.ascontiguousarray(h_full[trade_start:], dtype=np.float32)
    l_tr = np.ascontiguousarray(l_full[trade_start:], dtype=np.float32)
    c_tr = np.ascontiguousarray(c_full[trade_start:], dtype=np.float32)
    v_tr = np.ascontiguousarray(v_full[trade_start:], dtype=np.float32)
    age_tr = np.ascontiguousarray(age_full[trade_start:], dtype=np.float32)
    vavg_tr = np.ascontiguousarray(vavg_full[trade_start:], dtype=np.float32)
    atr_tr = np.ascontiguousarray(atr_full[:, trade_start:, :], dtype=np.float32)
    market_tr = np.ascontiguousarray(market_full[trade_start:], dtype=np.float64)
    dates_tr = np.ascontiguousarray(dates_full[trade_start:], dtype=np.int64)
    minutes_tr = np.ascontiguousarray(minutes_full[trade_start:], dtype=np.int64)

    t_tr, n_sym = o_tr.shape
    uniq_dates_tr, last_idx_tr = wide_run._compute_daily_slice_indices(dates_tr)
    n_days_tr = int(uniq_dates_tr.shape[0])
    daily_regime = (
        np.ascontiguousarray(market_tr[last_idx_tr, 0], dtype=np.float64)
        if n_days_tr > 0
        else np.zeros(0, dtype=np.float64)
    )
    bench_c_tr = bench_c_full[trade_start:]
    bench_ret_pct, _bench_dd, _bench_sharpe = wide_run._compute_benchmark_metrics(
        bench_c_tr, dates_tr, "1h"
    )

    base_arrays: Dict[str, Any] = {
        "o": o_tr,
        "h": h_tr,
        "l": l_tr,
        "c": c_tr,
        "v": v_tr,
        "vavg": vavg_tr,
        "atr": atr_tr,
        "zeros_i8": np.zeros((t_tr, n_sym), dtype=np.int8),
        "nans_f32": np.full((t_tr, n_sym), np.nan, dtype=np.float32),
        "market": market_tr,
        "dates": dates_tr,
        "minutes": minutes_tr,
        "daily_regime": daily_regime,
        "bench_ret_pct": bench_ret_pct,
    }

    del atr_full, vavg_full, market_full
    features = signals_module.build_features(panel, tf)
    rss_mb = wide_run._get_rss_mb()
    print(
        f"[panel] {year}/{tf}: bars={t_tr} (warmup={trade_start}), days={n_days_tr}, "
        f"eq={n_sym}, build={time.perf_counter() - t_build:.2f}s, rss={rss_mb:.0f}MB",
        flush=True,
    )

    hit_stop = False
    post_sqoff_mask = minutes_tr >= SQUAREOFF_MIN
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for strat in strategies:
            if _deadline_reached(deadline_utc):
                hit_stop = True
                break
            pending_configs: List[Tuple[int, float, int, str]] = []
            for sm in side_modes:
                for bps in costs_bps:
                    for hm in hold_minutes_list:
                        sid = _make_sim_id(
                            run_mode, year, tf, strat, FIXED_PROFILE, sm, bps, hm,
                            limit_expiry_minutes, tp1_r, risk_frac, participation,
                            dates_hash, equity_symbols,
                        )
                        if sid not in done_ids:
                            pending_configs.append((sm, bps, hm, sid))
            if not pending_configs:
                continue

            plan = getattr(signals_module, "strategy_plan", None)
            if plan is None:
                side_raw, entry_raw, stop_raw, entry_policy_raw = signals_module.strategy_signal(strat, features, FIXED_PROFILE)
                raw_target = None
            else:
                side_raw, entry_raw, stop_raw, entry_policy_raw, raw_target = plan(strat, features, FIXED_PROFILE)
            entry_policy = int(entry_policy_raw)
            side_s = np.ascontiguousarray(side_raw[trade_start:], dtype=np.int8)
            entry_s = np.ascontiguousarray(entry_raw[trade_start:], dtype=np.float32)
            stop_s = np.ascontiguousarray(stop_raw[trade_start:], dtype=np.float32)
            target = None
            if raw_target is not None:
                side_s, target = wide_run._prepare_structural_target(raw_target, side_s, entry_s, trade_start, side_raw.shape)
            # Zero out signals on/after 15:15 IST square-off bar (cannot be entered intraday).
            if np.any(post_sqoff_mask):
                side_s[post_sqoff_mask, :] = 0
                entry_s[post_sqoff_mask, :] = np.nan
                stop_s[post_sqoff_mask, :] = np.nan

            ob, ob_high, ob_low, trend, elig_b, lcnt, scnt, inv_g, act_st = (
                wide_run._pack_custom_signals_numba(
                    o_tr, h_tr, l_tr, c_tr, age_tr, side_s, entry_s, stop_s, 0
                )
            )
            nz_pos = np.flatnonzero(ob)
            h_fp = hashlib.sha256()
            h_fp.update(f"{entry_policy}:{int(nz_pos.size)}".encode("ascii"))
            if nz_pos.size > 0:
                step = max(1, int(nz_pos.size // 2048))
                smp = nz_pos[::step]
                h_fp.update(smp.astype(np.int64).tobytes())
                h_fp.update(ob.ravel()[smp].tobytes())
                if target is not None:
                    h_fp.update(target.ravel()[smp].tobytes())
            sig_fp = h_fp.hexdigest()[:16]
            sig_arrays = {"ob": ob, "ob_high": ob_high, "ob_low": ob_low, "trend": trend, "target": target}
            if strat in execution:
                cutoff_fn, break_even_r = execution[strat]
                sig_arrays["entry_cutoffs"] = cutoff_fn(minutes_tr, FIXED_PROFILE)
                sig_arrays["break_even_r"] = break_even_r

            eval_batch: List[Dict[str, Any]] = []
            side_batch: List[Dict[str, Any]] = []
            run_tasks: List[Dict[str, Any]] = []

            for sm, bps, hm, sid in pending_configs:
                params_d, exp_bars, to_bars, coarse_note = _build_params_dict(
                    tf, sm, entry_policy, tp1_r, limit_expiry_minutes, hm, risk_frac
                )
                fam_status = str(signals_module.FAMILIES[strat]["status"])
                tmpl: Dict[str, Any] = {
                    "sim_id": sid,
                    "run_mode": run_mode,
                    "year": int(year),
                    "tf": tf,
                    "strategy": strat,
                    "family_status": fam_status,
                    "profile": FIXED_PROFILE,
                    "side_mode": int(sm),
                    "side_label": SIDE_LABELS[int(sm)],
                    "cost_bps": float(bps),
                    "hold_minutes": int(hm),
                    "timeout_bars": int(to_bars),
                    "limit_expiry_minutes": int(limit_expiry_minutes),
                    "entry_expiry_bars": int(exp_bars),
                    "tp1_r": float(tp1_r),
                    "risk_frac": float(risk_frac),
                    "participation": float(participation),
                    "entry_policy": entry_policy,
                    "equity_count": n_sym,
                    "equity_symbols_json": eq_json,
                    "matched_sessions_count": n_days_tr,
                    "warmup_sessions_count": warmup_count,
                    "matched_dates_hash": dates_hash,
                    "first_trade_date": first_trade_iso,
                    "last_trade_date": last_trade_iso,
                    "eligible_stock_bars": int(elig_b),
                    "signal_count_long": int(lcnt),
                    "signal_count_short": int(scnt),
                    "invalid_geom_signals": int(inv_g),
                    "active_signal_stocks": int(act_st),
                    "signal_fingerprint": sig_fp,
                    "days_in_fold": n_days_tr,
                    "causality_violations": 0,
                    "coarse_note": coarse_note,
                    "params_json": _canonical_json(params_d),
                    "status": "pending",
                    "error_msg": "",
                    "runtime_ms": 0.0,
                    "created_utc": _iso_utc(_utc_now()),
                }
                no_sig = (sm == 0 and lcnt == 0) or (sm == 1 and scnt == 0) or (sm == 2 and (lcnt + scnt) == 0)
                if no_sig:
                    tmpl.update(wide_run._zero_metrics_row(n_days_tr, bench_ret_pct))
                    tmpl["status"] = "sparse_zero_signals"
                    eval_batch.append(tmpl)
                    for bkt in ("all", "long", "short"):
                        side_batch.append(
                            {
                                "sim_id": sid, "bucket": bkt, "year": int(year), "tf": tf,
                                "strategy": strat, "side_mode": int(sm), "cost_bps": float(bps),
                                "hold_minutes": int(hm), "trades": 0, "win_rate_pct": 0.0,
                                "gross_pnl": 0.0, "net_pnl": 0.0, "total_fees": 0.0,
                                "profit_factor": 0.0, "pf_infinite": 0, "mean_r": None,
                                "median_r": None, "mean_hold_min": None, "median_hold_min": None,
                                "exit_tp1": 0, "exit_stop": 0, "exit_sqoff_1515": 0,
                                "exit_timeout": 0, "exit_other": 0, "bar_min": TF_BAR_MINUTES[tf],
                            }
                        )
                else:
                    run_tasks.append({"eval_template": tmpl, "params": params_d})

            if run_tasks:
                futs = [executor.submit(_run_one_sim, t, base_arrays, sig_arrays) for t in run_tasks]
                for fut in as_completed(futs):
                    erow, srows = fut.result()
                    eval_batch.append(erow)
                    side_batch.extend(srows)

            if eval_batch:
                db.insert_results(eval_batch, side_batch)
                for er in eval_batch:
                    done_ids.add(er["sim_id"])
            del sig_arrays

    del features, panel, base_arrays, o_tr, h_tr, l_tr, c_tr, v_tr, age_tr, vavg_tr, atr_tr
    gc.collect()
    return hit_stop


# ---------------------------------------------------------------------------
# Coverage & matched session helpers
# ---------------------------------------------------------------------------

def _matched_session_rows(year: int, trade_dates: Sequence[int], warmup_dates: Sequence[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prev_d: Optional[_date] = None
    for d in warmup_dates:
        cur = _date(d // 10000, (d // 100) % 100, d % 100)
        gap = (cur - prev_d).days if prev_d is not None else 0
        rows.append({"year": int(year), "date_int": int(d), "date_iso": _int_to_iso(d), "role": "warmup", "gap_calendar_days": gap})
        prev_d = cur
    prev_d = None
    for d in trade_dates:
        cur = _date(d // 10000, (d // 100) % 100, d % 100)
        gap = (cur - prev_d).days if prev_d is not None else 0
        rows.append({"year": int(year), "date_int": int(d), "date_iso": _int_to_iso(d), "role": "trade", "gap_calendar_days": gap})
        prev_d = cur
    return rows


def _finalize_cov_rows(
    raw_cov: Sequence[Mapping[str, Any]],
    matched_dates: Sequence[int],
    active_symbols: Sequence[str],
    year: int,
) -> List[Dict[str, Any]]:
    active_set = set(active_symbols) | {BENCHMARK_SYMBOL}
    m_cnt = len(matched_dates)
    out: List[Dict[str, Any]] = []
    for r in raw_cov:
        if int(r["year"]) != int(year):
            continue
        sym = str(r["symbol"])
        rec = dict(r)
        in_active = sym in active_set
        rec["matched_basket_sessions"] = m_cnt if in_active else 0
        rec["excluded_vs_matched"] = max(0, int(r["complete_sessions"]) - (m_cnt if in_active else 0))
        if int(r["partitions_found"]) == 0:
            rec["status"] = "uncovered_no_partitions"
        elif int(r["complete_sessions"]) == 0:
            rec["status"] = "uncovered_no_complete_sessions"
        elif in_active:
            rec["status"] = "active_matched"
        else:
            rec["status"] = "not_selected"
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------

def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _print_status(out_dir: Path) -> int:
    db_path = out_dir / "results.sqlite"
    if not db_path.exists():
        print(f"No checkpoint DB found at {db_path}")
        return 1
    db = MinuteTestDB(db_path)
    try:
        n_eval = int(db.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])
        by_st = {r[0]: int(r[1]) for r in db.conn.execute("SELECT status, COUNT(*) FROM evaluations GROUP BY status").fetchall()}
        yrs = [int(r[0]) for r in db.conn.execute("SELECT DISTINCT year FROM evaluations ORDER BY year").fetchall()]
        tfs = [str(r[0]) for r in db.conn.execute("SELECT DISTINCT tf FROM evaluations ORDER BY tf").fetchall()]
        print(json.dumps({"db": str(db_path), "evaluations": n_eval, "by_status": by_st, "years": yrs, "tfs": tfs}, indent=2))
    finally:
        db.close()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="external_data directory (reads <out>/upstox_1m, writes <out>/minute_tests[/smoke]).")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Optional override for upstox_1m input directory.")
    ap.add_argument("--years", type=str, default="", help="Optional comma-separated years (e.g. 2022,2023).")
    ap.add_argument("--first-date", type=str, default="", help="Explicit inclusive start date cutoff (YYYY-MM-DD).")
    ap.add_argument("--last-date", type=str, default="", help="Explicit inclusive end date cutoff (YYYY-MM-DD).")
    ap.add_argument("--deadline", type=str, default="", help="Optional ISO-8601 UTC/aware stop deadline for checkpointed exit.")
    ap.add_argument("--workers", type=int, default=1, help="Simulation worker threads (forced to 1 in --smoke).")
    ap.add_argument("--smoke", action="store_true", help="1-worker, 1-week (5 sessions), 2 cash equities (+NIFTYBEES), 1 config under minute_tests/smoke.")
    ap.add_argument("--strategies", type=str, default=",".join(ALLOWED_STRATEGIES), help="Subset of fvg_retest,mss,turtle_soup,amd_session.")
    ap.add_argument("--caption-rules", action="store_true", help="Use the audited caption signal catalog and its structural targets.")
    ap.add_argument("--timeframes", default=",".join(TIMEFRAMES), help="Comma-separated subset of 1m,5m,1h.")
    ap.add_argument("--tp1", type=float, default=DEFAULT_TP1_R, help="Take-profit multiple in R (default 2.0).")
    ap.add_argument("--costs-bps", type=str, default="5,10,20", help="Slippage bps per side (default 5,10,20).")
    ap.add_argument("--hold-minutes", type=str, default="0,120", help="Holding clock limits in minutes; 0=15:15 IST square-off.")
    ap.add_argument("--limit-expiry-minutes", type=int, default=DEFAULT_LIMIT_EXPIRY_MINUTES, help="Limit-order expiry duration in minutes (default 180 = 1h entry_expiry 3).")
    ap.add_argument("--risk", type=float, default=DEFAULT_RISK, help="Risk per trade fraction (default 0.005).")
    ap.add_argument("--participation", type=float, default=DEFAULT_PARTICIPATION, help="Max volume fraction per bar (default 0.0 for unbiased TF comparison).")
    ap.add_argument("--warmup-sessions", type=int, default=DEFAULT_WARMUP_SESSIONS, help="Prior complete sessions prepended for feature warmup (default 20).")
    ap.add_argument("--retry-errors", action="store_true", help="Retry previously recorded status='error' evaluations.")
    ap.add_argument("--status", action="store_true", help="Show SQLite WAL checkpoint status and exit.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    raw_dir = args.raw_dir if args.raw_dir is not None else (args.out / "upstox_1m")
    run_mode = "smoke" if args.smoke else "full"
    run_out_dir = (args.out / "minute_tests" / "smoke") if args.smoke else (args.out / "minute_tests")

    if args.status:
        return _print_status(run_out_dir)

    if not raw_dir.exists() or not raw_dir.is_dir():
        print(f"Input directory not found: {raw_dir}", file=sys.stderr)
        return 2

    first_cutoff = _date_to_int(_date.fromisoformat(args.first_date)) if args.first_date.strip() else None
    last_cutoff = _date_to_int(_date.fromisoformat(args.last_date)) if args.last_date.strip() else None
    if first_cutoff is not None and last_cutoff is not None and first_cutoff > last_cutoff:
        print("--first-date cannot exceed --last-date", file=sys.stderr)
        return 2

    deadline_utc = _parse_deadline_utc(args.deadline) if args.deadline.strip() else None
    req_years = _parse_int_list(args.years) if args.years.strip() else []
    req_strategies = tuple(_parse_str_list(args.strategies))
    timeframes = tuple(_parse_str_list(args.timeframes))
    if not timeframes or set(timeframes) - set(TIMEFRAMES):
        raise ValueError(f"Expected timeframes from {TIMEFRAMES}")
    signals_module = wide_sig
    allowed = set(ALLOWED_STRATEGIES)
    if args.caption_rules:
        import indian_ict_wide_caption_signals as signals_module

        allowed.update(s for s in signals_module.PATCHES if "intraday" in signals_module.FAMILIES[s]["styles"])
    invalid_strats = [s for s in req_strategies if s not in allowed]
    if invalid_strats or not req_strategies:
        print(f"Invalid --strategies {invalid_strats}; allowed: {sorted(allowed)}", file=sys.stderr)
        return 2

    if args.smoke:
        workers = 1
        strategies: Tuple[str, ...] = (req_strategies[0] if args.strategies != ",".join(ALLOWED_STRATEGIES) else SMOKE_STRATEGY,)
        side_modes: Tuple[int, ...] = (SMOKE_SIDE_MODE,)
        costs_bps: Tuple[float, ...] = (SMOKE_COST_BPS,)
        hold_minutes_list: Tuple[int, ...] = (SMOKE_HOLD_MINUTES,)
    else:
        workers = max(1, int(args.workers))
        strategies = req_strategies
        side_modes = SIDE_MODES
        costs_bps = tuple(_parse_float_list(args.costs_bps))
        hold_minutes_list = tuple(_parse_int_list(args.hold_minutes))

    _install_signal_handlers()
    run_out_dir.mkdir(parents=True, exist_ok=True)
    revision = getattr(signals_module, "SIGNAL_REVISION", None)
    meta_path = run_out_dir / "run_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")).get("signal_revision") != revision:
        raise ValueError("Use a new minute-test output directory for changed strategy rules.")
    db = MinuteTestDB(run_out_dir / "results.sqlite")
    meta_payload = {
        "script_version": SCRIPT_VERSION,
        "run_mode": run_mode,
        "signal_revision": revision,
        "target_policy": "structural_where_defined" if args.caption_rules else "fixed_r",
        "raw_dir": str(raw_dir),
        "out_dir": str(run_out_dir),
        "updated_utc": _iso_utc(_utc_now()),
        "first_cutoff": args.first_date.strip() or "none",
        "last_cutoff": args.last_date.strip() or "none",
        "strategies": list(strategies),
        "profile": FIXED_PROFILE,
        "side_modes": list(side_modes),
        "costs_bps": list(costs_bps),
        "hold_minutes": list(hold_minutes_list),
        "limit_expiry_minutes": int(args.limit_expiry_minutes),
        "tp1_r": float(args.tp1),
        "risk_frac": float(args.risk),
        "participation": float(args.participation),
        "workers": workers,
        "disclosures": list(DISCLOSURES),
    }
    for k, v in meta_payload.items():
        db.set_meta(k, v)
    _atomic_write_json(run_out_dir / "run_meta.json", meta_payload)

    try:
        print(f"[init] mode={run_mode} raw={raw_dir} out={run_out_dir} workers={workers}", flush=True)
        _warmup_engine()
        done_ids = db.load_done_ids(retry_errors=args.retry_errors)
        hit_stop = False

        if args.smoke:
            yr, eq_syms, smoke_dates, smoke_data, raw_cov = _find_smoke_week_and_basket(
                raw_dir, req_years, first_cutoff, last_cutoff
            )
            cov_rows = _finalize_cov_rows(raw_cov, smoke_dates, eq_syms, yr)
            db.upsert_coverage(cov_rows)
            db.upsert_matched_sessions(_matched_session_rows(yr, smoke_dates, ()))
            prior_off = {s: 0 for s in eq_syms}
            print(
                f"[smoke] year={yr} equities={eq_syms} dates={_int_to_iso(smoke_dates[0])}..{_int_to_iso(smoke_dates[-1])} ({len(smoke_dates)} sessions)",
                flush=True,
            )
            for tf in timeframes:
                if _process_year_tf(
                    tf=tf, year=yr, run_mode=run_mode, equity_symbols=eq_syms,
                    all_dates=smoke_dates, trade_start_day_idx=0, symbol_days=smoke_data,
                    prior_session_offset=prior_off, strategies=strategies,
                    side_modes=side_modes, costs_bps=costs_bps,
                    hold_minutes_list=hold_minutes_list,
                    limit_expiry_minutes=int(args.limit_expiry_minutes),
                    tp1_r=float(args.tp1), risk_frac=float(args.risk),
                    participation=float(args.participation), workers=1,
                    db=db, done_ids=done_ids, deadline_utc=deadline_utc,
                    signals_module=signals_module,
                ):
                    hit_stop = True
                    break
                db.set_meta("updated_utc", _iso_utc(_utc_now()))
                db.export_all_and_summarize(run_out_dir)
        else:
            years = req_years if req_years else _discover_years(raw_dir, COLLECTOR_BASKET, first_cutoff, last_cutoff)
            if not years:
                raise RuntimeError(f"No *.csv.gz partitions found under {raw_dir} matching cutoffs.")
            prev_year_tail: Dict[str, Dict[int, np.ndarray]] = {}
            prev_year_dates: List[int] = []
            prev_year_num: Optional[int] = None
            cum_sessions: Dict[str, int] = {s: 0 for s in CASH_EQUITY_BASKET}

            for yr in sorted(years):
                if _deadline_reached(deadline_utc):
                    hit_stop = True
                    break
                raw_cov: List[Dict[str, Any]] = []
                yr_data: Dict[str, Dict[int, np.ndarray]] = {}
                for sym in COLLECTOR_BASKET:
                    days, st = _load_symbol_year_1m(raw_dir, sym, yr, first_cutoff, last_cutoff)
                    raw_cov.append(st)
                    yr_data[sym] = days

                bench_days = yr_data.get(BENCHMARK_SYMBOL, {})
                if not bench_days:
                    print(f"[warn] {yr}: NIFTYBEES has 0 complete sessions; skipping year.", flush=True)
                    db.upsert_coverage(_finalize_cov_rows(raw_cov, (), (), yr))
                    continue

                active_eq = [s for s in CASH_EQUITY_BASKET if len(yr_data.get(s, {})) > 0]
                if not active_eq:
                    print(f"[warn] {yr}: 0 cash equities have complete sessions; skipping year.", flush=True)
                    db.upsert_coverage(_finalize_cov_rows(raw_cov, (), (), yr))
                    continue

                matched_set = set(bench_days.keys())
                for s in active_eq:
                    matched_set &= set(yr_data[s].keys())
                trade_dates = sorted(matched_set)

                cov_rows = _finalize_cov_rows(raw_cov, trade_dates, active_eq, yr)
                db.upsert_coverage(cov_rows)
                if not trade_dates:
                    print(f"[warn] {yr}: 0 matched complete sessions across NIFTYBEES + {len(active_eq)} equities.", flush=True)
                    continue

                # Prepend bounded warmup sessions strictly from immediately prior year when available.
                use_warmup = (
                    args.warmup_sessions > 0
                    and prev_year_num == yr - 1
                    and len(prev_year_dates) > 0
                    and all(s in prev_year_tail for s in active_eq)
                    and BENCHMARK_SYMBOL in prev_year_tail
                )
                warmup_dates: List[int] = []
                combined_data: Dict[str, Dict[int, np.ndarray]] = {}
                prior_off: Dict[str, int] = {}
                if use_warmup:
                    w_n = min(int(args.warmup_sessions), len(prev_year_dates))
                    warmup_dates = list(prev_year_dates[-w_n:])
                    for sym in [BENCHMARK_SYMBOL] + active_eq:
                        merged = {d: prev_year_tail[sym][d] for d in warmup_dates}
                        merged.update({d: yr_data[sym][d] for d in trade_dates})
                        combined_data[sym] = merged
                    for s in active_eq:
                        prior_off[s] = max(0, cum_sessions.get(s, 0) - w_n)
                else:
                    for sym in [BENCHMARK_SYMBOL] + active_eq:
                        combined_data[sym] = {d: yr_data[sym][d] for d in trade_dates}
                    for s in active_eq:
                        prior_off[s] = cum_sessions.get(s, 0)

                all_dates = warmup_dates + trade_dates
                db.upsert_matched_sessions(_matched_session_rows(yr, trade_dates, warmup_dates))
                print(
                    f"[year] {yr}: matched={len(trade_dates)} sessions ({_int_to_iso(trade_dates[0])}..{_int_to_iso(trade_dates[-1])}), "
                    f"warmup={len(warmup_dates)}, active_eq={len(active_eq)}/{len(CASH_EQUITY_BASKET)}",
                    flush=True,
                )

                for tf in timeframes:
                    if _process_year_tf(
                        tf=tf, year=yr, run_mode=run_mode, equity_symbols=active_eq,
                        all_dates=all_dates, trade_start_day_idx=len(warmup_dates),
                        symbol_days=combined_data, prior_session_offset=prior_off,
                        strategies=strategies, side_modes=side_modes,
                        costs_bps=costs_bps, hold_minutes_list=hold_minutes_list,
                        limit_expiry_minutes=int(args.limit_expiry_minutes),
                        tp1_r=float(args.tp1), risk_frac=float(args.risk),
                        participation=float(args.participation), workers=workers,
                        db=db, done_ids=done_ids, deadline_utc=deadline_utc,
                        signals_module=signals_module,
                    ):
                        hit_stop = True
                        break
                    db.set_meta("updated_utc", _iso_utc(_utc_now()))
                    db.export_all_and_summarize(run_out_dir)

                # Retain only bounded tail of current year for next year's causal warmup.
                keep_n = max(0, int(args.warmup_sessions))
                if keep_n > 0:
                    prev_year_dates = list(trade_dates[-keep_n:])
                    prev_year_tail = {
                        sym: {d: yr_data[sym][d] for d in prev_year_dates}
                        for sym in [BENCHMARK_SYMBOL] + active_eq
                    }
                    prev_year_num = yr
                else:
                    prev_year_dates = []
                    prev_year_tail = {}
                    prev_year_num = yr
                for s in active_eq:
                    cum_sessions[s] = cum_sessions.get(s, 0) + len(trade_dates)

                del yr_data, combined_data
                gc.collect()
                if hit_stop:
                    break

        db.set_meta("updated_utc", _iso_utc(_utc_now()))
        db.set_meta("run_status", "checkpointed_stopped" if hit_stop else "completed")
        summary = db.export_all_and_summarize(run_out_dir)
        _atomic_write_json(
            run_out_dir / "summary_status.json",
            {
                "run_mode": run_mode,
                "status": "checkpointed_stopped" if hit_stop else "completed",
                "updated_utc": _iso_utc(_utc_now()),
                **summary,
            },
        )
        print(f"[done] status={'stopped' if hit_stop else 'completed'} {json.dumps(summary)}", flush=True)
        return 0
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print(f"[fatal] {err}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        try:
            db.set_meta("run_status", "fatal")
            db.set_meta("last_error", err)
            db.export_all_and_summarize(run_out_dir)
        except Exception:
            pass
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
