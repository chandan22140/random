#!/usr/bin/env python3
"""Overnight resumable research runner for wide Indian equity ICT/SMC strategies.

Coordinates ``indian_ict_wide_data``, ``indian_ict_wide_signals``, and the
audited ``indian_joint_engine.simulate`` kernel across years, timeframes,
execution sleeves, stock cohorts, nearby strategy profiles, risk/execution
variants, and cost/participation sensitivities with strict causal hygiene,
SQLite WAL checkpointing, checksummed selection freeze, and bounded RAM.

Constraints & modeling disclosures:
- Local data only; no broker APIs, no credentials, no network access.
- 2023/2024 serve as historical selection folds; 2025 (validation) and 2026
  (through latest local data) were previously examined in this workspace —
  there is NO new independent out-of-sample holdout.
- Cash-intraday shorting (1h/2h) is modeled as theoretically available with
  full-notional collateral reservation (no leverage) and mandatory square-off
  at 15:15 IST; borrow/circuit/ban restrictions are not evidenced locally.
- Delivery (1h/2h/1d) and weekly (1w) sleeves are strictly long-only.
- Board lots use historical ``lot_size`` when provided; otherwise 1 only for
  NORMAL ordinary equities. PCA, IPO, and other flagged/restricted cohorts
  plus fund/ETF cohorts are retained strictly as labeled descriptive studies.
- Official Nifty500 ``industry.csv`` is a descriptive as-of current snapshot,
  NOT temporal point-in-time membership.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sqlite3
import sys
import threading
import time
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover - allows --status without numba import issues
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap


RUNNER_VERSION = "1.0.1"
DEFAULT_OUT_DIR = Path("output/indian_ict_overnight")
INITIAL_CAPITAL = 1_000_000.0
IST_TZ = timezone(timedelta(hours=5, minutes=30))

DEFAULT_YEARS = (2023, 2024, 2025, 2026)
SELECTION_YEARS = (2023, 2024)
VALIDATION_YEARS = (2025,)
EXAMINED_LATEST_YEARS = (2026,)

# Timeframes ordered fastest/broadest first so Stage A/B achieve full strategy
# breadth rapidly before heavier intraday panels.
TIMEFRAME_ORDER = ("1d", "1w", "2h", "1h")
INTRADAY_TFS = ("1h", "2h")
DELIVERY_TFS = ("1h", "2h", "1d")
WEEKLY_TFS = ("1w",)

AGE_GATE_SESSIONS = 60
SEASONED_PRIOR_DAYS = 200
DEFAULT_PARTICIPATION = 0.01  # 1% of causal prior-20 observed bar volume
CORE_PAIRED_COSTS_BPS = (5.0, 10.0)
SENSITIVITY_COSTS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
SENSITIVITY_PARTICIPATIONS = (0.005, 0.01, 0.02, 0.05, 0.0)
CRORE_INR = 1e7

SIDE_LABELS = {0: "long", 1: "short", 2: "long_short"}
FOLD_ROLES = {
    2023: "selection",
    2024: "selection",
    2025: "validation",
    2026: "examined_latest",
}

PARAM_NAMES = (
    "side_mode",
    "swing_idx",
    "atr_idx",
    "atr_buffer",
    "stop_buffer_pct",
    "min_stop",
    "max_stop",
    "tp1",
    "tp2",
    "entry_expiry",
    "timeout",
    "be_mode",
    "be_speed",
    "be_volume",
    "be_offset",
    "be_candle",
    "partial",
    "trail_mode",
    "trail_atr",
    "sma",
    "polarity",
    "room",
    "mkt_trend",
    "max_mkt_dd",
    "min_breadth",
    "max_breadth",
    "slots",
    "max_weight",
    "risk",
    "max_new_day",
    "universe",
)
P_INDEX = {name: i for i, name in enumerate(PARAM_NAMES)}

CORE_NON_UNIVERSE_PARAMS_BY_SLEEVE: Dict[str, Dict[str, float]] = {
    "intraday": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.002,
        "max_stop": 0.08,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 3,
        "timeout": 0,  # 15:15 IST square-off handles intraday exit
        "be_mode": 0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0,
        "partial": 1.0,
        "trail_mode": 0,
        "trail_atr": 0.0,
        "sma": 0,
        "polarity": 0,
        "room": 0.0,
        "mkt_trend": 0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5,
    },
    "delivery": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.005,
        "max_stop": 0.20,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 5,
        "timeout": 20,  # adjusted per tf below
        "be_mode": 0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0,
        "partial": 1.0,
        "trail_mode": 0,
        "trail_atr": 0.0,
        "sma": 0,
        "polarity": 0,
        "room": 0.0,
        "mkt_trend": 0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5,
    },
    "weekly": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.01,
        "max_stop": 0.30,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 2,
        "timeout": 12,
        "be_mode": 0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0,
        "partial": 1.0,
        "trail_mode": 0,
        "trail_atr": 0.0,
        "sma": 0,
        "polarity": 0,
        "room": 0.0,
        "mkt_trend": 0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5,
    },
}

DEFAULT_TIMEOUT_BY_SLEEVE_TF = {
    ("intraday", "1h"): 0,
    ("intraday", "2h"): 0,
    ("delivery", "1h"): 35,   # ~5 trading days
    ("delivery", "2h"): 20,   # ~5 trading days
    ("delivery", "1d"): 20,   # ~4 weeks
    ("weekly", "1w"): 12,     # ~12 weeks
}

TIMEOUT_SWEEP_BY_SLEEVE_TF = {
    ("intraday", "1h"): (0, 2, 4, 6),
    ("intraday", "2h"): (0, 2, 3),
    ("delivery", "1h"): (14, 35, 70, 140),
    ("delivery", "2h"): (8, 20, 40, 80),
    ("delivery", "1d"): (5, 10, 20, 40, 60),
    ("weekly", "1w"): (4, 8, 12, 26, 52),
}

LIQUIDITY_CATEGORIES = (
    ("liq_50cr_plus", "Liquidity >=50 Cr/day (prior median)"),
    ("liq_5_50cr", "Liquidity 5-50 Cr/day (prior median)"),
    ("liq_0p5_5cr", "Liquidity 0.5-5 Cr/day (prior median)"),
    ("liq_0p05_0p5cr", "Liquidity 0.05-0.5 Cr/day (prior median)"),
    ("liq_lt_0p05cr_or_insuff", "Liquidity <0.05 Cr/day or insufficient prior"),
)
CAP_CATEGORIES = (
    ("cap_large", "AMFI Large Cap (year-start)"),
    ("cap_mid", "AMFI Mid Cap (year-start)"),
    ("cap_small", "AMFI Small Cap (year-start)"),
    ("cap_unmapped", "AMFI Unmapped (year-start)"),
)
HISTORY_CATEGORIES = (
    ("hist_seasoned", "Prior >=200 sessions (~1y seasoned)"),
    ("hist_new_or_limited", "Prior <200 sessions (new/limited)"),
)

STOP_EVENT = threading.Event()


def _install_signal_handlers() -> None:
    def _handler(signum, _frame):
        STOP_EVENT.set()
        print(f"\n[signal {signum}] Stop requested; finishing in-flight tasks and checkpointing...", flush=True)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handler)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Time, formatting, memory, and atomic IO helpers
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_ist(dt: datetime) -> str:
    return dt.astimezone(IST_TZ).strftime("%Y-%m-%d %H:%M:%S IST")


def _parse_deadline_utc(raw: str) -> datetime:
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    if x is None:
        return default
    try:
        v = float(x)
    except Exception:
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return v


def _fmt_num(x: Any, digits: int = 2, suffix: str = "") -> str:
    v = _safe_float(x)
    if v is None:
        return "NA"
    return f"{v:.{digits}f}{suffix}"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")


def _sanitize_slug(raw: str) -> str:
    out = []
    for ch in str(raw).strip().lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-", "/", "&", "_", "."):
            if not out or out[-1] != "_":
                out.append("_")
    s = "".join(out).strip("_")
    return s or "unknown"


def _get_rss_mb() -> float:
    """Return resident memory in MB without external dependencies."""
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_memory_info.argtypes = (
                wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD,
            )
            get_memory_info.restype = wintypes.BOOL
            if get_memory_info(wintypes.HANDLE(-1), ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _file_sha256(path: Path) -> str:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Causal Numba kernels for ATR14, prev-20 observed vavg, and signal packing
# ---------------------------------------------------------------------------

@njit(cache=True)
def _calc_atr14_causal_numba(h, l, c):
    """Strictly causal Wilder ATR14 per symbol, skipping NaN/invalid bars."""
    t_len = h.shape[0]
    n_sym = h.shape[1]
    out = np.full((1, t_len, n_sym), np.nan, dtype=np.float32)
    prev_c = np.full(n_sym, np.nan, dtype=np.float64)
    has_prev = np.zeros(n_sym, dtype=np.int8)
    count = np.zeros(n_sym, dtype=np.int64)
    tr_sum = np.zeros(n_sym, dtype=np.float64)
    atr_cur = np.zeros(n_sym, dtype=np.float64)

    for t in range(t_len):
        for j in range(n_sym):
            hv = float(h[t, j])
            lv = float(l[t, j])
            cv = float(c[t, j])
            if not (math.isfinite(hv) and math.isfinite(lv) and math.isfinite(cv)):
                continue
            if hv <= 0.0 or lv <= 0.0 or cv <= 0.0 or hv < lv:
                continue
            if has_prev[j] != 0:
                pc = prev_c[j]
                tr1 = hv - lv
                tr2 = abs(hv - pc)
                tr3 = abs(lv - pc)
                tr = tr1 if tr1 >= tr2 else tr2
                if tr3 > tr:
                    tr = tr3
            else:
                tr = hv - lv
                has_prev[j] = 1
            prev_c[j] = cv

            cnt = count[j] + 1
            count[j] = cnt
            if cnt < 14:
                tr_sum[j] += tr
            elif cnt == 14:
                tr_sum[j] += tr
                val = tr_sum[j] / 14.0
                atr_cur[j] = val
                out[0, t, j] = np.float32(val)
            else:
                val = (atr_cur[j] * 13.0 + tr) / 14.0
                atr_cur[j] = val
                out[0, t, j] = np.float32(val)
    return out


@njit(cache=True)
def _calc_vavg20_prev_observed_numba(v):
    """Strictly causal mean of the previous 20 observed valid volume bars (< t)."""
    t_len = v.shape[0]
    n_sym = v.shape[1]
    out = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    ring = np.zeros((20, n_sym), dtype=np.float64)
    head = np.zeros(n_sym, dtype=np.int64)
    cnt = np.zeros(n_sym, dtype=np.int64)

    for t in range(t_len):
        for j in range(n_sym):
            n_obs = cnt[j]
            if n_obs > 0:
                s = 0.0
                for k in range(n_obs):
                    s += ring[k, j]
                out[t, j] = np.float32(s / float(n_obs))

            vv = float(v[t, j])
            if math.isfinite(vv) and vv >= 0.0:
                idx = head[j]
                ring[idx, j] = vv
                idx += 1
                if idx == 20:
                    idx = 0
                head[j] = idx
                if n_obs < 20:
                    cnt[j] = n_obs + 1
    return out


@njit(cache=True)
def _pack_custom_signals_numba(
    o, h, l, c, age, side, entry, stop_anchor, age_gate
):
    """Pack standalone strategy signals into engine ob/ob_high/ob_low/trend arrays.

    Engine contract for custom standalone strategies:
      - Long  (side > 0): ob bit 1, ob_high = entry, ob_low = stop_anchor, trend = +1
      - Short (side < 0): ob bit 2, ob_high = stop_anchor, ob_low = entry, trend = -1
    """
    t_len = o.shape[0]
    n_sym = o.shape[1]
    ob = np.zeros((t_len, n_sym), dtype=np.int8)
    ob_high = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    ob_low = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    trend = np.zeros((1, t_len, n_sym), dtype=np.int8)

    eligible_bars = 0
    long_cnt = 0
    short_cnt = 0
    invalid_geom = 0
    stock_has_sig = np.zeros(n_sym, dtype=np.int8)

    for t in range(t_len):
        for j in range(n_sym):
            ov = float(o[t, j])
            hv = float(h[t, j])
            lv = float(l[t, j])
            cv = float(c[t, j])
            if not (math.isfinite(ov) and math.isfinite(hv) and math.isfinite(lv) and math.isfinite(cv)):
                continue
            if ov <= 0.0 or hv <= 0.0 or lv <= 0.0 or cv <= 0.0 or hv < lv:
                continue
            av = float(age[t, j])
            if not (math.isfinite(av) and av >= float(age_gate)):
                continue

            eligible_bars += 1
            sd = int(side[t, j])
            if sd == 0:
                continue

            ev = float(entry[t, j])
            sv = float(stop_anchor[t, j])
            if not (math.isfinite(ev) and math.isfinite(sv) and ev > 0.0 and sv > 0.0):
                invalid_geom += 1
                continue

            if sd > 0:
                if ev <= sv:
                    invalid_geom += 1
                    continue
                ob[t, j] = 1
                ob_high[t, j] = np.float32(ev)
                ob_low[t, j] = np.float32(sv)
                trend[0, t, j] = 1
                long_cnt += 1
                stock_has_sig[j] = 1
            else:
                if sv <= ev:
                    invalid_geom += 1
                    continue
                ob[t, j] = 2
                ob_high[t, j] = np.float32(sv)
                ob_low[t, j] = np.float32(ev)
                trend[0, t, j] = -1
                short_cnt += 1
                stock_has_sig[j] = 1

    active_stocks = 0
    for j in range(n_sym):
        if stock_has_sig[j] != 0:
            active_stocks += 1

    return ob, ob_high, ob_low, trend, eligible_bars, long_cnt, short_cnt, invalid_geom, active_stocks


@njit(cache=True)
def _signal_stats_for_indices_numba(ob, age, o, h, l, c, col_idx, age_gate):
    """Fast signal/eligibility counts for a cohort column subset."""
    t_len = ob.shape[0]
    n_sub = col_idx.shape[0]
    eligible_bars = 0
    long_cnt = 0
    short_cnt = 0
    active_stocks = 0

    for k in range(n_sub):
        j = col_idx[k]
        has_sig = 0
        for t in range(t_len):
            ov = float(o[t, j])
            hv = float(h[t, j])
            lv = float(l[t, j])
            cv = float(c[t, j])
            if not (math.isfinite(ov) and math.isfinite(hv) and math.isfinite(lv) and math.isfinite(cv)):
                continue
            if ov <= 0.0 or hv <= 0.0 or lv <= 0.0 or cv <= 0.0 or hv < lv:
                continue
            av = float(age[t, j])
            if not (math.isfinite(av) and av >= float(age_gate)):
                continue
            eligible_bars += 1
            mask = int(ob[t, j])
            if mask == 1:
                long_cnt += 1
                has_sig = 1
            elif mask == 2:
                short_cnt += 1
                has_sig = 1
        if has_sig != 0:
            active_stocks += 1
    return eligible_bars, long_cnt, short_cnt, active_stocks


# ---------------------------------------------------------------------------
# Coercion, metadata CSVs, cohorts, and causal NIFTYBEES regime builder
# ---------------------------------------------------------------------------

def _coerce_dates_int64(dates_raw: Any) -> np.ndarray:
    arr = np.asarray(dates_raw)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr.astype(np.int64))
    if np.issubdtype(arr.dtype, np.datetime64):
        s_arr = arr.astype("datetime64[D]").astype(str)
        return np.ascontiguousarray([int(x.replace("-", "")) for x in s_arr], dtype=np.int64)
    out = np.empty(arr.shape[0], dtype=np.int64)
    for i, val in enumerate(arr):
        if isinstance(val, (int, np.integer)):
            out[i] = int(val)
        else:
            txt = str(val).strip().replace("-", "").replace("/", "")[:8]
            out[i] = int(txt) if txt.isdigit() else 0
    return out


def _coerce_minutes_int64(minutes_raw: Any) -> np.ndarray:
    arr = np.asarray(minutes_raw)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr.astype(np.int64))
    f = arr.astype(np.float64)
    f = np.where(np.isfinite(f), f, 0.0)
    return np.ascontiguousarray(np.rint(f).astype(np.int64))


def _coerce_str_array(raw: Any, length: int) -> List[str]:
    if raw is None:
        return [""] * length
    arr = list(raw)
    if len(arr) != length:
        raise ValueError(f"Expected 1-D array of length {length}, got {len(arr)}")
    out: List[str] = []
    for item in arr:
        if item is None:
            out.append("")
        elif isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="ignore").strip())
        else:
            txt = str(item).strip()
            out.append("" if txt.lower() in ("nan", "none", "null") else txt)
    return out


def _normalize_amfi_category(raw: str) -> str:
    txt = str(raw).strip().lower()
    if not txt:
        return "unmapped"
    if "large" in txt:
        return "large"
    if "mid" in txt:
        return "mid"
    if "small" in txt:
        return "small"
    return "unmapped"


def _load_cap_csv(path: Optional[Path]) -> Tuple[Dict[Tuple[int, str], str], bool, List[str]]:
    warnings: List[str] = []
    mapping: Dict[Tuple[int, str], str] = {}
    if path is None or not path.exists():
        warnings.append(f"AMFI cap.csv not found at {path}; cap_large/cap_mid/cap_small unavailable (all mapped to cap_unmapped).")
        return mapping, False, warnings
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                warnings.append(f"AMFI cap.csv at {path} has no header row.")
                return mapping, False, warnings
            cols = {c.strip().lower(): c for c in reader.fieldnames}
            if not {"year", "isin", "amfi_category"}.issubset(cols):
                warnings.append(
                    f"AMFI cap.csv at {path} missing required columns year,isin,amfi_category (got {reader.fieldnames})."
                )
                return mapping, False, warnings
            for row in reader:
                yr_raw = str(row.get(cols["year"], "")).strip()
                isin = str(row.get(cols["isin"], "")).strip().upper()
                cat = _normalize_amfi_category(str(row.get(cols["amfi_category"], "")))
                if not yr_raw.isdigit() or not isin:
                    continue
                mapping[(int(yr_raw), isin)] = cat
    except Exception as exc:
        warnings.append(f"Failed reading AMFI cap.csv at {path}: {exc}")
        return {}, False, warnings
    if not mapping:
        warnings.append(f"AMFI cap.csv at {path} loaded 0 valid rows.")
        return mapping, False, warnings
    return mapping, True, warnings


def _load_industry_csv(path: Optional[Path]) -> Tuple[Dict[str, str], bool, List[str]]:
    warnings: List[str] = []
    mapping: Dict[str, str] = {}
    if path is None or not path.exists():
        warnings.append(f"Nifty500 industry.csv not found at {path}; industry cohorts unavailable (all mapped to ind_unknown).")
        return mapping, False, warnings
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                warnings.append(f"Nifty500 industry.csv at {path} has no header row.")
                return mapping, False, warnings
            cols = {c.strip().lower(): c for c in reader.fieldnames}
            if not {"isin", "industry"}.issubset(cols):
                warnings.append(
                    f"Nifty500 industry.csv at {path} missing required columns isin,industry (got {reader.fieldnames})."
                )
                return mapping, False, warnings
            for row in reader:
                isin = str(row.get(cols["isin"], "")).strip().upper()
                ind = str(row.get(cols["industry"], "")).strip()
                if isin and ind:
                    mapping[isin] = ind
    except Exception as exc:
        warnings.append(f"Failed reading Nifty500 industry.csv at {path}: {exc}")
        return {}, False, warnings
    if not mapping:
        warnings.append(f"Nifty500 industry.csv at {path} loaded 0 valid rows.")
        return mapping, False, warnings
    return mapping, True, warnings


def _classify_security(symbol: str, isin: str, security: str, sec_col_present: bool) -> Tuple[bool, bool, str]:
    """Return (is_ordinary_equity, is_fund_etf, sec_flag)."""
    sym_u = symbol.strip().upper()
    isin_u = isin.strip().upper()
    sec_u = security.strip().upper()

    fund_tokens = ("ETF", "MUTUAL", "FUND", "REIT", "INVIT", "INDEX FUND", "GOLDETF", "LIQUIDETF")
    is_fund_etf = (
        isin_u.startswith("INF")
        or any(tok in sec_u for tok in fund_tokens)
        or sec_u in ("MF", "BEES", "ETF_FUND")
        or sym_u.endswith("BEES")
        or sym_u.endswith("ETF")
        or sym_u.endswith("IETF")
    )
    if is_fund_etf:
        return False, True, sec_u or "FUND_ETF"

    if "PCA" in sec_u:
        return False, False, "PCA"
    if "IPO" in sec_u:
        return False, False, "IPO"
    if isin_u and not isin_u.startswith("INE"):
        return False, False, "OTHER"
    if sec_u in ("NORMAL", "EQ", "EQUITY", "ORDINARY", "ORD", "REGULAR"):
        return True, False, "NORMAL"
    if sec_u == "":
        # If security column was absent/blank, classify non-INF equities as ordinary
        # only with an explicit panel-level warning emitted elsewhere.
        return True, False, "NORMAL" if sec_col_present else "NORMAL_INFERRED"
    # Other explicit flags (BE, BZ, T2T, SM, ST, GSM, ASM, SUSPENDED, etc.)
    return False, False, _sanitize_slug(sec_u).upper()


def _sort_cohort_indices(
    indices: Sequence[int],
    prior_turnover: np.ndarray,
    symbols: Sequence[str],
    isins: Sequence[str],
) -> np.ndarray:
    """Sort deterministically by descending prior_turnover then symbol/ISIN.

    Matches indian_joint_engine's fixed turnover column-order slot priority.
    """
    def _key(j: int):
        tv = float(prior_turnover[j]) if math.isfinite(float(prior_turnover[j])) else -1.0
        return (-tv, symbols[j].upper(), isins[j].upper(), j)

    return np.asarray(sorted(indices, key=_key), dtype=np.int32)


def _compute_daily_slice_indices(dates: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unique consecutive session dates and the last bar index per session."""
    t_len = dates.shape[0]
    if t_len == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    uniq_dates: List[int] = []
    last_idx: List[int] = []
    prev = int(dates[0])
    for t in range(1, t_len):
        cur = int(dates[t])
        if cur != prev:
            uniq_dates.append(prev)
            last_idx.append(t - 1)
            prev = cur
    uniq_dates.append(prev)
    last_idx.append(t_len - 1)
    return np.asarray(uniq_dates, dtype=np.int64), np.asarray(last_idx, dtype=np.int64)


def _build_lagged_market_regime(
    dates_full: np.ndarray,
    bench_c_full: Optional[np.ndarray],
    close_full: np.ndarray,
    ordinary_indices: np.ndarray,
    tf: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build strictly causal lagged NIFTYBEES regime matrix [T_full, 3].

    Columns match indian_joint_engine contract:
      0: mkt_trend (+1.0 bull, -1.0 bear, NaN unavailable)
      1: mkt_dd    (non-positive fractional drawdown from rolling 1y high)
      2: mkt_br    (fraction of valid ordinary equities above 20-session SMA)

    Every bar on session s uses ONLY information from sessions strictly <= s-1
    (or strictly prior bar t-1 for 1w), eliminating intraday lookahead.
    """
    t_len = dates_full.shape[0]
    market = np.full((t_len, 3), np.nan, dtype=np.float64)
    info: Dict[str, Any] = {
        "benchmark_available": False,
        "regime_rule": "lagged_prev_session_NIFTYBEES_close_vs_SMA50" if tf != "1w" else "lagged_prev_bar_NIFTYBEES_close_vs_SMA10",
    }
    if t_len == 0:
        return market, np.zeros(0, dtype=np.float64), info

    uniq_dates, last_idx = _compute_daily_slice_indices(dates_full)
    n_sess = uniq_dates.shape[0]

    # Map each bar to its session index.
    bar_sess = np.empty(t_len, dtype=np.int64)
    s_cur = 0
    for t in range(t_len):
        if int(dates_full[t]) != int(uniq_dates[s_cur]):
            s_cur += 1
        bar_sess[t] = s_cur

    sma_win = 10 if tf == "1w" else 50
    dd_win = 52 if tf == "1w" else 252
    br_win = 4 if tf == "1w" else 20

    sess_trend = np.full(n_sess, np.nan, dtype=np.float64)
    sess_dd = np.full(n_sess, np.nan, dtype=np.float64)
    sess_br = np.full(n_sess, np.nan, dtype=np.float64)

    if bench_c_full is not None and bench_c_full.shape[0] == t_len:
        bench_sess = np.full(n_sess, np.nan, dtype=np.float64)
        for s in range(n_sess):
            start_i = 0 if s == 0 else int(last_idx[s - 1]) + 1
            end_i = int(last_idx[s])
            for t in range(end_i, start_i - 1, -1):
                bv = float(bench_c_full[t])
                if math.isfinite(bv) and bv > 0.0:
                    bench_sess[s] = bv
                    break

        valid_count = int(np.isfinite(bench_sess).sum())
        if valid_count > 0:
            info["benchmark_available"] = True
            valid_hist: List[float] = []
            for s in range(n_sess):
                # Compute regime strictly from sessions < s.
                if len(valid_hist) >= sma_win:
                    sma_val = sum(valid_hist[-sma_win:]) / float(sma_win)
                    prev_b = valid_hist[-1]
                    if prev_b > sma_val:
                        sess_trend[s] = 1.0
                    elif prev_b < sma_val:
                        sess_trend[s] = -1.0
                    else:
                        sess_trend[s] = 0.0
                if len(valid_hist) >= 2:
                    look = valid_hist[-dd_win:] if len(valid_hist) >= dd_win else valid_hist
                    pk = max(look)
                    if pk > 0.0:
                        sess_dd[s] = (valid_hist[-1] - pk) / pk
                bv = float(bench_sess[s])
                if math.isfinite(bv) and bv > 0.0:
                    valid_hist.append(bv)

    # Causal lagged breadth on ordinary equity daily closes (< s).
    if ordinary_indices.size > 0 and n_sess > br_win:
        # Sub-slice only session closes for ordinary equities -> tiny array [n_sess, N_ord].
        ord_closes = np.asarray(close_full[np.ix_(last_idx, ordinary_indices)], dtype=np.float32)
        finite_m = np.isfinite(ord_closes) & (ord_closes > 0.0)
        vals = np.where(finite_m, ord_closes, 0.0).astype(np.float64)
        cnts = finite_m.astype(np.int32)
        cs_val = np.vstack([np.zeros((1, vals.shape[1]), dtype=np.float64), np.cumsum(vals, axis=0)])
        cs_cnt = np.vstack([np.zeros((1, cnts.shape[1]), dtype=np.int32), np.cumsum(cnts, axis=0)])
        for s in range(br_win, n_sess):
            # Strict lag: use window [s - br_win, s - 1] (ends at s-1, never s!).
            w_cnt = cs_cnt[s] - cs_cnt[s - br_win]
            w_sum = cs_val[s] - cs_val[s - br_win]
            ok = (w_cnt >= max(2, br_win // 2)) & finite_m[s - 1]
            denom = int(ok.sum())
            if denom > 0:
                sma_arr = np.where(ok, w_sum / np.maximum(w_cnt, 1), np.nan)
                above = np.sum(ok & (ord_closes[s - 1] > sma_arr))
                sess_br[s] = float(above) / float(denom)

    market[:, 0] = sess_trend[bar_sess]
    market[:, 1] = sess_dd[bar_sess]
    market[:, 2] = sess_br[bar_sess]
    return market, sess_trend, info


def _compute_benchmark_metrics(bench_c_trade: Optional[np.ndarray], dates_trade: np.ndarray, tf: str = "1d") -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if bench_c_trade is None or dates_trade.size == 0:
        return None, None, None
    uniq_dates, last_idx = _compute_daily_slice_indices(dates_trade)
    n_days = uniq_dates.shape[0]
    eq = np.full(n_days, np.nan, dtype=np.float64)
    for d in range(n_days):
        start_i = 0 if d == 0 else int(last_idx[d - 1]) + 1
        end_i = int(last_idx[d])
        for t in range(end_i, start_i - 1, -1):
            bv = float(bench_c_trade[t])
            if math.isfinite(bv) and bv > 0.0:
                eq[d] = bv
                break
    valid = eq[np.isfinite(eq) & (eq > 0.0)]
    if valid.size < 2:
        return None, None, None
    ret_pct = ((valid[-1] / valid[0]) - 1.0) * 100.0
    peaks = np.maximum.accumulate(valid)
    max_dd_pct = float(np.max((peaks - valid) / peaks) * 100.0)
    rets = np.diff(valid) / valid[:-1]
    sharpe = None
    if rets.size >= 2:
        sd = float(np.std(rets, ddof=1))
        if sd > 1e-12:
            sharpe = float((np.mean(rets) / sd) * math.sqrt(52.0 if tf == "1w" else 252.0))
    return float(ret_pct), float(max_dd_pct), sharpe


# ---------------------------------------------------------------------------
# Derived metrics from engine output (metrics, equity_daily)
# ---------------------------------------------------------------------------

def _derive_extra_metrics(
    metrics_vec: np.ndarray,
    equity_daily: np.ndarray,
    daily_regime: np.ndarray,
    tf: str,
    bench_ret_pct: Optional[float],
) -> Dict[str, Any]:
    net_ret = float(metrics_vec[0])
    max_dd = float(metrics_vec[1])
    trades = int(round(float(metrics_vec[2])))
    win_rate = float(metrics_vec[3])
    pf_raw = float(metrics_vec[4])
    total_fees = float(metrics_vec[5])
    long_trades = int(round(float(metrics_vec[6])))
    short_trades = int(round(float(metrics_vec[7])))
    sharpe_raw = float(metrics_vec[8])
    if tf == "1w":
        sharpe_raw *= math.sqrt(52.0 / 252.0)

    pf_infinite = bool(math.isinf(pf_raw) and pf_raw > 0)
    pf_val = None if (math.isnan(pf_raw) or math.isinf(pf_raw)) else pf_raw
    sharpe_val = None if (math.isnan(sharpe_raw) or math.isinf(sharpe_raw)) else sharpe_raw

    n_days = int(equity_daily.shape[0])
    ann_factor = 52.0 if tf == "1w" else 252.0
    cagr_pct = None
    daily_vol_pct = None
    sortino = None
    calmar = None
    active_eq_days_pct = 0.0
    positive_days_pct = 0.0
    worst_day_pct = 0.0
    best_day_pct = 0.0
    bull_ret_pct = None
    bear_ret_pct = None
    neutral_ret_pct = None
    bull_days = 0
    bear_days = 0
    neutral_days = 0

    if n_days >= 1:
        final_eq = float(equity_daily[-1])
        if n_days >= 2 and final_eq > 0.0:
            cagr_pct = ((final_eq / INITIAL_CAPITAL) ** (ann_factor / float(n_days)) - 1.0) * 100.0
        prev_eq = np.empty(n_days, dtype=np.float64)
        prev_eq[0] = INITIAL_CAPITAL
        if n_days > 1:
            prev_eq[1:] = equity_daily[:-1]
        safe_prev = np.where(prev_eq > 0.0, prev_eq, np.nan)
        daily_ret = (equity_daily - prev_eq) / safe_prev
        finite_r = daily_ret[np.isfinite(daily_ret)]
        if finite_r.size > 0:
            active_eq_days_pct = float(np.mean(np.abs(finite_r) > 1e-9) * 100.0)
            positive_days_pct = float(np.mean(finite_r > 1e-9) * 100.0)
            worst_day_pct = float(np.min(finite_r) * 100.0)
            best_day_pct = float(np.max(finite_r) * 100.0)
        if finite_r.size >= 2:
            sd = float(np.std(finite_r, ddof=1))
            daily_vol_pct = sd * 100.0
            downside = finite_r[finite_r < 0.0]
            if downside.size >= 2:
                dd_sd = float(np.sqrt(np.mean(downside * downside)))
                if dd_sd > 1e-12:
                    sortino = float((np.mean(finite_r) / dd_sd) * math.sqrt(ann_factor))
        if max_dd > 1e-9 and cagr_pct is not None:
            calmar = float(cagr_pct / max_dd)

        # Regime attribution (compounded strategy return within each lagged regime).
        if daily_regime.shape[0] == n_days:
            def _comp_ret(mask: np.ndarray) -> Tuple[Optional[float], int]:
                cnt = int(mask.sum())
                if cnt == 0:
                    return None, 0
                r_sub = daily_ret[mask]
                r_sub = r_sub[np.isfinite(r_sub)]
                if r_sub.size == 0:
                    return None, 0
                return float((np.prod(1.0 + r_sub) - 1.0) * 100.0), int(r_sub.size)

            bull_mask = np.isfinite(daily_regime) & (daily_regime > 0.0)
            bear_mask = np.isfinite(daily_regime) & (daily_regime < 0.0)
            neut_mask = (~bull_mask) & (~bear_mask)
            bull_ret_pct, bull_days = _comp_ret(bull_mask)
            bear_ret_pct, bear_days = _comp_ret(bear_mask)
            neutral_ret_pct, neutral_days = _comp_ret(neut_mask)

    charges_pct_cap = (total_fees / INITIAL_CAPITAL) * 100.0
    avg_fee_per_trade = (total_fees / float(trades)) if trades > 0 else 0.0
    excess_vs_bench = (net_ret - bench_ret_pct) if bench_ret_pct is not None else None

    return {
        "net_return_pct": net_ret,
        "cagr_pct": _safe_float(cagr_pct),
        "max_drawdown_pct": max_dd,
        "trades": trades,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "win_rate_pct": win_rate,
        "profit_factor": pf_val,
        "pf_infinite": int(pf_infinite),
        "total_fees": total_fees,
        "charges_pct_cap": charges_pct_cap,
        "avg_fee_per_trade": avg_fee_per_trade,
        "annualized_sharpe": sharpe_val,
        "sortino": _safe_float(sortino),
        "calmar": _safe_float(calmar),
        "daily_vol_pct": _safe_float(daily_vol_pct),
        "days_in_fold": n_days,
        "active_eq_days_pct": active_eq_days_pct,
        "positive_days_pct": positive_days_pct,
        "worst_day_pct": worst_day_pct,
        "best_day_pct": best_day_pct,
        "bull_ret_pct": _safe_float(bull_ret_pct),
        "bear_ret_pct": _safe_float(bear_ret_pct),
        "neutral_ret_pct": _safe_float(neutral_ret_pct),
        "bull_days": bull_days,
        "bear_days": bear_days,
        "neutral_days": neutral_days,
        "bench_ret_pct": _safe_float(bench_ret_pct),
        "excess_vs_bench_pct": _safe_float(excess_vs_bench),
    }


def _zero_metrics_row(days_in_fold: int, bench_ret_pct: Optional[float]) -> Dict[str, Any]:
    return {
        "net_return_pct": 0.0,
        "cagr_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_rate_pct": 0.0,
        "profit_factor": 0.0,
        "pf_infinite": 0,
        "total_fees": 0.0,
        "charges_pct_cap": 0.0,
        "avg_fee_per_trade": 0.0,
        "annualized_sharpe": 0.0,
        "sortino": None,
        "calmar": None,
        "daily_vol_pct": 0.0,
        "days_in_fold": int(days_in_fold),
        "active_eq_days_pct": 0.0,
        "positive_days_pct": 0.0,
        "worst_day_pct": 0.0,
        "best_day_pct": 0.0,
        "bull_ret_pct": None,
        "bear_ret_pct": None,
        "neutral_ret_pct": None,
        "bull_days": 0,
        "bear_days": 0,
        "neutral_days": 0,
        "bench_ret_pct": _safe_float(bench_ret_pct),
        "excess_vs_bench_pct": _safe_float(0.0 - bench_ret_pct) if bench_ret_pct is not None else None,
    }


# ---------------------------------------------------------------------------
# SQLite WAL Store
# ---------------------------------------------------------------------------

class ResultDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS families (
                slug TEXT PRIMARY KEY,
                name TEXT,
                status TEXT,
                sources_json TEXT,
                styles_json TEXT,
                definition TEXT,
                limitations TEXT
            );
            CREATE TABLE IF NOT EXISTS book_catalog (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                row_json TEXT
            );
            CREATE TABLE IF NOT EXISTS panel_stats (
                year INTEGER,
                tf TEXT,
                n_bars_total INTEGER,
                trade_start INTEGER,
                n_bars_trade INTEGER,
                n_days_trade INTEGER,
                n_symbols_total INTEGER,
                n_ordinary INTEGER,
                n_fund_etf INTEGER,
                n_pca INTEGER,
                n_ipo INTEGER,
                n_other_flag INTEGER,
                bench_ret_pct REAL,
                bench_max_dd_pct REAL,
                bench_sharpe REAL,
                bench_bull_days INTEGER,
                bench_bear_days INTEGER,
                bench_neutral_days INTEGER,
                turnover_median REAL,
                age_min REAL,
                age_med REAL,
                age_max REAL,
                has_lot_size INTEGER,
                warnings_json TEXT,
                PRIMARY KEY (year, tf)
            );
            CREATE TABLE IF NOT EXISTS cohorts (
                year INTEGER,
                tf TEXT,
                category TEXT,
                cohort_group TEXT,
                cohort_label TEXT,
                descriptive_only INTEGER,
                stock_count INTEGER,
                cohort_hash TEXT,
                limitation TEXT,
                PRIMARY KEY (year, tf, category)
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                sim_id TEXT PRIMARY KEY,
                config_id TEXT,
                stage TEXT,
                wave TEXT,
                strategy TEXT,
                family_status TEXT,
                profile INTEGER,
                year INTEGER,
                fold_role TEXT,
                tf TEXT,
                sleeve TEXT,
                side_mode INTEGER,
                side_label TEXT,
                category TEXT,
                cohort_group TEXT,
                descriptive_only INTEGER,
                cost_bps REAL,
                participation REAL,
                entry_policy INTEGER,
                status TEXT,
                stock_count INTEGER,
                eligible_stock_bars INTEGER,
                signal_count_long INTEGER,
                signal_count_short INTEGER,
                invalid_geom_signals INTEGER,
                active_signal_stocks INTEGER,
                signal_bar_rate_pct REAL,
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
                bull_ret_pct REAL,
                bear_ret_pct REAL,
                neutral_ret_pct REAL,
                bull_days INTEGER,
                bear_days INTEGER,
                neutral_days INTEGER,
                bench_ret_pct REAL,
                excess_vs_bench_pct REAL,
                params_json TEXT,
                limitations TEXT,
                error_msg TEXT,
                runtime_ms REAL,
                created_utc TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_eval_stage_status ON evaluations(stage, status);
            CREATE INDEX IF NOT EXISTS idx_eval_key ON evaluations(strategy, sleeve, tf, side_mode, category, year, cost_bps);
            CREATE INDEX IF NOT EXISTS idx_eval_cfg ON evaluations(config_id, year, cost_bps);
            CREATE TABLE IF NOT EXISTS freezes (
                freeze_id TEXT PRIMARY KEY,
                sha256 TEXT,
                path TEXT,
                created_utc TEXT,
                selection_years_json TEXT,
                n_selected INTEGER,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS freeze_entries (
                freeze_id TEXT,
                config_id TEXT,
                strategy TEXT,
                profile INTEGER,
                sleeve TEXT,
                tf TEXT,
                side_mode INTEGER,
                category TEXT,
                rank INTEGER,
                selection_score REAL,
                sel_2023_ret REAL,
                sel_2024_ret REAL,
                sel_mean_sharpe REAL,
                sel_total_trades INTEGER,
                sel_max_dd REAL,
                params_json TEXT,
                PRIMARY KEY (freeze_id, config_id, category)
            );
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

    def normalize_stored_weekly_sharpe(self) -> None:
        if self.conn.execute("SELECT 1 FROM meta WHERE key='weekly_sharpe_annualized_at_52'").fetchone():
            return
        factor = math.sqrt(52.0 / 252.0)
        with self.conn:
            self.conn.execute("UPDATE evaluations SET annualized_sharpe=annualized_sharpe*? WHERE tf='1w'", (factor,))
            self.conn.execute("UPDATE panel_stats SET bench_sharpe=bench_sharpe*? WHERE tf='1w'", (factor,))
            self.conn.execute("INSERT INTO meta(key,value) VALUES('weekly_sharpe_annualized_at_52','true')")

    def upsert_families(self, families: Mapping[str, Mapping[str, Any]]) -> None:
        rows = []
        for slug, info in families.items():
            rows.append((
                str(slug),
                str(info.get("name", slug)),
                str(info.get("status", "unknown")).lower(),
                json.dumps(list(info.get("sources", [])), ensure_ascii=True),
                json.dumps(list(info.get("styles", [])), ensure_ascii=True),
                str(info.get("definition", "")),
                str(info.get("limitations", "")),
            ))
        self.conn.executemany(
            """
            INSERT INTO families(slug, name, status, sources_json, styles_json, definition, limitations)
            VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                name=excluded.name,
                status=excluded.status,
                sources_json=excluded.sources_json,
                styles_json=excluded.styles_json,
                definition=excluded.definition,
                limitations=excluded.limitations
            """,
            rows,
        )
        self.conn.commit()

    def replace_book_catalog(self, catalog_rows: Iterable[Mapping[str, Any]]) -> int:
        self.conn.execute("DELETE FROM book_catalog")
        batch = [(json.dumps(dict(r), sort_keys=True, ensure_ascii=True, default=str),) for r in catalog_rows]
        if batch:
            self.conn.executemany("INSERT INTO book_catalog(row_json) VALUES(?)", batch)
        self.conn.commit()
        return len(batch)

    def upsert_panel_stats(self, row: Mapping[str, Any]) -> None:
        cols = list(row.keys())
        placeholders = ",".join("?" for _ in cols)
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("year", "tf"))
        self.conn.execute(
            f"INSERT INTO panel_stats({','.join(cols)}) VALUES({placeholders}) "
            f"ON CONFLICT(year, tf) DO UPDATE SET {updates}",
            [row[c] for c in cols],
        )
        self.conn.commit()

    def upsert_cohorts(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = ("year", "tf", "category", "cohort_group", "cohort_label", "descriptive_only", "stock_count", "cohort_hash", "limitation")
        self.conn.executemany(
            f"INSERT INTO cohorts({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) "
            "ON CONFLICT(year, tf, category) DO UPDATE SET "
            "cohort_group=excluded.cohort_group, cohort_label=excluded.cohort_label, "
            "descriptive_only=excluded.descriptive_only, stock_count=excluded.stock_count, "
            "cohort_hash=excluded.cohort_hash, limitation=excluded.limitation",
            [[r[c] for c in cols] for r in rows],
        )
        self.conn.commit()

    def load_done_ids(self, retry_errors: bool = False) -> set:
        if retry_errors:
            cur = self.conn.execute("SELECT sim_id FROM evaluations WHERE status != 'error'")
        else:
            cur = self.conn.execute("SELECT sim_id FROM evaluations")
        return {row[0] for row in cur.fetchall()}

    def insert_evaluations(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "sim_id", "config_id", "stage", "wave", "strategy", "family_status",
            "profile", "year", "fold_role", "tf", "sleeve", "side_mode", "side_label",
            "category", "cohort_group", "descriptive_only", "cost_bps", "participation",
            "entry_policy", "status", "stock_count", "eligible_stock_bars",
            "signal_count_long", "signal_count_short", "invalid_geom_signals",
            "active_signal_stocks", "signal_bar_rate_pct", "signal_fingerprint",
            "net_return_pct", "cagr_pct", "max_drawdown_pct", "trades", "long_trades",
            "short_trades", "win_rate_pct", "profit_factor", "pf_infinite", "total_fees",
            "charges_pct_cap", "avg_fee_per_trade", "annualized_sharpe", "sortino",
            "calmar", "daily_vol_pct", "days_in_fold", "active_eq_days_pct",
            "positive_days_pct", "worst_day_pct", "best_day_pct", "bull_ret_pct",
            "bear_ret_pct", "neutral_ret_pct", "bull_days", "bear_days", "neutral_days",
            "bench_ret_pct", "excess_vs_bench_pct", "params_json", "limitations",
            "error_msg", "runtime_ms", "created_utc",
        )
        placeholders = ",".join("?" for _ in cols)
        sql = f"INSERT OR REPLACE INTO evaluations({','.join(cols)}) VALUES({placeholders})"
        self.conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        self.conn.commit()

    def status_summary(self) -> Dict[str, Any]:
        by_status = {r[0]: int(r[1]) for r in self.conn.execute(
            "SELECT status, COUNT(*) FROM evaluations GROUP BY status"
        ).fetchall()}
        by_stage = {r[0]: int(r[1]) for r in self.conn.execute(
            "SELECT stage, COUNT(*) FROM evaluations GROUP BY stage"
        ).fetchall()}
        unique_cfg = int(self.conn.execute("SELECT COUNT(DISTINCT config_id) FROM evaluations WHERE status='ok'").fetchone()[0])
        stage_a_fams = int(self.conn.execute("SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE stage='A_core' AND status IN ('ok', 'sparse_zero_signals')").fetchone()[0])
        stage_b_fams = int(self.conn.execute("SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE stage='B_categories' AND status IN ('ok', 'sparse_zero_signals')").fetchone()[0])
        recent_errors = [
            {"strategy": r[0], "year": r[1], "tf": r[2], "category": r[3], "error": r[4]}
            for r in self.conn.execute(
                "SELECT strategy, year, tf, category, error_msg FROM evaluations "
                "WHERE status='error' ORDER BY created_utc DESC LIMIT 10"
            ).fetchall()
        ]
        years_loaded = [int(r[0]) for r in self.conn.execute("SELECT DISTINCT year FROM panel_stats ORDER BY year").fetchall()]
        tfs_loaded = [str(r[0]) for r in self.conn.execute("SELECT DISTINCT tf FROM panel_stats ORDER BY tf").fetchall()]
        return {
            "total_rows": sum(by_status.values()),
            "by_status": by_status,
            "by_stage": by_stage,
            "ok_count": by_status.get("ok", 0),
            "error_count": by_status.get("error", 0),
            "unique_configs_ok": unique_cfg,
            "families_stage_a": stage_a_fams,
            "families_stage_b": stage_b_fams,
            "years_loaded": years_loaded,
            "tfs_loaded": tfs_loaded,
            "recent_errors": recent_errors,
        }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Strategy parameter vectors & hashing
# ---------------------------------------------------------------------------

def _prepare_structural_target(target_grid, side, entry, trade_start, full_shape):
    target_full = np.asarray(target_grid, dtype=np.float32)
    if target_full.shape != full_shape:
        raise ValueError(f"Target shape {target_full.shape} differs from signal {full_shape}")
    target = np.ascontiguousarray(target_full[trade_start:])
    ready = np.isfinite(target) & (target > 0) & (side * (target - entry) > 0)
    return np.where(ready, side, np.int8(0)), target


def _core_params_for(sleeve: str, tf: str, side_mode: int, entry_policy: int) -> Dict[str, Any]:
    p = dict(CORE_NON_UNIVERSE_PARAMS_BY_SLEEVE[sleeve])
    p["side_mode"] = int(side_mode)
    p["swing_idx"] = 0
    p["atr_idx"] = 0
    p["timeout"] = DEFAULT_TIMEOUT_BY_SLEEVE_TF.get((sleeve, tf), p["timeout"])
    if entry_policy == 3:
        p["entry_expiry"] = 1
    return p


def _pack_param_vec(non_universe_params: Mapping[str, Any], universe_count: int) -> np.ndarray:
    vec = np.empty(len(PARAM_NAMES), dtype=np.float64)
    for i, name in enumerate(PARAM_NAMES):
        vec[i] = float(universe_count) if name == "universe" else float(non_universe_params[name])
    return vec


def _normalize_param_dict(params: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in PARAM_NAMES:
        if name == "universe":
            continue
        v = params[name]
        if isinstance(v, (int, np.integer)):
            out[name] = int(v)
        else:
            out[name] = round(float(v), 8)
    return out


def _make_config_id(
    strategy: str,
    profile: int,
    sleeve: str,
    tf: str,
    side_mode: int,
    participation: float,
    params_no_univ: Mapping[str, Any],
) -> str:
    key = {
        "strategy": strategy,
        "profile": int(profile),
        "sleeve": sleeve,
        "tf": tf,
        "side_mode": int(side_mode),
        "participation": round(float(participation), 8),
        "params": _normalize_param_dict(params_no_univ),
        "age_gate": AGE_GATE_SESSIONS,
        "fee_scale": 1.0,
    }
    return _sha256_text(_canonical_json(key))[:24]


def _make_sim_id(
    strategy: str,
    profile: int,
    year: int,
    tf: str,
    sleeve: str,
    side_mode: int,
    category: str,
    cohort_hash: str,
    cost_bps: float,
    participation: float,
    lots_mode: str,
    params_no_univ: Mapping[str, Any],
) -> str:
    key = {
        "strategy": strategy,
        "profile": int(profile),
        "year": int(year),
        "tf": tf,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "category": category,
        "cohort_hash": cohort_hash,
        "cost_bps": round(float(cost_bps), 6),
        "participation": round(float(participation), 8),
        "lots_mode": lots_mode,
        "params": _normalize_param_dict(params_no_univ),
        "age_gate": AGE_GATE_SESSIONS,
        "fee_scale": 1.0,
    }
    return _sha256_text(_canonical_json(key))[:32]


def _supported_sleeve_modes(family_info: Mapping[str, Any], tf: str) -> List[Tuple[str, int, int]]:
    """Return list of (sleeve, intraday_flag, side_mode) valid for (family, tf).

    Enforces:
      - 1h/2h intraday: long (0), short (1), long+short (2)
      - 1h/2h/1d delivery: long (0) ONLY
      - 1w weekly: long (0) ONLY
      - Strictly NO delivery or weekly shorts.
    """
    supported_tfs = family_info.get("timeframes", TIMEFRAME_ORDER)
    if tf not in supported_tfs:
        return []
    styles = {str(s).strip().lower() for s in family_info.get("styles", ())}
    out: List[Tuple[str, int, int]] = []
    if "intraday" in styles and tf in INTRADAY_TFS:
        out.append(("intraday", 1, 0))
        out.append(("intraday", 1, 1))
        out.append(("intraday", 1, 2))
    if "delivery" in styles and tf in DELIVERY_TFS:
        out.append(("delivery", 0, 0))
    if "weekly" in styles and tf in WEEKLY_TFS:
        out.append(("weekly", 0, 0))
    for _sl, intr, sm in out:
        if intr == 0 and sm != 0:
            raise AssertionError("Delivery/weekly short sleeve is strictly prohibited")
    return out


def _category_limitation(category: str, cohort_group: str, lots_source: str) -> str:
    parts: List[str] = []
    if cohort_group == "industry_asof":
        parts.append("descriptive current NSE Indices industry snapshot; historical membership unavailable")
    elif cohort_group == "security_flag":
        parts.append("descriptive category study only; PCA/IPO/flagged order restrictions not evidenced")
    elif cohort_group == "fund_etf":
        parts.append("fund/ETF comparison under cash-equity fee and lot-size assumptions")
    elif cohort_group == "amfi_cap":
        parts.append("year-start AMFI cap mapping from metadata/cap.csv")
    elif cohort_group == "liquidity":
        parts.append("prior-year median daily turnover bucket redrawn yearly; vavg participation proxy only")
    if lots_source != "panel_lots":
        parts.append("lot_size defaulted to 1 (NORMAL ordinary equity rule; non-NORMAL lots unevidenced)")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Panel context with LRU cohort cache for bounded memory
# ---------------------------------------------------------------------------

class CohortSpec:
    __slots__ = ("category", "group", "label", "descriptive_only", "indices", "cohort_hash", "limitation")

    def __init__(
        self,
        category: str,
        group: str,
        label: str,
        descriptive_only: bool,
        indices: np.ndarray,
        cohort_hash: str,
        limitation: str,
    ) -> None:
        self.category = category
        self.group = group
        self.label = label
        self.descriptive_only = descriptive_only
        self.indices = indices
        self.cohort_hash = cohort_hash
        self.limitation = limitation

    @property
    def stock_count(self) -> int:
        return int(self.indices.shape[0])


class PreparedSignal:
    __slots__ = (
        "strategy", "profile", "entry_policy", "fingerprint", "target",
        "ob", "ob_high", "ob_low", "trend",
        "eligible_bars", "long_cnt", "short_cnt", "invalid_geom", "active_stocks",
    )

    def __init__(
        self,
        strategy: str,
        profile: int,
        entry_policy: int,
        fingerprint: str,
        ob: np.ndarray,
        ob_high: np.ndarray,
        ob_low: np.ndarray,
        trend: np.ndarray,
        eligible_bars: int,
        long_cnt: int,
        short_cnt: int,
        invalid_geom: int,
        active_stocks: int,
        target: Optional[np.ndarray] = None,
    ) -> None:
        self.strategy = strategy
        self.profile = profile
        self.entry_policy = int(entry_policy)
        self.fingerprint = fingerprint
        self.ob = ob
        self.ob_high = ob_high
        self.ob_low = ob_low
        self.trend = trend
        self.eligible_bars = int(eligible_bars)
        self.long_cnt = int(long_cnt)
        self.short_cnt = int(short_cnt)
        self.invalid_geom = int(invalid_geom)
        self.active_stocks = int(active_stocks)
        self.target = target


class PanelContext:
    """Holds one (year, tf) panel, causal indicators, features, and bounded LRU cache."""

    def __init__(
        self,
        year: int,
        tf: str,
        panel: Mapping[str, Any],
        signals_mod: Any,
        cap_map: Mapping[Tuple[int, str], str],
        cap_available: bool,
        ind_map: Mapping[str, str],
        ind_available: bool,
        max_cache_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.year = int(year)
        self.tf = str(tf)
        self.fold_role = FOLD_ROLES.get(self.year, "selection" if self.year < 2025 else "examined_latest")
        self.warnings: List[str] = []
        self.max_cache_bytes = int(max_cache_bytes)
        self._cohort_cache: "OrderedDict[str, Tuple[int, Dict[str, Any]]]" = OrderedDict()
        self._cache_bytes = 0

        o_full = np.ascontiguousarray(panel["o"], dtype=np.float32)
        h_full = np.ascontiguousarray(panel["h"], dtype=np.float32)
        l_full = np.ascontiguousarray(panel["l"], dtype=np.float32)
        c_full = np.ascontiguousarray(panel["c"], dtype=np.float32)
        v_full = np.ascontiguousarray(panel["v"], dtype=np.float32)
        age_full = np.asarray(panel["age"], dtype=np.float32)
        dates_full = _coerce_dates_int64(panel["dates"])
        minutes_full = _coerce_minutes_int64(panel["minutes"])

        t_full, n_sym = o_full.shape
        self.t_full = t_full
        self.n_sym = n_sym
        trade_start = int(panel.get("trade_start", 0))
        if trade_start < 0:
            trade_start = 0
        if trade_start > t_full:
            trade_start = t_full
        self.trade_start = trade_start
        self.t_trade = t_full - trade_start

        symbols = _coerce_str_array(panel.get("symbols"), n_sym)
        isins = _coerce_str_array(panel.get("isin"), n_sym)
        sec_col_present = panel.get("security") is not None
        securities = _coerce_str_array(panel.get("security"), n_sym) if sec_col_present else [""] * n_sym
        if not sec_col_present:
            self.warnings.append(f"{year}/{tf}: security column absent; ordinary equity inferred from ISIN/symbol only.")

        prior_turnover = np.asarray(panel.get("prior_turnover", np.full(n_sym, np.nan)), dtype=np.float64)
        prior_days = np.asarray(panel.get("prior_days", np.full(n_sym, np.nan)), dtype=np.float64)

        if cap_available and not any(y == self.year for (y, _isin) in cap_map.keys()):
            self.warnings.append(f"{year}/{tf}: AMFI cap.csv has no rows for year {self.year}; all ordinary stocks placed in cap_unmapped.")
        # Unit sanity warning on prior_turnover (do NOT silently rescale).
        fin_tv = prior_turnover[np.isfinite(prior_turnover) & (prior_turnover > 0.0)]
        tv_med = float(np.median(fin_tv)) if fin_tv.size > 0 else float("nan")
        if fin_tv.size > 0 and tv_med < 1e4:
            self.warnings.append(
                f"{year}/{tf}: median prior_turnover={tv_med:.2f} looks very small (<1e4); verify unit is INR (1 Cr = 1e7)."
            )
        if fin_tv.size == 0:
            self.warnings.append(f"{year}/{tf}: no finite positive prior_turnover values; liquidity groups will fall into insufficient prior.")

        # Lot sizes (optional historical board lots; else 1 only NORMAL ordinary).
        raw_lots = panel.get("lot_size")
        self.has_lot_size = raw_lots is not None
        self.lots_source = "panel_lots" if self.has_lot_size else "default_1"
        if self.has_lot_size:
            lots_f = np.asarray(raw_lots, dtype=np.float64)
            lots_arr = np.ones(n_sym, dtype=np.int64)
            for j in range(n_sym):
                if j < lots_f.shape[0] and math.isfinite(lots_f[j]) and lots_f[j] >= 1.0:
                    lots_arr[j] = int(round(lots_f[j]))
            self.lots_full: Optional[np.ndarray] = lots_arr
        else:
            self.lots_full = None

        # Classify every stock into security/ordinary/fund_etf and cohorts.
        ord_idx_list: List[int] = []
        fund_idx_list: List[int] = []
        sec_flag_buckets: Dict[str, List[int]] = {}
        liq_buckets: Dict[str, List[int]] = {k: [] for k, _ in LIQUIDITY_CATEGORIES}
        cap_buckets: Dict[str, List[int]] = {k: [] for k, _ in CAP_CATEGORIES}
        ind_buckets: Dict[str, List[int]] = {}
        ind_labels: Dict[str, str] = {"ind_unknown": "Industry: Unknown (current NSE Indices snapshot)"}
        hist_buckets: Dict[str, List[int]] = {k: [] for k, _ in HISTORY_CATEGORIES}

        for j in range(n_sym):
            is_ord, is_fund, sec_flag = _classify_security(symbols[j], isins[j], securities[j], sec_col_present)
            if is_fund:
                if prior_days[j] >= 150:
                    fund_idx_list.append(j)
                else:
                    sec_flag_buckets.setdefault("FUND_EARLY_HISTORY", []).append(j)
                continue
            if not is_ord:
                sec_flag_buckets.setdefault(sec_flag, []).append(j)
                continue

            ord_idx_list.append(j)
            tv = float(prior_turnover[j]) if math.isfinite(float(prior_turnover[j])) else float("nan")
            pd = float(prior_days[j]) if math.isfinite(float(prior_days[j])) else 0.0
            if pd < 1.0 or not math.isfinite(tv) or tv < 0.05 * CRORE_INR:
                liq_buckets["liq_lt_0p05cr_or_insuff"].append(j)
            elif tv >= 50.0 * CRORE_INR:
                liq_buckets["liq_50cr_plus"].append(j)
            elif tv >= 5.0 * CRORE_INR:
                liq_buckets["liq_5_50cr"].append(j)
            elif tv >= 0.5 * CRORE_INR:
                liq_buckets["liq_0p5_5cr"].append(j)
            else:
                liq_buckets["liq_0p05_0p5cr"].append(j)

            isin_u = isins[j].upper()
            cap_c = cap_map.get((self.year, isin_u), "unmapped") if cap_available else "unmapped"
            cap_buckets[f"cap_{cap_c}"].append(j)

            if ind_available and isin_u in ind_map:
                ind_name = ind_map[isin_u]
                ind_slug = f"ind_{_sanitize_slug(ind_name)}"
                ind_buckets.setdefault(ind_slug, []).append(j)
                ind_labels[ind_slug] = f"Industry (as-of): {ind_name}"
            else:
                ind_buckets.setdefault("ind_unknown", []).append(j)

            if pd >= float(SEASONED_PRIOR_DAYS):
                hist_buckets["hist_seasoned"].append(j)
            else:
                hist_buckets["hist_new_or_limited"].append(j)

        def _make_cohort(cat: str, grp: str, label: str, desc_only: bool, idxs: Sequence[int]) -> CohortSpec:
            sorted_idx = _sort_cohort_indices(idxs, prior_turnover, symbols, isins)
            members = [isins[j] or symbols[j] or str(j) for j in sorted_idx]
            chash = _sha256_text(",".join(members))[:12]
            lim = _category_limitation(cat, grp, self.lots_source)
            return CohortSpec(cat, grp, label, desc_only, sorted_idx, chash, lim)

        self.cohorts: "OrderedDict[str, CohortSpec]" = OrderedDict()
        self.cohorts["all_ordinary_equity"] = _make_cohort(
            "all_ordinary_equity", "overall", "All NORMAL ordinary equities", False, ord_idx_list
        )
        for cat, label in LIQUIDITY_CATEGORIES:
            self.cohorts[cat] = _make_cohort(cat, "liquidity", label, False, liq_buckets[cat])
        for cat, label in CAP_CATEGORIES:
            self.cohorts[cat] = _make_cohort(cat, "amfi_cap", label, False, cap_buckets[cat])
        for cat, label in HISTORY_CATEGORIES:
            self.cohorts[cat] = _make_cohort(cat, "history", label, False, hist_buckets[cat])
        self.cohorts["sec_fund_etf"] = _make_cohort(
            "sec_fund_etf", "fund_etf", "Fund / ETF with at least 150 prior-year sessions (descriptive)", True, fund_idx_list
        )
        for sec_flag in sorted(sec_flag_buckets.keys()):
            cat = f"sec_{_sanitize_slug(sec_flag)}"
            self.cohorts[cat] = _make_cohort(
                cat, "security_flag", f"Security flag {sec_flag} (descriptive)", True, sec_flag_buckets[sec_flag]
            )
        # Industries sorted largest first, ind_unknown last.
        for ind_slug in sorted(ind_buckets.keys(), key=lambda k: (1 if k == "ind_unknown" else 0, -len(ind_buckets[k]), k)):
            self.cohorts[ind_slug] = _make_cohort(
                ind_slug, "industry_asof", ind_labels[ind_slug], True, ind_buckets[ind_slug]
            )

        # Compute causal ATR14, prev-20 observed vavg, and lagged NIFTYBEES regime on full warmup+year.
        atr_full = _calc_atr14_causal_numba(h_full, l_full, c_full)
        vavg_full = _calc_vavg20_prev_observed_numba(v_full)

        bench_c_raw = panel.get("bench_c")
        bench_c_full = np.asarray(bench_c_raw, dtype=np.float32) if bench_c_raw is not None else None
        ord_sorted = self.cohorts["all_ordinary_equity"].indices
        market_full, sess_trend_full, reg_info = _build_lagged_market_regime(
            dates_full, bench_c_full, c_full, ord_sorted, self.tf
        )
        if not reg_info["benchmark_available"]:
            self.warnings.append(f"{year}/{tf}: NIFTYBEES benchmark series unavailable/NaN; market regime disabled.")

        # Slice strictly at [trade_start:] for simulation (warmup never traded).
        self.o = np.ascontiguousarray(o_full[trade_start:], dtype=np.float32)
        self.h = np.ascontiguousarray(h_full[trade_start:], dtype=np.float32)
        self.l = np.ascontiguousarray(l_full[trade_start:], dtype=np.float32)
        self.c = np.ascontiguousarray(c_full[trade_start:], dtype=np.float32)
        self.v = np.ascontiguousarray(v_full[trade_start:], dtype=np.float32)
        self.age = np.ascontiguousarray(age_full[trade_start:], dtype=np.float32)
        self.vavg = np.ascontiguousarray(vavg_full[trade_start:], dtype=np.float32)
        self.atr = np.ascontiguousarray(atr_full[:, trade_start:, :], dtype=np.float32)
        self.market = np.ascontiguousarray(market_full[trade_start:], dtype=np.float64)
        self.dates = np.ascontiguousarray(dates_full[trade_start:], dtype=np.int64)
        self.minutes = np.ascontiguousarray(minutes_full[trade_start:], dtype=np.int64)

        uniq_dates_t, last_idx_t = _compute_daily_slice_indices(self.dates)
        self.n_days_trade = int(uniq_dates_t.shape[0])
        self.daily_regime = np.ascontiguousarray(self.market[last_idx_t, 0], dtype=np.float64) if self.n_days_trade > 0 else np.zeros(0, dtype=np.float64)
        self.bull_days = int(np.sum(np.isfinite(self.daily_regime) & (self.daily_regime > 0.0)))
        self.bear_days = int(np.sum(np.isfinite(self.daily_regime) & (self.daily_regime < 0.0)))
        self.neutral_days = self.n_days_trade - self.bull_days - self.bear_days

        bench_c_trade = bench_c_full[trade_start:] if bench_c_full is not None else None
        self.bench_ret_pct, self.bench_max_dd_pct, self.bench_sharpe = _compute_benchmark_metrics(bench_c_trade, self.dates, self.tf)

        # Age diagnostic warning (helpful on 1w if module emitted bars instead of sessions).
        fin_age = self.age[np.isfinite(self.age)]
        age_min = float(np.min(fin_age)) if fin_age.size > 0 else float("nan")
        age_med = float(np.median(fin_age)) if fin_age.size > 0 else float("nan")
        age_max = float(np.max(fin_age)) if fin_age.size > 0 else float("nan")
        if fin_age.size > 0 and age_max < AGE_GATE_SESSIONS and np.any(prior_days >= 200):
            self.warnings.append(
                f"{year}/{tf}: max(age)={age_max:.1f} < gate {AGE_GATE_SESSIONS} while stocks have prior_days>=200; verify age is in sessions."
            )

        # Panel summary row for DB and reporting.
        self.stats_row: Dict[str, Any] = {
            "year": self.year,
            "tf": self.tf,
            "n_bars_total": int(t_full),
            "trade_start": int(trade_start),
            "n_bars_trade": int(self.t_trade),
            "n_days_trade": int(self.n_days_trade),
            "n_symbols_total": int(n_sym),
            "n_ordinary": int(len(ord_idx_list)),
            "n_fund_etf": int(len(fund_idx_list)),
            "n_pca": int(len(sec_flag_buckets.get("PCA", []))),
            "n_ipo": int(len(sec_flag_buckets.get("IPO", []))),
            "n_other_flag": int(sum(len(v) for k, v in sec_flag_buckets.items() if k not in ("PCA", "IPO"))),
            "bench_ret_pct": _safe_float(self.bench_ret_pct),
            "bench_max_dd_pct": _safe_float(self.bench_max_dd_pct),
            "bench_sharpe": _safe_float(self.bench_sharpe),
            "bench_bull_days": self.bull_days,
            "bench_bear_days": self.bear_days,
            "bench_neutral_days": self.neutral_days,
            "turnover_median": _safe_float(tv_med),
            "age_min": _safe_float(age_min),
            "age_med": _safe_float(age_med),
            "age_max": _safe_float(age_max),
            "has_lot_size": int(self.has_lot_size),
            "warnings_json": json.dumps(self.warnings, ensure_ascii=True),
        }

        # Free full-panel working copies before building features.
        del o_full, h_full, l_full, c_full, v_full, age_full, atr_full, vavg_full, market_full, sess_trend_full

        # Build strategy features ONCE for this (year, tf).
        self.features = signals_mod.build_features(panel, tf)
        self.target_exit_mode = int(getattr(signals_mod, "TARGET_EXIT_MODE", 1))

    def cohort_rows_for_db(self) -> List[Dict[str, Any]]:
        return [
            {
                "year": self.year,
                "tf": self.tf,
                "category": sp.category,
                "cohort_group": sp.group,
                "cohort_label": sp.label,
                "descriptive_only": int(sp.descriptive_only),
                "stock_count": sp.stock_count,
                "cohort_hash": sp.cohort_hash,
                "limitation": sp.limitation,
            }
            for sp in self.cohorts.values()
        ]

    def clear_cohort_cache(self) -> None:
        self._cohort_cache.clear()
        self._cache_bytes = 0

    def get_cohort_base(self, category: str, max_mem_mb: float) -> Dict[str, Any]:
        if category in self._cohort_cache:
            self._cohort_cache.move_to_end(category)
            return self._cohort_cache[category][1]

        rss = _get_rss_mb()
        if rss > 0.0 and rss > max_mem_mb * 0.78:
            self.clear_cohort_cache()
            gc.collect()

        idx = self.cohorts[category].indices
        n_sub = int(idx.shape[0])
        t_s = self.t_trade

        o_sub = np.ascontiguousarray(np.take(self.o, idx, axis=1), dtype=np.float32)
        h_sub = np.ascontiguousarray(np.take(self.h, idx, axis=1), dtype=np.float32)
        l_sub = np.ascontiguousarray(np.take(self.l, idx, axis=1), dtype=np.float32)
        c_sub = np.ascontiguousarray(np.take(self.c, idx, axis=1), dtype=np.float32)
        v_sub = np.ascontiguousarray(np.take(self.v, idx, axis=1), dtype=np.float32)
        vavg_sub = np.ascontiguousarray(np.take(self.vavg, idx, axis=1), dtype=np.float32)
        atr_sub = np.ascontiguousarray(np.take(self.atr, idx, axis=2), dtype=np.float32)
        # Unused filter arrays (polarity=0, sma=0, room=0) kept compact per cohort.
        zeros_i8 = np.zeros((t_s, n_sub), dtype=np.int8)
        nans_f32 = np.full((t_s, n_sub), np.nan, dtype=np.float32)
        lots_sub = None
        if self.lots_full is not None:
            cand = np.ascontiguousarray(np.take(self.lots_full, idx), dtype=np.int64)
            if np.any(cand != 1):
                lots_sub = cand

        bundle = {
            "o": o_sub,
            "h": h_sub,
            "l": l_sub,
            "c": c_sub,
            "v": v_sub,
            "vavg": vavg_sub,
            "atr": atr_sub,
            "zeros_i8": zeros_i8,
            "nans_f32": nans_f32,
            "lots": lots_sub,
        }
        nbytes = (
            o_sub.nbytes + h_sub.nbytes + l_sub.nbytes + c_sub.nbytes
            + v_sub.nbytes + vavg_sub.nbytes + atr_sub.nbytes
            + zeros_i8.nbytes + nans_f32.nbytes
            + (lots_sub.nbytes if lots_sub is not None else 0)
        )
        if nbytes <= self.max_cache_bytes:
            while self._cohort_cache and (self._cache_bytes + nbytes > self.max_cache_bytes):
                _, (old_sz, _) = self._cohort_cache.popitem(last=False)
                self._cache_bytes -= old_sz
            self._cohort_cache[category] = (nbytes, bundle)
            self._cache_bytes += nbytes
        return bundle

    def build_signal(self, signals_mod: Any, slug: str, profile: int) -> PreparedSignal:
        strategy_plan = getattr(signals_mod, "strategy_plan", None)
        if strategy_plan is None:
            res = signals_mod.strategy_signal(slug, self.features, int(profile))
            target_raw = None
        else:
            *res, target_raw = strategy_plan(slug, self.features, int(profile))
        if res is None:
            raise ValueError(f"strategy_signal returned None for {slug} profile={profile}")
        side_raw, entry_raw, stop_raw, entry_policy_raw = res
        entry_policy = int(entry_policy_raw)
        if entry_policy not in (0, 3):
            raise ValueError(f"Unsupported entry_policy={entry_policy} for {slug} profile={profile} (expected 0 or 3)")

        side_arr = np.asarray(side_raw, dtype=np.int8)
        entry_arr = np.asarray(entry_raw, dtype=np.float32)
        stop_arr = np.asarray(stop_raw, dtype=np.float32)

        if side_arr.shape[0] == self.t_full:
            side_s = np.ascontiguousarray(side_arr[self.trade_start:], dtype=np.int8)
            entry_s = np.ascontiguousarray(entry_arr[self.trade_start:], dtype=np.float32)
            stop_s = np.ascontiguousarray(stop_arr[self.trade_start:], dtype=np.float32)
        elif side_arr.shape[0] == self.t_trade:
            side_s = np.ascontiguousarray(side_arr, dtype=np.int8)
            entry_s = np.ascontiguousarray(entry_arr, dtype=np.float32)
            stop_s = np.ascontiguousarray(stop_arr, dtype=np.float32)
        else:
            raise ValueError(
                f"Signal length {side_arr.shape[0]} matches neither full {self.t_full} nor trade slice {self.t_trade}"
            )

        if side_s.shape[1] != self.n_sym or entry_s.shape != side_s.shape or stop_s.shape != side_s.shape:
            raise ValueError(f"Signal shape mismatch: side={side_s.shape}, entry={entry_s.shape}, stop={stop_s.shape}, n_sym={self.n_sym}")

        target = None
        if target_raw is not None:
            target_start = self.trade_start if side_arr.shape[0] == self.t_full else 0
            side_s, target = _prepare_structural_target(target_raw, side_s, entry_s, target_start, side_arr.shape)

        ob, ob_high, ob_low, trend, elig, lcnt, scnt, inv_g, act_st = _pack_custom_signals_numba(
            self.o, self.h, self.l, self.c, self.age, side_s, entry_s, stop_s, AGE_GATE_SESSIONS
        )
        # Compact deterministic fingerprint to detect clamped/duplicate profiles.
        nz_pos = np.flatnonzero(ob)
        h_fp = hashlib.sha256()
        h_fp.update(str(entry_policy).encode("ascii"))
        h_fp.update(str(int(nz_pos.size)).encode("ascii"))
        if nz_pos.size > 0:
            step = max(1, int(nz_pos.size // 4096))
            sample_idx = nz_pos[::step]
            h_fp.update(sample_idx.astype(np.int64).tobytes())
            h_fp.update(ob.ravel()[sample_idx].tobytes())
            h_fp.update(np.nan_to_num(ob_high.ravel()[sample_idx], nan=-1.0).astype(np.float32).tobytes())
            h_fp.update(np.nan_to_num(ob_low.ravel()[sample_idx], nan=-1.0).astype(np.float32).tobytes())
            if target is not None:
                h_fp.update(target.ravel()[sample_idx].tobytes())
        fp = h_fp.hexdigest()[:20]

        return PreparedSignal(
            strategy=slug,
            profile=int(profile),
            entry_policy=entry_policy,
            fingerprint=fp,
            ob=ob,
            ob_high=ob_high,
            ob_low=ob_low,
            trend=trend,
            eligible_bars=elig,
            long_cnt=lcnt,
            short_cnt=scnt,
            invalid_geom=inv_g,
            active_stocks=act_st,
            target=target,
        )


# ---------------------------------------------------------------------------
# Engine execution & evaluation row builders
# ---------------------------------------------------------------------------

def _warmup_engine(engine_mod: Any) -> None:
    """Compile Numba simulate kernel once on main thread before multithreading."""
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
    dates = np.array([20240102, 20240103], dtype=np.int64)
    minutes = np.array([915, 915], dtype=np.int64)
    p = _pack_param_vec(_core_params_for("delivery", "1d", 0, 0), 2)
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p, 0, 10.0, 1.0, None, 0, 0, 0.0, 0.01, None, 0,
    )
    lots = np.ones(2, dtype=np.int64)
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p, 1, 10.0, 1.0, None, 3, 0, 0.0, 0.01, lots, 0,
    )


def _base_eval_row(
    sim_id: str,
    config_id: str,
    stage: str,
    wave: str,
    strategy: str,
    family_status: str,
    profile: int,
    year: int,
    tf: str,
    sleeve: str,
    side_mode: int,
    category: str,
    cohort_group: str,
    descriptive_only: int,
    cost_bps: float,
    participation: float,
    entry_policy: int,
    status: str,
    stock_count: int,
    params_no_univ: Mapping[str, Any],
    limitations: str,
    error_msg: str = "",
) -> Dict[str, Any]:
    return {
        "sim_id": sim_id,
        "config_id": config_id,
        "stage": stage,
        "wave": wave,
        "strategy": strategy,
        "family_status": family_status,
        "profile": int(profile),
        "year": int(year),
        "fold_role": FOLD_ROLES.get(int(year), "selection" if int(year) < 2025 else "examined_latest"),
        "tf": tf,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "side_label": SIDE_LABELS.get(int(side_mode), str(side_mode)),
        "category": category,
        "cohort_group": cohort_group,
        "descriptive_only": int(descriptive_only),
        "cost_bps": float(cost_bps),
        "participation": float(participation),
        "entry_policy": int(entry_policy),
        "status": status,
        "stock_count": int(stock_count),
        "eligible_stock_bars": 0,
        "signal_count_long": 0,
        "signal_count_short": 0,
        "invalid_geom_signals": 0,
        "active_signal_stocks": 0,
        "signal_bar_rate_pct": 0.0,
        "signal_fingerprint": "",
        "net_return_pct": None,
        "cagr_pct": None,
        "max_drawdown_pct": None,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_rate_pct": None,
        "profit_factor": None,
        "pf_infinite": 0,
        "total_fees": None,
        "charges_pct_cap": None,
        "avg_fee_per_trade": None,
        "annualized_sharpe": None,
        "sortino": None,
        "calmar": None,
        "daily_vol_pct": None,
        "days_in_fold": 0,
        "active_eq_days_pct": None,
        "positive_days_pct": None,
        "worst_day_pct": None,
        "best_day_pct": None,
        "bull_ret_pct": None,
        "bear_ret_pct": None,
        "neutral_ret_pct": None,
        "bull_days": 0,
        "bear_days": 0,
        "neutral_days": 0,
        "bench_ret_pct": None,
        "excess_vs_bench_pct": None,
        "params_json": _canonical_json(_normalize_param_dict(params_no_univ)) if params_no_univ else "{}",
        "limitations": limitations,
        "error_msg": error_msg,
        "runtime_ms": 0.0,
        "created_utc": _iso_utc(_utc_now()),
    }


def _run_sim_task(
    engine_mod: Any,
    ctx: PanelContext,
    cohort_base: Mapping[str, Any],
    sig_slice: Mapping[str, Any],
    task: Mapping[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    row = dict(task["row_template"])
    try:
        n_sub = int(task["stock_count"])
        intraday_flag = 1 if task["sleeve"] == "intraday" else 0
        if intraday_flag == 0 and int(task["side_mode"]) != 0:
            raise AssertionError("Delivery/weekly short sleeve forbidden")

        p_vec = _pack_param_vec(task["params"], n_sub)
        target = sig_slice.get("target")
        target_mode = ctx.target_exit_mode if target is not None else 0
        room = cohort_base["nans_f32"] if target is None else target
        metrics, equity_daily = engine_mod.simulate(
            cohort_base["o"],
            cohort_base["h"],
            cohort_base["l"],
            cohort_base["c"],
            cohort_base["v"],
            cohort_base["vavg"],
            cohort_base["atr"],
            sig_slice["trend"],
            sig_slice["ob"],
            sig_slice["ob_high"],
            sig_slice["ob_low"],
            cohort_base["zeros_i8"],
            cohort_base["zeros_i8"],
            room,
            room,
            ctx.market,
            ctx.dates,
            ctx.minutes,
            p_vec,
            intraday_flag,
            float(task["cost_bps"]),
            1.0,
            None,
            int(task["entry_policy"]),
            0,
            0.0,
            float(task["participation"]),
            cohort_base["lots"],
            target_mode,
        )
        extra = _derive_extra_metrics(metrics, equity_daily, ctx.daily_regime, ctx.tf, ctx.bench_ret_pct)
        row.update(extra)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error_msg"] = f"{type(exc).__name__}: {exc}"
    row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    row["created_utc"] = _iso_utc(_utc_now())
    return row


def _execute_tasks_for_signal(
    executor: ThreadPoolExecutor,
    engine_mod: Any,
    ctx: PanelContext,
    psig: PreparedSignal,
    tasks_by_cat: Mapping[str, List[Dict[str, Any]]],
    db: ResultDB,
    done_ids: set,
    max_mem_mb: float,
    stats_counter: Dict[str, int],
    checkpoint_cb: Any,
    deadline_utc: datetime,
    stop_reserve_sec: float,
) -> bool:
    """Execute simulation tasks grouped by category. Returns True if interrupted/deadline hit."""
    hit_stop = False
    for category, task_list in tasks_by_cat.items():
        if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= stop_reserve_sec:
            return True
        if not task_list:
            continue

        sp = ctx.cohorts[category]
        idx = sp.indices
        cohort_base = ctx.get_cohort_base(category, max_mem_mb)

        # Slice prepared signal arrays once per category.
        if category == "all_ordinary_equity" and idx.shape[0] == ctx.n_sym:
            sig_slice = {
                "ob": psig.ob,
                "ob_high": psig.ob_high,
                "ob_low": psig.ob_low,
                "trend": psig.trend,
            }
            elig_b, lcnt, scnt, act_st = psig.eligible_bars, psig.long_cnt, psig.short_cnt, psig.active_stocks
        else:
            ob_s = np.ascontiguousarray(np.take(psig.ob, idx, axis=1), dtype=np.int8)
            obh_s = np.ascontiguousarray(np.take(psig.ob_high, idx, axis=1), dtype=np.float32)
            obl_s = np.ascontiguousarray(np.take(psig.ob_low, idx, axis=1), dtype=np.float32)
            tr_s = np.ascontiguousarray(np.take(psig.trend, idx, axis=2), dtype=np.int8)
            sig_slice = {"ob": ob_s, "ob_high": obh_s, "ob_low": obl_s, "trend": tr_s}
            elig_b, lcnt, scnt, act_st = _signal_stats_for_indices_numba(
                psig.ob, ctx.age, ctx.o, ctx.h, ctx.l, ctx.c, idx, AGE_GATE_SESSIONS
            )

        if psig.target is not None:
            sig_slice["target"] = (
                psig.target if category == "all_ordinary_equity" and idx.shape[0] == ctx.n_sym
                else np.ascontiguousarray(psig.target[:, idx])
            )

        sig_rate = (100.0 * float(lcnt + scnt) / float(elig_b)) if elig_b > 0 else 0.0
        zero_rows: List[Dict[str, Any]] = []
        run_tasks: List[Dict[str, Any]] = []

        for t in task_list:
            rt = t["row_template"]
            rt["eligible_stock_bars"] = int(elig_b)
            rt["signal_count_long"] = int(lcnt)
            rt["signal_count_short"] = int(scnt)
            rt["invalid_geom_signals"] = int(psig.invalid_geom)
            rt["active_signal_stocks"] = int(act_st)
            rt["signal_bar_rate_pct"] = float(sig_rate)
            rt["signal_fingerprint"] = psig.fingerprint
            if psig.target is not None:
                target_note = "structural target" if ctx.target_exit_mode == 1 else "2R with structural-target eligibility"
                rt["limitations"] = " | ".join(filter(None, (rt["limitations"], target_note)))

            sm = int(t["side_mode"])
            no_sig = (sm == 0 and lcnt == 0) or (sm == 1 and scnt == 0) or (sm == 2 and (lcnt + scnt) == 0)
            if no_sig:
                rt["status"] = "sparse_zero_signals"
                rt["limitations"] = (rt["limitations"] + "; " if rt["limitations"] else "") + "0 eligible signals for side_mode"
                rt.update(_zero_metrics_row(ctx.n_days_trade, ctx.bench_ret_pct))
                rt["created_utc"] = _iso_utc(_utc_now())
                zero_rows.append(rt)
            else:
                run_tasks.append(t)

        if zero_rows:
            db.insert_evaluations(zero_rows)
            for zr in zero_rows:
                done_ids.add(zr["sim_id"])
                stats_counter["done"] += 1

        if run_tasks:
            futs = [executor.submit(_run_sim_task, engine_mod, ctx, cohort_base, sig_slice, t) for t in run_tasks]
            batch: List[Dict[str, Any]] = []
            for fut in as_completed(futs):
                res_row = fut.result()
                batch.append(res_row)
                done_ids.add(res_row["sim_id"])
                stats_counter["done"] += 1
                if res_row["status"] == "error":
                    stats_counter["errors"] += 1
                if len(batch) >= 16:
                    db.insert_evaluations(batch)
                    batch.clear()
                    checkpoint_cb(f"{ctx.year}/{ctx.tf} {psig.strategy} p{psig.profile} {category}")
            if batch:
                db.insert_evaluations(batch)
                batch.clear()

        del sig_slice
        checkpoint_cb(f"{ctx.year}/{ctx.tf} {psig.strategy} p{psig.profile} {category}")

    return hit_stop


# ---------------------------------------------------------------------------
# Deterministic variant generators (Stages C, D, F)
# ---------------------------------------------------------------------------

def _stage_c_variant_defs(sleeve: str, tf: str, side_mode: int, entry_policy: int) -> List[Tuple[str, Dict[str, Any]]]:
    """Structured nearby stop/target/holding/sizing/regime variants."""
    core = _core_params_for(sleeve, tf, side_mode, entry_policy)
    variants: List[Tuple[str, Dict[str, Any]]] = []

    # Wave C2: Exit / TP / BE / Trail templates
    exit_templates = [
        ("C2_exit_tp15", {"tp1": 1.5, "tp2": 0.0, "partial": 1.0, "be_mode": 0, "trail_mode": 0}),
        ("C2_exit_tp30", {"tp1": 3.0, "tp2": 0.0, "partial": 1.0, "be_mode": 0, "trail_mode": 0}),
        ("C2_exit_p50_15_30_be", {"tp1": 1.5, "tp2": 3.0, "partial": 0.5, "be_mode": 1, "trail_mode": 0}),
        ("C2_exit_p50_20_40_be", {"tp1": 2.0, "tp2": 4.0, "partial": 0.5, "be_mode": 1, "trail_mode": 0}),
        ("C2_exit_trail_always", {"tp1": 0.0, "tp2": 0.0, "partial": 0.0, "be_mode": 0, "trail_mode": 2, "trail_atr": 0.5}),
        ("C2_exit_tp15_trail", {"tp1": 1.5, "tp2": 0.0, "partial": 0.5, "be_mode": 1, "trail_mode": 1, "trail_atr": 0.25}),
    ]
    for wave, upd in exit_templates:
        p = dict(core)
        p.update(upd)
        variants.append((wave, p))

    # Wave C3: Stop buffers, bounds, holding timeout, and limit expiry
    for buf_atr in (0.15, 0.30):
        p = dict(core)
        p["atr_buffer"] = buf_atr
        variants.append(("C3_stop_atr_buf", p))
    p_sbuf = dict(core)
    p_sbuf["stop_buffer_pct"] = 0.001
    variants.append(("C3_stop_pct_buf", p_sbuf))
    if entry_policy == 0:
        for exp_bars in ((1, 2, 5) if sleeve == "intraday" else (2, 3, 8)):
            if exp_bars != core["entry_expiry"]:
                p = dict(core)
                p["entry_expiry"] = exp_bars
                variants.append(("C3_expiry", p))
    for to_bars in TIMEOUT_SWEEP_BY_SLEEVE_TF.get((sleeve, tf), ()):
        if to_bars != core["timeout"]:
            p = dict(core)
            p["timeout"] = to_bars
            variants.append(("C3_timeout", p))

    # Wave C4: Sizing / slots / risk / daily cap
    for slots, max_w, risk, mnd in (
        (5, 0.20, 0.010, 3),
        (15, 0.10, 0.005, 5),
        (20, 0.08, 0.0025, 10),
        (8, 0.20, 0.0075, 4),
    ):
        p = dict(core)
        p["slots"] = slots
        p["max_weight"] = max_w
        p["risk"] = risk
        p["max_new_day"] = mnd
        variants.append(("C4_sizing", p))

    # Wave C5: Lagged NIFTYBEES regime filters
    for mt in (1, 2, 3):
        if side_mode == 0 and mt == 3:
            continue
        if side_mode == 1 and mt == 2:
            continue
        p = dict(core)
        p["mkt_trend"] = mt
        variants.append(("C5_regime_trend", p))
    for mdd in (0.10, 0.15):
        p = dict(core)
        p["max_mkt_dd"] = mdd
        variants.append(("C5_regime_dd", p))
    for mb in (0.35, 0.50):
        p = dict(core)
        p["min_breadth"] = mb
        variants.append(("C5_regime_breadth", p))

    return variants


def _sample_stage_f_variant(
    round_idx: int,
    sample_idx: int,
    strategy: str,
    tf: str,
    sleeve: str,
    side_mode: int,
    entry_policy: int,
    profile_count: int,
    cohort_choices: Sequence[str],
) -> Tuple[int, str, float, Dict[str, Any]]:
    """Deterministically generate a Stage F deeper variant without repeating offsets."""
    seed_str = f"stageF_v1|{round_idx}|{sample_idx}|{strategy}|{tf}|{sleeve}|{side_mode}"
    seed = int.from_bytes(hashlib.sha256(seed_str.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)

    profile = rng.randrange(max(1, profile_count))
    category = rng.choice(list(cohort_choices))
    participation = rng.choice((0.005, 0.01, 0.02, 0.05))
    p = _core_params_for(sleeve, tf, side_mode, entry_policy)

    p["atr_buffer"] = rng.choice((0.0, 0.0, 0.10, 0.20, 0.35, 0.50))
    if p["atr_buffer"] == 0.0:
        p["stop_buffer_pct"] = rng.choice((0.0, 0.0, 0.001, 0.002))
    if sleeve == "intraday":
        p["min_stop"] = rng.choice((0.0015, 0.002, 0.003, 0.005))
        p["max_stop"] = rng.choice((0.04, 0.06, 0.08, 0.12))
    elif sleeve == "weekly":
        p["min_stop"] = rng.choice((0.005, 0.01, 0.02))
        p["max_stop"] = rng.choice((0.15, 0.25, 0.35))
    else:
        p["min_stop"] = rng.choice((0.003, 0.005, 0.01, 0.015))
        p["max_stop"] = rng.choice((0.12, 0.18, 0.25, 0.30))

    exit_style = rng.choice(("single_tp", "split_tp", "trail_only", "tp_trail"))
    if exit_style == "single_tp":
        p["tp1"] = rng.choice((1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0))
        p["tp2"] = 0.0
        p["partial"] = 1.0
        p["be_mode"] = 0
        p["trail_mode"] = 0
        p["trail_atr"] = 0.0
    elif exit_style == "split_tp":
        tp1 = rng.choice((1.0, 1.5, 2.0))
        tp2 = rng.choice((2.5, 3.0, 4.0, 5.0))
        p["tp1"] = tp1
        p["tp2"] = max(tp1 + 1.0, tp2)
        p["partial"] = rng.choice((0.33, 0.5, 0.67))
        p["be_mode"] = rng.choice((0, 1))
        p["be_offset"] = rng.choice((0.0, 0.1, 0.2)) if p["be_mode"] == 1 else 0.0
        p["trail_mode"] = rng.choice((0, 1))
        p["trail_atr"] = rng.choice((0.0, 0.25, 0.5)) if p["trail_mode"] else 0.0
    elif exit_style == "trail_only":
        p["tp1"] = 0.0
        p["tp2"] = 0.0
        p["partial"] = 0.0
        p["be_mode"] = 0
        p["trail_mode"] = 2
        p["trail_atr"] = rng.choice((0.0, 0.25, 0.5, 1.0))
    else:
        p["tp1"] = rng.choice((1.25, 1.5, 2.0))
        p["tp2"] = 0.0
        p["partial"] = rng.choice((0.33, 0.5))
        p["be_mode"] = rng.choice((0, 1))
        p["trail_mode"] = 1
        p["trail_atr"] = rng.choice((0.0, 0.25, 0.5, 0.75))

    if entry_policy == 0:
        p["entry_expiry"] = rng.choice((1, 2, 3, 5, 8) if sleeve != "weekly" else (1, 2, 3, 4))
    else:
        p["entry_expiry"] = 1
    p["timeout"] = rng.choice(TIMEOUT_SWEEP_BY_SLEEVE_TF.get((sleeve, tf), (0, 20)))

    p["slots"] = rng.choice((4, 5, 6, 8, 10, 12, 15, 20, 25))
    p["max_weight"] = rng.choice((0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25))
    p["risk"] = rng.choice((0.0025, 0.004, 0.005, 0.0075, 0.01, 0.0125))
    p["max_new_day"] = rng.choice((2, 3, 4, 5, 8, 10))

    p["mkt_trend"] = rng.choice((0, 0, 1, 2, 3))
    if side_mode == 0 and p["mkt_trend"] == 3:
        p["mkt_trend"] = 0
    if side_mode == 1 and p["mkt_trend"] == 2:
        p["mkt_trend"] = 0
    p["max_mkt_dd"] = rng.choice((0.0, 0.0, 0.08, 0.12, 0.15, 0.20))
    p["min_breadth"] = rng.choice((0.0, 0.0, 0.30, 0.40, 0.50))
    p["max_breadth"] = rng.choice((0.0, 0.0, 0.80, 0.90))
    if p["max_breadth"] > 0.0 and p["min_breadth"] >= p["max_breadth"]:
        p["max_breadth"] = 0.0

    return profile, category, participation, p


# ---------------------------------------------------------------------------
# Checksummed selection freeze (STRICTLY 2023/2024 only)
# ---------------------------------------------------------------------------

def _build_or_load_selection_freeze(
    db: ResultDB,
    freeze_path: Path,
    freeze_id: str,
    top_k: int = 3,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Build immutable SHA-256 checksummed freeze strictly from 2023/2024 results."""
    warnings: List[str] = []
    if freeze_path.exists():
        data = json.loads(freeze_path.read_text(encoding="utf-8"))
        stored_sha = str(data.get("sha256", ""))
        payload = {k: v for k, v in data.items() if k != "sha256"}
        calc_sha = _sha256_text(_canonical_json(payload))
        if calc_sha != stored_sha:
            raise RuntimeError(f"Selection freeze checksum mismatch at {freeze_path}: stored={stored_sha}, calc={calc_sha}")
        return data, warnings

    sel_placeholders = ",".join("?" for _ in SELECTION_YEARS)
    rows = db.conn.execute(
        f"""
        SELECT config_id, strategy, profile, sleeve, tf, side_mode, category,
               year, participation, entry_policy, params_json,
               net_return_pct, max_drawdown_pct, trades, annualized_sharpe
        FROM evaluations
        WHERE status='ok'
          AND fold_role='selection'
          AND year IN ({sel_placeholders})
          AND cost_bps = 10.0
          AND category = 'all_ordinary_equity'
          AND stage IN ('A_core', 'C_variants', 'D_sensitivity')
        """,
        SELECTION_YEARS,
    ).fetchall()

    grouped: Dict[Tuple[str, str, str, int, str], Dict[int, sqlite3.Row]] = {}
    meta_by_cfg: Dict[Tuple[str, str, str, int, str], Dict[str, Any]] = {}
    for r in rows:
        key = (r["strategy"], r["sleeve"], r["tf"], int(r["side_mode"]), r["config_id"])
        grouped.setdefault(key, {})[int(r["year"])] = r
        meta_by_cfg[key] = {
            "config_id": r["config_id"],
            "strategy": r["strategy"],
            "profile": int(r["profile"]),
            "sleeve": r["sleeve"],
            "tf": r["tf"],
            "side_mode": int(r["side_mode"]),
            "category": r["category"],
            "participation": float(r["participation"]),
            "entry_policy": int(r["entry_policy"]),
            "params": json.loads(r["params_json"]),
        }

    buckets: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = {}
    for key, by_yr in grouped.items():
        rets = [float(by_yr[y]["net_return_pct"]) for y in sorted(by_yr) if by_yr[y]["net_return_pct"] is not None]
        if not rets:
            continue
        dds = [float(by_yr[y]["max_drawdown_pct"] or 0.0) for y in sorted(by_yr)]
        sharpes = [max(-5.0, min(5.0, float(by_yr[y]["annualized_sharpe"] or 0.0))) for y in sorted(by_yr)]
        tot_tr = sum(int(by_yr[y]["trades"] or 0) for y in sorted(by_yr))
        if tot_tr < 2:
            continue
        mean_ret = sum(rets) / len(rets)
        min_ret = min(rets)
        mean_sh = sum(sharpes) / len(sharpes)
        worst_dd = max(dds) if dds else 0.0
        trade_bonus = min(1.0, float(tot_tr) / 40.0)
        score = (0.45 * mean_sh + 0.35 * (min_ret / 10.0) + 0.20 * (mean_ret / 10.0) - 0.15 * (worst_dd / 10.0)) * (0.5 + 0.5 * trade_bonus)

        m = dict(meta_by_cfg[key])
        m.update({
            "selection_score": round(score, 6),
            "sel_2023_ret": _safe_float(by_yr[2023]["net_return_pct"]) if 2023 in by_yr else None,
            "sel_2024_ret": _safe_float(by_yr[2024]["net_return_pct"]) if 2024 in by_yr else None,
            "sel_mean_sharpe": round(mean_sh, 6),
            "sel_total_trades": int(tot_tr),
            "sel_max_dd": round(worst_dd, 4),
            "n_selection_years": len(by_yr),
        })
        bkey = (m["strategy"], m["sleeve"], m["tf"], m["side_mode"])
        buckets.setdefault(bkey, []).append(m)

    entries: List[Dict[str, Any]] = []
    for bkey in sorted(buckets.keys()):
        cands = buckets[bkey]
        # Prefer candidates meeting stricter trade floor first, else fallback clearly.
        sleeve = bkey[1]
        floor = 20 if sleeve == "intraday" else (6 if sleeve == "weekly" else 10)
        strong = [c for c in cands if c["sel_total_trades"] >= floor and c["n_selection_years"] >= 2]
        pool = strong if strong else cands
        pool.sort(key=lambda x: (-x["selection_score"], -x["sel_total_trades"], x["config_id"]))
        for rank, cand in enumerate(pool[:top_k], start=1):
            rec = dict(cand)
            rec["rank"] = rank
            rec["low_trade_count_freeze"] = bool(cand["sel_total_trades"] < floor)
            rec["single_selection_year"] = bool(cand["n_selection_years"] < 2)
            entries.append(rec)

    payload = {
        "freeze_id": freeze_id,
        "created_utc": _iso_utc(_utc_now()),
        "selection_years": list(SELECTION_YEARS),
        "selection_cost_bps": 10.0,
        "selection_category": "all_ordinary_equity",
        "top_k_per_family_sleeve_tf_side": int(top_k),
        "note": "Frozen strictly from 2023/2024 selection folds prior to scoring fine-tuned candidates on 2025/2026.",
        "n_selected": len(entries),
        "entries": entries,
    }
    sha = _sha256_text(_canonical_json(payload))
    full = dict(payload)
    full["sha256"] = sha
    _atomic_write_json(freeze_path, full)

    db.conn.execute(
        "INSERT OR REPLACE INTO freezes(freeze_id, sha256, path, created_utc, selection_years_json, n_selected, notes) "
        "VALUES(?, ?, ?, ?, ?, ?, ?)",
        (freeze_id, sha, str(freeze_path), payload["created_utc"], json.dumps(list(SELECTION_YEARS)), len(entries), payload["note"]),
    )
    if entries:
        db.conn.executemany(
            """
            INSERT OR REPLACE INTO freeze_entries(
                freeze_id, config_id, strategy, profile, sleeve, tf, side_mode, category,
                rank, selection_score, sel_2023_ret, sel_2024_ret, sel_mean_sharpe,
                sel_total_trades, sel_max_dd, params_json
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    freeze_id, e["config_id"], e["strategy"], e["profile"], e["sleeve"],
                    e["tf"], e["side_mode"], e["category"], e["rank"], e["selection_score"],
                    e["sel_2023_ret"], e["sel_2024_ret"], e["sel_mean_sharpe"],
                    e["sel_total_trades"], e["sel_max_dd"], _canonical_json(e["params"]),
                )
                for e in entries
            ],
        )
    db.conn.commit()
    return full, warnings


def _verify_freeze_file(freeze_path: Path) -> str:
    data = json.loads(freeze_path.read_text(encoding="utf-8"))
    stored_sha = str(data.get("sha256", ""))
    payload = {k: v for k, v in data.items() if k != "sha256"}
    calc_sha = _sha256_text(_canonical_json(payload))
    if not stored_sha or calc_sha != stored_sha:
        raise RuntimeError(f"Freeze checksum verification failed for {freeze_path}")
    return calc_sha


# ---------------------------------------------------------------------------
# Reporting (progress.json, report_live.md, report_final.md, CSV tables)
# ---------------------------------------------------------------------------

def _export_csv_query(db: ResultDB, path: Path, sql: str, params: Sequence[Any] = ()) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = db.conn.execute(sql, params)
    cols = [d[0] for d in cur.description] if cur.description else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for row in cur:
            w.writerow(list(row))
            count += 1
    os.replace(tmp, path)
    return count


def _write_tables(db: ResultDB, out_dir: Path) -> Dict[str, int]:
    tdir = out_dir / "tables"
    return {
        "stage_a_core": _export_csv_query(
            db, tdir / "stage_a_core.csv",
            "SELECT strategy,family_status,profile,year,fold_role,tf,sleeve,side_label,cost_bps,participation,"
            "entry_policy,status,stock_count,active_signal_stocks,signal_count_long,signal_count_short,"
            "signal_bar_rate_pct,net_return_pct,cagr_pct,max_drawdown_pct,trades,long_trades,short_trades,"
            "win_rate_pct,profit_factor,pf_infinite,total_fees,charges_pct_cap,annualized_sharpe,sortino,"
            "calmar,active_eq_days_pct,bull_ret_pct,bear_ret_pct,neutral_ret_pct,bench_ret_pct,"
            "excess_vs_bench_pct,limitations FROM evaluations WHERE stage='A_core' "
            "ORDER BY strategy,tf,sleeve,side_mode,year,cost_bps",
        ),
        "stage_b_categories": _export_csv_query(
            db, tdir / "stage_b_categories.csv",
            "SELECT strategy,family_status,year,fold_role,tf,sleeve,side_label,category,cohort_group,"
            "descriptive_only,cost_bps,status,stock_count,trades,net_return_pct,max_drawdown_pct,"
            "annualized_sharpe,total_fees,active_eq_days_pct,limitations FROM evaluations "
            "WHERE stage='B_categories' ORDER BY strategy,tf,sleeve,side_mode,cohort_group,category,year,cost_bps",
        ),
        "frozen_replay": _export_csv_query(
            db, tdir / "frozen_replay.csv",
            "SELECT fe.freeze_id,fe.rank,fe.selection_score,fe.sel_2023_ret,fe.sel_2024_ret,"
            "fe.sel_mean_sharpe,fe.sel_total_trades,fe.sel_max_dd,"
            "e.strategy,e.profile,e.sleeve,e.tf,e.side_label,e.category,e.year,e.fold_role,e.cost_bps,"
            "e.status,e.trades,e.net_return_pct,e.max_drawdown_pct,e.annualized_sharpe,e.total_fees,"
            "e.excess_vs_bench_pct FROM freeze_entries fe "
            "LEFT JOIN evaluations e ON e.config_id=fe.config_id AND e.category=fe.category "
            "ORDER BY fe.freeze_id,fe.strategy,fe.sleeve,fe.tf,fe.side_mode,fe.rank,e.year,e.cost_bps",
        ),
        "panel_stats": _export_csv_query(db, tdir / "panel_stats.csv", "SELECT * FROM panel_stats ORDER BY year,tf"),
        "cohort_coverage": _export_csv_query(db, tdir / "cohort_coverage.csv", "SELECT * FROM cohorts ORDER BY year,tf,cohort_group,category"),
        "errors": _export_csv_query(
            db, tdir / "errors.csv",
            "SELECT stage,strategy,profile,year,tf,sleeve,side_label,category,cost_bps,error_msg,created_utc "
            "FROM evaluations WHERE status='error' ORDER BY created_utc DESC",
        ),
    }


def _render_report_md(
    db: ResultDB,
    progress: Mapping[str, Any],
    final: bool = False,
) -> str:
    summ = db.status_summary()
    cov = progress.get("coverage", {})
    lines: List[str] = []
    title = "Indian ICT/SMC Overnight Wide Research — FINAL Report" if final else "Indian ICT/SMC Overnight Wide Research — Live Checkpoint"
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- **Status**: `{progress.get('status')}` | **Stage**: `{progress.get('stage')}`")
    lines.append(f"- **Start (UTC)**: `{progress.get('start_utc')}` | **Updated (UTC)**: `{progress.get('updated_utc')}`")
    lines.append(f"- **Deadline**: `{progress.get('deadline_ist')}` (`{progress.get('deadline_utc')}`)")
    lines.append(
        f"- **Runtime**: `{_fmt_num(progress.get('runtime_seconds', 0)/60.0, 1)} min` | "
        f"**Remaining**: `{_fmt_num(progress.get('remaining_seconds', 0)/60.0, 1)} min` | "
        f"**Memory RSS**: `{_fmt_num(progress.get('memory_mb', 0), 0)} MB` | **Workers**: `{progress.get('workers')}`"
    )
    lines.append(
        f"- **Evaluations**: `{summ['total_rows']}` total (`{summ['ok_count']}` ok, `{summ['error_count']}` errors, "
        f"`{summ['unique_configs_ok']}` unique ok configs)"
    )
    if progress.get("freeze_sha256"):
        lines.append(f"- **Selection Freeze SHA-256**: `{progress['freeze_sha256']}`")
    lines.append("")

    # Critical caveats & multiple-testing disclosures.
    lines.append("## Critical Warnings & Statistical Disclosures")
    lines.append("")
    lines.append("- **No new independent holdout**: 2023/2024 are historical selection folds; 2025 (validation) and 2026 (latest local data) were previously examined in this workspace.")
    lines.append(f"- **Multiple-testing / selection bias**: `{summ['unique_configs_ok']}` distinct configurations have been scored. Top selection-fold Sharpe/returns suffer winner's curse; always inspect paired Stage E frozen replay decay.")
    lines.append("- **Short-selling & leverage**: Cash-intraday shorts (1h/2h) assume theoretical availability, reserve >=100% notional (no leverage), and force square-off at 15:15 IST. Actual borrow, auction, circuit-band, and ban restrictions are not modeled locally. Delivery/weekly sleeves are strictly long-only.")
    lines.append("- **Liquidity & execution**: Position size capped at `participation` (core 1%) of strictly causal prior-20 observed bar volume (`vavg`); limit-touch fills do not model queue depth or UC/LC execution blocks.")
    lines.append("- **Security flags & board lots**: `all_ordinary_equity` includes NORMAL ordinary equities only; PCA/IPO/other flagged securities and funds/ETFs are descriptive cohorts only. Historical board lots are used when provided; otherwise lot=1 only for NORMAL ordinary equities.")
    lines.append("- **Industry metadata**: `industry.csv` uses current NSE Indices constituent snapshots. Historical industry membership and delisted instruments may be missing. `ind_unknown` keeps unmatched stocks visible.")
    for w in progress.get("warnings", []):
        lines.append(f"- **Metadata warning**: {w}")
    lines.append("")

    # Family inventory
    fam_rows = db.conn.execute("SELECT status, COUNT(*) FROM families GROUP BY status ORDER BY status").fetchall()
    fam_str = ", ".join(f"{r[0]}={r[1]}" for r in fam_rows) or "none"
    cat_cnt = int(db.conn.execute("SELECT COUNT(*) FROM book_catalog").fetchone()[0])
    lines.append("## Catalog & Coverage Summary")
    lines.append("")
    lines.append(f"- **Strategy families**: {fam_str} (Stage A touched: `{summ['families_stage_a']}`, Stage B touched: `{summ['families_stage_b']}`)")
    lines.append(f"- **Book catalog entries**: `{cat_cnt}`")
    lines.append(f"- **Years loaded**: `{summ['years_loaded']}` | **Timeframes loaded**: `{summ['tfs_loaded']}`")
    lines.append(f"- **AMFI cap.csv available**: `{cov.get('cap_csv_available')}` | **Nifty500 industry.csv available**: `{cov.get('industry_csv_available')}`")
    lines.append(f"- **By stage**: `{json.dumps(summ['by_stage'], sort_keys=True)}`")
    lines.append(f"- **By status**: `{json.dumps(summ['by_status'], sort_keys=True)}`")
    lines.append("")

    # Panel stats table
    ps_rows = db.conn.execute("SELECT * FROM panel_stats ORDER BY year, tf").fetchall()
    if ps_rows:
        lines.append("## Panel Metadata & Benchmark Summary")
        lines.append("")
        lines.append("| Year | TF | Bars (trade/total) | Days | Sym | Ord | ETF/Fund | PCA | IPO | Other | Bench % | Bench DD% | Bench Sh | Bull/Bear/Neut Days | Has Lots |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in ps_rows:
            lines.append(
                f"| {r['year']} | {r['tf']} | {r['n_bars_trade']}/{r['n_bars_total']} | {r['n_days_trade']} | "
                f"{r['n_symbols_total']} | {r['n_ordinary']} | {r['n_fund_etf']} | {r['n_pca']} | {r['n_ipo']} | "
                f"{r['n_other_flag']} | {_fmt_num(r['bench_ret_pct'])} | {_fmt_num(r['bench_max_dd_pct'])} | "
                f"{_fmt_num(r['bench_sharpe'])} | {r['bench_bull_days']}/{r['bench_bear_days']}/{r['bench_neutral_days']} | {r['has_lot_size']} |"
            )
        lines.append("")

    # Stage A Core Highlights (cost_bps=10, paired 5 shown in CSV)
    sa_rows = db.conn.execute(
        """
        SELECT strategy, family_status, tf, sleeve, side_label,
               AVG(CASE WHEN year IN (2023,2024) AND cost_bps=10 THEN net_return_pct END) AS sel10,
               AVG(CASE WHEN year IN (2023,2024) AND cost_bps=5  THEN net_return_pct END) AS sel5,
               AVG(CASE WHEN year=2025 AND cost_bps=10 THEN net_return_pct END) AS val25_10,
               AVG(CASE WHEN year=2026 AND cost_bps=10 THEN net_return_pct END) AS lat26_10,
               AVG(CASE WHEN cost_bps=10 THEN max_drawdown_pct END) AS avg_dd,
               AVG(CASE WHEN cost_bps=10 THEN annualized_sharpe END) AS avg_sh,
               SUM(CASE WHEN cost_bps=10 THEN trades ELSE 0 END) AS tot_tr,
               SUM(CASE WHEN cost_bps=10 THEN COALESCE(total_fees,0) ELSE 0 END) AS tot_fees
        FROM evaluations
        WHERE stage='A_core' AND status='ok'
        GROUP BY strategy, family_status, tf, sleeve, side_label
        ORDER BY sel10 DESC
        LIMIT 60
        """
    ).fetchall()
    if sa_rows:
        lines.append("## Stage A — Core All-Ordinary Equity (Top 60 by 2023/2024 10 bps)")
        lines.append("")
        lines.append("| Strategy | Status | TF | Sleeve | Side | 23-24 @5% | 23-24 @10% | 2025 @10% | 2026 @10% | Avg DD% | Avg Sh | Trades | Fees INR |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sa_rows:
            lines.append(
                f"| {r['strategy']} | {r['family_status']} | {r['tf']} | {r['sleeve']} | {r['side_label']} | "
                f"{_fmt_num(r['sel5'])} | {_fmt_num(r['sel10'])} | {_fmt_num(r['val25_10'])} | {_fmt_num(r['lat26_10'])} | "
                f"{_fmt_num(r['avg_dd'])} | {_fmt_num(r['avg_sh'])} | {int(r['tot_tr'] or 0)} | {_fmt_num(r['tot_fees'], 0)} |"
            )
        lines.append("")

    # Stage B Category Summary
    sb_rows = db.conn.execute(
        """
        SELECT cohort_group, category, descriptive_only,
               COUNT(DISTINCT strategy) AS fams,
               MAX(stock_count) AS max_stocks,
               SUM(CASE WHEN status='ok' AND cost_bps=10 THEN 1 ELSE 0 END) AS ok_runs,
               AVG(CASE WHEN status='ok' AND cost_bps=10 THEN net_return_pct END) AS avg_ret10,
               AVG(CASE WHEN status='ok' AND cost_bps=10 THEN max_drawdown_pct END) AS avg_dd10,
               SUM(CASE WHEN status='ok' AND cost_bps=10 THEN trades ELSE 0 END) AS trades10
        FROM evaluations
        WHERE stage='B_categories'
        GROUP BY cohort_group, category, descriptive_only
        ORDER BY cohort_group, avg_ret10 DESC
        LIMIT 50
        """
    ).fetchall()
    if sb_rows:
        lines.append("## Stage B — Category Cohort Summary (10 bps)")
        lines.append("")
        lines.append("| Group | Category | DescOnly | Fams | MaxStocks | OkRuns | AvgRet% | AvgDD% | Trades |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sb_rows:
            lines.append(
                f"| {r['cohort_group']} | {r['category']} | {r['descriptive_only']} | {r['fams']} | "
                f"{r['max_stocks']} | {r['ok_runs']} | {_fmt_num(r['avg_ret10'])} | {_fmt_num(r['avg_dd10'])} | {int(r['trades10'] or 0)} |"
            )
        lines.append("")

    # Stage E Frozen Replay Comparison
    fr_rows = db.conn.execute(
        """
        SELECT fe.strategy, fe.profile, fe.sleeve, fe.tf, fe.side_mode, fe.rank,
               fe.selection_score, fe.sel_2023_ret, fe.sel_2024_ret, fe.sel_total_trades,
               MAX(CASE WHEN e.year=2025 AND e.cost_bps=10 THEN e.net_return_pct END) AS val25_10,
               MAX(CASE WHEN e.year=2026 AND e.cost_bps=10 THEN e.net_return_pct END) AS lat26_10,
               MAX(CASE WHEN e.year=2025 AND e.cost_bps=10 THEN e.trades END) AS tr25,
               MAX(CASE WHEN e.year=2026 AND e.cost_bps=10 THEN e.trades END) AS tr26
        FROM freeze_entries fe
        LEFT JOIN evaluations e ON e.config_id=fe.config_id AND e.category=fe.category AND e.status='ok'
        GROUP BY fe.freeze_id, fe.config_id, fe.category
        ORDER BY fe.selection_score DESC
        LIMIT 40
        """
    ).fetchall()
    if fr_rows:
        lines.append("## Stage E — Checksummed Selection Freeze Replay (2023/24 Frozen -> 2025/26 @10 bps)")
        lines.append("")
        lines.append("| Strategy | Prof | Sleeve | TF | Side | Rank | SelScore | 2023% | 2024% | SelTr | 2025% | Tr25 | 2026% | Tr26 |")
        lines.append("|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in fr_rows:
            lines.append(
                f"| {r['strategy']} | {r['profile']} | {r['sleeve']} | {r['tf']} | {SIDE_LABELS.get(int(r['side_mode']), r['side_mode'])} | "
                f"{r['rank']} | {_fmt_num(r['selection_score'], 3)} | {_fmt_num(r['sel_2023_ret'])} | {_fmt_num(r['sel_2024_ret'])} | "
                f"{int(r['sel_total_trades'] or 0)} | {_fmt_num(r['val25_10'])} | {int(r['tr25'] or 0)} | "
                f"{_fmt_num(r['lat26_10'])} | {int(r['tr26'] or 0)} |"
            )
        lines.append("")

    # Blocked / Sparse / Zero accounting
    non_ok = db.conn.execute(
        """
        SELECT status, COUNT(*) AS cnt
        FROM evaluations
        WHERE status IN ('blocked','blocked_missing_metadata','overlay_only','zero_stocks','sparse_skipped','sparse_zero_signals')
        GROUP BY status ORDER BY status
        """
    ).fetchall()
    if non_ok:
        lines.append("## Blocked, Zero, and Sparse Accounting")
        lines.append("")
        for r in non_ok:
            lines.append(f"- `{r['status']}`: `{r['cnt']}` rows")
        lines.append("")

    # Blocked families list
    bfams = db.conn.execute("SELECT slug, name, limitations FROM families WHERE status='blocked' ORDER BY slug").fetchall()
    if bfams:
        lines.append("### Blocked Strategy Families")
        lines.append("")
        for r in bfams:
            lines.append(f"- `{r['slug']}` ({r['name']}): {r['limitations']}")
        lines.append("")

    # Recent errors
    if summ["recent_errors"]:
        lines.append("## Recent Errors (Last 10)")
        lines.append("")
        for e in summ["recent_errors"]:
            lines.append(f"- `{e['strategy']}` {e['year']}/{e['tf']} `{e['category']}`: {e['error']}")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Checkpoint controller
# ---------------------------------------------------------------------------

class ProgressTracker:
    def __init__(
        self,
        db: ResultDB,
        out_dir: Path,
        start_utc: datetime,
        deadline_utc: datetime,
        workers: int,
        cap_available: bool,
        industry_available: bool,
        families: Mapping[str, Mapping[str, Any]],
        warnings: List[str],
    ) -> None:
        self.db = db
        self.out_dir = out_dir
        self.start_utc = start_utc
        self.deadline_utc = deadline_utc
        self.workers = workers
        self.cap_available = cap_available
        self.industry_available = industry_available
        self.families = families
        self.warnings = warnings
        self.stage = "init"
        self.status = "running"
        self.freeze_sha256: Optional[str] = None
        self.skipped_resumed = 0
        self.last_write_ts = 0.0
        self.last_report_ts = 0.0

    def add_warning(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def write(self, current: Any = None, force: bool = False, write_report: bool = False, final: bool = False) -> None:
        now = _utc_now()
        mono = time.monotonic()
        if not force and (mono - self.last_write_ts) < 5.0:
            return
        self.last_write_ts = mono

        summ = self.db.status_summary()
        fam_counts: Dict[str, int] = {}
        for info in self.families.values():
            st = str(info.get("status", "unknown")).lower()
            fam_counts[st] = fam_counts.get(st, 0) + 1

        progress = {
            "version": RUNNER_VERSION,
            "status": self.status,
            "stage": self.stage,
            "current": current if current is not None else {},
            "start_utc": _iso_utc(self.start_utc),
            "updated_utc": _iso_utc(now),
            "deadline_utc": _iso_utc(self.deadline_utc),
            "deadline_ist": _iso_ist(self.deadline_utc),
            "runtime_seconds": round((now - self.start_utc).total_seconds(), 2),
            "remaining_seconds": round((self.deadline_utc - now).total_seconds(), 2),
            "workers": self.workers,
            "memory_mb": round(_get_rss_mb(), 1),
            "completed": summ["total_rows"],
            "completed_ok": summ["ok_count"],
            "by_status": summ["by_status"],
            "by_stage": summ["by_stage"],
            "error_count": summ["error_count"],
            "recent_errors": summ["recent_errors"],
            "skipped_resumed": self.skipped_resumed,
            "freeze_sha256": self.freeze_sha256,
            "coverage": {
                "families_total": len(self.families),
                "families_direct": fam_counts.get("direct", 0),
                "families_proxy": fam_counts.get("proxy", 0),
                "families_blocked": fam_counts.get("blocked", 0),
                "families_overlay": fam_counts.get("overlay", 0),
                "families_tested_stage_a": summ["families_stage_a"],
                "families_tested_stage_b": summ["families_stage_b"],
                "years_loaded": summ["years_loaded"],
                "tfs_loaded": summ["tfs_loaded"],
                "cap_csv_available": self.cap_available,
                "industry_csv_available": self.industry_available,
                "unique_configs_ok": summ["unique_configs_ok"],
            },
            "warnings": self.warnings[-50:],
        }
        _atomic_write_json(self.out_dir / "progress.json", progress)

        if final or write_report or force or (mono - self.last_report_ts) >= 60.0:
            self.last_report_ts = mono
            md = _render_report_md(self.db, progress, final=final)
            _atomic_write_text(self.out_dir / "report_live.md", md)
            if final:
                _atomic_write_text(self.out_dir / "report_final.md", md)


# ---------------------------------------------------------------------------
# Panel loader helper & blocked/sparse cohort recording
# ---------------------------------------------------------------------------

def _load_context(
    data_mod: Any,
    signals_mod: Any,
    data_dir: Path,
    cache_dir: Path,
    year: int,
    tf: str,
    cap_map: Mapping[Tuple[int, str], str],
    cap_available: bool,
    ind_map: Mapping[str, str],
    ind_available: bool,
    db: ResultDB,
    tracker: ProgressTracker,
    max_cache_mb: int = 512,
) -> Optional[PanelContext]:
    try:
        panel = data_mod.load_panel(data_dir, cache_dir, int(year), str(tf), cohort="all", min_etf_sessions=0)
    except Exception as exc:
        msg = f"load_panel({year}, {tf}) failed: {type(exc).__name__}: {exc}"
        tracker.add_warning(msg)
        print(f"[warn] {msg}", flush=True)
        return None
    if panel is None:
        tracker.add_warning(f"load_panel({year}, {tf}) returned None.")
        return None
    try:
        ctx = PanelContext(
            year=year,
            tf=tf,
            panel=panel,
            signals_mod=signals_mod,
            cap_map=cap_map,
            cap_available=cap_available,
            ind_map=ind_map,
            ind_available=ind_available,
            max_cache_bytes=max_cache_mb * 1024 * 1024,
        )
    except Exception as exc:
        msg = f"PanelContext({year}, {tf}) failed: {type(exc).__name__}: {exc}"
        tracker.add_warning(msg)
        print(f"[warn] {msg}\n{traceback.format_exc()}", flush=True)
        return None
    del panel
    gc.collect()
    db.upsert_panel_stats(ctx.stats_row)
    db.upsert_cohorts(ctx.cohort_rows_for_db())
    for w in ctx.warnings:
        tracker.add_warning(w)
    return ctx


def _record_non_run_row(
    db: ResultDB,
    done_ids: set,
    sim_id: str,
    row: Dict[str, Any],
) -> None:
    if sim_id in done_ids:
        return
    db.insert_evaluations([row])
    done_ids.add(sim_id)


def _record_blocked_families(
    db: ResultDB,
    done_ids: set,
    families: Mapping[str, Mapping[str, Any]],
    years: Sequence[int],
) -> None:
    rows: List[Dict[str, Any]] = []
    for slug, info in sorted(families.items()):
        fst = str(info.get("status", "unknown")).lower()
        if fst != "blocked":
            continue
        lim = str(info.get("limitations", "blocked family"))
        for yr in years:
            sid = _sha256_text(f"blocked|{slug}|{yr}")[:32]
            if sid in done_ids:
                continue
            rows.append(_base_eval_row(
                sim_id=sid, config_id="blocked", stage="A_core", wave="blocked_family",
                strategy=slug, family_status=fst, profile=0, year=yr, tf="ALL", sleeve="blocked",
                side_mode=0, category="all_ordinary_equity", cohort_group="overall",
                descriptive_only=0, cost_bps=10.0, participation=DEFAULT_PARTICIPATION,
                entry_policy=0, status="blocked", stock_count=0, params_no_univ={},
                limitations=lim,
            ))
    if rows:
        db.insert_evaluations(rows)
        for r in rows:
            done_ids.add(r["sim_id"])


def _queue_task_if_pending(
    tasks_by_cat: Dict[str, List[Dict[str, Any]]],
    done_ids: set,
    tracker: ProgressTracker,
    stage: str,
    wave: str,
    strategy: str,
    family_status: str,
    profile: int,
    ctx: PanelContext,
    sleeve: str,
    side_mode: int,
    sp: CohortSpec,
    cost_bps: float,
    participation: float,
    entry_policy: int,
    params_no_univ: Mapping[str, Any],
    extra_limitation: str = "",
) -> bool:
    cfg_id = _make_config_id(strategy, profile, sleeve, ctx.tf, side_mode, participation, params_no_univ)
    sid = _make_sim_id(
        strategy, profile, ctx.year, ctx.tf, sleeve, side_mode,
        sp.category, sp.cohort_hash, cost_bps, participation, ctx.lots_source, params_no_univ,
    )
    if sid in done_ids:
        tracker.skipped_resumed += 1
        return False
    lim = sp.limitation
    if sleeve == "intraday" and side_mode in (1, 2):
        s_lim = "cash-intraday short theoretical; cover 15:15 IST; no leverage"
        lim = f"{lim}; {s_lim}" if lim else s_lim
    if extra_limitation:
        lim = f"{lim}; {extra_limitation}" if lim else extra_limitation
    rt = _base_eval_row(
        sim_id=sid, config_id=cfg_id, stage=stage, wave=wave,
        strategy=strategy, family_status=family_status, profile=profile,
        year=ctx.year, tf=ctx.tf, sleeve=sleeve, side_mode=side_mode,
        category=sp.category, cohort_group=sp.group,
        descriptive_only=int(sp.descriptive_only), cost_bps=cost_bps,
        participation=participation, entry_policy=entry_policy,
        status="pending", stock_count=sp.stock_count,
        params_no_univ=params_no_univ, limitations=lim,
    )
    tasks_by_cat.setdefault(sp.category, []).append({
        "stock_count": sp.stock_count,
        "sleeve": sleeve,
        "side_mode": side_mode,
        "cost_bps": cost_bps,
        "participation": participation,
        "entry_policy": entry_policy,
        "params": params_no_univ,
        "row_template": rt,
    })
    return True


def _resolve_status_only(out_dir: Path) -> int:
    prog_path = out_dir / "progress.json"
    db_path = out_dir / "results.sqlite"
    if not prog_path.exists() and not db_path.exists():
        print(f"No run state found in {out_dir}")
        return 1
    if prog_path.exists():
        print(prog_path.read_text(encoding="utf-8"))
    if db_path.exists():
        db = ResultDB(db_path)
        try:
            print("SQLite summary:", json.dumps(db.status_summary(), indent=2, sort_keys=True))
        finally:
            db.close()
    return 0


def _detect_default_path(candidates: Sequence[Path], fallback: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return fallback


# ---------------------------------------------------------------------------
# Main overnight orchestration
# ---------------------------------------------------------------------------

def _run_pipeline(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg_path = out_dir / "run_config.json"
    saved_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8")) if run_cfg_path.exists() else {}
    signals_name = args.signals_module or saved_cfg.get("signals_module") or "indian_ict_wide_signals"
    timeframe_spec = args.timeframes or saved_cfg.get("timeframes") or ",".join(TIMEFRAME_ORDER)
    args.core_only = args.core_only or saved_cfg.get("core_only", False)
    args.pooled_only = args.pooled_only or saved_cfg.get("pooled_only", False)
    args.strategies = args.strategies or saved_cfg.get("strategies")
    target_mode = args.target_exit_mode or saved_cfg.get("target_exit_mode", 1)
    if saved_cfg and (signals_name != saved_cfg.get("signals_module", "indian_ict_wide_signals")
                      or target_mode != saved_cfg.get("target_exit_mode", 1)):
        raise ValueError("Use a new output directory when changing the signal module or target mode.")

    start_utc = _utc_now()
    if args.deadline:
        deadline_utc = _parse_deadline_utc(args.deadline)
    elif run_cfg_path.exists():
        dl_raw = saved_cfg.get("deadline_utc")
        if not dl_raw:
            raise ValueError(f"--deadline missing and {run_cfg_path} has no deadline_utc")
        deadline_utc = _parse_deadline_utc(dl_raw)
    else:
        raise ValueError("--deadline is required on initial run (no existing run_config.json found).")

    total_budget_sec = max(0.0, (deadline_utc - start_utc).total_seconds())
    if args.smoke:
        replay_reserve_sec = 0.0
        final_reserve_sec = 0.0
    else:
        replay_reserve_sec = min(1800.0, max(60.0, 0.10 * total_budget_sec))
        final_reserve_sec = min(300.0, max(30.0, 0.02 * total_budget_sec))

    years = tuple(int(x.strip()) for x in str(args.years).split(",") if x.strip())
    sel_years = tuple(y for y in years if y in SELECTION_YEARS)
    val_years = tuple(y for y in years if y in (VALIDATION_YEARS + EXAMINED_LATEST_YEARS))

    data_dir = Path(args.data_dir) if args.data_dir else Path("indian_data")
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache")
    books_dir = Path(args.books_dir) if args.books_dir else Path("ICT_books")
    cap_csv = Path(args.cap_csv) if args.cap_csv else (out_dir / "metadata" / "cap.csv")
    ind_csv = Path(args.industry_csv) if args.industry_csv else (out_dir / "metadata" / "industry.csv")

    workers = max(1, int(args.workers))
    profile_limit = max(1, int(args.profile_limit))
    min_cohort_stocks = max(1, int(args.min_cohort_stocks))
    max_mem_mb = max(1024.0, float(args.max_mem_gb) * 1024.0)
    deeper_rounds = args.deeper_rounds
    if deeper_rounds is not None and deeper_rounds < 0:
        raise ValueError("--deeper-rounds must be at least zero")

    # Imports stay below --status and the configuration checks.
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    signals_mod = importlib.import_module(signals_name)
    revision = getattr(signals_mod, "SIGNAL_REVISION", None)
    if revision is not None and saved_cfg and saved_cfg.get("signal_revision") != revision:
        raise ValueError("Caption rule files changed. Use a new output directory for this revision.")
    if target_mode == 2 and not hasattr(signals_mod, "strategy_plan"):
        raise ValueError("Matched target mode requires a signal module with strategy_plan.")

    # Persist run config so future resumes inherit deadline cleanly.
    if not run_cfg_path.exists() or args.deadline:
        _atomic_write_json(run_cfg_path, {
            "version": RUNNER_VERSION,
            "deadline_utc": _iso_utc(deadline_utc),
            "deadline_ist": _iso_ist(deadline_utc),
            "out_dir": str(out_dir),
            "data_dir": str(data_dir),
            "cache_dir": str(cache_dir),
            "books_dir": str(books_dir),
            "signals_module": signals_name,
            "signal_revision": revision,
            "target_exit_mode": target_mode,
            "core_only": bool(args.core_only or args.pooled_only),
            "pooled_only": bool(args.pooled_only),
            "strategies": args.strategies,
            "timeframes": timeframe_spec,
            "cap_csv": str(cap_csv),
            "industry_csv": str(ind_csv),
            "years": list(years),
            "workers": workers,
            "profile_limit": profile_limit,
            "deeper_rounds": deeper_rounds,
            "min_cohort_stocks": min_cohort_stocks,
            "max_mem_gb": float(args.max_mem_gb),
            "script_sha256": _file_sha256(Path(__file__)),
            "updated_utc": _iso_utc(start_utc),
        })

    # Import required modules dynamically so --status stays lightweight.
    import indian_ict_wide_data as data_mod
    if hasattr(signals_mod, "strategy_plan"):
        signals_mod.TARGET_EXIT_MODE = target_mode
    import indian_joint_engine as engine_mod

    db = ResultDB(out_dir / "results.sqlite")
    db.normalize_stored_weekly_sharpe()
    warnings: List[str] = []
    cap_map, cap_available, cap_w = _load_cap_csv(cap_csv)
    ind_map, ind_available, ind_w = _load_industry_csv(ind_csv)
    warnings.extend(cap_w)
    warnings.extend(ind_w)

    families: Dict[str, Mapping[str, Any]] = dict(signals_mod.FAMILIES)
    db.upsert_families(families)
    db.set_meta("version", RUNNER_VERSION)
    db.set_meta("deadline_utc", _iso_utc(deadline_utc))
    db.set_meta("data_dir", str(data_dir))
    db.set_meta("cache_dir", str(cache_dir))
    db.set_meta("cap_csv_available", cap_available)
    db.set_meta("industry_csv_available", ind_available)
    db.set_meta("script_sha256", _file_sha256(Path(__file__)))
    db.set_meta("warnings", warnings)

    # Record book catalog if available.
    try:
        cat_rows = list(signals_mod.catalog_files(books_dir))
        cat_cnt = db.replace_book_catalog(cat_rows)
        db.set_meta("book_catalog_count", cat_cnt)
    except Exception as exc:
        warnings.append(f"catalog_files({books_dir}) failed: {type(exc).__name__}: {exc}")

    tracker = ProgressTracker(
        db=db, out_dir=out_dir, start_utc=start_utc, deadline_utc=deadline_utc,
        workers=workers, cap_available=cap_available, industry_available=ind_available,
        families=families, warnings=warnings,
    )
    tracker.stage = "prepare_raw"
    tracker.write(current={"step": "prepare_raw"}, force=True)

    # Prepare local raw data cache.
    if not args.skip_prepare:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            data_mod.prepare_raw(data_dir, cache_dir)
        except Exception as exc:
            msg = f"prepare_raw({data_dir}, {cache_dir}) failed: {type(exc).__name__}: {exc}"
            tracker.status = "error"
            tracker.add_warning(msg)
            tracker.write(current={"error": msg}, force=True, write_report=True)
            db.close()
            raise RuntimeError(msg) from exc

    # Warm up Numba kernel once on main thread to avoid compilation race.
    tracker.stage = "jit_warmup"
    tracker.write(current={"step": "jit_warmup"}, force=True)
    _warmup_engine(engine_mod)

    done_ids = db.load_done_ids(retry_errors=bool(args.retry_errors))
    stats_counter = {"done": 0, "errors": 0}
    _record_blocked_families(db, done_ids, families, years)

    active_families = sorted(
        [(slug, info) for slug, info in families.items() if str(info.get("status", "")).lower() != "blocked"],
        key=lambda kv: ({"direct": 0, "proxy": 1, "overlay": 2}.get(str(kv[1].get("status", "")).lower(), 3), kv[0]),
    )
    if args.strategies:
        requested = {slug.strip() for slug in args.strategies.split(",") if slug.strip()}
        unmatched = requested - {slug for slug, _ in active_families}
        if not requested or unmatched:
            raise ValueError(f"Expected active strategy slugs. Unknown or blocked: {sorted(unmatched)}")
        active_families = [item for item in active_families if item[0] in requested]
    if args.smoke:
        # Representative compact smoke subset: up to 3 active families, 1 year, 1d + 1h.
        smoke_pick: List[Tuple[str, Mapping[str, Any]]] = []
        for want_st in ("direct", "proxy"):
            for item in active_families:
                if str(item[1].get("status", "")).lower() == want_st and item not in smoke_pick:
                    smoke_pick.append(item)
                    break
        for item in active_families:
            if len(smoke_pick) >= 3:
                break
            if item not in smoke_pick:
                smoke_pick.append(item)
        active_families = smoke_pick
        run_years = (2024,) if 2024 in years else (years[-1],)
        run_tfs = ("1d", "1h")
    else:
        run_years = years
        run_tfs = tuple(tf.strip() for tf in timeframe_spec.split(",") if tf.strip())
        if not run_tfs or any(tf not in TIMEFRAME_ORDER for tf in run_tfs):
            raise ValueError(f"Expected timeframes from {TIMEFRAME_ORDER}")

    # Track discovered distinct profile counts per (slug, tf) for Stage C/F.
    profile_counts: Dict[Tuple[str, str], int] = {}
    # Remember entry_policy per (slug, tf, profile)
    entry_policies: Dict[Tuple[str, str, int], int] = {}

    def _ckpt(desc: str) -> None:
        tracker.write(current={"task": desc, "session_done": stats_counter["done"], "session_errors": stats_counter["errors"]})

    freeze_path = out_dir / "selection_freeze.json"
    if freeze_path.exists():
        try:
            tracker.freeze_sha256 = _verify_freeze_file(freeze_path)
        except Exception as exc:
            tracker.add_warning(f"Existing selection_freeze.json invalid: {exc}")

    # Track whether any panel loaded previously (so clean resumes don't flag false error).
    panels_loaded_any = int(db.conn.execute("SELECT COUNT(*) FROM panel_stats").fetchone()[0]) > 0
    deadline_already_expired = total_budget_sec <= 0.0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # ===================================================================
        # STAGE A: Core matrix (all_ordinary_equity, profile=0, paired 5/10)
        # ===================================================================
        tracker.stage = "A_core"
        tracker.write(current={"stage": "A_core"}, force=True)
        stopped = False

        for tf in run_tfs:
            if stopped:
                break
            for yr in run_years:
                if STOP_EVENT.is_set() or (not args.smoke and (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec):
                    stopped = True
                    break

                # Quick pre-check: any pending Stage A task for (yr, tf)?
                any_pending_a = False
                for slug, info in active_families:
                    sm_list = _supported_sleeve_modes(info, tf)
                    if not sm_list:
                        continue
                    # We cannot compute exact sim_id before knowing entry_policy/cohort_hash,
                    # so check DB count if resuming a finished Stage A (yr, tf).
                    existing_a = db.conn.execute(
                        "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND profile=0",
                        (slug, yr, tf),
                    ).fetchone()[0]
                    if existing_a < len(sm_list) * len(CORE_PAIRED_COSTS_BPS):
                        any_pending_a = True
                        break
                if not any_pending_a and not args.retry_errors:
                    continue

                ctx = _load_context(
                    data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                    cap_map, cap_available, ind_map, ind_available, db, tracker,
                )
                if ctx is None:
                    continue
                panels_loaded_any = True

                sp_ord = ctx.cohorts["all_ordinary_equity"]
                for slug, info in active_families:
                    if STOP_EVENT.is_set() or (not args.smoke and (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec):
                        stopped = True
                        break
                    fst = str(info.get("status", "unknown")).lower()
                    sm_list = _supported_sleeve_modes(info, tf)
                    if not sm_list:
                        continue
                    if not args.retry_errors:
                        existing_a = db.conn.execute(
                            "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND profile=0",
                            (slug, yr, tf),
                        ).fetchone()[0]
                        if existing_a >= len(sm_list) * len(CORE_PAIRED_COSTS_BPS):
                            continue

                    if sp_ord.stock_count == 0:
                        for sleeve, _intr, sm in sm_list:
                            for bps in CORE_PAIRED_COSTS_BPS:
                                sid = _sha256_text(f"zero|A|{slug}|{yr}|{tf}|{sleeve}|{sm}|{bps}")[:32]
                                _record_non_run_row(db, done_ids, sid, _base_eval_row(
                                    sid, "zero_stocks", "A_core", "core", slug, fst, 0, yr, tf,
                                    sleeve, sm, sp_ord.category, sp_ord.group, 0, bps,
                                    DEFAULT_PARTICIPATION, 0, "zero_stocks", 0, {}, sp_ord.limitation,
                                ))
                        continue

                    try:
                        psig = ctx.build_signal(signals_mod, slug, 0)
                        entry_policies[(slug, tf, 0)] = psig.entry_policy
                    except Exception as exc:
                        err_status = "overlay_only" if fst == "overlay" else "error"
                        err_msg = f"{type(exc).__name__}: {exc}"
                        for sleeve, _intr, sm in sm_list:
                            for bps in CORE_PAIRED_COSTS_BPS:
                                sid = _sha256_text(f"err|A|{slug}|{yr}|{tf}|{sleeve}|{sm}|{bps}")[:32]
                                _record_non_run_row(db, done_ids, sid, _base_eval_row(
                                    sid, err_status, "A_core", "core", slug, fst, 0, yr, tf,
                                    sleeve, sm, sp_ord.category, sp_ord.group, 0, bps,
                                    DEFAULT_PARTICIPATION, 0, err_status, sp_ord.stock_count, {},
                                    sp_ord.limitation, err_msg,
                                ))
                        if err_status == "error":
                            stats_counter["errors"] += 1
                        continue

                    if fst == "overlay" and (psig.long_cnt + psig.short_cnt) == 0:
                        for sleeve, _intr, sm in sm_list:
                            for bps in CORE_PAIRED_COSTS_BPS:
                                sid = _sha256_text(f"ovl|A|{slug}|{yr}|{tf}|{sleeve}|{sm}|{bps}")[:32]
                                _record_non_run_row(db, done_ids, sid, _base_eval_row(
                                    sid, "overlay_only", "A_core", "core", slug, fst, 0, yr, tf,
                                    sleeve, sm, sp_ord.category, sp_ord.group, 0, bps,
                                    DEFAULT_PARTICIPATION, psig.entry_policy, "overlay_only", sp_ord.stock_count,
                                    {}, "overlay family emits no standalone signal",
                                ))
                        del psig
                        continue

                    tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                    for sleeve, _intr, sm in sm_list:
                        p_core = _core_params_for(sleeve, tf, sm, psig.entry_policy)
                        for bps in CORE_PAIRED_COSTS_BPS:
                            _queue_task_if_pending(
                                tasks_by_cat, done_ids, tracker, "A_core", "core",
                                slug, fst, 0, ctx, sleeve, sm, sp_ord, bps,
                                DEFAULT_PARTICIPATION, psig.entry_policy, p_core,
                            )

                    if tasks_by_cat:
                        stopped = _execute_tasks_for_signal(
                            executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                            max_mem_mb, stats_counter, _ckpt, deadline_utc, final_reserve_sec,
                        )
                    del psig

                ctx.clear_cohort_cache()
                del ctx
                gc.collect()

        tracker.write(current={"stage": "A_core_finished"}, force=True, write_report=True)

        # ===================================================================
        # STAGE B: Core across all categories (profile=0, paired 5/10)
        # ===================================================================
        if not stopped and not args.pooled_only:
            tracker.stage = "B_categories"
            tracker.write(current={"stage": "B_categories"}, force=True)

        for tf in (() if args.pooled_only else run_tfs):
            if stopped:
                break
            for yr in run_years:
                if STOP_EVENT.is_set() or (not args.smoke and (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec):
                    stopped = True
                    break

                ctx = _load_context(
                    data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                    cap_map, cap_available, ind_map, ind_available, db, tracker,
                )
                if ctx is None:
                    continue
                panels_loaded_any = True

                # Category ordering: major cohorts first, industries last.
                if args.smoke:
                    smoke_cats = ["liq_50cr_plus", "liq_5_50cr", "hist_seasoned", "sec_fund_etf"]
                    for opt in ("cap_large", "cap_unmapped", "ind_unknown"):
                        if opt in ctx.cohorts:
                            smoke_cats.append(opt)
                    cat_list = [ctx.cohorts[c] for c in smoke_cats if c in ctx.cohorts]
                else:
                    cat_list = [sp for name, sp in ctx.cohorts.items() if name != "all_ordinary_equity"]

                for slug, info in active_families:
                    if STOP_EVENT.is_set() or (not args.smoke and (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec):
                        stopped = True
                        break
                    fst = str(info.get("status", "unknown")).lower()
                    sm_list = _supported_sleeve_modes(info, tf)
                    if not sm_list:
                        continue

                    if not args.retry_errors:
                        exp_cnt = len(sm_list) * len(cat_list) * len(CORE_PAIRED_COSTS_BPS)
                        done_cnt = db.conn.execute(
                            "SELECT COUNT(*) FROM evaluations WHERE stage='B_categories' AND strategy=? AND year=? AND tf=? AND profile=0",
                            (slug, yr, tf),
                        ).fetchone()[0]
                        if done_cnt >= exp_cnt:
                            continue

                    # Skip standalone runs for overlays with zero standalone signals in Stage A.
                    if fst == "overlay":
                        ovl_ok = db.conn.execute(
                            "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND status='ok'",
                            (slug, yr, tf),
                        ).fetchone()[0]
                        if ovl_ok == 0:
                            continue

                    try:
                        psig = ctx.build_signal(signals_mod, slug, 0)
                        entry_policies[(slug, tf, 0)] = psig.entry_policy
                    except Exception as exc:
                        tracker.add_warning(f"Stage B signal failed {slug} {yr}/{tf}: {exc}")
                        continue

                    tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                    meta_rows: List[Dict[str, Any]] = []
                    for sp in cat_list:
                        min_req = 1 if sp.group in ("fund_etf", "security_flag") else min_cohort_stocks
                        # AMFI cap missing metadata reporting.
                        if sp.group == "amfi_cap" and sp.category != "cap_unmapped" and not cap_available:
                            for sleeve, _intr, sm in sm_list:
                                for bps in CORE_PAIRED_COSTS_BPS:
                                    sid = _sha256_text(f"miss_cap|B|{slug}|{yr}|{tf}|{sleeve}|{sm}|{sp.category}|{bps}")[:32]
                                    if sid not in done_ids:
                                        meta_rows.append(_base_eval_row(
                                            sid, "blocked_missing_metadata", "B_categories", "missing_cap_csv",
                                            slug, fst, 0, yr, tf, sleeve, sm, sp.category, sp.group,
                                            int(sp.descriptive_only), bps, DEFAULT_PARTICIPATION, psig.entry_policy,
                                            "blocked_missing_metadata", 0, {},
                                            "metadata/cap.csv unavailable or missing year mapping",
                                        ))
                            continue
                        extra_lim = "cap.csv unavailable; cap_unmapped equals all_ordinary_equity" if (sp.category == "cap_unmapped" and not cap_available) else ""
                        if sp.group == "industry_asof" and sp.category != "ind_unknown" and not ind_available:
                            continue
                        if sp.stock_count == 0:
                            for sleeve, _intr, sm in sm_list:
                                for bps in CORE_PAIRED_COSTS_BPS:
                                    sid = _sha256_text(f"zero|B|{slug}|{yr}|{tf}|{sleeve}|{sm}|{sp.category}|{bps}")[:32]
                                    if sid not in done_ids:
                                        meta_rows.append(_base_eval_row(
                                            sid, "zero_stocks", "B_categories", "zero_stocks",
                                            slug, fst, 0, yr, tf, sleeve, sm, sp.category, sp.group,
                                            int(sp.descriptive_only), bps, DEFAULT_PARTICIPATION, psig.entry_policy,
                                            "zero_stocks", 0, {}, sp.limitation,
                                        ))
                            continue
                        if sp.stock_count < min_req:
                            for sleeve, _intr, sm in sm_list:
                                for bps in CORE_PAIRED_COSTS_BPS:
                                    sid = _sha256_text(f"sparse|B|{slug}|{yr}|{tf}|{sleeve}|{sm}|{sp.category}|{bps}")[:32]
                                    if sid not in done_ids:
                                        meta_rows.append(_base_eval_row(
                                            sid, "sparse_skipped", "B_categories", "sparse_stocks",
                                            slug, fst, 0, yr, tf, sleeve, sm, sp.category, sp.group,
                                            int(sp.descriptive_only), bps, DEFAULT_PARTICIPATION, psig.entry_policy,
                                            "sparse_skipped", sp.stock_count, {},
                                            f"{sp.limitation}; <{min_req} stocks, skipped for statistical reliability",
                                        ))
                            continue

                        for sleeve, _intr, sm in sm_list:
                            p_core = _core_params_for(sleeve, tf, sm, psig.entry_policy)
                            for bps in CORE_PAIRED_COSTS_BPS:
                                _queue_task_if_pending(
                                    tasks_by_cat, done_ids, tracker, "B_categories", sp.group,
                                    slug, fst, 0, ctx, sleeve, sm, sp, bps,
                                    DEFAULT_PARTICIPATION, psig.entry_policy, p_core, extra_lim,
                                )

                    if meta_rows:
                        db.insert_evaluations(meta_rows)
                        for mr in meta_rows:
                            done_ids.add(mr["sim_id"])
                            stats_counter["done"] += 1

                    if tasks_by_cat:
                        stopped = _execute_tasks_for_signal(
                            executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                            max_mem_mb, stats_counter, _ckpt, deadline_utc, final_reserve_sec,
                        )
                    del psig

                ctx.clear_cohort_cache()
                del ctx
                gc.collect()

        tracker.write(current={"stage": "B_categories_finished"}, force=True, write_report=True)

        if args.smoke or args.core_only or args.pooled_only:
            if not panels_loaded_any and not db.conn.execute("SELECT 1 FROM evaluations WHERE stage='A_core' LIMIT 1").fetchone():
                tracker.status = "error"
                tracker.write(current={"error": "No panels could be loaded during core run"}, force=True, write_report=True, final=True)
                _write_tables(db, out_dir)
                db.close()
                return 1
            tracker.status = "deadline_reached" if stopped else ("smoke_completed" if args.smoke else "core_completed")
            tracker.stage = "done"
            _write_tables(db, out_dir)
            tracker.write(current={"done": True}, force=True, write_report=True, final=True)
            db.close()
            return 0

        # ===================================================================
        # STAGE C: Nearby profiles + stop/target/holding/sizing/regime
        #          STRICTLY on SELECTION years (2023/2024), all_ordinary_equity
        # ===================================================================
        cd_stopped = stopped
        if not cd_stopped and sel_years:
            tracker.stage = "C_variants"
            tracker.write(current={"stage": "C_variants"}, force=True)

            # Wave C1 first (nearby profiles across ALL families/tfs before Wave C2-C5 sweeps).
            for wave_mode in ("C1_profiles", "C2_C5_params"):
                if cd_stopped:
                    break
                for tf in run_tfs:
                    if cd_stopped:
                        break
                    for yr in sel_years:
                        if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= replay_reserve_sec:
                            cd_stopped = True
                            break

                        ctx = _load_context(
                            data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                            cap_map, cap_available, ind_map, ind_available, db, tracker,
                        )
                        if ctx is None:
                            continue
                        sp_ord = ctx.cohorts["all_ordinary_equity"]
                        if sp_ord.stock_count == 0:
                            del ctx
                            continue

                        for slug, info in active_families:
                            if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= replay_reserve_sec:
                                cd_stopped = True
                                break
                            fst = str(info.get("status", "unknown")).lower()
                            sm_list = _supported_sleeve_modes(info, tf)
                            if not sm_list:
                                continue
                            if fst == "overlay":
                                ovl_ok = db.conn.execute(
                                    "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND status='ok'",
                                    (slug, yr, tf),
                                ).fetchone()[0]
                                if ovl_ok == 0:
                                    continue

                            if wave_mode == "C1_profiles":
                                seen_fps: set = set()
                                distinct_cnt = 0
                                for prof in range(profile_limit):
                                    if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= replay_reserve_sec:
                                        cd_stopped = True
                                        break
                                    try:
                                        psig = ctx.build_signal(signals_mod, slug, prof)
                                    except (IndexError, ValueError, KeyError):
                                        break
                                    except Exception as exc:
                                        tracker.add_warning(f"Stage C1 {slug} p{prof} {yr}/{tf}: {exc}")
                                        break
                                    if psig.fingerprint in seen_fps:
                                        del psig
                                        # Clamped or duplicate profile; stop probing higher profiles.
                                        break
                                    seen_fps.add(psig.fingerprint)
                                    entry_policies[(slug, tf, prof)] = psig.entry_policy
                                    distinct_cnt += 1
                                    if prof == 0:
                                        del psig
                                        continue
                                    tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                                    for sleeve, _intr, sm in sm_list:
                                        p_core = _core_params_for(sleeve, tf, sm, psig.entry_policy)
                                        for bps in CORE_PAIRED_COSTS_BPS:
                                            _queue_task_if_pending(
                                                tasks_by_cat, done_ids, tracker, "C_variants", "C1_profile",
                                                slug, fst, prof, ctx, sleeve, sm, sp_ord, bps,
                                                DEFAULT_PARTICIPATION, psig.entry_policy, p_core,
                                            )
                                    if tasks_by_cat:
                                        cd_stopped = _execute_tasks_for_signal(
                                            executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                            max_mem_mb, stats_counter, _ckpt, deadline_utc, replay_reserve_sec,
                                        )
                                    del psig
                                profile_counts[(slug, tf)] = max(profile_counts.get((slug, tf), 1), distinct_cnt)
                            else:
                                # Wave C2-C5 on profile=0 across all families first.
                                try:
                                    psig = ctx.build_signal(signals_mod, slug, 0)
                                except Exception:
                                    continue
                                tasks_by_cat = {}
                                for sleeve, _intr, sm in sm_list:
                                    for wave_lbl, p_var in _stage_c_variant_defs(sleeve, tf, sm, psig.entry_policy):
                                        _queue_task_if_pending(
                                            tasks_by_cat, done_ids, tracker, "C_variants", wave_lbl,
                                            slug, fst, 0, ctx, sleeve, sm, sp_ord, 10.0,
                                            DEFAULT_PARTICIPATION, psig.entry_policy, p_var,
                                        )
                                if tasks_by_cat:
                                    cd_stopped = _execute_tasks_for_signal(
                                        executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                        max_mem_mb, stats_counter, _ckpt, deadline_utc, replay_reserve_sec,
                                    )
                                del psig

                        ctx.clear_cohort_cache()
                        del ctx
                        gc.collect()

            tracker.write(current={"stage": "C_variants_finished"}, force=True, write_report=True)

        # ===================================================================
        # STAGE D: Cost & participation sensitivity (2023/2024 only)
        # ===================================================================
        if not cd_stopped and sel_years:
            tracker.stage = "D_sensitivity"
            tracker.write(current={"stage": "D_sensitivity"}, force=True)

            # Apply the same cost curve to every core variant across all years.
            # Vary participation on the historical discovery folds only.
            sens_cats = ("all_ordinary_equity", "liq_50cr_plus", "liq_5_50cr", "liq_0p5_5cr", "hist_seasoned")
            for tf in run_tfs:
                if cd_stopped:
                    break
                for yr in run_years:
                    if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= replay_reserve_sec:
                        cd_stopped = True
                        break
                    ctx = _load_context(
                        data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                        cap_map, cap_available, ind_map, ind_available, db, tracker,
                    )
                    if ctx is None:
                        continue
                    for slug, info in active_families:
                        if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= replay_reserve_sec:
                            cd_stopped = True
                            break
                        fst = str(info.get("status", "unknown")).lower()
                        sm_list = _supported_sleeve_modes(info, tf)
                        if not sm_list:
                            continue
                        if fst == "overlay":
                            ovl_ok = db.conn.execute(
                                "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND status='ok'",
                                (slug, yr, tf),
                            ).fetchone()[0]
                            if ovl_ok == 0:
                                continue
                        try:
                            psig = ctx.build_signal(signals_mod, slug, 0)
                        except Exception:
                            continue

                        tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                        for sleeve, _intr, sm in sm_list:
                            p_core = _core_params_for(sleeve, tf, sm, psig.entry_policy)
                            # Zero bps removes modeled slippage while retaining modeled Indian charges.
                            sp_ord = ctx.cohorts["all_ordinary_equity"]
                            if sp_ord.stock_count >= min_cohort_stocks:
                                for bps in SENSITIVITY_COSTS_BPS:
                                    lbl = "zero modeled slippage; transaction charges retained" if bps == 0.0 else ""
                                    _queue_task_if_pending(
                                        tasks_by_cat, done_ids, tracker, "D_sensitivity", "D_cost_curve",
                                        slug, fst, 0, ctx, sleeve, sm, sp_ord, bps,
                                        DEFAULT_PARTICIPATION, psig.entry_policy, p_core, lbl,
                                    )
                            # Participation cap sweep across liquidity-sensitive cohorts
                            for cname in (sens_cats if yr in sel_years else ()):
                                if cname not in ctx.cohorts:
                                    continue
                                sp_c = ctx.cohorts[cname]
                                if sp_c.stock_count < min_cohort_stocks:
                                    continue
                                for part in SENSITIVITY_PARTICIPATIONS:
                                    lbl = "sensitivity_uncapped_volume" if part == 0.0 else ""
                                    _queue_task_if_pending(
                                        tasks_by_cat, done_ids, tracker, "D_sensitivity", "D_participation",
                                        slug, fst, 0, ctx, sleeve, sm, sp_c, 10.0,
                                        part, psig.entry_policy, p_core, lbl,
                                    )

                        if tasks_by_cat:
                            cd_stopped = _execute_tasks_for_signal(
                                executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                max_mem_mb, stats_counter, _ckpt, deadline_utc, replay_reserve_sec,
                            )
                        del psig

                    ctx.clear_cohort_cache()
                    del ctx
                    gc.collect()

            tracker.write(current={"stage": "D_sensitivity_finished"}, force=True, write_report=True)

        # ===================================================================
        # STAGE E: Checksummed Freeze + Replay on 2025/2026 (NO selection!)
        # ===================================================================
        e_stopped = STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec
        if not e_stopped and sel_years:
            tracker.stage = "E_freeze_and_replay"
            tracker.write(current={"stage": "E_freeze_building"}, force=True)
            freeze_obj, f_warns = _build_or_load_selection_freeze(db, freeze_path, "freeze_v1", top_k=3)
            for w in f_warns:
                tracker.add_warning(w)
            if freeze_obj:
                verified_sha = _verify_freeze_file(freeze_path)
                tracker.freeze_sha256 = verified_sha
                db.set_meta("selection_freeze_sha256", verified_sha)
                entries = list(freeze_obj.get("entries", []))

                # Group frozen entries by (tf, strategy, profile) for single-pass signal reuse.
                by_tf_sp: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
                for e in entries:
                    key = (str(e["tf"]), str(e["strategy"]), int(e["profile"]))
                    by_tf_sp.setdefault(key, []).append(e)

                for tf in run_tfs:
                    if e_stopped:
                        break
                    tf_keys = [k for k in sorted(by_tf_sp.keys()) if k[0] == tf]
                    if not tf_keys:
                        continue
                    for yr in val_years:
                        if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                            e_stopped = True
                            break
                        ctx = _load_context(
                            data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                            cap_map, cap_available, ind_map, ind_available, db, tracker,
                        )
                        if ctx is None:
                            continue
                        sp_ord = ctx.cohorts["all_ordinary_equity"]
                        if sp_ord.stock_count == 0:
                            del ctx
                            continue

                        for _tf, slug, prof in tf_keys:
                            if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                                e_stopped = True
                                break
                            fst = str(families.get(slug, {}).get("status", "unknown")).lower()
                            try:
                                psig = ctx.build_signal(signals_mod, slug, prof)
                            except Exception as exc:
                                tracker.add_warning(f"Stage E frozen replay signal error {slug} p{prof} {yr}/{tf}: {exc}")
                                continue
                            tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                            for ent in by_tf_sp[(_tf, slug, prof)]:
                                sleeve = str(ent["sleeve"])
                                sm = int(ent["side_mode"])
                                part = float(ent["participation"])
                                ep = int(psig.entry_policy)
                                if ep != int(ent["entry_policy"]):
                                    tracker.add_warning(
                                        f"Stage E entry_policy drift {slug} p{prof} {yr}/{tf}: frozen={ent['entry_policy']} vs runtime={ep}"
                                    )
                                p_ent = dict(ent["params"])
                                if ep == 3:
                                    p_ent["entry_expiry"] = 1
                                stress_bps = (5.0, 10.0, 15.0, 20.0) if int(ent["rank"]) == 1 else (5.0, 10.0)
                                for bps in stress_bps:
                                    _queue_task_if_pending(
                                        tasks_by_cat, done_ids, tracker, "E_frozen_replay",
                                        f"freeze_v1_rank{ent['rank']}", slug, fst, prof, ctx,
                                        sleeve, sm, sp_ord, bps, part, ep, p_ent,
                                        f"freeze_sha256={verified_sha[:12]}",
                                    )
                            if tasks_by_cat:
                                e_stopped = _execute_tasks_for_signal(
                                    executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                    max_mem_mb, stats_counter, _ckpt, deadline_utc, final_reserve_sec,
                                )
                            del psig

                        ctx.clear_cohort_cache()
                        del ctx
                        gc.collect()

            _write_tables(db, out_dir)
            tracker.write(current={"stage": "E_frozen_replay_finished"}, force=True, write_report=True)

        # ===================================================================
        # STAGE F: Deterministic deeper selection-only waves filling budget
        #          (no busy spin; stops cleanly if discrete space exhausted
        #          or deadline buffer reached)
        # ===================================================================
        f_stopped = STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec
        if not f_stopped and sel_years and deeper_rounds != 0:
            tracker.stage = "F_deeper_selection"
            tracker.write(current={"stage": "F_deeper_selection"}, force=True)
            # Hydrate discovered distinct profile counts from DB on resume.
            for r_slug, r_tf, r_pcnt in db.conn.execute(
                "SELECT strategy, tf, COUNT(DISTINCT profile) FROM evaluations "
                "WHERE stage IN ('A_core','C_variants') AND status IN ('ok','sparse_zero_signals') "
                "GROUP BY strategy, tf"
            ).fetchall():
                key = (str(r_slug), str(r_tf))
                profile_counts[key] = max(profile_counts.get(key, 1), int(r_pcnt or 1))
            last_round = db.conn.execute(
                "SELECT MAX(CAST(SUBSTR(wave, 9) AS INTEGER)) FROM evaluations "
                "WHERE stage='F_deeper_selection' AND wave LIKE 'F_round_%'"
            ).fetchone()[0]
            round_idx = int(last_round) + 1 if last_round is not None else 0
            stop_round = round_idx + deeper_rounds if deeper_rounds is not None else None
            consecutive_empty_rounds = 0
            samples_per_family_tf_round = 8
            paired_categories = {}
            placeholders = ",".join("?" for _ in sel_years)
            for tf in run_tfs:
                paired_categories[tf] = [r[0] for r in db.conn.execute(
                    f"""SELECT category FROM cohorts WHERE tf=? AND year IN ({placeholders})
                    AND descriptive_only=0 AND stock_count>=?
                    GROUP BY category HAVING COUNT(DISTINCT year)=? ORDER BY category""",
                    (tf, *sel_years, min_cohort_stocks, len(sel_years)),
                )]

            while not f_stopped and (stop_round is None or round_idx < stop_round):
                if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                    f_stopped = True
                    break
                new_in_round = 0
                for tf in run_tfs:
                    if f_stopped:
                        break
                    for yr in sel_years:
                        if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                            f_stopped = True
                            break
                        ctx = _load_context(
                            data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                            cap_map, cap_available, ind_map, ind_available, db, tracker,
                        )
                        if ctx is None:
                            continue

                        eligible_cats = paired_categories[tf]
                        if not eligible_cats:
                            del ctx
                            continue

                        for slug, info in active_families:
                            if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                                f_stopped = True
                                break
                            fst = str(info.get("status", "unknown")).lower()
                            sm_list = _supported_sleeve_modes(info, tf)
                            if not sm_list:
                                continue
                            if fst == "overlay":
                                ovl_ok = db.conn.execute(
                                    "SELECT COUNT(*) FROM evaluations WHERE stage='A_core' AND strategy=? AND year=? AND tf=? AND status='ok'",
                                    (slug, yr, tf),
                                ).fetchone()[0]
                                if ovl_ok == 0:
                                    continue

                            p_cnt = profile_counts.get((slug, tf), 1)
                            # Group samples by profile so each profile signal is built once.
                            by_prof: Dict[int, List[Tuple[str, int, str, float, Dict[str, Any]]]] = {}
                            for s_i in range(samples_per_family_tf_round):
                                sleeve, _intr, sm = sm_list[(round_idx + s_i) % len(sm_list)]
                                prof_pick = (round_idx + s_i) % max(1, p_cnt)
                                ep_guess = entry_policies.get((slug, tf, prof_pick), 0)
                                prof, cat, part, p_var = _sample_stage_f_variant(
                                    round_idx, s_i, slug, tf, sleeve, sm, ep_guess, p_cnt, eligible_cats
                                )
                                by_prof.setdefault(prof, []).append((sleeve, sm, cat, part, p_var))

                            for prof, s_items in by_prof.items():
                                if STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
                                    f_stopped = True
                                    break
                                try:
                                    psig = ctx.build_signal(signals_mod, slug, prof)
                                except Exception:
                                    continue
                                tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                                for sleeve, sm, cat, part, p_var in s_items:
                                    if cat not in ctx.cohorts:
                                        continue
                                    p_adj = dict(p_var)
                                    if psig.entry_policy == 3:
                                        p_adj["entry_expiry"] = 1
                                    added = _queue_task_if_pending(
                                        tasks_by_cat, done_ids, tracker, "F_deeper_selection",
                                        f"F_round_{round_idx}", slug, fst, prof, ctx, sleeve, sm,
                                        ctx.cohorts[cat], 10.0, part, psig.entry_policy, p_adj,
                                        "deeper selection-only wave (do not treat as holdout)",
                                    )
                                    if added:
                                        new_in_round += 1
                                if tasks_by_cat:
                                    f_stopped = _execute_tasks_for_signal(
                                        executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                        max_mem_mb, stats_counter, _ckpt, deadline_utc, final_reserve_sec,
                                    )
                                del psig

                        ctx.clear_cohort_cache()
                        del ctx
                        gc.collect()

                tracker.write(current={"stage": "F_deeper_selection", "round": round_idx, "new_in_round": new_in_round}, force=True, write_report=True)
                if new_in_round == 0:
                    consecutive_empty_rounds += 1
                    if consecutive_empty_rounds >= 3:
                        tracker.add_warning("Stage F stopped cleanly after 3 consecutive rounds with 0 new unique sim_id hashes.")
                        break
                else:
                    consecutive_empty_rounds = 0
                round_idx += 1

    # Final export & report.
    if not panels_loaded_any and not deadline_already_expired:
        tracker.status = "error"
        exit_code = 1
    elif STOP_EVENT.is_set() or (deadline_utc - _utc_now()).total_seconds() <= final_reserve_sec:
        tracker.status = "deadline_reached"
        exit_code = 0
    else:
        tracker.status = "completed"
        exit_code = 0

    tracker.stage = "finalized"
    _write_tables(db, out_dir)
    tracker.write(current={"done": True}, force=True, write_report=True, final=True)
    db.close()
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Overnight resumable wide Indian ICT/SMC strategy research runner.")
    p.add_argument("--deadline", type=str, default=None, help="UTC ISO deadline (e.g. 2026-12-19T04:22:11Z). Required on fresh run.")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory for SQLite WAL DB, progress.json, freeze, and reports.")
    p.add_argument("--workers", type=int, default=4, help="Thread worker count sharing GIL-free Numba simulate kernel (default 4).")
    p.add_argument("--profile-limit", type=int, default=8, help="Maximum strategy profiles (0..N-1) probed per family.")
    p.add_argument("--deeper-rounds", type=int, help="Number of additional matched search rounds. Zero stops after the frozen replay.")
    p.add_argument("--smoke", action="store_true", help="Fast core smoke test on a few families and categories.")
    p.add_argument("--core-only", action="store_true", help="Finish after fixed-parameter pooled and category backtests.")
    p.add_argument("--pooled-only", action="store_true", help="Finish after fixed-parameter all-ordinary-equity backtests.")
    p.add_argument("--strategies", help="Optional comma-separated subset of active strategy slugs.")
    p.add_argument("--target-exit-mode", type=int, choices=(1, 2), help="Structural target (1) or identical target eligibility with fixed 2R (2).")
    p.add_argument("--status", action="store_true", help="Show current progress.json and SQLite summary and exit.")
    p.add_argument("--data-dir", type=str, default=None, help="Local raw data directory passed to prepare_raw/load_panel.")
    p.add_argument("--cache-dir", type=str, default=None, help="Cache directory for prepared panels (default: <out>/cache).")
    p.add_argument("--books-dir", type=str, default=None, help="Directory passed to indian_ict_wide_signals.catalog_files.")
    p.add_argument("--signals-module", help="Local strategy catalog module implementing the signal API.")
    p.add_argument("--timeframes", help="Timeframes to run outside smoke mode.")
    p.add_argument("--cap-csv", type=str, default=None, help="Optional AMFI cap CSV (year,isin,amfi_category).")
    p.add_argument("--industry-csv", type=str, default=None, help="Optional current Nifty500 industry CSV (isin,industry).")
    p.add_argument("--years", type=str, default="2023,2024,2025,2026", help="Comma-separated fold years.")
    p.add_argument("--min-cohort-stocks", type=int, default=5, help="Minimum stocks to simulate ordinary category cohorts.")
    p.add_argument("--max-mem-gb", type=float, default=5.2, help="Soft RSS memory ceiling (GB) before evicting cohort caches.")
    p.add_argument("--retry-errors", action="store_true", help="Retry previously recorded status='error' evaluations on resume.")
    p.add_argument("--skip-prepare", action="store_true", help="Skip calling prepare_raw on resume.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out)
    if args.status:
        return _resolve_status_only(out_dir)

    _install_signal_handlers()
    try:
        return _run_pipeline(args)
    except KeyboardInterrupt:
        print("\nInterrupted cleanly.", flush=True)
        return 130
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[fatal] {err_msg}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        try:
            _atomic_write_json(out_dir / "last_fatal.json", {
                "time_utc": _iso_utc(_utc_now()),
                "error": err_msg,
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
