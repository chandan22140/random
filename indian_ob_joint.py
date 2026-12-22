#!/usr/bin/env python3
"""CLI orchestrator for joint discovery, factorial analysis, freezing, validation, and replay.

Imports the simulation engine and market data loader externally:
  - indian_joint_engine: PARAM_NAMES (31-tuple), simulate(*market_arrays, p, intraday, bps)
  - indian_joint_data: prepare(data_dir, cache_dir, years, universe_size),
                       load_market(cache_dir, year, tf),
                       SWINGS=(2, 3, 5, 8, 12), ATR_PERIODS=(7, 14, 21, 28)

Stages:
  prepare   - Prepare cache (defaults to discovery years 2023/2024 only; validate=2025, replay=2026 gated).
  pilot     - Isolated pilot discovery & factorial run in <out>/pilot/pilot.db.
  discover  - Main resumable discovery (2023/2024 at 5 bps): broad sampling + 2x2 factorials + baselines.
  freeze    - Score discovery results and atomically freeze diverse finalists + baselines with SHA-256 signature.
  validate  - Evaluate frozen list on 2025 at 5 and 10 bps (resumable).
  replay    - Optional 2026 historical replay strictly for the frozen list after 2025 validation completes.
  report    - Recompute derived tables and atomically export CSV/JSON reports.
  status    - Print DB, cache, freeze, validation, replay, and artifact status.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sqlite3
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from indian_joint_data import ATR_PERIODS, SWINGS, load_market, prepare
from indian_joint_engine import PARAM_NAMES, simulate


# ---------------------------------------------------------------------------
# Engine contract, modes, and parameter domains
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
FROZEN_SCHEMA_VERSION = 1

EXPECTED_PARAM_NAMES: Tuple[str, ...] = (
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

EXPECTED_SWINGS: Tuple[int, ...] = (2, 3, 5, 8, 12)
EXPECTED_ATR_PERIODS: Tuple[int, ...] = (7, 14, 21, 28)

INT_PARAMS: frozenset[str] = frozenset(
    {
        "side_mode",
        "swing_idx",
        "atr_idx",
        "entry_expiry",
        "timeout",
        "be_mode",
        "be_candle",
        "trail_mode",
        "sma",
        "polarity",
        "mkt_trend",
        "slots",
        "max_new_day",
        "universe",
    }
)

FLOAT_PARAMS: frozenset[str] = frozenset(
    {
        "atr_buffer",
        "stop_buffer_pct",
        "min_stop",
        "max_stop",
        "tp1",
        "tp2",
        "be_speed",
        "be_volume",
        "be_offset",
        "partial",
        "trail_atr",
        "room",
        "max_mkt_dd",
        "min_breadth",
        "max_breadth",
        "max_weight",
        "risk",
    }
)

METRIC_NAMES: Tuple[str, ...] = (
    "net_pct",
    "maxdd_pct",
    "trades",
    "win_pct",
    "profit_factor",
    "fees",
    "long_n",
    "short_n",
    "sharpe",
)

MODES: Tuple[str, ...] = (
    "1h_intraday",
    "2h_intraday",
    "1h_delivery",
    "2h_delivery",
    "3h_delivery",
    "1d_delivery",
)

MODE_SPECS: Dict[str, Dict[str, Any]] = {
    "1h_intraday": {"tf": "1h", "intraday": True, "sleeve": "intraday"},
    "2h_intraday": {"tf": "2h", "intraday": True, "sleeve": "intraday"},
    "1h_delivery": {"tf": "1h", "intraday": False, "sleeve": "delivery"},
    "2h_delivery": {"tf": "2h", "intraday": False, "sleeve": "delivery"},
    "3h_delivery": {"tf": "3h", "intraday": False, "sleeve": "delivery"},
    "1d_delivery": {"tf": "1d", "intraday": False, "sleeve": "delivery"},
}

INTRADAY_MODES: Tuple[str, ...] = ("1h_intraday", "2h_intraday")
DELIVERY_MODES: Tuple[str, ...] = ("1h_delivery", "2h_delivery", "3h_delivery", "1d_delivery")

DISCOVERY_YEARS_ALLOWED: Tuple[int, ...] = (2023, 2024)
DISCOVERY_BPS_FIXED: float = 5.0
VALIDATION_YEAR: int = 2025
REPLAY_YEAR: int = 2026
MAX_UNIVERSE_DEFAULT: int = 160

# Required grids
TP1_GRID: Tuple[float, ...] = (0.75, 1.0, 1.5, 2.0)
TP2_GRID: Tuple[float, ...] = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
PARTIAL_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
PARTIAL_NONFULL_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)

SLOTS_GRID: Tuple[int, ...] = (2, 3, 5, 8, 12)
MAX_WEIGHT_GRID: Tuple[float, ...] = (0.1, 0.2, 0.35, 0.5)
RISK_GRID: Tuple[float, ...] = (0.003, 0.0075, 0.015, 0.025)
MAX_NEW_DAY_GRID: Tuple[int, ...] = (1, 2, 5, 99)
UNIVERSE_GRID: Tuple[int, ...] = (40, 80, 120, 160)

# Additional strategic & risk grids
ATR_BUFFER_GRID: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
STOP_BUFFER_PCT_GRID: Tuple[float, ...] = (0.0, 0.001, 0.003, 0.005, 0.01, 0.02)
MIN_STOP_GRID: Tuple[float, ...] = (0.0, 0.002, 0.004, 0.006, 0.01, 0.015, 0.02)
MAX_STOP_GRID: Tuple[float, ...] = (0.0, 0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.20)
MIN_MAX_STOP_PAIRS: Tuple[Tuple[float, float], ...] = tuple(
    (mn, mx) for mn in MIN_STOP_GRID for mx in MAX_STOP_GRID if mx == 0.0 or mx > mn
)

ENTRY_EXPIRY_BY_MODE: Dict[str, Tuple[int, ...]] = {
    "1h_intraday": (1, 2, 3, 4, 5),
    "2h_intraday": (1, 2),
    "1h_delivery": (1, 2, 3, 5, 8, 12, 20, 40),
    "2h_delivery": (1, 2, 3, 5, 8, 12, 20, 40),
    "3h_delivery": (1, 2, 3, 5, 8, 12, 20, 40),
    "1d_delivery": (1, 2, 3, 5, 8, 12, 20),
}

TIMEOUT_BY_MODE: Dict[str, Tuple[int, ...]] = {
    "1h_intraday": (1, 2, 3, 4, 5),
    "2h_intraday": (1, 2),
    "1h_delivery": (12, 20, 30, 40, 60, 80, 120),
    "2h_delivery": (8, 16, 24, 40, 60, 80),
    "3h_delivery": (6, 12, 20, 40, 60, 80),
    "1d_delivery": (5, 10, 20, 30, 40, 60, 90, 120),
}

TIMEOUT_LOW_HIGH_BY_MODE: Dict[str, Tuple[int, int]] = {
    "1h_intraday": (1, 5),
    "2h_intraday": (1, 2),
    "1h_delivery": (12, 80),
    "2h_delivery": (8, 60),
    "3h_delivery": (6, 60),
    "1d_delivery": (10, 90),
}

BE_MODE_GRID: Tuple[int, ...] = (0, 1, 2)
BE_SPEED_GRID: Tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 12.0, 20.0)
BE_VOLUME_GRID: Tuple[float, ...] = (0.0, 0.8, 1.0, 1.2, 1.5, 2.0)
BE_OFFSET_GRID: Tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4)
BE_CANDLE_GRID: Tuple[int, ...] = (0, 1)

TRAIL_MODE_GRID: Tuple[int, ...] = (0, 1, 2)
TRAIL_ATR_GRID: Tuple[float, ...] = (0.0, 0.2, 0.5, 1.0, 1.5, 2.5)

SMA_GRID: Tuple[int, ...] = (0, 1)
POLARITY_GRID: Tuple[int, ...] = (0, 1, 2)
ROOM_GRID: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
MKT_TREND_GRID: Tuple[int, ...] = (0, 1, 2, 3)
MAX_MKT_DD_GRID: Tuple[float, ...] = (0.0, 0.05, 0.08, 0.12, 0.18, 0.25)

MIN_BREADTH_GRID: Tuple[float, ...] = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)
MAX_BREADTH_GRID: Tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
BREADTH_PAIRS: Tuple[Tuple[float, float], ...] = tuple(
    (mn, mx) for mn in MIN_BREADTH_GRID for mx in MAX_BREADTH_GRID if mx > mn
)

DEFAULT_MIN_TRADES_BY_MODE: Dict[str, int] = {
    "1h_intraday": 40,
    "2h_intraday": 30,
    "1h_delivery": 30,
    "2h_delivery": 25,
    "3h_delivery": 20,
    "1d_delivery": 15,
}

# Diversity comparison metadata: (param_name, type, span)
DIVERSITY_SPECS: Tuple[Tuple[str, str, float], ...] = (
    ("side_mode", "cat", 1.0),
    ("swing_idx", "num", 4.0),
    ("atr_idx", "num", 3.0),
    ("atr_buffer", "num", 1.5),
    ("stop_buffer_pct", "num", 0.02),
    ("min_stop", "num", 0.018),
    ("max_stop", "num", 0.18),
    ("tp1", "num", 1.25),
    ("tp2", "num", 3.5),
    ("entry_expiry", "num", 39.0),
    ("timeout", "num", 118.0),
    ("be_mode", "cat", 1.0),
    ("be_speed", "num", 20.0),
    ("be_volume", "num", 2.0),
    ("be_offset", "num", 0.40),
    ("be_candle", "cat", 1.0),
    ("partial", "num", 1.0),
    ("trail_mode", "cat", 1.0),
    ("trail_atr", "num", 4.0),
    ("sma", "cat", 1.0),
    ("polarity", "cat", 1.0),
    ("room", "num", 3.0),
    ("mkt_trend", "cat", 1.0),
    ("max_mkt_dd", "num", 0.25),
    ("min_breadth", "num", 0.6),
    ("max_breadth", "num", 0.6),
    ("slots", "num", 10.0),
    ("max_weight", "num", 0.4),
    ("risk", "num", 0.022),
    ("max_new_day", "num", 98.0),
    ("universe", "num", 120.0),
)

# Built-in baseline definitions (override or extend via --baseline-json if exact historical configs differ)
def _baseline_config(timeout: int) -> Dict[str, Any]:
    return {
        "side_mode": 0, "swing_idx": 1, "atr_idx": 1, "atr_buffer": 0.25,
        "stop_buffer_pct": 0.0, "min_stop": 0.01, "max_stop": 0.10,
        "tp1": 1.5, "tp2": 3.0, "entry_expiry": 5, "timeout": timeout,
        "be_mode": 2, "be_speed": 7.0, "be_volume": 1.2, "be_offset": 0.0,
        "be_candle": 1, "partial": 0.0, "trail_mode": 0, "trail_atr": 0.0,
        "sma": 0, "polarity": 0, "room": 0.0, "mkt_trend": 0,
        "max_mkt_dd": 0.0, "min_breadth": 0.0, "max_breadth": 1.0,
        "slots": 5, "max_weight": 0.20, "risk": 0.015, "max_new_day": 99,
        "universe": 80,
    }


DEFAULT_BASELINES = tuple(
    {
        "baseline_label": label,
        "mode": "1d_delivery",
        "description": f"Prior India-scaled daily OB_BE with {timeout}-bar timeout.",
        "config_source": "previous_indian_ablation",
        "config": _baseline_config(timeout),
    }
    for timeout, label in ((20, "baseline_daily_ob_be_original"), (40, "baseline_prev_40bar_finalist"))
)


@dataclass(frozen=True)
class FactorPlan:
    pair_name: str
    factor_a: str
    factor_b: str
    modes: Tuple[str, ...]
    a_levels: Callable[[str], Tuple[Dict[str, Any], Dict[str, Any]]]
    b_levels: Callable[[str], Tuple[Dict[str, Any], Dict[str, Any]]]
    bg_constraints: Dict[str, Any]


def _build_factor_plans() -> Tuple[FactorPlan, ...]:
    return (
        FactorPlan(
            pair_name="timeout_x_tp2",
            factor_a="timeout",
            factor_b="tp2",
            modes=MODES,
            a_levels=lambda m: (
                {"timeout": TIMEOUT_LOW_HIGH_BY_MODE[m][0]},
                {"timeout": TIMEOUT_LOW_HIGH_BY_MODE[m][1]},
            ),
            b_levels=lambda _m: ({"tp2": 2.5}, {"tp2": 6.0}),
            bg_constraints={"partial_choices": PARTIAL_NONFULL_GRID},
        ),
        FactorPlan(
            pair_name="swing_x_atr_buffer",
            factor_a="swing_idx",
            factor_b="atr_buffer",
            modes=MODES,
            a_levels=lambda _m: ({"swing_idx": 0}, {"swing_idx": len(SWINGS) - 1}),
            b_levels=lambda _m: ({"atr_buffer": 0.0}, {"atr_buffer": 1.0}),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="swing_x_atr_period",
            factor_a="swing_idx",
            factor_b="atr_idx",
            modes=MODES,
            a_levels=lambda _m: ({"swing_idx": 0}, {"swing_idx": len(SWINGS) - 1}),
            b_levels=lambda _m: ({"atr_idx": 0}, {"atr_idx": len(ATR_PERIODS) - 1}),
            bg_constraints={"fixed": {"atr_buffer": 0.25}},
        ),
        FactorPlan(
            pair_name="entry_expiry_x_timeout",
            factor_a="entry_expiry",
            factor_b="timeout",
            modes=MODES,
            a_levels=lambda m: ({"entry_expiry": ENTRY_EXPIRY_BY_MODE[m][0]}, {"entry_expiry": ENTRY_EXPIRY_BY_MODE[m][-1]}),
            b_levels=lambda m: (
                {"timeout": TIMEOUT_LOW_HIGH_BY_MODE[m][0]},
                {"timeout": TIMEOUT_LOW_HIGH_BY_MODE[m][1]},
            ),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="tp1_x_partial",
            factor_a="tp1",
            factor_b="partial",
            modes=MODES,
            a_levels=lambda _m: ({"tp1": 0.75}, {"tp1": 2.0}),
            b_levels=lambda _m: ({"partial": 0.25}, {"partial": 0.75}),
            bg_constraints={"fixed": {"tp2": 3.0}},
        ),
        FactorPlan(
            pair_name="be_volume_x_be_gate",
            factor_a="be_volume",
            factor_b="be_candle",
            modes=MODES,
            a_levels=lambda _m: ({"be_volume": 0.0}, {"be_volume": 1.2}),
            b_levels=lambda _m: ({"be_candle": 0}, {"be_candle": 1}),
            # Force conditional BE with speed gate neutral so volume x candle gate is cleanly interpretable.
            bg_constraints={
                "fixed": {"be_mode": 2, "be_speed": 0.0},
                "partial_choices": PARTIAL_NONFULL_GRID,
                "be_offset_choices": BE_OFFSET_GRID,
            },
        ),
        FactorPlan(
            pair_name="trail_x_be",
            factor_a="trail_mode",
            factor_b="be_mode",
            modes=MODES,
            a_levels=lambda _m: ({"trail_mode": 0}, {"trail_mode": 1}),
            b_levels=lambda _m: ({"be_mode": 0}, {"be_mode": 1}),
            bg_constraints={
                "partial_choices": PARTIAL_NONFULL_GRID,
                "trail_atr_choices": TRAIL_ATR_GRID,
                "be_offset_choices": BE_OFFSET_GRID,
            },
        ),
        FactorPlan(
            pair_name="sma_x_mkt_trend",
            factor_a="sma",
            factor_b="mkt_trend",
            modes=MODES,
            a_levels=lambda _m: ({"sma": 0}, {"sma": 1}),
            b_levels=lambda _m: ({"mkt_trend": 0}, {"mkt_trend": 1}),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="polarity_x_room",
            factor_a="polarity",
            factor_b="room",
            modes=MODES,
            a_levels=lambda _m: ({"polarity": 0}, {"polarity": 1}),
            b_levels=lambda _m: ({"room": 0.0}, {"room": 1.5}),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="atr_period_x_stop_bounds",
            factor_a="atr_idx",
            factor_b="stop_bounds",
            modes=MODES,
            a_levels=lambda _m: ({"atr_idx": 0}, {"atr_idx": len(ATR_PERIODS) - 1}),
            b_levels=lambda _m: (
                {"min_stop": 0.004, "max_stop": 0.03},
                {"min_stop": 0.015, "max_stop": 0.15},
            ),
            bg_constraints={"fixed": {"atr_buffer": 0.25}},
        ),
        FactorPlan(
            pair_name="side_x_mkt_trend",
            factor_a="side_mode",
            factor_b="mkt_trend",
            modes=INTRADAY_MODES,
            a_levels=lambda _m: ({"side_mode": 0}, {"side_mode": 1}),
            b_levels=lambda _m: ({"mkt_trend": 0}, {"mkt_trend": 1}),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="side_x_entry_expiry",
            factor_a="side_mode",
            factor_b="entry_expiry",
            modes=INTRADAY_MODES,
            a_levels=lambda _m: ({"side_mode": 0}, {"side_mode": 1}),
            b_levels=lambda m: ({"entry_expiry": ENTRY_EXPIRY_BY_MODE[m][0]}, {"entry_expiry": ENTRY_EXPIRY_BY_MODE[m][-1]}),
            bg_constraints={},
        ),
        FactorPlan(
            pair_name="risk_x_slots",
            factor_a="risk",
            factor_b="slots",
            modes=MODES,
            a_levels=lambda _m: ({"risk": 0.003}, {"risk": 0.025}),
            b_levels=lambda _m: ({"slots": 2}, {"slots": 12}),
            bg_constraints={"max_weight_choices": (0.35, 0.5)},
        ),
        FactorPlan(
            pair_name="max_weight_x_risk",
            factor_a="max_weight",
            factor_b="risk",
            modes=MODES,
            a_levels=lambda _m: ({"max_weight": 0.1}, {"max_weight": 0.5}),
            b_levels=lambda _m: ({"risk": 0.003}, {"risk": 0.025}),
            bg_constraints={"slots_choices": (5, 8, 12)},
        ),
    )


FACTOR_PLANS: Tuple[FactorPlan, ...] = _build_factor_plans()


# ---------------------------------------------------------------------------
# Helpers: contract checks, hashing, JSON/atomic I/O, formatting
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_engine_contract() -> None:
    if INT_PARAMS & FLOAT_PARAMS:
        raise RuntimeError("Internal error: INT_PARAMS and FLOAT_PARAMS overlap.")
    if (INT_PARAMS | FLOAT_PARAMS) != set(EXPECTED_PARAM_NAMES):
        raise RuntimeError("Internal error: parameter type partition does not match EXPECTED_PARAM_NAMES.")
    if tuple(PARAM_NAMES) != EXPECTED_PARAM_NAMES:
        raise RuntimeError(
            f"PARAM_NAMES mismatch.\nExpected: {EXPECTED_PARAM_NAMES}\nActual:   {tuple(PARAM_NAMES)}"
        )
    if tuple(SWINGS) != EXPECTED_SWINGS:
        raise RuntimeError(f"SWINGS mismatch: expected {EXPECTED_SWINGS}, got {tuple(SWINGS)}")
    if tuple(ATR_PERIODS) != EXPECTED_ATR_PERIODS:
        raise RuntimeError(f"ATR_PERIODS mismatch: expected {EXPECTED_ATR_PERIODS}, got {tuple(ATR_PERIODS)}")


def _stable_seed(*parts: Any) -> int:
    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest(), "little", signed=False)


def _norm_float(value: Any) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float value: {value!r}")
    f = round(f, 10)
    if f == 0.0:
        return 0.0
    return f


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    return f


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _atomic_write_json(path: Path, obj: Any) -> None:
    payload = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(path, payload)


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = tuple(dict.fromkeys(fieldnames))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                clean_row: Dict[str, Any] = {}
                for col in fieldnames:
                    val = row.get(col)
                    if val is None:
                        clean_row[col] = ""
                    elif isinstance(val, bool):
                        clean_row[col] = int(val)
                    elif isinstance(val, float):
                        clean_row[col] = "" if not math.isfinite(val) else f"{val:.10g}"
                    else:
                        clean_row[col] = val
                writer.writerow(clean_row)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _allowed_universes(max_universe: int) -> Tuple[int, ...]:
    vals = tuple(u for u in UNIVERSE_GRID if u <= max_universe)
    if vals:
        return vals
    return (int(max_universe),)


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{sec:02d}s"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


# ---------------------------------------------------------------------------
# Config normalization, validation, canonicalization, and IDs
# ---------------------------------------------------------------------------


def _coerce_config(raw: Mapping[str, Any]) -> Dict[str, Any]:
    missing = [name for name in EXPECTED_PARAM_NAMES if name not in raw]
    if missing:
        raise ValueError(f"Config missing required parameters: {missing}")
    extra = sorted(set(raw.keys()) - set(EXPECTED_PARAM_NAMES))
    if extra:
        raise ValueError(f"Config has unexpected parameters: {extra}")

    cfg: Dict[str, Any] = {}
    for name in EXPECTED_PARAM_NAMES:
        val = raw[name]
        if isinstance(val, bool):
            val = int(val)
        if name in INT_PARAMS:
            fval = float(val)
            if not math.isfinite(fval) or int(round(fval)) != fval:
                raise ValueError(f"Integer parameter {name!r} got non-integer value {val!r}")
            cfg[name] = int(round(fval))
        else:
            cfg[name] = _norm_float(val)
    return cfg


def validate_config(
    raw_cfg: Mapping[str, Any],
    mode: str,
    *,
    max_universe: int = MAX_UNIVERSE_DEFAULT,
    allow_non_grid: bool = False,
) -> Dict[str, Any]:
    if mode not in MODE_SPECS:
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {MODES}.")
    cfg = _coerce_config(raw_cfg)
    intraday = bool(MODE_SPECS[mode]["intraday"])

    if cfg["side_mode"] not in (0, 1, 2):
        raise ValueError(f"side_mode must be 0, 1, or 2; got {cfg['side_mode']}")
    if not intraday and cfg["side_mode"] != 0:
        raise ValueError(
            f"Incompatible side_mode={cfg['side_mode']} for delivery mode {mode!r}; delivery allows long (0) only."
        )
    if not (0 <= cfg["swing_idx"] < len(SWINGS)):
        raise ValueError(f"swing_idx out of range: {cfg['swing_idx']}")
    if not (0 <= cfg["atr_idx"] < len(ATR_PERIODS)):
        raise ValueError(f"atr_idx out of range: {cfg['atr_idx']}")
    if cfg["atr_buffer"] < 0.0:
        raise ValueError(f"atr_buffer must be >= 0; got {cfg['atr_buffer']}")
    if cfg["stop_buffer_pct"] < 0.0 or cfg["stop_buffer_pct"] >= 0.5:
        raise ValueError(f"stop_buffer_pct out of bounds: {cfg['stop_buffer_pct']}")
    if cfg["min_stop"] < 0.0 or cfg["min_stop"] >= 1.0:
        raise ValueError(f"min_stop must be in (0, 1); got {cfg['min_stop']}")
    if cfg["max_stop"] < 0.0 or cfg["max_stop"] >= 1.0 or (cfg["max_stop"] and cfg["max_stop"] <= cfg["min_stop"]):
        raise ValueError(f"Require min_stop < max_stop < 1.0; got {cfg['min_stop']}, {cfg['max_stop']}")
    if cfg["tp1"] <= 0.0:
        raise ValueError(f"tp1 must be > 0; got {cfg['tp1']}")
    if cfg["tp2"] <= cfg["tp1"]:
        raise ValueError(f"Require tp2 > tp1; got tp1={cfg['tp1']}, tp2={cfg['tp2']}")
    if cfg["entry_expiry"] < 0:
        raise ValueError(f"entry_expiry must be >= 0; got {cfg['entry_expiry']}")
    if cfg["timeout"] < 0:
        raise ValueError(f"timeout must be >= 0; got {cfg['timeout']}")
    if cfg["be_mode"] not in (0, 1, 2):
        raise ValueError(f"be_mode must be 0, 1, or 2; got {cfg['be_mode']}")
    if cfg["be_speed"] < 0.0:
        raise ValueError(f"be_speed must be >= 0; got {cfg['be_speed']}")
    if cfg["be_volume"] < 0.0:
        raise ValueError(f"be_volume must be >= 0; got {cfg['be_volume']}")
    if cfg["be_offset"] < 0.0 or cfg["be_offset"] >= 0.5:
        raise ValueError(f"be_offset out of bounds: {cfg['be_offset']}")
    if cfg["be_candle"] not in (0, 1):
        raise ValueError(f"be_candle must be 0 or 1; got {cfg['be_candle']}")
    if not (0.0 <= cfg["partial"] <= 1.0):
        raise ValueError(f"partial must be in [0, 1]; got {cfg['partial']}")
    if cfg["trail_mode"] not in (0, 1, 2):
        raise ValueError(f"trail_mode must be 0, 1, or 2; got {cfg['trail_mode']}")
    if cfg["trail_atr"] < 0.0:
        raise ValueError(f"trail_atr must be >= 0; got {cfg['trail_atr']}")
    if cfg["sma"] not in SMA_GRID:
        raise ValueError(f"sma must be >= 0; got {cfg['sma']}")
    if cfg["polarity"] not in POLARITY_GRID:
        raise ValueError(f"polarity must be 0 or 1; got {cfg['polarity']}")
    if cfg["room"] < 0.0:
        raise ValueError(f"room must be >= 0; got {cfg['room']}")
    if cfg["mkt_trend"] not in MKT_TREND_GRID:
        raise ValueError(f"mkt_trend must be 0 or 1; got {cfg['mkt_trend']}")
    if cfg["max_mkt_dd"] < 0.0 or cfg["max_mkt_dd"] >= 1.0:
        raise ValueError(f"max_mkt_dd must be in [0, 1); got {cfg['max_mkt_dd']}")
    if not (0.0 <= cfg["min_breadth"] < cfg["max_breadth"] <= 1.0):
        raise ValueError(
            f"Require 0 <= min_breadth < max_breadth <= 1; got {cfg['min_breadth']}, {cfg['max_breadth']}"
        )
    if cfg["slots"] < 1:
        raise ValueError(f"slots must be >= 1; got {cfg['slots']}")
    if not (0.0 < cfg["max_weight"] <= 1.0):
        raise ValueError(f"max_weight must be in (0, 1] (no leverage); got {cfg['max_weight']}")
    if not (0.0 < cfg["risk"] <= 0.1):
        raise ValueError(f"risk must be in (0, 0.1]; got {cfg['risk']}")
    if cfg["max_new_day"] < 1:
        raise ValueError(f"max_new_day must be >= 1; got {cfg['max_new_day']}")
    if cfg["universe"] < 1 or cfg["universe"] > max_universe:
        raise ValueError(f"universe must be in [1, {max_universe}]; got {cfg['universe']}")

    if not allow_non_grid:
        allowed_u = _allowed_universes(max_universe)
        checks = (
            ("tp1", TP1_GRID),
            ("tp2", TP2_GRID),
            ("partial", PARTIAL_GRID),
            ("slots", SLOTS_GRID),
            ("max_weight", MAX_WEIGHT_GRID),
            ("risk", RISK_GRID),
            ("max_new_day", MAX_NEW_DAY_GRID),
            ("universe", allowed_u),
        )
        for key, grid in checks:
            if cfg[key] not in grid:
                raise ValueError(f"{key}={cfg[key]!r} not in required grid {grid}")
    return cfg


def canonicalize_config(cfg: Mapping[str, Any], mode: str, *, max_universe: int = MAX_UNIVERSE_DEFAULT) -> Dict[str, Any]:
    """Canonicalize semantically inactive parameters conservatively while preserving valid structure.

    Note: be_mode=2 with all gates zero is intentionally NOT collapsed to be_mode=1 so that
    factorial cells toggling individual conditional gates remain cleanly distinguishable.
    """
    c = validate_config(cfg, mode, max_universe=max_universe, allow_non_grid=True)

    # Full exit at TP1 leaves no residual position for TP2, BE after TP1, or trail after TP1.
    if c["partial"] == 1.0:
        c["tp2"] = _norm_float(max(2.5, c["tp1"] + 0.5))
        c["be_mode"] = 0
        c["be_speed"] = 0.0
        c["be_volume"] = 0.0
        c["be_offset"] = 0.0
        c["be_candle"] = 0
        if c["trail_mode"] == 1:
            c["trail_mode"] = 0
            c["trail_atr"] = 0.0

    # Trailing disabled -> trailing ATR distance inactive.
    if c["trail_mode"] == 0:
        c["trail_atr"] = 0.0

    # Break-even disabled or unconditional -> inactive BE subfields canonicalized.
    if c["be_mode"] == 0:
        c["be_speed"] = 0.0
        c["be_volume"] = 0.0
        c["be_offset"] = 0.0
        c["be_candle"] = 0
    elif c["be_mode"] == 1:
        c["be_speed"] = 0.0
        c["be_volume"] = 0.0
        c["be_candle"] = 0

    # No partial exit, no BE, and no TP1-activated trail -> TP1 does nothing.
    if c["partial"] == 0.0 and c["be_mode"] == 0 and c["trail_mode"] != 1:
        c["tp1"] = _norm_float(min(1.0, max(0.0001, c["tp2"] - 0.5)))

    if c["atr_buffer"] > 0:
        c["stop_buffer_pct"] = 0.0
    elif c["trail_atr"] == 0.0:
        c["atr_idx"] = 1

    return _coerce_config(c)


def compute_config_hash(mode: str, canonical_cfg: Mapping[str, Any]) -> str:
    return _sha256_hex(f"{mode}|{_canonical_json(canonical_cfg)}")[:32]


def compute_work_id(eval_stage: str, mode: str, year: int, bps: float, config_hash: str) -> str:
    return _sha256_hex(f"{eval_stage}|{mode}|{int(year)}|{float(bps):.4f}|{config_hash}")[:32]


def config_to_param_array(cfg: Mapping[str, Any]) -> np.ndarray:
    return np.array([float(cfg[name]) for name in PARAM_NAMES], dtype=np.float64)


# ---------------------------------------------------------------------------
# Deterministic sampling: global random trials, factorial blocks, baselines
# ---------------------------------------------------------------------------


def _pick(rng: np.random.Generator, seq: Sequence[Any]) -> Any:
    return seq[int(rng.integers(0, len(seq)))]


def _sample_base_config(
    rng: np.random.Generator,
    mode: str,
    *,
    max_universe: int,
    allow_be2_all_zero: bool = False,
) -> Dict[str, Any]:
    intraday = bool(MODE_SPECS[mode]["intraday"])
    allowed_u = _allowed_universes(max_universe)

    side_mode = int(_pick(rng, (0, 1, 2))) if intraday else 0
    swing_idx = int(_pick(rng, tuple(range(len(SWINGS)))))
    atr_idx = int(_pick(rng, tuple(range(len(ATR_PERIODS)))))
    atr_buffer = float(_pick(rng, ATR_BUFFER_GRID))
    stop_buffer_pct = float(_pick(rng, STOP_BUFFER_PCT_GRID))
    min_stop, max_stop = _pick(rng, MIN_MAX_STOP_PAIRS)
    tp1 = float(_pick(rng, TP1_GRID))
    tp2 = float(_pick(rng, tuple(r for r in TP2_GRID if r > tp1)))
    entry_expiry = int(_pick(rng, ENTRY_EXPIRY_BY_MODE[mode]))
    timeout = int(_pick(rng, TIMEOUT_BY_MODE[mode]))

    be_mode = int(_pick(rng, BE_MODE_GRID))
    if be_mode == 0:
        be_speed = 0.0
        be_volume = 0.0
        be_offset = 0.0
        be_candle = 0
    elif be_mode == 1:
        be_speed = 0.0
        be_volume = 0.0
        be_offset = float(_pick(rng, BE_OFFSET_GRID))
        be_candle = 0
    else:
        be_speed = float(_pick(rng, BE_SPEED_GRID))
        be_volume = float(_pick(rng, BE_VOLUME_GRID))
        be_offset = float(_pick(rng, BE_OFFSET_GRID))
        be_candle = int(_pick(rng, BE_CANDLE_GRID))
        if not allow_be2_all_zero and be_speed == 0.0 and be_volume == 0.0 and be_candle == 0:
            gate = int(rng.integers(0, 3))
            if gate == 0:
                be_speed = float(_pick(rng, tuple(v for v in BE_SPEED_GRID if v > 0.0)))
            elif gate == 1:
                be_volume = float(_pick(rng, tuple(v for v in BE_VOLUME_GRID if v > 0.0)))
            else:
                be_candle = 1

    partial = float(_pick(rng, PARTIAL_GRID))
    trail_mode = int(_pick(rng, TRAIL_MODE_GRID))
    trail_atr = float(_pick(rng, TRAIL_ATR_GRID)) if trail_mode in (1, 2) else 0.0

    sma = int(_pick(rng, SMA_GRID))
    polarity = int(_pick(rng, POLARITY_GRID))
    room = float(_pick(rng, ROOM_GRID))
    mkt_trend = int(_pick(rng, MKT_TREND_GRID))
    max_mkt_dd = float(_pick(rng, MAX_MKT_DD_GRID))
    min_breadth, max_breadth = _pick(rng, BREADTH_PAIRS)

    slots = int(_pick(rng, SLOTS_GRID))
    max_weight = float(_pick(rng, MAX_WEIGHT_GRID))
    risk = float(_pick(rng, RISK_GRID))
    max_new_day = int(_pick(rng, MAX_NEW_DAY_GRID))
    universe = int(_pick(rng, allowed_u))

    return _coerce_config(
        {
            "side_mode": side_mode,
            "swing_idx": swing_idx,
            "atr_idx": atr_idx,
            "atr_buffer": atr_buffer,
            "stop_buffer_pct": stop_buffer_pct,
            "min_stop": min_stop,
            "max_stop": max_stop,
            "tp1": tp1,
            "tp2": tp2,
            "entry_expiry": entry_expiry,
            "timeout": timeout,
            "be_mode": be_mode,
            "be_speed": be_speed,
            "be_volume": be_volume,
            "be_offset": be_offset,
            "be_candle": be_candle,
            "partial": partial,
            "trail_mode": trail_mode,
            "trail_atr": trail_atr,
            "sma": sma,
            "polarity": polarity,
            "room": room,
            "mkt_trend": mkt_trend,
            "max_mkt_dd": max_mkt_dd,
            "min_breadth": min_breadth,
            "max_breadth": max_breadth,
            "slots": slots,
            "max_weight": max_weight,
            "risk": risk,
            "max_new_day": max_new_day,
            "universe": universe,
        }
    )


def sample_random_trial(seed: int, trial_idx: int, *, max_universe: int) -> Tuple[str, Dict[str, Any], Dict[str, Any], bool]:
    """Deterministic global config sampled by index with balanced per-mode blocks."""
    n_modes = len(MODES)
    block = trial_idx // n_modes
    slot = trial_idx % n_modes
    block_rng = np.random.default_rng(_stable_seed(seed, "mode_block", block))
    mode = MODES[int(block_rng.permutation(n_modes)[slot])]

    cfg_rng = np.random.default_rng(_stable_seed(seed, "random_cfg", mode, trial_idx))
    raw_cfg = _sample_base_config(cfg_rng, mode, max_universe=max_universe)
    canon_cfg = canonicalize_config(raw_cfg, mode, max_universe=max_universe)
    changed = _canonical_json(raw_cfg) != _canonical_json(canon_cfg)
    return mode, raw_cfg, canon_cfg, changed


def _sample_factorial_background(
    seed: int,
    plan: FactorPlan,
    mode: str,
    context_idx: int,
    *,
    max_universe: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(_stable_seed(seed, "factorial_bg", plan.pair_name, mode, context_idx))
    bg = _sample_base_config(rng, mode, max_universe=max_universe, allow_be2_all_zero=True)
    cons = plan.bg_constraints

    if "fixed" in cons:
        for k, v in cons["fixed"].items():
            bg[k] = v
    if "partial_choices" in cons:
        bg["partial"] = float(_pick(rng, cons["partial_choices"]))
    if "trail_atr_choices" in cons:
        bg["trail_atr"] = float(_pick(rng, cons["trail_atr_choices"]))
    if "be_offset_choices" in cons:
        bg["be_offset"] = float(_pick(rng, cons["be_offset_choices"]))
    if "max_weight_choices" in cons:
        bg["max_weight"] = float(_pick(rng, cons["max_weight_choices"]))
    if "slots_choices" in cons:
        bg["slots"] = int(_pick(rng, cons["slots_choices"]))

    return _coerce_config(bg)


def build_factorial_block(
    seed: int,
    plan: FactorPlan,
    mode: str,
    context_idx: int,
    *,
    max_universe: int,
) -> List[Dict[str, Any]]:
    """Build all 4 matched cells (A0B0, A0B1, A1B0, A1B1) at one fixed background."""
    bg = _sample_factorial_background(seed, plan, mode, context_idx, max_universe=max_universe)
    a0, a1 = plan.a_levels(mode)
    b0, b1 = plan.b_levels(mode)

    cells: List[Dict[str, Any]] = []
    for a_lvl, a_patch in ((0, a0), (1, a1)):
        for b_lvl, b_patch in ((0, b0), (1, b1)):
            raw = dict(bg)
            raw.update(a_patch)
            raw.update(b_patch)
            raw_valid = validate_config(raw, mode, max_universe=max_universe, allow_non_grid=True)
            canon = canonicalize_config(raw_valid, mode, max_universe=max_universe)
            cfg_hash = compute_config_hash(mode, canon)
            cell_label = f"A{a_lvl}B{b_lvl}"
            cell_id = f"{plan.pair_name}|{mode}|ctx{context_idx:03d}|{cell_label}"
            cells.append(
                {
                    "cell_id": cell_id,
                    "pair_name": plan.pair_name,
                    "factor_a": plan.factor_a,
                    "factor_b": plan.factor_b,
                    "mode": mode,
                    "context_idx": int(context_idx),
                    "cell_label": cell_label,
                    "a_level": int(a_lvl),
                    "b_level": int(b_lvl),
                    "a_value_json": _canonical_json(a_patch),
                    "b_value_json": _canonical_json(b_patch),
                    "config_hash": cfg_hash,
                    "raw_config": raw_valid,
                    "canon_config": canon,
                    "background_json": _canonical_json(bg),
                }
            )
    return cells


def load_baselines(baseline_json: Optional[Path], *, max_universe: int) -> List[Dict[str, Any]]:
    raw_items: List[Dict[str, Any]]
    if baseline_json is not None:
        if not baseline_json.exists():
            raise FileNotFoundError(f"Baseline JSON file not found: {baseline_json}")
        data = json.loads(baseline_json.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "baselines" in data:
            raw_items = list(data["baselines"])
        elif isinstance(data, list):
            raw_items = list(data)
        else:
            raise ValueError("--baseline-json must be a list of baseline objects or {'baselines': [...]}.")
    else:
        raw_items = [dict(item) for item in DEFAULT_BASELINES]

    seen_labels: Set[str] = set()
    baselines: List[Dict[str, Any]] = []
    for item in raw_items:
        label = str(item["baseline_label"]).strip()
        if not label or label in seen_labels:
            raise ValueError(f"Invalid or duplicate baseline_label: {label!r}")
        seen_labels.add(label)
        mode = str(item["mode"])
        raw_cfg = validate_config(item["config"], mode, max_universe=max_universe, allow_non_grid=True)
        canon_cfg = canonicalize_config(raw_cfg, mode, max_universe=max_universe)
        cfg_hash = compute_config_hash(mode, canon_cfg)
        baselines.append(
            {
                "baseline_label": label,
                "mode": mode,
                "description": str(item.get("description", "")),
                "config_source": str(item.get("config_source", "user_baseline_json" if baseline_json else "builtin_default")),
                "raw_config": raw_cfg,
                "canon_config": canon_cfg,
                "config_hash": cfg_hash,
            }
        )
    return baselines


# ---------------------------------------------------------------------------
# SQLite WAL run store
# ---------------------------------------------------------------------------


def _connect_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _init_db(conn: sqlite3.Connection, *, run_kind: str, seed: Optional[int], universe_size: int) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS configs (
            config_hash TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            tf TEXT NOT NULL,
            intraday INTEGER NOT NULL,
            universe INTEGER NOT NULL,
            config_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS evaluations (
            work_id TEXT PRIMARY KEY,
            eval_stage TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            mode TEXT NOT NULL,
            tf TEXT NOT NULL,
            intraday INTEGER NOT NULL,
            year INTEGER NOT NULL,
            bps REAL NOT NULL,
            status TEXT NOT NULL,
            net_pct REAL,
            maxdd_pct REAL,
            trades REAL,
            win_pct REAL,
            profit_factor REAL,
            fees REAL,
            long_n REAL,
            short_n REAL,
            sharpe REAL,
            equity_start REAL,
            equity_end REAL,
            equity_len INTEGER,
            elapsed_ms REAL,
            error_text TEXT,
            completed_at TEXT NOT NULL,
            FOREIGN KEY (config_hash) REFERENCES configs(config_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_eval_stage_mode_year_bps
            ON evaluations(eval_stage, mode, year, bps);
        CREATE INDEX IF NOT EXISTS idx_eval_config_hash
            ON evaluations(config_hash);

        CREATE TABLE IF NOT EXISTS random_trials (
            trial_idx INTEGER PRIMARY KEY,
            mode TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            raw_config_json TEXT NOT NULL,
            canonical_changed INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (config_hash) REFERENCES configs(config_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_random_mode ON random_trials(mode);
        CREATE INDEX IF NOT EXISTS idx_random_hash ON random_trials(config_hash);

        CREATE TABLE IF NOT EXISTS factorial_cells (
            cell_id TEXT PRIMARY KEY,
            pair_name TEXT NOT NULL,
            factor_a TEXT NOT NULL,
            factor_b TEXT NOT NULL,
            mode TEXT NOT NULL,
            context_idx INTEGER NOT NULL,
            cell_label TEXT NOT NULL,
            a_level INTEGER NOT NULL,
            b_level INTEGER NOT NULL,
            a_value_json TEXT NOT NULL,
            b_value_json TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            raw_config_json TEXT NOT NULL,
            background_json TEXT NOT NULL,
            seed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (config_hash) REFERENCES configs(config_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_fact_pair_mode_ctx
            ON factorial_cells(pair_name, mode, context_idx);
        CREATE INDEX IF NOT EXISTS idx_fact_hash ON factorial_cells(config_hash);

        CREATE TABLE IF NOT EXISTS baselines (
            baseline_label TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            config_hash TEXT NOT NULL,
            raw_config_json TEXT NOT NULL,
            description TEXT NOT NULL,
            config_source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (config_hash) REFERENCES configs(config_hash)
        );

        CREATE TABLE IF NOT EXISTS interactions (
            interaction_id TEXT PRIMARY KEY,
            pair_name TEXT NOT NULL,
            mode TEXT NOT NULL,
            context_idx INTEGER NOT NULL,
            year INTEGER NOT NULL,
            bps REAL NOT NULL,
            distinct_configs INTEGER NOT NULL,
            collapsed_flag INTEGER NOT NULL,
            a0b0_hash TEXT NOT NULL,
            a0b1_hash TEXT NOT NULL,
            a1b0_hash TEXT NOT NULL,
            a1b1_hash TEXT NOT NULL,
            ret_a0b0 REAL,
            ret_a0b1 REAL,
            ret_a1b0 REAL,
            ret_a1b1 REAL,
            dd_a0b0 REAL,
            dd_a0b1 REAL,
            dd_a1b0 REAL,
            dd_a1b1 REAL,
            tr_a0b0 REAL,
            tr_a0b1 REAL,
            tr_a1b0 REAL,
            tr_a1b1 REAL,
            pf_a0b0 REAL,
            pf_a0b1 REAL,
            pf_a1b0 REAL,
            pf_a1b1 REAL,
            sh_a0b0 REAL,
            sh_a0b1 REAL,
            sh_a1b0 REAL,
            sh_a1b1 REAL,
            did_ret REAL,
            did_dd REAL,
            did_trades REAL,
            did_pf REAL,
            did_sharpe REAL,
            main_a_ret REAL,
            main_b_ret REAL,
            main_a_dd REAL,
            main_b_dd REAL,
            valid_complete INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS candidate_scores (
            config_hash TEXT NOT NULL,
            eval_stage TEXT NOT NULL,
            bps REAL NOT NULL,
            mode TEXT NOT NULL,
            ret_2023 REAL,
            ret_2024 REAL,
            dd_2023 REAL,
            dd_2024 REAL,
            trades_2023 REAL,
            trades_2024 REAL,
            win_2023 REAL,
            win_2024 REAL,
            pf_2023 REAL,
            pf_2024 REAL,
            fees_2023 REAL,
            fees_2024 REAL,
            long_2023 REAL,
            long_2024 REAL,
            short_2023 REAL,
            short_2024 REAL,
            sharpe_2023 REAL,
            sharpe_2024 REAL,
            median_ret REAL,
            worst_ret REAL,
            max_dd REAL,
            min_trades REAL,
            trade_req INTEGER NOT NULL,
            trade_ok INTEGER NOT NULL,
            positive_all_years INTEGER NOT NULL,
            dd_penalty REAL,
            raw_score REAL,
            score REAL,
            qualified_eligible INTEGER NOT NULL,
            sources TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (config_hash, eval_stage, bps)
        );
        """
    )

    now = _utc_now()
    existing = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}

    if "run_kind" in existing and existing["run_kind"] != run_kind:
        raise RuntimeError(f"DB run_kind mismatch: DB is {existing['run_kind']!r}, requested {run_kind!r}")
    if seed is not None and "seed" in existing and int(existing["seed"]) != int(seed):
        raise RuntimeError(
            f"Seed mismatch for existing DB ({existing['seed']} vs {seed}). "
            "Use the original seed to preserve deterministic resumability."
        )
    if "engine_param_names" in existing and existing["engine_param_names"] != _canonical_json(list(PARAM_NAMES)):
        raise RuntimeError("DB engine_param_names does not match current indian_joint_engine.PARAM_NAMES.")
    if "universe_size" in existing and int(existing["universe_size"]) != int(universe_size):
        raise RuntimeError(
            f"DB universe_size mismatch: stored {existing['universe_size']}, requested {universe_size}."
        )

    defaults: Dict[str, str] = {
        "schema_version": str(SCHEMA_VERSION),
        "run_kind": run_kind,
        "engine_param_names": _canonical_json(list(PARAM_NAMES)),
        "swings": _canonical_json(list(SWINGS)),
        "atr_periods": _canonical_json(list(ATR_PERIODS)),
        "universe_size": str(int(universe_size)),
    }
    if seed is not None:
        defaults["seed"] = str(int(seed))

    with conn:
        for k, v in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value, updated_at) VALUES (?, ?, ?)",
                (k, v, now),
            )


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO meta(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, _utc_now()),
        )


def _get_meta(conn: sqlite3.Connection, key: str, default: Optional[str] = None) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row is not None else default


def _upsert_config(conn: sqlite3.Connection, mode: str, canon_cfg: Mapping[str, Any], cfg_hash: str) -> None:
    spec = MODE_SPECS[mode]
    conn.execute(
        "INSERT OR IGNORE INTO configs(config_hash, mode, tf, intraday, universe, config_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            cfg_hash,
            mode,
            spec["tf"],
            1 if spec["intraday"] else 0,
            int(canon_cfg["universe"]),
            _canonical_json(canon_cfg),
            _utc_now(),
        ),
    )


def _get_completed_work_ids(conn: sqlite3.Connection, eval_stage: str) -> Set[str]:
    rows = conn.execute(
        "SELECT work_id FROM evaluations WHERE eval_stage=? AND status='ok'",
        (eval_stage,),
    ).fetchall()
    return {r["work_id"] for r in rows}


def _checkpoint_wal(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
    except sqlite3.Error:
        pass


# ---------------------------------------------------------------------------
# Frozen manifest management and verification
# ---------------------------------------------------------------------------


def _compute_frozen_signature(payload_without_sig: Mapping[str, Any]) -> str:
    return _sha256_hex(_canonical_json(payload_without_sig))


def verify_frozen_manifest(frozen_path: Path) -> Dict[str, Any]:
    if not frozen_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {frozen_path}. Run 'freeze' first.")
    data = json.loads(frozen_path.read_text(encoding="utf-8"))
    if "signature" not in data:
        raise RuntimeError(f"Frozen manifest missing signature: {frozen_path}")
    sig = str(data["signature"])
    payload = {k: v for k, v in data.items() if k != "signature"}
    expected = _compute_frozen_signature(payload)
    if sig != expected:
        raise RuntimeError(
            f"Frozen manifest signature mismatch for {frozen_path}: expected {expected}, found {sig}"
        )
    if tuple(data.get("engine_param_names", ())) != tuple(PARAM_NAMES):
        raise RuntimeError("Frozen manifest engine_param_names mismatch.")
    if tuple(data.get("swings", ())) != tuple(SWINGS):
        raise RuntimeError("Frozen manifest swings mismatch.")
    if tuple(data.get("atr_periods", ())) != tuple(ATR_PERIODS):
        raise RuntimeError("Frozen manifest atr_periods mismatch.")
    return data


def _verify_validation_complete(
    conn: sqlite3.Connection,
    frozen: Mapping[str, Any],
    required_bps: Sequence[float],
) -> Tuple[bool, List[str]]:
    expected_entries: Dict[str, Tuple[str, str]] = {}
    for entry in frozen.get("candidates", []):
        expected_entries[entry["config_hash"]] = (entry["mode"], entry["freeze_id"])
    for entry in frozen.get("baselines", []):
        expected_entries[entry["config_hash"]] = (entry["mode"], entry["freeze_id"])

    completed = _get_completed_work_ids(conn, "validate")
    missing: List[str] = []
    for cfg_hash, (mode, freeze_id) in sorted(expected_entries.items()):
        for bps in required_bps:
            wid = compute_work_id("validate", mode, VALIDATION_YEAR, float(bps), cfg_hash)
            if wid not in completed:
                missing.append(f"{freeze_id} ({mode} {VALIDATION_YEAR} {bps:g}bps)")
    return (len(missing) == 0), missing


def _check_prepare_manifest(
    cache_dir: Path,
    scope: str,
    *,
    required_universe_size: int,
    frozen_signature: Optional[str] = None,
) -> None:
    manifest_path = cache_dir / f"prepare_manifest_{scope}.json"
    if not manifest_path.exists():
        print(
            f"[warn] Prepare manifest not found at {manifest_path}; proceeding to load_market directly.",
            flush=True,
        )
        return
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(data.get("universe_size", 0)) < int(required_universe_size):
        raise RuntimeError(
            f"Cache prepared for universe_size={data.get('universe_size')}, "
            f"but need at least {required_universe_size} ({manifest_path})."
        )
    if frozen_signature is not None and data.get("frozen_signature") != frozen_signature:
        raise RuntimeError(
            f"Prepare manifest {manifest_path} frozen_signature mismatch: "
            f"found {data.get('frozen_signature')!r}, expected {frozen_signature!r}."
        )


# ---------------------------------------------------------------------------
# Parallel Numba execution engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalTask:
    work_id: str
    eval_stage: str
    config_hash: str
    mode: str
    tf: str
    intraday: bool
    year: int
    bps: float
    param_array: np.ndarray


def _run_single_task(
    task: EvalTask,
    market_cache: Mapping[Tuple[int, str], Tuple[Any, ...]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        market_arrays = market_cache[(task.year, task.tf)]
        metrics, equity = simulate(*market_arrays, task.param_array, task.intraday, float(task.bps))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(metrics) != 9:
            raise ValueError(f"simulate returned metrics length {len(metrics)}, expected 9")
        eq_len = int(len(equity)) if equity is not None else 0
        eq_start = _finite_or_none(equity[0]) if eq_len > 0 else None
        eq_end = _finite_or_none(equity[-1]) if eq_len > 0 else None
        return {
            "work_id": task.work_id,
            "eval_stage": task.eval_stage,
            "config_hash": task.config_hash,
            "mode": task.mode,
            "tf": task.tf,
            "intraday": 1 if task.intraday else 0,
            "year": int(task.year),
            "bps": float(task.bps),
            "status": "ok",
            "net_pct": _finite_or_none(metrics[0]),
            "maxdd_pct": _finite_or_none(metrics[1]),
            "trades": _finite_or_none(metrics[2]),
            "win_pct": _finite_or_none(metrics[3]),
            "profit_factor": _finite_or_none(metrics[4]),
            "fees": _finite_or_none(metrics[5]),
            "long_n": _finite_or_none(metrics[6]),
            "short_n": _finite_or_none(metrics[7]),
            "sharpe": _finite_or_none(metrics[8]),
            "equity_start": eq_start,
            "equity_end": eq_end,
            "equity_len": eq_len,
            "elapsed_ms": float(elapsed_ms),
            "error_text": None,
            "completed_at": _utc_now(),
        }
    except Exception as exc:  # noqa: BLE001
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "work_id": task.work_id,
            "eval_stage": task.eval_stage,
            "config_hash": task.config_hash,
            "mode": task.mode,
            "tf": task.tf,
            "intraday": 1 if task.intraday else 0,
            "year": int(task.year),
            "bps": float(task.bps),
            "status": "error",
            "net_pct": None,
            "maxdd_pct": None,
            "trades": None,
            "win_pct": None,
            "profit_factor": None,
            "fees": None,
            "long_n": None,
            "short_n": None,
            "sharpe": None,
            "equity_start": None,
            "equity_end": None,
            "equity_len": None,
            "elapsed_ms": float(elapsed_ms),
            "error_text": f"{type(exc).__name__}: {exc}",
            "completed_at": _utc_now(),
        }


def _persist_eval_batch(conn: sqlite3.Connection, results: Sequence[Mapping[str, Any]]) -> None:
    if not results:
        return
    with conn:
        conn.executemany(
            """
            INSERT INTO evaluations(
                work_id, eval_stage, config_hash, mode, tf, intraday, year, bps, status,
                net_pct, maxdd_pct, trades, win_pct, profit_factor, fees, long_n, short_n, sharpe,
                equity_start, equity_end, equity_len, elapsed_ms, error_text, completed_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(work_id) DO UPDATE SET
                status=excluded.status,
                net_pct=excluded.net_pct,
                maxdd_pct=excluded.maxdd_pct,
                trades=excluded.trades,
                win_pct=excluded.win_pct,
                profit_factor=excluded.profit_factor,
                fees=excluded.fees,
                long_n=excluded.long_n,
                short_n=excluded.short_n,
                sharpe=excluded.sharpe,
                equity_start=excluded.equity_start,
                equity_end=excluded.equity_end,
                equity_len=excluded.equity_len,
                elapsed_ms=excluded.elapsed_ms,
                error_text=excluded.error_text,
                completed_at=excluded.completed_at
            """,
            [
                (
                    r["work_id"],
                    r["eval_stage"],
                    r["config_hash"],
                    r["mode"],
                    r["tf"],
                    r["intraday"],
                    r["year"],
                    r["bps"],
                    r["status"],
                    r["net_pct"],
                    r["maxdd_pct"],
                    r["trades"],
                    r["win_pct"],
                    r["profit_factor"],
                    r["fees"],
                    r["long_n"],
                    r["short_n"],
                    r["sharpe"],
                    r["equity_start"],
                    r["equity_end"],
                    r["equity_len"],
                    r["elapsed_ms"],
                    r["error_text"],
                    r["completed_at"],
                )
                for r in results
            ],
        )


def _execute_tasks(
    conn: sqlite3.Connection,
    tasks: Sequence[EvalTask],
    *,
    cache_dir: Path,
    workers: int,
    batch_size: int,
    progress_every: int,
    label: str,
    already_skipped: int,
) -> Tuple[int, int]:
    total = len(tasks)
    if total == 0:
        print(f"[{label}] Nothing pending (skipped_completed={already_skipped}).", flush=True)
        return 0, 0

    needed_markets = sorted({(t.year, t.tf) for t in tasks})
    market_cache: Dict[Tuple[int, str], Tuple[Any, ...]] = {}
    t_load = time.perf_counter()
    for year, tf in needed_markets:
        market_cache[(year, tf)] = load_market(str(cache_dir), int(year), tf)
    print(
        f"[{label}] Loaded {len(market_cache)} market tuple(s) in {time.perf_counter() - t_load:.2f}s | "
        f"pending={total} skipped_completed={already_skipped} workers={workers} batch_size={batch_size}",
        flush=True,
    )

    ok_count = 0
    err_count = 0
    done_count = 0
    t_start = time.perf_counter()
    remaining_tasks: List[EvalTask] = list(tasks)

    try:
        # Warm up Numba JIT sequentially on the main thread (one task per intraday flag).
        if workers > 1:
            warmup_indices: List[int] = []
            seen_flags: Set[bool] = set()
            for idx, task in enumerate(remaining_tasks):
                if task.intraday not in seen_flags:
                    seen_flags.add(task.intraday)
                    warmup_indices.append(idx)
                if len(seen_flags) == 2:
                    break
            warmup_set = set(warmup_indices)
            warmup_results = [_run_single_task(remaining_tasks[idx], market_cache) for idx in warmup_indices]
            _persist_eval_batch(conn, warmup_results)
            for r in warmup_results:
                done_count += 1
                if r["status"] == "ok":
                    ok_count += 1
                else:
                    err_count += 1
                    print(f"[{label}] warmup error {r['work_id']}: {r['error_text']}", flush=True)
            remaining_tasks = [t for i, t in enumerate(remaining_tasks) if i not in warmup_set]
            print(
                f"[{label}] Warmup complete ({len(warmup_results)} task(s)) in "
                f"{time.perf_counter() - t_start:.2f}s.",
                flush=True,
            )

        batch_idx = 0
        if workers <= 1:
            for offset in range(0, len(remaining_tasks), batch_size):
                batch = remaining_tasks[offset : offset + batch_size]
                results = [_run_single_task(t, market_cache) for t in batch]
                _persist_eval_batch(conn, results)
                batch_idx += 1
                for r in results:
                    done_count += 1
                    if r["status"] == "ok":
                        ok_count += 1
                    else:
                        err_count += 1
                if batch_idx % progress_every == 0 or done_count == total:
                    elapsed = max(time.perf_counter() - t_start, 1e-6)
                    rate = done_count / elapsed
                    eta = (total - done_count) / max(rate, 1e-9)
                    print(
                        f"[{label}] {done_count}/{total} ({100.0 * done_count / total:5.1f}%) | "
                        f"ok={ok_count} err={err_count} | {rate:6.1f} sims/s | eta={_fmt_duration(eta)}",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for offset in range(0, len(remaining_tasks), batch_size):
                    batch = remaining_tasks[offset : offset + batch_size]
                    futures = [pool.submit(_run_single_task, t, market_cache) for t in batch]
                    results = [fut.result() for fut in futures]
                    _persist_eval_batch(conn, results)
                    batch_idx += 1
                    for r in results:
                        done_count += 1
                        if r["status"] == "ok":
                            ok_count += 1
                        else:
                            err_count += 1
                    if batch_idx % progress_every == 0 or done_count == total:
                        elapsed = max(time.perf_counter() - t_start, 1e-6)
                        rate = done_count / elapsed
                        eta = (total - done_count) / max(rate, 1e-9)
                        print(
                            f"[{label}] {done_count}/{total} ({100.0 * done_count / total:5.1f}%) | "
                            f"ok={ok_count} err={err_count} | {rate:6.1f} sims/s | eta={_fmt_duration(eta)}",
                            flush=True,
                        )
    except KeyboardInterrupt:
        _checkpoint_wal(conn)
        print(
            f"\n[{label}] Interrupted after {done_count}/{total} tasks (ok={ok_count}, err={err_count}). "
            "Committed batches are safely saved in SQLite WAL; re-run command to resume.",
            file=sys.stderr,
            flush=True,
        )
        raise

    _checkpoint_wal(conn)
    return ok_count, err_count


# ---------------------------------------------------------------------------
# Derived tables: candidate scoring & 2x2 factorial interactions
# ---------------------------------------------------------------------------


def _min_trades_map(override_min_trades: Optional[int]) -> Dict[str, int]:
    if override_min_trades is not None:
        return {m: int(override_min_trades) for m in MODES}
    return dict(DEFAULT_MIN_TRADES_BY_MODE)


def recompute_candidate_scores(
    conn: sqlite3.Connection,
    *,
    years: Sequence[int] = DISCOVERY_YEARS_ALLOWED,
    bps: float = DISCOVERY_BPS_FIXED,
    median_weight: float = 0.5,
    worst_weight: float = 0.5,
    dd_penalty_weight: float = 0.5,
    min_trades_by_mode: Optional[Mapping[str, int]] = None,
) -> int:
    req_map = dict(min_trades_by_mode or DEFAULT_MIN_TRADES_BY_MODE)

    # Collect provenance sources for each config_hash.
    sources_map: Dict[str, Set[str]] = defaultdict(set)
    for r in conn.execute("SELECT DISTINCT config_hash FROM random_trials").fetchall():
        sources_map[r["config_hash"]].add("random")
    for r in conn.execute("SELECT DISTINCT config_hash FROM factorial_cells").fetchall():
        sources_map[r["config_hash"]].add("factorial")
    for r in conn.execute("SELECT DISTINCT config_hash FROM baselines").fetchall():
        sources_map[r["config_hash"]].add("baseline")

    placeholders = ",".join("?" for _ in years)
    rows = conn.execute(
        f"""
        SELECT config_hash, mode, year, net_pct, maxdd_pct, trades, win_pct,
               profit_factor, fees, long_n, short_n, sharpe
        FROM evaluations
        WHERE eval_stage='discovery' AND status='ok' AND abs(bps - ?) < 1e-9
              AND year IN ({placeholders})
        """,
        [float(bps), *[int(y) for y in years]],
    ).fetchall()

    by_cfg: Dict[str, Dict[int, sqlite3.Row]] = defaultdict(dict)
    mode_by_cfg: Dict[str, str] = {}
    for r in rows:
        h = r["config_hash"]
        by_cfg[h][int(r["year"])] = r
        mode_by_cfg[h] = r["mode"]

    now = _utc_now()
    out_rows: List[Tuple[Any, ...]] = []
    for cfg_hash in sorted(by_cfg.keys()):
        yr_map = by_cfg[cfg_hash]
        if not all(int(y) in yr_map for y in years):
            continue
        mode = mode_by_cfg[cfg_hash]
        trade_req = int(req_map.get(mode, 20))

        rets: List[float] = []
        dds: List[float] = []
        trs: List[float] = []
        finite_ok = True
        for y in years:
            row = yr_map[int(y)]
            rv = row["net_pct"]
            dv = row["maxdd_pct"]
            tv = row["trades"]
            if rv is None or dv is None or tv is None:
                finite_ok = False
            else:
                rets.append(float(rv))
                dds.append(abs(float(dv)))
                trs.append(float(tv))

        if finite_ok and len(rets) == len(years):
            median_ret: Optional[float] = float(statistics.median(rets))
            worst_ret: Optional[float] = float(min(rets))
            max_dd: Optional[float] = float(max(dds))
            min_trades: Optional[float] = float(min(trs))
            trade_ok = int(min_trades >= trade_req)
            pos_all = int(all(v > 0.0 for v in rets))
            dd_pen: Optional[float] = float(dd_penalty_weight * max_dd)
            raw_score: Optional[float] = float(
                median_weight * median_ret + worst_weight * worst_ret - dd_pen
            )
            score: Optional[float] = raw_score if trade_ok else None
            qual_elig = int(trade_ok and pos_all)
        else:
            median_ret = None
            worst_ret = None
            max_dd = None
            min_trades = None
            trade_ok = 0
            pos_all = 0
            dd_pen = None
            raw_score = None
            score = None
            qual_elig = 0

        r23 = yr_map.get(2023)
        r24 = yr_map.get(2024)
        srcs = ",".join(sorted(sources_map.get(cfg_hash, {"unknown"})))

        out_rows.append(
            (
                cfg_hash,
                "discovery",
                float(bps),
                mode,
                r23["net_pct"] if r23 else None,
                r24["net_pct"] if r24 else None,
                r23["maxdd_pct"] if r23 else None,
                r24["maxdd_pct"] if r24 else None,
                r23["trades"] if r23 else None,
                r24["trades"] if r24 else None,
                r23["win_pct"] if r23 else None,
                r24["win_pct"] if r24 else None,
                r23["profit_factor"] if r23 else None,
                r24["profit_factor"] if r24 else None,
                r23["fees"] if r23 else None,
                r24["fees"] if r24 else None,
                r23["long_n"] if r23 else None,
                r24["long_n"] if r24 else None,
                r23["short_n"] if r23 else None,
                r24["short_n"] if r24 else None,
                r23["sharpe"] if r23 else None,
                r24["sharpe"] if r24 else None,
                median_ret,
                worst_ret,
                max_dd,
                min_trades,
                trade_req,
                trade_ok,
                pos_all,
                dd_pen,
                raw_score,
                score,
                qual_elig,
                srcs,
                now,
            )
        )

    with conn:
        conn.execute(
            "DELETE FROM candidate_scores WHERE eval_stage='discovery' AND abs(bps - ?) < 1e-9",
            (float(bps),),
        )
        conn.executemany(
            """
            INSERT INTO candidate_scores(
                config_hash, eval_stage, bps, mode,
                ret_2023, ret_2024, dd_2023, dd_2024, trades_2023, trades_2024,
                win_2023, win_2024, pf_2023, pf_2024, fees_2023, fees_2024,
                long_2023, long_2024, short_2023, short_2024, sharpe_2023, sharpe_2024,
                median_ret, worst_ret, max_dd, min_trades, trade_req, trade_ok,
                positive_all_years, dd_penalty, raw_score, score, qualified_eligible,
                sources, updated_at
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
            """,
            out_rows,
        )
    return len(out_rows)


def _diff4(v00: Optional[float], v01: Optional[float], v10: Optional[float], v11: Optional[float]) -> Optional[float]:
    if v00 is None or v01 is None or v10 is None or v11 is None:
        return None
    return _finite_or_none((v11 - v01) - (v10 - v00))


def _main_a(v00: Optional[float], v01: Optional[float], v10: Optional[float], v11: Optional[float]) -> Optional[float]:
    if v00 is None or v01 is None or v10 is None or v11 is None:
        return None
    return _finite_or_none(0.5 * ((v10 - v00) + (v11 - v01)))


def _main_b(v00: Optional[float], v01: Optional[float], v10: Optional[float], v11: Optional[float]) -> Optional[float]:
    if v00 is None or v01 is None or v10 is None or v11 is None:
        return None
    return _finite_or_none(0.5 * ((v01 - v00) + (v11 - v10)))


def recompute_interactions(
    conn: sqlite3.Connection,
    *,
    years: Sequence[int] = DISCOVERY_YEARS_ALLOWED,
    bps: float = DISCOVERY_BPS_FIXED,
) -> int:
    cells = conn.execute(
        """
        SELECT pair_name, mode, context_idx, cell_label, config_hash
        FROM factorial_cells
        ORDER BY pair_name, mode, context_idx, cell_label
        """
    ).fetchall()
    if not cells:
        with conn:
            conn.execute("DELETE FROM interactions")
        return 0

    blocks: Dict[Tuple[str, str, int], Dict[str, str]] = defaultdict(dict)
    needed_hashes: Set[str] = set()
    for r in cells:
        key = (r["pair_name"], r["mode"], int(r["context_idx"]))
        blocks[key][r["cell_label"]] = r["config_hash"]
        needed_hashes.add(r["config_hash"])

    placeholders = ",".join("?" for _ in years)
    eval_rows = conn.execute(
        f"""
        SELECT config_hash, mode, year, net_pct, maxdd_pct, trades, profit_factor, sharpe
        FROM evaluations
        WHERE eval_stage='discovery' AND status='ok' AND abs(bps - ?) < 1e-9
              AND year IN ({placeholders})
        """,
        [float(bps), *[int(y) for y in years]],
    ).fetchall()

    eval_map: Dict[Tuple[str, str, int], sqlite3.Row] = {}
    for r in eval_rows:
        if r["config_hash"] in needed_hashes:
            eval_map[(r["config_hash"], r["mode"], int(r["year"]))] = r

    now = _utc_now()
    out_rows: List[Tuple[Any, ...]] = []
    for (pair_name, mode, ctx_idx) in sorted(blocks.keys()):
        label_map = blocks[(pair_name, mode, ctx_idx)]
        if not all(lbl in label_map for lbl in ("A0B0", "A0B1", "A1B0", "A1B1")):
            continue
        h00 = label_map["A0B0"]
        h01 = label_map["A0B1"]
        h10 = label_map["A1B0"]
        h11 = label_map["A1B1"]
        distinct = len({h00, h01, h10, h11})
        collapsed = 1 if distinct < 4 else 0

        for year in years:
            y = int(year)
            e00 = eval_map.get((h00, mode, y))
            e01 = eval_map.get((h01, mode, y))
            e10 = eval_map.get((h10, mode, y))
            e11 = eval_map.get((h11, mode, y))
            complete = int(all(e is not None for e in (e00, e01, e10, e11)))

            def _g(e: Optional[sqlite3.Row], col: str) -> Optional[float]:
                return None if e is None else _finite_or_none(e[col])

            r00, r01, r10, r11 = _g(e00, "net_pct"), _g(e01, "net_pct"), _g(e10, "net_pct"), _g(e11, "net_pct")
            d00, d01, d10, d11 = _g(e00, "maxdd_pct"), _g(e01, "maxdd_pct"), _g(e10, "maxdd_pct"), _g(e11, "maxdd_pct")
            t00, t01, t10, t11 = _g(e00, "trades"), _g(e01, "trades"), _g(e10, "trades"), _g(e11, "trades")
            p00, p01, p10, p11 = (
                _g(e00, "profit_factor"),
                _g(e01, "profit_factor"),
                _g(e10, "profit_factor"),
                _g(e11, "profit_factor"),
            )
            s00, s01, s10, s11 = _g(e00, "sharpe"), _g(e01, "sharpe"), _g(e10, "sharpe"), _g(e11, "sharpe")

            iid = f"{pair_name}|{mode}|ctx{ctx_idx:03d}|{y}|{float(bps):.4f}"
            out_rows.append(
                (
                    iid,
                    pair_name,
                    mode,
                    ctx_idx,
                    y,
                    float(bps),
                    distinct,
                    collapsed,
                    h00,
                    h01,
                    h10,
                    h11,
                    r00,
                    r01,
                    r10,
                    r11,
                    d00,
                    d01,
                    d10,
                    d11,
                    t00,
                    t01,
                    t10,
                    t11,
                    p00,
                    p01,
                    p10,
                    p11,
                    s00,
                    s01,
                    s10,
                    s11,
                    _diff4(r00, r01, r10, r11),
                    _diff4(d00, d01, d10, d11),
                    _diff4(t00, t01, t10, t11),
                    _diff4(p00, p01, p10, p11),
                    _diff4(s00, s01, s10, s11),
                    _main_a(r00, r01, r10, r11),
                    _main_b(r00, r01, r10, r11),
                    _main_a(d00, d01, d10, d11),
                    _main_b(d00, d01, d10, d11),
                    complete,
                    now,
                )
            )

    with conn:
        conn.execute("DELETE FROM interactions")
        conn.executemany(
            """
            INSERT INTO interactions(
                interaction_id, pair_name, mode, context_idx, year, bps,
                distinct_configs, collapsed_flag,
                a0b0_hash, a0b1_hash, a1b0_hash, a1b1_hash,
                ret_a0b0, ret_a0b1, ret_a1b0, ret_a1b1,
                dd_a0b0, dd_a0b1, dd_a1b0, dd_a1b1,
                tr_a0b0, tr_a0b1, tr_a1b0, tr_a1b1,
                pf_a0b0, pf_a0b1, pf_a1b0, pf_a1b1,
                sh_a0b0, sh_a0b1, sh_a1b0, sh_a1b1,
                did_ret, did_dd, did_trades, did_pf, did_sharpe,
                main_a_ret, main_b_ret, main_a_dd, main_b_dd,
                valid_complete, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            """,
            out_rows,
        )
    return len(out_rows)


# ---------------------------------------------------------------------------
# Diversity distance for freezing finalists
# ---------------------------------------------------------------------------


def _config_distance(c1: Mapping[str, Any], c2: Mapping[str, Any]) -> float:
    total = 0.0
    for name, kind, span in DIVERSITY_SPECS:
        v1 = c1[name]
        v2 = c2[name]
        if kind == "cat":
            total += 0.0 if v1 == v2 else 1.0
        else:
            total += min(1.0, abs(float(v1) - float(v2)) / span)
    return total / float(len(DIVERSITY_SPECS))


def _select_diverse(
    ordered_items: Sequence[Dict[str, Any]],
    k: int,
    min_dist: float,
    already_selected: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    chosen: List[Dict[str, Any]] = []
    chosen_hashes: Set[str] = {it["config_hash"] for it in already_selected}
    ref_cfgs: List[Dict[str, Any]] = [it["config"] for it in already_selected]

    for threshold in (min_dist, min_dist * 0.5, 0.0):
        for item in ordered_items:
            if len(chosen) >= k:
                break
            h = item["config_hash"]
            if h in chosen_hashes:
                continue
            if ref_cfgs:
                d_min = min(_config_distance(item["config"], rc) for rc in ref_cfgs)
            else:
                d_min = 1.0
            if d_min + 1e-12 >= threshold:
                picked = dict(item)
                picked["diversity_min_dist"] = round(float(d_min), 6)
                picked["diversity_threshold_used"] = round(float(threshold), 6)
                chosen.append(picked)
                chosen_hashes.add(h)
                ref_cfgs.append(item["config"])
        if len(chosen) >= k:
            break
    return chosen


# ---------------------------------------------------------------------------
# Report & CSV export builders
# ---------------------------------------------------------------------------


def _sign_stats(values: Sequence[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "pos": 0,
            "neg": 0,
            "zero": 0,
            "sign_consistency": None,
            "dominant_sign": "",
        }
    pos = sum(1 for v in vals if v > 1e-12)
    neg = sum(1 for v in vals if v < -1e-12)
    zero = len(vals) - pos - neg
    denom = pos + neg
    if denom == 0:
        cons = 0.0
        dom = "0"
    elif pos > neg:
        cons = pos / denom
        dom = "+"
    elif neg > pos:
        cons = neg / denom
        dom = "-"
    else:
        cons = 0.5
        dom = "tie"
    return {
        "n": len(vals),
        "mean": float(statistics.fmean(vals)),
        "median": float(statistics.median(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "min": float(min(vals)),
        "max": float(max(vals)),
        "pos": pos,
        "neg": neg,
        "zero": zero,
        "sign_consistency": float(cons),
        "dominant_sign": dom,
    }


def _export_coverage(conn: sqlite3.Connection, out_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    cfg_rows = conn.execute("SELECT config_hash, mode, config_json FROM configs").fetchall()
    cfg_map = {r["config_hash"]: json.loads(r["config_json"]) for r in cfg_rows}

    rnd_rows = conn.execute("SELECT mode, config_hash FROM random_trials").fetchall()
    fac_rows = conn.execute("SELECT pair_name, mode, config_hash FROM factorial_cells").fetchall()
    bsl_rows = conn.execute("SELECT mode, config_hash FROM baselines").fetchall()
    score_rows = conn.execute(
        "SELECT config_hash, mode, trade_ok, positive_all_years, qualified_eligible FROM candidate_scores WHERE eval_stage='discovery'"
    ).fetchall()
    eval_rows = conn.execute(
        "SELECT eval_stage, mode, year, bps, status, COUNT(*) AS cnt FROM evaluations GROUP BY eval_stage, mode, year, bps, status"
    ).fetchall()

    rnd_by_mode: Dict[str, int] = Counter(r["mode"] for r in rnd_rows)
    fac_by_mode: Dict[str, int] = Counter(r["mode"] for r in fac_rows)
    bsl_by_mode: Dict[str, int] = Counter(r["mode"] for r in bsl_rows)
    score_by_mode: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in score_rows:
        m = r["mode"]
        score_by_mode[m]["scored"] += 1
        if r["trade_ok"]:
            score_by_mode[m]["trade_ok"] += 1
        if r["positive_all_years"]:
            score_by_mode[m]["pos_all"] += 1
        if r["qualified_eligible"]:
            score_by_mode[m]["qual"] += 1

    eval_ok_by_mode: Dict[str, int] = Counter()
    eval_err_by_mode: Dict[str, int] = Counter()
    for r in eval_rows:
        if r["eval_stage"] == "discovery":
            if r["status"] == "ok":
                eval_ok_by_mode[r["mode"]] += int(r["cnt"])
            else:
                eval_err_by_mode[r["mode"]] += int(r["cnt"])

    for mode in MODES:
        rows.append(
            {
                "dimension_group": "mode",
                "mode": mode,
                "param_name": "",
                "param_value": "",
                "n_random_trials": rnd_by_mode[mode],
                "n_factorial_cells": fac_by_mode[mode],
                "n_baselines": bsl_by_mode[mode],
                "n_evals_ok": eval_ok_by_mode[mode],
                "n_evals_error": eval_err_by_mode[mode],
                "n_scored": score_by_mode[mode]["scored"],
                "n_trade_ok": score_by_mode[mode]["trade_ok"],
                "n_positive_all_years": score_by_mode[mode]["pos_all"],
                "n_qualified_eligible": score_by_mode[mode]["qual"],
                "share_of_mode_random": 1.0 if rnd_by_mode[mode] > 0 else 0.0,
            }
        )

    # Parameter value coverage across random trials per mode and overall.
    pv_rnd_counts: Dict[Tuple[str, str, str], int] = Counter()
    pv_rnd_all: Dict[Tuple[str, str], int] = Counter()
    for r in rnd_rows:
        mode = r["mode"]
        cfg = cfg_map[r["config_hash"]]
        for pname in PARAM_NAMES:
            pval = str(cfg[pname])
            pv_rnd_counts[(mode, pname, pval)] += 1
            pv_rnd_all[(pname, pval)] += 1

    total_rnd = max(len(rnd_rows), 1)
    for (pname, pval), cnt in sorted(pv_rnd_all.items(), key=lambda x: (x[0][0], x[0][1])):
        rows.append(
            {
                "dimension_group": "param_value_all_modes",
                "mode": "ALL",
                "param_name": pname,
                "param_value": pval,
                "n_random_trials": cnt,
                "n_factorial_cells": "",
                "n_baselines": "",
                "n_evals_ok": "",
                "n_evals_error": "",
                "n_scored": "",
                "n_trade_ok": "",
                "n_positive_all_years": "",
                "n_qualified_eligible": "",
                "share_of_mode_random": round(cnt / total_rnd, 6),
            }
        )
    for (mode, pname, pval), cnt in sorted(pv_rnd_counts.items()):
        denom = max(rnd_by_mode[mode], 1)
        rows.append(
            {
                "dimension_group": "param_value_by_mode",
                "mode": mode,
                "param_name": pname,
                "param_value": pval,
                "n_random_trials": cnt,
                "n_factorial_cells": "",
                "n_baselines": "",
                "n_evals_ok": "",
                "n_evals_error": "",
                "n_scored": "",
                "n_trade_ok": "",
                "n_positive_all_years": "",
                "n_qualified_eligible": "",
                "share_of_mode_random": round(cnt / denom, 6),
            }
        )

    # Factorial pair coverage.
    fac_pair_mode: Dict[Tuple[str, str], int] = Counter((r["pair_name"], r["mode"]) for r in fac_rows)
    for (pair_name, mode), cnt in sorted(fac_pair_mode.items()):
        rows.append(
            {
                "dimension_group": "factorial_pair",
                "mode": mode,
                "param_name": pair_name,
                "param_value": f"blocks={cnt // 4}",
                "n_random_trials": "",
                "n_factorial_cells": cnt,
                "n_baselines": "",
                "n_evals_ok": "",
                "n_evals_error": "",
                "n_scored": "",
                "n_trade_ok": "",
                "n_positive_all_years": "",
                "n_qualified_eligible": "",
                "share_of_mode_random": "",
            }
        )

    # Year/bps coverage by stage.
    for r in eval_rows:
        rows.append(
            {
                "dimension_group": "eval_stage_year_bps",
                "mode": r["mode"],
                "param_name": f"{r['eval_stage']}|{r['year']}|{r['bps']:g}bps",
                "param_value": r["status"],
                "n_random_trials": "",
                "n_factorial_cells": "",
                "n_baselines": "",
                "n_evals_ok": r["cnt"] if r["status"] == "ok" else 0,
                "n_evals_error": r["cnt"] if r["status"] != "ok" else 0,
                "n_scored": "",
                "n_trade_ok": "",
                "n_positive_all_years": "",
                "n_qualified_eligible": "",
                "share_of_mode_random": "",
            }
        )

    fieldnames = (
        "dimension_group",
        "mode",
        "param_name",
        "param_value",
        "n_random_trials",
        "n_factorial_cells",
        "n_baselines",
        "n_evals_ok",
        "n_evals_error",
        "n_scored",
        "n_trade_ok",
        "n_positive_all_years",
        "n_qualified_eligible",
        "share_of_mode_random",
    )
    _atomic_write_csv(out_dir / "coverage.csv", fieldnames, rows)
    return rows


def _export_interactions(conn: sqlite3.Connection, out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_db = conn.execute(
        "SELECT * FROM interactions ORDER BY pair_name, mode, context_idx, year, bps"
    ).fetchall()
    raw_rows: List[Dict[str, Any]] = []
    for r in raw_db:
        d = dict(r)
        d["sleeve"] = MODE_SPECS[d["mode"]]["sleeve"]
        raw_rows.append(d)

    raw_fields = (
        "interaction_id",
        "pair_name",
        "mode",
        "sleeve",
        "context_idx",
        "year",
        "bps",
        "distinct_configs",
        "collapsed_flag",
        "valid_complete",
        "a0b0_hash",
        "a0b1_hash",
        "a1b0_hash",
        "a1b1_hash",
        "ret_a0b0",
        "ret_a0b1",
        "ret_a1b0",
        "ret_a1b1",
        "dd_a0b0",
        "dd_a0b1",
        "dd_a1b0",
        "dd_a1b1",
        "tr_a0b0",
        "tr_a0b1",
        "tr_a1b0",
        "tr_a1b1",
        "pf_a0b0",
        "pf_a0b1",
        "pf_a1b0",
        "pf_a1b1",
        "sh_a0b0",
        "sh_a0b1",
        "sh_a1b0",
        "sh_a1b1",
        "did_ret",
        "did_dd",
        "did_trades",
        "did_pf",
        "did_sharpe",
        "main_a_ret",
        "main_b_ret",
        "main_a_dd",
        "main_b_dd",
    )
    _atomic_write_csv(out_dir / "interactions_raw.csv", raw_fields, raw_rows)

    # Build aggregations across 5 useful granularities.
    groups: Dict[Tuple[str, str, str, str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    year_median_ret: Dict[Tuple[str, str, str, int, float], Optional[float]] = {}

    for d in raw_rows:
        p = d["pair_name"]
        m = d["mode"]
        sl = d["sleeve"]
        yr = str(d["year"])
        bps = float(d["bps"])
        groups[("pair_mode_year", p, m, sl, yr, bps)].append(d)
        groups[("pair_sleeve_year", p, "ALL", sl, yr, bps)].append(d)
        groups[("pair_year", p, "ALL", "ALL", yr, bps)].append(d)
        groups[("pair_mode_all_years", p, m, sl, "ALL", bps)].append(d)
        groups[("pair_sleeve_all_years", p, "ALL", sl, "ALL", bps)].append(d)
        groups[("pair_all_years", p, "ALL", "ALL", "ALL", bps)].append(d)

    for key, items in groups.items():
        glevel, p, m, sl, yr, bps = key
        if yr in ("2023", "2024"):
            st = _sign_stats([x["did_ret"] for x in items if x["valid_complete"]])
            year_median_ret[(glevel, p, m if m != "ALL" else sl, int(yr), bps)] = st["median"]

    def _mean_col(items: Sequence[Dict[str, Any]], col: str) -> Optional[float]:
        vals = [float(x[col]) for x in items if x["valid_complete"] and x[col] is not None and math.isfinite(float(x[col]))]
        return float(statistics.fmean(vals)) if vals else None

    agg_rows: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        glevel, p, m, sl, yr, bps = key
        items = groups[key]
        complete_items = [x for x in items if x["valid_complete"]]
        ret_st = _sign_stats([x["did_ret"] for x in complete_items])
        dd_st = _sign_stats([x["did_dd"] for x in complete_items])
        sh_st = _sign_stats([x["did_sharpe"] for x in complete_items])
        tr_st = _sign_stats([x["did_trades"] for x in complete_items])
        pf_st = _sign_stats([x["did_pf"] for x in complete_items])
        ma_st = _sign_stats([x["main_a_ret"] for x in complete_items])
        mb_st = _sign_stats([x["main_b_ret"] for x in complete_items])

        year_sign_match = ""
        if yr == "ALL":
            if glevel == "pair_mode_all_years":
                m23 = year_median_ret.get(("pair_mode_year", p, m, 2023, bps))
                m24 = year_median_ret.get(("pair_mode_year", p, m, 2024, bps))
            elif glevel == "pair_sleeve_all_years":
                m23 = year_median_ret.get(("pair_sleeve_year", p, sl, 2023, bps))
                m24 = year_median_ret.get(("pair_sleeve_year", p, sl, 2024, bps))
            else:
                m23 = year_median_ret.get(("pair_year", p, "ALL", 2023, bps))
                m24 = year_median_ret.get(("pair_year", p, "ALL", 2024, bps))
            if m23 is not None and m24 is not None:
                if abs(m23) <= 1e-12 or abs(m24) <= 1e-12:
                    year_sign_match = "zero"
                elif (m23 > 0 and m24 > 0) or (m23 < 0 and m24 < 0):
                    year_sign_match = "match"
                else:
                    year_sign_match = "flip"

        agg_rows.append(
            {
                "group_level": glevel,
                "pair_name": p,
                "mode": m,
                "sleeve": sl,
                "year": yr,
                "bps": bps,
                "n_blocks": len(items),
                "n_complete": len(complete_items),
                "n_collapsed": sum(int(x["collapsed_flag"]) for x in items),
                "did_ret_mean": ret_st["mean"],
                "did_ret_median": ret_st["median"],
                "did_ret_std": ret_st["std"],
                "did_ret_min": ret_st["min"],
                "did_ret_max": ret_st["max"],
                "did_ret_pos": ret_st["pos"],
                "did_ret_neg": ret_st["neg"],
                "did_ret_zero": ret_st["zero"],
                "did_ret_sign_consistency": ret_st["sign_consistency"],
                "did_ret_dominant_sign": ret_st["dominant_sign"],
                "did_dd_mean": dd_st["mean"],
                "did_dd_median": dd_st["median"],
                "did_dd_sign_consistency": dd_st["sign_consistency"],
                "did_dd_dominant_sign": dd_st["dominant_sign"],
                "did_trades_mean": tr_st["mean"],
                "did_pf_median": pf_st["median"],
                "did_sharpe_mean": sh_st["mean"],
                "did_sharpe_median": sh_st["median"],
                "did_sharpe_sign_consistency": sh_st["sign_consistency"],
                "main_a_ret_mean": ma_st["mean"],
                "main_a_ret_sign_consistency": ma_st["sign_consistency"],
                "main_b_ret_mean": mb_st["mean"],
                "main_b_ret_sign_consistency": mb_st["sign_consistency"],
                "year_sign_match": year_sign_match,
                "mean_ret_a0b0": _mean_col(complete_items, "ret_a0b0"),
                "mean_ret_a0b1": _mean_col(complete_items, "ret_a0b1"),
                "mean_ret_a1b0": _mean_col(complete_items, "ret_a1b0"),
                "mean_ret_a1b1": _mean_col(complete_items, "ret_a1b1"),
                "mean_dd_a0b0": _mean_col(complete_items, "dd_a0b0"),
                "mean_dd_a0b1": _mean_col(complete_items, "dd_a0b1"),
                "mean_dd_a1b0": _mean_col(complete_items, "dd_a1b0"),
                "mean_dd_a1b1": _mean_col(complete_items, "dd_a1b1"),
            }
        )

    agg_fields = (
        "group_level",
        "pair_name",
        "mode",
        "sleeve",
        "year",
        "bps",
        "n_blocks",
        "n_complete",
        "n_collapsed",
        "did_ret_mean",
        "did_ret_median",
        "did_ret_std",
        "did_ret_min",
        "did_ret_max",
        "did_ret_pos",
        "did_ret_neg",
        "did_ret_zero",
        "did_ret_sign_consistency",
        "did_ret_dominant_sign",
        "did_dd_mean",
        "did_dd_median",
        "did_dd_sign_consistency",
        "did_dd_dominant_sign",
        "did_trades_mean",
        "did_pf_median",
        "did_sharpe_mean",
        "did_sharpe_median",
        "did_sharpe_sign_consistency",
        "main_a_ret_mean",
        "main_a_ret_sign_consistency",
        "main_b_ret_mean",
        "main_b_ret_sign_consistency",
        "year_sign_match",
        "mean_ret_a0b0",
        "mean_ret_a0b1",
        "mean_ret_a1b0",
        "mean_ret_a1b1",
        "mean_dd_a0b0",
        "mean_dd_a0b1",
        "mean_dd_a1b0",
        "mean_dd_a1b1",
    )
    _atomic_write_csv(out_dir / "interactions.csv", agg_fields, agg_rows)
    return raw_rows, agg_rows


def _export_leaderboard(
    conn: sqlite3.Connection,
    out_dir: Path,
    frozen: Optional[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    role_by_hash: Dict[str, str] = {}
    if frozen is not None:
        for c in frozen.get("candidates", []):
            role_by_hash[c["config_hash"]] = c["role"]
        for b in frozen.get("baselines", []):
            prev = role_by_hash.get(b["config_hash"])
            role_by_hash[b["config_hash"]] = f"{prev}+baseline" if prev else "baseline"

    bsl_labels_by_hash: Dict[str, List[str]] = defaultdict(list)
    for r in conn.execute("SELECT baseline_label, config_hash FROM baselines").fetchall():
        bsl_labels_by_hash[r["config_hash"]].append(r["baseline_label"])

    db_rows = conn.execute(
        """
        SELECT cs.*, c.config_json, c.tf, c.intraday, c.universe
        FROM candidate_scores cs
        JOIN configs c ON c.config_hash = cs.config_hash
        WHERE cs.eval_stage = 'discovery'
        """
    ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in db_rows:
        d = dict(r)
        cfg = json.loads(d.pop("config_json"))
        d["freeze_role"] = role_by_hash.get(d["config_hash"], "")
        d["baseline_labels"] = ",".join(sorted(bsl_labels_by_hash.get(d["config_hash"], ())))
        for pname in PARAM_NAMES:
            d[pname] = cfg[pname]
        items.append(d)

    def _sort_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        sc = row["score"]
        rsc = row["raw_score"]
        return (
            row["mode"],
            -int(row["qualified_eligible"]),
            0 if sc is not None else 1,
            -(sc if sc is not None else -1e18),
            0 if rsc is not None else 1,
            -(rsc if rsc is not None else -1e18),
            row["config_hash"],
        )

    items.sort(key=_sort_key)

    best_comparable_by_mode: Dict[str, Dict[str, Any]] = {}
    for row in items:
        m = row["mode"]
        if m not in best_comparable_by_mode and row["trade_ok"]:
            best_comparable_by_mode[m] = row
            row["is_mode_best_comparable"] = 1
        else:
            row["is_mode_best_comparable"] = 0

    for mode in MODES:
        if mode not in best_comparable_by_mode:
            for row in items:
                if row["mode"] == mode:
                    best_comparable_by_mode[mode] = row
                    row["is_mode_best_comparable"] = 1
                    break

    fieldnames = (
        "mode",
        "tf",
        "intraday",
        "universe",
        "qualified_eligible",
        "trade_ok",
        "positive_all_years",
        "score",
        "raw_score",
        "median_ret",
        "worst_ret",
        "max_dd",
        "dd_penalty",
        "min_trades",
        "trade_req",
        "ret_2023",
        "ret_2024",
        "dd_2023",
        "dd_2024",
        "trades_2023",
        "trades_2024",
        "win_2023",
        "win_2024",
        "pf_2023",
        "pf_2024",
        "fees_2023",
        "fees_2024",
        "long_2023",
        "long_2024",
        "short_2023",
        "short_2024",
        "sharpe_2023",
        "sharpe_2024",
        "freeze_role",
        "is_mode_best_comparable",
        "baseline_labels",
        "sources",
        "config_hash",
        *PARAM_NAMES,
    )
    _atomic_write_csv(out_dir / "leaderboard.csv", fieldnames, items)
    return items, best_comparable_by_mode


def _export_candidates(
    out_dir: Path,
    frozen: Mapping[str, Any],
    best_comparable_by_mode: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for entry in list(frozen.get("candidates", [])) + list(frozen.get("baselines", [])):
        disc = entry.get("discovery_summary", {})
        cfg = entry["config"]
        best_h = best_comparable_by_mode.get(entry["mode"], {}).get("config_hash")
        row: Dict[str, Any] = {
            "freeze_id": entry["freeze_id"],
            "role": entry["role"],
            "qualified": int(bool(entry.get("qualified", False))),
            "diagnostic_reason": entry.get("diagnostic_reason", ""),
            "baseline_label": entry.get("baseline_label", ""),
            "config_source": entry.get("config_source", ""),
            "mode": entry["mode"],
            "tf": entry["tf"],
            "intraday": int(bool(entry["intraday"])),
            "universe": entry["universe"],
            "rank_in_mode": entry.get("rank_in_mode", ""),
            "diversity_min_dist": entry.get("diversity_min_dist", ""),
            "is_mode_best_comparable": int(best_h == entry["config_hash"]),
            "score": disc.get("score"),
            "raw_score": disc.get("raw_score"),
            "median_ret": disc.get("median_ret"),
            "worst_ret": disc.get("worst_ret"),
            "max_dd": disc.get("max_dd"),
            "min_trades": disc.get("min_trades"),
            "trade_req": disc.get("trade_req"),
            "trade_ok": disc.get("trade_ok"),
            "positive_all_years": disc.get("positive_all_years"),
            "ret_2023": disc.get("ret_2023"),
            "ret_2024": disc.get("ret_2024"),
            "dd_2023": disc.get("dd_2023"),
            "dd_2024": disc.get("dd_2024"),
            "trades_2023": disc.get("trades_2023"),
            "trades_2024": disc.get("trades_2024"),
            "pf_2023": disc.get("pf_2023"),
            "pf_2024": disc.get("pf_2024"),
            "sharpe_2023": disc.get("sharpe_2023"),
            "sharpe_2024": disc.get("sharpe_2024"),
            "config_hash": entry["config_hash"],
            "frozen_signature": frozen["signature"],
        }
        for pname in PARAM_NAMES:
            row[pname] = cfg[pname]
        rows.append(row)

    fieldnames = (
        "freeze_id",
        "role",
        "qualified",
        "diagnostic_reason",
        "baseline_label",
        "config_source",
        "mode",
        "tf",
        "intraday",
        "universe",
        "rank_in_mode",
        "diversity_min_dist",
        "is_mode_best_comparable",
        "score",
        "raw_score",
        "median_ret",
        "worst_ret",
        "max_dd",
        "min_trades",
        "trade_req",
        "trade_ok",
        "positive_all_years",
        "ret_2023",
        "ret_2024",
        "dd_2023",
        "dd_2024",
        "trades_2023",
        "trades_2024",
        "pf_2023",
        "pf_2024",
        "sharpe_2023",
        "sharpe_2024",
        "config_hash",
        "frozen_signature",
        *PARAM_NAMES,
    )
    _atomic_write_csv(out_dir / "candidates.csv", fieldnames, rows)
    return rows


def _export_validation(
    conn: sqlite3.Connection,
    out_dir: Path,
    frozen: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    eval_rows = conn.execute(
        """
        SELECT * FROM evaluations
        WHERE eval_stage IN ('validate', 'replay')
        ORDER BY eval_stage, year, bps, mode, config_hash
        """
    ).fetchall()
    if not eval_rows:
        return []

    by_hash_evals: Dict[str, List[sqlite3.Row]] = defaultdict(list)
    for r in eval_rows:
        by_hash_evals[r["config_hash"]].append(r)

    rows: List[Dict[str, Any]] = []
    for entry in list(frozen.get("candidates", [])) + list(frozen.get("baselines", [])):
        h = entry["config_hash"]
        disc = entry.get("discovery_summary", {})
        cfg = entry["config"]
        d_med = _finite_or_none(disc.get("median_ret"))
        d_worst = _finite_or_none(disc.get("worst_ret"))
        d_dd = _finite_or_none(disc.get("max_dd"))

        for ev in by_hash_evals.get(h, []):
            net_pct = _finite_or_none(ev["net_pct"])
            maxdd = _finite_or_none(ev["maxdd_pct"])
            dd_ratio = None
            if maxdd is not None and d_dd is not None and d_dd > 1e-9:
                dd_ratio = abs(maxdd) / abs(d_dd)
            ret_delta_worst = None
            if net_pct is not None and d_worst is not None:
                ret_delta_worst = net_pct - d_worst

            row: Dict[str, Any] = {
                "freeze_id": entry["freeze_id"],
                "role": entry["role"],
                "qualified": int(bool(entry.get("qualified", False))),
                "baseline_label": entry.get("baseline_label", ""),
                "mode": entry["mode"],
                "tf": entry["tf"],
                "intraday": int(bool(entry["intraday"])),
                "universe": entry["universe"],
                "eval_stage": ev["eval_stage"],
                "year": ev["year"],
                "bps": ev["bps"],
                "status": ev["status"],
                "net_pct": net_pct,
                "maxdd_pct": maxdd,
                "trades": ev["trades"],
                "win_pct": ev["win_pct"],
                "profit_factor": ev["profit_factor"],
                "fees": ev["fees"],
                "long_n": ev["long_n"],
                "short_n": ev["short_n"],
                "sharpe": ev["sharpe"],
                "positive_return": "" if net_pct is None else int(net_pct > 0.0),
                "equity_start": ev["equity_start"],
                "equity_end": ev["equity_end"],
                "equity_len": ev["equity_len"],
                "discovery_score": disc.get("score"),
                "discovery_median_ret": d_med,
                "discovery_worst_ret": d_worst,
                "discovery_max_dd": d_dd,
                "dd_ratio_vs_disc": dd_ratio,
                "ret_minus_disc_worst": ret_delta_worst,
                "error_text": ev["error_text"] or "",
                "config_hash": h,
                "frozen_signature": frozen["signature"],
            }
            for pname in PARAM_NAMES:
                row[pname] = cfg[pname]
            rows.append(row)

    fieldnames = (
        "freeze_id",
        "role",
        "qualified",
        "baseline_label",
        "mode",
        "tf",
        "intraday",
        "universe",
        "eval_stage",
        "year",
        "bps",
        "status",
        "net_pct",
        "maxdd_pct",
        "trades",
        "win_pct",
        "profit_factor",
        "fees",
        "long_n",
        "short_n",
        "sharpe",
        "positive_return",
        "equity_start",
        "equity_end",
        "equity_len",
        "discovery_score",
        "discovery_median_ret",
        "discovery_worst_ret",
        "discovery_max_dd",
        "dd_ratio_vs_disc",
        "ret_minus_disc_worst",
        "error_text",
        "config_hash",
        "frozen_signature",
        *PARAM_NAMES,
    )
    _atomic_write_csv(out_dir / "validation.csv", fieldnames, rows)
    return rows


def _generate_reports(
    conn: sqlite3.Connection,
    out_dir: Path,
    *,
    frozen_path: Optional[Path],
    recompute: bool,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if recompute:
        req_map = _min_trades_map(args.min_trades)
        recompute_candidate_scores(
            conn,
            years=DISCOVERY_YEARS_ALLOWED,
            bps=DISCOVERY_BPS_FIXED,
            median_weight=args.median_weight,
            worst_weight=args.worst_weight,
            dd_penalty_weight=args.dd_penalty,
            min_trades_by_mode=req_map,
        )
        recompute_interactions(conn, years=DISCOVERY_YEARS_ALLOWED, bps=DISCOVERY_BPS_FIXED)

    frozen: Optional[Dict[str, Any]] = None
    if frozen_path is not None and frozen_path.exists():
        frozen = verify_frozen_manifest(frozen_path)

    _export_coverage(conn, out_dir)
    raw_inter, agg_inter = _export_interactions(conn, out_dir)
    lb_rows, best_comp = _export_leaderboard(conn, out_dir, frozen)
    cand_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    if frozen is not None:
        cand_rows = _export_candidates(out_dir, frozen, best_comp)
        val_rows = _export_validation(conn, out_dir, frozen)

    best_summary: Dict[str, Any] = {}
    for m, row in sorted(best_comp.items()):
        best_summary[m] = {
            "label": "baseline_discovery_best_comparable",
            "config_hash": row["config_hash"],
            "score": row["score"],
            "raw_score": row["raw_score"],
            "median_ret": row["median_ret"],
            "worst_ret": row["worst_ret"],
            "max_dd": row["max_dd"],
            "min_trades": row["min_trades"],
            "trade_ok": row["trade_ok"],
            "positive_all_years": row["positive_all_years"],
        }

    top_interactions = sorted(
        [
            r
            for r in agg_inter
            if r["group_level"] == "pair_all_years"
            and r["did_ret_sign_consistency"] is not None
            and r["n_complete"] > 0
        ],
        key=lambda x: (
            -float(x["did_ret_sign_consistency"]),
            -abs(float(x["did_ret_median"] or 0.0)),
            x["pair_name"],
        ),
    )[:10]

    summary: Dict[str, Any] = {
        "generated_at": _utc_now(),
        "command": shlex.join(sys.argv),
        "run_kind": _get_meta(conn, "run_kind"),
        "seed": _get_meta(conn, "seed"),
        "universe_size": _get_meta(conn, "universe_size"),
        "counts": {
            "configs": int(conn.execute("SELECT COUNT(*) FROM configs").fetchone()[0]),
            "random_trials": int(conn.execute("SELECT COUNT(*) FROM random_trials").fetchone()[0]),
            "factorial_cells": int(conn.execute("SELECT COUNT(*) FROM factorial_cells").fetchone()[0]),
            "baselines": int(conn.execute("SELECT COUNT(*) FROM baselines").fetchone()[0]),
            "evaluations_ok": int(
                conn.execute("SELECT COUNT(*) FROM evaluations WHERE status='ok'").fetchone()[0]
            ),
            "evaluations_error": int(
                conn.execute("SELECT COUNT(*) FROM evaluations WHERE status='error'").fetchone()[0]
            ),
            "scored_configs": len(lb_rows),
            "interaction_raw_rows": len(raw_inter),
            "interaction_collapsed_blocks": sum(int(r["collapsed_flag"]) for r in raw_inter),
            "frozen_entries": len(cand_rows),
            "validation_or_replay_rows": len(val_rows),
        },
        "best_comparable_discovery_by_mode": best_summary,
        "top_interactions_all_years": [
            {
                "pair_name": r["pair_name"],
                "n_complete": r["n_complete"],
                "n_collapsed": r["n_collapsed"],
                "did_ret_median": r["did_ret_median"],
                "did_ret_sign_consistency": r["did_ret_sign_consistency"],
                "did_ret_dominant_sign": r["did_ret_dominant_sign"],
                "year_sign_match": r["year_sign_match"],
                "did_dd_median": r["did_dd_median"],
            }
            for r in top_interactions
        ],
    }
    if frozen is not None:
        summary["frozen_signature"] = frozen["signature"]
        summary["frozen_qualified_count"] = sum(
            1 for c in frozen.get("candidates", []) if c.get("qualified")
        )
        summary["frozen_diagnostic_count"] = sum(
            1 for c in frozen.get("candidates", []) if not c.get("qualified")
        )
        summary["frozen_baseline_count"] = len(frozen.get("baselines", []))

    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------


def _resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    out_dir = Path(args.out)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache")
    frozen_path = Path(args.frozen) if args.frozen else (out_dir / "frozen.json")
    main_db = Path(args.db) if (args.db and args.stage != "pilot") else (out_dir / "joint_runs.db")
    pilot_dir = out_dir / "pilot"
    pilot_db = Path(args.db) if (args.db and args.stage == "pilot") else (pilot_dir / "pilot.db")
    return {
        "out_dir": out_dir,
        "data_dir": data_dir,
        "cache_dir": cache_dir,
        "frozen_path": frozen_path,
        "main_db": main_db,
        "pilot_dir": pilot_dir,
        "pilot_db": pilot_db,
    }


def stage_prepare(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    scope = args.prepare_scope
    data_dir = paths["data_dir"]
    cache_dir = paths["cache_dir"]
    universe_size = int(args.universe_size)
    if universe_size < 1 or universe_size > MAX_UNIVERSE_DEFAULT:
        raise ValueError(f"--universe-size must be in [1, {MAX_UNIVERSE_DEFAULT}]; got {universe_size}")

    frozen_sig: Optional[str] = None
    if scope == "discovery":
        years = list(DISCOVERY_YEARS_ALLOWED)
    elif scope == "validate":
        frozen = verify_frozen_manifest(paths["frozen_path"])
        frozen_sig = frozen["signature"]
        max_u_needed = max(
            [int(e["universe"]) for e in list(frozen.get("candidates", [])) + list(frozen.get("baselines", []))]
            or [universe_size]
        )
        if universe_size < max_u_needed:
            raise RuntimeError(
                f"Frozen list requires universe up to {max_u_needed}, but --universe-size={universe_size}."
            )
        years = [VALIDATION_YEAR]
    elif scope == "replay":
        frozen = verify_frozen_manifest(paths["frozen_path"])
        frozen_sig = frozen["signature"]
        if not paths["main_db"].exists():
            raise RuntimeError(
                f"Cannot prepare replay (2026) data: main DB {paths['main_db']} not found; run validation first."
            )
        conn = _connect_db(paths["main_db"])
        try:
            ok, missing = _verify_validation_complete(conn, frozen, args.validation_bps)
        finally:
            conn.close()
        if not ok:
            preview = "; ".join(missing[:5])
            raise RuntimeError(
                f"Cannot prepare replay (2026) data before 2025 validation completes "
                f"({len(missing)} missing: {preview})."
            )
        max_u_needed = max(
            [int(e["universe"]) for e in list(frozen.get("candidates", [])) + list(frozen.get("baselines", []))]
            or [universe_size]
        )
        if universe_size < max_u_needed:
            raise RuntimeError(
                f"Frozen list requires universe up to {max_u_needed}, but --universe-size={universe_size}."
            )
        years = [REPLAY_YEAR]
    else:
        raise ValueError(f"Unsupported prepare scope: {scope}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[prepare] scope={scope} years={years} universe_size={universe_size} "
        f"data_dir={data_dir} cache_dir={cache_dir}",
        flush=True,
    )
    t0 = time.perf_counter()
    prepare(str(data_dir), str(cache_dir), years, universe_size)

    # Verify all required (year, tf) pairs can be loaded cleanly.
    tfs = sorted({MODE_SPECS[m]["tf"] for m in MODES})
    for yr in years:
        for tf in tfs:
            arrs = load_market(str(cache_dir), int(yr), tf)
            if not isinstance(arrs, tuple) or len(arrs) == 0:
                raise RuntimeError(f"load_market({yr}, {tf!r}) returned invalid tuple.")

    manifest = {
        "scope": scope,
        "years": years,
        "tfs": tfs,
        "universe_size": universe_size,
        "data_dir": str(data_dir),
        "cache_dir": str(cache_dir),
        "frozen_signature": frozen_sig,
        "prepared_at": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "command": shlex.join(sys.argv),
    }
    _atomic_write_json(cache_dir / f"prepare_manifest_{scope}.json", manifest)
    print(
        f"[prepare] Done scope={scope} years={years} in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )


def _populate_discovery_plan(
    conn: sqlite3.Connection,
    *,
    seed: int,
    trials: int,
    contexts: int,
    contexts_scope: str,
    universe_size: int,
    baseline_json: Optional[Path],
) -> Tuple[int, int, int]:
    now = _utc_now()
    existing_trial_max_row = conn.execute("SELECT COUNT(*) FROM random_trials").fetchone()
    existing_trial_set = {
        int(r["trial_idx"]) for r in conn.execute("SELECT trial_idx FROM random_trials").fetchall()
    }

    new_trials: List[Tuple[Any, ...]] = []
    new_cfgs: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    for idx in range(int(trials)):
        if idx in existing_trial_set:
            continue
        mode, raw_cfg, canon_cfg, changed = sample_random_trial(seed, idx, max_universe=universe_size)
        cfg_hash = compute_config_hash(mode, canon_cfg)
        new_cfgs[cfg_hash] = (mode, canon_cfg)
        new_trials.append(
            (idx, mode, cfg_hash, _canonical_json(raw_cfg), int(changed), int(seed), now)
        )

    existing_cells = {
        r["cell_id"] for r in conn.execute("SELECT cell_id FROM factorial_cells").fetchall()
    }
    new_cells: List[Tuple[Any, ...]] = []
    for plan in FACTOR_PLANS:
        n_modes = len(plan.modes)
        if contexts_scope == "per_pair_mode":
            mode_ctx_pairs = [(m, c) for m in plan.modes for c in range(int(contexts))]
        else:
            mode_ctx_pairs = [
                (plan.modes[i % n_modes], i // n_modes) for i in range(int(contexts))
            ]
        for mode, ctx_idx in mode_ctx_pairs:
            # Fast skip if all 4 cells already stored.
            prefix = f"{plan.pair_name}|{mode}|ctx{ctx_idx:03d}|"
            if all(f"{prefix}{lbl}" in existing_cells for lbl in ("A0B0", "A0B1", "A1B0", "A1B1")):
                continue
            block_cells = build_factorial_block(seed, plan, mode, ctx_idx, max_universe=universe_size)
            for cell in block_cells:
                if cell["cell_id"] in existing_cells:
                    continue
                cfg_hash = cell["config_hash"]
                new_cfgs[cfg_hash] = (cell["mode"], cell["canon_config"])
                new_cells.append(
                    (
                        cell["cell_id"],
                        cell["pair_name"],
                        cell["factor_a"],
                        cell["factor_b"],
                        cell["mode"],
                        cell["context_idx"],
                        cell["cell_label"],
                        cell["a_level"],
                        cell["b_level"],
                        cell["a_value_json"],
                        cell["b_value_json"],
                        cfg_hash,
                        _canonical_json(cell["raw_config"]),
                        cell["background_json"],
                        int(seed),
                        now,
                    )
                )

    baselines = load_baselines(baseline_json, max_universe=universe_size)
    existing_bsl = {
        r["baseline_label"]: r["config_hash"]
        for r in conn.execute("SELECT baseline_label, config_hash FROM baselines").fetchall()
    }
    new_bsl: List[Tuple[Any, ...]] = []
    for b in baselines:
        lbl = b["baseline_label"]
        if lbl in existing_bsl:
            if existing_bsl[lbl] != b["config_hash"]:
                raise RuntimeError(
                    f"Baseline {lbl!r} already recorded with hash {existing_bsl[lbl]}, "
                    f"cannot replace with {b['config_hash']}."
                )
            continue
        new_cfgs[b["config_hash"]] = (b["mode"], b["canon_config"])
        new_bsl.append(
            (
                lbl,
                b["mode"],
                b["config_hash"],
                _canonical_json(b["raw_config"]),
                b["description"],
                b["config_source"],
                now,
            )
        )

    with conn:
        for cfg_hash, (mode, canon_cfg) in new_cfgs.items():
            _upsert_config(conn, mode, canon_cfg, cfg_hash)
        if new_trials:
            conn.executemany(
                """
                INSERT OR IGNORE INTO random_trials(
                    trial_idx, mode, config_hash, raw_config_json, canonical_changed, seed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                new_trials,
            )
        if new_cells:
            conn.executemany(
                """
                INSERT OR IGNORE INTO factorial_cells(
                    cell_id, pair_name, factor_a, factor_b, mode, context_idx, cell_label,
                    a_level, b_level, a_value_json, b_value_json, config_hash, raw_config_json,
                    background_json, seed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                new_cells,
            )
        if new_bsl:
            conn.executemany(
                """
                INSERT OR IGNORE INTO baselines(
                    baseline_label, mode, config_hash, raw_config_json, description, config_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                new_bsl,
            )

    prev_cnt = int(existing_trial_max_row[0])
    print(
        f"[plan] random_trials={prev_cnt + len(new_trials)} (+{len(new_trials)} new) | "
        f"factorial_cells_new={len(new_cells)} | baselines_new={len(new_bsl)} | "
        f"new_unique_configs={len(new_cfgs)}",
        flush=True,
    )
    return len(new_trials), len(new_cells), len(new_bsl)


def _run_discovery_like(
    args: argparse.Namespace,
    paths: Mapping[str, Path],
    *,
    is_pilot: bool,
) -> None:
    if tuple(sorted(set(args.discovery_years))) != DISCOVERY_YEARS_ALLOWED:
        raise ValueError(
            f"Discovery/pilot years are strictly restricted to {list(DISCOVERY_YEARS_ALLOWED)}; "
            f"got {args.discovery_years}."
        )
    if abs(float(args.discovery_bps) - DISCOVERY_BPS_FIXED) > 1e-9:
        raise ValueError(
            f"Discovery/pilot cost is strictly fixed at {DISCOVERY_BPS_FIXED} bps; got {args.discovery_bps}."
        )

    out_dir = paths["pilot_dir"] if is_pilot else paths["out_dir"]
    db_path = paths["pilot_db"] if is_pilot else paths["main_db"]
    run_kind = "pilot" if is_pilot else "main"
    trials = int(args.pilot_trials if is_pilot else args.trials)
    contexts = int(args.pilot_contexts if is_pilot else args.contexts)
    if not is_pilot and contexts < 8:
        raise ValueError(f"Main discovery requires --contexts >= 8 per factorial pair; got {contexts}.")
    if contexts < 1:
        raise ValueError(f"contexts must be >= 1; got {contexts}.")

    _check_prepare_manifest(
        paths["cache_dir"],
        "discovery",
        required_universe_size=int(args.universe_size),
    )

    conn = _connect_db(db_path)
    try:
        _init_db(
            conn,
            run_kind=run_kind,
            seed=int(args.seed),
            universe_size=int(args.universe_size),
        )
        _set_meta(conn, "last_discovery_command", shlex.join(sys.argv))

        _populate_discovery_plan(
            conn,
            seed=int(args.seed),
            trials=trials,
            contexts=contexts,
            contexts_scope=args.contexts_scope,
            universe_size=int(args.universe_size),
            baseline_json=Path(args.baseline_json) if args.baseline_json else None,
        )

        # Build deduplicated pending work list across all planned random + factorial + baseline configs.
        cfg_rows = conn.execute(
            """
            SELECT DISTINCT c.config_hash, c.mode, c.tf, c.intraday, c.config_json
            FROM configs c
            WHERE EXISTS (SELECT 1 FROM random_trials rt WHERE rt.config_hash = c.config_hash)
               OR EXISTS (SELECT 1 FROM factorial_cells fc WHERE fc.config_hash = c.config_hash)
               OR EXISTS (SELECT 1 FROM baselines b WHERE b.config_hash = c.config_hash)
            ORDER BY c.mode, c.config_hash
            """
        ).fetchall()

        completed = _get_completed_work_ids(conn, "discovery")
        tasks: List[EvalTask] = []
        skipped = 0
        for yr in DISCOVERY_YEARS_ALLOWED:
            for r in cfg_rows:
                wid = compute_work_id("discovery", r["mode"], yr, DISCOVERY_BPS_FIXED, r["config_hash"])
                if wid in completed:
                    skipped += 1
                    continue
                cfg = json.loads(r["config_json"])
                tasks.append(
                    EvalTask(
                        work_id=wid,
                        eval_stage="discovery",
                        config_hash=r["config_hash"],
                        mode=r["mode"],
                        tf=r["tf"],
                        intraday=bool(r["intraday"]),
                        year=int(yr),
                        bps=DISCOVERY_BPS_FIXED,
                        param_array=config_to_param_array(cfg),
                    )
                )

        ok_n, err_n = _execute_tasks(
            conn,
            tasks,
            cache_dir=paths["cache_dir"],
            workers=max(1, int(args.workers)),
            batch_size=max(1, int(args.batch_size)),
            progress_every=max(1, int(args.progress_every)),
            label=run_kind,
            already_skipped=skipped,
        )
        print(f"[{run_kind}] Execution complete: ok={ok_n} err={err_n} skipped={skipped}.", flush=True)

        summary = _generate_reports(
            conn,
            out_dir,
            frozen_path=None if is_pilot else paths["frozen_path"],
            recompute=True,
            args=args,
        )
        print(
            f"[{run_kind}] Reports exported to {out_dir} | "
            f"scored={summary['counts']['scored_configs']} "
            f"collapsed_blocks={summary['counts']['interaction_collapsed_blocks']}",
            flush=True,
        )
    finally:
        conn.close()


def stage_freeze(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    if not paths["main_db"].exists():
        raise FileNotFoundError(f"Main DB not found: {paths['main_db']}. Run 'discover' first.")
    frozen_path = paths["frozen_path"]

    conn = _connect_db(paths["main_db"])
    try:
        has_val = int(
            conn.execute("SELECT COUNT(*) FROM evaluations WHERE eval_stage IN ('validate', 'replay')").fetchone()[0]
        )
        if frozen_path.exists():
            if has_val > 0:
                raise RuntimeError(
                    f"Refusing to overwrite {frozen_path}: validation/replay evaluations already exist in DB."
                )
            if not args.refreeze:
                raise RuntimeError(
                    f"{frozen_path} already exists. Pass --refreeze to regenerate before validation."
                )

        req_map = _min_trades_map(args.min_trades)
        n_scored = recompute_candidate_scores(
            conn,
            years=DISCOVERY_YEARS_ALLOWED,
            bps=DISCOVERY_BPS_FIXED,
            median_weight=args.median_weight,
            worst_weight=args.worst_weight,
            dd_penalty_weight=args.dd_penalty,
            min_trades_by_mode=req_map,
        )
        if n_scored == 0:
            raise RuntimeError("No complete 2023/2024 discovery candidate scores found. Run 'discover' first.")

        rows = conn.execute(
            """
            SELECT cs.*, c.config_json, c.tf, c.intraday, c.universe
            FROM candidate_scores cs
            JOIN configs c ON c.config_hash = cs.config_hash
            WHERE cs.eval_stage='discovery' AND abs(cs.bps - ?) < 1e-9
            """,
            (DISCOVERY_BPS_FIXED,),
        ).fetchall()

        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        score_by_hash: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json"))
            by_mode[d["mode"]].append(d)
            score_by_hash[d["config_hash"]] = d

        k_target = max(1, int(args.per_mode_freeze))
        min_div = float(args.min_diversity_dist)
        frozen_candidates: List[Dict[str, Any]] = []

        for mode in MODES:
            pool = by_mode.get(mode, [])
            if not pool:
                print(f"[freeze] Warning: mode {mode} has 0 scored discovery configs.", flush=True)
                continue

            qualified_pool = sorted(
                [x for x in pool if x["qualified_eligible"]],
                key=lambda x: (-(x["score"] if x["score"] is not None else -1e18), x["config_hash"]),
            )
            chosen_qual = _select_diverse(qualified_pool, k_target, min_div)

            selected_entries: List[Dict[str, Any]] = []
            for rank_idx, it in enumerate(chosen_qual, start=1):
                selected_entries.append(
                    {
                        "freeze_id": f"FRZ-{mode}-{rank_idx:02d}-{it['config_hash'][:8]}",
                        "config_hash": it["config_hash"],
                        "mode": mode,
                        "tf": MODE_SPECS[mode]["tf"],
                        "intraday": bool(MODE_SPECS[mode]["intraday"]),
                        "role": "qualified",
                        "qualified": True,
                        "diagnostic_reason": "",
                        "rank_in_mode": rank_idx,
                        "diversity_min_dist": it["diversity_min_dist"],
                        "diversity_threshold_used": it["diversity_threshold_used"],
                        "universe": int(it["universe"]),
                        "config": it["config"],
                        "discovery_summary": {
                            k: it[k]
                            for k in (
                                "score",
                                "raw_score",
                                "median_ret",
                                "worst_ret",
                                "max_dd",
                                "min_trades",
                                "trade_req",
                                "trade_ok",
                                "positive_all_years",
                                "ret_2023",
                                "ret_2024",
                                "dd_2023",
                                "dd_2024",
                                "trades_2023",
                                "trades_2024",
                                "win_2023",
                                "win_2024",
                                "pf_2023",
                                "pf_2024",
                                "fees_2023",
                                "fees_2024",
                                "long_2023",
                                "long_2024",
                                "short_2023",
                                "short_2024",
                                "sharpe_2023",
                                "sharpe_2024",
                                "sources",
                            )
                        },
                    }
                )

            # Sparse mode fallback: retain top diagnostic candidates without marking them qualified.
            remaining = k_target - len(selected_entries)
            if remaining > 0:
                diag_pool = sorted(
                    [x for x in pool if not x["qualified_eligible"]],
                    key=lambda x: (
                        -int(x["trade_ok"]),
                        -int(x["positive_all_years"]),
                        0 if x["raw_score"] is not None else 1,
                        -(x["raw_score"] if x["raw_score"] is not None else -1e18),
                        -(x["min_trades"] if x["min_trades"] is not None else -1.0),
                        x["config_hash"],
                    ),
                )
                chosen_diag = _select_diverse(
                    diag_pool,
                    remaining,
                    min_div,
                    already_selected=chosen_qual,
                )
                for offset, it in enumerate(chosen_diag, start=len(selected_entries) + 1):
                    reasons: List[str] = []
                    if not it["trade_ok"]:
                        reasons.append("inadequate_trades")
                    if not it["positive_all_years"]:
                        reasons.append("non_positive_year")
                    if it["raw_score"] is None:
                        reasons.append("non_finite_metric")
                    selected_entries.append(
                        {
                            "freeze_id": f"DIAG-{mode}-{offset:02d}-{it['config_hash'][:8]}",
                            "config_hash": it["config_hash"],
                            "mode": mode,
                            "tf": MODE_SPECS[mode]["tf"],
                            "intraday": bool(MODE_SPECS[mode]["intraday"]),
                            "role": "diagnostic",
                            "qualified": False,
                            "diagnostic_reason": ",".join(reasons) or "sparse_group",
                            "rank_in_mode": offset,
                            "diversity_min_dist": it["diversity_min_dist"],
                            "diversity_threshold_used": it["diversity_threshold_used"],
                            "universe": int(it["universe"]),
                            "config": it["config"],
                            "discovery_summary": {
                                k: it[k]
                                for k in (
                                    "score",
                                    "raw_score",
                                    "median_ret",
                                    "worst_ret",
                                    "max_dd",
                                    "min_trades",
                                    "trade_req",
                                    "trade_ok",
                                    "positive_all_years",
                                    "ret_2023",
                                    "ret_2024",
                                    "dd_2023",
                                    "dd_2024",
                                    "trades_2023",
                                    "trades_2024",
                                    "win_2023",
                                    "win_2024",
                                    "pf_2023",
                                    "pf_2024",
                                    "fees_2023",
                                    "fees_2024",
                                    "long_2023",
                                    "long_2024",
                                    "short_2023",
                                    "short_2024",
                                    "sharpe_2023",
                                    "sharpe_2024",
                                    "sources",
                                )
                            },
                        }
                    )

            q_cnt = sum(1 for e in selected_entries if e["qualified"])
            d_cnt = sum(1 for e in selected_entries if not e["qualified"])
            print(f"[freeze] {mode:12s}: qualified={q_cnt} diagnostic={d_cnt} (pool={len(pool)})", flush=True)
            frozen_candidates.extend(selected_entries)

        # Include registered baselines in frozen manifest so validation/replay evaluate identical signatures.
        bsl_rows = conn.execute(
            """
            SELECT b.baseline_label, b.mode, b.config_hash, b.description, b.config_source, c.config_json, c.universe
            FROM baselines b
            JOIN configs c ON c.config_hash = b.config_hash
            ORDER BY b.baseline_label
            """
        ).fetchall()
        frozen_baselines: List[Dict[str, Any]] = []
        for b in bsl_rows:
            sc = score_by_hash.get(b["config_hash"], {})
            disc_summary = {
                k: sc.get(k)
                for k in (
                    "score",
                    "raw_score",
                    "median_ret",
                    "worst_ret",
                    "max_dd",
                    "min_trades",
                    "trade_req",
                    "trade_ok",
                    "positive_all_years",
                    "ret_2023",
                    "ret_2024",
                    "dd_2023",
                    "dd_2024",
                    "trades_2023",
                    "trades_2024",
                    "win_2023",
                    "win_2024",
                    "pf_2023",
                    "pf_2024",
                    "fees_2023",
                    "fees_2024",
                    "long_2023",
                    "long_2024",
                    "short_2023",
                    "short_2024",
                    "sharpe_2023",
                    "sharpe_2024",
                    "sources",
                )
            }
            frozen_baselines.append(
                {
                    "freeze_id": f"BSL-{b['baseline_label']}-{b['config_hash'][:8]}",
                    "baseline_label": b["baseline_label"],
                    "description": b["description"],
                    "config_source": b["config_source"],
                    "config_hash": b["config_hash"],
                    "mode": b["mode"],
                    "tf": MODE_SPECS[b["mode"]]["tf"],
                    "intraday": bool(MODE_SPECS[b["mode"]]["intraday"]),
                    "role": "baseline",
                    "qualified": False,
                    "universe": int(b["universe"]),
                    "config": json.loads(b["config_json"]),
                    "discovery_summary": disc_summary,
                }
            )

        payload_no_sig: Dict[str, Any] = {
            "schema_version": FROZEN_SCHEMA_VERSION,
            "frozen_at": _utc_now(),
            "command": shlex.join(sys.argv),
            "seed": int(_get_meta(conn, "seed", str(args.seed)) or args.seed),
            "engine_param_names": list(PARAM_NAMES),
            "swings": list(SWINGS),
            "atr_periods": list(ATR_PERIODS),
            "discovery_years": list(DISCOVERY_YEARS_ALLOWED),
            "discovery_bps": DISCOVERY_BPS_FIXED,
            "scoring": {
                "median_weight": float(args.median_weight),
                "worst_weight": float(args.worst_weight),
                "dd_penalty": float(args.dd_penalty),
                "min_trades_by_mode": req_map,
            },
            "universe_rules": {
                "cache_universe_size": int(_get_meta(conn, "universe_size", str(args.universe_size)) or args.universe_size),
                "allowed_universes": list(_allowed_universes(int(args.universe_size))),
                "no_leverage": True,
                "max_weight_range": [float(min(MAX_WEIGHT_GRID)), float(max(MAX_WEIGHT_GRID))],
                "intraday_allowed_side_modes": [0, 1, 2],
                "delivery_allowed_side_modes": [0],
            },
            "selection_rules": {
                "per_mode_target": k_target,
                "min_diversity_dist": min_div,
                "positive_all_years_required_for_qualified": True,
            },
            "candidates": frozen_candidates,
            "baselines": frozen_baselines,
        }
        sig = _compute_frozen_signature(payload_no_sig)
        frozen_doc = dict(payload_no_sig)
        frozen_doc["signature"] = sig

        _atomic_write_json(frozen_path, frozen_doc)
        _set_meta(conn, "frozen_signature", sig)
        _set_meta(conn, "frozen_path", str(frozen_path))
        _set_meta(conn, "frozen_at", frozen_doc["frozen_at"])

        _generate_reports(conn, paths["out_dir"], frozen_path=frozen_path, recompute=False, args=args)
        print(
            f"[freeze] Wrote {frozen_path} | candidates={len(frozen_candidates)} "
            f"baselines={len(frozen_baselines)} signature={sig[:16]}...",
            flush=True,
        )
    finally:
        conn.close()


def _run_frozen_eval_stage(
    args: argparse.Namespace,
    paths: Mapping[str, Path],
    *,
    eval_stage: str,
    target_year: int,
    bps_list: Sequence[float],
    prepare_scope: str,
) -> None:
    frozen = verify_frozen_manifest(paths["frozen_path"])
    sig = frozen["signature"]

    if not paths["main_db"].exists():
        raise FileNotFoundError(f"Main DB not found: {paths['main_db']}. Run 'discover' and 'freeze' first.")

    max_u_needed = max(
        [int(e["universe"]) for e in list(frozen.get("candidates", [])) + list(frozen.get("baselines", []))]
        or [int(args.universe_size)]
    )
    _check_prepare_manifest(
        paths["cache_dir"],
        prepare_scope,
        required_universe_size=max_u_needed,
        frozen_signature=sig,
    )

    conn = _connect_db(paths["main_db"])
    try:
        stored_sig = _get_meta(conn, "frozen_signature")
        if stored_sig is not None and stored_sig != sig:
            raise RuntimeError(
                f"DB frozen_signature ({stored_sig}) does not match {paths['frozen_path']} ({sig})."
            )

        if eval_stage == "replay":
            ok_val, missing_val = _verify_validation_complete(conn, frozen, args.validation_bps)
            if not ok_val:
                preview = "; ".join(missing_val[:5])
                raise RuntimeError(
                    f"Replay (2026) blocked until 2025 validation completes for all frozen items "
                    f"({len(missing_val)} missing: {preview})."
                )

        # Deduplicate configs by config_hash while keeping all frozen entries tracked in manifest.
        unique_entries: Dict[str, Dict[str, Any]] = {}
        for entry in list(frozen.get("candidates", [])) + list(frozen.get("baselines", [])):
            unique_entries.setdefault(entry["config_hash"], entry)

        completed = _get_completed_work_ids(conn, eval_stage)
        tasks: List[EvalTask] = []
        skipped = 0
        for bps in bps_list:
            fbps = float(bps)
            for cfg_hash in sorted(unique_entries.keys()):
                entry = unique_entries[cfg_hash]
                mode = entry["mode"]
                wid = compute_work_id(eval_stage, mode, target_year, fbps, cfg_hash)
                if wid in completed:
                    skipped += 1
                    continue
                tasks.append(
                    EvalTask(
                        work_id=wid,
                        eval_stage=eval_stage,
                        config_hash=cfg_hash,
                        mode=mode,
                        tf=MODE_SPECS[mode]["tf"],
                        intraday=bool(MODE_SPECS[mode]["intraday"]),
                        year=int(target_year),
                        bps=fbps,
                        param_array=config_to_param_array(entry["config"]),
                    )
                )

        ok_n, err_n = _execute_tasks(
            conn,
            tasks,
            cache_dir=paths["cache_dir"],
            workers=max(1, int(args.workers)),
            batch_size=max(1, int(args.batch_size)),
            progress_every=max(1, int(args.progress_every)),
            label=f"{eval_stage}:{target_year}",
            already_skipped=skipped,
        )
        print(
            f"[{eval_stage}] Completed {target_year} at bps={list(bps_list)}: "
            f"ok={ok_n} err={err_n} skipped={skipped}.",
            flush=True,
        )

        if eval_stage == "validate":
            ok_all, _ = _verify_validation_complete(conn, frozen, args.validation_bps)
            if ok_all:
                _set_meta(conn, "validation_completed_at", _utc_now())
        elif eval_stage == "replay":
            _set_meta(conn, "replay_completed_at", _utc_now())

        rows = _export_validation(conn, paths["out_dir"], frozen)
        summary_path = paths["out_dir"] / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            counts = summary["counts"]
            counts["validation_or_replay_rows"] = len(rows)
            for status in ("ok", "error"):
                counts[f"evaluations_{status}"] = conn.execute(
                    "SELECT COUNT(*) FROM evaluations WHERE status=?", (status,)
                ).fetchone()[0]
            summary["generated_at"] = _utc_now()
            summary["command"] = shlex.join(sys.argv)
            _atomic_write_json(summary_path, summary)
    finally:
        conn.close()


def stage_validate(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    bps_list = [float(b) for b in args.validation_bps]
    if sorted(bps_list) != [5.0, 10.0]:
        print(f"[validate] Note: non-default validation bps={bps_list} (standard is [5.0, 10.0]).", flush=True)
    _run_frozen_eval_stage(
        args,
        paths,
        eval_stage="validate",
        target_year=VALIDATION_YEAR,
        bps_list=bps_list,
        prepare_scope="validate",
    )


def stage_replay(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    bps_list = [float(b) for b in args.replay_bps]
    _run_frozen_eval_stage(
        args,
        paths,
        eval_stage="replay",
        target_year=REPLAY_YEAR,
        bps_list=bps_list,
        prepare_scope="replay",
    )


def stage_report(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    use_pilot = bool(args.pilot_db)
    db_path = paths["pilot_db"] if use_pilot else paths["main_db"]
    out_dir = paths["pilot_dir"] if use_pilot else paths["out_dir"]
    if not db_path.exists():
        raise FileNotFoundError(f"DB not found: {db_path}")

    conn = _connect_db(db_path)
    try:
        summary = _generate_reports(
            conn,
            out_dir,
            frozen_path=None if use_pilot else paths["frozen_path"],
            recompute=True,
            args=args,
        )
    finally:
        conn.close()

    print(f"[report] Exported reports to {out_dir}", flush=True)
    print(f"[report] Counts: {json.dumps(summary['counts'], sort_keys=True)}", flush=True)
    print("[report] Best comparable discovery per mode:", flush=True)
    for mode in MODES:
        b = summary["best_comparable_discovery_by_mode"].get(mode)
        if b:
            print(
                f"  {mode:12s} | hash={b['config_hash'][:10]} | score={_fmt_num(b['score'])} "
                f"raw={_fmt_num(b['raw_score'])} | med={_fmt_num(b['median_ret'])}% "
                f"worst={_fmt_num(b['worst_ret'])}% maxDD={_fmt_num(b['max_dd'])}% "
                f"minTr={_fmt_num(b['min_trades'], 0)} trade_ok={b['trade_ok']} pos_all={b['positive_all_years']}",
                flush=True,
            )
        else:
            print(f"  {mode:12s} | (no discovery results)", flush=True)

    if summary.get("top_interactions_all_years"):
        print("[report] Top interactions (all years, by sign consistency):", flush=True)
        for row in summary["top_interactions_all_years"]:
            print(
                f"  {row['pair_name']:26s} | n={row['n_complete']:3d} col={row['n_collapsed']} | "
                f"did_ret_med={_fmt_num(row['did_ret_median'])} "
                f"cons={_fmt_num(row['did_ret_sign_consistency'], 3)} ({row['did_ret_dominant_sign']}) "
                f"yr={row['year_sign_match'] or 'n/a'} | did_dd_med={_fmt_num(row['did_dd_median'])}",
                flush=True,
            )


def _print_db_status(label: str, db_path: Path, frozen_path: Optional[Path], val_bps: Sequence[float]) -> None:
    print(f"=== {label}: {db_path} ===", flush=True)
    if not db_path.exists():
        print("  (not created yet)", flush=True)
        return
    conn = _connect_db(db_path)
    try:
        meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
        print(
            f"  run_kind={meta.get('run_kind')} seed={meta.get('seed')} "
            f"universe_size={meta.get('universe_size')}",
            flush=True,
        )
        n_cfg = conn.execute("SELECT COUNT(*) FROM configs").fetchone()[0]
        n_rnd = conn.execute("SELECT COUNT(*) FROM random_trials").fetchone()[0]
        n_fac = conn.execute("SELECT COUNT(*) FROM factorial_cells").fetchone()[0]
        n_bsl = conn.execute("SELECT COUNT(*) FROM baselines").fetchone()[0]
        n_int = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
        n_col = conn.execute("SELECT COUNT(*) FROM interactions WHERE collapsed_flag=1").fetchone()[0]
        print(
            f"  configs={n_cfg} random_trials={n_rnd} factorial_cells={n_fac} "
            f"baselines={n_bsl} interactions={n_int} (collapsed={n_col})",
            flush=True,
        )
        ev_rows = conn.execute(
            """
            SELECT eval_stage, year, bps, status, COUNT(*) AS cnt
            FROM evaluations
            GROUP BY eval_stage, year, bps, status
            ORDER BY eval_stage, year, bps, status
            """
        ).fetchall()
        if ev_rows:
            print("  evaluations:", flush=True)
            for r in ev_rows:
                print(
                    f"    stage={r['eval_stage']:9s} year={r['year']} bps={r['bps']:4g} "
                    f"status={r['status']:5s} count={r['cnt']}",
                    flush=True,
                )
        mode_rows = conn.execute(
            """
            SELECT mode, COUNT(*) AS scored, SUM(trade_ok) AS trade_ok,
                   SUM(positive_all_years) AS pos_all, SUM(qualified_eligible) AS qual
            FROM candidate_scores
            WHERE eval_stage='discovery'
            GROUP BY mode
            ORDER BY mode
            """
        ).fetchall()
        if mode_rows:
            print("  discovery candidate_scores by mode:", flush=True)
            for r in mode_rows:
                print(
                    f"    {r['mode']:12s} | scored={r['scored']} trade_ok={r['trade_ok']} "
                    f"pos_all={r['pos_all']} qualified_eligible={r['qual']}",
                    flush=True,
                )

        if frozen_path is not None and frozen_path.exists():
            try:
                frozen = verify_frozen_manifest(frozen_path)
                q_n = sum(1 for c in frozen.get("candidates", []) if c.get("qualified"))
                d_n = sum(1 for c in frozen.get("candidates", []) if not c.get("qualified"))
                b_n = len(frozen.get("baselines", []))
                ok_val, missing_val = _verify_validation_complete(conn, frozen, val_bps)
                print(
                    f"  frozen={frozen_path} sig={frozen['signature'][:16]}... [VALID] | "
                    f"qualified={q_n} diagnostic={d_n} baselines={b_n}",
                    flush=True,
                )
                print(
                    f"  validation_2025_complete={ok_val} (missing={len(missing_val)}) | "
                    f"validation_completed_at={meta.get('validation_completed_at', 'n/a')} | "
                    f"replay_completed_at={meta.get('replay_completed_at', 'n/a')}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  frozen={frozen_path} [INVALID: {exc}]", flush=True)
        elif frozen_path is not None:
            print(f"  frozen={frozen_path} (not created yet)", flush=True)
    finally:
        conn.close()


def stage_status(args: argparse.Namespace, paths: Mapping[str, Path]) -> None:
    print(f"=== Cache manifests: {paths['cache_dir']} ===", flush=True)
    for scope in ("discovery", "validate", "replay"):
        mp = paths["cache_dir"] / f"prepare_manifest_{scope}.json"
        if mp.exists():
            d = json.loads(mp.read_text(encoding="utf-8"))
            print(
                f"  {scope:9s}: years={d.get('years')} universe={d.get('universe_size')} "
                f"sig={str(d.get('frozen_signature') or '')[:12]} prepared_at={d.get('prepared_at')}",
                flush=True,
            )
        else:
            print(f"  {scope:9s}: (missing)", flush=True)

    _print_db_status("Main DB", paths["main_db"], paths["frozen_path"], args.validation_bps)
    _print_db_status("Pilot DB", paths["pilot_db"], None, args.validation_bps)

    out_dir = paths["out_dir"]
    print(f"=== Exports: {out_dir} ===", flush=True)
    for fname in (
        "coverage.csv",
        "interactions_raw.csv",
        "interactions.csv",
        "leaderboard.csv",
        "candidates.csv",
        "validation.csv",
        "summary.json",
        "frozen.json",
    ):
        fp = out_dir / fname
        if fp.exists():
            print(f"  {fname:22s}: {fp.stat().st_size:10d} bytes", flush=True)
        else:
            print(f"  {fname:22s}: (absent)", flush=True)


# ---------------------------------------------------------------------------
# Argument parser and entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indian_ob_joint.py",
        description="Joint OB discovery, factorial analysis, freezing, 2025 validation, and 2026 replay CLI.",
    )
    parser.add_argument(
        "stage",
        choices=("prepare", "pilot", "discover", "freeze", "validate", "report", "replay", "status"),
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--out", default="output/indian_joint", help="Output directory (default: output/indian_joint).")
    parser.add_argument(
        "--data-dir",
        default="indian_data/hourly_1h",
        help="Input OHLCV data directory (default: indian_data/hourly_1h).",
    )
    parser.add_argument("--cache-dir", default=None, help="Cache directory (default: <out>/cache).")
    parser.add_argument("--db", default=None, help="Optional SQLite DB path override.")
    parser.add_argument("--frozen", default=None, help="Optional frozen.json path override (default: <out>/frozen.json).")
    parser.add_argument(
        "--universe-size",
        type=int,
        default=MAX_UNIVERSE_DEFAULT,
        help="Max universe cached/allowed up to 160 (default: 160).",
    )
    parser.add_argument(
        "--prepare-scope",
        choices=("discovery", "validate", "replay"),
        default="discovery",
        help="Cache preparation scope (default: discovery [2023, 2024] only).",
    )
    parser.add_argument("--trials", type=int, default=20000, help="Main discovery global random trials (default: 20000).")
    parser.add_argument("--pilot-trials", type=int, default=180, help="Pilot global random trials (default: 180).")
    parser.add_argument("--contexts", type=int, default=8, help="Main factorial contexts (default: 8).")
    parser.add_argument("--pilot-contexts", type=int, default=1, help="Pilot factorial contexts (default: 1).")
    parser.add_argument(
        "--contexts-scope",
        choices=("per_pair_mode", "per_pair"),
        default="per_pair_mode",
        help="Whether --contexts counts per (pair, mode) or total per pair (default: per_pair_mode).",
    )
    parser.add_argument("--workers", type=int, default=6, help="ThreadPoolExecutor Numba worker count (default: 6).")
    parser.add_argument("--batch-size", type=int, default=64, help="Ordered evaluation batch size (default: 64).")
    parser.add_argument("--progress-every", type=int, default=1, help="Print progress every N batches (default: 1).")
    parser.add_argument("--seed", type=int, default=20250101, help="Deterministic global RNG seed (default: 20250101).")
    parser.add_argument(
        "--discovery-years",
        nargs="+",
        type=int,
        default=list(DISCOVERY_YEARS_ALLOWED),
        help="Discovery years (strictly [2023, 2024]).",
    )
    parser.add_argument(
        "--discovery-bps",
        type=float,
        default=DISCOVERY_BPS_FIXED,
        help="Discovery cost in bps (strictly 5.0).",
    )
    parser.add_argument(
        "--validation-bps",
        nargs="+",
        type=float,
        default=[5.0, 10.0],
        help="2025 validation cost levels in bps (default: 5 10).",
    )
    parser.add_argument(
        "--replay-bps",
        nargs="+",
        type=float,
        default=[5.0, 10.0],
        help="2026 replay cost levels in bps (default: 5 10).",
    )
    parser.add_argument("--median-weight", type=float, default=0.5, help="Score weight on median return (default: 0.5).")
    parser.add_argument("--worst-weight", type=float, default=0.5, help="Score weight on worst-window return (default: 0.5).")
    parser.add_argument("--dd-penalty", type=float, default=0.5, help="DD penalty multiplier on max DD pct (default: 0.5).")
    parser.add_argument(
        "--min-trades",
        type=int,
        default=None,
        help="Optional uniform minimum trades per discovery year override.",
    )
    parser.add_argument(
        "--per-mode-freeze",
        type=int,
        default=5,
        help="Target frozen finalists per timeframe/trading mode (default: 5).",
    )
    parser.add_argument(
        "--min-diversity-dist",
        type=float,
        default=0.18,
        help="Minimum normalized config distance for diverse freeze selection (default: 0.18).",
    )
    parser.add_argument(
        "--baseline-json",
        default=None,
        help="Optional JSON file defining exact historical baseline configs.",
    )
    parser.add_argument(
        "--refreeze",
        action="store_true",
        help="Allow regenerating frozen.json only if validation/replay has not started.",
    )
    parser.add_argument(
        "--pilot-db",
        action="store_true",
        help="Target <out>/pilot/pilot.db during the report stage.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _assert_engine_contract()
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = _resolve_paths(args)

    stage = args.stage
    if stage == "prepare":
        stage_prepare(args, paths)
    elif stage == "pilot":
        _run_discovery_like(args, paths, is_pilot=True)
    elif stage == "discover":
        _run_discovery_like(args, paths, is_pilot=False)
    elif stage == "freeze":
        stage_freeze(args, paths)
    elif stage == "validate":
        stage_validate(args, paths)
    elif stage == "replay":
        stage_replay(args, paths)
    elif stage == "report":
        stage_report(args, paths)
    elif stage == "status":
        stage_status(args, paths)
    else:
        raise ValueError(f"Unknown stage: {stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
