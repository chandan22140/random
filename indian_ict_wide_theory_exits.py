#!/usr/bin/env python3
"""Matched theory-exit NSE experiment reusing the audited ICT wide stack.

Compares prechosen structural/theory take-profit levels against the original
fixed-2R exit reference on the EXACT same eligible signals, fill-through-target
gate, sizing, fees, slippage, and timeouts.

Engine modes (via trailing ``target_exit_mode`` on ``indian_joint_engine.simulate``):
  0 (legacy_2r_all):    Legacy execution on all valid baseline signals (reference
                        only; separates target-eligibility/selection effect from
                        the exit rule effect).
  1 (theory_tp):        Absolute structural target frozen at the completed signal
                        bar from ``room_long``/``room_short`` (one full exit, tp2
                        off). Requires finite positive target strictly on the
                        profit side of intended entry; discards fills at/through
                        the target. No missing-target fallback.
  2 (fixed_2r_matched): Original fixed 2R reference (tp1=2.0, tp2 off, one full
                        exit) applying the EXACT same target validity,
                        eligibility, and fill-through-target checks as mode 1.

Prechosen source-supported goals & explicit price-rule adaptations
(NOT optimized on 2025/2026):
  - ``irl_to_erl__ext_swing``:
      Source goal: ICT Internal and External Range Liquidity PDF p4-5.
      Rule: Confirmed 2L2R external range extreme (``last_sw_h`` long,
      ``last_sw_l`` short) already used inside ``_sig_irl_to_erl``.
      Note: Single-TF 2L2R dealing-range proxy, not multi-TF discretionary ERL.
  - ``turtle_soup__prev_week_hl``:
      Source basis: ICT Turtle Soup PDF p2 + 2022 mentorship ict.pdf p34.
      Rule: Baseline 20-bar Turtle Soup signal/stop paired with immediately
      prior completed ISO week high/low (``prev_week_h`` / ``prev_week_l``).
      Note: Explicit HTF draw adaptation, NOT exact book replication.
  - ``ict22_mid__prev_day_hl``:
      Source basis: 2022 mentorship ict.pdf p34-35.
      Rule: Baseline ``ict22_mid`` signal/stop (from ``indian_ict_wide_book_models``)
      paired with prior completed session high/low (``prev_sess_h`` / ``prev_sess_l``).
      Note: Explicit single-TF NSE OHLC adaptation, NOT exact book replication.
      Closed honestly as ``not_applicable`` on ``1w`` (where prior session == prior week).
  - ``ict22_mid__prev_week_hl``:
      Source basis: 2022 mentorship ict.pdf p34-35.
      Rule: Baseline ``ict22_mid`` signal/stop paired with prior completed ISO
      week high/low (``prev_week_h`` / ``prev_week_l``).
      Note: Explicit single-TF NSE OHLC adaptation, NOT exact book replication.
  - ``ndog_fade__prev_day_close`` (optional gap-origin control):
      Rule: Exact opening-gap origin ``prev_sess_c`` used inside
      ``indian_ict_wide_book_models._gap``. No local PDF exit page cited.
      Closed honestly as ``not_applicable`` on ``1w``.
  - ``nwog_fade__prev_week_close`` (optional gap-origin control):
      Rule: Exact opening-gap origin ``prev_week_c`` used inside
      ``indian_ict_wide_book_models._gap``. No local PDF exit page cited.

Excluded families (no invented targets):
  Stand-alone breakout controls (``ctrl_range_breakout``,
  ``ctrl_range_breakout_pullback``), raw/filtered OB, ``breaker_block``,
  ``fvg_retest``, ``ict22_break_fvg``, etc. are intentionally excluded because
  no single prechosen structural target exists without inventing one.

Fold disclosures:
  2023/2024 = selection folds (historical); 2025 = previously examined
  validation fold; 2026 = previously examined latest fold. There is NO new
  independent out-of-sample holdout. Cash-intraday shorting (1h/2h) is modeled
  with full-notional collateral reservation and 15:15 IST square-off; delivery
  and weekly sleeves are strictly long-only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import indian_ict_wide_book_models as book_mod
import indian_ict_wide_run as wide_run
import indian_ict_wide_signals as sig_mod
import indian_joint_engine as engine_mod


SCRIPT_VERSION = "1.0.0"
DEFAULT_OUT_BASE = Path("out")
DEFAULT_DATA_DIR = Path("indian_data")
DEFAULT_YEARS = (2023, 2024, 2025, 2026)
DEFAULT_TFS = ("1d", "1w", "2h", "1h")
DEFAULT_COSTS_BPS = (5.0, 10.0, 20.0)
DEFAULT_COHORTS = ("all_ordinary_equity", "liq_50cr_plus")
DEFAULT_PARTICIPATION = wide_run.DEFAULT_PARTICIPATION
AGE_GATE_SESSIONS = wide_run.AGE_GATE_SESSIONS
INITIAL_CAPITAL = wide_run.INITIAL_CAPITAL
MAX_AUDIT_ROWS = 400_000

STOP_EVENT = threading.Event()


@dataclass(frozen=True)
class TargetVariantSpec:
    variant_id: str
    signals_module: str
    strategy: str
    long_key: str
    short_key: str
    supported_tfs: Tuple[str, ...]
    optional: bool
    rule_kind: str
    source: str
    notes: str
    unsupported_tf_reason: str = ""


THEORY_VARIANTS: Tuple[TargetVariantSpec, ...] = (
    TargetVariantSpec(
        variant_id="irl_to_erl__ext_swing",
        signals_module="indian_ict_wide_signals",
        strategy="irl_to_erl",
        long_key="last_sw_h",
        short_key="last_sw_l",
        supported_tfs=("1d", "1w", "2h", "1h"),
        optional=False,
        rule_kind="source_goal_signal_level",
        source="ICT Internal and External Range Liquidity PDF p4-5",
        notes=(
            "Uses confirmed 2L2R external range high/low (last_sw_h/last_sw_l) "
            "already consumed by _sig_irl_to_erl. Single-TF proxy."
        ),
    ),
    TargetVariantSpec(
        variant_id="turtle_soup__prev_week_hl",
        signals_module="indian_ict_wide_signals",
        strategy="turtle_soup",
        long_key="prev_week_h",
        short_key="prev_week_l",
        supported_tfs=("1d", "1w", "2h", "1h"),
        optional=False,
        rule_kind="adapted_htf_draw",
        source="ICT Turtle Soup PDF p2; 2022 mentorship ict.pdf p34",
        notes=(
            "Explicit HTF draw adaptation (not exact book replication): baseline "
            "20-bar Turtle Soup signal/stop paired with prior completed ISO week H/L."
        ),
    ),
    TargetVariantSpec(
        variant_id="ict22_mid__prev_day_hl",
        signals_module="indian_ict_wide_book_models",
        strategy="ict22_mid",
        long_key="prev_sess_h",
        short_key="prev_sess_l",
        supported_tfs=("1d", "2h", "1h"),
        optional=False,
        rule_kind="adapted_dol_variant",
        source="2022 mentorship ict.pdf p34-35",
        notes=(
            "Explicit single-TF NSE OHLC adaptation (not exact book replication): "
            "ict22_mid midpoint-FVG limit/stop paired with prior completed session H/L DOL."
        ),
        unsupported_tf_reason="prior session extreme equals prior week extreme on 1w bars",
    ),
    TargetVariantSpec(
        variant_id="ict22_mid__prev_week_hl",
        signals_module="indian_ict_wide_book_models",
        strategy="ict22_mid",
        long_key="prev_week_h",
        short_key="prev_week_l",
        supported_tfs=("1d", "1w", "2h", "1h"),
        optional=False,
        rule_kind="adapted_dol_variant",
        source="2022 mentorship ict.pdf p34-35",
        notes=(
            "Explicit single-TF NSE OHLC adaptation (not exact book replication): "
            "ict22_mid midpoint-FVG limit/stop paired with prior completed ISO week H/L DOL."
        ),
    ),
    TargetVariantSpec(
        variant_id="ndog_fade__prev_day_close",
        signals_module="indian_ict_wide_book_models",
        strategy="ndog_fade",
        long_key="prev_sess_c",
        short_key="prev_sess_c",
        supported_tfs=("1d", "2h", "1h"),
        optional=True,
        rule_kind="gap_origin_target",
        source="indian_ict_wide_book_models._gap (opening gap origin; no PDF exit page cited)",
        notes=(
            "Optional opening-gap origin target: exact prior completed session close "
            "used in _gap() to define the daily opening gap."
        ),
        unsupported_tf_reason="ndog_fade is not defined on 1w timeframe",
    ),
    TargetVariantSpec(
        variant_id="nwog_fade__prev_week_close",
        signals_module="indian_ict_wide_book_models",
        strategy="nwog_fade",
        long_key="prev_week_c",
        short_key="prev_week_c",
        supported_tfs=("1d", "1w", "2h", "1h"),
        optional=True,
        rule_kind="gap_origin_target",
        source="indian_ict_wide_book_models._gap (opening gap origin; no PDF exit page cited)",
        notes=(
            "Optional opening-gap origin target: exact prior completed ISO week close "
            "used in _gap() to define the weekly opening gap."
        ),
    ),
)

EXCLUDED_NOTES: Tuple[str, ...] = (
    "ctrl_range_breakout / ctrl_range_breakout_pullback: excluded (no prechosen structural target without inventing one).",
    "order_block / ctrl_raw_ob / breaker_block / fvg_retest / ict22_break_fvg: excluded (no single unambiguous theory target in source rule).",
    "Theory targets are prechosen and fixed; zero parameter optimization on 2025/2026.",
)

REQUIRED_BOOK_FEATURE_KEYS: Dict[str, Tuple[str, ...]] = {
    "ict22_mid": ("o", "h", "l", "c", "valid", "atr14", "last_sw_h", "last_sw_l", "bull_fvg", "bear_fvg", "fvg_lo", "fvg_hi"),
    "ndog_fade": ("session_id", "prev_sess_c", "o", "c", "atr14"),
    "nwog_fade": ("week_id", "prev_week_c", "o", "c", "atr14"),
}


# ---------------------------------------------------------------------------
# Helpers: signals, time, IO
# ---------------------------------------------------------------------------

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


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_deadline_utc(raw: str) -> datetime:
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _delta_float(a: Any, b: Any) -> Optional[float]:
    va = _safe_float(a)
    vb = _safe_float(b)
    if va is None or vb is None:
        return None
    return va - vb


def _fmt(x: Any, digits: int = 2, suffix: str = "") -> str:
    v = _safe_float(x)
    if v is None:
        return "NA"
    return f"{v:.{digits}f}{suffix}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
    )


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    os.replace(tmp, path)


def _resolve_module(name: str) -> Any:
    if name == "indian_ict_wide_signals":
        return sig_mod
    if name == "indian_ict_wide_book_models":
        return book_mod
    raise ValueError(f"Unsupported signals module: {name}")


def _resolve_run_dir(out_base: Path, smoke: bool, self_test: bool) -> Path:
    if self_test:
        return out_base / "theory_exits_selftest"
    if smoke:
        return out_base / "theory_exits_smoke"
    return out_base / "theory_exits"


def _theory_params(sleeve: str, tf: str, side_mode: int, entry_policy: int) -> Dict[str, Any]:
    p = wide_run._core_params_for(sleeve, tf, side_mode, entry_policy)
    p["tp1"] = 2.0
    p["tp2"] = 0.0
    p["partial"] = 1.0
    p["room"] = 0.0
    return p


# ---------------------------------------------------------------------------
# Causal target alignment & coverage kernels
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _build_common_target_pack_numba(
    ob, ob_high, ob_low, room_long_in, room_short_in, o, dates, intraday_flag, entry_policy
):
    """Filter baseline packed signals to valid finite positive profit-side targets.

    status_code:
      0 = no baseline signal
      1 = common eligible (finite positive target strictly on profit side)
      2 = dropped: missing/non-finite/non-positive target
      3 = dropped: target not strictly on profit side of intended entry

    next_open_through (diagnostic only; NEVER used to filter signals):
      1 if entry_policy == 3, valid common signal, not intraday last bar of day,
      next bar has finite positive open, and side * (target - next_open) <= 0.
    """
    t_len = ob.shape[0]
    n_sym = ob.shape[1]

    ob_c = np.zeros((t_len, n_sym), dtype=np.int8)
    obh_c = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    obl_c = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    trend_c = np.zeros((1, t_len, n_sym), dtype=np.int8)
    rl_c = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    rs_c = np.full((t_len, n_sym), np.nan, dtype=np.float32)
    status_code = np.zeros((t_len, n_sym), dtype=np.int8)
    next_open_through = np.zeros((t_len, n_sym), dtype=np.int8)

    for t in range(t_len):
        is_last = (t == t_len - 1) or (int(dates[t + 1]) != int(dates[t]))
        for j in range(n_sym):
            mask = int(ob[t, j])
            if mask == 0:
                continue
            if mask == 1:
                side = 1
                entry_lim = float(ob_high[t, j])
                tgt_raw = float(room_long_in[t, j])
            elif mask == 2:
                side = -1
                entry_lim = float(ob_low[t, j])
                tgt_raw = float(room_short_in[t, j])
            else:
                continue

            if not (math.isfinite(tgt_raw) and tgt_raw > 0.0):
                status_code[t, j] = 2
                continue
            if side * (tgt_raw - entry_lim) <= 0.0:
                status_code[t, j] = 3
                continue

            status_code[t, j] = 1
            ob_c[t, j] = mask
            obh_c[t, j] = ob_high[t, j]
            obl_c[t, j] = ob_low[t, j]
            trend_c[0, t, j] = side
            if side > 0:
                rl_c[t, j] = np.float32(tgt_raw)
            else:
                rs_c[t, j] = np.float32(tgt_raw)

            if entry_policy == 3 and (not (intraday_flag != 0 and is_last)) and (t + 1 < t_len):
                no = float(o[t + 1, j])
                if math.isfinite(no) and no > 0.0 and side * (tgt_raw - no) <= 0.0:
                    next_open_through[t, j] = 1

    return ob_c, obh_c, obl_c, trend_c, rl_c, rs_c, status_code, next_open_through


@njit(cache=True, nogil=True)
def _coverage_for_indices_numba(ob, status_code, next_open_through, col_idx):
    t_len = ob.shape[0]
    n_sub = col_idx.shape[0]
    base_l = 0
    base_s = 0
    miss_l = 0
    miss_s = 0
    wrong_l = 0
    wrong_s = 0
    common_l = 0
    common_s = 0
    diag_thru_l = 0
    diag_thru_s = 0

    for k in range(n_sub):
        j = col_idx[k]
        for t in range(t_len):
            m = int(ob[t, j])
            if m == 1:
                base_l += 1
                st = int(status_code[t, j])
                if st == 1:
                    common_l += 1
                    if next_open_through[t, j] != 0:
                        diag_thru_l += 1
                elif st == 2:
                    miss_l += 1
                elif st == 3:
                    wrong_l += 1
            elif m == 2:
                base_s += 1
                st = int(status_code[t, j])
                if st == 1:
                    common_s += 1
                    if next_open_through[t, j] != 0:
                        diag_thru_s += 1
                elif st == 2:
                    miss_s += 1
                elif st == 3:
                    wrong_s += 1

    return base_l, base_s, miss_l, miss_s, wrong_l, wrong_s, common_l, common_s, diag_thru_l, diag_thru_s


# ---------------------------------------------------------------------------
# Audit summary helper
# ---------------------------------------------------------------------------

def _summarize_audit(audit: Optional[np.ndarray], truncated: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "audit_truncated": int(truncated),
        "tp1_exits": 0,
        "tp2_exits": 0,
        "stop_exits": 0,
        "timeout_exits": 0,
        "sqoff_exits": 0,
        "liq_exits": 0,
        "other_exits": 0,
        "avg_net_r": None,
        "avg_gross_r": None,
        "avg_tp1_gross_r": None,
        "med_tp1_raw_r": None,
    }
    if audit is None:
        return out
    reasons = audit[:, 12]
    mask = reasons > 0.0
    if not np.any(mask):
        return out
    rows = audit[mask]
    rs = np.rint(rows[:, 12]).astype(np.int64)
    tp1_m = rs == 5
    tp2_m = rs == 6
    stop_m = np.isin(rs, (3, 4, 9, 10))
    to_m = rs == 7
    sq_m = np.isin(rs, (1, 8))
    liq_m = rs == 11
    out["tp1_exits"] = int(np.sum(tp1_m))
    out["tp2_exits"] = int(np.sum(tp2_m))
    out["stop_exits"] = int(np.sum(stop_m))
    out["timeout_exits"] = int(np.sum(to_m))
    out["sqoff_exits"] = int(np.sum(sq_m))
    out["liq_exits"] = int(np.sum(liq_m))
    out["other_exits"] = int(rows.shape[0] - (
        out["tp1_exits"] + out["tp2_exits"] + out["stop_exits"]
        + out["timeout_exits"] + out["sqoff_exits"] + out["liq_exits"]
    ))

    side = rows[:, 4]
    qty = rows[:, 5]
    raw_entry = rows[:, 6]
    entry_exec = rows[:, 7]
    raw_exit = rows[:, 8]
    exit_exec = rows[:, 9]
    entry_fee = rows[:, 10]
    exit_fee = rows[:, 11]
    risk = rows[:, 13]

    denom = risk * qty
    ok_d = np.isfinite(denom) & (denom > 0.0)
    if np.any(ok_d):
        gross_pnl = side[ok_d] * (exit_exec[ok_d] - entry_exec[ok_d]) * qty[ok_d]
        net_pnl = gross_pnl - entry_fee[ok_d] - exit_fee[ok_d]
        out["avg_gross_r"] = _safe_float(np.mean(gross_pnl / denom[ok_d]))
        out["avg_net_r"] = _safe_float(np.mean(net_pnl / denom[ok_d]))
        tp1_ok = tp1_m[ok_d]
        if np.any(tp1_ok):
            out["avg_tp1_gross_r"] = _safe_float(np.mean((gross_pnl / denom[ok_d])[tp1_ok]))
    ok_tp1_raw = tp1_m & np.isfinite(risk) & (risk > 0.0)
    if np.any(ok_tp1_raw):
        raw_r = side[ok_tp1_raw] * (raw_exit[ok_tp1_raw] - raw_entry[ok_tp1_raw]) / risk[ok_tp1_raw]
        out["med_tp1_raw_r"] = _safe_float(np.median(raw_r))
    return out


# ---------------------------------------------------------------------------
# SQLite WAL checkpoint store
# ---------------------------------------------------------------------------

class TheoryExitDB:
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
            CREATE TABLE IF NOT EXISTS paired_results (
                pair_id TEXT PRIMARY KEY,
                variant_id TEXT,
                strategy TEXT,
                signals_module TEXT,
                optional INTEGER,
                rule_kind TEXT,
                profile INTEGER,
                year INTEGER,
                fold_role TEXT,
                tf TEXT,
                sleeve TEXT,
                side_mode INTEGER,
                side_label TEXT,
                category TEXT,
                cohort_hash TEXT,
                stock_count INTEGER,
                cost_bps REAL,
                participation REAL,
                entry_policy INTEGER,
                lots_source TEXT,
                status TEXT,
                base_signals INTEGER,
                base_long INTEGER,
                base_short INTEGER,
                miss_target_long INTEGER,
                miss_target_short INTEGER,
                wrong_side_long INTEGER,
                wrong_side_short INTEGER,
                common_signals INTEGER,
                common_long INTEGER,
                common_short INTEGER,
                coverage_pct REAL,
                diag_next_open_thru_long INTEGER,
                diag_next_open_thru_short INTEGER,
                theory_ret_pct REAL,
                theory_dd_pct REAL,
                theory_sharpe REAL,
                theory_pf REAL,
                theory_wr_pct REAL,
                theory_trades INTEGER,
                theory_fees REAL,
                theory_tp1_exits INTEGER,
                theory_tp2_exits INTEGER,
                theory_stop_exits INTEGER,
                theory_timeout_exits INTEGER,
                theory_sqoff_exits INTEGER,
                theory_liq_exits INTEGER,
                theory_avg_net_r REAL,
                theory_med_tp1_raw_r REAL,
                matched2r_ret_pct REAL,
                matched2r_dd_pct REAL,
                matched2r_sharpe REAL,
                matched2r_pf REAL,
                matched2r_wr_pct REAL,
                matched2r_trades INTEGER,
                matched2r_fees REAL,
                matched2r_tp1_exits INTEGER,
                matched2r_tp2_exits INTEGER,
                matched2r_stop_exits INTEGER,
                matched2r_timeout_exits INTEGER,
                matched2r_sqoff_exits INTEGER,
                matched2r_liq_exits INTEGER,
                matched2r_avg_net_r REAL,
                matched2r_med_tp1_raw_r REAL,
                legacy2r_ret_pct REAL,
                legacy2r_dd_pct REAL,
                legacy2r_sharpe REAL,
                legacy2r_pf REAL,
                legacy2r_wr_pct REAL,
                legacy2r_trades INTEGER,
                legacy2r_fees REAL,
                delta_ret_pct REAL,
                delta_dd_pct REAL,
                delta_sharpe REAL,
                delta_pf REAL,
                delta_wr_pct REAL,
                delta_trades INTEGER,
                delta_fees REAL,
                selection_delta_ret_pct REAL,
                selection_delta_trades INTEGER,
                bench_ret_pct REAL,
                days_in_fold INTEGER,
                exit_audit_ok INTEGER,
                notes TEXT,
                error_msg TEXT,
                runtime_ms REAL,
                created_utc TEXT
            );
            CREATE TABLE IF NOT EXISTS missing_variants (
                variant_id TEXT,
                year INTEGER,
                tf TEXT,
                category TEXT,
                status TEXT,
                reason TEXT,
                created_utc TEXT,
                PRIMARY KEY (variant_id, year, tf, category)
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

    def load_done_ids(self, retry_errors: bool = False) -> set:
        if retry_errors:
            rows = self.conn.execute("SELECT pair_id FROM paired_results WHERE status != 'error'").fetchall()
        else:
            rows = self.conn.execute("SELECT pair_id FROM paired_results").fetchall()
        return {str(r[0]) for r in rows}

    def insert_paired_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        sql = (
            f"INSERT OR REPLACE INTO paired_results({','.join(cols)}) "
            f"VALUES({','.join('?' for _ in cols)})"
        )
        self.conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        self.conn.commit()

    def upsert_missing(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = ("variant_id", "year", "tf", "category", "status", "reason", "created_utc")
        sql = (
            f"INSERT OR REPLACE INTO missing_variants({','.join(cols)}) "
            f"VALUES({','.join('?' for _ in cols)})"
        )
        self.conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        self.conn.commit()

    def fetch_all_paired(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM paired_results ORDER BY optional, variant_id, tf, sleeve, side_mode, category, cost_bps, year"
        ).fetchall()
        return [dict(r) for r in rows]

    def fetch_all_missing(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM missing_variants ORDER BY variant_id, tf, year, category"
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Engine simulation wrapper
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
    dates = np.array([20240102, 20240103], dtype=np.int64)
    minutes = np.array([915, 915], dtype=np.int64)
    p = wide_run._pack_param_vec(_theory_params("delivery", "1d", 0, 0), 2)
    for mode in (0, 1, 2):
        engine_mod.simulate(
            o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
            p, 0, 10.0, 1.0, None, 0, 0, 0.0, 0.01, None, mode,
        )


def _simulate_with_audit(
    cohort_base: Mapping[str, Any],
    trend: np.ndarray,
    ob: np.ndarray,
    ob_high: np.ndarray,
    ob_low: np.ndarray,
    room_long: np.ndarray,
    room_short: np.ndarray,
    market: np.ndarray,
    dates: np.ndarray,
    minutes: np.ndarray,
    p_vec: np.ndarray,
    intraday_flag: int,
    cost_bps: float,
    entry_policy: int,
    participation: float,
    target_exit_mode: int,
    audit_cap_hint: int,
    tf: str,
    daily_regime: np.ndarray,
    bench_ret_pct: Optional[float],
    with_audit: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    audit_buf: Optional[np.ndarray] = None
    truncated = False
    if with_audit:
        n_rows = min(max(4096, int(audit_cap_hint) + 1024), MAX_AUDIT_ROWS)
        audit_buf = np.zeros((n_rows, 14), dtype=np.float64)
    try:
        metrics, eq_daily = engine_mod.simulate(
            cohort_base["o"],
            cohort_base["h"],
            cohort_base["l"],
            cohort_base["c"],
            cohort_base["v"],
            cohort_base["vavg"],
            cohort_base["atr"],
            trend,
            ob,
            ob_high,
            ob_low,
            cohort_base["zeros_i8"],
            cohort_base["zeros_i8"],
            room_long,
            room_short,
            market,
            dates,
            minutes,
            p_vec,
            intraday_flag,
            float(cost_bps),
            1.0,
            audit_buf,
            int(entry_policy),
            0,
            0.0,
            float(participation),
            cohort_base["lots"],
            int(target_exit_mode),
        )
    except ValueError as exc:
        if audit_buf is not None and "audit buffer is full" in str(exc).lower():
            truncated = True
            audit_buf = None
            metrics, eq_daily = engine_mod.simulate(
                cohort_base["o"],
                cohort_base["h"],
                cohort_base["l"],
                cohort_base["c"],
                cohort_base["v"],
                cohort_base["vavg"],
                cohort_base["atr"],
                trend,
                ob,
                ob_high,
                ob_low,
                cohort_base["zeros_i8"],
                cohort_base["zeros_i8"],
                room_long,
                room_short,
                market,
                dates,
                minutes,
                p_vec,
                intraday_flag,
                float(cost_bps),
                1.0,
                None,
                int(entry_policy),
                0,
                0.0,
                float(participation),
                cohort_base["lots"],
                int(target_exit_mode),
            )
        else:
            raise

    extra = wide_run._derive_extra_metrics(metrics, eq_daily, daily_regime, tf, bench_ret_pct)
    aud = _summarize_audit(audit_buf, truncated)
    return extra, aud


def _make_pair_id(
    variant_id: str,
    profile: int,
    year: int,
    tf: str,
    sleeve: str,
    side_mode: int,
    category: str,
    cohort_hash: str,
    cost_bps: float,
    participation: float,
    lots_source: str,
) -> str:
    key = {
        "v": SCRIPT_VERSION,
        "variant_id": variant_id,
        "profile": int(profile),
        "year": int(year),
        "tf": tf,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "category": category,
        "cohort_hash": cohort_hash,
        "cost_bps": round(float(cost_bps), 6),
        "participation": round(float(participation), 8),
        "lots_source": lots_source,
        "age_gate": AGE_GATE_SESSIONS,
    }
    return wide_run._sha256_text(wide_run._canonical_json(key))[:32]


def _run_paired_task(
    ctx: wide_run.PanelContext,
    cohort_base: Mapping[str, Any],
    sig_common: Mapping[str, Any],
    sig_legacy: Mapping[str, Any],
    task: Mapping[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    row = dict(task["row_template"])
    try:
        n_sub = int(row["stock_count"])
        intraday_flag = 1 if row["sleeve"] == "intraday" else 0
        side_mode = int(row["side_mode"])
        if intraday_flag == 0 and side_mode != 0:
            raise AssertionError("Delivery/weekly short sleeve is strictly forbidden")

        entry_policy = int(row["entry_policy"])
        cost_bps = float(row["cost_bps"])
        participation = float(row["participation"])
        params = _theory_params(row["sleeve"], ctx.tf, side_mode, entry_policy)
        p_vec = wide_run._pack_param_vec(params, n_sub)

        audit_hint = int(row["common_long"] + row["common_short"])
        if side_mode == 0:
            audit_hint = int(row["common_long"])
        elif side_mode == 1:
            audit_hint = int(row["common_short"])

        # Arm 1: Absolute theory target (target_exit_mode=1) on common eligible signals.
        m1, a1 = _simulate_with_audit(
            cohort_base, sig_common["trend"], sig_common["ob"], sig_common["ob_high"], sig_common["ob_low"],
            sig_common["rl"], sig_common["rs"], ctx.market, ctx.dates, ctx.minutes,
            p_vec, intraday_flag, cost_bps, entry_policy, participation,
            1, audit_hint, ctx.tf, ctx.daily_regime, ctx.bench_ret_pct, with_audit=True,
        )
        # Arm 2: Original fixed 2R reference (target_exit_mode=2) with exact same gate & common signals.
        m2, a2 = _simulate_with_audit(
            cohort_base, sig_common["trend"], sig_common["ob"], sig_common["ob_high"], sig_common["ob_low"],
            sig_common["rl"], sig_common["rs"], ctx.market, ctx.dates, ctx.minutes,
            p_vec, intraday_flag, cost_bps, entry_policy, participation,
            2, audit_hint, ctx.tf, ctx.daily_regime, ctx.bench_ret_pct, with_audit=True,
        )
        # Arm 0: Legacy 2R on unfiltered baseline signals (selection/coverage reference only).
        m0, _a0 = _simulate_with_audit(
            cohort_base, sig_legacy["trend"], sig_legacy["ob"], sig_legacy["ob_high"], sig_legacy["ob_low"],
            cohort_base["nans_f32"], cohort_base["nans_f32"], ctx.market, ctx.dates, ctx.minutes,
            p_vec, intraday_flag, cost_bps, entry_policy, participation,
            0, int(row["base_signals"]), ctx.tf, ctx.daily_regime, ctx.bench_ret_pct, with_audit=False,
        )

        row.update({
            "status": "ok",
            "theory_ret_pct": m1["net_return_pct"],
            "theory_dd_pct": m1["max_drawdown_pct"],
            "theory_sharpe": m1["annualized_sharpe"],
            "theory_pf": m1["profit_factor"],
            "theory_wr_pct": m1["win_rate_pct"],
            "theory_trades": m1["trades"],
            "theory_fees": m1["total_fees"],
            "theory_tp1_exits": a1["tp1_exits"],
            "theory_tp2_exits": a1["tp2_exits"],
            "theory_stop_exits": a1["stop_exits"],
            "theory_timeout_exits": a1["timeout_exits"],
            "theory_sqoff_exits": a1["sqoff_exits"],
            "theory_liq_exits": a1["liq_exits"],
            "theory_avg_net_r": a1["avg_net_r"],
            "theory_med_tp1_raw_r": a1["med_tp1_raw_r"],
            "matched2r_ret_pct": m2["net_return_pct"],
            "matched2r_dd_pct": m2["max_drawdown_pct"],
            "matched2r_sharpe": m2["annualized_sharpe"],
            "matched2r_pf": m2["profit_factor"],
            "matched2r_wr_pct": m2["win_rate_pct"],
            "matched2r_trades": m2["trades"],
            "matched2r_fees": m2["total_fees"],
            "matched2r_tp1_exits": a2["tp1_exits"],
            "matched2r_tp2_exits": a2["tp2_exits"],
            "matched2r_stop_exits": a2["stop_exits"],
            "matched2r_timeout_exits": a2["timeout_exits"],
            "matched2r_sqoff_exits": a2["sqoff_exits"],
            "matched2r_liq_exits": a2["liq_exits"],
            "matched2r_avg_net_r": a2["avg_net_r"],
            "matched2r_med_tp1_raw_r": a2["med_tp1_raw_r"],
            "legacy2r_ret_pct": m0["net_return_pct"],
            "legacy2r_dd_pct": m0["max_drawdown_pct"],
            "legacy2r_sharpe": m0["annualized_sharpe"],
            "legacy2r_pf": m0["profit_factor"],
            "legacy2r_wr_pct": m0["win_rate_pct"],
            "legacy2r_trades": m0["trades"],
            "legacy2r_fees": m0["total_fees"],
            "delta_ret_pct": _delta_float(m1["net_return_pct"], m2["net_return_pct"]),
            "delta_dd_pct": _delta_float(m1["max_drawdown_pct"], m2["max_drawdown_pct"]),
            "delta_sharpe": _delta_float(m1["annualized_sharpe"], m2["annualized_sharpe"]),
            "delta_pf": _delta_float(m1["profit_factor"], m2["profit_factor"]),
            "delta_wr_pct": _delta_float(m1["win_rate_pct"], m2["win_rate_pct"]),
            "delta_trades": int(m1["trades"]) - int(m2["trades"]),
            "delta_fees": _delta_float(m1["total_fees"], m2["total_fees"]),
            "selection_delta_ret_pct": _delta_float(m2["net_return_pct"], m0["net_return_pct"]),
            "selection_delta_trades": int(m2["trades"]) - int(m0["trades"]),
            "bench_ret_pct": m1["bench_ret_pct"],
            "days_in_fold": m1["days_in_fold"],
            "exit_audit_ok": int(a1["tp2_exits"] == 0 and a2["tp2_exits"] == 0),
        })
        if a1["audit_truncated"] or a2["audit_truncated"]:
            row["notes"] = (row["notes"] + "; " if row["notes"] else "") + "exit audit truncated (buffer cap)"
    except Exception as exc:
        row["status"] = "error"
        row["error_msg"] = f"{type(exc).__name__}: {exc}"
    row["runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    row["created_utc"] = _iso_utc(_utc_now())
    return row


def _slice_target_array(ctx: wide_run.PanelContext, arr_raw: Any, key: str) -> np.ndarray:
    arr = np.asarray(arr_raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != ctx.n_sym:
        raise ValueError(f"Target feature {key!r} has invalid shape {arr.shape}, expected (*, {ctx.n_sym})")
    if arr.shape[0] == ctx.t_full:
        return np.ascontiguousarray(arr[ctx.trade_start:], dtype=np.float32)
    if arr.shape[0] == ctx.t_trade:
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise ValueError(
        f"Target feature {key!r} length {arr.shape[0]} matches neither t_full={ctx.t_full} nor t_trade={ctx.t_trade}"
    )


def _prepare_variant_targets(
    ctx: wide_run.PanelContext,
    psig: wide_run.PreparedSignal,
    spec: TargetVariantSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if spec.long_key not in ctx.features or spec.short_key not in ctx.features:
        raise KeyError(f"Missing target feature key(s) {spec.long_key!r}/{spec.short_key!r} for {spec.variant_id}")
    rl_in = _slice_target_array(ctx, ctx.features[spec.long_key], spec.long_key)
    rs_in = _slice_target_array(ctx, ctx.features[spec.short_key], spec.short_key)
    return _build_common_target_pack_numba(
        psig.ob, psig.ob_high, psig.ob_low, rl_in, rs_in, ctx.o, ctx.dates,
        1 if ctx.tf in ("1h", "2h") else 0, int(psig.entry_policy),
    )


# ---------------------------------------------------------------------------
# Summary, CSV exports, and compact Markdown report
# ---------------------------------------------------------------------------

def _compound_pct(rets: Sequence[float]) -> Optional[float]:
    if not rets:
        return None
    acc = 1.0
    for r in rets:
        acc *= (1.0 + r / 100.0)
    return (acc - 1.0) * 100.0


def _build_summary_rows(paired_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for r in paired_rows:
        if r.get("status") not in ("ok", "sparse_zero_eligible"):
            continue
        key = (
            r["variant_id"], r["strategy"], int(r["optional"]), r["rule_kind"],
            r["tf"], r["sleeve"], int(r["side_mode"]), r["side_label"],
            r["category"], float(r["cost_bps"]),
        )
        groups.setdefault(key, []).append(r)

    summary: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        items = sorted(groups[key], key=lambda x: int(x["year"]))
        (vid, strat, opt, rkind, tf, sleeve, sm, slabel, cat, bps) = key
        years = [int(x["year"]) for x in items]
        ok_items = [x for x in items if x["status"] == "ok"]

        base_sig = sum(int(x["base_signals"] or 0) for x in items)
        comm_sig = sum(int(x["common_signals"] or 0) for x in items)
        miss_tot = sum(int(x["miss_target_long"] or 0) + int(x["miss_target_short"] or 0) for x in items)
        wrong_tot = sum(int(x["wrong_side_long"] or 0) + int(x["wrong_side_short"] or 0) for x in items)
        thru_tot = sum(int(x["diag_next_open_thru_long"] or 0) + int(x["diag_next_open_thru_short"] or 0) for x in items)
        cov_pct = (100.0 * comm_sig / base_sig) if base_sig > 0 else 0.0

        t_rets = [float(x["theory_ret_pct"]) for x in items if _safe_float(x["theory_ret_pct"]) is not None]
        m_rets = [float(x["matched2r_ret_pct"]) for x in items if _safe_float(x["matched2r_ret_pct"]) is not None]
        l_rets = [float(x["legacy2r_ret_pct"]) for x in items if _safe_float(x["legacy2r_ret_pct"]) is not None]
        d_rets = [float(x["delta_ret_pct"]) for x in items if _safe_float(x["delta_ret_pct"]) is not None]
        d_sh = [float(x["delta_sharpe"]) for x in ok_items if _safe_float(x["delta_sharpe"]) is not None]
        d_dd = [float(x["delta_dd_pct"]) for x in ok_items if _safe_float(x["delta_dd_pct"]) is not None]
        d_wr = [float(x["delta_wr_pct"]) for x in ok_items if _safe_float(x["delta_wr_pct"]) is not None]
        sel_d = [float(x["selection_delta_ret_pct"]) for x in items if _safe_float(x["selection_delta_ret_pct"]) is not None]

        sel_d_rets = [float(x["delta_ret_pct"]) for x in items if int(x["year"]) in (2023, 2024) and _safe_float(x["delta_ret_pct"]) is not None]
        val25_d = [float(x["delta_ret_pct"]) for x in items if int(x["year"]) == 2025 and _safe_float(x["delta_ret_pct"]) is not None]
        val26_d = [float(x["delta_ret_pct"]) for x in items if int(x["year"]) == 2026 and _safe_float(x["delta_ret_pct"]) is not None]

        t_comp = _compound_pct(t_rets)
        m_comp = _compound_pct(m_rets)
        l_comp = _compound_pct(l_rets)
        comp_delta = _delta_float(t_comp, m_comp)

        summary.append({
            "variant_id": vid,
            "strategy": strat,
            "optional": opt,
            "rule_kind": rkind,
            "tf": tf,
            "sleeve": sleeve,
            "side_mode": sm,
            "side_label": slabel,
            "category": cat,
            "cost_bps": bps,
            "years": ",".join(str(y) for y in years),
            "n_years": len(items),
            "n_years_ok": len(ok_items),
            "base_signals": base_sig,
            "miss_target_total": miss_tot,
            "wrong_side_total": wrong_tot,
            "common_signals": comm_sig,
            "coverage_pct": round(cov_pct, 2),
            "diag_next_open_thru_total": thru_tot,
            "theory_comp_ret_pct": t_comp,
            "matched2r_comp_ret_pct": m_comp,
            "legacy2r_comp_ret_pct": l_comp,
            "comp_delta_ret_pct": comp_delta,
            "mean_annual_delta_ret_pct": (sum(d_rets) / len(d_rets)) if d_rets else None,
            "sel_2324_mean_delta_ret_pct": (sum(sel_d_rets) / len(sel_d_rets)) if sel_d_rets else None,
            "val_2025_delta_ret_pct": val25_d[0] if val25_d else None,
            "latest_2026_delta_ret_pct": val26_d[0] if val26_d else None,
            "mean_delta_sharpe": (sum(d_sh) / len(d_sh)) if d_sh else None,
            "mean_delta_dd_pct": (sum(d_dd) / len(d_dd)) if d_dd else None,
            "mean_delta_wr_pct": (sum(d_wr) / len(d_wr)) if d_wr else None,
            "mean_selection_delta_ret_pct": (sum(sel_d) / len(sel_d)) if sel_d else None,
            "worst_fold_delta_ret_pct": min(d_rets) if d_rets else None,
            "years_improved": sum(1 for d in d_rets if d > 0.0),
            "theory_trades_total": sum(int(x["theory_trades"] or 0) for x in items),
            "matched2r_trades_total": sum(int(x["matched2r_trades"] or 0) for x in items),
            "theory_tp1_exits": sum(int(x["theory_tp1_exits"] or 0) for x in items),
            "matched2r_tp1_exits": sum(int(x["matched2r_tp1_exits"] or 0) for x in items),
            "all_exit_audits_ok": int(all(int(x["exit_audit_ok"] or 0) == 1 for x in ok_items)),
        })
    return summary


def _render_report_md(
    paired_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    missing_rows: Sequence[Mapping[str, Any]],
    progress: Mapping[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Matched Theory-Exit NSE Experiment Report")
    lines.append("")
    lines.append(f"- Status: `{progress.get('status')}` | Updated: `{progress.get('updated_utc')}` | Version: `{SCRIPT_VERSION}`")
    lines.append(f"- Paired rows: `{len(paired_rows)}` | Summary rows: `{len(summary_rows)}` | Missing/closed rows: `{len(missing_rows)}`")
    lines.append("- Mode 1 (`theory_tp`): frozen absolute structural target from completed signal bar (`room_long`/`room_short`), one full exit, `tp2` off.")
    lines.append("- Mode 2 (`fixed_2r_matched`): original fixed 2R reference with exact same target validity, eligibility, and fill-through-target gate as Mode 1.")
    lines.append("- Mode 0 (`legacy_2r_all`): legacy 2R on unfiltered baseline signals (reference only to isolate eligibility/selection effect).")
    lines.append("- Fold roles: 2023/2024 = `selection`, 2025 = `validation`, 2026 = `examined_latest` (previously examined; no new independent holdout). Targets are prechosen and NOT optimized on 2025/2026.")
    lines.append("- Each annual simulation resets capital. Compound columns summarize the arithmetic across annual returns. The paired CSV shows each annual result separately.")
    lines.append("- The next-open diagnostic checks the adjacent panel open. On hourly panels it counts only same-session observations. The execution engine applies each sleeve's actual entry and square-off rules.")
    lines.append("")

    lines.append("## 1. Prechosen Target Rules & Adaptations")
    lines.append("| Variant | Module | Rule Kind | Optional | TFs | Source Basis | Adaptation / Notes |")
    lines.append("|---|---|---|---|---|---|---|")
    for sp in THEORY_VARIANTS:
        lines.append(
            f"| `{sp.variant_id}` | `{sp.signals_module}` | `{sp.rule_kind}` | "
            f"{'yes' if sp.optional else 'no'} | `{','.join(sp.supported_tfs)}` | {sp.source} | {sp.notes} |"
        )
    lines.append("")
    lines.append("Excluded families (no invented targets):")
    for note in EXCLUDED_NOTES:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## 2. Coverage Summary (Pooled Across Evaluated Years)")
    cov_seen = set()
    cov_rows: List[Mapping[str, Any]] = []
    for sr in summary_rows:
        ck = (sr["variant_id"], sr["tf"], sr["sleeve"], sr["side_label"], sr["category"])
        if ck not in cov_seen:
            cov_seen.add(ck)
            cov_rows.append(sr)
    if cov_rows:
        lines.append("| Variant | TF | Sleeve | Side | Cohort | Base Sigs | Missing Tgt | Wrong Side | Common | Cov% | NextOpen<=Tgt* |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in cov_rows:
            lines.append(
                f"| `{r['variant_id']}` | {r['tf']} | {r['sleeve']} | {r['side_label']} | `{r['category']}` | "
                f"{r['base_signals']} | {r['miss_target_total']} | {r['wrong_side_total']} | "
                f"{r['common_signals']} | {_fmt(r['coverage_pct'], 1, '%')} | {r['diag_next_open_thru_total']} |"
            )
        lines.append("")
        lines.append("*`NextOpen<=Tgt` is a signal-level diagnostic for next-open entries where the next bar's open gaps at/through the target; actual engine fills also depend on slots/cash/EOD rules.")
    else:
        lines.append("_No evaluated coverage rows yet._")
    lines.append("")

    for section_title, opt_flag in (
        ("## 3. Core Theory-Exit vs Matched 2R Summary", 0),
        ("## 4. Optional Opening-Gap Origin Controls", 1),
    ):
        lines.append(section_title)
        sub = [r for r in summary_rows if int(r["optional"]) == opt_flag]
        if not sub:
            lines.append("_No rows._")
            lines.append("")
            continue
        lines.append(
            "| Variant | TF | Sleeve | Side | Cohort | bps | Yrs | Theory Comp% | Match2R Comp% | Delta% | "
            "23-24 MeanD% | 2025 D% | 2026 D% | D Sharpe | D DD% | SelD% | Impr | Trades (T/2R) | AudOK |"
        )
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sub:
            lines.append(
                f"| `{r['variant_id']}` | {r['tf']} | {r['sleeve']} | {r['side_label']} | `{r['category']}` | "
                f"{_fmt(r['cost_bps'], 0)} | {r['n_years_ok']}/{r['n_years']} | "
                f"{_fmt(r['theory_comp_ret_pct'], 2)} | {_fmt(r['matched2r_comp_ret_pct'], 2)} | "
                f"{_fmt(r['comp_delta_ret_pct'], 2)} | {_fmt(r['sel_2324_mean_delta_ret_pct'], 2)} | "
                f"{_fmt(r['val_2025_delta_ret_pct'], 2)} | {_fmt(r['latest_2026_delta_ret_pct'], 2)} | "
                f"{_fmt(r['mean_delta_sharpe'], 2)} | {_fmt(r['mean_delta_dd_pct'], 2)} | "
                f"{_fmt(r['mean_selection_delta_ret_pct'], 2)} | {r['years_improved']}/{r['n_years']} | "
                f"{r['theory_trades_total']}/{r['matched2r_trades_total']} | {r['all_exit_audits_ok']} |"
            )
        lines.append("")

    lines.append("## 5. Per-Year Paired Breakdown (Primary Cohort, 10 bps)")
    yr_sub = [
        r for r in paired_rows
        if r.get("category") == "all_ordinary_equity" and abs(float(r.get("cost_bps", -1.0)) - 10.0) < 1e-6
    ]
    if yr_sub:
        lines.append(
            "| Variant | Yr | Role | TF | Sleeve | Side | Cov% | T Ret% | 2R Ret% | D Ret% | "
            "T Sh | 2R Sh | T TP1 | 2R TP1 | T AvgR | 2R AvgR |"
        )
        lines.append("|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in yr_sub:
            lines.append(
                f"| `{r['variant_id']}` | {r['year']} | {r['fold_role']} | {r['tf']} | {r['sleeve']} | {r['side_label']} | "
                f"{_fmt(r['coverage_pct'], 1)} | {_fmt(r['theory_ret_pct'], 2)} | {_fmt(r['matched2r_ret_pct'], 2)} | "
                f"{_fmt(r['delta_ret_pct'], 2)} | {_fmt(r['theory_sharpe'], 2)} | {_fmt(r['matched2r_sharpe'], 2)} | "
                f"{r['theory_tp1_exits']} | {r['matched2r_tp1_exits']} | "
                f"{_fmt(r['theory_avg_net_r'], 2)} | {_fmt(r['matched2r_avg_net_r'], 2)} |"
            )
    else:
        lines.append("_No 10 bps all_ordinary_equity rows yet._")
    lines.append("")

    lines.append("## 6. Closed / Missing / Not-Applicable Variants")
    if missing_rows:
        lines.append("| Variant | Year | TF | Cohort | Status | Reason |")
        lines.append("|---|---:|---|---|---|---|")
        for m in missing_rows:
            lines.append(
                f"| `{m['variant_id']}` | {m['year']} | {m['tf']} | `{m['category']}` | `{m['status']}` | {m['reason']} |"
            )
    else:
        lines.append("_None recorded._")
    lines.append("")

    warns = list(progress.get("warnings", []))
    if warns:
        lines.append("## 7. Warnings")
        for w in warns[-30:]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _export_outputs(db: TheoryExitDB, run_dir: Path, progress: Mapping[str, Any]) -> None:
    paired_rows = db.fetch_all_paired()
    missing_rows = db.fetch_all_missing()
    summary_rows = _build_summary_rows(paired_rows)

    paired_cols = [
        "pair_id", "variant_id", "strategy", "signals_module", "optional", "rule_kind",
        "profile", "year", "fold_role", "tf", "sleeve", "side_mode", "side_label",
        "category", "stock_count", "cost_bps", "participation", "entry_policy", "lots_source", "status",
        "base_signals", "base_long", "base_short", "miss_target_long", "miss_target_short",
        "wrong_side_long", "wrong_side_short", "common_signals", "common_long", "common_short",
        "coverage_pct", "diag_next_open_thru_long", "diag_next_open_thru_short",
        "theory_ret_pct", "theory_dd_pct", "theory_sharpe", "theory_pf", "theory_wr_pct",
        "theory_trades", "theory_fees", "theory_tp1_exits", "theory_tp2_exits", "theory_stop_exits",
        "theory_timeout_exits", "theory_sqoff_exits", "theory_liq_exits", "theory_avg_net_r", "theory_med_tp1_raw_r",
        "matched2r_ret_pct", "matched2r_dd_pct", "matched2r_sharpe", "matched2r_pf", "matched2r_wr_pct",
        "matched2r_trades", "matched2r_fees", "matched2r_tp1_exits", "matched2r_tp2_exits", "matched2r_stop_exits",
        "matched2r_timeout_exits", "matched2r_sqoff_exits", "matched2r_liq_exits", "matched2r_avg_net_r", "matched2r_med_tp1_raw_r",
        "legacy2r_ret_pct", "legacy2r_dd_pct", "legacy2r_sharpe", "legacy2r_pf", "legacy2r_wr_pct",
        "legacy2r_trades", "legacy2r_fees",
        "delta_ret_pct", "delta_dd_pct", "delta_sharpe", "delta_pf", "delta_wr_pct", "delta_trades", "delta_fees",
        "selection_delta_ret_pct", "selection_delta_trades",
        "bench_ret_pct", "days_in_fold", "exit_audit_ok", "notes", "error_msg", "runtime_ms", "created_utc",
    ]
    summary_cols = [
        "variant_id", "strategy", "optional", "rule_kind", "tf", "sleeve", "side_mode", "side_label",
        "category", "cost_bps", "years", "n_years", "n_years_ok",
        "base_signals", "miss_target_total", "wrong_side_total", "common_signals", "coverage_pct",
        "diag_next_open_thru_total",
        "theory_comp_ret_pct", "matched2r_comp_ret_pct", "legacy2r_comp_ret_pct", "comp_delta_ret_pct",
        "mean_annual_delta_ret_pct", "sel_2324_mean_delta_ret_pct", "val_2025_delta_ret_pct", "latest_2026_delta_ret_pct",
        "mean_delta_sharpe", "mean_delta_dd_pct", "mean_delta_wr_pct", "mean_selection_delta_ret_pct",
        "worst_fold_delta_ret_pct", "years_improved",
        "theory_trades_total", "matched2r_trades_total", "theory_tp1_exits", "matched2r_tp1_exits",
        "all_exit_audits_ok",
    ]
    cov_cols = [
        "variant_id", "strategy", "optional", "year", "fold_role", "tf", "sleeve", "side_label", "category",
        "stock_count", "base_signals", "base_long", "base_short",
        "miss_target_long", "miss_target_short", "wrong_side_long", "wrong_side_short",
        "common_signals", "common_long", "common_short", "coverage_pct",
        "diag_next_open_thru_long", "diag_next_open_thru_short",
    ]
    miss_cols = ["variant_id", "year", "tf", "category", "status", "reason", "created_utc"]

    _write_csv(run_dir / "theory_exits_paired.csv", paired_cols, paired_rows)
    _write_csv(run_dir / "theory_exits_summary.csv", summary_cols, summary_rows)
    _write_csv(run_dir / "theory_exits_coverage.csv", cov_cols, paired_rows)
    _write_csv(run_dir / "theory_exits_missing.csv", miss_cols, missing_rows)
    _atomic_write_text(run_dir / "report.md", _render_report_md(paired_rows, summary_rows, missing_rows, progress))
    _atomic_write_json(run_dir / "progress.json", progress)


# ---------------------------------------------------------------------------
# Synthetic self-test (verifies engine modes 0/1/2 + pipeline formatting)
# ---------------------------------------------------------------------------

def _make_unit_arrays(t_len: int, side: int, entry_px: float, stop_px: float, target_px: float,
                      o_vals: Sequence[float], h_vals: Sequence[float], l_vals: Sequence[float], c_vals: Sequence[float],
                      entry_policy: int = 3):
    o = np.asarray(o_vals, dtype=np.float32).reshape(t_len, 1)
    h = np.asarray(h_vals, dtype=np.float32).reshape(t_len, 1)
    l = np.asarray(l_vals, dtype=np.float32).reshape(t_len, 1)
    c = np.asarray(c_vals, dtype=np.float32).reshape(t_len, 1)
    v = np.full((t_len, 1), 1_000_000.0, dtype=np.float32)
    vavg = np.full((t_len, 1), 1_000_000.0, dtype=np.float32)
    atr = np.full((1, t_len, 1), 2.0, dtype=np.float32)
    trend = np.zeros((1, t_len, 1), dtype=np.int8)
    ob = np.zeros((t_len, 1), dtype=np.int8)
    ob_h = np.full((t_len, 1), np.nan, dtype=np.float32)
    ob_l = np.full((t_len, 1), np.nan, dtype=np.float32)
    z = np.zeros((t_len, 1), dtype=np.int8)
    rl = np.full((t_len, 1), np.nan, dtype=np.float32)
    rs = np.full((t_len, 1), np.nan, dtype=np.float32)
    mkt = np.full((t_len, 3), np.nan, dtype=np.float64)
    dates = np.array([20240101 + i for i in range(t_len)], dtype=np.int64)
    minutes = np.full(t_len, 915, dtype=np.int64)

    if side > 0:
        ob[0, 0] = 1
        ob_h[0, 0] = np.float32(entry_px)
        ob_l[0, 0] = np.float32(stop_px)
        trend[0, 0, 0] = 1
        rl[0, 0] = np.float32(target_px)
    else:
        ob[0, 0] = 2
        ob_h[0, 0] = np.float32(stop_px)
        ob_l[0, 0] = np.float32(entry_px)
        trend[0, 0, 0] = -1
        rs[0, 0] = np.float32(target_px)
    p = wide_run._pack_param_vec(
        _theory_params("intraday" if side < 0 else "delivery", "1d", 1 if side < 0 else 0, entry_policy),
        1,
    )
    # Override partial/tp2 in case test checks engine enforcement directly.
    if side < 0:
        minutes = np.array([555 + 60 * i for i in range(t_len)], dtype=np.int64)
        dates = np.full(t_len, 20240102, dtype=np.int64)
    return (o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, rl, rs, mkt, dates, minutes, p)


def _run_self_test(out_base: Path) -> int:
    print("[self-test] Running engine mode 0/1/2 unit invariants...", flush=True)

    # 1) Backward compatibility: omitted target_exit_mode == target_exit_mode=0.
    args_long = _make_unit_arrays(
        5, 1, 100.0, 95.0, 103.0,
        [100, 100, 101, 104, 105],
        [101, 102, 104, 112, 106],
        [99, 98, 100, 103, 104],
        [100, 101, 103, 111, 105],
        entry_policy=3,
    )
    o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = args_long
    m_def, e_def = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None)
    m_z0, e_z0 = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 0)
    assert np.array_equal(m_def, m_z0) and np.array_equal(e_def, e_z0), "mode=0 must match omitted arg identically"

    # 2) Long mode 1 exits at exact structural target 103 (bar 2) while mode 2 exits at 2R = 110 (bar 3).
    p_force = p.copy()
    p_force[engine_mod.P_PARTIAL] = 0.5
    p_force[engine_mod.P_TP2] = 4.0
    aud1 = np.zeros((10, 14), dtype=np.float64)
    aud2 = np.zeros((10, 14), dtype=np.float64)
    m1, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p_force, 0, 0.0, 0.0, aud1, 3, 0, 0.0, 0.0, None, 1)
    m2, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p_force, 0, 0.0, 0.0, aud2, 3, 0, 0.0, 0.0, None, 2)
    assert int(m1[2]) == 1 and int(m2[2]) == 1, f"expected 1 trade each, got {m1[2]}, {m2[2]}"
    s1 = _summarize_audit(aud1, False)
    s2 = _summarize_audit(aud2, False)
    assert s1["tp1_exits"] == 1 and s1["tp2_exits"] == 0, f"mode 1 must full-exit at TP1: {s1}"
    assert s2["tp1_exits"] == 1 and s2["tp2_exits"] == 0, f"mode 2 must full-exit at TP1: {s2}"
    assert abs(aud1[0, 8] - 103.0) < 1e-5 and int(aud1[0, 0]) == 2, f"mode 1 wrong exit: {aud1[0]}"
    assert abs(aud2[0, 8] - 110.0) < 1e-5 and int(aud2[0, 0]) == 3, f"mode 2 wrong exit: {aud2[0]}"

    # 3) Short mode 1 exits at 97 (bar 2) while mode 2 exits at 2R = 90 (bar 3).
    args_s = _make_unit_arrays(
        5, -1, 100.0, 105.0, 97.0,
        [100, 100, 99, 96, 95],
        [101, 102, 100, 97, 96],
        [99, 98, 96, 89, 94],
        [100, 99, 97, 90, 95],
        entry_policy=3,
    )
    o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = args_s
    as1 = np.zeros((10, 14), dtype=np.float64)
    as2 = np.zeros((10, 14), dtype=np.float64)
    ms1, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 1, 0.0, 0.0, as1, 3, 0, 0.0, 0.0, None, 1)
    ms2, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 1, 0.0, 0.0, as2, 3, 0, 0.0, 0.0, None, 2)
    assert int(ms1[2]) == 1 and int(ms2[2]) == 1
    assert abs(as1[0, 8] - 97.0) < 1e-5 and int(as1[0, 0]) == 2
    assert abs(as2[0, 8] - 90.0) < 1e-5 and int(as2[0, 0]) == 3

    # 4) Missing, non-positive, and wrong-side targets rejected in BOTH modes 1 & 2, still traded in mode 0.
    for bad_tgt in (float("nan"), 0.0, -5.0, 100.0, 99.0):
        o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = _make_unit_arrays(
            4, 1, 100.0, 95.0, bad_tgt, [100, 100, 101, 102], [101, 102, 104, 105], [99, 98, 100, 101], [100, 101, 103, 104], 3
        )
        mb0, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 0)
        mb1, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 1)
        mb2, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 2)
        assert int(mb0[2]) == 1 and int(mb1[2]) == 0 and int(mb2[2]) == 0, f"bad_tgt={bad_tgt} leaked"

    # 5) Fill-through-target discarded in BOTH modes 1 & 2 (long gap above 103; short gap below 97).
    o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = _make_unit_arrays(
        4, 1, 100.0, 95.0, 103.0, [100, 104, 105, 106], [101, 106, 107, 108], [99, 103, 104, 105], [100, 105, 106, 107], 3
    )
    mg1, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 1)
    mg2, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 2)
    assert int(mg1[2]) == 0 and int(mg2[2]) == 0, "long fill through target must discard in both arms"

    o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = _make_unit_arrays(
        4, -1, 100.0, 105.0, 97.0, [100, 96, 95, 94], [101, 97, 96, 95], [99, 94, 93, 92], [100, 95, 94, 93], 3
    )
    ms_g1, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 1, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 1)
    ms_g2, _ = engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 1, 0.0, 0.0, None, 3, 0, 0.0, 0.0, None, 2)
    assert int(ms_g1[2]) == 0 and int(ms_g2[2]) == 0, "short fill through target must discard in both arms"

    # 6) Same-bar conservative stop-first handling intact (both stop & target touched on bar 2).
    o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, rl, rs, mkt, dt, mn, p = _make_unit_arrays(
        4, 1, 100.0, 95.0, 103.0, [100, 100, 100, 100], [101, 106, 112, 101], [99, 96, 94, 99], [100, 101, 104, 100], 3
    )
    ac1 = np.zeros((10, 14), dtype=np.float64)
    ac2 = np.zeros((10, 14), dtype=np.float64)
    engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, ac1, 3, 0, 0.0, 0.0, None, 1)
    engine_mod.simulate(o, h, l, c, v, vavg, atr, tr, ob, obh, obl, z, z, rl, rs, mkt, dt, mn, p, 0, 0.0, 0.0, ac2, 3, 0, 0.0, 0.0, None, 2)
    assert int(ac1[0, 12]) == 4 and int(ac2[0, 12]) == 4, "same-bar stop-first must trigger reason 4"

    # 7) End-to-end synthetic DB + CSV + Markdown formatting test.
    run_dir = _resolve_run_dir(out_base, smoke=False, self_test=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    db = TheoryExitDB(run_dir / "theory_exits.sqlite")
    t_len, n_sym = 80, 4
    rng = np.random.default_rng(42)
    rets = rng.normal(0.001, 0.015, size=(t_len, n_sym)).astype(np.float32)
    close_s = (100.0 * np.cumprod(1.0 + rets, axis=0)).astype(np.float32)
    open_s = np.vstack([close_s[:1], close_s[:-1]]).astype(np.float32)
    high_s = (np.maximum(open_s, close_s) * 1.01).astype(np.float32)
    low_s = (np.minimum(open_s, close_s) * 0.99).astype(np.float32)
    vol_s = np.full((t_len, n_sym), 500_000.0, dtype=np.float32)
    dates_s = np.array([20240101 + (i // 20) * 100 + (i % 20) + 1 for i in range(t_len)], dtype=np.int64)
    panel = {
        "o": open_s, "h": high_s, "l": low_s, "c": close_s, "v": vol_s,
        "dates": dates_s, "minutes": np.full(t_len, 915, dtype=np.int64),
        "trade_start": 20, "symbols": ["SYM0", "SYM1", "SYM2", "SYM3"],
        "isin": ["INE000000001", "INE000000002", "INE000000003", "INE000000004"],
        "security": ["NORMAL"] * n_sym,
        "prior_turnover": np.array([100e7, 80e7, 60e7, 40e7], dtype=np.float64),
        "prior_days": np.array([250, 250, 250, 250], dtype=np.float64),
        "age": np.full((t_len, n_sym), 250.0, dtype=np.float32),
        "bench_o": open_s[:, 0], "bench_h": high_s[:, 0], "bench_l": low_s[:, 0], "bench_c": close_s[:, 0],
    }
    ctx = wide_run.PanelContext(2024, "1d", panel, sig_mod, {}, False, {}, False)
    spec = THEORY_VARIANTS[1]  # turtle_soup__prev_week_hl
    psig = ctx.build_signal(sig_mod, spec.strategy, 0)
    # Inject deterministic signals covering valid, missing, wrong-side, and gap-through cases.
    ob_inj = psig.ob.copy()
    obh_inj = psig.ob_high.copy()
    obl_inj = psig.ob_low.copy()
    tr_inj = psig.trend.copy()
    ob_inj[5, 0] = 1; obh_inj[5, 0] = close_s[25, 0]; obl_inj[5, 0] = close_s[25, 0] * 0.96; tr_inj[0, 5, 0] = 1
    psig_inj = wide_run.PreparedSignal(
        spec.strategy, 0, 3, "selftest", ob_inj, obh_inj, obl_inj, tr_inj,
        psig.eligible_bars, int(np.sum(ob_inj == 1)), int(np.sum(ob_inj == 2)), 0, n_sym,
    )
    rl_in = np.full((ctx.t_trade, n_sym), np.nan, dtype=np.float32)
    rs_in = np.full((ctx.t_trade, n_sym), np.nan, dtype=np.float32)
    rl_in[5, 0] = np.float32(close_s[25, 0] * 1.03)
    ob_c, obh_c, obl_c, tr_c, rl_c, rs_c, st_code, nxt_thru = _build_common_target_pack_numba(
        psig_inj.ob, psig_inj.ob_high, psig_inj.ob_low, rl_in, rs_in, ctx.o, ctx.dates, 0, 3
    )
    sp = ctx.cohorts["all_ordinary_equity"]
    cov = _coverage_for_indices_numba(psig_inj.ob, st_code, nxt_thru, sp.indices)
    cb = ctx.get_cohort_base("all_ordinary_equity", 2048.0)
    row_tpl = {
        "pair_id": _make_pair_id(spec.variant_id, 0, 2024, "1d", "delivery", 0, sp.category, sp.cohort_hash, 10.0, DEFAULT_PARTICIPATION, ctx.lots_source),
        "variant_id": spec.variant_id, "strategy": spec.strategy, "signals_module": spec.signals_module,
        "optional": int(spec.optional), "rule_kind": spec.rule_kind, "profile": 0, "year": 2024,
        "fold_role": "selection", "tf": "1d", "sleeve": "delivery", "side_mode": 0, "side_label": "long",
        "category": sp.category, "cohort_hash": sp.cohort_hash, "stock_count": sp.stock_count,
        "cost_bps": 10.0, "participation": DEFAULT_PARTICIPATION, "entry_policy": 3, "lots_source": ctx.lots_source,
        "status": "pending", "base_signals": cov[0] + cov[1], "base_long": cov[0], "base_short": cov[1],
        "miss_target_long": cov[2], "miss_target_short": cov[3], "wrong_side_long": cov[4], "wrong_side_short": cov[5],
        "common_signals": cov[6] + cov[7], "common_long": cov[6], "common_short": cov[7],
        "coverage_pct": round(100.0 * (cov[6] + cov[7]) / max(1, cov[0] + cov[1]), 2),
        "diag_next_open_thru_long": cov[8], "diag_next_open_thru_short": cov[9],
        "notes": "synthetic self-test", "error_msg": "", "runtime_ms": 0.0, "created_utc": _iso_utc(_utc_now()),
    }
    res = _run_paired_task(
        ctx, cb,
        {"ob": ob_c, "ob_high": obh_c, "ob_low": obl_c, "trend": tr_c, "rl": rl_c, "rs": rs_c},
        {"ob": psig_inj.ob, "ob_high": psig_inj.ob_high, "ob_low": psig_inj.ob_low, "trend": psig_inj.trend},
        {"row_template": row_tpl},
    )
    assert res["status"] == "ok" and res["exit_audit_ok"] == 1, f"self-test task failed: {res}"
    db.insert_paired_rows([res])
    db.upsert_missing([{
        "variant_id": "ict22_mid__prev_day_hl", "year": 2024, "tf": "1w", "category": "ALL",
        "status": "not_applicable", "reason": "prior session extreme equals prior week extreme on 1w bars",
        "created_utc": _iso_utc(_utc_now()),
    }])
    progress = {
        "status": "selftest_passed",
        "updated_utc": _iso_utc(_utc_now()),
        "warnings": [],
    }
    _export_outputs(db, run_dir, progress)
    db.close()
    for fname in ("theory_exits_paired.csv", "theory_exits_summary.csv", "theory_exits_coverage.csv", "theory_exits_missing.csv", "report.md", "progress.json"):
        assert (run_dir / fname).exists(), f"missing output {fname}"
    print(f"[self-test] PASSED. Artifacts written under {run_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _load_panel_readonly(
    data_mod: Any,
    data_dir: Path,
    cache_dir: Path,
    year: int,
    tf: str,
    cap_map: Mapping[Tuple[int, str], str],
    cap_available: bool,
    ind_map: Mapping[str, str],
    ind_available: bool,
    warnings: List[str],
    max_cache_mb: int = 512,
) -> Optional[wide_run.PanelContext]:
    try:
        panel = data_mod.load_panel(data_dir, cache_dir, int(year), str(tf), cohort="all", min_etf_sessions=0)
    except Exception as exc:
        warnings.append(f"load_panel({year}, {tf}) failed: {type(exc).__name__}: {exc}")
        return None
    if panel is None:
        warnings.append(f"load_panel({year}, {tf}) returned None")
        return None
    try:
        ctx = wide_run.PanelContext(
            year=year, tf=tf, panel=panel, signals_mod=sig_mod,
            cap_map=cap_map, cap_available=cap_available,
            ind_map=ind_map, ind_available=ind_available,
            max_cache_bytes=max_cache_mb * 1024 * 1024,
        )
    except Exception as exc:
        warnings.append(f"PanelContext({year}, {tf}) failed: {type(exc).__name__}: {exc}")
        return None
    del panel
    gc.collect()
    for w in ctx.warnings:
        if w not in warnings:
            warnings.append(w)
    return ctx


def _run_experiment(args: argparse.Namespace) -> int:
    out_base = Path(args.out)
    if args.self_test:
        return _run_self_test(out_base)

    start_utc = _utc_now()
    if args.deadline:
        deadline_utc = _parse_deadline_utc(args.deadline)
    elif args.smoke:
        deadline_utc = start_utc + timedelta(minutes=30)
    else:
        raise ValueError("--deadline (UTC ISO timestamp) is required outside --smoke/--self-test")

    run_dir = _resolve_run_dir(out_base, smoke=bool(args.smoke), self_test=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_base / "cache")
    cap_csv = Path(args.cap_csv) if args.cap_csv else (out_base / "metadata" / "cap.csv")
    ind_csv = Path(args.industry_csv) if args.industry_csv else (out_base / "metadata" / "industry.csv")

    years = tuple(int(x.strip()) for x in str(args.years).split(",") if x.strip())
    tfs = tuple(x.strip() for x in str(args.timeframes).split(",") if x.strip())
    costs_bps = tuple(float(x.strip()) for x in str(args.costs_bps).split(",") if x.strip())
    cohorts_req = tuple(x.strip() for x in str(args.cohorts).split(",") if x.strip())
    profile = int(args.profile)
    workers = max(1, int(args.workers))
    participation = float(args.participation)
    min_cohort_stocks = max(1, int(args.min_cohort_stocks))
    max_mem_mb = max(1024.0, float(args.max_mem_gb) * 1024.0)

    variants = tuple(v for v in THEORY_VARIANTS if not (args.no_optional_gaps and v.optional))
    if args.smoke:
        years = (2024,) if 2024 in years else (years[-1],)
        tfs = ("1d", "1h")
        costs_bps = (10.0,)
        cohorts_req = ("all_ordinary_equity",)
        # Smoke tests at least one variant from each module.
        variants = tuple(
            v for v in variants
            if v.variant_id in ("irl_to_erl__ext_swing", "turtle_soup__prev_week_hl", "ict22_mid__prev_day_hl")
        )

    import indian_ict_wide_data as data_mod

    db = TheoryExitDB(run_dir / "theory_exits.sqlite")
    warnings: List[str] = []
    cap_map, cap_available, cap_w = wide_run._load_cap_csv(cap_csv)
    ind_map, ind_available, ind_w = wide_run._load_industry_csv(ind_csv)
    warnings.extend(cap_w)
    warnings.extend(ind_w)

    if not cache_dir.exists():
        warnings.append(
            f"Prepared cache dir {cache_dir} does not exist. This runner stays read-only on active caches; "
            "pass --cache-dir pointing to an existing prepared cache."
        )

    _atomic_write_json(run_dir / "run_config.json", {
        "version": SCRIPT_VERSION,
        "smoke": bool(args.smoke),
        "start_utc": _iso_utc(start_utc),
        "deadline_utc": _iso_utc(deadline_utc),
        "out_base": str(out_base),
        "run_dir": str(run_dir),
        "data_dir": str(data_dir),
        "cache_dir": str(cache_dir),
        "years": list(years),
        "tfs": list(tfs),
        "costs_bps": list(costs_bps),
        "cohorts": list(cohorts_req),
        "profile": profile,
        "workers": workers,
        "participation": participation,
        "variants": [v.variant_id for v in variants],
        "script_sha256": wide_run._file_sha256(Path(__file__)),
    })

    db.set_meta("version", SCRIPT_VERSION)
    db.set_meta("deadline_utc", _iso_utc(deadline_utc))
    db.set_meta("smoke", int(bool(args.smoke)))

    _warmup_engine()
    done_ids = db.load_done_ids(retry_errors=bool(args.retry_errors))
    stats = {"done_new": 0, "skipped_resumed": 0, "errors": 0}
    stopped = False
    panels_loaded = 0

    def _time_left() -> float:
        return (deadline_utc - _utc_now()).total_seconds()

    def _progress(status: str, current: str) -> Dict[str, Any]:
        return {
            "version": SCRIPT_VERSION,
            "status": status,
            "smoke": bool(args.smoke),
            "current": current,
            "start_utc": _iso_utc(start_utc),
            "updated_utc": _iso_utc(_utc_now()),
            "deadline_utc": _iso_utc(deadline_utc),
            "remaining_seconds": round(_time_left(), 1),
            "memory_mb": round(wide_run._get_rss_mb(), 1),
            "done_new": stats["done_new"],
            "skipped_resumed": stats["skipped_resumed"],
            "errors": stats["errors"],
            "panels_loaded": panels_loaded,
            "warnings": warnings[-50:],
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for tf in tfs:
            if stopped:
                break
            # Record honestly closed/N/A variants for this timeframe across all requested years.
            na_rows: List[Dict[str, Any]] = []
            active_vars: List[TargetVariantSpec] = []
            for spec in variants:
                if tf not in spec.supported_tfs:
                    reason = spec.unsupported_tf_reason or f"{spec.variant_id} not supported on {tf}"
                    for yr in years:
                        na_rows.append({
                            "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                            "status": "not_applicable", "reason": reason, "created_utc": _iso_utc(_utc_now()),
                        })
                else:
                    active_vars.append(spec)
            if na_rows:
                db.upsert_missing(na_rows)
            if not active_vars:
                continue

            for yr in years:
                if STOP_EVENT.is_set() or (not args.smoke and _time_left() <= 30.0):
                    stopped = True
                    break

                # Fast resume skip check before loading panel from disk.
                pending_for_panel = False
                for spec in active_vars:
                    mod = _resolve_module(spec.signals_module)
                    fam_info = mod.FAMILIES[spec.strategy]
                    sm_list = wide_run._supported_sleeve_modes(fam_info, tf)
                    if not sm_list:
                        continue
                    expected_max = len(sm_list) * len(cohorts_req) * len(costs_bps)
                    existing = db.conn.execute(
                        "SELECT COUNT(*) FROM paired_results WHERE variant_id=? AND year=? AND tf=? AND profile=?",
                        (spec.variant_id, yr, tf, profile),
                    ).fetchone()[0]
                    if existing < expected_max:
                        pending_for_panel = True
                        break
                if not pending_for_panel and not args.retry_errors:
                    continue

                ctx = _load_panel_readonly(
                    data_mod, data_dir, cache_dir, yr, tf,
                    cap_map, cap_available, ind_map, ind_available, warnings,
                )
                if ctx is None:
                    miss_rows = [
                        {
                            "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                            "status": "missing_panel", "reason": f"load_panel({yr}, {tf}) unavailable",
                            "created_utc": _iso_utc(_utc_now()),
                        }
                        for spec in active_vars
                    ]
                    db.upsert_missing(miss_rows)
                    continue
                panels_loaded += 1

                # Cache baseline PreparedSignal per (signals_module, strategy) for this (yr, tf).
                psig_cache: Dict[Tuple[str, str], wide_run.PreparedSignal] = {}

                for spec in active_vars:
                    if STOP_EVENT.is_set() or (not args.smoke and _time_left() <= 30.0):
                        stopped = True
                        break
                    mod = _resolve_module(spec.signals_module)
                    fam_info = mod.FAMILIES[spec.strategy]
                    sm_list = wide_run._supported_sleeve_modes(fam_info, tf)
                    if not sm_list:
                        db.upsert_missing([{
                            "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                            "status": "not_applicable", "reason": f"no supported sleeve/side on {tf}",
                            "created_utc": _iso_utc(_utc_now()),
                        }])
                        continue

                    # Validate book_models required feature keys exist in shared ctx.features.
                    req_keys = REQUIRED_BOOK_FEATURE_KEYS.get(spec.strategy, ())
                    miss_keys = [k for k in req_keys if k not in ctx.features]
                    if miss_keys:
                        db.upsert_missing([{
                            "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                            "status": "missing_feature", "reason": f"missing features: {','.join(miss_keys)}",
                            "created_utc": _iso_utc(_utc_now()),
                        }])
                        continue

                    skey = (spec.signals_module, spec.strategy)
                    if skey not in psig_cache:
                        try:
                            psig_cache[skey] = ctx.build_signal(mod, spec.strategy, profile)
                        except Exception as exc:
                            warnings.append(f"build_signal({spec.strategy}, {yr}, {tf}) failed: {type(exc).__name__}: {exc}")
                            db.upsert_missing([{
                                "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                                "status": "signal_error", "reason": f"{type(exc).__name__}: {exc}",
                                "created_utc": _iso_utc(_utc_now()),
                            }])
                            continue
                    psig = psig_cache[skey]

                    try:
                        ob_c, obh_c, obl_c, tr_c, rl_c, rs_c, st_code, nxt_thru = _prepare_variant_targets(ctx, psig, spec)
                    except Exception as exc:
                        warnings.append(f"prepare_targets({spec.variant_id}, {yr}, {tf}) failed: {type(exc).__name__}: {exc}")
                        db.upsert_missing([{
                            "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": "ALL",
                            "status": "target_error", "reason": f"{type(exc).__name__}: {exc}",
                            "created_utc": _iso_utc(_utc_now()),
                        }])
                        continue

                    for cat in cohorts_req:
                        if STOP_EVENT.is_set() or (not args.smoke and _time_left() <= 30.0):
                            stopped = True
                            break
                        if cat not in ctx.cohorts:
                            db.upsert_missing([{
                                "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": cat,
                                "status": "missing_cohort", "reason": f"cohort {cat} absent in panel",
                                "created_utc": _iso_utc(_utc_now()),
                            }])
                            continue
                        sp = ctx.cohorts[cat]
                        if sp.group == "amfi_cap" and cat != "cap_unmapped" and not cap_available:
                            db.upsert_missing([{
                                "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": cat,
                                "status": "missing_metadata", "reason": f"AMFI cap.csv unavailable at {cap_csv}",
                                "created_utc": _iso_utc(_utc_now()),
                            }])
                            continue
                        if sp.stock_count < min_cohort_stocks:
                            db.upsert_missing([{
                                "variant_id": spec.variant_id, "year": yr, "tf": tf, "category": cat,
                                "status": "too_few_stocks", "reason": f"stock_count={sp.stock_count} < {min_cohort_stocks}",
                                "created_utc": _iso_utc(_utc_now()),
                            }])
                            continue

                        idx = sp.indices
                        cov = _coverage_for_indices_numba(psig.ob, st_code, nxt_thru, idx)
                        base_l, base_s, miss_l, miss_s, wrong_l, wrong_s, comm_l, comm_s, thru_l, thru_s = [int(x) for x in cov]
                        base_tot = base_l + base_s
                        comm_tot = comm_l + comm_s
                        cov_pct = (100.0 * comm_tot / base_tot) if base_tot > 0 else 0.0

                        cohort_base = ctx.get_cohort_base(cat, max_mem_mb)
                        sig_common = {
                            "ob": np.ascontiguousarray(np.take(ob_c, idx, axis=1), dtype=np.int8),
                            "ob_high": np.ascontiguousarray(np.take(obh_c, idx, axis=1), dtype=np.float32),
                            "ob_low": np.ascontiguousarray(np.take(obl_c, idx, axis=1), dtype=np.float32),
                            "trend": np.ascontiguousarray(np.take(tr_c, idx, axis=2), dtype=np.int8),
                            "rl": np.ascontiguousarray(np.take(rl_c, idx, axis=1), dtype=np.float32),
                            "rs": np.ascontiguousarray(np.take(rs_c, idx, axis=1), dtype=np.float32),
                        }
                        sig_legacy = {
                            "ob": np.ascontiguousarray(np.take(psig.ob, idx, axis=1), dtype=np.int8),
                            "ob_high": np.ascontiguousarray(np.take(psig.ob_high, idx, axis=1), dtype=np.float32),
                            "ob_low": np.ascontiguousarray(np.take(psig.ob_low, idx, axis=1), dtype=np.float32),
                            "trend": np.ascontiguousarray(np.take(psig.trend, idx, axis=2), dtype=np.int8),
                        }

                        run_tasks: List[Dict[str, Any]] = []
                        sparse_rows: List[Dict[str, Any]] = []
                        for sleeve, _intr, sm in sm_list:
                            for bps in costs_bps:
                                pid = _make_pair_id(
                                    spec.variant_id, profile, yr, tf, sleeve, sm,
                                    cat, sp.cohort_hash, bps, participation, ctx.lots_source,
                                )
                                if pid in done_ids:
                                    stats["skipped_resumed"] += 1
                                    continue

                                row_tpl: Dict[str, Any] = {
                                    "pair_id": pid,
                                    "variant_id": spec.variant_id,
                                    "strategy": spec.strategy,
                                    "signals_module": spec.signals_module,
                                    "optional": int(spec.optional),
                                    "rule_kind": spec.rule_kind,
                                    "profile": profile,
                                    "year": yr,
                                    "fold_role": wide_run.FOLD_ROLES.get(yr, "selection" if yr < 2025 else "examined_latest"),
                                    "tf": tf,
                                    "sleeve": sleeve,
                                    "side_mode": sm,
                                    "side_label": wide_run.SIDE_LABELS.get(sm, str(sm)),
                                    "category": cat,
                                    "cohort_hash": sp.cohort_hash,
                                    "stock_count": sp.stock_count,
                                    "cost_bps": float(bps),
                                    "participation": participation,
                                    "entry_policy": int(psig.entry_policy),
                                    "lots_source": ctx.lots_source,
                                    "status": "pending",
                                    "base_signals": base_tot,
                                    "base_long": base_l,
                                    "base_short": base_s,
                                    "miss_target_long": miss_l,
                                    "miss_target_short": miss_s,
                                    "wrong_side_long": wrong_l,
                                    "wrong_side_short": wrong_s,
                                    "common_signals": comm_tot,
                                    "common_long": comm_l,
                                    "common_short": comm_s,
                                    "coverage_pct": round(cov_pct, 2),
                                    "diag_next_open_thru_long": thru_l,
                                    "diag_next_open_thru_short": thru_s,
                                    "theory_ret_pct": None, "theory_dd_pct": None, "theory_sharpe": None,
                                    "theory_pf": None, "theory_wr_pct": None, "theory_trades": 0, "theory_fees": None,
                                    "theory_tp1_exits": 0, "theory_tp2_exits": 0, "theory_stop_exits": 0,
                                    "theory_timeout_exits": 0, "theory_sqoff_exits": 0, "theory_liq_exits": 0,
                                    "theory_avg_net_r": None, "theory_med_tp1_raw_r": None,
                                    "matched2r_ret_pct": None, "matched2r_dd_pct": None, "matched2r_sharpe": None,
                                    "matched2r_pf": None, "matched2r_wr_pct": None, "matched2r_trades": 0, "matched2r_fees": None,
                                    "matched2r_tp1_exits": 0, "matched2r_tp2_exits": 0, "matched2r_stop_exits": 0,
                                    "matched2r_timeout_exits": 0, "matched2r_sqoff_exits": 0, "matched2r_liq_exits": 0,
                                    "matched2r_avg_net_r": None, "matched2r_med_tp1_raw_r": None,
                                    "legacy2r_ret_pct": None, "legacy2r_dd_pct": None, "legacy2r_sharpe": None,
                                    "legacy2r_pf": None, "legacy2r_wr_pct": None, "legacy2r_trades": 0, "legacy2r_fees": None,
                                    "delta_ret_pct": None, "delta_dd_pct": None, "delta_sharpe": None,
                                    "delta_pf": None, "delta_wr_pct": None, "delta_trades": 0, "delta_fees": None,
                                    "selection_delta_ret_pct": None, "selection_delta_trades": 0,
                                    "bench_ret_pct": _safe_float(ctx.bench_ret_pct),
                                    "days_in_fold": int(ctx.n_days_trade),
                                    "exit_audit_ok": 1,
                                    "notes": sp.limitation,
                                    "error_msg": "",
                                    "runtime_ms": 0.0,
                                    "created_utc": _iso_utc(_utc_now()),
                                }

                                no_common = (sm == 0 and comm_l == 0) or (sm == 1 and comm_s == 0) or (sm == 2 and comm_tot == 0)
                                if no_common:
                                    row_tpl.update({
                                        "status": "sparse_zero_eligible",
                                        "theory_ret_pct": 0.0, "theory_dd_pct": 0.0, "theory_sharpe": 0.0,
                                        "theory_pf": 0.0, "theory_wr_pct": 0.0, "theory_fees": 0.0,
                                        "matched2r_ret_pct": 0.0, "matched2r_dd_pct": 0.0, "matched2r_sharpe": 0.0,
                                        "matched2r_pf": 0.0, "matched2r_wr_pct": 0.0, "matched2r_fees": 0.0,
                                        "legacy2r_ret_pct": 0.0, "legacy2r_dd_pct": 0.0, "legacy2r_sharpe": 0.0,
                                        "legacy2r_pf": 0.0, "legacy2r_wr_pct": 0.0, "legacy2r_fees": 0.0,
                                        "delta_ret_pct": 0.0, "delta_dd_pct": 0.0, "delta_sharpe": 0.0,
                                        "delta_pf": 0.0, "delta_wr_pct": 0.0, "delta_fees": 0.0,
                                        "selection_delta_ret_pct": 0.0,
                                        "notes": (sp.limitation + "; " if sp.limitation else "") + "0 common eligible signals for side_mode",
                                    })
                                    sparse_rows.append(row_tpl)
                                else:
                                    run_tasks.append({"row_template": row_tpl})

                        if sparse_rows:
                            db.insert_paired_rows(sparse_rows)
                            for sr in sparse_rows:
                                done_ids.add(sr["pair_id"])
                                stats["done_new"] += 1

                        if run_tasks:
                            futs = [
                                executor.submit(_run_paired_task, ctx, cohort_base, sig_common, sig_legacy, t)
                                for t in run_tasks
                            ]
                            batch: List[Dict[str, Any]] = []
                            for fut in as_completed(futs):
                                r = fut.result()
                                batch.append(r)
                                done_ids.add(r["pair_id"])
                                stats["done_new"] += 1
                                if r["status"] == "error":
                                    stats["errors"] += 1
                            if batch:
                                db.insert_paired_rows(batch)

                        del sig_common, sig_legacy

                    del ob_c, obh_c, obl_c, tr_c, rl_c, rs_c, st_code, nxt_thru

                psig_cache.clear()
                ctx.clear_cohort_cache()
                del ctx
                gc.collect()
                _export_outputs(db, run_dir, _progress("running", f"finished {yr}/{tf}"))

    final_status = "deadline_reached" if stopped else ("completed" if panels_loaded > 0 or stats["skipped_resumed"] > 0 else "no_panels_loaded")
    _export_outputs(db, run_dir, _progress(final_status, "finalized"))
    db.close()
    print(f"[{final_status}] done_new={stats['done_new']} resumed={stats['skipped_resumed']} errors={stats['errors']} out={run_dir}", flush=True)
    return 0 if final_status in ("completed", "deadline_reached") else 1


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Focused matched theory-exit vs fixed-2R NSE experiment runner.")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT_BASE), help="Base output directory; writes under <out>/theory_exits (or _smoke/_selftest).")
    p.add_argument("--deadline", type=str, default=None, help="UTC ISO deadline (e.g. 2026-12-21T08:00:00Z).")
    p.add_argument("--workers", type=int, default=4, help="Thread workers sharing GIL-free Numba simulate kernel.")
    p.add_argument("--smoke", action="store_true", help="Run compact smoke subset under <out>/theory_exits_smoke.")
    p.add_argument("--self-test", action="store_true", help="Run synthetic engine mode 0/1/2 and report-format self-test (no real data needed).")
    p.add_argument("--data-dir", type=str, default=None, help="Local raw data dir (default: indian_data).")
    p.add_argument("--cache-dir", type=str, default=None, help="Existing prepared panel cache dir (default: <out>/cache).")
    p.add_argument("--cap-csv", type=str, default=None, help="Optional AMFI cap CSV (default: <out>/metadata/cap.csv).")
    p.add_argument("--industry-csv", type=str, default=None, help="Optional Nifty500 industry CSV (default: <out>/metadata/industry.csv).")
    p.add_argument("--years", type=str, default="2023,2024,2025,2026", help="Comma-separated fold years.")
    p.add_argument("--timeframes", type=str, default="1d,1w,2h,1h", help="Comma-separated timeframes ordered fastest first.")
    p.add_argument("--costs-bps", type=str, default="5,10,20", help="Comma-separated slippage bps per side.")
    p.add_argument("--cohorts", type=str, default="all_ordinary_equity,liq_50cr_plus", help="Comma-separated preselected cohorts.")
    p.add_argument("--profile", type=int, default=0, help="Prechosen strategy profile index (default 0; not optimized).")
    p.add_argument("--participation", type=float, default=DEFAULT_PARTICIPATION, help="Max fraction of prior-20 observed volume (default 0.01).")
    p.add_argument("--min-cohort-stocks", type=int, default=5, help="Minimum stocks required in a cohort.")
    p.add_argument("--max-mem-gb", type=float, default=5.0, help="Soft RSS memory cap (GB) before evicting cohort caches.")
    p.add_argument("--no-optional-gaps", action="store_true", help="Exclude optional ndog_fade/nwog_fade opening-gap controls.")
    p.add_argument("--retry-errors", action="store_true", help="Retry previously recorded status='error' rows on resume.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    _install_signal_handlers()
    try:
        return _run_experiment(args)
    except KeyboardInterrupt:
        print("\nInterrupted cleanly.", flush=True)
        return 130
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
