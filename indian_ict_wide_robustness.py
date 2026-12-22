#!/usr/bin/env python3
"""Single-stock robustness diagnostic runner for the NSE/ICT wide study.

Isolates whether pooled portfolio returns from ``indian_ict_wide_run.py``
reflect broad positive single-stock results across the eligible NSE equity
universe versus concentration in a few stocks.

Key design & methodological disclosures:
- Runs each executable standalone ICT family (core profile 0 by default) on
  each eligible NORMAL common stock separately, resetting Rs 10,00,000 capital
  per stock-year, 1 slot, 20% max equity weight, 1% strategy stop risk, and
  1% participation cap against strictly causal prior-20 observed bar volume.
- Modes (where family ``styles`` allow):
    * ``1d_delivery_long``  (tf=1d, delivery, long-only, intraday=0)
    * ``1h_intraday_long``  (tf=1h, intraday, long-only, intraday=1)
    * ``1h_intraday_short`` (tf=1h, intraday, short-only, intraday=1)
  Optional ``--include-weekly`` enables ``1w_weekly_long`` (tf=1w, weekly,
  long-only, intraday=0) as a labeled fallback/extension; delivery and weekly
  shorts are strictly prohibited.
- Uses exact NSE fee schedule (via ``indian_joint_engine.simulate``) paired at
  5 and 10 bps per side; NO investor/live-trading claims are made.
- 2023/2024 are selection folds; 2025/2026 were previously inspected in this
  workspace and are treated strictly as prior historical checks (not new
  independent holdouts).
- Cash-intraday shorting assumes theoretical borrow/availability with >=100%
  notional collateral reservation (no leverage) and mandatory 15:15 IST
  square-off; auction/borrow/circuit/ban restrictions are not modeled locally.
- ``metadata/industry.csv`` is an as-of current Nifty500 snapshot (not temporal
  point-in-time membership); ``metadata/cap.csv`` provides year-level AMFI
  categories where mapped.
- Low-liquidity and sparse names are NOT skipped if they have valid target-year
  data and meet the minimum age gate (default >=60 completed sessions prior).
- Records every eligible ``(ticker, year, family, mode, cost)`` outcome
  including zero-signal and zero-trade runs. Aggregates report full dispersion
  (count, min, Q25, median, Q75, max, IQR, std, fraction positive vs zero vs
  negative, trade counts) with NO cherry-picking of individual winners.
- Single-stock exposures are standalone diagnostics and MUST be kept separate
  from pooled portfolio results.
- Writes incrementally to a separate SQLite WAL database, status JSON,
  aggregates CSV, and diagnostic markdown under ``<out>/robustness/``.
- Local files only; no network, no secrets, no broker APIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import gc
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import threading
import time
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# Ensure sibling workspace modules are importable.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# Reuse audited, side-effect-free core helpers from indian_ict_wide_run.
from indian_ict_wide_run import (
    AGE_GATE_SESSIONS,
    CRORE_INR,
    DEFAULT_OUT_DIR,
    DEFAULT_PARTICIPATION,
    INITIAL_CAPITAL,
    _atomic_write_json,
    _atomic_write_text,
    _calc_atr14_causal_numba,
    _calc_vavg20_prev_observed_numba,
    _classify_security,
    _coerce_dates_int64,
    _coerce_minutes_int64,
    _coerce_str_array,
    _compute_daily_slice_indices,
    _file_sha256,
    _get_rss_mb,
    _iso_ist,
    _iso_utc,
    _load_cap_csv,
    _load_industry_csv,
    _pack_custom_signals_numba,
    _parse_deadline_utc,
    _safe_float,
    _sanitize_slug,
    _utc_now,
)


ROBUSTNESS_VERSION = "1.0.0"
DEFAULT_DEADLINE_UTC_STR = "2026-12-19T04:22:11Z"
DEFAULT_DATA_DIR = Path("indian_data")
DEFAULT_YEARS = (2023, 2024, 2025, 2026)
DEFAULT_COSTS_BPS = (5.0, 10.0)
DEFAULT_WORKERS = 4
DEFAULT_CHUNK_SIZE = 200
DEFAULT_MIN_AGE = int(AGE_GATE_SESSIONS)  # 60 completed sessions
DEFAULT_STOP_RESERVE_SEC = 120.0

# Single-stock sizing contract (Rs 10L reset each stock-year).
SINGLE_STOCK_SLOTS = 1
SINGLE_STOCK_MAX_WEIGHT = 0.20
SINGLE_STOCK_RISK = 0.01
SINGLE_STOCK_MAX_NEW_DAY = 5

# Execution modes: (mode_name, tf, sleeve, intraday_flag, side_mode, required_style)
CORE_MODE_SPECS: Tuple[Tuple[str, str, str, int, int, str], ...] = (
    ("1d_delivery_long", "1d", "delivery", 0, 0, "delivery"),
    ("1h_intraday_long", "1h", "intraday", 1, 0, "intraday"),
    ("1h_intraday_short", "1h", "intraday", 1, 1, "intraday"),
)
WEEKLY_MODE_SPEC: Tuple[str, str, str, int, int, str] = (
    "1w_weekly_long", "1w", "weekly", 0, 0, "weekly"
)

SIDE_LABELS = {0: "long", 1: "short"}
FOLD_ROLES = {
    2023: "selection",
    2024: "selection",
    2025: "prior_historical_check",
    2026: "prior_historical_check",
}
AGG_GROUP_DIMENSIONS = (
    "all",
    "cap_group",
    "turnover_group",
    "industry_group",
    "prior_session_group",
)

STOP_EVENT = threading.Event()


def _install_signal_handlers() -> None:
    def _handler(signum: int, _frame: Any) -> None:
        STOP_EVENT.set()
        print(
            f"\n[signal {signum}] Stop requested; finishing active chunk and checkpointing...",
            flush=True,
        )

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handler)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Time, formatting, hashing, and classification helpers
# ---------------------------------------------------------------------------

def _parse_deadline_flex(raw: str) -> datetime:
    """Accept ISO UTC timestamps with space or 'T', optional trailing 'UTC'/'Z'."""
    s = str(raw).strip()
    if s.upper().endswith(" UTC"):
        s = s[:-4].strip() + "Z"
    return _parse_deadline_utc(s)


def _fold_role_for_year(year: int) -> str:
    return FOLD_ROLES.get(int(year), "selection" if int(year) < 2025 else "prior_historical_check")


def _turnover_group(prior_turnover: float, prior_days: float) -> str:
    if (not math.isfinite(prior_days)) or prior_days < 1.0:
        return "liq_lt_0p05cr_or_insuff"
    if (not math.isfinite(prior_turnover)) or prior_turnover < 0.05 * CRORE_INR:
        return "liq_lt_0p05cr_or_insuff"
    if prior_turnover >= 50.0 * CRORE_INR:
        return "liq_50cr_plus"
    if prior_turnover >= 5.0 * CRORE_INR:
        return "liq_5_50cr"
    if prior_turnover >= 0.5 * CRORE_INR:
        return "liq_0p5_5cr"
    return "liq_0p05_0p5cr"


def _prior_session_group(prior_days: float) -> str:
    if (not math.isfinite(prior_days)) or prior_days < 1.0:
        return "prior_0_new"
    pd = int(prior_days)
    if pd >= 200:
        return "prior_200_plus"
    if pd >= 60:
        return "prior_60_199"
    return "prior_1_59"


def _cap_group(year: int, isin: str, cap_map: Mapping[Tuple[int, str], str], cap_available: bool) -> str:
    if not cap_available:
        return "cap_unmapped"
    return f"cap_{cap_map.get((int(year), isin.upper()), 'unmapped')}"


def _industry_group(isin: str, ind_map: Mapping[str, str], ind_available: bool) -> str:
    if not ind_available:
        return "ind_unknown"
    name = ind_map.get(isin.upper())
    if not name:
        return "ind_unknown"
    return f"ind_{_sanitize_slug(name)}"


def _make_sim_key(isin: str, year: int, strategy: str, mode: str, cost_bps: float, profile: int) -> str:
    raw = f"{isin.upper()}|{int(year)}|{strategy}|{mode}|{float(cost_bps):.6f}|p{int(profile)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _fmt(val: Any, digits: int = 2) -> str:
    f = _safe_float(val)
    if f is None:
        return "NA"
    return f"{f:.{digits}f}"


def _active_modes(include_weekly: bool) -> Tuple[Tuple[str, str, str, int, int, str], ...]:
    if include_weekly:
        return CORE_MODE_SPECS + (WEEKLY_MODE_SPEC,)
    return CORE_MODE_SPECS


def _supported_modes_for_family(
    family_info: Mapping[str, Any],
    mode_specs: Sequence[Tuple[str, str, str, int, int, str]],
) -> List[Tuple[str, str, str, int, int, str]]:
    styles = {str(s).strip().lower() for s in family_info.get("styles", ())}
    out: List[Tuple[str, str, str, int, int, str]] = []
    for spec in mode_specs:
        mode_name, _tf, _sleeve, intraday_flag, side_mode, req_style = spec
        if req_style not in styles:
            continue
        if intraday_flag == 0 and side_mode != 0:
            raise AssertionError(f"Non-intraday short mode strictly forbidden: {mode_name}")
        out.append(spec)
    return out


# ---------------------------------------------------------------------------
# Baseline neutral single-stock parameter dictionary (31 PARAM_NAMES fields)
# ---------------------------------------------------------------------------

def _build_single_stock_params(
    engine_mod: Any,
    sleeve: str,
    side_mode: int,
    entry_policy: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Construct neutral 31-field parameter vector for single-stock runs.

    Uses ``indian_joint_engine.PARAM_NAMES`` and ``params_from_dict`` directly.
    Disables all inapplicable filters (SMA, polarity, room, BE, trail, market).
    """
    intraday_flag = sleeve == "intraday"
    if (not intraday_flag) and int(side_mode) != 0:
        raise AssertionError("Delivery/weekly short side is strictly prohibited")

    if sleeve == "intraday":
        min_stop = 0.002
        max_stop = 0.08
        entry_expiry = 1 if entry_policy == 3 else 3
        timeout = 0  # Mandatory 15:15 IST square-off handles exit
    elif sleeve == "weekly":
        min_stop = 0.01
        max_stop = 0.30
        entry_expiry = 1 if entry_policy == 3 else 2
        timeout = 12
    else:  # delivery (1d)
        min_stop = 0.005
        max_stop = 0.20
        entry_expiry = 1 if entry_policy == 3 else 5
        timeout = 20

    cfg: Dict[str, Any] = {
        "side_mode": int(side_mode),
        "swing_idx": 0,
        "atr_idx": 0,
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": min_stop,
        "max_stop": max_stop,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": int(entry_expiry),
        "timeout": int(timeout),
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
        "slots": SINGLE_STOCK_SLOTS,
        "max_weight": SINGLE_STOCK_MAX_WEIGHT,
        "risk": SINGLE_STOCK_RISK,
        "max_new_day": SINGLE_STOCK_MAX_NEW_DAY,
        "universe": 1,
    }
    p_vec = engine_mod.params_from_dict(cfg)
    return cfg, p_vec


def _warmup_engine(engine_mod: Any) -> None:
    """JIT-compile simulate kernel once on the main thread before threading."""
    o = np.full((2, 1), 100.0, dtype=np.float32)
    h = np.full((2, 1), 101.0, dtype=np.float32)
    l = np.full((2, 1), 99.0, dtype=np.float32)
    c = np.full((2, 1), 100.5, dtype=np.float32)
    v = np.full((2, 1), 10000.0, dtype=np.float32)
    vavg = np.full((2, 1), 10000.0, dtype=np.float32)
    atr = np.full((1, 2, 1), 1.0, dtype=np.float32)
    trend = np.zeros((1, 2, 1), dtype=np.int8)
    ob = np.zeros((2, 1), dtype=np.int8)
    ob_h = np.full((2, 1), np.nan, dtype=np.float32)
    ob_l = np.full((2, 1), np.nan, dtype=np.float32)
    z = np.zeros((2, 1), dtype=np.int8)
    rm = np.full((2, 1), np.nan, dtype=np.float32)
    mkt = np.zeros((2, 3), dtype=np.float64)
    dates = np.array([20240102, 20240103], dtype=np.int64)
    minutes = np.array([555, 555], dtype=np.int64)
    _, p_del = _build_single_stock_params(engine_mod, "delivery", 0, 0)
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p_del, 0, 5.0, 1.0, None, 0, 0, 0.0, DEFAULT_PARTICIPATION, None,
    )
    _, p_int = _build_single_stock_params(engine_mod, "intraday", 1, 3)
    lots = np.ones(1, dtype=np.int64)
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        p_int, 1, 10.0, 1.0, None, 3, 0, 0.0, DEFAULT_PARTICIPATION, lots,
    )


# ---------------------------------------------------------------------------
# SQLite WAL store
# ---------------------------------------------------------------------------

class RobustnessDB:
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
                styles_json TEXT,
                supported_modes_json TEXT,
                executable INTEGER,
                skip_reason TEXT
            );
            CREATE TABLE IF NOT EXISTS ticker_year_meta (
                year INTEGER,
                tf TEXT,
                isin TEXT,
                symbol TEXT,
                security_type TEXT,
                is_ordinary INTEGER,
                eligible INTEGER,
                ineligible_reason TEXT,
                valid_bars INTEGER,
                eligible_bars INTEGER,
                valid_days INTEGER,
                eligible_days INTEGER,
                panel_days_trade INTEGER,
                sparse_flag INTEGER,
                delisted_early INTEGER,
                first_valid_date INTEGER,
                last_valid_date INTEGER,
                age_at_trade_start INTEGER,
                age_max_trade INTEGER,
                prior_days INTEGER,
                prior_turnover REAL,
                lot_size INTEGER,
                cap_group TEXT,
                turnover_group TEXT,
                industry_group TEXT,
                prior_session_group TEXT,
                PRIMARY KEY (year, tf, isin)
            );
            CREATE TABLE IF NOT EXISTS robustness_results (
                isin TEXT,
                year INTEGER,
                strategy TEXT,
                mode TEXT,
                cost_bps REAL,
                sim_key TEXT,
                symbol TEXT,
                tf TEXT,
                sleeve TEXT,
                side_mode INTEGER,
                side_label TEXT,
                profile INTEGER,
                entry_policy INTEGER,
                fold_role TEXT,
                family_status TEXT,
                status TEXT,
                has_complete_data INTEGER,
                meets_min_age INTEGER,
                sparse_flag INTEGER,
                eligible_bars INTEGER,
                eligible_days INTEGER,
                signal_count INTEGER,
                days_in_fold INTEGER,
                net_return_pct REAL,
                max_drawdown_pct REAL,
                trades INTEGER,
                long_trades INTEGER,
                short_trades INTEGER,
                win_rate_pct REAL,
                profit_factor REAL,
                pf_infinite INTEGER,
                total_fees REAL,
                charges_pct_cap REAL,
                annualized_sharpe REAL,
                cap_group TEXT,
                turnover_group TEXT,
                industry_group TEXT,
                prior_session_group TEXT,
                prior_days INTEGER,
                prior_turnover REAL,
                participation REAL,
                runtime_ms REAL,
                error_msg TEXT,
                created_utc TEXT,
                PRIMARY KEY (isin, year, strategy, mode, cost_bps)
            );
            CREATE INDEX IF NOT EXISTS idx_rr_slice ON robustness_results(year, strategy, mode, status);
            CREATE INDEX IF NOT EXISTS idx_rr_agg ON robustness_results(strategy, mode, year, cost_bps);
            CREATE TABLE IF NOT EXISTS aggregates (
                strategy TEXT,
                mode TEXT,
                year_scope TEXT,
                fold_role TEXT,
                cost_bps REAL,
                group_by TEXT,
                group_value TEXT,
                stock_count INTEGER,
                n_valid INTEGER,
                n_traded INTEGER,
                n_no_trade INTEGER,
                n_no_signal INTEGER,
                n_error INTEGER,
                n_pos INTEGER,
                n_neg INTEGER,
                n_zero INTEGER,
                frac_pos_all REAL,
                frac_zero_all REAL,
                frac_neg_all REAL,
                frac_pos_traded REAL,
                frac_zero_traded REAL,
                ret_min REAL,
                ret_q25 REAL,
                ret_median REAL,
                ret_q75 REAL,
                ret_max REAL,
                ret_iqr REAL,
                ret_mean REAL,
                ret_std REAL,
                ret_traded_q25 REAL,
                ret_traded_median REAL,
                ret_traded_q75 REAL,
                trades_total INTEGER,
                trades_q25 REAL,
                trades_median REAL,
                trades_q75 REAL,
                trades_max INTEGER,
                fees_total REAL,
                fees_median REAL,
                max_dd_median REAL,
                max_dd_q75 REAL,
                sharpe_q25 REAL,
                sharpe_median REAL,
                sharpe_q75 REAL,
                note TEXT,
                PRIMARY KEY (strategy, mode, year_scope, cost_bps, group_by, group_value)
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

    def upsert_families(self, rows: Sequence[Tuple[Any, ...]]) -> None:
        if not rows:
            return
        self.conn.executemany(
            """
            INSERT INTO families(
                slug, name, status, styles_json, supported_modes_json, executable, skip_reason
            ) VALUES(?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                name=excluded.name,
                status=excluded.status,
                styles_json=excluded.styles_json,
                supported_modes_json=excluded.supported_modes_json,
                executable=excluded.executable,
                skip_reason=excluded.skip_reason
            """,
            rows,
        )
        self.conn.commit()

    def upsert_ticker_meta(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "year", "tf", "isin", "symbol", "security_type", "is_ordinary",
            "eligible", "ineligible_reason", "valid_bars", "eligible_bars",
            "valid_days", "eligible_days", "panel_days_trade", "sparse_flag",
            "delisted_early", "first_valid_date", "last_valid_date",
            "age_at_trade_start", "age_max_trade", "prior_days", "prior_turnover",
            "lot_size", "cap_group", "turnover_group", "industry_group",
            "prior_session_group",
        )
        placeholders = ",".join("?" for _ in cols)
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("year", "tf", "isin"))
        self.conn.executemany(
            f"INSERT INTO ticker_year_meta({','.join(cols)}) VALUES({placeholders}) "
            f"ON CONFLICT(year, tf, isin) DO UPDATE SET {updates}",
            [[r.get(c) for c in cols] for r in rows],
        )
        self.conn.commit()

    def load_done_keys_for_slice(
        self,
        year: int,
        strategy: str,
        mode: str,
        retry_errors: bool = False,
    ) -> Set[Tuple[str, float]]:
        if retry_errors:
            cur = self.conn.execute(
                "SELECT isin, cost_bps FROM robustness_results "
                "WHERE year=? AND strategy=? AND mode=? AND status != 'error'",
                (int(year), str(strategy), str(mode)),
            )
        else:
            cur = self.conn.execute(
                "SELECT isin, cost_bps FROM robustness_results "
                "WHERE year=? AND strategy=? AND mode=?",
                (int(year), str(strategy), str(mode)),
            )
        return {(str(r[0]), round(float(r[1]), 6)) for r in cur.fetchall()}

    def insert_results(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "isin", "year", "strategy", "mode", "cost_bps", "sim_key", "symbol",
            "tf", "sleeve", "side_mode", "side_label", "profile", "entry_policy",
            "fold_role", "family_status", "status", "has_complete_data",
            "meets_min_age", "sparse_flag", "eligible_bars", "eligible_days",
            "signal_count", "days_in_fold", "net_return_pct", "max_drawdown_pct",
            "trades", "long_trades", "short_trades", "win_rate_pct",
            "profit_factor", "pf_infinite", "total_fees", "charges_pct_cap",
            "annualized_sharpe", "cap_group", "turnover_group", "industry_group",
            "prior_session_group", "prior_days", "prior_turnover", "participation",
            "runtime_ms", "error_msg", "created_utc",
        )
        placeholders = ",".join("?" for _ in cols)
        sql = f"INSERT OR REPLACE INTO robustness_results({','.join(cols)}) VALUES({placeholders})"
        self.conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        self.conn.commit()

    def replace_aggregates(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.conn.execute("DELETE FROM aggregates")
        if rows:
            cols = (
                "strategy", "mode", "year_scope", "fold_role", "cost_bps",
                "group_by", "group_value", "stock_count", "n_valid", "n_traded",
                "n_no_trade", "n_no_signal", "n_error", "n_pos", "n_neg", "n_zero",
                "frac_pos_all", "frac_zero_all", "frac_neg_all",
                "frac_pos_traded", "frac_zero_traded",
                "ret_min", "ret_q25", "ret_median", "ret_q75", "ret_max",
                "ret_iqr", "ret_mean", "ret_std",
                "ret_traded_q25", "ret_traded_median", "ret_traded_q75",
                "trades_total", "trades_q25", "trades_median", "trades_q75", "trades_max",
                "fees_total", "fees_median", "max_dd_median", "max_dd_q75",
                "sharpe_q25", "sharpe_median", "sharpe_q75", "note",
            )
            placeholders = ",".join("?" for _ in cols)
            self.conn.executemany(
                f"INSERT OR REPLACE INTO aggregates({','.join(cols)}) VALUES({placeholders})",
                [[r.get(c) for c in cols] for r in rows],
            )
        self.conn.commit()

    def status_summary(self) -> Dict[str, Any]:
        by_status = {
            str(r[0]): int(r[1])
            for r in self.conn.execute(
                "SELECT status, COUNT(*) FROM robustness_results GROUP BY status"
            ).fetchall()
        }
        by_mode = {
            str(r[0]): int(r[1])
            for r in self.conn.execute(
                "SELECT mode, COUNT(*) FROM robustness_results GROUP BY mode"
            ).fetchall()
        }
        by_year = {
            str(r[0]): int(r[1])
            for r in self.conn.execute(
                "SELECT year, COUNT(*) FROM robustness_results GROUP BY year ORDER BY year"
            ).fetchall()
        }
        n_fams_run = int(
            self.conn.execute("SELECT COUNT(DISTINCT strategy) FROM robustness_results").fetchone()[0]
        )
        n_agg = int(self.conn.execute("SELECT COUNT(*) FROM aggregates").fetchone()[0])
        recent_errors = [
            {"isin": r[0], "year": r[1], "strategy": r[2], "mode": r[3], "cost_bps": r[4], "error": r[5]}
            for r in self.conn.execute(
                "SELECT isin, year, strategy, mode, cost_bps, error_msg FROM robustness_results "
                "WHERE status='error' ORDER BY created_utc DESC LIMIT 10"
            ).fetchall()
        ]
        return {
            "total_rows": sum(by_status.values()),
            "by_status": by_status,
            "by_mode": by_mode,
            "by_year": by_year,
            "families_with_rows": n_fams_run,
            "aggregate_rows": n_agg,
            "error_count": by_status.get("error", 0),
            "recent_errors": recent_errors,
        }

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Panel wrapper for one (year, tf)
# ---------------------------------------------------------------------------

class TickerMeta:
    __slots__ = (
        "col_idx", "isin", "symbol", "security_type", "is_ordinary",
        "eligible", "ineligible_reason", "valid_bars", "eligible_bars",
        "valid_days", "eligible_days", "panel_days_trade", "sparse_flag",
        "delisted_early", "first_valid_date", "last_valid_date",
        "age_at_trade_start", "age_max_trade", "prior_days", "prior_turnover",
        "lot_size", "cap_group", "turnover_group", "industry_group",
        "prior_session_group",
    )

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to_row(self, year: int, tf: str) -> Dict[str, Any]:
        return {
            "year": int(year),
            "tf": str(tf),
            "isin": self.isin,
            "symbol": self.symbol,
            "security_type": self.security_type,
            "is_ordinary": int(self.is_ordinary),
            "eligible": int(self.eligible),
            "ineligible_reason": self.ineligible_reason,
            "valid_bars": int(self.valid_bars),
            "eligible_bars": int(self.eligible_bars),
            "valid_days": int(self.valid_days),
            "eligible_days": int(self.eligible_days),
            "panel_days_trade": int(self.panel_days_trade),
            "sparse_flag": int(self.sparse_flag),
            "delisted_early": int(self.delisted_early),
            "first_valid_date": int(self.first_valid_date),
            "last_valid_date": int(self.last_valid_date),
            "age_at_trade_start": int(self.age_at_trade_start),
            "age_max_trade": int(self.age_max_trade),
            "prior_days": int(self.prior_days),
            "prior_turnover": _safe_float(self.prior_turnover),
            "lot_size": int(self.lot_size),
            "cap_group": self.cap_group,
            "turnover_group": self.turnover_group,
            "industry_group": self.industry_group,
            "prior_session_group": self.prior_session_group,
        }


class RobustnessPanel:
    """One chronological independent (year, tf) equity panel with causal features."""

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
        min_age: int,
    ) -> None:
        self.year = int(year)
        self.tf = str(tf)
        self.min_age = int(min_age)
        self.warnings: List[str] = []

        o_full = np.ascontiguousarray(panel["o"], dtype=np.float32)
        h_full = np.ascontiguousarray(panel["h"], dtype=np.float32)
        l_full = np.ascontiguousarray(panel["l"], dtype=np.float32)
        c_full = np.ascontiguousarray(panel["c"], dtype=np.float32)
        v_full = np.ascontiguousarray(panel["v"], dtype=np.float32)
        age_full = np.asarray(panel["age"], dtype=np.float32)
        dates_full = _coerce_dates_int64(panel["dates"])
        minutes_full = _coerce_minutes_int64(panel["minutes"])

        self.t_full, self.n_sym = o_full.shape
        ts = max(0, min(int(panel.get("trade_start", 0)), self.t_full))
        self.trade_start = ts
        self.t_trade = self.t_full - ts

        symbols = _coerce_str_array(panel.get("symbols"), self.n_sym)
        isins = _coerce_str_array(panel.get("isin"), self.n_sym)
        sec_present = panel.get("security") is not None
        securities = _coerce_str_array(panel.get("security"), self.n_sym) if sec_present else [""] * self.n_sym
        if not sec_present:
            self.warnings.append(f"{year}/{tf}: security column absent; ordinary equities inferred from ISIN/symbol.")

        prior_turnover = np.asarray(panel.get("prior_turnover", np.full(self.n_sym, np.nan)), dtype=np.float64)
        prior_days = np.asarray(panel.get("prior_days", np.full(self.n_sym, 0.0)), dtype=np.float64)

        raw_lots = panel.get("lot_size")
        self.has_lot_size = raw_lots is not None
        lots_arr = np.ones(self.n_sym, dtype=np.int64)
        if self.has_lot_size:
            lf = np.asarray(raw_lots, dtype=np.float64)
            for j in range(self.n_sym):
                if j < lf.shape[0] and math.isfinite(lf[j]) and lf[j] >= 1.0:
                    lots_arr[j] = int(round(lf[j]))
        self.lots_full = lots_arr

        # Causal Wilder ATR14 and causal mean of previous 20 observed volumes on full warmup+year.
        atr_full = _calc_atr14_causal_numba(h_full, l_full, c_full)
        vavg_full = _calc_vavg20_prev_observed_numba(v_full)

        # Slice strictly to trade window [trade_start:].
        self.o = np.ascontiguousarray(o_full[ts:], dtype=np.float32)
        self.h = np.ascontiguousarray(h_full[ts:], dtype=np.float32)
        self.l = np.ascontiguousarray(l_full[ts:], dtype=np.float32)
        self.c = np.ascontiguousarray(c_full[ts:], dtype=np.float32)
        self.v = np.ascontiguousarray(v_full[ts:], dtype=np.float32)
        self.age = np.ascontiguousarray(age_full[ts:], dtype=np.float32)
        self.vavg = np.ascontiguousarray(vavg_full[ts:], dtype=np.float32)
        self.atr = np.ascontiguousarray(atr_full[:, ts:, :], dtype=np.float32)
        self.dates = np.ascontiguousarray(dates_full[ts:], dtype=np.int64)
        self.minutes = np.ascontiguousarray(minutes_full[ts:], dtype=np.int64)

        uniq_dates, _last_idx = _compute_daily_slice_indices(self.dates)
        self.n_days_trade = int(uniq_dates.shape[0])
        last_panel_date = int(uniq_dates[-1]) if self.n_days_trade > 0 else 0

        # Shared disabled arrays for single-stock simulate() calls.
        self.market_zeros = np.zeros((self.t_trade, 3), dtype=np.float64)
        self.zeros_i8_1col = np.zeros((self.t_trade, 1), dtype=np.int8)
        self.nans_f32_1col = np.full((self.t_trade, 1), np.nan, dtype=np.float32)

        # Build per-ticker completeness, age, and metadata records.
        valid_mask = (
            np.isfinite(self.o) & np.isfinite(self.h) & np.isfinite(self.l) & np.isfinite(self.c)
            & np.isfinite(self.v)
            & (self.o > 0.0) & (self.h > 0.0) & (self.l > 0.0) & (self.c > 0.0) & (self.v > 0.0)
            & (self.h >= self.l)
        )
        elig_mask = valid_mask & np.isfinite(self.age) & (self.age >= float(self.min_age))

        # Map each bar row to session index for exact unique-day counts.
        if self.t_trade > 0:
            bar_day_id = np.empty(self.t_trade, dtype=np.int32)
            d_cur = 0
            prev_d = int(self.dates[0])
            bar_day_id[0] = 0
            for t in range(1, self.t_trade):
                cd = int(self.dates[t])
                if cd != prev_d:
                    d_cur += 1
                    prev_d = cd
                bar_day_id[t] = d_cur
        else:
            bar_day_id = np.zeros(0, dtype=np.int32)

        self.all_tickers: List[TickerMeta] = []
        self.eligible_tickers: List[TickerMeta] = []
        self.ineligible_counts: Dict[str, int] = {}

        for j in range(self.n_sym):
            sym = symbols[j]
            isin = isins[j].upper() or sym.upper()
            sec = securities[j]
            is_ord, is_fund, sec_flag = _classify_security(sym, isin, sec, sec_present)

            vm = valid_mask[:, j]
            em = elig_mask[:, j]
            v_bars = int(vm.sum())
            e_bars = int(em.sum())

            if v_bars > 0:
                v_idx = np.flatnonzero(vm)
                first_dt = int(self.dates[v_idx[0]])
                last_dt = int(self.dates[v_idx[-1]])
                v_days = int(np.unique(bar_day_id[v_idx]).size)
                delisted_early = int(last_panel_date > 0 and last_dt < last_panel_date)
            else:
                first_dt = 0
                last_dt = 0
                v_days = 0
                delisted_early = 0

            if e_bars > 0:
                e_idx = np.flatnonzero(em)
                e_days = int(np.unique(bar_day_id[e_idx]).size)
            else:
                e_days = 0

            age_col = self.age[:, j]
            age_fin = age_col[np.isfinite(age_col)]
            age_start = int(age_col[0]) if (self.t_trade > 0 and math.isfinite(float(age_col[0]))) else 0
            age_max = int(np.max(age_fin)) if age_fin.size > 0 else 0

            pd_val = float(prior_days[j]) if math.isfinite(float(prior_days[j])) else 0.0
            tv_val = float(prior_turnover[j]) if math.isfinite(float(prior_turnover[j])) else float("nan")

            if is_fund:
                eligible = False
                reason = "fund_or_etf"
            elif not is_ord:
                eligible = False
                reason = f"non_ordinary_flag_{_sanitize_slug(sec_flag)}"
            elif v_bars == 0:
                eligible = False
                reason = "no_target_year_data"
            elif e_bars == 0:
                eligible = False
                reason = f"below_min_age_{self.min_age}"
            else:
                eligible = True
                reason = ""

            sparse_flag = int(eligible and e_days < 60)
            tm = TickerMeta(
                col_idx=j,
                isin=isin,
                symbol=sym,
                security_type=sec_flag,
                is_ordinary=is_ord,
                eligible=eligible,
                ineligible_reason=reason,
                valid_bars=v_bars,
                eligible_bars=e_bars,
                valid_days=v_days,
                eligible_days=e_days,
                panel_days_trade=self.n_days_trade,
                sparse_flag=sparse_flag,
                delisted_early=delisted_early,
                first_valid_date=first_dt,
                last_valid_date=last_dt,
                age_at_trade_start=age_start,
                age_max_trade=age_max,
                prior_days=int(max(0.0, pd_val)),
                prior_turnover=tv_val,
                lot_size=int(self.lots_full[j]),
                cap_group=_cap_group(self.year, isin, cap_map, cap_available),
                turnover_group=_turnover_group(tv_val, pd_val),
                industry_group=_industry_group(isin, ind_map, ind_available),
                prior_session_group=_prior_session_group(pd_val),
            )
            self.all_tickers.append(tm)
            if eligible:
                self.eligible_tickers.append(tm)
            else:
                self.ineligible_counts[reason] = self.ineligible_counts.get(reason, 0) + 1

        # Free full-panel copies before computing strategy features.
        del o_full, h_full, l_full, c_full, v_full, age_full, atr_full, vavg_full

        # Build ICT strategy features ONCE for this (year, tf).
        self.features = signals_mod.build_features(panel, tf)

    def pack_family_signal(
        self,
        signals_mod: Any,
        slug: str,
        profile: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
        """Compute and pack standalone strategy signal into engine arrays."""
        res = signals_mod.strategy_signal(slug, self.features, int(profile))
        if res is None:
            raise ValueError(f"strategy_signal returned None for {slug} profile={profile}")
        side_raw, entry_raw, stop_raw, entry_policy_raw = res
        entry_policy = int(entry_policy_raw)
        if entry_policy not in (0, 3):
            raise ValueError(
                f"Unsupported entry_policy={entry_policy} for {slug} profile={profile} (expected 0 or 3)"
            )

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
                f"Signal length {side_arr.shape[0]} matches neither full {self.t_full} nor trade {self.t_trade}"
            )

        if side_s.shape[1] != self.n_sym or entry_s.shape != side_s.shape or stop_s.shape != side_s.shape:
            raise ValueError(
                f"Signal shape mismatch: side={side_s.shape}, entry={entry_s.shape}, stop={stop_s.shape}, n_sym={self.n_sym}"
            )

        ob, ob_high, ob_low, trend, _elig, lcnt, scnt, inv_g, _act = _pack_custom_signals_numba(
            self.o, self.h, self.l, self.c, self.age, side_s, entry_s, stop_s, self.min_age
        )
        return ob, ob_high, ob_low, trend, entry_policy, int(lcnt), int(scnt), int(inv_g)


# ---------------------------------------------------------------------------
# Single-stock simulation helper
# ---------------------------------------------------------------------------

def _make_zero_result_row(
    tm: TickerMeta,
    year: int,
    strategy: str,
    family_status: str,
    mode: str,
    tf: str,
    sleeve: str,
    side_mode: int,
    profile: int,
    entry_policy: int,
    cost_bps: float,
    participation: float,
    days_in_fold: int,
    signal_count: int,
    status: str,
    error_msg: str = "",
    runtime_ms: float = 0.0,
) -> Dict[str, Any]:
    return {
        "isin": tm.isin,
        "year": int(year),
        "strategy": str(strategy),
        "mode": str(mode),
        "cost_bps": float(cost_bps),
        "sim_key": _make_sim_key(tm.isin, year, strategy, mode, cost_bps, profile),
        "symbol": tm.symbol,
        "tf": tf,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "side_label": SIDE_LABELS.get(int(side_mode), str(side_mode)),
        "profile": int(profile),
        "entry_policy": int(entry_policy),
        "fold_role": _fold_role_for_year(year),
        "family_status": family_status,
        "status": status,
        "has_complete_data": 1,
        "meets_min_age": 1,
        "sparse_flag": int(tm.sparse_flag),
        "eligible_bars": int(tm.eligible_bars),
        "eligible_days": int(tm.eligible_days),
        "signal_count": int(signal_count),
        "days_in_fold": int(days_in_fold),
        "net_return_pct": None if status == "error" else 0.0,
        "max_drawdown_pct": None if status == "error" else 0.0,
        "trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_rate_pct": None if status == "error" else 0.0,
        "profit_factor": None if status == "error" else 0.0,
        "pf_infinite": 0,
        "total_fees": None if status == "error" else 0.0,
        "charges_pct_cap": None if status == "error" else 0.0,
        "annualized_sharpe": None if status == "error" else 0.0,
        "cap_group": tm.cap_group,
        "turnover_group": tm.turnover_group,
        "industry_group": tm.industry_group,
        "prior_session_group": tm.prior_session_group,
        "prior_days": int(tm.prior_days),
        "prior_turnover": _safe_float(tm.prior_turnover),
        "participation": float(participation),
        "runtime_ms": float(runtime_ms),
        "error_msg": error_msg,
        "created_utc": _iso_utc(_utc_now()),
    }


def _simulate_ticker_costs(
    engine_mod: Any,
    rpanel: RobustnessPanel,
    tm: TickerMeta,
    ob: np.ndarray,
    ob_high: np.ndarray,
    ob_low: np.ndarray,
    trend: np.ndarray,
    strategy: str,
    family_status: str,
    mode_spec: Tuple[str, str, str, int, int, str],
    profile: int,
    entry_policy: int,
    p_vec: np.ndarray,
    costs_needed: Sequence[float],
    signal_count: int,
    participation: float,
) -> List[Dict[str, Any]]:
    """Slice one ticker into contiguous [T, 1] arrays and run all pending bps."""
    mode_name, tf, sleeve, intraday_flag, side_mode, _req_style = mode_spec
    j = tm.col_idx
    rows: List[Dict[str, Any]] = []

    if signal_count <= 0:
        for bps in costs_needed:
            rows.append(
                _make_zero_result_row(
                    tm, rpanel.year, strategy, family_status, mode_name, tf, sleeve,
                    side_mode, profile, entry_policy, bps, participation,
                    rpanel.n_days_trade, 0, "ok_no_signal",
                )
            )
        return rows

    # Slice one symbol into contiguous arrays per engine contract.
    o_1 = np.ascontiguousarray(rpanel.o[:, j : j + 1], dtype=np.float32)
    h_1 = np.ascontiguousarray(rpanel.h[:, j : j + 1], dtype=np.float32)
    l_1 = np.ascontiguousarray(rpanel.l[:, j : j + 1], dtype=np.float32)
    c_1 = np.ascontiguousarray(rpanel.c[:, j : j + 1], dtype=np.float32)
    v_1 = np.ascontiguousarray(rpanel.v[:, j : j + 1], dtype=np.float32)
    vavg_1 = np.ascontiguousarray(rpanel.vavg[:, j : j + 1], dtype=np.float32)
    atr_1 = np.ascontiguousarray(rpanel.atr[:, :, j : j + 1], dtype=np.float32)
    tr_1 = np.ascontiguousarray(trend[:, :, j : j + 1], dtype=np.int8)
    ob_1 = np.ascontiguousarray(ob[:, j : j + 1], dtype=np.int8)
    obh_1 = np.ascontiguousarray(ob_high[:, j : j + 1], dtype=np.float32)
    obl_1 = np.ascontiguousarray(ob_low[:, j : j + 1], dtype=np.float32)
    lot_val = int(rpanel.lots_full[j])
    lots_1 = np.array([lot_val], dtype=np.int64) if (rpanel.has_lot_size and lot_val > 1) else None

    for bps in costs_needed:
        t0 = time.perf_counter()
        try:
            metrics, equity_daily = engine_mod.simulate(
                o_1, h_1, l_1, c_1, v_1, vavg_1, atr_1, tr_1,
                ob_1, obh_1, obl_1,
                rpanel.zeros_i8_1col, rpanel.zeros_i8_1col,
                rpanel.nans_f32_1col, rpanel.nans_f32_1col,
                rpanel.market_zeros,
                rpanel.dates, rpanel.minutes,
                p_vec,
                int(intraday_flag),
                float(bps),
                1.0,
                None,
                int(entry_policy),
                0,
                0.0,
                float(participation),
                lots_1,
            )
            rt_ms = (time.perf_counter() - t0) * 1000.0
            trades = int(round(float(metrics[2])))
            pf_raw = float(metrics[4])
            pf_inf = int(math.isinf(pf_raw) and pf_raw > 0.0)
            pf_val = None if (math.isnan(pf_raw) or math.isinf(pf_raw)) else pf_raw
            sh_raw = float(metrics[8])
            sh_val = None if (math.isnan(sh_raw) or math.isinf(sh_raw)) else sh_raw
            if tf == "1w" and sh_val is not None:
                sh_val *= math.sqrt(52.0 / 252.0)
            fees = float(metrics[5])
            status = "ok" if trades > 0 else "ok_no_trade"
            rows.append({
                "isin": tm.isin,
                "year": int(rpanel.year),
                "strategy": str(strategy),
                "mode": mode_name,
                "cost_bps": float(bps),
                "sim_key": _make_sim_key(tm.isin, rpanel.year, strategy, mode_name, bps, profile),
                "symbol": tm.symbol,
                "tf": tf,
                "sleeve": sleeve,
                "side_mode": int(side_mode),
                "side_label": SIDE_LABELS.get(int(side_mode), str(side_mode)),
                "profile": int(profile),
                "entry_policy": int(entry_policy),
                "fold_role": _fold_role_for_year(rpanel.year),
                "family_status": family_status,
                "status": status,
                "has_complete_data": 1,
                "meets_min_age": 1,
                "sparse_flag": int(tm.sparse_flag),
                "eligible_bars": int(tm.eligible_bars),
                "eligible_days": int(tm.eligible_days),
                "signal_count": int(signal_count),
                "days_in_fold": int(equity_daily.shape[0]),
                "net_return_pct": _safe_float(metrics[0]),
                "max_drawdown_pct": _safe_float(metrics[1]),
                "trades": trades,
                "long_trades": int(round(float(metrics[6]))),
                "short_trades": int(round(float(metrics[7]))),
                "win_rate_pct": _safe_float(metrics[3]),
                "profit_factor": pf_val,
                "pf_infinite": pf_inf,
                "total_fees": _safe_float(fees),
                "charges_pct_cap": _safe_float((fees / INITIAL_CAPITAL) * 100.0),
                "annualized_sharpe": sh_val,
                "cap_group": tm.cap_group,
                "turnover_group": tm.turnover_group,
                "industry_group": tm.industry_group,
                "prior_session_group": tm.prior_session_group,
                "prior_days": int(tm.prior_days),
                "prior_turnover": _safe_float(tm.prior_turnover),
                "participation": float(participation),
                "runtime_ms": rt_ms,
                "error_msg": "",
                "created_utc": _iso_utc(_utc_now()),
            })
        except Exception as exc:
            rt_ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                _make_zero_result_row(
                    tm, rpanel.year, strategy, family_status, mode_name, tf, sleeve,
                    side_mode, profile, entry_policy, bps, participation,
                    rpanel.n_days_trade, signal_count, "error",
                    error_msg=f"{type(exc).__name__}: {exc}",
                    runtime_ms=rt_ms,
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Aggregation & reporting (dispersion + sample sizes; NO cherry-picking)
# ---------------------------------------------------------------------------

def _quantiles_np(arr: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    if arr.size == 0:
        return None, None, None, None, None
    q = np.quantile(arr, [0.0, 0.25, 0.50, 0.75, 1.0])
    return float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])


def _compute_aggregates(db: RobustnessDB) -> List[Dict[str, Any]]:
    """Compute dispersion & sample-size aggregates across all required groupings."""
    rows = db.conn.execute(
        """
        SELECT strategy, mode, year, cost_bps, status, net_return_pct, max_drawdown_pct,
               trades, total_fees, annualized_sharpe,
               cap_group, turnover_group, industry_group, prior_session_group
        FROM robustness_results
        ORDER BY strategy, mode
        """
    )
    aggregates = []
    for _, mode_rows in groupby(rows, key=lambda row: (row[0], row[1])):
        aggregates.extend(_aggregate_strategy_mode(mode_rows))
    return aggregates


def _aggregate_strategy_mode(rows: Iterable[sqlite3.Row]) -> List[Dict[str, Any]]:
    # Bucket rows keyed by (strategy, mode, year_scope, cost_bps, group_by, group_value).
    # Each value holds compact Python lists: [rets, traded_rets, trades, fees, dds, sharpes, counters].
    buckets: Dict[Tuple[str, str, str, float, str, str], List[Any]] = {}

    def _get_bucket(key: Tuple[str, str, str, float, str, str]) -> List[Any]:
        b = buckets.get(key)
        if b is None:
            # 0:rets, 1:traded_rets, 2:trades, 3:fees, 4:dds, 5:sharpes,
            # 6:[stock_cnt, n_valid, n_traded, n_no_trade, n_no_signal, n_err, n_pos, n_neg, n_zero]
            b = [[], [], [], [], [], [], [0, 0, 0, 0, 0, 0, 0, 0, 0]]
            buckets[key] = b
        return b

    for r in rows:
        strat = str(r[0])
        mode = str(r[1])
        yr = int(r[2])
        bps = float(r[3])
        status = str(r[4])
        ret = _safe_float(r[5])
        dd = _safe_float(r[6])
        tr = int(r[7] or 0)
        fees = _safe_float(r[8])
        sh = _safe_float(r[9])
        cap_g = str(r[10] or "cap_unmapped")
        tv_g = str(r[11] or "liq_lt_0p05cr_or_insuff")
        ind_g = str(r[12] or "ind_unknown")
        ps_g = str(r[13] or "prior_0_new")

        year_scopes = [str(yr), "ALL_2023_2026"]
        if yr in (2023, 2024):
            year_scopes.append("ALL_2023_2024")
        elif yr in (2025, 2026):
            year_scopes.append("ALL_2025_2026")

        groups = (
            ("all", "all"),
            ("cap_group", cap_g),
            ("turnover_group", tv_g),
            ("industry_group", ind_g),
            ("prior_session_group", ps_g),
        )

        is_err = status == "error"
        is_no_sig = status == "ok_no_signal"
        is_traded = (not is_err) and tr > 0
        is_no_trade = (not is_err) and tr == 0

        for ys in year_scopes:
            for gby, gval in groups:
                b = _get_bucket((strat, mode, ys, bps, gby, gval))
                cnt = b[6]
                cnt[0] += 1  # stock_count
                if is_err:
                    cnt[5] += 1
                    continue
                cnt[1] += 1  # n_valid
                if is_traded:
                    cnt[2] += 1
                if is_no_trade:
                    cnt[3] += 1
                if is_no_sig:
                    cnt[4] += 1
                if ret is not None:
                    b[0].append(ret)
                    if is_traded:
                        b[1].append(ret)
                    if ret > 0.0:
                        cnt[6] += 1
                    elif ret < 0.0:
                        cnt[7] += 1
                    else:
                        cnt[8] += 1
                b[2].append(tr)
                if fees is not None:
                    b[3].append(fees)
                if dd is not None:
                    b[4].append(dd)
                if sh is not None and is_traded:
                    b[5].append(sh)

    out_rows: List[Dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        strat, mode, ys, bps, gby, gval = key
        rets_l, trets_l, trades_l, fees_l, dds_l, sh_l, cnt = buckets[key]
        stock_cnt, n_valid, n_traded, n_no_trade, n_no_sig, n_err, n_pos, n_neg, n_zero = cnt

        if ys in ("2023", "2024", "ALL_2023_2024"):
            fold_role = "selection"
        elif ys in ("2025", "2026", "ALL_2025_2026"):
            fold_role = "prior_historical_check"
        else:
            fold_role = "combined_diagnostic"

        rets_a = np.asarray(rets_l, dtype=np.float64) if rets_l else np.zeros(0, dtype=np.float64)
        r_min, r_q25, r_med, r_q75, r_max = _quantiles_np(rets_a)
        r_iqr = (r_q75 - r_q25) if (r_q75 is not None and r_q25 is not None) else None
        r_mean = float(np.mean(rets_a)) if rets_a.size else None
        r_std = float(np.std(rets_a, ddof=1)) if rets_a.size >= 2 else (0.0 if rets_a.size == 1 else None)

        trets_a = np.asarray(trets_l, dtype=np.float64) if trets_l else np.zeros(0, dtype=np.float64)
        _, tr_q25, tr_med, tr_q75, _ = _quantiles_np(trets_a)
        n_pos_traded = int(np.sum(trets_a > 0.0)) if trets_a.size else 0
        n_zero_traded = int(np.sum(trets_a == 0.0)) if trets_a.size else 0

        tr_cnt_a = np.asarray(trades_l, dtype=np.float64) if trades_l else np.zeros(0, dtype=np.float64)
        _, tc_q25, tc_med, tc_q75, tc_max = _quantiles_np(tr_cnt_a)
        tc_total = int(np.sum(tr_cnt_a)) if tr_cnt_a.size else 0

        fees_a = np.asarray(fees_l, dtype=np.float64) if fees_l else np.zeros(0, dtype=np.float64)
        fees_total = float(np.sum(fees_a)) if fees_a.size else 0.0
        _, _, fees_med, _, _ = _quantiles_np(fees_a)

        dds_a = np.asarray(dds_l, dtype=np.float64) if dds_l else np.zeros(0, dtype=np.float64)
        _, _, dd_med, dd_q75, _ = _quantiles_np(dds_a)

        sh_a = np.asarray(sh_l, dtype=np.float64) if sh_l else np.zeros(0, dtype=np.float64)
        _, sh_q25, sh_med, sh_q75, _ = _quantiles_np(sh_a)

        notes: List[str] = ["single_stock_diagnostic_separate_from_portfolio"]
        if fold_role == "prior_historical_check":
            notes.append("prior_historical_check_not_holdout")
        if gby == "industry_group":
            notes.append("asof_current_nifty500_industry_snapshot")
        if "short" in mode:
            notes.append("cash_intraday_short_theoretical_no_leverage")
        if stock_cnt < 20:
            notes.append("small_sample_n_lt_20")

        out_rows.append({
            "strategy": strat,
            "mode": mode,
            "year_scope": ys,
            "fold_role": fold_role,
            "cost_bps": bps,
            "group_by": gby,
            "group_value": gval,
            "stock_count": stock_cnt,
            "n_valid": n_valid,
            "n_traded": n_traded,
            "n_no_trade": n_no_trade,
            "n_no_signal": n_no_sig,
            "n_error": n_err,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "frac_pos_all": (float(n_pos) / float(n_valid)) if n_valid > 0 else None,
            "frac_zero_all": (float(n_zero) / float(n_valid)) if n_valid > 0 else None,
            "frac_neg_all": (float(n_neg) / float(n_valid)) if n_valid > 0 else None,
            "frac_pos_traded": (float(n_pos_traded) / float(n_traded)) if n_traded > 0 else None,
            "frac_zero_traded": (float(n_zero_traded) / float(n_traded)) if n_traded > 0 else None,
            "ret_min": r_min,
            "ret_q25": r_q25,
            "ret_median": r_med,
            "ret_q75": r_q75,
            "ret_max": r_max,
            "ret_iqr": r_iqr,
            "ret_mean": r_mean,
            "ret_std": r_std,
            "ret_traded_q25": tr_q25,
            "ret_traded_median": tr_med,
            "ret_traded_q75": tr_q75,
            "trades_total": tc_total,
            "trades_q25": tc_q25,
            "trades_median": tc_med,
            "trades_q75": tc_q75,
            "trades_max": int(tc_max) if tc_max is not None else 0,
            "fees_total": fees_total,
            "fees_median": fees_med,
            "max_dd_median": dd_med,
            "max_dd_q75": dd_q75,
            "sharpe_q25": sh_q25,
            "sharpe_median": sh_med,
            "sharpe_q75": sh_q75,
            "note": "; ".join(notes),
        })

    return out_rows


def _export_aggregates_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        _atomic_write_text(path, "strategy,mode,year_scope,fold_role,cost_bps,group_by,group_value\n")
        return
    cols = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def _render_report_md(
    db: RobustnessDB,
    status_obj: Mapping[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Single-Stock Robustness Diagnostics (NSE / ICT Study)")
    lines.append("")
    lines.append(f"- **Status**: `{status_obj.get('status')}` | **Version**: `{ROBUSTNESS_VERSION}`")
    lines.append(f"- **Updated (UTC)**: `{status_obj.get('updated_utc')}` | **Deadline (UTC)**: `{status_obj.get('deadline_utc')}`")
    lines.append(
        f"- **Runtime**: `{_fmt(status_obj.get('runtime_seconds', 0)/60.0, 1)} min` | "
        f"**Remaining**: `{_fmt(status_obj.get('remaining_seconds', 0)/60.0, 1)} min` | "
        f"**Workers**: `{status_obj.get('workers_effective', status_obj.get('workers'))}` | "
        f"**RSS**: `{_fmt(status_obj.get('memory_mb', 0), 0)} MB`"
    )
    if status_obj.get("worker_fallback_note"):
        lines.append(f"- **Worker fallback**: {status_obj['worker_fallback_note']}")
    if status_obj.get("excess_time_note"):
        lines.append(f"- **Deadline / excess-time note**: {status_obj['excess_time_note']}")
    lines.append("")

    lines.append("## Disclosures & Interpretation Guardrails")
    lines.append("")
    lines.append("- **Diagnostic only — not portfolio returns or investor claims.** Each stock-year runs independently with Rs 10L reset, 1 slot, 20% max weight, 1% strategy stop risk, 1% prior-20 volume participation cap, exact NSE fees, and 5/10 bps slippage.")
    lines.append("- **No new independent holdout.** 2023/2024 are selection folds; **2025 and 2026 are prior historical checks** previously inspected in this workspace.")
    lines.append("- **No winner cherry-picking.** Tables report sample size, dispersion (min/Q25/median/Q75/max/IQR/std), fraction positive vs zero vs negative, and trade counts across all eligible stocks (including zero-signal and zero-trade names).")
    lines.append("- **Short-selling & liquidity caveats.** `1h_intraday_short` models theoretical cash-intraday shorts with >=100% collateral reservation (no leverage) and 15:15 IST square-off; borrow/circuit/ban restrictions are not evidenced locally. `industry.csv` is an as-of current Nifty500 snapshot.")
    lines.append("- **Separate from portfolio metrics.** Do not mix these single-stock cross-sectional distributions with pooled multi-stock portfolio backtests.")
    for w in status_obj.get("warnings", []):
        lines.append(f"- **Warning**: {w}")
    lines.append("")

    fc = status_obj.get("forecast", {})
    if fc:
        lines.append("## Trial Forecast & Progress")
        lines.append("")
        lines.append(
            f"- **Forecast total records** (approx): `{fc.get('approx_total_records')}` "
            f"| **Completed rows**: `{status_obj.get('completed_rows', 0)}` "
            f"| **Errors**: `{status_obj.get('error_count', 0)}`"
        )
        lines.append(f"- **By status**: `{json.dumps(status_obj.get('by_status', {}), sort_keys=True)}`")
        lines.append(f"- **By mode**: `{json.dumps(status_obj.get('by_mode', {}), sort_keys=True)}`")
        lines.append(f"- **By year**: `{json.dumps(status_obj.get('by_year', {}), sort_keys=True)}`")
        lines.append("")

    # Overall (group_by='all') dispersion table at 10 bps
    all_rows = db.conn.execute(
        """
        SELECT strategy, mode, year_scope, fold_role, stock_count, n_traded, n_zero,
               frac_pos_all, frac_zero_all, ret_q25, ret_median, ret_q75, ret_iqr,
               ret_min, ret_max, trades_total, trades_median
        FROM aggregates
        WHERE group_by='all' AND cost_bps=10.0
          AND year_scope IN ('ALL_2023_2024', 'ALL_2025_2026', 'ALL_2023_2026')
        ORDER BY strategy, mode, year_scope
        """
    ).fetchall()
    if all_rows:
        lines.append("## All-Stock Dispersion Summary (10 bps, Core Profile 0)")
        lines.append("")
        lines.append("| Strategy | Mode | Years | Role | N | Traded | %Pos | %Zero | Q25% | Med% | Q75% | IQR% | Min% | Max% | Trades | MedTr |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in all_rows:
            fp = f"{r['frac_pos_all']*100:.1f}%" if r["frac_pos_all"] is not None else "NA"
            fz = f"{r['frac_zero_all']*100:.1f}%" if r["frac_zero_all"] is not None else "NA"
            lines.append(
                f"| {r['strategy']} | {r['mode']} | {r['year_scope']} | {r['fold_role']} | "
                f"{r['stock_count']} | {r['n_traded']} | {fp} | {fz} | "
                f"{_fmt(r['ret_q25'])} | {_fmt(r['ret_median'])} | {_fmt(r['ret_q75'])} | {_fmt(r['ret_iqr'])} | "
                f"{_fmt(r['ret_min'])} | {_fmt(r['ret_max'])} | {r['trades_total']} | {_fmt(r['trades_median'], 1)} |"
            )
        lines.append("")

    # Category dispersion (ALL_2023_2026, 10 bps, grouped across strategies or per-dimension sample)
    for gby, title in (
        ("cap_group", "AMFI Market-Cap Group Dispersion (ALL_2023_2026, 10 bps)"),
        ("turnover_group", "Prior-Year Turnover Group Dispersion (ALL_2023_2026, 10 bps)"),
        ("prior_session_group", "Prior Session Count Group Dispersion (ALL_2023_2026, 10 bps)"),
        ("industry_group", "Industry Snapshot Group Dispersion (ALL_2023_2026, 10 bps, as-of Nifty500)"),
    ):
        grows = db.conn.execute(
            """
            SELECT group_value,
                   COUNT(DISTINCT strategy) AS fams,
                   SUM(stock_count) AS n_rows,
                   SUM(n_traded) AS n_tr,
                   AVG(frac_pos_all) AS avg_fpos,
                   AVG(frac_zero_all) AS avg_fzero,
                   AVG(ret_q25) AS avg_q25,
                   AVG(ret_median) AS avg_med,
                   AVG(ret_q75) AS avg_q75,
                   SUM(trades_total) AS tot_trades
            FROM aggregates
            WHERE group_by=? AND year_scope='ALL_2023_2026' AND cost_bps=10.0
            GROUP BY group_value
            ORDER BY n_rows DESC, group_value
            LIMIT 40
            """,
            (gby,),
        ).fetchall()
        if grows:
            lines.append(f"## {title}")
            lines.append("")
            lines.append("| Group | Fams | N stock-yr-runs | Traded | Mean %Pos | Mean %Zero | Mean Q25% | Mean Med% | Mean Q75% | Trades |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in grows:
                fp = f"{r['avg_fpos']*100:.1f}%" if r["avg_fpos"] is not None else "NA"
                fz = f"{r['avg_fzero']*100:.1f}%" if r["avg_fzero"] is not None else "NA"
                lines.append(
                    f"| {r['group_value']} | {r['fams']} | {r['n_rows']} | {r['n_tr']} | "
                    f"{fp} | {fz} | {_fmt(r['avg_q25'])} | {_fmt(r['avg_med'])} | {_fmt(r['avg_q75'])} | {r['tot_trades']} |"
                )
            lines.append("")

    # Per-year check table (ALL families aggregated at 10 bps)
    yrows = db.conn.execute(
        """
        SELECT year_scope, fold_role, mode,
               COUNT(DISTINCT strategy) AS fams,
               SUM(stock_count) AS n_rows,
               SUM(n_traded) AS n_tr,
               AVG(frac_pos_all) AS avg_fpos,
               AVG(frac_zero_all) AS avg_fzero,
               AVG(ret_median) AS avg_med,
               AVG(ret_iqr) AS avg_iqr,
               SUM(trades_total) AS tot_trades
        FROM aggregates
        WHERE group_by='all' AND cost_bps=10.0
          AND year_scope IN ('2023','2024','2025','2026')
        GROUP BY year_scope, fold_role, mode
        ORDER BY year_scope, mode
        """
    ).fetchall()
    if yrows:
        lines.append("## Year-by-Year Cross-Sectional Check (10 bps)")
        lines.append("")
        lines.append("| Year | Role | Mode | Fams | N rows | Traded | Mean %Pos | Mean %Zero | Mean Med% | Mean IQR% | Trades |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in yrows:
            fp = f"{r['avg_fpos']*100:.1f}%" if r["avg_fpos"] is not None else "NA"
            fz = f"{r['avg_fzero']*100:.1f}%" if r["avg_fzero"] is not None else "NA"
            lines.append(
                f"| {r['year_scope']} | {r['fold_role']} | {r['mode']} | {r['fams']} | "
                f"{r['n_rows']} | {r['n_tr']} | {fp} | {fz} | {_fmt(r['avg_med'])} | {_fmt(r['avg_iqr'])} | {r['tot_trades']} |"
            )
        lines.append("")

    # Full per-family/group CSV pointer
    lines.append("Full per-(strategy, mode, year_scope, cost_bps, group_by, group_value) dispersion table is exported to `aggregates.csv` and stored in `robustness.sqlite`.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Status / forecast helpers
# ---------------------------------------------------------------------------

def _estimate_forecast(
    family_modes: Mapping[str, Sequence[Tuple[str, str, str, int, int, str]]],
    years: Sequence[int],
    costs_bps: Sequence[float],
    est_eligible_stocks_per_year: int = 2200,
    est_ms_per_record: float = 0.35,
) -> Dict[str, Any]:
    mode_counts: Dict[str, int] = {}
    total_family_modes = 0
    for _slug, mlist in family_modes.items():
        for ms in mlist:
            mname = ms[0]
            mode_counts[mname] = mode_counts.get(mname, 0) + 1
            total_family_modes += 1
    n_years = len(years)
    n_costs = len(costs_bps)
    approx_total = total_family_modes * n_years * est_eligible_stocks_per_year * n_costs
    approx_sec = (approx_total * est_ms_per_record) / 1000.0
    return {
        "executable_families": len(family_modes),
        "total_family_mode_pairs": total_family_modes,
        "mode_family_counts": mode_counts,
        "years": list(years),
        "costs_bps": list(costs_bps),
        "est_eligible_stocks_per_year": int(est_eligible_stocks_per_year),
        "approx_total_records": int(approx_total),
        "est_wall_seconds_at_nominal_rate": round(approx_sec, 1),
        "note": "Approximate pre-run forecast; zero-signal ticker-mode shortcuts typically run much faster than simulated runs.",
    }


def _write_status_and_report(
    db: RobustnessDB,
    rob_dir: Path,
    status_path: Path,
    state: Dict[str, Any],
    start_utc: datetime,
    deadline_utc: datetime,
    write_aggregates: bool = False,
    write_report: bool = False,
) -> None:
    now = _utc_now()
    summ = db.status_summary()
    state["updated_utc"] = _iso_utc(now)
    state["deadline_utc"] = _iso_utc(deadline_utc)
    state["deadline_ist"] = _iso_ist(deadline_utc)
    state["runtime_seconds"] = round((now - start_utc).total_seconds(), 2)
    state["remaining_seconds"] = round((deadline_utc - now).total_seconds(), 2)
    state["memory_mb"] = round(_get_rss_mb(), 1)
    state["completed_rows"] = summ["total_rows"]
    state["by_status"] = summ["by_status"]
    state["by_mode"] = summ["by_mode"]
    state["by_year"] = summ["by_year"]
    state["families_with_rows"] = summ["families_with_rows"]
    state["error_count"] = summ["error_count"]
    state["recent_errors"] = summ["recent_errors"]

    if write_aggregates:
        agg_rows = _compute_aggregates(db)
        db.replace_aggregates(agg_rows)
        _export_aggregates_csv(agg_rows, rob_dir / "aggregates.csv")
        state["aggregate_rows"] = len(agg_rows)
    else:
        state["aggregate_rows"] = summ["aggregate_rows"]

    _atomic_write_json(status_path, state)
    if write_report:
        md = _render_report_md(db, state)
        _atomic_write_text(rob_dir / "report.md", md)


def _status_only(rob_dir: Path) -> int:
    status_path = rob_dir / "status.json"
    db_path = rob_dir / "robustness.sqlite"
    if not status_path.exists() and not db_path.exists():
        print(f"No robustness run state found at {rob_dir}")
        return 1
    if status_path.exists():
        print(status_path.read_text(encoding="utf-8"))
    if db_path.exists():
        db = RobustnessDB(db_path)
        try:
            print("SQLite summary:", json.dumps(db.status_summary(), indent=2, sort_keys=True))
        finally:
            db.close()
    return 0


# ---------------------------------------------------------------------------
# Main execution pipeline
# ---------------------------------------------------------------------------

def _execute_chunk(
    executor: Optional[ThreadPoolExecutor],
    engine_mod: Any,
    rpanel: RobustnessPanel,
    chunk_items: Sequence[Tuple[TickerMeta, List[float], int]],
    ob: np.ndarray,
    ob_high: np.ndarray,
    ob_low: np.ndarray,
    trend: np.ndarray,
    strategy: str,
    family_status: str,
    mode_spec: Tuple[str, str, str, int, int, str],
    profile: int,
    entry_policy: int,
    p_vec: np.ndarray,
    participation: float,
) -> List[Dict[str, Any]]:
    rows_out: List[Dict[str, Any]] = []
    if executor is None:
        for tm, costs_needed, sig_cnt in chunk_items:
            rows_out.extend(
                _simulate_ticker_costs(
                    engine_mod, rpanel, tm, ob, ob_high, ob_low, trend,
                    strategy, family_status, mode_spec, profile, entry_policy,
                    p_vec, costs_needed, sig_cnt, participation,
                )
            )
        return rows_out

    futs = [
        executor.submit(
            _simulate_ticker_costs,
            engine_mod, rpanel, tm, ob, ob_high, ob_low, trend,
            strategy, family_status, mode_spec, profile, entry_policy,
            p_vec, costs_needed, sig_cnt, participation,
        )
        for tm, costs_needed, sig_cnt in chunk_items
    ]
    for fut in as_completed(futs):
        rows_out.extend(fut.result())
    return rows_out


def _run_robustness(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    rob_dir = out_dir / "robustness"
    rob_dir.mkdir(parents=True, exist_ok=True)
    db_path = rob_dir / "robustness.sqlite"
    status_path = rob_dir / "status.json"
    cfg_path = rob_dir / "robustness_config.json"

    start_utc = _utc_now()
    if args.deadline:
        deadline_utc = _parse_deadline_flex(args.deadline)
    elif cfg_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        deadline_utc = _parse_deadline_flex(saved.get("deadline_utc", DEFAULT_DEADLINE_UTC_STR))
    else:
        deadline_utc = _parse_deadline_flex(DEFAULT_DEADLINE_UTC_STR)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache")
    cap_csv = Path(args.cap_csv) if args.cap_csv else (out_dir / "metadata" / "cap.csv")
    ind_csv = Path(args.industry_csv) if args.industry_csv else (out_dir / "metadata" / "industry.csv")

    years = tuple(int(x.strip()) for x in str(args.years).split(",") if x.strip())
    costs_bps = tuple(dict.fromkeys(round(float(x.strip()), 6) for x in str(args.costs).split(",") if x.strip()))
    workers_req = max(1, int(args.workers))
    chunk_size = max(10, int(args.chunk_size))
    profile = int(args.profile)
    min_age = max(0, int(args.min_age))
    participation = float(args.participation)
    stop_reserve_sec = max(0.0, float(args.stop_reserve_sec))
    include_weekly = bool(args.include_weekly)
    family_filter: Optional[Set[str]] = (
        {s.strip() for s in str(args.families).split(",") if s.strip()} if args.families else None
    )

    if args.aggregate_only:
        db = RobustnessDB(db_path)
        try:
            state: Dict[str, Any] = (
                json.loads(status_path.read_text(encoding="utf-8"))
                if status_path.exists()
                else {"status": "aggregated_only", "warnings": []}
            )
            _write_status_and_report(
                db, rob_dir, status_path, state, start_utc, deadline_utc,
                write_aggregates=True, write_report=True,
            )
            print(f"[done] Recomputed aggregates -> {rob_dir / 'aggregates.csv'} and {rob_dir / 'report.md'}")
            return 0
        finally:
            db.close()

    # Dynamic imports so --status / --help stay lightweight.
    import indian_ict_wide_data as data_mod
    import indian_ict_wide_signals as signals_mod
    import indian_joint_engine as engine_mod

    # Discover families and build executable standalone mode plan.
    mode_specs = _active_modes(include_weekly=include_weekly)
    raw_families: Dict[str, Mapping[str, Any]] = dict(signals_mod.FAMILIES)

    family_db_rows: List[Tuple[Any, ...]] = []
    family_modes: Dict[str, List[Tuple[str, str, str, int, int, str]]] = {}
    weekly_only_skipped: List[str] = []

    for slug in sorted(raw_families.keys()):
        if family_filter is not None and slug not in family_filter:
            continue
        info = raw_families[slug]
        fst = str(info.get("status", "unknown")).strip().lower()
        styles = sorted({str(s).strip().lower() for s in info.get("styles", ())})
        if fst == "blocked":
            family_db_rows.append((
                slug, str(info.get("name", slug)), fst,
                json.dumps(styles), "[]", 0, "status=blocked",
            ))
            continue
        supported = _supported_modes_for_family(info, mode_specs)
        if not supported:
            reason = "no_matching_active_modes"
            if "weekly" in styles and not include_weekly:
                reason = "weekly_only_family_enable_include_weekly_fallback"
                weekly_only_skipped.append(slug)
            family_db_rows.append((
                slug, str(info.get("name", slug)), fst,
                json.dumps(styles), "[]", 0, reason,
            ))
            continue
        family_modes[slug] = supported
        family_db_rows.append((
            slug, str(info.get("name", slug)), fst,
            json.dumps(styles), json.dumps([m[0] for m in supported]), 1, "",
        ))

    forecast = _estimate_forecast(family_modes, years, costs_bps)
    print(
        f"[forecast] executable_families={forecast['executable_families']} "
        f"family_mode_pairs={forecast['total_family_mode_pairs']} "
        f"years={list(years)} costs_bps={list(costs_bps)} "
        f"approx_total_records={forecast['approx_total_records']:,} "
        f"est_wall_min={forecast['est_wall_seconds_at_nominal_rate']/60.0:.1f}m "
        f"(note: zero-signal shortcuts run faster)",
        flush=True,
    )
    if weekly_only_skipped:
        print(
            f"[info] Weekly-only families deferred (pass --include-weekly for 1w fallback): {weekly_only_skipped}",
            flush=True,
        )

    if args.dry_run_forecast:
        print(json.dumps(forecast, indent=2, sort_keys=True))
        return 0

    # Save run config for reproducibility.
    _atomic_write_json(cfg_path, {
        "version": ROBUSTNESS_VERSION,
        "started_utc": _iso_utc(start_utc),
        "deadline_utc": _iso_utc(deadline_utc),
        "deadline_ist": _iso_ist(deadline_utc),
        "out_dir": str(out_dir),
        "robustness_dir": str(rob_dir),
        "data_dir": str(data_dir),
        "cache_dir": str(cache_dir),
        "cap_csv": str(cap_csv),
        "industry_csv": str(ind_csv),
        "years": list(years),
        "costs_bps": list(costs_bps),
        "profile": profile,
        "min_age": min_age,
        "participation": participation,
        "workers": workers_req,
        "chunk_size": chunk_size,
        "include_weekly": include_weekly,
        "capital_reset_inr": float(getattr(engine_mod, "INITIAL_CAPITAL", INITIAL_CAPITAL)),
        "slots": SINGLE_STOCK_SLOTS,
        "max_weight": SINGLE_STOCK_MAX_WEIGHT,
        "risk": SINGLE_STOCK_RISK,
        "max_new_day": SINGLE_STOCK_MAX_NEW_DAY,
        "script_sha256": _file_sha256(Path(__file__)),
    })

    warnings: List[str] = []
    if float(getattr(engine_mod, "INITIAL_CAPITAL", INITIAL_CAPITAL)) != INITIAL_CAPITAL:
        warnings.append(
            f"engine INITIAL_CAPITAL={engine_mod.INITIAL_CAPITAL} differs from expected {INITIAL_CAPITAL}"
        )

    cap_map, cap_available, cap_w = _load_cap_csv(cap_csv)
    ind_map, ind_available, ind_w = _load_industry_csv(ind_csv)
    warnings.extend(cap_w)
    warnings.extend(ind_w)
    if weekly_only_skipped:
        warnings.append(
            f"Weekly-only families skipped (enable --include-weekly for 1w fallback): {','.join(weekly_only_skipped)}"
        )

    db = RobustnessDB(db_path)
    db.upsert_families(family_db_rows)
    db.set_meta("version", ROBUSTNESS_VERSION)
    db.set_meta("deadline_utc", _iso_utc(deadline_utc))
    db.set_meta("forecast", forecast)
    db.set_meta("cap_csv_available", cap_available)
    db.set_meta("industry_csv_available", ind_available)
    db.set_meta("include_weekly", include_weekly)
    db.set_meta("script_sha256", _file_sha256(Path(__file__)))
    db.set_meta("disclosures", {
        "no_investor_claims": True,
        "prior_historical_checks": [2025, 2026],
        "industry_snapshot": "as-of current Nifty500 snapshot (not temporal)",
        "short_selling": "1h intraday only; theoretical >=100% collateral, no leverage, 15:15 IST cover",
        "separate_from_portfolio": True,
    })

    state: Dict[str, Any] = {
        "version": ROBUSTNESS_VERSION,
        "status": "running",
        "started_utc": _iso_utc(start_utc),
        "workers": workers_req,
        "workers_effective": workers_req,
        "worker_fallback_note": "",
        "excess_time_note": "",
        "include_weekly": include_weekly,
        "cap_csv_available": cap_available,
        "industry_csv_available": ind_available,
        "forecast": forecast,
        "current": {},
        "session_rows_written": 0,
        "session_rows_skipped_resumed": 0,
        "session_errors": 0,
        "deferred_slices": [],
        "warnings": warnings,
    }
    _write_status_and_report(db, rob_dir, status_path, state, start_utc, deadline_utc)

    # Compile Numba kernel once on main thread before multithreading.
    state["current"] = {"step": "jit_warmup"}
    _write_status_and_report(db, rob_dir, status_path, state, start_utc, deadline_utc)
    _warmup_engine(engine_mod)

    # Order timeframes fastest/broadest first: 1d -> (1w if enabled) -> 1h.
    tf_order: List[str] = ["1d"]
    if include_weekly:
        tf_order.append("1w")
    tf_order.append("1h")

    # Group modes by timeframe so each (year, tf) panel and build_features() runs once.
    modes_by_tf: Dict[str, List[Tuple[str, str, str, int, int, str]]] = {}
    for ms in mode_specs:
        modes_by_tf.setdefault(ms[1], []).append(ms)

    def _time_left() -> float:
        return (deadline_utc - _utc_now()).total_seconds()

    # Attempt worker pool; gracefully fall back to 1 worker if needed.
    executor: Optional[ThreadPoolExecutor] = None
    if workers_req > 1:
        try:
            executor = ThreadPoolExecutor(max_workers=workers_req)
        except Exception as exc:
            state["workers_effective"] = 1
            state["worker_fallback_note"] = (
                f"ThreadPoolExecutor(workers={workers_req}) failed ({type(exc).__name__}: {exc}); "
                "fell back to sequential 1-worker execution."
            )
            warnings.append(state["worker_fallback_note"])
            executor = None

    stopped = False
    session_t0 = time.monotonic()
    last_status_ts = 0.0
    panels_loaded = 0

    try:
        for tf in tf_order:
            if stopped:
                break
            tf_mode_specs = modes_by_tf.get(tf, [])
            if not tf_mode_specs:
                continue

            # Determine which families need this tf.
            tf_families = [
                slug for slug in sorted(family_modes.keys())
                if any(m[1] == tf for m in family_modes[slug])
            ]
            if not tf_families:
                continue

            for yr in years:
                if STOP_EVENT.is_set() or _time_left() <= stop_reserve_sec:
                    stopped = True
                    break

                state["current"] = {"step": "load_panel", "year": yr, "tf": tf}
                _write_status_and_report(db, rob_dir, status_path, state, start_utc, deadline_utc)

                try:
                    panel = data_mod.load_panel(data_dir, cache_dir, int(yr), tf, cohort="equity")
                except Exception as exc:
                    msg = f"load_panel({yr}, {tf}, cohort='equity') failed: {type(exc).__name__}: {exc}"
                    warnings.append(msg)
                    state["warnings"] = warnings[-60:]
                    print(f"[warn] {msg}", flush=True)
                    continue

                try:
                    rpanel = RobustnessPanel(
                        year=yr,
                        tf=tf,
                        panel=panel,
                        signals_mod=signals_mod,
                        cap_map=cap_map,
                        cap_available=cap_available,
                        ind_map=ind_map,
                        ind_available=ind_available,
                        min_age=min_age,
                    )
                except Exception as exc:
                    msg = f"RobustnessPanel({yr}, {tf}) failed: {type(exc).__name__}: {exc}"
                    warnings.append(msg)
                    state["warnings"] = warnings[-60:]
                    print(f"[warn] {msg}\n{traceback.format_exc()}", flush=True)
                    del panel
                    gc.collect()
                    continue

                del panel
                gc.collect()
                panels_loaded += 1

                for w in rpanel.warnings:
                    if w not in warnings:
                        warnings.append(w)
                state["warnings"] = warnings[-60:]

                # Record full ticker completeness/eligibility metadata for this (year, tf).
                db.upsert_ticker_meta([tm.to_row(yr, tf) for tm in rpanel.all_tickers])

                print(
                    f"[panel] {yr}/{tf}: symbols={rpanel.n_sym} eligible={len(rpanel.eligible_tickers)} "
                    f"ineligible={rpanel.ineligible_counts} days_trade={rpanel.n_days_trade} "
                    f"rss={_get_rss_mb():.0f}MB",
                    flush=True,
                )

                if not rpanel.eligible_tickers:
                    warnings.append(f"{yr}/{tf}: 0 eligible ordinary equities meeting min_age={min_age}.")
                    del rpanel
                    gc.collect()
                    continue

                # Precompute per-family signals once per (year, tf, slug).
                for slug in tf_families:
                    if STOP_EVENT.is_set() or _time_left() <= stop_reserve_sec:
                        stopped = True
                        break

                    fam_info = raw_families[slug]
                    fst = str(fam_info.get("status", "unknown")).strip().lower()
                    slug_modes = [m for m in family_modes[slug] if m[1] == tf]

                    # Exact key skip check if every eligible (isin, cost) for a mode is already recorded.
                    expected_per_mode = len(rpanel.eligible_tickers) * len(costs_bps)
                    pending_modes: List[Tuple[Tuple[str, str, str, int, int, str], Set[Tuple[str, float]]]] = []
                    for ms in slug_modes:
                        done_keys = db.load_done_keys_for_slice(
                            yr, slug, ms[0], retry_errors=bool(args.retry_errors)
                        )
                        all_done = True
                        for tm in rpanel.eligible_tickers:
                            for bps in costs_bps:
                                if (tm.isin, bps) not in done_keys:
                                    all_done = False
                                    break
                            if not all_done:
                                break
                        if all_done:
                            state["session_rows_skipped_resumed"] += expected_per_mode
                            continue
                        pending_modes.append((ms, done_keys))

                    if not pending_modes:
                        continue

                    try:
                        ob, ob_high, ob_low, trend, entry_policy, lcnt, scnt, inv_g = (
                            rpanel.pack_family_signal(signals_mod, slug, profile)
                        )
                    except Exception as exc:
                        err_status = "overlay_only" if fst == "overlay" else "error"
                        msg = f"Signal failed {slug} {yr}/{tf} p{profile}: {type(exc).__name__}: {exc}"
                        warnings.append(msg)
                        state["warnings"] = warnings[-60:]
                        if err_status == "error":
                            state["session_errors"] += 1
                            print(f"[error] {msg}", flush=True)
                        # Record explicit error/overlay status only when missing.
                        err_rows: List[Dict[str, Any]] = []
                        for ms, done_keys in pending_modes:
                            mname, mtf, msleeve, _intr, sm, _req = ms
                            for tm in rpanel.eligible_tickers:
                                for bps in costs_bps:
                                    if (tm.isin, bps) in done_keys:
                                        continue
                                    err_rows.append(
                                        _make_zero_result_row(
                                            tm, yr, slug, fst, mname, mtf, msleeve, sm,
                                            profile, 0, bps, participation, rpanel.n_days_trade,
                                            0, err_status, error_msg=msg,
                                        )
                                    )
                            if len(err_rows) >= 2000:
                                db.insert_results(err_rows)
                                state["session_rows_written"] += len(err_rows)
                                err_rows.clear()
                        if err_rows:
                            db.insert_results(err_rows)
                            state["session_rows_written"] += len(err_rows)
                        continue

                    if fst == "overlay" and (lcnt + scnt) == 0:
                        warnings.append(f"Overlay family {slug} emitted 0 standalone signals in {yr}/{tf}; skipped.")
                        state["warnings"] = warnings[-60:]
                        del ob, ob_high, ob_low, trend
                        continue

                    # Precompute exact per-ticker signal counts for long & short once.
                    long_sig_counts = np.sum(ob == 1, axis=0)
                    short_sig_counts = np.sum(ob == 2, axis=0)

                    for ms, done_keys in pending_modes:
                        if STOP_EVENT.is_set() or _time_left() <= stop_reserve_sec:
                            stopped = True
                            state["deferred_slices"].append(f"{yr}/{tf}/{slug}/{ms[0]}")
                            break

                        mode_name, _mtf, sleeve, _intr, side_mode, _req = ms
                        _, p_vec = _build_single_stock_params(engine_mod, sleeve, side_mode, entry_policy)
                        sig_counts_col = long_sig_counts if side_mode == 0 else short_sig_counts

                        work_items: List[Tuple[TickerMeta, List[float], int]] = []
                        skipped_here = 0
                        for tm in rpanel.eligible_tickers:
                            needed = [bps for bps in costs_bps if (tm.isin, bps) not in done_keys]
                            if not needed:
                                skipped_here += len(costs_bps)
                                continue
                            work_items.append((tm, needed, int(sig_counts_col[tm.col_idx])))
                        state["session_rows_skipped_resumed"] += skipped_here

                        if not work_items:
                            continue

                        # Execute in bounded chunks for incremental WAL checkpointing and deadline safety.
                        for start_i in range(0, len(work_items), chunk_size):
                            if STOP_EVENT.is_set() or _time_left() <= stop_reserve_sec:
                                stopped = True
                                state["deferred_slices"].append(
                                    f"{yr}/{tf}/{slug}/{mode_name}@idx{start_i}/{len(work_items)}"
                                )
                                break
                            chunk = work_items[start_i : start_i + chunk_size]
                            try:
                                chunk_rows = _execute_chunk(
                                    executor, engine_mod, rpanel, chunk,
                                    ob, ob_high, ob_low, trend,
                                    slug, fst, ms, profile, entry_policy,
                                    p_vec, participation,
                                )
                            except Exception as exc:
                                # Runtime multithreading fallback to 1 worker.
                                if executor is not None:
                                    note = (
                                        f"Executor failed on {yr}/{tf}/{slug}/{mode_name} "
                                        f"({type(exc).__name__}: {exc}); falling back to 1 worker."
                                    )
                                    warnings.append(note)
                                    state["worker_fallback_note"] = note
                                    state["workers_effective"] = 1
                                    try:
                                        executor.shutdown(wait=False)
                                    except Exception:
                                        pass
                                    executor = None
                                    chunk_rows = _execute_chunk(
                                        None, engine_mod, rpanel, chunk,
                                        ob, ob_high, ob_low, trend,
                                        slug, fst, ms, profile, entry_policy,
                                        p_vec, participation,
                                    )
                                else:
                                    raise

                            db.insert_results(chunk_rows)
                            n_written = len(chunk_rows)
                            n_err = sum(1 for r in chunk_rows if r["status"] == "error")
                            state["session_rows_written"] += n_written
                            state["session_errors"] += n_err

                            now_mono = time.monotonic()
                            if (now_mono - last_status_ts) >= 5.0 or (start_i + chunk_size) >= len(work_items):
                                last_status_ts = now_mono
                                elapsed = max(1e-6, now_mono - session_t0)
                                rate = state["session_rows_written"] / elapsed
                                state["current"] = {
                                    "year": yr,
                                    "tf": tf,
                                    "strategy": slug,
                                    "mode": mode_name,
                                    "chunk_done": min(start_i + chunk_size, len(work_items)),
                                    "chunk_total": len(work_items),
                                    "session_rows_per_sec": round(rate, 1),
                                    "invalid_geom_signals": inv_g,
                                }
                                _write_status_and_report(
                                    db, rob_dir, status_path, state, start_utc, deadline_utc
                                )

                    del ob, ob_high, ob_low, trend, long_sig_counts, short_sig_counts

                del rpanel
                gc.collect()
                # Refresh aggregates & report after each finished (year, tf) panel.
                _write_status_and_report(
                    db, rob_dir, status_path, state, start_utc, deadline_utc,
                    write_aggregates=True, write_report=True,
                )
    finally:
        if executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass

    if panels_loaded == 0:
        state["status"] = "error"
        state["excess_time_note"] = "No panels loaded; check data_dir/cache_dir."
        exit_code = 1
    elif stopped:
        reason = "signal_interrupt" if STOP_EVENT.is_set() else "deadline_cap_reached"
        state["status"] = reason
        state["excess_time_note"] = (
            f"Stopped cleanly ({reason}) with {len(state['deferred_slices'])} deferred slice(s) "
            f"at remaining={_time_left():.1f}s. Resume with the same command to complete exact missing keys. "
            f"Optional 1w fallback (--include-weekly)={'enabled' if include_weekly else 'not_enabled'}."
        )
        exit_code = 0
    else:
        state["status"] = "completed"
        exit_code = 0

    state["current"] = {"step": "finalized"}
    _write_status_and_report(
        db, rob_dir, status_path, state, start_utc, deadline_utc,
        write_aggregates=True, write_report=True,
    )
    print(
        f"[{state['status']}] total_rows={state['completed_rows']} "
        f"session_written={state['session_rows_written']} "
        f"resumed_skipped={state['session_rows_skipped_resumed']} "
        f"errors={state['error_count']} "
        f"aggregates={state['aggregate_rows']} "
        f"db={db_path}",
        flush=True,
    )
    db.close()
    return exit_code


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Single-stock robustness diagnostics for the NSE/ICT wide study."
    )
    p.add_argument(
        "--deadline",
        type=str,
        default=None,
        help="UTC deadline (e.g. '2026-12-19 04:22:11 UTC' or '2026-12-19T04:22:11Z').",
    )
    p.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Base study output directory (robustness files saved under <out>/robustness/).",
    )
    p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Data cache directory (default: <out>/cache).",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Raw NSE data directory containing instruments_filtered.csv (default: indian_data).",
    )
    p.add_argument(
        "--cap-csv",
        type=str,
        default=None,
        help="AMFI cap metadata CSV (default: <out>/metadata/cap.csv).",
    )
    p.add_argument(
        "--industry-csv",
        type=str,
        default=None,
        help="Nifty500 industry metadata CSV (default: <out>/metadata/industry.csv).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Worker threads sharing GIL-free Numba simulate kernel (default: 4).",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Tickers per SQLite WAL checkpoint chunk (default: 200).",
    )
    p.add_argument(
        "--years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_YEARS),
        help="Comma-separated independent chronological years (default: 2023,2024,2025,2026).",
    )
    p.add_argument(
        "--costs",
        type=str,
        default=",".join(f"{c:g}" for c in DEFAULT_COSTS_BPS),
        help="Comma-separated slippage bps per side (default: 5,10).",
    )
    p.add_argument(
        "--profile",
        type=int,
        default=0,
        help="Strategy profile index (default: 0 core profile).",
    )
    p.add_argument(
        "--min-age",
        type=int,
        default=DEFAULT_MIN_AGE,
        help="Minimum completed prior sessions before trading (default: 60).",
    )
    p.add_argument(
        "--participation",
        type=float,
        default=DEFAULT_PARTICIPATION,
        help="Nominal participation fraction of causal prior-20 bar volume (default: 0.01).",
    )
    p.add_argument(
        "--include-weekly",
        action="store_true",
        help="Also run 1w_weekly_long where family styles include 'weekly' (fallback/extension).",
    )
    p.add_argument(
        "--families",
        type=str,
        default=None,
        help="Optional comma-separated subset of family slugs to execute.",
    )
    p.add_argument(
        "--stop-reserve-sec",
        type=float,
        default=DEFAULT_STOP_RESERVE_SEC,
        help="Seconds reserved before --deadline for final checkpoint and aggregation (default: 60).",
    )
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry previously recorded status='error' keys on resume.",
    )
    p.add_argument(
        "--status",
        action="store_true",
        help="Print current status.json and SQLite summary and exit.",
    )
    p.add_argument(
        "--dry-run-forecast",
        action="store_true",
        help="Print approximate trial forecasts without running simulations.",
    )
    p.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Recompute aggregates, aggregates.csv, and report.md from existing SQLite DB.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    rob_dir = Path(args.out) / "robustness"
    if args.status:
        return _status_only(rob_dir)

    _install_signal_handlers()
    try:
        return _run_robustness(args)
    except KeyboardInterrupt:
        print("\nInterrupted cleanly.", flush=True)
        return 130
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[fatal] {err_msg}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        try:
            _atomic_write_json(rob_dir / "last_fatal.json", {
                "time_utc": _iso_utc(_utc_now()),
                "error": err_msg,
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
