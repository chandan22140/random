#!/usr/bin/env python3
"""Separate, resumable NSE interaction study scoped to missing degrees of freedom.

Complements ``indian_ict_wide_run.py`` without modifying it, importing it with
side effects, or mutating any shared database or cache file.

Reused repository APIs (imported lazily inside pipeline execution so ``--status``
stays lightweight):
- ``indian_ict_wide_data``: ``load_panel``, ``SCHEMA_VERSION``, ``MANIFEST_FILENAME``
- ``indian_ict_wide_signals``: ``FAMILIES``, ``FAMILY_META``, ``EXECUTABLE_SLUGS``,
  ``build_features``, ``strategy_signal``, ``_compute_atr14_2d``,
  ``_compute_atr14_1d``, ``_compute_swings_and_structure``
- ``indian_joint_engine``: ``simulate``, ``PARAM_NAMES``, ``calc_exec_fee``,
  ``INITIAL_CAPITAL``, ``NSE_FEE_SWITCH_DATE``, ``INTRADAY_SQUAREOFF_MINUTE``
- ``indian_ict_wide_run``: ``PanelContext``, ``PreparedSignal``,
  ``_pack_custom_signals_numba``, ``_calc_atr14_causal_numba``,
  ``_signal_stats_for_indices_numba``, ``_derive_extra_metrics``,
  ``_zero_metrics_row``, ``_pack_param_vec``, ``_normalize_param_dict``,
  ``_core_params_for``, ``_supported_sleeve_modes``, ``_load_cap_csv``,
  ``_load_industry_csv``, ``CohortSpec``, ``FOLD_ROLES``, ``SIDE_LABELS``,
  ``SELECTION_YEARS``, ``VALIDATION_YEARS``, ``EXAMINED_LATEST_YEARS``,
  ``AGE_GATE_SESSIONS``, ``DEFAULT_PARTICIPATION``,
  ``DEFAULT_TIMEOUT_BY_SLEEVE_TF``, ``CORE_PAIRED_COSTS_BPS``, ``CRORE_INR``,
  ``_get_rss_mb``, ``_canonical_json``, ``_sha256_text``, ``_atomic_write_text``,
  ``_atomic_write_json``, ``_file_sha256``, ``_parse_deadline_utc``, ``_utc_now``,
  ``_iso_utc``, ``_iso_ist``, ``_safe_float``, ``_fmt_num``

Missing degrees of freedom covered (not crossed in wide runner Stage F):
1. Swing confirmation flank / narrower causal swing window ``(left_L, right_R)``
   across swing-dependent structure families (neutral baseline ``2L2R``).
2. ATR period separated cleanly into ``signal_atr_period`` (feature dict
   ``atr14`` / ``bench_atr14`` + ``eqh`` / ``eql``) vs ``exit_atr_period``
   (engine ``atr`` array, activated only when ``atr_buffer > 0`` or
   ``trail_mode != 0 and trail_atr > 0``).
3. Break-even confirmation modes (``be_mode`` in ``0/1/2``), volume confirmation
   (``be_volume``), acceleration (``be_speed``), institutional candle
   (``be_candle``), and offset (``be_offset``) crossed with ``stop_profile``
   inside a live partial-exit template (``tp1 > 0, partial < 1.0``).
4. Materially plausible ``max_cost_r`` cost-to-R gates, lagged NIFTYBEES regime
   gates, delivery-only ``adverse_market_sessions``, 15/20 bps cost robustness,
   and optional overlapping AMFI ``cap x turnover`` stratification.

Critical disclosures:
- Local NSE data only; no broker APIs, credentials, or network access.
- 2023 and 2024 are two independent chronological selection/discovery folds.
- 2025 (validation) and 2026 (examined_latest) were previously inspected in this
  workspace: mechanical replay of frozen configs is NOT a new unseen holdout.
- Delivery (1h/2h/1d) and weekly (1w) sleeves are strictly long-only.
- Cash-intraday shorts (optional late wave E7 only) assume theoretical
  availability with full-notional collateral, no leverage, and 15:15 IST
  square-off; borrow/circuit/ban restrictions are not evidenced locally.
- Held/semantically invalid fields: ``sma=0``, ``polarity=0``, ``room=0.0``,
  ``swing_idx=0``, ``fee_scale=1.0``, ``entry_expiry=1`` (when ``entry_policy=3``),
  and ``adverse_market_sessions=0`` (for intraday sleeve).
- Neutral baseline parity is explicitly verified against ``build_features`` and
  ``_calc_atr14_causal_numba`` before scoring non-baseline overrides.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import statistics
import sys
import threading
import time
import traceback
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover - keeps --status lightweight without numba
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def _wrap(fn):
            return fn

        return _wrap


STUDY_VERSION = "1.0.0"
DEFAULT_OUT_DIR = Path("output/indian_ict_overnight")
DEFAULT_DATA_DIR = Path("indian_data")
DEFAULT_CACHE_DIR = Path("output/indian_ict_overnight/cache")
DEFAULT_CAP_CSV = Path("output/indian_ict_overnight/metadata/cap.csv")
DEFAULT_IND_CSV = Path("output/indian_ict_overnight/metadata/industry.csv")

IST_TZ = timezone(timedelta(hours=5, minutes=30))
STOP_EVENT = threading.Event()

# ---------------------------------------------------------------------------
# Family tiers & structural dependency audit (exact partition of 37 exec slugs)
# ---------------------------------------------------------------------------

# Tier 1: Representative distinct direct & explicit proxy book families
TIER1_MULTI_TF: Tuple[str, ...] = (
    # Direct swing-dependent (3): ep=3, ep=3, ep=0
    "mss",
    "liquidity_sweep",
    "ote_retracement",
    # Proxy swing-dependent (4): blocks, confluence, cross-market
    "order_block",
    "breaker_block",
    "unicorn",
    "smt_niftybees",
    # Direct non-swing + controls (3)
    "fvg_retest",
    "ctrl_raw_ob",
    "ctrl_range_breakout",
)
TIER1_INTRADAY_ONLY: Tuple[str, ...] = (
    "silver_bullet_nse",   # proxy, intraday, uses stock swings, ep=0
    "nse_early_reversal",  # proxy, intraday, uses stock swings, ep=3
)
TIER1_FAMILIES: Tuple[str, ...] = TIER1_MULTI_TF + TIER1_INTRADAY_ONLY

# Tier 2: All remaining swing-dependent families (7) + key non-swing book models (4)
TIER2_FAMILIES: Tuple[str, ...] = (
    "mitigation_block",
    "liquidity_run",
    "mmxm",
    "irl_to_erl",
    "erl_to_irl",
    "broadening_reversal",
    "rs_nifty_proxy",              # consumes bench swings only (not stock swings)
    "turtle_soup",
    "ctrl_range_breakout_pullback",
    "ifvg",
    "cisd",
)

# Tier 3: All remaining non-swing executable families (14 -> total 37/37)
TIER3_FAMILIES: Tuple[str, ...] = (
    "rejection_block",
    "propulsion_block",
    "vacuum_block",
    "balanced_price_range",
    "implied_fvg",
    "liquidity_void",
    "amd_session",
    "amd_swing",
    "judas_swing_nse",
    "nse_late_reversal",
    "weekly_range_profile",
    "sons",
    "htf_sons",
    "daily_bias_pullback",
)

STOCK_SWING_FAMILIES = frozenset({
    "order_block",
    "breaker_block",
    "mitigation_block",
    "mss",
    "liquidity_sweep",
    "liquidity_run",
    "ote_retracement",
    "silver_bullet_nse",
    "nse_early_reversal",
    "unicorn",
    "mmxm",
    "irl_to_erl",
    "erl_to_irl",
    "broadening_reversal",
    "smt_niftybees",
})
BENCH_SWING_FAMILIES = frozenset({
    "smt_niftybees",
    "rs_nifty_proxy",
})
SWING_DEPENDENT_FAMILIES = STOCK_SWING_FAMILIES | BENCH_SWING_FAMILIES

FAMILY_TIER: Dict[str, int] = {}
for _s in TIER1_FAMILIES:
    FAMILY_TIER[_s] = 1
for _s in TIER2_FAMILIES:
    FAMILY_TIER[_s] = 2
for _s in TIER3_FAMILIES:
    FAMILY_TIER[_s] = 3

SMOKE_FAMILIES: Tuple[str, ...] = (
    "mss",          # direct, swing-dependent, entry_policy=3
    "order_block",  # proxy, swing-dependent, entry_policy=0
    "ctrl_raw_ob",  # direct control, non-swing, entry_policy=0
)

# ---------------------------------------------------------------------------
# Hierarchical causal factor grids
# ---------------------------------------------------------------------------

# (left_L, right_R) causal pivot confirmation flank specs
SWING_NEUTRAL: Tuple[int, int] = (2, 2)
SWING_CORE_SPECS: Tuple[Tuple[int, int], ...] = (
    (1, 1),  # narrower symmetric window (1-bar confirm lag)
    (2, 1),  # asymmetric faster right flank (1-bar confirm lag)
    (2, 2),  # baseline neutral (2-bar confirm lag)
    (3, 3),  # wider symmetric window (3-bar confirm lag)
)
SWING_EXPANDED_SPECS: Tuple[Tuple[int, int], ...] = (
    (1, 1),
    (1, 2),  # isolates left flank=1 holding right=2
    (2, 1),  # isolates right flank=1 holding left=2
    (2, 2),
    (2, 3),  # isolates right flank=3 holding left=2
    (3, 2),  # isolates left flank=3 holding right=2
    (3, 3),
)
SWING_CORNER_SPECS: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 2), (3, 3))

# Signal vs exit ATR period grids (neutral = 14)
ATR_NEUTRAL = 14
SIGNAL_ATR_CORE_PERIODS: Tuple[int, ...] = (7, 14, 21)
SIGNAL_ATR_EXPANDED_PERIODS: Tuple[int, ...] = (7, 10, 14, 21, 28)
EXIT_ATR_CORE_PERIODS: Tuple[int, ...] = (7, 14, 21)
EXIT_ATR_EXPANDED_PERIODS: Tuple[int, ...] = (7, 10, 14, 21, 28)

# Exit-ATR templates: exit_atr_period is ONLY live when atr_buffer>0 or (trail_mode!=0 and trail_atr>0)
ATR_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "core_no_atr_exit": {
        "atr_buffer": 0.0,
        "trail_mode": 0,
        "trail_atr": 0.0,
        "tp1": 2.0,
        "tp2": 0.0,
        "partial": 1.0,
        "be_mode": 0,
        "exit_atr_active": False,
    },
    "atr_buf_and_trail": {
        "atr_buffer": 0.25,
        "trail_mode": 1,
        "trail_atr": 0.50,
        "tp1": 1.5,
        "tp2": 3.0,
        "partial": 0.5,
        "be_mode": 0,
        "exit_atr_active": True,
    },
    "atr_buf_only": {
        "atr_buffer": 0.25,
        "trail_mode": 0,
        "trail_atr": 0.0,
        "tp1": 2.0,
        "tp2": 0.0,
        "partial": 1.0,
        "be_mode": 0,
        "exit_atr_active": True,
    },
    "atr_trail_only": {
        "atr_buffer": 0.0,
        "trail_mode": 2,
        "trail_atr": 0.50,
        "tp1": 0.0,
        "tp2": 0.0,
        "partial": 0.0,
        "be_mode": 0,
        "exit_atr_active": True,
    },
}

# BE / volume / acceleration / candle / offset arms inside live partial-exit template
BE_PARTIAL_BASE: Dict[str, Any] = {
    "tp1": 1.5,
    "tp2": 3.0,
    "partial": 0.5,
    "trail_mode": 0,
    "trail_atr": 0.0,
}

# (arm_label, be_mode, speed_flag (0=off,1=fast), be_volume, be_offset, be_candle)
BE_ARMS_CORE: Tuple[Tuple[str, int, int, float, float, int], ...] = (
    ("be0_none",           0, 0, 0.0, 0.0, 0),  # neutral comparator within partial=0.5
    ("be1_imm",            1, 0, 0.0, 0.0, 0),  # unconditional BE after TP1 touch
    ("be1_imm_off02",      1, 0, 0.0, 0.2, 0),  # unconditional BE + 0.2R lock
    ("be2_c_v0_s0",        2, 0, 0.0, 0.0, 0),  # close >= TP1 only
    ("be2_c_v12_s0",       2, 0, 1.2, 0.0, 0),  # close >= TP1 & vol >= 1.2x vavg
    ("be2_c_v15_s0",       2, 0, 1.5, 0.0, 0),  # close >= TP1 & vol >= 1.5x vavg
    ("be2_c_v0_sf",        2, 1, 0.0, 0.0, 0),  # close >= TP1 & fast accel
    ("be2_c_v12_sf",       2, 1, 1.2, 0.0, 0),  # close >= TP1 & vol>=1.2x & fast accel
    ("be2_c_v15_sf",       2, 1, 1.5, 0.0, 0),  # close >= TP1 & vol>=1.5x & fast accel
)
BE_ARMS_EXPANDED_CANDLE: Tuple[Tuple[str, int, int, float, float, int], ...] = (
    ("be2_c_v0_s0_c1",     2, 0, 0.0, 0.0, 1),  # institutional 60%-body candle only
    ("be2_c_v12_s0_c1",    2, 0, 1.2, 0.0, 1),  # vol>=1.2x + candle
    ("be2_c_v0_sf_c1",     2, 1, 0.0, 0.0, 1),  # accel + candle
    ("be2_c_v12_sf_c1",    2, 1, 1.2, 0.0, 1),  # vol>=1.2x + accel + candle
    ("be2_c_v12_sf_off02", 2, 1, 1.2, 0.2, 0),  # vol>=1.2x + accel + 0.2R offset
)
BE_ARM_LOOKUP: Dict[str, Tuple[int, int, float, float, int]] = {
    lbl: (bm, sf, bv, bo, bc) for lbl, bm, sf, bv, bo, bc in (BE_ARMS_CORE + BE_ARMS_EXPANDED_CANDLE)
}

BE_SPEED_FAST_BY_SLEEVE_TF: Dict[Tuple[str, str], int] = {
    ("delivery", "1d"): 3,   # <= 3 sessions to TP1
    ("delivery", "2h"): 4,   # <= 1 session (4 bars/day)
    ("delivery", "1h"): 7,   # <= 1 session (7 bars/day)
    ("intraday", "2h"): 2,   # <= half session
    ("intraday", "1h"): 3,   # <= first 3 hours
    ("weekly", "1w"): 2,     # <= 2 weeks
}

# Stop-size factor crossed with BE arms (base = neutral comparator)
STOP_PROFILES_BY_SLEEVE: Dict[str, Dict[str, Dict[str, float]]] = {
    "delivery": {
        "tight":    {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.005, "max_stop": 0.05},
        "base":     {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.005, "max_stop": 0.20},
        "wide_buf": {"atr_buffer": 0.30, "stop_buffer_pct": 0.0, "min_stop": 0.005, "max_stop": 0.25},
    },
    "intraday": {
        "tight":    {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.002, "max_stop": 0.025},
        "base":     {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.002, "max_stop": 0.08},
        "wide_buf": {"atr_buffer": 0.30, "stop_buffer_pct": 0.0, "min_stop": 0.002, "max_stop": 0.10},
    },
    "weekly": {
        "tight":    {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.01,  "max_stop": 0.10},
        "base":     {"atr_buffer": 0.0,  "stop_buffer_pct": 0.0, "min_stop": 0.01,  "max_stop": 0.30},
        "wide_buf": {"atr_buffer": 0.30, "stop_buffer_pct": 0.0, "min_stop": 0.01,  "max_stop": 0.35},
    },
}

# Materially plausible lagged regime gates (neutral = reg_none)
# Note: for side_mode=0 (long-only), mkt_trend=1 and mkt_trend=2 are identical.
GATE_DEFS: Dict[str, Dict[str, float]] = {
    "reg_none":           {"mkt_trend": 0, "max_mkt_dd": 0.0,  "min_breadth": 0.0,  "max_breadth": 0.0},
    "reg_bull":           {"mkt_trend": 1, "max_mkt_dd": 0.0,  "min_breadth": 0.0,  "max_breadth": 0.0},
    "reg_dd10":           {"mkt_trend": 0, "max_mkt_dd": 0.10, "min_breadth": 0.0,  "max_breadth": 0.0},
    "reg_br40":           {"mkt_trend": 0, "max_mkt_dd": 0.0,  "min_breadth": 0.40, "max_breadth": 0.0},
    "reg_bull_dd10_br40": {"mkt_trend": 1, "max_mkt_dd": 0.10, "min_breadth": 0.40, "max_breadth": 0.0},
}
MAX_COST_R_CORE: Tuple[float, ...] = (0.0, 0.25, 0.50)
MAX_COST_R_CROSS: Tuple[float, ...] = (0.0, 0.35)
ADVERSE_SESSIONS_DELIVERY: Tuple[int, ...] = (0, 3, 5)
ROBUSTNESS_COSTS_BPS: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)
STRESS_COSTS_EXTRA_BPS: Tuple[float, ...] = (15.0, 20.0)
PARTICIPATION_SENSITIVITY: Tuple[float, ...] = (0.005, 0.01, 0.02)

CAP_TURNOVER_STRATA: Tuple[Tuple[str, str], ...] = (
    ("cap_large", "liq_50cr_plus"),
    ("cap_large", "liq_5_50cr"),
    ("cap_mid",   "liq_50cr_plus"),
    ("cap_mid",   "liq_5_50cr"),
    ("cap_mid",   "liq_0p5_5cr"),
    ("cap_small", "liq_5_50cr"),
    ("cap_small", "liq_0p5_5cr"),
)

# Explicit disclosure tables for summary reporting
HELD_AND_INVALID_DIMENSIONS: List[Dict[str, str]] = [
    {"dimension": "sma", "held_value": "0", "reason": "PanelContext supplies zeros_i8; enabling sma=1 rejects every bar."},
    {"dimension": "polarity", "held_value": "0", "reason": "PanelContext supplies zeros_i8; enabling polarity in (1,2) rejects every bar."},
    {"dimension": "room", "held_value": "0.0", "reason": "PanelContext supplies nans_f32; simulate ignores non-finite room values."},
    {"dimension": "swing_idx", "held_value": "0", "reason": "_pack_custom_signals_numba packs a single signal-direction plane into trend[0]; structural swing variation is applied at feature/signal layer."},
    {"dimension": "entry_expiry (entry_policy=3)", "held_value": "1", "reason": "Next-open signals set pend_ready=1 immediately; expiry > 1 has no effect."},
    {"dimension": "fee_scale", "held_value": "1.0", "reason": "Fixed realistic NSE fee schedule (pre/post 2026-03-01 switch in calc_exec_fee)."},
    {"dimension": "adverse_market_sessions (intraday)", "held_value": "0", "reason": "Intraday sleeve closes all trades by 15:15 IST same day; multi-session streak exit is semantically invalid for intraday holds."},
    {"dimension": "delivery/weekly short side", "held_value": "side_mode=0 only", "reason": "Cash delivery and weekly shorting are strictly prohibited."},
    {"dimension": "mkt_trend=2 vs 1 (side_mode=0)", "held_value": "merged as mkt_trend=1", "reason": "For long-only trades both require mkt_trend > 0 (NIFTYBEES > SMA)."},
    {"dimension": "mkt_trend=3 (side_mode=0)", "held_value": "excluded", "reason": "Bear-only gate is contrarian-only for long-only delivery; excluded from plausible gate grid."},
    {"dimension": "be_mode/speed/volume/offset/candle when partial=1.0", "held_value": "inert", "reason": "TP1 closes 100% of position and skips break-even block; BE factorial runs strictly inside tp1=1.5, tp2=3.0, partial=0.5."},
    {"dimension": "be_speed/volume/candle when be_mode in (0,1)", "held_value": "inert", "reason": "Engine evaluates speed/volume/candle strictly inside be_mode==2 after close >= TP1."},
    {"dimension": "exit_atr_period when atr_buffer=0 and trail_atr=0", "held_value": "inert", "reason": "Engine reads atr[atr_idx] only when atr_buffer>0 or (trail_mode!=0 and trail_atr>0)."},
    {"dimension": "max_breadth", "held_value": "0.0", "reason": "Upper breadth cap not swept in this study (deferred); avoids invalid min_breadth >= max_breadth pairs."},
    {"dimension": "core runner Stage F dims", "held_value": "held fixed unless crossed", "reason": "Stops/expiry/timeouts/exits/slots/weights/risk/max_new_day sweeps already live in indian_ict_wide_run.py Stage F."},
    {"dimension": "AMFI cap historical accuracy / industry as-of", "held_value": "disclosed", "reason": "Uses metadata/cap.csv (year-start) when available; blocked_missing_metadata recorded otherwise. Industry cohorts are as-of current snapshot only."},
]

# ---------------------------------------------------------------------------
# Signal handlers & tiny stdlib helpers (used even before lazy imports)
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


def _resolve_base_dir(out_arg: str, smoke: bool) -> Path:
    p = Path(out_arg)
    inter_dir = p if p.name.lower() == "interactions" else (p / "interactions")
    if smoke and not inter_dir.name.lower().startswith("smoke"):
        return inter_dir / "smoke"
    return inter_dir


def _swing_label(left: int, right: int) -> str:
    return f"{int(left)}L{int(right)}R"


def _atr_scope_label(sig_atr: int, exit_atr: int) -> str:
    if sig_atr == ATR_NEUTRAL and exit_atr == ATR_NEUTRAL:
        return "baseline"
    if sig_atr != ATR_NEUTRAL and exit_atr == ATR_NEUTRAL:
        return "signal_only"
    if sig_atr == ATR_NEUTRAL and exit_atr != ATR_NEUTRAL:
        return "exit_only"
    return "both"


def _median_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(statistics.median(vals))


def _iqr_or_none(vals: Sequence[float]) -> Optional[float]:
    if len(vals) < 2:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


# ---------------------------------------------------------------------------
# Bounded causal indicator extensions (exact match at neutral 2L2R / ATR14)
# ---------------------------------------------------------------------------

if HAS_NUMBA:
    @njit(cache=False)
    def _calc_exit_atr_causal_numba(h, l, c, period):
        """Strictly causal Wilder SMA-seeded ATR(period) per symbol.

        Matches ``indian_ict_wide_run._calc_atr14_causal_numba`` bit-for-bit at
        ``period == 14``. Uses cache=False to avoid __pycache__ contention with
        a concurrently running core pipeline.
        """
        t_len = h.shape[0]
        n_sym = h.shape[1]
        out = np.full((1, t_len, n_sym), np.nan, dtype=np.float32)
        if period <= 0:
            return out
        prev_c = np.full(n_sym, np.nan, dtype=np.float64)
        has_prev = np.zeros(n_sym, dtype=np.int8)
        count = np.zeros(n_sym, dtype=np.int64)
        tr_sum = np.zeros(n_sym, dtype=np.float64)
        atr_cur = np.zeros(n_sym, dtype=np.float64)
        p_f = float(period)
        pm1 = float(period - 1)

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
                if cnt < period:
                    tr_sum[j] += tr
                elif cnt == period:
                    tr_sum[j] += tr
                    val = tr_sum[j] / p_f
                    atr_cur[j] = val
                    out[0, t, j] = np.float32(val)
                else:
                    val = (atr_cur[j] * pm1 + tr) / p_f
                    atr_cur[j] = val
                    out[0, t, j] = np.float32(val)
        return out

    @njit(cache=False)
    def _compute_swings_causal_numba(h, l, c, valid, atr_sig, left_l, right_r):
        """Strictly causal (left_L, right_R) swing detector + ITH/ITL + ms_trend + EQH/EQL.

        Pivot at ``p = t - right_r`` confirms ONLY at bar ``t`` when ALL bars in
        ``[t - left_l - right_r, ..., t]`` are valid. Uses float32 comparisons
        matching ``indian_ict_wide_signals._compute_swings_and_structure`` exactly
        at ``(left_l=2, right_r=2)``.
        """
        t_len = h.shape[0]
        n_sym = h.shape[1]
        sw_h_conf = np.zeros((t_len, n_sym), dtype=np.bool_)
        sw_l_conf = np.zeros((t_len, n_sym), dtype=np.bool_)
        last_sw_h = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        prev_sw_h = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        last_sw_l = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        prev_sw_l = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        last_sw_h_bar = np.full((t_len, n_sym), -1, dtype=np.int16)
        last_sw_l_bar = np.full((t_len, n_sym), -1, dtype=np.int16)
        last_ith = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        last_itl = np.full((t_len, n_sym), np.nan, dtype=np.float32)
        ms_trend = np.zeros((t_len, n_sym), dtype=np.int8)
        eqh = np.zeros((t_len, n_sym), dtype=np.bool_)
        eql = np.zeros((t_len, n_sym), dtype=np.bool_)

        cur_lh = np.full(n_sym, np.nan, dtype=np.float32)
        cur_ph = np.full(n_sym, np.nan, dtype=np.float32)
        cur_ll = np.full(n_sym, np.nan, dtype=np.float32)
        cur_pl = np.full(n_sym, np.nan, dtype=np.float32)
        cur_lh_b = np.full(n_sym, -1, dtype=np.int16)
        cur_ph_b = np.full(n_sym, -1, dtype=np.int16)
        cur_ll_b = np.full(n_sym, -1, dtype=np.int16)
        cur_pl_b = np.full(n_sym, -1, dtype=np.int16)

        sh_2 = np.full(n_sym, np.nan, dtype=np.float32)
        sh_1 = np.full(n_sym, np.nan, dtype=np.float32)
        sh_0 = np.full(n_sym, np.nan, dtype=np.float32)
        sl_2 = np.full(n_sym, np.nan, dtype=np.float32)
        sl_1 = np.full(n_sym, np.nan, dtype=np.float32)
        sl_0 = np.full(n_sym, np.nan, dtype=np.float32)
        cur_ith = np.full(n_sym, np.nan, dtype=np.float32)
        cur_itl = np.full(n_sym, np.nan, dtype=np.float32)
        cur_tr = np.zeros(n_sym, dtype=np.int8)
        cur_eqh = np.zeros(n_sym, dtype=np.bool_)
        cur_eql = np.zeros(n_sym, dtype=np.bool_)

        eq_mult = np.float32(0.25)
        half = np.float32(0.5)
        span_start = left_l + right_r

        for t in range(t_len):
            can_conf = t >= span_start
            p = t - right_r
            for j in range(n_sym):
                nh = False
                nl = False
                if can_conf:
                    all_ok = True
                    for u in range(t - span_start, t + 1):
                        if not valid[u, j]:
                            all_ok = False
                            break
                    if all_ok:
                        hp = h[p, j]
                        lp = l[p, j]
                        is_hi = True
                        is_lo = True
                        for k in range(1, left_l + 1):
                            if hp < h[p - k, j]:
                                is_hi = False
                            if lp > l[p - k, j]:
                                is_lo = False
                        if is_hi or is_lo:
                            for k in range(1, right_r + 1):
                                if hp <= h[p + k, j]:
                                    is_hi = False
                                if lp >= l[p + k, j]:
                                    is_lo = False
                        nh = is_hi
                        nl = is_lo

                if nh:
                    sw_h_conf[t, j] = True
                    piv_val = h[p, j]
                    piv_b = np.int16(p if p < 32767 else 32767)
                    cur_ph[j] = cur_lh[j]
                    cur_ph_b[j] = cur_lh_b[j]
                    cur_lh[j] = piv_val
                    cur_lh_b[j] = piv_b
                    sh_2[j] = sh_1[j]
                    sh_1[j] = sh_0[j]
                    sh_0[j] = piv_val
                    if math.isfinite(float(sh_2[j])) and math.isfinite(float(sh_1[j])):
                        if (sh_1[j] >= sh_2[j]) and (sh_1[j] > sh_0[j]):
                            cur_ith[j] = sh_1[j]

                if nl:
                    sw_l_conf[t, j] = True
                    piv_val = l[p, j]
                    piv_b = np.int16(p if p < 32767 else 32767)
                    cur_pl[j] = cur_ll[j]
                    cur_pl_b[j] = cur_ll_b[j]
                    cur_ll[j] = piv_val
                    cur_ll_b[j] = piv_b
                    sl_2[j] = sl_1[j]
                    sl_1[j] = sl_0[j]
                    sl_0[j] = piv_val
                    if math.isfinite(float(sl_2[j])) and math.isfinite(float(sl_1[j])):
                        if (sl_1[j] <= sl_2[j]) and (sl_1[j] < sl_0[j]):
                            cur_itl[j] = sl_1[j]

                at = atr_sig[t, j]
                has_at = math.isfinite(float(at)) and (at > np.float32(0.0))
                if nh:
                    ph_v = cur_ph[j]
                    cur_eqh[j] = (
                        has_at
                        and math.isfinite(float(ph_v))
                        and ((cur_lh_b[j] - cur_ph_b[j]) >= 3)
                        and (np.abs(cur_lh[j] - ph_v) <= np.float32(eq_mult * at))
                    )
                if nl:
                    pl_v = cur_pl[j]
                    cur_eql[j] = (
                        has_at
                        and math.isfinite(float(pl_v))
                        and ((cur_ll_b[j] - cur_pl_b[j]) >= 3)
                        and (np.abs(cur_ll[j] - pl_v) <= np.float32(eq_mult * at))
                    )

                if valid[t, j]:
                    ct = c[t, j]
                    lh_v = cur_lh[j]
                    ll_v = cur_ll[j]
                    brk_up = math.isfinite(float(lh_v)) and (ct > lh_v)
                    brk_dn = math.isfinite(float(ll_v)) and (ct < ll_v)
                    if brk_up and brk_dn:
                        mid = np.float32(half * (h[t, j] + l[t, j]))
                        if ct >= mid:
                            brk_dn = False
                        else:
                            brk_up = False
                    if brk_up:
                        cur_tr[j] = 1
                    elif brk_dn:
                        cur_tr[j] = -1

                last_sw_h[t, j] = cur_lh[j]
                prev_sw_h[t, j] = cur_ph[j]
                last_sw_l[t, j] = cur_ll[j]
                prev_sw_l[t, j] = cur_pl[j]
                last_sw_h_bar[t, j] = cur_lh_b[j]
                last_sw_l_bar[t, j] = cur_ll_b[j]
                last_ith[t, j] = cur_ith[j]
                last_itl[t, j] = cur_itl[j]
                ms_trend[t, j] = cur_tr[j]
                eqh[t, j] = cur_eqh[j]
                eql[t, j] = cur_eql[j]

        return (
            sw_h_conf, sw_l_conf, last_sw_h, prev_sw_h, last_sw_l, prev_sw_l,
            last_sw_h_bar, last_sw_l_bar, last_ith, last_itl, ms_trend, eqh, eql,
        )
else:
    def _calc_exit_atr_causal_numba(h, l, c, period):  # pragma: no cover
        raise RuntimeError("Numba is required to run simulations.")

    def _compute_swings_causal_numba(h, l, c, valid, atr_sig, left_l, right_r):  # pragma: no cover
        raise RuntimeError("Numba is required to run simulations.")


def _compute_swings_causal_dict(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    valid: np.ndarray,
    atr_sig: np.ndarray,
    left_l: int,
    right_r: int,
) -> Dict[str, np.ndarray]:
    res = _compute_swings_causal_numba(
        np.ascontiguousarray(h, dtype=np.float32),
        np.ascontiguousarray(l, dtype=np.float32),
        np.ascontiguousarray(c, dtype=np.float32),
        np.ascontiguousarray(valid, dtype=np.bool_),
        np.ascontiguousarray(atr_sig, dtype=np.float32),
        int(left_l),
        int(right_r),
    )
    keys = (
        "sw_h_conf", "sw_l_conf", "last_sw_h", "prev_sw_h", "last_sw_l", "prev_sw_l",
        "last_sw_h_bar", "last_sw_l_bar", "last_ith", "last_itl", "ms_trend", "eqh", "eql",
    )
    return dict(zip(keys, res))


def _verify_neutral_baseline_parity(
    wide_run: Any,
    signals_mod: Any,
    ctx: Any,
) -> Dict[str, Any]:
    """Assert generalized causal helpers match baseline 2L2R / ATR14 exactly."""
    h_f = np.ascontiguousarray(ctx.features["h"], dtype=np.float32)
    l_f = np.ascontiguousarray(ctx.features["l"], dtype=np.float32)
    c_f = np.ascontiguousarray(ctx.features["c"], dtype=np.float32)
    v_f = np.ascontiguousarray(ctx.features["valid"], dtype=np.bool_)

    # 1) Signal ATR14 parity (reuses signals_mod._compute_atr14_2d directly)
    atr_sig_14 = signals_mod._compute_atr14_2d(h_f, l_f, c_f, v_f, period=14)
    sig_atr_ok = bool(np.array_equal(atr_sig_14, ctx.features["atr14"], equal_nan=True))
    diff_sig = np.nanmax(np.abs(atr_sig_14.astype(np.float64) - ctx.features["atr14"].astype(np.float64))) if (
        atr_sig_14.size > 0 and np.any(np.isfinite(atr_sig_14) & np.isfinite(ctx.features["atr14"]))
    ) else 0.0
    if not sig_atr_ok and diff_sig > 1e-5:
        raise RuntimeError(f"Signal ATR14 parity failure on {ctx.year}/{ctx.tf}: max_diff={diff_sig}")

    # 2) Exit ATR14 parity against wide_run._calc_atr14_causal_numba / ctx.atr
    exit_atr_14 = _calc_exit_atr_causal_numba(h_f, l_f, c_f, 14)[:, ctx.trade_start:, :]
    exit_atr_ok = bool(np.array_equal(exit_atr_14, ctx.atr, equal_nan=True))
    diff_exit = np.nanmax(np.abs(exit_atr_14.astype(np.float64) - ctx.atr.astype(np.float64))) if (
        exit_atr_14.size > 0 and np.any(np.isfinite(exit_atr_14) & np.isfinite(ctx.atr))
    ) else 0.0
    if not exit_atr_ok and diff_exit > 1e-5:
        raise RuntimeError(f"Exit ATR14 parity failure on {ctx.year}/{ctx.tf}: max_diff={diff_exit}")

    # 3) Generalized 2L2R swing parity against ALL 13 keys in ctx.features
    sw_22 = _compute_swings_causal_dict(h_f, l_f, c_f, v_f, ctx.features["atr14"], 2, 2)
    mismatched_keys: List[str] = []
    for key, arr in sw_22.items():
        base_arr = ctx.features[key]
        if arr.dtype == np.float32:
            ok = bool(np.array_equal(arr, base_arr, equal_nan=True))
        else:
            ok = bool(np.array_equal(arr, base_arr))
        if not ok:
            mismatched_keys.append(key)
    del atr_sig_14, exit_atr_14, sw_22
    if mismatched_keys:
        raise RuntimeError(f"Swing 2L2R parity failure on {ctx.year}/{ctx.tf}: mismatched={mismatched_keys}")

    return {
        "year": int(ctx.year),
        "tf": str(ctx.tf),
        "sig_atr14_exact": int(sig_atr_ok),
        "sig_atr14_max_diff": float(diff_sig),
        "exit_atr14_exact": int(exit_atr_ok),
        "exit_atr14_max_diff": float(diff_exit),
        "swings_2l2r_all_13_exact": 1,
        "status": "ok",
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _build_override_features(
    ctx: Any,
    signals_mod: Any,
    left_l: int,
    right_r: int,
    sig_atr_period: int,
) -> Dict[str, Any]:
    """Return feature dict with exact contract overrides for (left_l, right_r, sig_atr_period).

    Neutral ``(2, 2, 14)`` returns ``ctx.features`` directly (zero copy).
    Non-neutral overrides share immutable OHLCV/FVG/session/bias arrays and
    recompute ATR + swings (including benchmark ``bench_*`` keys) consistently.
    """
    if left_l == 2 and right_r == 2 and sig_atr_period == 14:
        return ctx.features

    f_out = dict(ctx.features)
    h_f = ctx.features["h"]
    l_f = ctx.features["l"]
    c_f = ctx.features["c"]
    v_f = ctx.features["valid"]

    if sig_atr_period != 14:
        atr_sig = signals_mod._compute_atr14_2d(h_f, l_f, c_f, v_f, period=int(sig_atr_period))
        b_atr_sig = signals_mod._compute_atr14_1d(
            ctx.features["bench_h"], ctx.features["bench_l"],
            ctx.features["bench_c"], ctx.features["bench_valid"],
            period=int(sig_atr_period),
        )
        f_out["atr14"] = atr_sig
        f_out["bench_atr14"] = b_atr_sig
    else:
        atr_sig = ctx.features["atr14"]
        b_atr_sig = ctx.features["bench_atr14"]

    if left_l == 2 and right_r == 2:
        # Reuse original swing detector so eqh/eql stay exact with overridden atr14.
        sw = signals_mod._compute_swings_and_structure(h_f, l_f, c_f, v_f, atr_sig)
        b_sw = signals_mod._compute_swings_and_structure(
            ctx.features["bench_h"][:, None],
            ctx.features["bench_l"][:, None],
            ctx.features["bench_c"][:, None],
            ctx.features["bench_valid"][:, None],
            b_atr_sig[:, None],
        )
    else:
        sw = _compute_swings_causal_dict(h_f, l_f, c_f, v_f, atr_sig, left_l, right_r)
        b_sw = _compute_swings_causal_dict(
            ctx.features["bench_h"][:, None],
            ctx.features["bench_l"][:, None],
            ctx.features["bench_c"][:, None],
            ctx.features["bench_valid"][:, None],
            b_atr_sig[:, None],
            left_l,
            right_r,
        )

    f_out.update(sw)
    f_out["bench_last_sw_h"] = b_sw["last_sw_h"][:, 0]
    f_out["bench_prev_sw_h"] = b_sw["prev_sw_h"][:, 0]
    f_out["bench_last_sw_l"] = b_sw["last_sw_l"][:, 0]
    f_out["bench_prev_sw_l"] = b_sw["prev_sw_l"][:, 0]
    f_out["bench_sw_h_conf"] = b_sw["sw_h_conf"][:, 0]
    f_out["bench_sw_l_conf"] = b_sw["sw_l_conf"][:, 0]
    return f_out


def _build_prepared_signal_from_features(
    wide_run: Any,
    ctx: Any,
    signals_mod: Any,
    slug: str,
    feat_override: Dict[str, Any],
    profile: int = 0,
) -> Any:
    """Pack signals from ``feat_override`` reusing wide_run's exact packing & fingerprint."""
    if feat_override is ctx.features:
        return ctx.build_signal(signals_mod, slug, int(profile))

    res = signals_mod.strategy_signal(slug, feat_override, int(profile))
    if res is None:
        raise ValueError(f"strategy_signal returned None for {slug} profile={profile}")
    side_raw, entry_raw, stop_raw, entry_policy_raw = res
    entry_policy = int(entry_policy_raw)
    if entry_policy not in (0, 3):
        raise ValueError(f"Unsupported entry_policy={entry_policy} for {slug}")

    side_arr = np.asarray(side_raw, dtype=np.int8)
    entry_arr = np.asarray(entry_raw, dtype=np.float32)
    stop_arr = np.asarray(stop_raw, dtype=np.float32)
    if side_arr.shape[0] == ctx.t_full:
        side_s = np.ascontiguousarray(side_arr[ctx.trade_start:], dtype=np.int8)
        entry_s = np.ascontiguousarray(entry_arr[ctx.trade_start:], dtype=np.float32)
        stop_s = np.ascontiguousarray(stop_arr[ctx.trade_start:], dtype=np.float32)
    elif side_arr.shape[0] == ctx.t_trade:
        side_s = np.ascontiguousarray(side_arr, dtype=np.int8)
        entry_s = np.ascontiguousarray(entry_arr, dtype=np.float32)
        stop_s = np.ascontiguousarray(stop_arr, dtype=np.float32)
    else:
        raise ValueError(f"Signal length mismatch for {slug}: {side_arr.shape[0]}")

    ob, ob_high, ob_low, trend, elig, lcnt, scnt, inv_g, act_st = wide_run._pack_custom_signals_numba(
        ctx.o, ctx.h, ctx.l, ctx.c, ctx.age, side_s, entry_s, stop_s, wide_run.AGE_GATE_SESSIONS
    )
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
    fp = h_fp.hexdigest()[:20]

    return wide_run.PreparedSignal(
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
    )


def _register_cap_turnover_cohorts(
    wide_run: Any,
    ctx: Any,
    cap_available: bool,
    min_cohort_stocks: int,
) -> List[str]:
    """Attach overlapping AMFI cap x prior-turnover CohortSpecs preserving turnover sort."""
    created: List[str] = []
    if not cap_available:
        return created
    ord_order = ctx.cohorts["all_ordinary_equity"].indices.tolist()
    for cap_cat, liq_cat in CAP_TURNOVER_STRATA:
        if cap_cat not in ctx.cohorts or liq_cat not in ctx.cohorts:
            continue
        name = f"x_{cap_cat}__{liq_cat}"
        if name in ctx.cohorts:
            created.append(name)
            continue
        cap_set = set(ctx.cohorts[cap_cat].indices.tolist())
        liq_set = set(ctx.cohorts[liq_cat].indices.tolist())
        inter = np.asarray([j for j in ord_order if (j in cap_set and j in liq_set)], dtype=np.int32)
        chash = wide_run._sha256_text(",".join(str(x) for x in inter.tolist()))[:12]
        lim = (
            f"overlapping year-start AMFI cap ({cap_cat}) x prior-year median daily turnover ({liq_cat}); "
            "prior-year turnover sort order preserved"
        )
        if ctx.lots_source != "panel_lots":
            lim += "; lot_size defaulted to 1 (NORMAL ordinary equity rule)"
        if inter.shape[0] < min_cohort_stocks:
            lim += f"; <{min_cohort_stocks} stocks"
        ctx.cohorts[name] = wide_run.CohortSpec(
            name,
            "cap_x_turnover",
            f"Overlap: {cap_cat} x {liq_cat}",
            False,
            inter,
            chash,
            lim,
        )
        created.append(name)
    return created


# ---------------------------------------------------------------------------
# SQLite WAL Store (separate interactions DB)
# ---------------------------------------------------------------------------

class InteractionDB:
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
            CREATE TABLE IF NOT EXISTS family_audit (
                slug TEXT PRIMARY KEY,
                name TEXT,
                status TEXT,
                tier INTEGER,
                entry_policy INTEGER,
                is_control INTEGER,
                uses_stock_swings INTEGER,
                uses_bench_swings INTEGER,
                styles_json TEXT,
                limitations TEXT
            );
            CREATE TABLE IF NOT EXISTS parity_checks (
                year INTEGER,
                tf TEXT,
                sig_atr14_exact INTEGER,
                sig_atr14_max_diff REAL,
                exit_atr14_exact INTEGER,
                exit_atr14_max_diff REAL,
                swings_2l2r_all_13_exact INTEGER,
                status TEXT,
                checked_utc TEXT,
                PRIMARY KEY (year, tf)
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
                block TEXT,
                wave TEXT,
                tier INTEGER,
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
                swing_left INTEGER,
                swing_right INTEGER,
                swing_label TEXT,
                signal_atr_period INTEGER,
                exit_atr_period INTEGER,
                atr_scope TEXT,
                atr_template TEXT,
                be_arm TEXT,
                be_mode INTEGER,
                be_speed INTEGER,
                be_volume REAL,
                be_offset REAL,
                be_candle INTEGER,
                stop_profile TEXT,
                gate_label TEXT,
                max_cost_r REAL,
                adverse_market_sessions INTEGER,
                held_sig TEXT,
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
            CREATE INDEX IF NOT EXISTS idx_ie_block ON evaluations(block, status);
            CREATE INDEX IF NOT EXISTS idx_ie_fold_cost ON evaluations(fold_role, year, tf, cost_bps, status);
            CREATE INDEX IF NOT EXISTS idx_ie_cfg ON evaluations(config_id, year, cost_bps);
            CREATE INDEX IF NOT EXISTS idx_ie_strat ON evaluations(strategy, sleeve, tf, side_mode, category);
            CREATE TABLE IF NOT EXISTS freezes (
                freeze_id TEXT PRIMARY KEY,
                sha256 TEXT,
                path TEXT,
                created_utc TEXT,
                selection_years_json TEXT,
                n_entries INTEGER,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS freeze_entries (
                freeze_id TEXT,
                config_id TEXT,
                entry_role TEXT,
                block TEXT,
                strategy TEXT,
                profile INTEGER,
                sleeve TEXT,
                tf TEXT,
                side_mode INTEGER,
                category TEXT,
                swing_left INTEGER,
                swing_right INTEGER,
                signal_atr_period INTEGER,
                exit_atr_period INTEGER,
                atr_template TEXT,
                be_arm TEXT,
                stop_profile TEXT,
                gate_label TEXT,
                max_cost_r REAL,
                adverse_market_sessions INTEGER,
                participation REAL,
                entry_policy INTEGER,
                selection_score REAL,
                sel_2023_ret REAL,
                sel_2024_ret REAL,
                sel_mean_sharpe REAL,
                sel_total_trades INTEGER,
                sel_max_dd REAL,
                params_json TEXT,
                PRIMARY KEY (freeze_id, entry_role, block, config_id, category)
            );
            CREATE TABLE IF NOT EXISTS matched_effects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                estimator_family TEXT,
                support_mode TEXT,
                sample_split TEXT,
                cost_bps REAL,
                treatment_level TEXT,
                reference_level TEXT,
                n_expected_strata INTEGER,
                n_complete_strata INTEGER,
                n_incomplete_strata INTEGER,
                n_active_trade_strata INTEGER,
                n_zero_trade_strata INTEGER,
                n_non_binding_strata INTEGER,
                n_invariant_fp_strata INTEGER,
                n_families_total INTEGER,
                n_families_pos_ret INTEGER,
                mean_delta_ret_pct REAL,
                median_delta_ret_pct REAL,
                iqr_delta_ret_pct REAL,
                mean_delta_sharpe REAL,
                median_delta_sharpe REAL,
                mean_delta_max_dd_pct REAL,
                mean_delta_trades REAL,
                mean_delta_fees_inr REAL,
                win_share_ret_pct REAL,
                fold_2023_mean_delta_ret REAL,
                fold_2024_mean_delta_ret REAL,
                val_2025_mean_delta_ret REAL,
                lat_2026_mean_delta_ret REAL
            );
            CREATE TABLE IF NOT EXISTS matched_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                interaction_name TEXT,
                sample_split TEXT,
                cost_bps REAL,
                corner_a TEXT,
                corner_b TEXT,
                ref_a TEXT,
                ref_b TEXT,
                n_complete_quads INTEGER,
                n_incomplete_quads INTEGER,
                n_non_zero_quads INTEGER,
                mean_did_ret_pct REAL,
                median_did_ret_pct REAL,
                iqr_did_ret_pct REAL,
                mean_did_sharpe REAL,
                mean_did_max_dd_pct REAL,
                mean_did_trades REAL,
                pos_quad_share_pct REAL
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

    def upsert_family_audit(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "slug", "name", "status", "tier", "entry_policy", "is_control",
            "uses_stock_swings", "uses_bench_swings", "styles_json", "limitations",
        )
        self.conn.executemany(
            f"INSERT INTO family_audit({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) "
            "ON CONFLICT(slug) DO UPDATE SET name=excluded.name, status=excluded.status, tier=excluded.tier, "
            "entry_policy=excluded.entry_policy, is_control=excluded.is_control, "
            "uses_stock_swings=excluded.uses_stock_swings, uses_bench_swings=excluded.uses_bench_swings, "
            "styles_json=excluded.styles_json, limitations=excluded.limitations",
            [[r[c] for c in cols] for r in rows],
        )
        self.conn.commit()

    def upsert_parity(self, row: Mapping[str, Any]) -> None:
        cols = (
            "year", "tf", "sig_atr14_exact", "sig_atr14_max_diff",
            "exit_atr14_exact", "exit_atr14_max_diff", "swings_2l2r_all_13_exact",
            "status", "checked_utc",
        )
        self.conn.execute(
            f"INSERT INTO parity_checks({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) "
            "ON CONFLICT(year, tf) DO UPDATE SET sig_atr14_exact=excluded.sig_atr14_exact, "
            "sig_atr14_max_diff=excluded.sig_atr14_max_diff, exit_atr14_exact=excluded.exit_atr14_exact, "
            "exit_atr14_max_diff=excluded.exit_atr14_max_diff, swings_2l2r_all_13_exact=excluded.swings_2l2r_all_13_exact, "
            "status=excluded.status, checked_utc=excluded.checked_utc",
            [row[c] for c in cols],
        )
        self.conn.commit()

    def upsert_panel_stats(self, row: Mapping[str, Any]) -> None:
        cols = list(row.keys())
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c not in ("year", "tf"))
        self.conn.execute(
            f"INSERT INTO panel_stats({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) "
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
            "ON CONFLICT(year, tf, category) DO UPDATE SET cohort_group=excluded.cohort_group, "
            "cohort_label=excluded.cohort_label, descriptive_only=excluded.descriptive_only, "
            "stock_count=excluded.stock_count, cohort_hash=excluded.cohort_hash, limitation=excluded.limitation",
            [[r[c] for c in cols] for r in rows],
        )
        self.conn.commit()

    def load_done_ids(self, retry_errors: bool = False) -> set:
        sql = "SELECT sim_id FROM evaluations WHERE status != 'error'" if retry_errors else "SELECT sim_id FROM evaluations"
        return {r[0] for r in self.conn.execute(sql).fetchall()}

    def insert_evaluations(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        cols = (
            "sim_id", "config_id", "block", "wave", "tier", "strategy", "family_status",
            "profile", "year", "fold_role", "tf", "sleeve", "side_mode", "side_label",
            "category", "cohort_group", "descriptive_only", "cost_bps", "participation",
            "entry_policy", "swing_left", "swing_right", "swing_label",
            "signal_atr_period", "exit_atr_period", "atr_scope", "atr_template",
            "be_arm", "be_mode", "be_speed", "be_volume", "be_offset", "be_candle",
            "stop_profile", "gate_label", "max_cost_r", "adverse_market_sessions",
            "held_sig", "status", "stock_count", "eligible_stock_bars",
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
        sql = f"INSERT OR REPLACE INTO evaluations({','.join(cols)}) VALUES({','.join('?' for _ in cols)})"
        self.conn.executemany(sql, [[r.get(c) for c in cols] for r in rows])
        self.conn.commit()

    def replace_matched_tables(
        self,
        eff_rows: Sequence[Mapping[str, Any]],
        int_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        self.conn.execute("DELETE FROM matched_effects")
        self.conn.execute("DELETE FROM matched_interactions")
        if eff_rows:
            cols = (
                "estimator_family", "support_mode", "sample_split", "cost_bps",
                "treatment_level", "reference_level", "n_expected_strata",
                "n_complete_strata", "n_incomplete_strata", "n_active_trade_strata",
                "n_zero_trade_strata", "n_non_binding_strata", "n_invariant_fp_strata",
                "n_families_total", "n_families_pos_ret", "mean_delta_ret_pct",
                "median_delta_ret_pct", "iqr_delta_ret_pct", "mean_delta_sharpe",
                "median_delta_sharpe", "mean_delta_max_dd_pct", "mean_delta_trades",
                "mean_delta_fees_inr", "win_share_ret_pct", "fold_2023_mean_delta_ret",
                "fold_2024_mean_delta_ret", "val_2025_mean_delta_ret", "lat_2026_mean_delta_ret",
            )
            self.conn.executemany(
                f"INSERT INTO matched_effects({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
                [[r.get(c) for c in cols] for r in eff_rows],
            )
        if int_rows:
            cols = (
                "interaction_name", "sample_split", "cost_bps", "corner_a", "corner_b",
                "ref_a", "ref_b", "n_complete_quads", "n_incomplete_quads", "n_non_zero_quads",
                "mean_did_ret_pct", "median_did_ret_pct", "iqr_did_ret_pct",
                "mean_did_sharpe", "mean_did_max_dd_pct", "mean_did_trades", "pos_quad_share_pct",
            )
            self.conn.executemany(
                f"INSERT INTO matched_interactions({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
                [[r.get(c) for c in cols] for r in int_rows],
            )
        self.conn.commit()

    def status_summary(self) -> Dict[str, Any]:
        by_status = {str(r[0]): int(r[1]) for r in self.conn.execute(
            "SELECT status, COUNT(*) FROM evaluations GROUP BY status"
        ).fetchall()}
        by_block = {str(r[0]): int(r[1]) for r in self.conn.execute(
            "SELECT block, COUNT(*) FROM evaluations GROUP BY block"
        ).fetchall()}
        by_tf = {str(r[0]): int(r[1]) for r in self.conn.execute(
            "SELECT tf, COUNT(*) FROM evaluations WHERE status='ok' GROUP BY tf"
        ).fetchall()}
        unique_cfg = int(self.conn.execute(
            "SELECT COUNT(DISTINCT config_id) FROM evaluations WHERE status='ok'"
        ).fetchone()[0])
        fams_ok = int(self.conn.execute(
            "SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE status='ok'"
        ).fetchone()[0])
        fams_swing = int(self.conn.execute(
            "SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE status='ok' AND (swing_left!=2 OR swing_right!=2)"
        ).fetchone()[0])
        freezes = [
            {"freeze_id": r[0], "sha256": r[1], "n_entries": int(r[2])}
            for r in self.conn.execute("SELECT freeze_id, sha256, n_entries FROM freezes ORDER BY created_utc").fetchall()
        ]
        recent_errors = [
            {"strategy": r[0], "year": r[1], "tf": r[2], "block": r[3], "error": r[4]}
            for r in self.conn.execute(
                "SELECT strategy, year, tf, block, error_msg FROM evaluations "
                "WHERE status='error' ORDER BY created_utc DESC LIMIT 10"
            ).fetchall()
        ]
        parity_cnt = int(self.conn.execute("SELECT COUNT(*) FROM parity_checks WHERE status='ok'").fetchone()[0])
        years_loaded = [int(r[0]) for r in self.conn.execute("SELECT DISTINCT year FROM panel_stats ORDER BY year").fetchall()]
        tfs_loaded = [str(r[0]) for r in self.conn.execute("SELECT DISTINCT tf FROM panel_stats ORDER BY tf").fetchall()]
        return {
            "total_rows": sum(by_status.values()),
            "by_status": by_status,
            "by_block": by_block,
            "by_tf_ok": by_tf,
            "ok_count": by_status.get("ok", 0),
            "error_count": by_status.get("error", 0),
            "unique_configs_ok": unique_cfg,
            "families_ok": fams_ok,
            "families_swing_varied": fams_swing,
            "parity_checks_ok": parity_cnt,
            "freezes": freezes,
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
# Fingerprinting, task descriptors & simulation execution
# ---------------------------------------------------------------------------

def _make_config_id_int(
    wide_run: Any,
    strategy: str,
    profile: int,
    sleeve: str,
    tf: str,
    side_mode: int,
    participation: float,
    swing_left: int,
    swing_right: int,
    signal_atr_period: int,
    exit_atr_period: int,
    max_cost_r: float,
    adverse_market_sessions: int,
    params_no_univ: Mapping[str, Any],
) -> str:
    # Always store canonical atr_idx=0 in fingerprint so stack ordering never alters hash.
    p_norm = wide_run._normalize_param_dict(params_no_univ)
    p_norm["atr_idx"] = 0
    key = {
        "study": "interactions_v1",
        "strategy": strategy,
        "profile": int(profile),
        "sleeve": sleeve,
        "tf": tf,
        "side_mode": int(side_mode),
        "participation": round(float(participation), 8),
        "swing_left": int(swing_left),
        "swing_right": int(swing_right),
        "signal_atr_period": int(signal_atr_period),
        "exit_atr_period": int(exit_atr_period),
        "max_cost_r": round(float(max_cost_r), 6),
        "adverse_market_sessions": int(adverse_market_sessions),
        "params": p_norm,
        "age_gate": wide_run.AGE_GATE_SESSIONS,
        "fee_scale": 1.0,
    }
    return wide_run._sha256_text(wide_run._canonical_json(key))[:24]


def _make_sim_id_int(
    wide_run: Any,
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
    swing_left: int,
    swing_right: int,
    signal_atr_period: int,
    exit_atr_period: int,
    max_cost_r: float,
    adverse_market_sessions: int,
    params_no_univ: Mapping[str, Any],
) -> str:
    p_norm = wide_run._normalize_param_dict(params_no_univ)
    p_norm["atr_idx"] = 0
    key = {
        "study": "interactions_v1",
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
        "swing_left": int(swing_left),
        "swing_right": int(swing_right),
        "signal_atr_period": int(signal_atr_period),
        "exit_atr_period": int(exit_atr_period),
        "max_cost_r": round(float(max_cost_r), 6),
        "adverse_market_sessions": int(adverse_market_sessions),
        "params": p_norm,
        "age_gate": wide_run.AGE_GATE_SESSIONS,
        "fee_scale": 1.0,
    }
    return wide_run._sha256_text(wide_run._canonical_json(key))[:32]


def _effective_sleeves_for(
    wide_run: Any,
    family_info: Mapping[str, Any],
    tf: str,
    include_intraday_shorts: bool = False,
) -> List[Tuple[str, int, int]]:
    """Reuse wide_run sleeve validation; enforce long-only delivery/weekly."""
    raw = wide_run._supported_sleeve_modes(family_info, tf)
    out: List[Tuple[str, int, int]] = []
    for sleeve, intr, sm in raw:
        if intr == 0 and sm != 0:
            raise AssertionError("Delivery/weekly short sleeve strictly prohibited")
        if intr == 1 and sm != 0 and not include_intraday_shorts:
            continue
        out.append((sleeve, intr, sm))
    return out


def _base_eval_row(
    wide_run: Any,
    *,
    sim_id: str,
    config_id: str,
    block: str,
    wave: str,
    tier: int,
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
    swing_left: int,
    swing_right: int,
    signal_atr_period: int,
    exit_atr_period: int,
    atr_template: str,
    be_arm: str,
    stop_profile: str,
    gate_label: str,
    max_cost_r: float,
    adverse_market_sessions: int,
    held_sig: str,
    status: str,
    stock_count: int,
    params_no_univ: Mapping[str, Any],
    limitations: str,
    error_msg: str = "",
) -> Dict[str, Any]:
    p_norm = wide_run._normalize_param_dict(params_no_univ) if params_no_univ else {}
    if p_norm:
        p_norm["atr_idx"] = 0
    return {
        "sim_id": sim_id,
        "config_id": config_id,
        "block": block,
        "wave": wave,
        "tier": int(tier),
        "strategy": strategy,
        "family_status": family_status,
        "profile": int(profile),
        "year": int(year),
        "fold_role": wide_run.FOLD_ROLES.get(int(year), "selection" if int(year) < 2025 else "examined_latest"),
        "tf": tf,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "side_label": wide_run.SIDE_LABELS.get(int(side_mode), str(side_mode)),
        "category": category,
        "cohort_group": cohort_group,
        "descriptive_only": int(descriptive_only),
        "cost_bps": float(cost_bps),
        "participation": float(participation),
        "entry_policy": int(entry_policy),
        "swing_left": int(swing_left),
        "swing_right": int(swing_right),
        "swing_label": _swing_label(swing_left, swing_right),
        "signal_atr_period": int(signal_atr_period),
        "exit_atr_period": int(exit_atr_period),
        "atr_scope": _atr_scope_label(signal_atr_period, exit_atr_period),
        "atr_template": atr_template,
        "be_arm": be_arm,
        "be_mode": int(p_norm.get("be_mode", 0)) if p_norm else 0,
        "be_speed": int(p_norm.get("be_speed", 0)) if p_norm else 0,
        "be_volume": float(p_norm.get("be_volume", 0.0)) if p_norm else 0.0,
        "be_offset": float(p_norm.get("be_offset", 0.0)) if p_norm else 0.0,
        "be_candle": int(p_norm.get("be_candle", 0)) if p_norm else 0,
        "stop_profile": stop_profile,
        "gate_label": gate_label,
        "max_cost_r": float(max_cost_r),
        "adverse_market_sessions": int(adverse_market_sessions),
        "held_sig": held_sig,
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
        "params_json": wide_run._canonical_json(p_norm) if p_norm else "{}",
        "limitations": limitations,
        "error_msg": error_msg,
        "runtime_ms": 0.0,
        "created_utc": wide_run._iso_utc(wide_run._utc_now()),
    }


def _warmup_interactions_engine(wide_run: Any, engine_mod: Any) -> None:
    """Compile all Numba simulate branches once on the main thread."""
    o = np.full((4, 2), 100.0, dtype=np.float32)
    h = np.full((4, 2), 103.0, dtype=np.float32)
    l = np.full((4, 2), 98.0, dtype=np.float32)
    c = np.full((4, 2), 102.0, dtype=np.float32)
    v = np.full((4, 2), 10000.0, dtype=np.float32)
    vavg = np.full((4, 2), 10000.0, dtype=np.float32)
    atr = np.full((2, 4, 2), 1.0, dtype=np.float32)
    trend = np.ones((1, 4, 2), dtype=np.int8)
    ob = np.zeros((4, 2), dtype=np.int8)
    ob[0, 0] = 1
    ob_h = np.full((4, 2), np.nan, dtype=np.float32)
    ob_l = np.full((4, 2), np.nan, dtype=np.float32)
    ob_h[0, 0] = 100.0
    ob_l[0, 0] = 98.5
    z = np.zeros((4, 2), dtype=np.int8)
    rm = np.full((4, 2), np.nan, dtype=np.float32)
    mkt = np.full((4, 3), 1.0, dtype=np.float64)
    dates = np.array([20240102, 20240103, 20240104, 20240105], dtype=np.int64)
    minutes = np.array([555, 555, 555, 555], dtype=np.int64)
    lots = np.ones(2, dtype=np.int64)

    p = wide_run._core_params_for("delivery", "1d", 0, 0)
    p.update({
        "atr_idx": 1, "atr_buffer": 0.25, "tp1": 1.5, "tp2": 3.0, "partial": 0.5,
        "be_mode": 2, "be_speed": 2, "be_volume": 1.2, "be_offset": 0.2, "be_candle": 1,
        "trail_mode": 1, "trail_atr": 0.5,
    })
    pv = wide_run._pack_param_vec(p, 2)
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        pv, 0, 10.0, 1.0, None, 0, 3, 0.35, 0.01, None,
    )
    engine_mod.simulate(
        o, h, l, c, v, vavg, atr, trend, ob, ob_h, ob_l, z, z, rm, rm, mkt, dates, minutes,
        pv, 1, 10.0, 1.0, None, 3, 0, 0.25, 0.01, lots,
    )
    # Compile generalized causal helpers on tiny synthetic input
    vf = np.ones((8, 2), dtype=np.bool_)
    hf = np.full((8, 2), 102.0, dtype=np.float32)
    lf = np.full((8, 2), 98.0, dtype=np.float32)
    cf = np.full((8, 2), 100.0, dtype=np.float32)
    af = _calc_exit_atr_causal_numba(hf, lf, cf, 14)
    _ = _compute_swings_causal_numba(hf, lf, cf, vf, af[0], 2, 2)


def _compute_fee_reference(engine_mod: Any) -> Dict[str, float]:
    """Reuse engine_mod.calc_exec_fee to document exact NSE fee regime baselines."""
    notional = 100_000.0
    out: Dict[str, float] = {}
    for lbl, dt in (("pre_20260301", 20240601), ("post_20260301", int(engine_mod.NSE_FEE_SWITCH_DATE))):
        del_buy = float(engine_mod.calc_exec_fee(notional, True, 0, dt, False))
        del_sell = float(engine_mod.calc_exec_fee(notional, False, 0, dt, True))
        int_buy = float(engine_mod.calc_exec_fee(notional, True, 1, dt, False))
        int_sell = float(engine_mod.calc_exec_fee(notional, False, 1, dt, False))
        out[f"delivery_rt_bps_100k_{lbl}"] = round(((del_buy + del_sell) / notional) * 10000.0, 2)
        out[f"intraday_rt_bps_100k_{lbl}"] = round(((int_buy + int_sell) / notional) * 10000.0, 2)
    return out


class ExitATRStore:
    """Lazy per-(year, tf) cache for generalized Wilder exit-ATR arrays."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._full_trade_slice: Dict[int, np.ndarray] = {}

    def get_full_slice(self, period: int) -> np.ndarray:
        p = int(period)
        if p in self._full_trade_slice:
            return self._full_trade_slice[p]
        if p == 14:
            arr = self.ctx.atr
        else:
            h_f = np.ascontiguousarray(self.ctx.features["h"], dtype=np.float32)
            l_f = np.ascontiguousarray(self.ctx.features["l"], dtype=np.float32)
            c_f = np.ascontiguousarray(self.ctx.features["c"], dtype=np.float32)
            full = _calc_exit_atr_causal_numba(h_f, l_f, c_f, p)
            arr = np.ascontiguousarray(full[:, self.ctx.trade_start:, :], dtype=np.float32)
            del full
        self._full_trade_slice[p] = arr
        return arr

    def build_cohort_stack(
        self,
        category: str,
        idx: np.ndarray,
        periods_needed: Sequence[int],
        cohort_base: Mapping[str, Any],
    ) -> Tuple[np.ndarray, Dict[int, int]]:
        uniq_p = sorted({int(x) for x in periods_needed})
        idx_map = {p: k for k, p in enumerate(uniq_p)}
        if len(uniq_p) == 1 and uniq_p[0] == 14:
            return cohort_base["atr"], idx_map
        is_full_ord = (category == "all_ordinary_equity" and idx.shape[0] == self.ctx.n_sym)
        stack = np.empty((len(uniq_p), self.ctx.t_trade, int(idx.shape[0])), dtype=np.float32)
        for k, p in enumerate(uniq_p):
            if p == 14:
                stack[k] = cohort_base["atr"][0]
            else:
                src = self.get_full_slice(p)
                if is_full_ord:
                    stack[k] = src[0]
                else:
                    stack[k] = np.take(src[0], idx, axis=1)
        return stack, idx_map

    def clear(self) -> None:
        self._full_trade_slice.clear()


def _run_sim_task(
    wide_run: Any,
    engine_mod: Any,
    ctx: Any,
    cohort_base: Mapping[str, Any],
    exit_atr_stack: np.ndarray,
    exit_atr_map: Mapping[int, int],
    sig_slice: Mapping[str, Any],
    task: Mapping[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    row = dict(task["row_template"])
    try:
        n_sub = int(task["stock_count"])
        intraday_flag = 1 if task["sleeve"] == "intraday" else 0
        if intraday_flag == 0 and int(task["side_mode"]) != 0:
            raise AssertionError("Delivery/weekly short sleeve strictly prohibited")
        p_exec = dict(task["params"])
        p_exec["atr_idx"] = int(exit_atr_map[int(task["exit_atr_period"])])
        p_vec = wide_run._pack_param_vec(p_exec, n_sub)
        metrics, equity_daily = engine_mod.simulate(
            cohort_base["o"],
            cohort_base["h"],
            cohort_base["l"],
            cohort_base["c"],
            cohort_base["v"],
            cohort_base["vavg"],
            exit_atr_stack,
            sig_slice["trend"],
            sig_slice["ob"],
            sig_slice["ob_high"],
            sig_slice["ob_low"],
            cohort_base["zeros_i8"],
            cohort_base["zeros_i8"],
            cohort_base["nans_f32"],
            cohort_base["nans_f32"],
            ctx.market,
            ctx.dates,
            ctx.minutes,
            p_vec,
            intraday_flag,
            float(task["cost_bps"]),
            1.0,
            None,
            int(task["entry_policy"]),
            int(task["adverse_market_sessions"]),
            float(task["max_cost_r"]),
            float(task["participation"]),
            cohort_base["lots"],
        )
        extra = wide_run._derive_extra_metrics(metrics, equity_daily, ctx.daily_regime, ctx.tf, ctx.bench_ret_pct)
        row.update(extra)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error_msg"] = f"{type(exc).__name__}: {exc}"
    row["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    row["created_utc"] = wide_run._iso_utc(wide_run._utc_now())
    return row


def _queue_task_if_pending(
    wide_run: Any,
    tasks_by_cat: Dict[str, List[Dict[str, Any]]],
    done_ids: set,
    queued_ids: set,
    stats_counter: Dict[str, int],
    *,
    block: str,
    wave: str,
    tier: int,
    strategy: str,
    family_status: str,
    profile: int,
    ctx: Any,
    sleeve: str,
    side_mode: int,
    sp: Any,
    cost_bps: float,
    participation: float,
    entry_policy: int,
    swing_left: int,
    swing_right: int,
    signal_atr_period: int,
    exit_atr_period: int,
    atr_template: str,
    be_arm: str,
    stop_profile: str,
    gate_label: str,
    max_cost_r: float,
    adverse_market_sessions: int,
    held_sig: str,
    params_no_univ: Mapping[str, Any],
    extra_limitation: str = "",
) -> bool:
    if sleeve != "intraday" and int(side_mode) != 0:
        raise AssertionError("Delivery/weekly short sleeve strictly prohibited")
    p_adj = dict(params_no_univ)
    p_adj["atr_idx"] = 0
    if int(entry_policy) == 3:
        p_adj["entry_expiry"] = 1
    adv_eff = 0 if sleeve == "intraday" else int(adverse_market_sessions)

    sid = _make_sim_id_int(
        wide_run, strategy, profile, ctx.year, ctx.tf, sleeve, side_mode,
        sp.category, sp.cohort_hash, cost_bps, participation, ctx.lots_source,
        swing_left, swing_right, signal_atr_period, exit_atr_period,
        max_cost_r, adv_eff, p_adj,
    )
    if sid in done_ids or sid in queued_ids:
        stats_counter["skipped"] += 1
        return False
    queued_ids.add(sid)

    cfg_id = _make_config_id_int(
        wide_run, strategy, profile, sleeve, ctx.tf, side_mode, participation,
        swing_left, swing_right, signal_atr_period, exit_atr_period,
        max_cost_r, adv_eff, p_adj,
    )
    lim = sp.limitation
    if sleeve == "intraday" and side_mode in (1, 2):
        s_lim = "cash-intraday short theoretical; full collateral; cover 15:15 IST; no leverage"
        lim = f"{lim}; {s_lim}" if lim else s_lim
    if extra_limitation:
        lim = f"{lim}; {extra_limitation}" if lim else extra_limitation

    rt = _base_eval_row(
        wide_run,
        sim_id=sid, config_id=cfg_id, block=block, wave=wave, tier=tier,
        strategy=strategy, family_status=family_status, profile=profile,
        year=ctx.year, tf=ctx.tf, sleeve=sleeve, side_mode=side_mode,
        category=sp.category, cohort_group=sp.group,
        descriptive_only=int(sp.descriptive_only), cost_bps=cost_bps,
        participation=participation, entry_policy=entry_policy,
        swing_left=swing_left, swing_right=swing_right,
        signal_atr_period=signal_atr_period, exit_atr_period=exit_atr_period,
        atr_template=atr_template, be_arm=be_arm, stop_profile=stop_profile,
        gate_label=gate_label, max_cost_r=max_cost_r,
        adverse_market_sessions=adv_eff, held_sig=held_sig,
        status="pending", stock_count=sp.stock_count,
        params_no_univ=p_adj, limitations=lim,
    )
    tasks_by_cat.setdefault(sp.category, []).append({
        "stock_count": sp.stock_count,
        "sleeve": sleeve,
        "side_mode": int(side_mode),
        "cost_bps": float(cost_bps),
        "participation": float(participation),
        "entry_policy": int(entry_policy),
        "exit_atr_period": int(exit_atr_period),
        "max_cost_r": float(max_cost_r),
        "adverse_market_sessions": adv_eff,
        "params": p_adj,
        "row_template": rt,
    })
    return True


def _execute_signal_tasks(
    wide_run: Any,
    executor: ThreadPoolExecutor,
    engine_mod: Any,
    ctx: Any,
    exit_atr_store: ExitATRStore,
    psig: Any,
    tasks_by_cat: Mapping[str, List[Dict[str, Any]]],
    db: InteractionDB,
    done_ids: set,
    max_mem_mb: float,
    stats_counter: Dict[str, int],
    checkpoint_cb: Any,
    deadline_utc: datetime,
    reserve_sec: float,
    ignore_deadline: bool = False,
) -> bool:
    """Execute simulation tasks for one PreparedSignal grouped by category."""
    for category, task_list in tasks_by_cat.items():
        if STOP_EVENT.is_set() or (not ignore_deadline and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
            return True
        if not task_list:
            continue

        sp = ctx.cohorts[category]
        idx = sp.indices
        cohort_base = ctx.get_cohort_base(category, max_mem_mb)
        periods_needed = [int(t["exit_atr_period"]) for t in task_list]
        exit_atr_stack, exit_atr_map = exit_atr_store.build_cohort_stack(category, idx, periods_needed, cohort_base)

        if category == "all_ordinary_equity" and idx.shape[0] == ctx.n_sym:
            sig_slice = {"ob": psig.ob, "ob_high": psig.ob_high, "ob_low": psig.ob_low, "trend": psig.trend}
            elig_b, lcnt, scnt, act_st = psig.eligible_bars, psig.long_cnt, psig.short_cnt, psig.active_stocks
        else:
            sig_slice = {
                "ob": np.ascontiguousarray(np.take(psig.ob, idx, axis=1), dtype=np.int8),
                "ob_high": np.ascontiguousarray(np.take(psig.ob_high, idx, axis=1), dtype=np.float32),
                "ob_low": np.ascontiguousarray(np.take(psig.ob_low, idx, axis=1), dtype=np.float32),
                "trend": np.ascontiguousarray(np.take(psig.trend, idx, axis=2), dtype=np.int8),
            }
            elig_b, lcnt, scnt, act_st = wide_run._signal_stats_for_indices_numba(
                psig.ob, ctx.age, ctx.o, ctx.h, ctx.l, ctx.c, idx, wide_run.AGE_GATE_SESSIONS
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

            sm = int(t["side_mode"])
            no_sig = (sm == 0 and lcnt == 0) or (sm == 1 and scnt == 0) or (sm == 2 and (lcnt + scnt) == 0)
            if no_sig:
                rt["status"] = "sparse_zero_signals"
                rt["limitations"] = (rt["limitations"] + "; " if rt["limitations"] else "") + "0 eligible signals for side_mode"
                rt.update(wide_run._zero_metrics_row(ctx.n_days_trade, ctx.bench_ret_pct))
                rt["created_utc"] = wide_run._iso_utc(wide_run._utc_now())
                zero_rows.append(rt)
            else:
                run_tasks.append(t)

        if zero_rows:
            db.insert_evaluations(zero_rows)
            for zr in zero_rows:
                done_ids.add(zr["sim_id"])
                stats_counter["done"] += 1

        if run_tasks:
            futs = [
                executor.submit(
                    _run_sim_task, wide_run, engine_mod, ctx,
                    cohort_base, exit_atr_stack, exit_atr_map, sig_slice, t,
                )
                for t in run_tasks
            ]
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
                    checkpoint_cb(f"{ctx.year}/{ctx.tf} {psig.strategy} {category}")
            if batch:
                db.insert_evaluations(batch)
                batch.clear()

        del sig_slice, exit_atr_stack
        checkpoint_cb(f"{ctx.year}/{ctx.tf} {psig.strategy} {category}")

    return False


# ---------------------------------------------------------------------------
# Hierarchical task builders (grouped by (left_l, right_r, sig_atr_period))
# ---------------------------------------------------------------------------

def _make_base_params(
    wide_run: Any,
    sleeve: str,
    tf: str,
    side_mode: int,
    entry_policy: int,
    atr_template: str,
) -> Dict[str, Any]:
    p = wide_run._core_params_for(sleeve, tf, side_mode, entry_policy)
    tmpl = ATR_TEMPLATES[atr_template]
    for k in ("atr_buffer", "trail_mode", "trail_atr", "tp1", "tp2", "partial", "be_mode"):
        p[k] = tmpl[k]
    p["atr_idx"] = 0
    return p


def _plan_wave_for_panel(
    wide_run: Any,
    ctx: Any,
    families: Mapping[str, Mapping[str, Any]],
    slugs: Sequence[str],
    wave: str,
    *,
    swing_specs: Sequence[Tuple[int, int]],
    sig_atrs: Sequence[int],
    exit_atrs: Sequence[int],
    include_i1_swing_atr: bool,
    include_i1c_corners: bool,
    include_i2_be: bool,
    be_arms: Sequence[Tuple[str, int, int, float, float, int]],
    include_i3_gates: bool,
    include_e5_split: bool,
    include_e6_cap_turn: bool,
    cap_turn_cats: Sequence[str],
    min_cohort_stocks: int,
    include_intraday_shorts: bool,
    only_shorts: bool,
    smoke: bool,
) -> Dict[Tuple[int, int, int], List[Tuple[str, str, Dict[str, Any]]]]:
    """Build deterministic task specs grouped by ``(left_l, right_r, sig_atr_period)``.

    Each list item is ``(slug, block_hint, spec_dict)`` where spec_dict describes
    a single simulation call parameters (materialized after ``entry_policy`` is known).
    """
    plan: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}

    def _add(lr_a: Tuple[int, int, int], spec: Dict[str, Any]) -> None:
        plan.setdefault(lr_a, []).append(spec)

    swing_set = set(swing_specs)
    sig_set = set(sig_atrs)
    exit_set = set(exit_atrs)
    cost_pair = wide_run.CORE_PAIRED_COSTS_BPS
    part_def = wide_run.DEFAULT_PARTICIPATION

    for slug in slugs:
        if slug not in families:
            continue
        info = families[slug]
        fst = str(info.get("status", "unknown")).lower()
        if fst not in ("direct", "proxy"):
            continue
        tier = FAMILY_TIER.get(slug, 3)
        sm_list = _effective_sleeves_for(wide_run, info, ctx.tf, include_intraday_shorts=(include_intraday_shorts or only_shorts))
        if only_shorts:
            sm_list = [x for x in sm_list if x[0] == "intraday" and x[2] == 2]
        if not sm_list:
            continue

        is_swing_fam = slug in SWING_DEPENDENT_FAMILIES
        is_bench_only = (slug in BENCH_SWING_FAMILIES) and (slug not in STOCK_SWING_FAMILIES)

        for sleeve, _intr, sm in sm_list:
            fast_spd = BE_SPEED_FAST_BY_SLEEVE_TF.get((sleeve, ctx.tf), 3)
            stop_map = STOP_PROFILES_BY_SLEEVE[sleeve]

            # ---------------------------------------------------------------
            # I1a: Swing flank / narrower causal window (baseline ATR=14, core fixed stop)
            # ---------------------------------------------------------------
            if include_i1_swing_atr:
                sw_list = list(swing_specs) if is_swing_fam else [SWING_NEUTRAL]
                for (ll, rr) in sw_list:
                    lim = "bench_swings_only" if is_bench_only else ""
                    for bps in cost_pair:
                        _add((ll, rr, ATR_NEUTRAL), {
                            "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                            "category": "all_ordinary_equity", "block": "I1a_swing", "wave": wave,
                            "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                            "be_arm": "be0_none", "stop_profile": "base", "gate_label": "reg_none",
                            "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                            "held_sig": f"swing|sig14|ext14|core|base|none|c0|p{part_def}",
                            "extra_lim": lim, "params_kind": "atr_tmpl",
                        })

                # I1b: Signal ATR vs Exit ATR separation (swing=2L2R)
                # Under core_no_atr_exit: pure signal_atr effect (exit_atr held at 14, inert).
                for sa in sig_atrs:
                    if sa == ATR_NEUTRAL:
                        continue
                    for bps in cost_pair:
                        _add((2, 2, sa), {
                            "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                            "category": "all_ordinary_equity", "block": "I1b_sig_atr_core", "wave": wave,
                            "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                            "be_arm": "be0_none", "stop_profile": "base", "gate_label": "reg_none",
                            "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                            "held_sig": f"sig_atr_core|2L2R|ext14|core|base|none|c0|p{part_def}",
                            "extra_lim": "", "params_kind": "atr_tmpl",
                        })

                # Full sig_atr x exit_atr factorial under ATR-enabled template (exit ATR LIVE!)
                for sa in sig_atrs:
                    for ea in exit_atrs:
                        for bps in cost_pair:
                            _add((2, 2, sa), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": "all_ordinary_equity", "block": "I1b_sig_x_exit_atr", "wave": wave,
                                "exit_atr": ea, "atr_template": "atr_buf_and_trail",
                                "be_arm": "be0_none", "stop_profile": "atr_tmpl", "gate_label": "reg_none",
                                "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"sig_x_exit_atr|2L2R|atr_buf_and_trail|none|c0|p{part_def}",
                                "extra_lim": "", "params_kind": "atr_tmpl",
                            })

            # I1c: Swing x Signal-ATR corners (3x3 complete with I1a+I1b)
            if include_i1c_corners and is_swing_fam:
                corners = [sp for sp in SWING_CORNER_SPECS if sp in swing_set]
                sa_corners = [7, 14, 21] if smoke else [a for a in (7, 14, 21) if a in sig_set]
                for (ll, rr) in corners:
                    for sa in sa_corners:
                        if (ll, rr) == (2, 2) or sa == 14:
                            continue  # already queued in I1a/I1b
                        for bps in cost_pair:
                            _add((ll, rr, sa), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": "all_ordinary_equity", "block": "I1c_swing_x_sig_atr", "wave": wave,
                                "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                                "be_arm": "be0_none", "stop_profile": "base", "gate_label": "reg_none",
                                "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"swing_x_sig_atr|ext14|core|base|none|c0|p{part_def}",
                                "extra_lim": "bench_swings_only" if is_bench_only else "",
                                "params_kind": "atr_tmpl",
                            })

            # ---------------------------------------------------------------
            # I2: be_mode / be_volume x be_speed (accel) x stop_profile
            # Strictly inside partial-exit template (tp1=1.5, tp2=3.0, partial=0.5)
            # ---------------------------------------------------------------
            if include_i2_be:
                sp_names = ("tight", "base", "wide_buf") if not smoke else ("tight", "base", "wide_buf")
                for sp_name in sp_names:
                    st_upd = stop_map[sp_name]
                    for arm_lbl, bm, sf, bv, bo, bc in be_arms:
                        spd_val = fast_spd if sf else 0
                        for bps in cost_pair:
                            _add((2, 2, ATR_NEUTRAL), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": "all_ordinary_equity", "block": "I2_be_vol_accel_stop", "wave": wave,
                                "exit_atr": ATR_NEUTRAL, "atr_template": "be_partial_15_30",
                                "be_arm": arm_lbl, "stop_profile": sp_name, "gate_label": "reg_none",
                                "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"be_vol_acc_stop|2L2R|14_14|p0.5_1.5_3.0|none|c0|p{part_def}",
                                "extra_lim": "", "params_kind": "be_grid",
                                "be_spec": (bm, spd_val, bv, bo, bc, st_upd),
                            })

            # ---------------------------------------------------------------
            # I3: Materially plausible cost/regime gates + 15/20 bps & participation
            # ---------------------------------------------------------------
            if include_i3_gates:
                mcr_cross = (0.0, 0.35) if not smoke else (0.0, 0.35)
                gate_list = ("reg_none", "reg_bull", "reg_dd10", "reg_br40", "reg_bull_dd10_br40") if not smoke else ("reg_none", "reg_bull", "reg_br40")
                for g_lbl in gate_list:
                    g_upd = GATE_DEFS[g_lbl]
                    for mcr in mcr_cross:
                        for bps in cost_pair:
                            _add((2, 2, ATR_NEUTRAL), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": "all_ordinary_equity", "block": "I3_cost_x_regime", "wave": wave,
                                "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                                "be_arm": "be0_none", "stop_profile": "base", "gate_label": g_lbl,
                                "max_cost_r": mcr, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"cost_x_regime|2L2R|14_14|core|base|adv0|p{part_def}",
                                "extra_lim": "mkt_trend_1_eq_2_long_only" if (sm == 0 and g_upd["mkt_trend"] == 1) else "",
                                "params_kind": "gate_grid", "gate_upd": g_upd,
                            })
                # Additional max_cost_r levels (0.25, 0.50) at reg_none
                for mcr in (0.25, 0.50):
                    for bps in cost_pair:
                        _add((2, 2, ATR_NEUTRAL), {
                            "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                            "category": "all_ordinary_equity", "block": "I3_cost_gate", "wave": wave,
                            "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                            "be_arm": "be0_none", "stop_profile": "base", "gate_label": "reg_none",
                            "max_cost_r": mcr, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                            "held_sig": f"cost_gate|2L2R|14_14|core|base|reg_none|adv0|p{part_def}",
                            "extra_lim": "", "params_kind": "gate_grid", "gate_upd": GATE_DEFS["reg_none"],
                        })
                # Delivery/weekly-only adverse_market_sessions (semantically invalid for intraday)
                if sleeve != "intraday":
                    for g_lbl in ("reg_none", "reg_bull"):
                        for adv_n in ((3, 5) if not smoke else (3,)):
                            for bps in cost_pair:
                                _add((2, 2, ATR_NEUTRAL), {
                                    "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                    "category": "all_ordinary_equity", "block": "I3_adverse_sessions", "wave": wave,
                                    "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                                    "be_arm": "be0_none", "stop_profile": "base", "gate_label": g_lbl,
                                    "max_cost_r": 0.0, "adv_sess": adv_n, "cost_bps": bps, "part": part_def,
                                    "held_sig": f"adv_sess|2L2R|14_14|core|base|c0|p{part_def}",
                                    "extra_lim": "", "params_kind": "gate_grid", "gate_upd": GATE_DEFS[g_lbl],
                                })
                # Selected robustness at 15/20 bps on baseline, max_cost_r=0.25, and reg_bull
                for g_lbl, mcr in (("reg_none", 0.0), ("reg_none", 0.25), ("reg_bull", 0.0)):
                    for bps in STRESS_COSTS_EXTRA_BPS:
                        _add((2, 2, ATR_NEUTRAL), {
                            "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                            "category": "all_ordinary_equity", "block": "I3_cost_stress", "wave": wave,
                            "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                            "be_arm": "be0_none", "stop_profile": "base", "gate_label": g_lbl,
                            "max_cost_r": mcr, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                            "held_sig": f"cost_stress|2L2R|14_14|core|base|{g_lbl}|c{mcr}|p{part_def}",
                            "extra_lim": "stress_cost_robustness",
                            "params_kind": "gate_grid", "gate_upd": GATE_DEFS[g_lbl],
                        })
                # Modest participation cap sensitivity (0.5%, 2% vs core 1%)
                if not smoke:
                    for part in (0.005, 0.02):
                        _add((2, 2, ATR_NEUTRAL), {
                            "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                            "category": "all_ordinary_equity", "block": "I3_participation", "wave": wave,
                            "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                            "be_arm": "be0_none", "stop_profile": "base", "gate_label": "reg_none",
                            "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": 10.0, "part": part,
                            "held_sig": f"part_sens|2L2R|14_14|core|base|reg_none|c0|bps10",
                            "extra_lim": "", "params_kind": "gate_grid", "gate_upd": GATE_DEFS["reg_none"],
                        })

            # ---------------------------------------------------------------
            # E5: Separate stop-buffer ATR vs trailing-only ATR
            # ---------------------------------------------------------------
            if include_e5_split:
                for tmpl_name in ("atr_buf_only", "atr_trail_only"):
                    for ea in (7, 14, 21):
                        if ea not in exit_set:
                            continue
                        for bps in cost_pair:
                            _add((2, 2, ATR_NEUTRAL), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": "all_ordinary_equity", "block": f"E5_{tmpl_name}", "wave": wave,
                                "exit_atr": ea, "atr_template": tmpl_name,
                                "be_arm": "be0_none", "stop_profile": "atr_tmpl", "gate_label": "reg_none",
                                "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"e5_split|2L2R|sig14|{tmpl_name}|none|c0|p{part_def}",
                                "extra_lim": "", "params_kind": "atr_tmpl",
                            })

            # ---------------------------------------------------------------
            # E6: Overlapping AMFI cap x prior-turnover stratification
            # ---------------------------------------------------------------
            if include_e6_cap_turn:
                for cname in cap_turn_cats:
                    sp = ctx.cohorts.get(cname)
                    if sp is None or sp.stock_count < min_cohort_stocks:
                        continue
                    for g_lbl in ("reg_none", "reg_bull"):
                        for bps in cost_pair:
                            _add((2, 2, ATR_NEUTRAL), {
                                "slug": slug, "fst": fst, "tier": tier, "sleeve": sleeve, "sm": sm,
                                "category": cname, "block": "E6_cap_x_turnover", "wave": wave,
                                "exit_atr": ATR_NEUTRAL, "atr_template": "core_no_atr_exit",
                                "be_arm": "be0_none", "stop_profile": "base", "gate_label": g_lbl,
                                "max_cost_r": 0.0, "adv_sess": 0, "cost_bps": bps, "part": part_def,
                                "held_sig": f"cap_turn|2L2R|14_14|core|base|{g_lbl}|c0|p{part_def}",
                                "extra_lim": "overlapping_cap_x_turnover",
                                "params_kind": "gate_grid", "gate_upd": GATE_DEFS[g_lbl],
                            })

    return plan


def _materialize_spec_params(wide_run: Any, spec: Mapping[str, Any], tf: str, entry_policy: int) -> Dict[str, Any]:
    kind = spec["params_kind"]
    if kind == "atr_tmpl":
        return _make_base_params(wide_run, spec["sleeve"], tf, spec["sm"], entry_policy, spec["atr_template"])
    if kind == "be_grid":
        p = wide_run._core_params_for(spec["sleeve"], tf, spec["sm"], entry_policy)
        p.update(BE_PARTIAL_BASE)
        bm, spd, bv, bo, bc, st_upd = spec["be_spec"]
        p.update(st_upd)
        p.update({
            "be_mode": int(bm),
            "be_speed": int(spd),
            "be_volume": float(bv),
            "be_offset": float(bo),
            "be_candle": int(bc),
            "atr_idx": 0,
        })
        return p
    if kind == "gate_grid":
        p = _make_base_params(wide_run, spec["sleeve"], tf, spec["sm"], entry_policy, spec["atr_template"])
        p.update(spec["gate_upd"])
        p["atr_idx"] = 0
        return p
    raise ValueError(f"Unknown params_kind: {kind!r}")


def _run_plan_on_panel(
    wide_run: Any,
    signals_mod: Any,
    engine_mod: Any,
    executor: ThreadPoolExecutor,
    ctx: Any,
    exit_atr_store: ExitATRStore,
    plan: Mapping[Tuple[int, int, int], List[Dict[str, Any]]],
    db: InteractionDB,
    done_ids: set,
    max_mem_mb: float,
    stats_counter: Dict[str, int],
    checkpoint_cb: Any,
    deadline_utc: datetime,
    reserve_sec: float,
    ignore_deadline: bool = False,
) -> bool:
    """Execute one panel's plan grouped by (left_l, right_r, sig_atr_period).

    Computes ONE override feature dict at a time and frees it immediately so
    peak RAM stays tightly bounded on 8 GB laptops.
    """
    if not plan:
        return False
    queued_ids: set = set()
    # Order baseline (2,2,14) FIRST so zero-copy ctx.features runs first.
    ordered_keys = sorted(plan.keys(), key=lambda k: (0 if k == (2, 2, 14) else 1, k))
    stopped = False

    for (ll, rr, sa) in ordered_keys:
        if STOP_EVENT.is_set() or (not ignore_deadline and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
            return True
        specs = plan[(ll, rr, sa)]
        # Group by strategy slug so each strategy_signal runs once per override.
        by_slug: Dict[str, List[Dict[str, Any]]] = {}
        for sp in specs:
            by_slug.setdefault(sp["slug"], []).append(sp)

        feat_override = _build_override_features(ctx, signals_mod, ll, rr, sa)
        try:
            for slug in sorted(by_slug.keys()):
                if STOP_EVENT.is_set() or (not ignore_deadline and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
                    stopped = True
                    break
                slug_specs = by_slug[slug]
                # Pre-check if all rows for (slug, ll, rr, sa) are already done?
                # (We need entry_policy to build exact sim_id; look up from FAMILY_META if known.)
                ep_hint = signals_mod.FAMILY_META.get(slug, {}).get("entry_policy")
                if ep_hint is not None:
                    pending_any = False
                    for s_item in slug_specs:
                        co = ctx.cohorts.get(s_item["category"])
                        if co is None:
                            continue
                        p_tmp = _materialize_spec_params(wide_run, s_item, ctx.tf, int(ep_hint))
                        adv_eff = 0 if s_item["sleeve"] == "intraday" else int(s_item["adv_sess"])
                        sid_tmp = _make_sim_id_int(
                            wide_run, slug, 0, ctx.year, ctx.tf, s_item["sleeve"], s_item["sm"],
                            co.category, co.cohort_hash, s_item["cost_bps"], s_item["part"],
                            ctx.lots_source, ll, rr, sa, s_item["exit_atr"],
                            s_item["max_cost_r"], adv_eff, p_tmp,
                        )
                        if sid_tmp not in done_ids and sid_tmp not in queued_ids:
                            pending_any = True
                            break
                    if not pending_any:
                        stats_counter["skipped"] += len(slug_specs)
                        continue

                try:
                    psig = _build_prepared_signal_from_features(wide_run, ctx, signals_mod, slug, feat_override, 0)
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    err_rows = []
                    for s_item in slug_specs:
                        co = ctx.cohorts.get(s_item["category"])
                        scnt = co.stock_count if co is not None else 0
                        chash = co.cohort_hash if co is not None else "none"
                        cgroup = co.group if co is not None else "overall"
                        desc = int(co.descriptive_only) if co is not None else 0
                        lim = co.limitation if co is not None else ""
                        sid = wide_run._sha256_text(
                            f"err|{slug}|{ctx.year}|{ctx.tf}|{ll}|{rr}|{sa}|{s_item['block']}|{s_item['sleeve']}|{s_item['sm']}|{s_item['category']}|{s_item['exit_atr']}|{s_item['be_arm']}|{s_item['stop_profile']}|{s_item['gate_label']}|{s_item['max_cost_r']}|{s_item['adv_sess']}|{s_item['cost_bps']}|{s_item['part']}|{chash}"
                        )[:32]
                        if sid not in done_ids:
                            err_rows.append(_base_eval_row(
                                wide_run,
                                sim_id=sid, config_id="signal_error", block=s_item["block"],
                                wave=s_item["wave"], tier=s_item["tier"], strategy=slug,
                                family_status=s_item["fst"], profile=0, year=ctx.year, tf=ctx.tf,
                                sleeve=s_item["sleeve"], side_mode=s_item["sm"], category=s_item["category"],
                                cohort_group=cgroup, descriptive_only=desc, cost_bps=s_item["cost_bps"],
                                participation=s_item["part"], entry_policy=0, swing_left=ll, swing_right=rr,
                                signal_atr_period=sa, exit_atr_period=s_item["exit_atr"],
                                atr_template=s_item["atr_template"], be_arm=s_item["be_arm"],
                                stop_profile=s_item["stop_profile"], gate_label=s_item["gate_label"],
                                max_cost_r=s_item["max_cost_r"], adverse_market_sessions=s_item["adv_sess"],
                                held_sig=s_item["held_sig"], status="error", stock_count=scnt,
                                params_no_univ={}, limitations=lim, error_msg=err_msg,
                            ))
                    if err_rows:
                        db.insert_evaluations(err_rows)
                        for er in err_rows:
                            done_ids.add(er["sim_id"])
                            stats_counter["errors"] += 1
                    continue

                tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                for s_item in slug_specs:
                    co = ctx.cohorts.get(s_item["category"])
                    if co is None:
                        continue
                    p_mat = _materialize_spec_params(wide_run, s_item, ctx.tf, psig.entry_policy)
                    _queue_task_if_pending(
                        wide_run, tasks_by_cat, done_ids, queued_ids, stats_counter,
                        block=s_item["block"], wave=s_item["wave"], tier=s_item["tier"],
                        strategy=slug, family_status=s_item["fst"], profile=0, ctx=ctx,
                        sleeve=s_item["sleeve"], side_mode=s_item["sm"], sp=co,
                        cost_bps=s_item["cost_bps"], participation=s_item["part"],
                        entry_policy=psig.entry_policy, swing_left=ll, swing_right=rr,
                        signal_atr_period=sa, exit_atr_period=s_item["exit_atr"],
                        atr_template=s_item["atr_template"], be_arm=s_item["be_arm"],
                        stop_profile=s_item["stop_profile"], gate_label=s_item["gate_label"],
                        max_cost_r=s_item["max_cost_r"], adverse_market_sessions=s_item["adv_sess"],
                        held_sig=s_item["held_sig"], params_no_univ=p_mat,
                        extra_limitation=s_item["extra_lim"],
                    )
                if tasks_by_cat:
                    stopped = _execute_signal_tasks(
                        wide_run, executor, engine_mod, ctx, exit_atr_store, psig,
                        tasks_by_cat, db, done_ids, max_mem_mb, stats_counter,
                        checkpoint_cb, deadline_utc, reserve_sec, ignore_deadline=ignore_deadline,
                    )
                del psig
                if stopped:
                    break
        finally:
            if feat_override is not ctx.features:
                del feat_override
                gc.collect()
        if stopped:
            break
    return stopped


# ---------------------------------------------------------------------------
# Checksummed 2023/2024-only selection freeze & 2025/2026 mechanical replay
# ---------------------------------------------------------------------------

def _verify_freeze_file(wide_run: Any, freeze_path: Path) -> str:
    data = json.loads(freeze_path.read_text(encoding="utf-8"))
    stored_sha = str(data.get("sha256", ""))
    payload = {k: v for k, v in data.items() if k != "sha256"}
    calc_sha = wide_run._sha256_text(wide_run._canonical_json(payload))
    if not stored_sha or calc_sha != stored_sha:
        raise RuntimeError(f"Freeze checksum mismatch at {freeze_path}: stored={stored_sha} calc={calc_sha}")
    return calc_sha


def _build_or_load_freeze(
    wide_run: Any,
    db: InteractionDB,
    freeze_path: Path,
    freeze_id: str,
    exclude_config_keys: Optional[set] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Freeze neutral baselines + top winners per interaction block strictly from 2023/2024."""
    if freeze_path.exists():
        data = json.loads(freeze_path.read_text(encoding="utf-8"))
        sha = _verify_freeze_file(wide_run, freeze_path)
        return data, sha

    sel_years = wide_run.SELECTION_YEARS
    ph = ",".join("?" for _ in sel_years)
    rows = db.conn.execute(
        f"""
        SELECT config_id, block, strategy, profile, sleeve, tf, side_mode, category,
               year, swing_left, swing_right, signal_atr_period, exit_atr_period,
               atr_template, be_arm, stop_profile, gate_label, max_cost_r,
               adverse_market_sessions, participation, entry_policy, params_json,
               net_return_pct, max_drawdown_pct, trades, annualized_sharpe
        FROM evaluations
        WHERE status='ok'
          AND fold_role='selection'
          AND year IN ({ph})
          AND cost_bps = 10.0
          AND category = 'all_ordinary_equity'
          AND participation = ?
        """,
        (*sel_years, wide_run.DEFAULT_PARTICIPATION),
    ).fetchall()

    # Aggregate 2023/2024 per unique config
    by_cfg: Dict[str, Dict[int, sqlite3.Row]] = {}
    meta_by_cfg: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        cid = str(r["config_id"])
        by_cfg.setdefault(cid, {})[int(r["year"])] = r
        if cid not in meta_by_cfg:
            meta_by_cfg[cid] = {
                "config_id": cid,
                "block": str(r["block"]),
                "strategy": str(r["strategy"]),
                "profile": int(r["profile"]),
                "sleeve": str(r["sleeve"]),
                "tf": str(r["tf"]),
                "side_mode": int(r["side_mode"]),
                "category": str(r["category"]),
                "swing_left": int(r["swing_left"]),
                "swing_right": int(r["swing_right"]),
                "signal_atr_period": int(r["signal_atr_period"]),
                "exit_atr_period": int(r["exit_atr_period"]),
                "atr_template": str(r["atr_template"]),
                "be_arm": str(r["be_arm"]),
                "stop_profile": str(r["stop_profile"]),
                "gate_label": str(r["gate_label"]),
                "max_cost_r": float(r["max_cost_r"]),
                "adverse_market_sessions": int(r["adverse_market_sessions"]),
                "participation": float(r["participation"]),
                "entry_policy": int(r["entry_policy"]),
                "params": json.loads(r["params_json"]),
            }

    scored: List[Dict[str, Any]] = []
    for cid, yrs_map in by_cfg.items():
        rets = [float(yrs_map[y]["net_return_pct"]) for y in sorted(yrs_map) if yrs_map[y]["net_return_pct"] is not None]
        if not rets:
            continue
        dds = [float(yrs_map[y]["max_drawdown_pct"] or 0.0) for y in sorted(yrs_map)]
        shs = [max(-5.0, min(5.0, float(yrs_map[y]["annualized_sharpe"] or 0.0))) for y in sorted(yrs_map)]
        tot_tr = sum(int(yrs_map[y]["trades"] or 0) for y in sorted(yrs_map))
        mean_ret = sum(rets) / len(rets)
        min_ret = min(rets)
        mean_sh = sum(shs) / len(shs)
        worst_dd = max(dds) if dds else 0.0
        trade_bonus = min(1.0, float(tot_tr) / 30.0)
        score = (0.45 * mean_sh + 0.35 * (min_ret / 10.0) + 0.20 * (mean_ret / 10.0) - 0.15 * (worst_dd / 10.0)) * (0.5 + 0.5 * trade_bonus)

        m = dict(meta_by_cfg[cid])
        m.update({
            "selection_score": round(score, 6),
            "sel_2023_ret": wide_run._safe_float(yrs_map[2023]["net_return_pct"]) if 2023 in yrs_map else None,
            "sel_2024_ret": wide_run._safe_float(yrs_map[2024]["net_return_pct"]) if 2024 in yrs_map else None,
            "sel_mean_sharpe": round(mean_sh, 6),
            "sel_total_trades": int(tot_tr),
            "sel_max_dd": round(worst_dd, 4),
            "n_selection_years": len(yrs_map),
        })
        scored.append(m)

    # Classify every config into ALL applicable structural comparison groups
    # (NOT by origin block tag, since shared baselines are deduplicated by sim_id).
    buckets: Dict[Tuple[str, str, str, int, str], List[Tuple[str, Dict[str, Any]]]] = {}
    for m in scored:
        ll, rr = m["swing_left"], m["swing_right"]
        sa, ea = m["signal_atr_period"], m["exit_atr_period"]
        tmpl = m["atr_template"]
        gl = m["gate_label"]
        mcr = float(m["max_cost_r"])
        adv = int(m["adverse_market_sessions"])
        be_a = m["be_arm"]
        sp_n = m["stop_profile"]

        memberships: List[Tuple[str, bool]] = []
        if tmpl == "core_no_atr_exit" and ea == 14 and gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0:
            is_b = (ll == 2 and rr == 2 and sa == 14)
            memberships.append(("G_swing_and_sig_atr", is_b))
        if tmpl == "atr_buf_and_trail" and ll == 2 and rr == 2 and gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0:
            is_b = (sa == 14 and ea == 14)
            memberships.append(("G_sig_x_exit_atr", is_b))
        if tmpl == "be_partial_15_30" and ll == 2 and rr == 2 and sa == 14 and ea == 14 and gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0:
            is_b = (be_a == "be0_none" and sp_n == "base")
            memberships.append(("G_be_vol_accel_stop", is_b))
        if tmpl == "core_no_atr_exit" and ll == 2 and rr == 2 and sa == 14 and ea == 14:
            is_b = (gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0)
            memberships.append(("G_cost_regime_gates", is_b))
        if tmpl == "atr_buf_only" and ll == 2 and rr == 2 and sa == 14 and gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0:
            memberships.append(("G_e5_atr_buf_only", ea == 14))
        if tmpl == "atr_trail_only" and ll == 2 and rr == 2 and sa == 14 and gl == "reg_none" and abs(mcr) < 1e-9 and adv == 0:
            memberships.append(("G_e5_atr_trail_only", ea == 14))

        for grp, is_base in memberships:
            k = (m["strategy"], m["sleeve"], m["tf"], m["side_mode"], grp)
            if exclude_config_keys is not None and k in exclude_config_keys:
                continue
            buckets.setdefault(k, []).append(("baseline" if is_base else "candidate", m))

    entries: List[Dict[str, Any]] = []
    for k in sorted(buckets.keys()):
        _strat, sleeve, _tf, _sm, grp = k
        tagged = buckets[k]
        floor = 12 if sleeve == "intraday" else (4 if sleeve == "weekly" else 6)
        base_cands = [m for role, m in tagged if role == "baseline"]
        non_base = [m for role, m in tagged if role == "candidate" and m["sel_total_trades"] >= 2]
        # Skip degenerate groups with zero non-baseline candidates (e.g. only neutral baseline present).
        if not non_base:
            continue
        if base_cands:
            base_rec = dict(base_cands[0])
            base_rec["entry_role"] = "baseline"
            base_rec["logical_group"] = grp
            entries.append(base_rec)
        # Pick top-1 non-baseline interaction candidate strictly from 2023/2024
        strong = [c for c in non_base if c["sel_total_trades"] >= floor and c["n_selection_years"] >= 2]
        pool = strong if strong else non_base
        pool.sort(key=lambda x: (-x["selection_score"], -x["sel_total_trades"], x["config_id"]))
        best = dict(pool[0])
        best["entry_role"] = "winner_rank1"
        best["logical_group"] = grp
        best["low_trade_count_freeze"] = bool(best["sel_total_trades"] < floor)
        best["single_selection_year"] = bool(best["n_selection_years"] < 2)
        entries.append(best)

    payload = {
        "freeze_id": freeze_id,
        "study_version": STUDY_VERSION,
        "created_utc": wide_run._iso_utc(wide_run._utc_now()),
        "selection_years": list(sel_years),
        "selection_cost_bps": 10.0,
        "selection_category": "all_ordinary_equity",
        "note": (
            "Frozen strictly from 2023/2024 discovery folds. Replayed mechanically on "
            "2025/2026 (previously examined local data; NOT a new unseen holdout). "
            "Includes neutral baselines alongside rank-1 winners per block for matched replay deltas."
        ),
        "n_entries": len(entries),
        "entries": entries,
    }
    sha = wide_run._sha256_text(wide_run._canonical_json(payload))
    full = dict(payload)
    full["sha256"] = sha
    wide_run._atomic_write_json(freeze_path, full)

    db.conn.execute(
        "INSERT OR REPLACE INTO freezes(freeze_id, sha256, path, created_utc, selection_years_json, n_entries, notes) "
        "VALUES(?, ?, ?, ?, ?, ?, ?)",
        (freeze_id, sha, str(freeze_path), payload["created_utc"], json.dumps(list(sel_years)), len(entries), payload["note"]),
    )
    if entries:
        db.conn.executemany(
            """
            INSERT OR REPLACE INTO freeze_entries(
                freeze_id, config_id, entry_role, block, strategy, profile, sleeve, tf,
                side_mode, category, swing_left, swing_right, signal_atr_period,
                exit_atr_period, atr_template, be_arm, stop_profile, gate_label,
                max_cost_r, adverse_market_sessions, participation, entry_policy,
                selection_score, sel_2023_ret, sel_2024_ret, sel_mean_sharpe,
                sel_total_trades, sel_max_dd, params_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    freeze_id, e["config_id"], e["entry_role"], e["logical_group"],
                    e["strategy"], e["profile"], e["sleeve"], e["tf"], e["side_mode"],
                    e["category"], e["swing_left"], e["swing_right"], e["signal_atr_period"],
                    e["exit_atr_period"], e["atr_template"], e["be_arm"], e["stop_profile"],
                    e["gate_label"], e["max_cost_r"], e["adverse_market_sessions"],
                    e["participation"], e["entry_policy"], e["selection_score"],
                    e["sel_2023_ret"], e["sel_2024_ret"], e["sel_mean_sharpe"],
                    e["sel_total_trades"], e["sel_max_dd"], wide_run._canonical_json(e["params"]),
                )
                for e in entries
            ],
        )
    db.conn.commit()
    return full, sha


def _replay_freeze_on_years(
    wide_run: Any,
    data_mod: Any,
    signals_mod: Any,
    engine_mod: Any,
    executor: ThreadPoolExecutor,
    freeze_obj: Mapping[str, Any],
    verified_sha: str,
    val_years: Sequence[int],
    db: InteractionDB,
    done_ids: set,
    data_dir: Path,
    cache_dir: Path,
    cap_map: Mapping[Tuple[int, str], str],
    cap_available: bool,
    ind_map: Mapping[str, str],
    ind_available: bool,
    cohort_cache_mb: int,
    max_mem_mb: float,
    stats_counter: Dict[str, int],
    checkpoint_cb: Any,
    deadline_utc: datetime,
    reserve_sec: float,
    warnings: List[str],
    ignore_deadline: bool = False,
) -> bool:
    """Mechanically replay frozen configs on 2025/2026 at 5/10/15/20 bps."""
    entries = list(freeze_obj.get("entries", []))
    if not entries or not val_years:
        return False

    by_tf: Dict[str, List[Mapping[str, Any]]] = {}
    for e in entries:
        by_tf.setdefault(str(e["tf"]), []).append(e)

    stopped = False
    for tf in sorted(by_tf.keys(), key=lambda x: {"1d": 0, "2h": 1, "1h": 2, "1w": 3}.get(x, 9)):
        if stopped:
            break
        tf_entries = by_tf[tf]
        for yr in val_years:
            if STOP_EVENT.is_set() or (not ignore_deadline and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
                stopped = True
                break
            ctx = _load_panel_context_safe(
                wide_run, data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                cap_map, cap_available, ind_map, ind_available, cohort_cache_mb,
                db, warnings,
            )
            if ctx is None:
                continue
            exit_atr_store = ExitATRStore(ctx)
            # Group by (swing_left, swing_right, sig_atr_period, strategy)
            by_key: Dict[Tuple[int, int, int], Dict[str, List[Mapping[str, Any]]]] = {}
            for e in tf_entries:
                lr_a = (int(e["swing_left"]), int(e["swing_right"]), int(e["signal_atr_period"]))
                by_key.setdefault(lr_a, {}).setdefault(str(e["strategy"]), []).append(e)

            sp_ord = ctx.cohorts["all_ordinary_equity"]
            queued_ids: set = set()
            for (ll, rr, sa) in sorted(by_key.keys(), key=lambda k: (0 if k == (2, 2, 14) else 1, k)):
                if STOP_EVENT.is_set() or (not ignore_deadline and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
                    stopped = True
                    break
                feat_ov = _build_override_features(ctx, signals_mod, ll, rr, sa)
                try:
                    for slug in sorted(by_key[(ll, rr, sa)].keys()):
                        ents = by_key[(ll, rr, sa)][slug]
                        try:
                            psig = _build_prepared_signal_from_features(wide_run, ctx, signals_mod, slug, feat_ov, 0)
                        except Exception as exc:
                            warnings.append(f"Replay signal error {slug} {yr}/{tf} {ll}L{rr}R a{sa}: {exc}")
                            continue
                        tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                        for e in ents:
                            p_ent = dict(e["params"])
                            if psig.entry_policy == 3:
                                p_ent["entry_expiry"] = 1
                            fst = str(signals_mod.FAMILIES.get(slug, {}).get("status", "unknown")).lower()
                            for bps in ROBUSTNESS_COSTS_BPS:
                                _queue_task_if_pending(
                                    wide_run, tasks_by_cat, done_ids, queued_ids, stats_counter,
                                    block=f"R_replay_{e['logical_group']}",
                                    wave=f"{freeze_obj['freeze_id']}_{e['entry_role']}",
                                    tier=FAMILY_TIER.get(slug, 3),
                                    strategy=slug, family_status=fst, profile=int(e["profile"]),
                                    ctx=ctx, sleeve=str(e["sleeve"]), side_mode=int(e["side_mode"]),
                                    sp=sp_ord, cost_bps=bps, participation=float(e["participation"]),
                                    entry_policy=psig.entry_policy,
                                    swing_left=ll, swing_right=rr,
                                    signal_atr_period=sa, exit_atr_period=int(e["exit_atr_period"]),
                                    atr_template=str(e["atr_template"]), be_arm=str(e["be_arm"]),
                                    stop_profile=str(e["stop_profile"]), gate_label=str(e["gate_label"]),
                                    max_cost_r=float(e["max_cost_r"]),
                                    adverse_market_sessions=int(e["adverse_market_sessions"]),
                                    held_sig=f"replay|{freeze_obj['freeze_id']}|{e['entry_role']}|{e['logical_group']}",
                                    params_no_univ=p_ent,
                                    extra_limitation=f"frozen_replay_sha={verified_sha[:12]}; previously_examined_year",
                                )
                        if tasks_by_cat:
                            stopped = _execute_signal_tasks(
                                wide_run, executor, engine_mod, ctx, exit_atr_store, psig,
                                tasks_by_cat, db, done_ids, max_mem_mb, stats_counter,
                                checkpoint_cb, deadline_utc, reserve_sec, ignore_deadline=ignore_deadline,
                            )
                        del psig
                        if stopped:
                            break
                finally:
                    if feat_ov is not ctx.features:
                        del feat_ov
                        gc.collect()
                if stopped:
                    break

            exit_atr_store.clear()
            ctx.clear_cohort_cache()
            del exit_atr_store, ctx
            gc.collect()
    return stopped


# ---------------------------------------------------------------------------
# Matched effect estimators & 2x2 DiD interactions (fixed off-boarding)
# ---------------------------------------------------------------------------

def _compute_matched_effects_and_interactions(db: InteractionDB) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute fixed-off-boarding matched main effects and 2x2 DiD interactions.

    Separates:
    - ``discovery`` (2023/2024) vs ``replay`` (2025/2026) — NEVER pooled!
    - ``cost_bps`` (5, 10, 15, 20) — NEVER pooled!
    - ``pairwise_complete`` (exact stratum contains treatment + reference) vs
      ``complete_support_all_levels`` (exact stratum contains ALL levels with status='ok').
    """
    all_rows = db.conn.execute(
        """
        SELECT strategy, sleeve, tf, side_mode, category, year, fold_role, cost_bps, participation,
               swing_left, swing_right, swing_label, signal_atr_period, exit_atr_period,
               atr_template, be_arm, be_mode, be_speed, be_volume, be_offset, be_candle,
               stop_profile, gate_label, max_cost_r, adverse_market_sessions,
               status, trades, net_return_pct, max_drawdown_pct, annualized_sharpe,
               total_fees, signal_fingerprint
        FROM evaluations
        WHERE status IN ('ok', 'sparse_zero_signals', 'error')
        """
    ).fetchall()

    # Keep canonical row per structural cell (deduping replay/origin tags cleanly)
    ok_cells: Dict[Tuple[Any, ...], sqlite3.Row] = {}

    def _sample_split(fold_role: str) -> str:
        return "discovery" if fold_role == "selection" else "replay"

    def _base_key(r: sqlite3.Row) -> Tuple[Any, ...]:
        return (
            str(r["strategy"]), str(r["sleeve"]), str(r["tf"]), int(r["side_mode"]),
            str(r["category"]), int(r["year"]), _sample_split(str(r["fold_role"])),
            round(float(r["cost_bps"]), 4), round(float(r["participation"]), 6),
        )

    for r in all_rows:
        if r["status"] != "ok":
            continue
        ck = _base_key(r) + (
            int(r["swing_left"]), int(r["swing_right"]),
            int(r["signal_atr_period"]), int(r["exit_atr_period"]),
            str(r["atr_template"]), str(r["be_arm"]), str(r["stop_profile"]),
            str(r["gate_label"]), round(float(r["max_cost_r"]), 4),
            int(r["adverse_market_sessions"]),
        )
        ok_cells[ck] = r

    eff_out: List[Dict[str, Any]] = []
    int_out: List[Dict[str, Any]] = []

    def _summarize_effect_pairs(
        estimator_family: str,
        support_mode: str,
        sample_split: str,
        cost_bps: float,
        treat_lbl: str,
        ref_lbl: str,
        n_expected: int,
        pairs: List[Tuple[Tuple[Any, ...], sqlite3.Row, sqlite3.Row]],
    ) -> None:
        if n_expected == 0 and not pairs:
            return
        n_complete = len(pairs)
        n_incomp = max(0, n_expected - n_complete)
        if n_complete == 0:
            return

        d_ret: List[float] = []
        d_sh: List[float] = []
        d_dd: List[float] = []
        d_tr: List[float] = []
        d_fee: List[float] = []
        n_active = 0
        n_zero = 0
        n_non_bind = 0
        n_inv_fp = 0
        fam_rets: Dict[str, List[float]] = {}
        yr_rets: Dict[int, List[float]] = {}

        for sk, tr_r, rf_r in pairs:
            strat = str(sk[0])
            yr = int(sk[5])
            tr_t = int(tr_r["trades"] or 0)
            tr_0 = int(rf_r["trades"] or 0)
            if tr_t > 0 or tr_0 > 0:
                n_active += 1
            else:
                n_zero += 1
            rt = float(tr_r["net_return_pct"] or 0.0)
            r0 = float(rf_r["net_return_pct"] or 0.0)
            dr = rt - r0
            ft = float(tr_r["total_fees"] or 0.0)
            f0 = float(rf_r["total_fees"] or 0.0)
            if abs(dr) < 1e-12 and tr_t == tr_0 and abs(ft - f0) < 1e-9:
                n_non_bind += 1
            if tr_r["signal_fingerprint"] and rf_r["signal_fingerprint"] and str(tr_r["signal_fingerprint"]) == str(rf_r["signal_fingerprint"]):
                n_inv_fp += 1
            d_ret.append(dr)
            if tr_r["annualized_sharpe"] is not None and rf_r["annualized_sharpe"] is not None:
                d_sh.append(float(tr_r["annualized_sharpe"]) - float(rf_r["annualized_sharpe"]))
            d_dd.append(float(tr_r["max_drawdown_pct"] or 0.0) - float(rf_r["max_drawdown_pct"] or 0.0))
            d_tr.append(float(tr_t - tr_0))
            d_fee.append(ft - f0)
            fam_rets.setdefault(strat, []).append(dr)
            yr_rets.setdefault(yr, []).append(dr)

        fam_pos = sum(1 for vs in fam_rets.values() if _mean_or_none(vs) is not None and _mean_or_none(vs) > 0.0)
        win_share = (100.0 * sum(1 for x in d_ret if x > 0.0) / n_complete) if n_complete else None
        eff_out.append({
            "estimator_family": estimator_family,
            "support_mode": support_mode,
            "sample_split": sample_split,
            "cost_bps": float(cost_bps),
            "treatment_level": treat_lbl,
            "reference_level": ref_lbl,
            "n_expected_strata": int(n_expected),
            "n_complete_strata": int(n_complete),
            "n_incomplete_strata": int(n_incomp),
            "n_active_trade_strata": int(n_active),
            "n_zero_trade_strata": int(n_zero),
            "n_non_binding_strata": int(n_non_bind),
            "n_invariant_fp_strata": int(n_inv_fp),
            "n_families_total": len(fam_rets),
            "n_families_pos_ret": int(fam_pos),
            "mean_delta_ret_pct": _mean_or_none(d_ret),
            "median_delta_ret_pct": _median_or_none(d_ret),
            "iqr_delta_ret_pct": _iqr_or_none(d_ret),
            "mean_delta_sharpe": _mean_or_none(d_sh),
            "median_delta_sharpe": _median_or_none(d_sh),
            "mean_delta_max_dd_pct": _mean_or_none(d_dd),
            "mean_delta_trades": _mean_or_none(d_tr),
            "mean_delta_fees_inr": _mean_or_none(d_fee),
            "win_share_ret_pct": win_share,
            "fold_2023_mean_delta_ret": _mean_or_none(yr_rets.get(2023, [])),
            "fold_2024_mean_delta_ret": _mean_or_none(yr_rets.get(2024, [])),
            "val_2025_mean_delta_ret": _mean_or_none(yr_rets.get(2025, [])),
            "lat_2026_mean_delta_ret": _mean_or_none(yr_rets.get(2026, [])),
        })

    def _emit_family_contrasts(
        estimator_family: str,
        ref_level: str,
        strata_map: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]],
        level_order: Sequence[str],
    ) -> None:
        # Group strata by (sample_split, cost_bps) so splits/costs are never pooled
        by_sc: Dict[Tuple[str, float], List[Tuple[Tuple[Any, ...], Dict[str, sqlite3.Row]]]] = {}
        for sk, lv_map in strata_map.items():
            # sk starts with _base_key where idx 6 is sample_split and idx 7 is cost_bps
            by_sc.setdefault((str(sk[6]), float(sk[7])), []).append((sk, lv_map))

        for (split, bps), items in sorted(by_sc.items()):
            # Identify complete-case balanced panel containing ref + ALL observed core levels
            present_levels = [lv for lv in level_order if any(lv in m for _, m in items)]
            if ref_level not in present_levels:
                continue
            treats = [lv for lv in present_levels if lv != ref_level]
            if not treats:
                continue
            n_exp = len(items)
            all_req = set(present_levels)
            complete_items = [(sk, m) for sk, m in items if all_req.issubset(m.keys())]
            for lv in treats:
                pair_items = [(sk, m[lv], m[ref_level]) for sk, m in items if lv in m and ref_level in m]
                _summarize_effect_pairs(estimator_family, "pairwise_complete", split, bps, lv, ref_level, n_exp, pair_items)
                if complete_items:
                    bal_items = [(sk, m[lv], m[ref_level]) for sk, m in complete_items]
                    _summarize_effect_pairs(estimator_family, "complete_support_all_levels", split, bps, lv, ref_level, n_exp, bal_items)

    # --- Helper to bucket ok_cells into matched strata maps ---
    # 1) Swing window / flank (core fixed stop, sig=14, exit=14)
    s_swing: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 2a) Signal ATR under core fixed stop (2L2R, exit=14)
    s_sig_atr_core: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 2b) Signal ATR under atr_buf_and_trail (2L2R, exit=14)
    s_sig_atr_atrtmpl: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 2c) Exit ATR under atr_buf_and_trail (2L2R, sig=14)
    s_exit_atr_atrtmpl: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 2d) Exit ATR under E5 split templates
    s_exit_atr_buf_only: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    s_exit_atr_trail_only: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 3) BE arm vs be0_none (held stop_profile!) and stop_profile vs base (held be_arm!)
    s_be_by_stop: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    s_stop_by_be: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 4) Regime gates (held max_cost_r=0, adv=0) / max_cost_r (held reg_none, adv=0) / adverse_sessions
    s_reg_gate: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    s_cost_gate: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    s_adv_sess: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}
    # 5) Participation cap sensitivity
    s_part: Dict[Tuple[Any, ...], Dict[str, sqlite3.Row]] = {}

    # 2x2 DiD quad buckets: key -> {(a_lv, b_lv): row}
    q_sig_x_exit: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_swing_x_sig: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_vol_x_spd: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_vol_x_stop: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_spd_x_stop: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_cost_x_reg: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}
    q_candle_x_vol: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]] = {}

    for ck, r in ok_cells.items():
        bk = ck[:9]
        strat = str(r["strategy"])
        ll, rr = int(r["swing_left"]), int(r["swing_right"])
        sw_lbl = str(r["swing_label"])
        sa, ea = int(r["signal_atr_period"]), int(r["exit_atr_period"])
        tmpl = str(r["atr_template"])
        be_arm = str(r["be_arm"])
        sp_name = str(r["stop_profile"])
        g_lbl = str(r["gate_label"])
        mcr = round(float(r["max_cost_r"]), 4)
        adv = int(r["adverse_market_sessions"])
        cat = str(r["category"])

        # Swing flank (only meaningful for swing-dependent families)
        if cat == "all_ordinary_equity" and tmpl == "core_no_atr_exit" and sa == 14 and ea == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0 and strat in SWING_DEPENDENT_FAMILIES:
            s_swing.setdefault(bk, {})[sw_lbl] = r

        # Signal ATR (core fixed stop)
        if cat == "all_ordinary_equity" and tmpl == "core_no_atr_exit" and ll == 2 and rr == 2 and ea == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0:
            s_sig_atr_core.setdefault(bk, {})[f"sig_{sa}"] = r

        # Signal x Exit ATR under atr_buf_and_trail
        if cat == "all_ordinary_equity" and tmpl == "atr_buf_and_trail" and ll == 2 and rr == 2 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0:
            if ea == 14:
                s_sig_atr_atrtmpl.setdefault(bk, {})[f"sig_{sa}"] = r
            if sa == 14:
                s_exit_atr_atrtmpl.setdefault(bk, {})[f"exit_{ea}"] = r
            q_sig_x_exit.setdefault(bk, {})[(f"sig_{sa}", f"exit_{ea}")] = r

        # E5 exit ATR splits
        if cat == "all_ordinary_equity" and ll == 2 and rr == 2 and sa == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0:
            if tmpl == "atr_buf_only":
                s_exit_atr_buf_only.setdefault(bk, {})[f"exit_{ea}"] = r
            elif tmpl == "atr_trail_only":
                s_exit_atr_trail_only.setdefault(bk, {})[f"exit_{ea}"] = r

        # Swing x Signal ATR DiD
        if cat == "all_ordinary_equity" and tmpl == "core_no_atr_exit" and ea == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0 and strat in SWING_DEPENDENT_FAMILIES:
            q_swing_x_sig.setdefault(bk, {})[(sw_lbl, f"sig_{sa}")] = r

        # BE / volume / acceleration / stop_profile inside partial-exit template
        if cat == "all_ordinary_equity" and tmpl == "be_partial_15_30" and ll == 2 and rr == 2 and sa == 14 and ea == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0:
            s_be_by_stop.setdefault(bk + (sp_name,), {})[be_arm] = r
            s_stop_by_be.setdefault(bk + (be_arm,), {})[sp_name] = r
            bm = int(r["be_mode"])
            bv = round(float(r["be_volume"]), 2)
            spd_tag = "fast" if int(r["be_speed"]) > 0 else "s0"
            bc = int(r["be_candle"])
            bo = round(float(r["be_offset"]), 2)
            if bm == 2 and bc == 0 and bo == 0.0:
                q_vol_x_spd.setdefault(bk + (sp_name,), {})[(f"v{bv}", spd_tag)] = r
                q_vol_x_stop.setdefault(bk + (spd_tag,), {})[(f"v{bv}", sp_name)] = r
                q_spd_x_stop.setdefault(bk + (f"v{bv}",), {})[(spd_tag, sp_name)] = r
            if bm == 2 and spd_tag == "s0" and bo == 0.0 and sp_name == "base":
                q_candle_x_vol.setdefault(bk, {})[(f"c{bc}", f"v{bv}")] = r

        # Cost / Regime / Adverse sessions gates
        if cat == "all_ordinary_equity" and tmpl == "core_no_atr_exit" and ll == 2 and rr == 2 and sa == 14 and ea == 14:
            if mcr == 0.0 and adv == 0:
                s_reg_gate.setdefault(bk, {})[g_lbl] = r
            if g_lbl == "reg_none" and adv == 0:
                s_cost_gate.setdefault(bk, {})[f"mcr_{mcr}"] = r
            if mcr == 0.0:
                s_adv_sess.setdefault(bk + (g_lbl,), {})[f"adv_{adv}"] = r
            if adv == 0 and mcr in (0.0, 0.35):
                q_cost_x_reg.setdefault(bk, {})[(f"mcr_{mcr}", g_lbl)] = r

        # Participation sensitivity (remove participation idx 8 from bk)
        if cat == "all_ordinary_equity" and tmpl == "core_no_atr_exit" and ll == 2 and rr == 2 and sa == 14 and ea == 14 and g_lbl == "reg_none" and mcr == 0.0 and adv == 0:
            pk = bk[:8]
            s_part.setdefault(pk, {})[f"part_{bk[8]}"] = r

    # Emit main effect tables (separate core balanced grids from expansion grids
    # so optional E1/E5 waves never shrink complete balanced support of core contrasts).
    _emit_family_contrasts("I1a_swing_core", "2L2R", s_swing, ("1L1R", "2L1R", "2L2R", "3L3R"))
    _emit_family_contrasts("I1a_swing_expanded", "2L2R", s_swing, ("1L1R", "1L2R", "2L1R", "2L2R", "2L3R", "3L2R", "3L3R"))
    _emit_family_contrasts("I1b_signal_atr_core_grid", "sig_14", s_sig_atr_core, ("sig_7", "sig_14", "sig_21"))
    _emit_family_contrasts("I1b_signal_atr_exp_grid", "sig_14", s_sig_atr_core, ("sig_7", "sig_10", "sig_14", "sig_21", "sig_28"))
    _emit_family_contrasts("I1b_signal_atr_in_atrtmpl_core", "sig_14", s_sig_atr_atrtmpl, ("sig_7", "sig_14", "sig_21"))
    _emit_family_contrasts("I1b_signal_atr_in_atrtmpl_exp", "sig_14", s_sig_atr_atrtmpl, ("sig_7", "sig_10", "sig_14", "sig_21", "sig_28"))
    _emit_family_contrasts("I1b_exit_atr_in_atrtmpl_core", "exit_14", s_exit_atr_atrtmpl, ("exit_7", "exit_14", "exit_21"))
    _emit_family_contrasts("I1b_exit_atr_in_atrtmpl_exp", "exit_14", s_exit_atr_atrtmpl, ("exit_7", "exit_10", "exit_14", "exit_21", "exit_28"))
    _emit_family_contrasts("E5_exit_atr_buf_only", "exit_14", s_exit_atr_buf_only, ("exit_7", "exit_14", "exit_21"))
    _emit_family_contrasts("E5_exit_atr_trail_only", "exit_14", s_exit_atr_trail_only, ("exit_7", "exit_14", "exit_21"))
    _emit_family_contrasts("I2_be_arm_core_matched_stop", "be0_none", s_be_by_stop, tuple(a[0] for a in BE_ARMS_CORE))
    _emit_family_contrasts("I2_be_arm_candle_matched_stop", "be0_none", s_be_by_stop, ("be0_none",) + tuple(a[0] for a in BE_ARMS_EXPANDED_CANDLE))
    _emit_family_contrasts("I2_stop_size_matched_be", "base", s_stop_by_be, ("tight", "base", "wide_buf"))
    _emit_family_contrasts("I3_regime_gate", "reg_none", s_reg_gate, tuple(GATE_DEFS.keys()))
    _emit_family_contrasts("I3_max_cost_r_gate", "mcr_0.0", s_cost_gate, ("mcr_0.0", "mcr_0.25", "mcr_0.35", "mcr_0.5"))
    _emit_family_contrasts("I3_adverse_market_sessions", "adv_0", s_adv_sess, ("adv_0", "adv_3", "adv_5"))
    _emit_family_contrasts("I3_participation_cap", "part_0.01", s_part, ("part_0.005", "part_0.01", "part_0.02"))

    # Emit 2x2 DiD interactions on complete 4-corner support
    def _emit_did_family(
        name: str,
        quad_map: Dict[Tuple[Any, ...], Dict[Tuple[str, str], sqlite3.Row]],
        ref_a: str,
        ref_b: str,
        a_levels: Sequence[str],
        b_levels: Sequence[str],
    ) -> None:
        by_sc: Dict[Tuple[str, float], List[Dict[Tuple[str, str], sqlite3.Row]]] = {}
        for sk, cell_map in quad_map.items():
            by_sc.setdefault((str(sk[6]), float(sk[7])), []).append(cell_map)
        for (split, bps), maps in sorted(by_sc.items()):
            for a_lv in a_levels:
                if a_lv == ref_a:
                    continue
                for b_lv in b_levels:
                    if b_lv == ref_b:
                        continue
                    did_r: List[float] = []
                    did_sh: List[float] = []
                    did_dd: List[float] = []
                    did_tr: List[float] = []
                    n_nz = 0
                    n_exp = 0
                    for m in maps:
                        has_any = any(k in m for k in ((ref_a, ref_b), (a_lv, ref_b), (ref_a, b_lv), (a_lv, b_lv)))
                        if not has_any:
                            continue
                        n_exp += 1
                        if not all(k in m for k in ((ref_a, ref_b), (a_lv, ref_b), (ref_a, b_lv), (a_lv, b_lv))):
                            continue
                        r00, ra0, r0b, rab = m[(ref_a, ref_b)], m[(a_lv, ref_b)], m[(ref_a, b_lv)], m[(a_lv, b_lv)]
                        val_r = (float(rab["net_return_pct"] or 0.0) - float(ra0["net_return_pct"] or 0.0)) - (
                            float(r0b["net_return_pct"] or 0.0) - float(r00["net_return_pct"] or 0.0)
                        )
                        val_sh = None
                        if (
                            rab["annualized_sharpe"] is not None
                            and ra0["annualized_sharpe"] is not None
                            and r0b["annualized_sharpe"] is not None
                            and r00["annualized_sharpe"] is not None
                        ):
                            val_sh = (float(rab["annualized_sharpe"]) - float(ra0["annualized_sharpe"])) - (
                                float(r0b["annualized_sharpe"]) - float(r00["annualized_sharpe"])
                            )
                        val_dd = (float(rab["max_drawdown_pct"] or 0.0) - float(ra0["max_drawdown_pct"] or 0.0)) - (
                            float(r0b["max_drawdown_pct"] or 0.0) - float(r00["max_drawdown_pct"] or 0.0)
                        )
                        val_tr = float((int(rab["trades"] or 0) - int(ra0["trades"] or 0)) - (int(r0b["trades"] or 0) - int(r00["trades"] or 0)))
                        did_r.append(val_r)
                        if val_sh is not None:
                            did_sh.append(val_sh)
                        did_dd.append(val_dd)
                        did_tr.append(val_tr)
                        if abs(val_r) > 1e-12 or abs(val_tr) > 0:
                            n_nz += 1
                    if not did_r:
                        continue
                    int_out.append({
                        "interaction_name": name,
                        "sample_split": split,
                        "cost_bps": float(bps),
                        "corner_a": a_lv,
                        "corner_b": b_lv,
                        "ref_a": ref_a,
                        "ref_b": ref_b,
                        "n_complete_quads": len(did_r),
                        "n_incomplete_quads": max(0, n_exp - len(did_r)),
                        "n_non_zero_quads": n_nz,
                        "mean_did_ret_pct": _mean_or_none(did_r),
                        "median_did_ret_pct": _median_or_none(did_r),
                        "iqr_did_ret_pct": _iqr_or_none(did_r),
                        "mean_did_sharpe": _mean_or_none(did_sh),
                        "mean_did_max_dd_pct": _mean_or_none(did_dd),
                        "mean_did_trades": _mean_or_none(did_tr),
                        "pos_quad_share_pct": 100.0 * sum(1 for x in did_r if x > 0.0) / len(did_r),
                    })

    _emit_did_family("signal_atr_x_exit_atr", q_sig_x_exit, "sig_14", "exit_14", ("sig_7", "sig_10", "sig_21", "sig_28"), ("exit_7", "exit_10", "exit_21", "exit_28"))
    _emit_did_family("swing_x_signal_atr", q_swing_x_sig, "2L2R", "sig_14", ("1L1R", "3L3R"), ("sig_7", "sig_21"))
    _emit_did_family("be_volume_x_be_speed", q_vol_x_spd, "v0.0", "s0", ("v1.2", "v1.5"), ("fast",))
    _emit_did_family("be_volume_x_stop_size", q_vol_x_stop, "v0.0", "base", ("v1.2", "v1.5"), ("tight", "wide_buf"))
    _emit_did_family("be_speed_x_stop_size", q_spd_x_stop, "s0", "base", ("fast",), ("tight", "wide_buf"))
    _emit_did_family("max_cost_r_x_regime", q_cost_x_reg, "mcr_0.0", "reg_none", ("mcr_0.35",), ("reg_bull", "reg_dd10", "reg_br40", "reg_bull_dd10_br40"))
    _emit_did_family("be_candle_x_be_volume", q_candle_x_vol, "c0", "v0.0", ("c1",), ("v1.2",))

    return eff_out, int_out


# ---------------------------------------------------------------------------
# Panel loader helper
# ---------------------------------------------------------------------------

def _load_panel_context_safe(
    wide_run: Any,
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
    cohort_cache_mb: int,
    db: InteractionDB,
    warnings: List[str],
) -> Optional[Any]:
    try:
        panel = data_mod.load_panel(data_dir, cache_dir, int(year), str(tf), cohort="all", min_etf_sessions=0)
    except Exception as exc:
        msg = f"load_panel({year}, {tf}) failed: {type(exc).__name__}: {exc}"
        if msg not in warnings:
            warnings.append(msg)
        print(f"[warn] {msg}", flush=True)
        return None
    if panel is None:
        return None
    try:
        ctx = wide_run.PanelContext(
            year=year,
            tf=tf,
            panel=panel,
            signals_mod=signals_mod,
            cap_map=cap_map,
            cap_available=cap_available,
            ind_map=ind_map,
            ind_available=ind_available,
            max_cache_bytes=cohort_cache_mb * 1024 * 1024,
        )
    except Exception as exc:
        msg = f"PanelContext({year}, {tf}) failed: {type(exc).__name__}: {exc}"
        if msg not in warnings:
            warnings.append(msg)
        print(f"[warn] {msg}\n{traceback.format_exc()}", flush=True)
        return None
    del panel
    gc.collect()
    db.upsert_panel_stats(ctx.stats_row)
    db.upsert_cohorts(ctx.cohort_rows_for_db())
    for w in ctx.warnings:
        if w not in warnings:
            warnings.append(w)
    return ctx


# ---------------------------------------------------------------------------
# Exporters: CSV tables, progress.json, compact report_interactions.md
# ---------------------------------------------------------------------------

def _export_csv(db: InteractionDB, path: Path, sql: str, params: Sequence[Any] = ()) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = db.conn.execute(sql, params)
    cols = [d[0] for d in cur.description] if cur.description else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    cnt = 0
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for row in cur:
            w.writerow(list(row))
            cnt += 1
    os.replace(tmp, path)
    return cnt


def _write_all_tables(db: InteractionDB, base_dir: Path) -> Dict[str, int]:
    tdir = base_dir / "tables"
    return {
        "evaluations": _export_csv(
            db, tdir / "evaluations.csv",
            "SELECT sim_id,config_id,block,wave,tier,strategy,family_status,year,fold_role,tf,sleeve,"
            "side_label,category,cohort_group,cost_bps,participation,entry_policy,swing_label,"
            "signal_atr_period,exit_atr_period,atr_scope,atr_template,be_arm,be_mode,be_speed,"
            "be_volume,be_offset,be_candle,stop_profile,gate_label,max_cost_r,adverse_market_sessions,"
            "status,stock_count,signal_count_long,signal_count_short,signal_fingerprint,"
            "net_return_pct,cagr_pct,max_drawdown_pct,trades,win_rate_pct,profit_factor,pf_infinite,"
            "total_fees,charges_pct_cap,annualized_sharpe,sortino,calmar,bench_ret_pct,excess_vs_bench_pct,"
            "limitations,error_msg,runtime_ms FROM evaluations "
            "ORDER BY block,strategy,tf,sleeve,side_mode,year,cost_bps",
        ),
        "matched_effects": _export_csv(
            db, tdir / "matched_effects.csv",
            "SELECT * FROM matched_effects ORDER BY sample_split,cost_bps,estimator_family,support_mode,treatment_level",
        ),
        "matched_interactions": _export_csv(
            db, tdir / "matched_interactions.csv",
            "SELECT * FROM matched_interactions ORDER BY sample_split,cost_bps,interaction_name,corner_a,corner_b",
        ),
        "frozen_replay": _export_csv(
            db, tdir / "frozen_replay.csv",
            "SELECT fe.freeze_id,fe.entry_role,fe.block AS logical_group,fe.strategy,fe.sleeve,fe.tf,"
            "fe.side_mode,fe.swing_left,fe.swing_right,fe.signal_atr_period,fe.exit_atr_period,"
            "fe.atr_template,fe.be_arm,fe.stop_profile,fe.gate_label,fe.max_cost_r,"
            "fe.adverse_market_sessions,fe.selection_score,fe.sel_2023_ret,fe.sel_2024_ret,"
            "fe.sel_mean_sharpe,fe.sel_total_trades,e.year,e.fold_role,e.cost_bps,e.status,"
            "e.trades,e.net_return_pct,e.max_drawdown_pct,e.annualized_sharpe,e.total_fees,"
            "e.excess_vs_bench_pct FROM freeze_entries fe "
            "LEFT JOIN evaluations e ON e.config_id=fe.config_id AND e.category=fe.category "
            "ORDER BY fe.freeze_id,fe.strategy,fe.tf,fe.sleeve,fe.block,fe.entry_role,e.year,e.cost_bps",
        ),
        "parity_checks": _export_csv(db, tdir / "parity_checks.csv", "SELECT * FROM parity_checks ORDER BY year,tf"),
        "family_audit": _export_csv(db, tdir / "family_audit.csv", "SELECT * FROM family_audit ORDER BY tier,slug"),
        "panel_stats": _export_csv(db, tdir / "panel_stats.csv", "SELECT * FROM panel_stats ORDER BY year,tf"),
        "cohort_coverage": _export_csv(db, tdir / "cohort_coverage.csv", "SELECT * FROM cohorts ORDER BY year,tf,cohort_group,category"),
        "errors": _export_csv(
            db, tdir / "errors.csv",
            "SELECT block,wave,strategy,year,tf,sleeve,category,cost_bps,error_msg,created_utc "
            "FROM evaluations WHERE status='error' ORDER BY created_utc DESC",
        ),
    }


def _build_tested_untested_summary(db: InteractionDB, cap_available: bool) -> Dict[str, Any]:
    """Query DB directly so tested vs untested dimensions are strictly truthful."""
    def _vals(col: str) -> List[Any]:
        return [r[0] for r in db.conn.execute(f"SELECT DISTINCT {col} FROM evaluations WHERE status='ok' ORDER BY {col}").fetchall()]

    tested_tfs = _vals("tf")
    tested_years = _vals("year")
    tested_swings = _vals("swing_label")
    tested_sig_atrs = _vals("signal_atr_period")
    tested_exit_atrs = _vals("exit_atr_period")
    tested_atr_tmpls = _vals("atr_template")
    tested_be_arms = _vals("be_arm")
    tested_stop_profs = _vals("stop_profile")
    tested_gates = _vals("gate_label")
    tested_mcr = _vals("max_cost_r")
    tested_adv = _vals("adverse_market_sessions")
    tested_bps = _vals("cost_bps")
    tested_parts = _vals("participation")
    tested_sides = _vals("side_label")
    tested_tiers = _vals("tier")
    tested_cap_turn = [
        r[0] for r in db.conn.execute(
            "SELECT DISTINCT category FROM evaluations WHERE status='ok' AND cohort_group='cap_x_turnover' ORDER BY category"
        ).fetchall()
    ]
    n_fams_tested = int(db.conn.execute("SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE status='ok'").fetchone()[0])
    n_fams_swing = int(db.conn.execute("SELECT COUNT(DISTINCT strategy) FROM evaluations WHERE status='ok' AND (swing_left!=2 OR swing_right!=2)").fetchone()[0])

    all_tfs = {"1d", "2h", "1h", "1w"}
    all_swings = {_swing_label(l, r) for l, r in SWING_EXPANDED_SPECS}
    all_be_arms = {a[0] for a in (BE_ARMS_CORE + BE_ARMS_EXPANDED_CANDLE)}

    return {
        "tested": {
            "timeframes": tested_tfs,
            "years": tested_years,
            "tiers_touched": tested_tiers,
            "families_ok_count": n_fams_tested,
            "families_swing_varied_count": n_fams_swing,
            "swing_windows": tested_swings,
            "signal_atr_periods": tested_sig_atrs,
            "exit_atr_periods": tested_exit_atrs,
            "atr_templates": tested_atr_tmpls,
            "be_arms": tested_be_arms,
            "stop_profiles": tested_stop_profs,
            "regime_gates": tested_gates,
            "max_cost_r": tested_mcr,
            "adverse_market_sessions": tested_adv,
            "cost_bps": tested_bps,
            "participation_caps": tested_parts,
            "side_labels": tested_sides,
            "cap_x_turnover_cohorts": tested_cap_turn,
        },
        "untested_or_deferred": {
            "timeframes_not_run": sorted(all_tfs - set(tested_tfs)),
            "swing_windows_not_run": sorted(all_swings - set(tested_swings)),
            "signal_atr_not_run": sorted(set(SIGNAL_ATR_EXPANDED_PERIODS) - set(tested_sig_atrs)),
            "exit_atr_not_run": sorted(set(EXIT_ATR_EXPANDED_PERIODS) - set(tested_exit_atrs)),
            "atr_templates_not_run": sorted(set(ATR_TEMPLATES.keys()) - set(tested_atr_tmpls)),
            "be_arms_not_run": sorted(all_be_arms - set(tested_be_arms)),
            "cap_x_turnover_status": "tested" if tested_cap_turn else ("blocked_missing_cap_csv" if not cap_available else "deferred_time_budget"),
            "intraday_shorts_status": "tested" if ("long_short" in tested_sides) else "deferred_or_disabled",
            "held_or_invalid_fields": [d["dimension"] for d in HELD_AND_INVALID_DIMENSIONS],
            "not_in_scope_already_in_wide_run_stage_f": [
                "entry_expiry sweeps", "timeout sweeps", "tp1/tp2 grid sweeps",
                "slots/max_weight/risk/max_new_day sizing sweeps", "full industry_asof cohorts",
                "Stage B standalone liquidity/flag/ETF cohorts",
            ],
        },
    }


def _render_compact_md(
    wide_run: Any,
    db: InteractionDB,
    progress: Mapping[str, Any],
    tested_untested: Mapping[str, Any],
    final: bool = False,
) -> str:
    summ = db.status_summary()
    lines: List[str] = []
    hdr = "NSE Wide Interaction Study — FINAL Report" if final else "NSE Wide Interaction Study — Live Checkpoint"
    lines.append(f"# {hdr}")
    lines.append("")
    lines.append(
        f"- **Status**: `{progress.get('status')}` | **Stage**: `{progress.get('stage')}` | "
        f"**Version**: `{STUDY_VERSION}`"
    )
    lines.append(
        f"- **Runtime**: `{wide_run._fmt_num(progress.get('runtime_seconds', 0)/60.0, 1)} min` | "
        f"**Remaining**: `{wide_run._fmt_num(progress.get('remaining_seconds', 0)/60.0, 1)} min` | "
        f"**RSS**: `{wide_run._fmt_num(progress.get('memory_mb', 0), 0)} MB` | "
        f"**Workers**: `{progress.get('workers')}`"
    )
    lines.append(
        f"- **Evaluations**: `{summ['total_rows']}` total (`{summ['ok_count']}` ok, "
        f"`{summ['error_count']}` errors, `{summ['unique_configs_ok']}` unique ok configs, "
        f"`{summ['families_ok']}` families ok, `{summ['families_swing_varied']}` swing-varied)"
    )
    if summ["freezes"]:
        fz_s = ", ".join(f"`{f['freeze_id']}` ({f['n_entries']} entries, sha `{f['sha256'][:12]}`)" for f in summ["freezes"])
        lines.append(f"- **Freezes**: {fz_s}")
    lines.append(f"- **Neutral baseline parity checks passed**: `{summ['parity_checks_ok']}` panels")
    lines.append("")

    # Disclosures
    lines.append("## Disclosures & Methodology")
    lines.append("- **Discovery vs Replay**: `2023/2024` are independent chronological selection folds; `2025/2026` were previously examined locally (mechanical replay of SHA-256 frozen configs, NOT a new unseen holdout).")
    lines.append("- **Execution hygiene**: Age >= 60 sessions, strictly lagged `year-1` turnover sorting, long-only delivery/weekly, stop-first intrabar stops, next-bar open for `ep=3`, paired 5/10 bps + stress 15/20 bps, 1% vavg participation cap default, historical `lot_size` when present.")
    lines.append("- **Multiple testing & off-boarding**: Matched effect estimators pair exact identical strata (`fixed off-boarding`, zero imputation) and separate `pairwise_complete` vs `complete_support_all_levels`, `discovery` vs `replay`, and each `cost_bps`.")
    fee_ref = progress.get("fee_reference", {})
    if fee_ref:
        lines.append(f"- **NSE fee model (`calc_exec_fee`, 1L notional RT bps)**: `{json.dumps(fee_ref, sort_keys=True)}`")
    for w in progress.get("warnings", [])[:15]:
        lines.append(f"- **Warning**: {w}")
    lines.append("")

    # Tested vs Untested Dimensions
    t_info = tested_untested["tested"]
    u_info = tested_untested["untested_or_deferred"]
    lines.append("## Tested vs Untested / Deferred Dimensions")
    lines.append("")
    lines.append("| Category | Tested | Untested / Deferred |")
    lines.append("|---|---|---|")
    lines.append(f"| Timeframes | `{t_info['timeframes']}` | `{u_info['timeframes_not_run']}` |")
    lines.append(f"| Years / Sides | `{t_info['years']}` / `{t_info['side_labels']}` | intraday shorts: `{u_info['intraday_shorts_status']}` |")
    lines.append(f"| Families / Tiers | `{t_info['families_ok_count']}/37` (swing-varied: `{t_info['families_swing_varied_count']}/16`), tiers `{t_info['tiers_touched']}` | remaining families deferred if deadline hit |")
    lines.append(f"| Swing `(L,R)` | `{t_info['swing_windows']}` | `{u_info['swing_windows_not_run']}` |")
    lines.append(f"| Signal ATR | `{t_info['signal_atr_periods']}` | `{u_info['signal_atr_not_run']}` |")
    lines.append(f"| Exit ATR | `{t_info['exit_atr_periods']}` (`{t_info['atr_templates']}`) | `{u_info['exit_atr_not_run']}` (`{u_info['atr_templates_not_run']}`) |")
    lines.append(f"| BE / Vol / Accel / Stop | `{len(t_info['be_arms'])}` arms x `{t_info['stop_profiles']}` | `{u_info['be_arms_not_run']}` |")
    lines.append(f"| Cost / Regime Gates | gates=`{t_info['regime_gates']}`, `max_cost_r={t_info['max_cost_r']}`, `adv={t_info['adverse_market_sessions']}` | `max_breadth` deferred |")
    lines.append(f"| Costs / Participation | bps=`{t_info['cost_bps']}`, part=`{t_info['participation_caps']}` | `0` bps / uncapped omitted (unrealistic) |")
    lines.append(f"| Cap x Turnover | `{len(t_info['cap_x_turnover_cohorts'])}` cohorts | `{u_info['cap_x_turnover_status']}` |")
    lines.append("")

    # Compact held / invalid fields disclosure
    lines.append("### Held / Semantically Invalid Fields")
    lines.append("")
    lines.append("| Field | Held Value | Reason |")
    lines.append("|---|---|---|")
    for h in HELD_AND_INVALID_DIMENSIONS:
        lines.append(f"| `{h['dimension']}` | `{h['held_value']}` | {h['reason']} |")
    lines.append("")

    # Matched Main Effects (Discovery, 10 bps, complete_support_all_levels)
    me_rows = db.conn.execute(
        """
        SELECT estimator_family, treatment_level, reference_level,
               n_complete_strata, n_expected_strata, n_active_trade_strata, n_non_binding_strata,
               n_families_pos_ret, n_families_total, mean_delta_ret_pct, median_delta_ret_pct,
               mean_delta_sharpe, mean_delta_max_dd_pct, mean_delta_trades,
               fold_2023_mean_delta_ret, fold_2024_mean_delta_ret
        FROM matched_effects
        WHERE sample_split='discovery' AND cost_bps=10.0 AND support_mode='complete_support_all_levels'
        ORDER BY estimator_family, mean_delta_ret_pct DESC
        LIMIT 50
        """
    ).fetchall()
    if me_rows:
        lines.append("## Matched Main Effects (Discovery 2023/2024, 10 bps, Complete Balanced Support)")
        lines.append("")
        lines.append("| Family | Treat | Ref | Comp/Exp | Act | NonBind | Fam+ | Mean dRet% | Med dRet% | dSh | dDD% | dTr | 2023 dR | 2024 dR |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in me_rows:
            lines.append(
                f"| {r['estimator_family']} | `{r['treatment_level']}` | `{r['reference_level']}` | "
                f"{r['n_complete_strata']}/{r['n_expected_strata']} | {r['n_active_trade_strata']} | {r['n_non_binding_strata']} | "
                f"{r['n_families_pos_ret']}/{r['n_families_total']} | {wide_run._fmt_num(r['mean_delta_ret_pct'])} | "
                f"{wide_run._fmt_num(r['median_delta_ret_pct'])} | {wide_run._fmt_num(r['mean_delta_sharpe'], 3)} | "
                f"{wide_run._fmt_num(r['mean_delta_max_dd_pct'])} | {wide_run._fmt_num(r['mean_delta_trades'], 1)} | "
                f"{wide_run._fmt_num(r['fold_2023_mean_delta_ret'])} | {wide_run._fmt_num(r['fold_2024_mean_delta_ret'])} |"
            )
        lines.append("")

    # Matched 2x2 DiD Interactions (Discovery, 10 bps)
    mi_rows = db.conn.execute(
        """
        SELECT interaction_name, corner_a, corner_b, ref_a, ref_b,
               n_complete_quads, n_non_zero_quads, mean_did_ret_pct, median_did_ret_pct,
               mean_did_sharpe, mean_did_max_dd_pct, mean_did_trades, pos_quad_share_pct
        FROM matched_interactions
        WHERE sample_split='discovery' AND cost_bps=10.0
        ORDER BY interaction_name, ABS(COALESCE(mean_did_ret_pct, 0.0)) DESC
        LIMIT 40
        """
    ).fetchall()
    if mi_rows:
        lines.append("## Matched 2x2 DiD Interactions (Discovery 2023/2024, 10 bps)")
        lines.append("")
        lines.append("| Interaction | A vs RefA | B vs RefB | Quads (NZ) | Mean DiD% | Med DiD% | DiD Sh | DiD DD% | DiD Tr | Pos% |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in mi_rows:
            lines.append(
                f"| {r['interaction_name']} | `{r['corner_a']}/{r['ref_a']}` | `{r['corner_b']}/{r['ref_b']}` | "
                f"{r['n_complete_quads']} ({r['n_non_zero_quads']}) | {wide_run._fmt_num(r['mean_did_ret_pct'])} | "
                f"{wide_run._fmt_num(r['median_did_ret_pct'])} | {wide_run._fmt_num(r['mean_did_sharpe'], 3)} | "
                f"{wide_run._fmt_num(r['mean_did_max_dd_pct'])} | {wide_run._fmt_num(r['mean_did_trades'], 1)} | "
                f"{wide_run._fmt_num(r['pos_quad_share_pct'], 1)} |"
            )
        lines.append("")

    # Frozen Replay Summary (Winner - Baseline matched delta on 2025/2026 @ 10 bps & 15/20 bps)
    rep_rows = db.conn.execute(
        """
        SELECT w.strategy, w.tf, w.sleeve, w.block AS grp,
               w.swing_left || 'L' || w.swing_right || 'R' AS w_sw,
               w.signal_atr_period || '/' || w.exit_atr_period AS w_atr,
               w.be_arm AS w_be, w.stop_profile AS w_sp, w.gate_label AS w_gt, w.max_cost_r AS w_cr,
               MAX(CASE WHEN ew.year=2025 AND ew.cost_bps=10 THEN ew.net_return_pct END) -
                 MAX(CASE WHEN eb.year=2025 AND eb.cost_bps=10 THEN eb.net_return_pct END) AS d25_10,
               MAX(CASE WHEN ew.year=2026 AND ew.cost_bps=10 THEN ew.net_return_pct END) -
                 MAX(CASE WHEN eb.year=2026 AND eb.cost_bps=10 THEN eb.net_return_pct END) AS d26_10,
               MAX(CASE WHEN ew.year=2025 AND ew.cost_bps=20 THEN ew.net_return_pct END) -
                 MAX(CASE WHEN eb.year=2025 AND eb.cost_bps=20 THEN eb.net_return_pct END) AS d25_20,
               MAX(CASE WHEN ew.year=2025 AND ew.cost_bps=10 THEN ew.trades END) AS tr25
        FROM freeze_entries w
        JOIN freeze_entries b
          ON b.freeze_id=w.freeze_id AND b.block=w.block
         AND b.strategy=w.strategy AND b.sleeve=w.sleeve AND b.tf=w.tf AND b.side_mode=w.side_mode
         AND b.entry_role='baseline'
        LEFT JOIN evaluations ew ON ew.config_id=w.config_id AND ew.category=w.category AND ew.status='ok'
        LEFT JOIN evaluations eb ON eb.config_id=b.config_id AND eb.category=b.category AND eb.status='ok'
        WHERE w.entry_role='winner_rank1'
        GROUP BY w.freeze_id, w.block, w.strategy, w.tf, w.sleeve, w.side_mode
        HAVING d25_10 IS NOT NULL OR d26_10 IS NOT NULL
        ORDER BY (COALESCE(d25_10, 0.0) + COALESCE(d26_10, 0.0)) DESC
        LIMIT 30
        """
    ).fetchall()
    if rep_rows:
        lines.append("## Frozen Replay Matched Deltas (Winner - Baseline, 2025/2026 Previously Examined)")
        lines.append("")
        lines.append("| Strategy | TF | Block | Swing | Sig/Ext | BE / Stop | Gate / CostR | 2025 d@10% | 2026 d@10% | 2025 d@20% | Tr25 |")
        lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|")
        for r in rep_rows:
            lines.append(
                f"| {r['strategy']} | {r['tf']} | {r['grp']} | `{r['w_sw']}` | `{r['w_atr']}` | "
                f"`{r['w_be']}/{r['w_sp']}` | `{r['w_gt']}/{r['w_cr']}` | "
                f"{wide_run._fmt_num(r['d25_10'])} | {wide_run._fmt_num(r['d26_10'])} | "
                f"{wide_run._fmt_num(r['d25_20'])} | {int(r['tr25'] or 0)} |"
            )
        lines.append("")

    if summ["recent_errors"]:
        lines.append("## Recent Errors")
        for e in summ["recent_errors"]:
            lines.append(f"- `{e['strategy']}` {e['year']}/{e['tf']} `{e['block']}`: {e['error']}")
        lines.append("")

    return "\n".join(lines) + "\n"


def _write_progress_and_reports(
    wide_run: Any,
    db: InteractionDB,
    base_dir: Path,
    *,
    status: str,
    stage: str,
    start_utc: datetime,
    deadline_utc: datetime,
    workers: int,
    cap_available: bool,
    ind_available: bool,
    fee_reference: Mapping[str, float],
    warnings: List[str],
    freeze_shas: Mapping[str, str],
    stats_counter: Mapping[str, int],
    current: Any = None,
    write_report: bool = False,
    final: bool = False,
) -> None:
    now = wide_run._utc_now()
    summ = db.status_summary()
    tested_untested = _build_tested_untested_summary(db, cap_available)
    progress = {
        "version": STUDY_VERSION,
        "status": status,
        "stage": stage,
        "current": current if current is not None else {},
        "start_utc": wide_run._iso_utc(start_utc),
        "updated_utc": wide_run._iso_utc(now),
        "deadline_utc": wide_run._iso_utc(deadline_utc),
        "deadline_ist": wide_run._iso_ist(deadline_utc),
        "runtime_seconds": round((now - start_utc).total_seconds(), 2),
        "remaining_seconds": round((deadline_utc - now).total_seconds(), 2),
        "workers": int(workers),
        "memory_mb": round(wide_run._get_rss_mb(), 1),
        "completed": summ["total_rows"],
        "completed_ok": summ["ok_count"],
        "error_count": summ["error_count"],
        "skipped_resumed": int(stats_counter.get("skipped", 0)),
        "session_done": int(stats_counter.get("done", 0)),
        "by_status": summ["by_status"],
        "by_block": summ["by_block"],
        "by_tf_ok": summ["by_tf_ok"],
        "unique_configs_ok": summ["unique_configs_ok"],
        "parity_checks_ok": summ["parity_checks_ok"],
        "freeze_shas": dict(freeze_shas),
        "cap_csv_available": bool(cap_available),
        "industry_csv_available": bool(ind_available),
        "fee_reference": dict(fee_reference),
        "tested_untested": tested_untested,
        "warnings": warnings[-50:],
    }
    wide_run._atomic_write_json(base_dir / "progress.json", progress)
    if final or write_report:
        md = _render_compact_md(wide_run, db, progress, tested_untested, final=final)
        wide_run._atomic_write_text(base_dir / "report_live.md", md)
        if final:
            wide_run._atomic_write_text(base_dir / "report_interactions.md", md)


# ---------------------------------------------------------------------------
# Lightweight --status handler (no numba / repo imports)
# ---------------------------------------------------------------------------

def _resolve_status_only(base_dir: Path) -> int:
    prog_path = base_dir / "progress.json"
    db_path = base_dir / "interactions.sqlite"
    if not prog_path.exists() and not db_path.exists():
        print(f"No interaction study state found in {base_dir}")
        return 1
    if prog_path.exists():
        print(prog_path.read_text(encoding="utf-8"))
    if db_path.exists():
        db = InteractionDB(db_path)
        try:
            print("SQLite summary:", json.dumps(db.status_summary(), indent=2, sort_keys=True))
        finally:
            db.close()
    return 0


# ---------------------------------------------------------------------------
# Main pipeline orchestration
# ---------------------------------------------------------------------------

def _run_pipeline(args: argparse.Namespace) -> int:
    base_dir = _resolve_base_dir(args.out, bool(args.smoke))
    base_dir.mkdir(parents=True, exist_ok=True)
    run_cfg_path = base_dir / "run_config.json"

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    # Lazy imports: zero side effects at module import time.
    import indian_ict_wide_data as data_mod
    import indian_ict_wide_signals as signals_mod
    import indian_joint_engine as engine_mod
    import indian_ict_wide_run as wide_run

    # Verify exact partition of executable slugs across Tier 1/2/3.
    exec_set = set(signals_mod.EXECUTABLE_SLUGS)
    tier_union = set(TIER1_FAMILIES) | set(TIER2_FAMILIES) | set(TIER3_FAMILIES)
    if tier_union != exec_set:
        raise RuntimeError(
            f"Tier partition mismatch: missing={sorted(exec_set - tier_union)} extra={sorted(tier_union - exec_set)}"
        )

    start_utc = wide_run._utc_now()
    if args.deadline:
        deadline_utc = wide_run._parse_deadline_utc(args.deadline)
    elif run_cfg_path.exists():
        saved = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        dl_raw = saved.get("deadline_utc")
        if not dl_raw:
            raise ValueError(f"--deadline missing and {run_cfg_path} has no deadline_utc")
        deadline_utc = wide_run._parse_deadline_utc(dl_raw)
    elif args.smoke:
        deadline_utc = start_utc + timedelta(minutes=15)
    else:
        raise ValueError("--deadline UTC is required on initial non-smoke run.")

    total_budget_sec = max(0.0, (deadline_utc - start_utc).total_seconds())
    if args.smoke:
        replay_reserve_sec = 0.0
        final_reserve_sec = 0.0
    else:
        # Reserve enough tail budget to guarantee freeze + 2025/26 replay + CSV/MD export.
        replay_reserve_sec = min(1500.0, max(90.0, 0.18 * total_budget_sec))
        final_reserve_sec = min(240.0, max(30.0, 0.04 * total_budget_sec))

    years = tuple(int(x.strip()) for x in str(args.years).split(",") if x.strip())
    sel_years = tuple(y for y in years if y in wide_run.SELECTION_YEARS)
    val_years = tuple(y for y in years if y in (wide_run.VALIDATION_YEARS + wide_run.EXAMINED_LATEST_YEARS))
    all_tfs = tuple(x.strip().lower() for x in str(args.tfs).split(",") if x.strip())
    core_tfs = tuple(x.strip().lower() for x in str(args.core_tfs).split(",") if x.strip())

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    cap_csv = Path(args.cap_csv)
    ind_csv = Path(args.industry_csv)
    workers = max(1, int(args.workers))
    min_cohort_stocks = max(1, int(args.min_cohort_stocks))
    max_mem_mb = max(1024.0, float(args.max_mem_gb) * 1024.0)
    cohort_cache_mb = max(64, int(args.cohort_cache_mb))

    # Persist run config cleanly for resume.
    if not run_cfg_path.exists() or args.deadline:
        wide_run._atomic_write_json(run_cfg_path, {
            "study_version": STUDY_VERSION,
            "smoke": bool(args.smoke),
            "deadline_utc": wide_run._iso_utc(deadline_utc),
            "deadline_ist": wide_run._iso_ist(deadline_utc),
            "base_dir": str(base_dir),
            "data_dir": str(data_dir),
            "cache_dir": str(cache_dir),
            "cap_csv": str(cap_csv),
            "industry_csv": str(ind_csv),
            "years": list(years),
            "core_tfs": list(core_tfs),
            "all_tfs": list(all_tfs),
            "workers": workers,
            "max_mem_gb": float(args.max_mem_gb),
            "cohort_cache_mb": cohort_cache_mb,
            "script_sha256": wide_run._file_sha256(Path(__file__)),
            "updated_utc": wide_run._iso_utc(start_utc),
        })

    # Verify cache readiness WITHOUT mutating or locking cache unless --allow-prepare is set.
    manifest_path = cache_dir / data_mod.MANIFEST_FILENAME
    cache_ready = False
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            cache_ready = (man.get("schema_version") == data_mod.SCHEMA_VERSION)
        except Exception:
            cache_ready = False
    if not cache_ready:
        if args.allow_prepare:
            cache_dir.mkdir(parents=True, exist_ok=True)
            data_mod.prepare_raw(data_dir, cache_dir)
        else:
            raise RuntimeError(
                f"Prepared cache missing/stale at {cache_dir}. Pass --allow-prepare or point "
                "--cache-dir to output/indian_ict_overnight/cache once prepared (avoids lock contention)."
            )

    db = InteractionDB(base_dir / "interactions.sqlite")
    warnings: List[str] = []
    cap_map, cap_available, cap_w = wide_run._load_cap_csv(cap_csv)
    ind_map, ind_available, ind_w = wide_run._load_industry_csv(ind_csv)
    warnings.extend(cap_w)
    warnings.extend(ind_w)

    families: Dict[str, Mapping[str, Any]] = dict(signals_mod.FAMILIES)
    audit_rows: List[Dict[str, Any]] = []
    for slug, info in sorted(families.items()):
        meta = signals_mod.FAMILY_META.get(slug, {})
        audit_rows.append({
            "slug": slug,
            "name": str(info.get("name", slug)),
            "status": str(info.get("status", "unknown")).lower(),
            "tier": int(FAMILY_TIER.get(slug, 0)),
            "entry_policy": int(meta.get("entry_policy", -1)),
            "is_control": int(bool(meta.get("is_control", False))),
            "uses_stock_swings": int(slug in STOCK_SWING_FAMILIES),
            "uses_bench_swings": int(slug in BENCH_SWING_FAMILIES),
            "styles_json": json.dumps(list(info.get("styles", [])), ensure_ascii=True),
            "limitations": str(info.get("limitations", "")),
        })
    db.upsert_family_audit(audit_rows)

    fee_reference = _compute_fee_reference(engine_mod)
    db.set_meta("study_version", STUDY_VERSION)
    db.set_meta("deadline_utc", wide_run._iso_utc(deadline_utc))
    db.set_meta("cache_dir", str(cache_dir))
    db.set_meta("cap_csv_available", cap_available)
    db.set_meta("industry_csv_available", ind_available)
    db.set_meta("fee_reference", fee_reference)
    db.set_meta("script_sha256", wide_run._file_sha256(Path(__file__)))
    db.set_meta("dep_sha256", {
        "wide_data": wide_run._file_sha256(Path(data_mod.__file__)),
        "wide_signals": wide_run._file_sha256(Path(signals_mod.__file__)),
        "joint_engine": wide_run._file_sha256(Path(engine_mod.__file__)),
        "wide_run": wide_run._file_sha256(Path(wide_run.__file__)),
    })

    stats_counter = {"done": 0, "errors": 0, "skipped": 0}
    freeze_shas: Dict[str, str] = {}
    last_prog_ts = [0.0]
    last_rep_ts = [0.0]
    cur_stage = ["jit_warmup"]

    def _ckpt(desc: str, force: bool = False, write_rep: bool = False) -> None:
        mono = time.monotonic()
        if not force and (mono - last_prog_ts[0]) < 5.0:
            return
        last_prog_ts[0] = mono
        do_rep = write_rep or force or (mono - last_rep_ts[0]) >= 60.0
        if do_rep:
            last_rep_ts[0] = mono
        _write_progress_and_reports(
            wide_run, db, base_dir,
            status="running", stage=cur_stage[0],
            start_utc=start_utc, deadline_utc=deadline_utc, workers=workers,
            cap_available=cap_available, ind_available=ind_available,
            fee_reference=fee_reference, warnings=warnings,
            freeze_shas=freeze_shas, stats_counter=stats_counter,
            current={"task": desc}, write_report=do_rep,
        )

    _ckpt("jit_warmup", force=True)
    _warmup_interactions_engine(wide_run, engine_mod)
    done_ids = db.load_done_ids(retry_errors=bool(args.retry_errors))
    parity_verified: set = set()
    panels_loaded_any = int(db.conn.execute("SELECT COUNT(*) FROM panel_stats").fetchone()[0]) > 0

    freeze_v1_path = base_dir / "interactions_freeze.json"
    freeze_v2_path = base_dir / "interactions_freeze_expanded.json"
    for f_id, fp in (("freeze_v1", freeze_v1_path), ("freeze_v2_expanded", freeze_v2_path)):
        if fp.exists():
            freeze_shas[f_id] = _verify_freeze_file(wide_run, fp)

    def _run_wave_panels(
        wave_name: str,
        wave_tfs: Sequence[str],
        wave_years: Sequence[int],
        slugs: Sequence[str],
        reserve_sec: float,
        ignore_dl: bool = False,
        **plan_kwargs: Any,
    ) -> bool:
        nonlocal panels_loaded_any
        cur_stage[0] = wave_name
        _ckpt(wave_name, force=True)
        stopped_w = False
        for tf in wave_tfs:
            if stopped_w:
                break
            for yr in wave_years:
                if STOP_EVENT.is_set() or (not ignore_dl and (deadline_utc - wide_run._utc_now()).total_seconds() <= reserve_sec):
                    stopped_w = True
                    break
                ctx = _load_panel_context_safe(
                    wide_run, data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                    cap_map, cap_available, ind_map, ind_available, cohort_cache_mb,
                    db, warnings,
                )
                if ctx is None:
                    continue
                panels_loaded_any = True

                # Verify neutral baseline parity once per (yr, tf) panel in process
                if (yr, tf) not in parity_verified:
                    prow = _verify_neutral_baseline_parity(wide_run, signals_mod, ctx)
                    db.upsert_parity(prow)
                    parity_verified.add((yr, tf))

                cap_turn_cats: List[str] = []
                if plan_kwargs.get("include_e6_cap_turn"):
                    cap_turn_cats = _register_cap_turnover_cohorts(wide_run, ctx, cap_available, min_cohort_stocks)
                    if cap_turn_cats:
                        db.upsert_cohorts(ctx.cohort_rows_for_db())
                    elif not cap_available:
                        sid_m = wide_run._sha256_text(f"miss_cap_turn|{wave_name}|{yr}|{tf}")[:32]
                        if sid_m not in done_ids:
                            db.insert_evaluations([_base_eval_row(
                                wide_run, sim_id=sid_m, config_id="blocked_missing_metadata",
                                block="E6_cap_x_turnover", wave=wave_name, tier=1,
                                strategy="ALL", family_status="meta", profile=0,
                                year=yr, tf=tf, sleeve="delivery" if tf in ("1d", "2h", "1h") else "weekly",
                                side_mode=0, category="x_cap_x_turnover_missing",
                                cohort_group="cap_x_turnover", descriptive_only=0,
                                cost_bps=10.0, participation=wide_run.DEFAULT_PARTICIPATION,
                                entry_policy=0, swing_left=2, swing_right=2,
                                signal_atr_period=14, exit_atr_period=14,
                                atr_template="core_no_atr_exit", be_arm="be0_none",
                                stop_profile="base", gate_label="reg_none",
                                max_cost_r=0.0, adverse_market_sessions=0, held_sig="missing_cap_csv",
                                status="blocked_missing_metadata", stock_count=0,
                                params_no_univ={}, limitations="metadata/cap.csv unavailable for overlapping cap x turnover",
                            )])
                            done_ids.add(sid_m)

                exit_atr_store = ExitATRStore(ctx)
                plan = _plan_wave_for_panel(
                    wide_run, ctx, families, slugs, wave_name,
                    cap_turn_cats=cap_turn_cats,
                    min_cohort_stocks=min_cohort_stocks,
                    **plan_kwargs,
                )
                stopped_w = _run_plan_on_panel(
                    wide_run, signals_mod, engine_mod, executor, ctx, exit_atr_store,
                    plan, db, done_ids, max_mem_mb, stats_counter, _ckpt,
                    deadline_utc, reserve_sec, ignore_deadline=ignore_dl,
                )
                exit_atr_store.clear()
                ctx.clear_cohort_cache()
                del exit_atr_store, ctx
                gc.collect()
        return stopped_w

    with ThreadPoolExecutor(max_workers=workers) as executor:
        if args.smoke:
            # Fast end-to-end smoke: 3 families on 1d discovery (2023/2024) + freeze + 2025 replay
            smoke_sel = tuple(y for y in (2023, 2024) if y in years) or years[:1]
            smoke_val = tuple(y for y in (2025,) if y in years)
            _run_wave_panels(
                "SMOKE_core", ("1d",), smoke_sel, SMOKE_FAMILIES,
                reserve_sec=0.0, ignore_dl=True,
                swing_specs=((1, 1), (2, 2)),
                sig_atrs=(7, 14),
                exit_atrs=(7, 14),
                include_i1_swing_atr=True,
                include_i1c_corners=True,
                include_i2_be=True,
                be_arms=(
                    BE_ARMS_CORE[0], BE_ARMS_CORE[1], BE_ARMS_CORE[3],
                    BE_ARMS_CORE[4], BE_ARMS_CORE[6], BE_ARMS_CORE[7],
                ),
                include_i3_gates=True,
                include_e5_split=False,
                include_e6_cap_turn=False,
                include_intraday_shorts=False,
                only_shorts=False,
                smoke=True,
            )
            cur_stage[0] = "SMOKE_freeze_replay"
            fz_obj, fz_sha = _build_or_load_freeze(wide_run, db, freeze_v1_path, "smoke_freeze_v1")
            if fz_obj:
                freeze_shas["smoke_freeze_v1"] = fz_sha
                if smoke_val:
                    _replay_freeze_on_years(
                        wide_run, data_mod, signals_mod, engine_mod, executor,
                        fz_obj, fz_sha, smoke_val, db, done_ids, data_dir, cache_dir,
                        cap_map, cap_available, ind_map, ind_available,
                        cohort_cache_mb, max_mem_mb, stats_counter, _ckpt,
                        deadline_utc, 0.0, warnings, ignore_deadline=True,
                    )
            stopped_final = False
        else:
            # ===============================================================
            # CORE DISCOVERY (Tier 1, daily/2h first -> completes in ~5-10 min!)
            # ===============================================================
            stopped = False
            if sel_years:
                stopped = _run_wave_panels(
                    "CORE_T1_I1_swing_atr", core_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=SWING_CORE_SPECS,
                    sig_atrs=SIGNAL_ATR_CORE_PERIODS,
                    exit_atrs=EXIT_ATR_CORE_PERIODS,
                    include_i1_swing_atr=True,
                    include_i1c_corners=True,
                    include_i2_be=False,
                    be_arms=(),
                    include_i3_gates=False,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )
            if not stopped and sel_years:
                stopped = _run_wave_panels(
                    "CORE_T1_I2_be_vol_accel_stop", core_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=(SWING_NEUTRAL,),
                    sig_atrs=(ATR_NEUTRAL,),
                    exit_atrs=(ATR_NEUTRAL,),
                    include_i1_swing_atr=False,
                    include_i1c_corners=False,
                    include_i2_be=True,
                    be_arms=BE_ARMS_CORE,
                    include_i3_gates=False,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )
            if not stopped and sel_years:
                stopped = _run_wave_panels(
                    "CORE_T1_I3_cost_regime_gates", core_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=(SWING_NEUTRAL,),
                    sig_atrs=(ATR_NEUTRAL,),
                    exit_atrs=(ATR_NEUTRAL,),
                    include_i1_swing_atr=False,
                    include_i1c_corners=False,
                    include_i2_be=False,
                    be_arms=(),
                    include_i3_gates=True,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # ===============================================================
            # FREEZE V1 + 2025/2026 REPLAY V1 IMMEDIATELY AFTER CORE
            # Guarantees a complete, checksummed discovery + replay deliverable!
            # ===============================================================
            v1_keys: set = set()
            if sel_years and not STOP_EVENT.is_set() and (deadline_utc - wide_run._utc_now()).total_seconds() > final_reserve_sec:
                cur_stage[0] = "FREEZE_V1_and_REPLAY"
                _ckpt("freeze_v1_and_replay", force=True, write_rep=True)
                fz_v1, sha_v1 = _build_or_load_freeze(wide_run, db, freeze_v1_path, "freeze_v1")
                if fz_v1:
                    freeze_shas["freeze_v1"] = sha_v1
                    db.set_meta("freeze_v1_sha256", sha_v1)
                    for e in fz_v1.get("entries", []):
                        v1_keys.add((e["strategy"], e["sleeve"], e["tf"], int(e["side_mode"]), e["logical_group"]))
                    if val_years:
                        _replay_freeze_on_years(
                            wide_run, data_mod, signals_mod, engine_mod, executor,
                            fz_v1, sha_v1, val_years, db, done_ids, data_dir, cache_dir,
                            cap_map, cap_available, ind_map, ind_available,
                            cohort_cache_mb, max_mem_mb, stats_counter, _ckpt,
                            deadline_utc, final_reserve_sec, warnings,
                        )
                eff_r, int_r = _compute_matched_effects_and_interactions(db)
                db.replace_matched_tables(eff_r, int_r)
                _write_all_tables(db, base_dir)
                _ckpt("core_replay_checkpoint", force=True, write_rep=True)

            # ===============================================================
            # EXPANSION WAVES (only while budget > replay_reserve_sec)
            # ===============================================================
            exp_stopped = STOP_EVENT.is_set() or (deadline_utc - wide_run._utc_now()).total_seconds() <= replay_reserve_sec
            other_tfs = tuple(t for t in all_tfs if t not in core_tfs)

            # Wave E1: Asymmetric swing flanks + expanded ATR (10, 28) on Tier 1 core TFs
            if not exp_stopped and sel_years:
                exp_stopped = _run_wave_panels(
                    "EXP_E1_T1_asymm_swings_atr", core_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=SWING_EXPANDED_SPECS,
                    sig_atrs=SIGNAL_ATR_EXPANDED_PERIODS,
                    exit_atrs=EXIT_ATR_EXPANDED_PERIODS,
                    include_i1_swing_atr=True,
                    include_i1c_corners=False,
                    include_i2_be=False,
                    be_arms=(),
                    include_i3_gates=False,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E2: Tier 2 (all remaining 7 swing-dependent + 4 non-swing) on core TFs
            if not exp_stopped and sel_years:
                exp_stopped = _run_wave_panels(
                    "EXP_E2_T2_core_tfs", core_tfs, sel_years, TIER2_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=SWING_CORE_SPECS,
                    sig_atrs=SIGNAL_ATR_CORE_PERIODS,
                    exit_atrs=EXIT_ATR_CORE_PERIODS,
                    include_i1_swing_atr=True,
                    include_i1c_corners=True,
                    include_i2_be=True,
                    be_arms=BE_ARMS_CORE,
                    include_i3_gates=True,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E3: Tier 3 (remaining 14 families -> 37/37 complete!) on core TFs
            if not exp_stopped and sel_years:
                exp_stopped = _run_wave_panels(
                    "EXP_E3_T3_core_tfs", core_tfs, sel_years, TIER3_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=(SWING_NEUTRAL,),
                    sig_atrs=SIGNAL_ATR_CORE_PERIODS,
                    exit_atrs=EXIT_ATR_CORE_PERIODS,
                    include_i1_swing_atr=True,
                    include_i1c_corners=False,
                    include_i2_be=True,
                    be_arms=BE_ARMS_CORE,
                    include_i3_gates=True,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E4: Remaining timeframes (1h, then 1w) starting with Tier 1 -> 2 -> 3
            for tier_lbl, tier_slugs in (("T1", TIER1_FAMILIES), ("T2", TIER2_FAMILIES), ("T3", TIER3_FAMILIES)):
                if exp_stopped or not other_tfs or not sel_years:
                    break
                exp_stopped = _run_wave_panels(
                    f"EXP_E4_{tier_lbl}_other_tfs", other_tfs, sel_years, tier_slugs,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=SWING_CORE_SPECS,
                    sig_atrs=SIGNAL_ATR_CORE_PERIODS,
                    exit_atrs=EXIT_ATR_CORE_PERIODS,
                    include_i1_swing_atr=True,
                    include_i1c_corners=(tier_lbl == "T1"),
                    include_i2_be=True,
                    be_arms=BE_ARMS_CORE,
                    include_i3_gates=True,
                    include_e5_split=False,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E5: Separate ATR buffer-only vs trail-only + BE candle/offset
            if not exp_stopped and sel_years:
                exp_stopped = _run_wave_panels(
                    "EXP_E5_atr_split_be_candle", core_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=(SWING_NEUTRAL,),
                    sig_atrs=(ATR_NEUTRAL,),
                    exit_atrs=(7, 14, 21),
                    include_i1_swing_atr=False,
                    include_i1c_corners=False,
                    include_i2_be=True,
                    be_arms=BE_ARMS_EXPANDED_CANDLE,
                    include_i3_gates=False,
                    include_e5_split=True,
                    include_e6_cap_turn=False,
                    include_intraday_shorts=bool(args.include_intraday_shorts),
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E6: Optional overlapping AMFI cap x prior-turnover stratification
            if not exp_stopped and sel_years:
                exp_stopped = _run_wave_panels(
                    "EXP_E6_cap_x_turnover", all_tfs, sel_years, TIER1_FAMILIES,
                    reserve_sec=replay_reserve_sec,
                    swing_specs=(SWING_NEUTRAL,),
                    sig_atrs=(ATR_NEUTRAL,),
                    exit_atrs=(ATR_NEUTRAL,),
                    include_i1_swing_atr=False,
                    include_i1c_corners=False,
                    include_i2_be=False,
                    be_arms=(),
                    include_i3_gates=False,
                    include_e5_split=False,
                    include_e6_cap_turn=True,
                    include_intraday_shorts=False,
                    only_shorts=False,
                    smoke=False,
                )

            # Wave E7: Optional intraday long+short theoretical interaction check
            if not exp_stopped and sel_years and not args.no_intraday_shorts:
                intra_tfs = tuple(t for t in all_tfs if t in ("2h", "1h"))
                if intra_tfs:
                    exp_stopped = _run_wave_panels(
                        "EXP_E7_intraday_ls_theoretical", intra_tfs, sel_years, TIER1_FAMILIES,
                        reserve_sec=replay_reserve_sec,
                        swing_specs=SWING_CORE_SPECS,
                        sig_atrs=SIGNAL_ATR_CORE_PERIODS,
                        exit_atrs=EXIT_ATR_CORE_PERIODS,
                        include_i1_swing_atr=True,
                        include_i1c_corners=False,
                        include_i2_be=True,
                        be_arms=BE_ARMS_CORE,
                        include_i3_gates=True,
                        include_e5_split=False,
                        include_e6_cap_turn=False,
                        include_intraday_shorts=True,
                        only_shorts=True,
                        smoke=False,
                    )

            # Separate immutable freeze_v2_expanded strictly for newly added keys (never mutates freeze_v1!)
            if sel_years and not STOP_EVENT.is_set() and (deadline_utc - wide_run._utc_now()).total_seconds() > final_reserve_sec:
                cur_stage[0] = "FREEZE_V2_EXPANDED_and_REPLAY"
                fz_v2, sha_v2 = _build_or_load_freeze(
                    wide_run, db, freeze_v2_path, "freeze_v2_expanded",
                    exclude_config_keys=v1_keys if v1_keys else None,
                )
                if fz_v2 and fz_v2.get("n_entries", 0) > 0:
                    freeze_shas["freeze_v2_expanded"] = sha_v2
                    db.set_meta("freeze_v2_expanded_sha256", sha_v2)
                    if val_years:
                        _replay_freeze_on_years(
                            wide_run, data_mod, signals_mod, engine_mod, executor,
                            fz_v2, sha_v2, val_years, db, done_ids, data_dir, cache_dir,
                            cap_map, cap_available, ind_map, ind_available,
                            cohort_cache_mb, max_mem_mb, stats_counter, _ckpt,
                            deadline_utc, final_reserve_sec, warnings,
                        )
            stopped_final = STOP_EVENT.is_set() or (deadline_utc - wide_run._utc_now()).total_seconds() <= final_reserve_sec

    # Final matched effect estimators, CSV exports & compact Markdown summary
    cur_stage[0] = "finalizing"
    eff_rows, int_rows = _compute_matched_effects_and_interactions(db)
    db.replace_matched_tables(eff_rows, int_rows)
    _write_all_tables(db, base_dir)

    if not panels_loaded_any:
        final_status = "error"
        exit_code = 1
    elif args.smoke:
        final_status = "smoke_completed"
        exit_code = 0
    elif stopped_final:
        final_status = "deadline_reached"
        exit_code = 0
    else:
        final_status = "completed"
        exit_code = 0

    _write_progress_and_reports(
        wide_run, db, base_dir,
        status=final_status, stage="finalized",
        start_utc=start_utc, deadline_utc=deadline_utc, workers=workers,
        cap_available=cap_available, ind_available=ind_available,
        fee_reference=fee_reference, warnings=warnings,
        freeze_shas=freeze_shas, stats_counter=stats_counter,
        current={"done": True}, write_report=True, final=True,
    )
    db.close()
    return exit_code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Separate, resumable NSE interaction study scoped to missing degrees of freedom."
    )
    p.add_argument("--deadline", type=str, default=None, help="UTC ISO deadline (e.g. 2026-12-19T06:30:00Z).")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT_DIR), help="Base output dir; study writes under <out>/interactions/.")
    p.add_argument("--workers", type=int, default=2, help="Modest thread worker count sharing Numba kernel (default 2 for 8GB/4-core).")
    p.add_argument("--status", action="store_true", help="Print progress.json and SQLite summary and exit.")
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (3 families, 1d, 2023/24 discovery + freeze + 2025 replay) in smoke subdir.")
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Local raw data directory.")
    p.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Prepared panel cache directory to reuse.")
    p.add_argument("--cap-csv", type=str, default=str(DEFAULT_CAP_CSV), help="Optional AMFI cap CSV (year,isin,amfi_category).")
    p.add_argument("--industry-csv", type=str, default=str(DEFAULT_IND_CSV), help="Optional Nifty500 industry snapshot CSV.")
    p.add_argument("--years", type=str, default="2023,2024,2025,2026", help="Comma-separated fold years.")
    p.add_argument("--tfs", type=str, default="1d,2h,1h,1w", help="All timeframes ordered fastest-first.")
    p.add_argument("--core-tfs", type=str, default="1d,2h", help="Core discovery timeframes completed before freeze v1.")
    p.add_argument("--min-cohort-stocks", type=int, default=5, help="Minimum stocks for overlapping cap x turnover cohorts.")
    p.add_argument("--max-mem-gb", type=float, default=3.0, help="Soft RSS ceiling (GB) before evicting cohort caches.")
    p.add_argument("--cohort-cache-mb", type=int, default=192, help="Per-panel LRU cohort cache ceiling (MB).")
    p.add_argument("--retry-errors", action="store_true", help="Retry previously recorded status='error' evaluations.")
    p.add_argument("--allow-prepare", action="store_true", help="Allow calling prepare_raw if cache missing (off by default to avoid contention).")
    p.add_argument("--include-intraday-shorts", action="store_true", help="Also run intraday side_mode=2 in core/expanded waves.")
    p.add_argument("--no-intraday-shorts", action="store_true", help="Skip optional late wave E7 intraday long+short check.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    base_dir = _resolve_base_dir(args.out, bool(args.smoke))
    if args.status:
        return _resolve_status_only(base_dir)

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
            base_dir.mkdir(parents=True, exist_ok=True)
            tmp = base_dir / "last_fatal.json.tmp"
            payload = json.dumps({
                "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": err_msg,
                "traceback": traceback.format_exc(),
            }, indent=2, sort_keys=True)
            tmp.write_text(payload + "\n", encoding="utf-8")
            os.replace(tmp, base_dir / "last_fatal.json")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
