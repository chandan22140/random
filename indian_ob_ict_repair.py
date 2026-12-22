#!/usr/bin/env python3
"""ICT-books-based causal order-block filter experiment for the NSE OB study.

Evaluates predeclared, strictly causal masks derived from local ICT_books PDFs
on top of the unchanged baseline OB engine (indian_joint_engine.simulate).

Outputs (under output/indian_ob_craft/ict_books/ by default):
  - results.csv          Full year x bps x subject x variant results + coverage
  - summary.csv          Per subject x variant x bps rollup & robustness flags
  - reconciliation.csv   Baseline parity vs finalist_scorecard.csv & frozen.json
  - placebo.csv          Fixed-density hindsight-stratified placebo comparisons
  - causal_tests.json    Synthetic unit tests & causal prefix-invariance checks
  - report.md            Concise cited summary of findings and tradeoffs

All 2023/2024 metrics are discovery; 2025/2026 are previously seen historical
checks (no independent holdout claims).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import indian_joint_data as ijd
import indian_joint_engine as ije
from indian_ob_joint import config_to_param_array, verify_frozen_manifest

# ---------------------------------------------------------------------------
# Predeclared constants (fixed before execution; no hyperparameter mining)
# ---------------------------------------------------------------------------

EXPECTED_FEATURE_FIELDS = (
    "o", "h", "l", "c", "v", "vavg", "atr", "trend",
    "ob", "ob_high", "ob_low", "polarity", "sma",
    "room_long", "room_short", "market", "dates", "minutes",
)
METRIC_KEYS = (
    "net_pct", "maxdd_pct", "trades", "win_pct",
    "profit_factor", "fees", "long_n", "short_n", "sharpe",
)

DEFAULT_SUBJECTS = ("b64ca02c", "9fe45c15", "b6bc7575", "ea6ac8df")
DISCOVERY_YEARS = (2023, 2024)
CHECK_YEARS = (2025, 2026)
ALL_YEARS = DISCOVERY_YEARS + CHECK_YEARS
BPS_LIST = (5.0, 10.0)

TRADE_THRESHOLDS = {"1d": 15, "2h": 25, "1h": 40}

ATR14_IDX = 1  # indian_joint_data.ATR_PERIODS == (7, 14, 21, 28)
SWEEP_LOOKBACK = 3          # current bar or preceding 3 valid bars (k-3..k)
MSS_PIVOT_LR = 2            # fixed 2-bar left / 2-bar right confirmed swing
MSS_LOOKBACK = 3            # this bar or up to 3 past valid bars (k-3..k)
MSS_DISP_ATR_MIN = 0.50     # signed candle body >= 0.5 ATR(14)
MSS_DISP_BODY_FRAC = 0.60   # signed candle body >= 60% of candle range
FVG_LOOKBACK = 2            # within last 3 valid bars (k-2..k)
FVG_MID_BODY_ATR_GT = 0.50  # middle bar signed body > 0.5 ATR(14)
FVG_MIN_GAP_ATR = 0.10      # wick gap >= 0.10 ATR(14)
DEALING_RANGE_SESSIONS = 20 # 20 completed sessions strictly before signal session
EXT_ROOM_MIN_R = 1.50       # >= 1.5R room to external 20-session bound

PLACEBO_SEEDS = (20260401, 20260402, 20260403, 20260404, 20260405)

SINGLE_RULES = (
    "sweep",
    "mss",
    "fvg",
    "discount_premium",
    "ext_room_15r",
    "daily_bias",
)
TWOBYTWO_CELLS = ("sw0_mss0", "sw0_mss1", "sw1_mss0", "sw1_mss1")
ORDERED_RULES = ("sweep_then_mss", "sweep_then_mss_then_fvg")
ICT_VARIANTS = SINGLE_RULES + TWOBYTWO_CELLS + ORDERED_RULES

RULE_DESCS = {
    "baseline": "Unchanged frozen OB baseline.",
    "comp_adv_mkt_exit_1s": "Fixed comparator: baseline OB + 1-session adverse benchmark open exit.",
    "comp_adv_mkt_exit_2s": "Fixed comparator: baseline OB + 2-session adverse benchmark open exit.",
    "sweep": (
        "Prior completed session low swept & closed back above (short: high swept & closed below) "
        f"within current or preceding {SWEEP_LOOKBACK} valid bars."
    ),
    "mss": (
        f"Close break of last confirmed {MSS_PIVOT_LR}L/{MSS_PIVOT_LR}R opposite swing (available before bar) "
        f"with signed body >= {MSS_DISP_ATR_MIN} ATR(14) and >= {int(MSS_DISP_BODY_FRAC * 100)}% range, "
        f"within current or preceding {MSS_LOOKBACK} valid bars."
    ),
    "fvg": (
        f"3-bar wick gap >= {FVG_MIN_GAP_ATR} ATR(14), middle signed body > {FVG_MID_BODY_ATR_GT} ATR(14) "
        f"(same session for intraday), within last {FVG_LOOKBACK + 1} valid bars."
    ),
    "discount_premium": (
        f"Proxy 20 completed-session dealing range before signal session: "
        "long OB limit <= midpoint (short >= midpoint)."
    ),
    "ext_room_15r": (
        f"Proxy 20 completed-session dealing range before signal session: "
        f">= {EXT_ROOM_MIN_R}R room from baseline OB limit to external bound using baseline stop/risk."
    ),
    "daily_bias": (
        "Mechanical proxy: prior completed session HH & HL vs preceding completed session "
        "(short: LH & LL)."
    ),
    "sw0_mss0": "2x2 cell: neither recent sweep nor recent MSS (both ready).",
    "sw0_mss1": "2x2 cell: no recent sweep, yes recent MSS (both ready).",
    "sw1_mss0": "2x2 cell: yes recent sweep, no recent MSS (both ready).",
    "sw1_mss1": "2x2 cell: yes recent sweep AND yes recent MSS (unordered, both ready).",
    "sweep_then_mss": "Ordered: recent sweep and recent MSS with last_sweep_idx <= last_mss_idx.",
    "sweep_then_mss_then_fvg": (
        "Ordered causal: recent sweep, MSS, and FVG with last_sweep_idx <= last_mss_idx <= last_fvg_idx."
    ),
}

VARIANT_KINDS = {
    "baseline": "baseline",
    "comp_adv_mkt_exit_1s": "comparator",
    "comp_adv_mkt_exit_2s": "comparator",
    "sweep": "single_rule",
    "mss": "single_rule",
    "fvg": "single_rule",
    "discount_premium": "single_rule",
    "ext_room_15r": "single_rule",
    "daily_bias": "single_rule",
    "sw0_mss0": "2x2_cell",
    "sw0_mss1": "2x2_cell",
    "sw1_mss0": "2x2_cell",
    "sw1_mss1": "2x2_cell",
    "sweep_then_mss": "ordered_sequence",
    "sweep_then_mss_then_fvg": "ordered_sequence",
}

EXECUTED_CMD = "python -u indian_ob_ict_repair.py"


# ---------------------------------------------------------------------------
# Helpers: JSON, loading, parity
# ---------------------------------------------------------------------------

def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return str(obj)


def _to_ymd_int(dates: np.ndarray) -> np.ndarray:
    arr = np.asarray(dates)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    return np.array([int(str(x).replace("-", "").strip()[:8]) for x in arr], dtype=np.int64)


def _load_manifest_entries(frozen_path: Path) -> list[dict[str, Any]]:
    verified = verify_frozen_manifest(frozen_path)
    raw = verified if isinstance(verified, (dict, list)) else json.loads(
        frozen_path.read_text(encoding="utf-8")
    )
    found: list[dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if "freeze_id" in node and "config" in node:
                found.append(node)
                return
            for key in ("candidates", "baselines", "entries", "frozen", "subjects", "items"):
                if key in node:
                    _walk(node[key])

    _walk(raw)
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for entry in found:
        fid = str(entry["freeze_id"])
        if fid not in seen:
            seen.add(fid)
            uniq.append(entry)
    return uniq


def _select_subjects(entries: list[dict[str, Any]], selectors: tuple[str, ...]) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    for sel in selectors:
        exact = [e for e in entries if str(e["freeze_id"]) == sel]
        hits = exact or [e for e in entries if str(e["freeze_id"]).startswith(sel)]
        if not hits:
            hits = [e for e in entries if str(e.get("config_hash", "")).startswith(sel)]
        if len(hits) != 1:
            raise ValueError(f"Selector '{sel}' matched {len(hits)} frozen entries")
        picked.append(hits[0])
    return picked


def _load_cache_year(cache_dir: Path, year: int, tf: str) -> tuple[tuple[np.ndarray, ...], list[str]]:
    if tuple(ijd.FEATURE_FIELDS) != EXPECTED_FEATURE_FIELDS:
        raise ValueError(f"FEATURE_FIELDS mismatch: {ijd.FEATURE_FIELDS}")
    if tuple(ijd.ATR_PERIODS)[ATR14_IDX] != 14:
        raise ValueError(f"ATR_PERIODS[{ATR14_IDX}] is not 14: {ijd.ATR_PERIODS}")
    args = tuple(ijd.load_market(str(cache_dir), year, tf))
    npz_path = cache_dir / f"{year}_{tf}.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        symbols = [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in z["symbols"]]
    if len(symbols) != args[0].shape[1]:
        raise ValueError(f"Symbol count mismatch in {npz_path}: {len(symbols)} vs {args[0].shape[1]}")
    return args, symbols


def _try_load_prev_year(cache_dir: Path, year: int, tf: str):
    if not (cache_dir / f"{year}_{tf}.npz").is_file():
        return None
    return _load_cache_year(cache_dir, year, tf)


def _short_id(entry: dict[str, Any]) -> str:
    return str(entry.get("config_hash", entry["freeze_id"]))[:8]


def _fmt_pct(val: Any) -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(f):
        return "n/a"
    return f"{f:+.2f}%"


def _fmt_num(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(f):
        return "n/a"
    return f"{f:.{digits}f}"


# ---------------------------------------------------------------------------
# Strictly causal ICT feature engine (no shifts across missing NaN slots)
# ---------------------------------------------------------------------------

def _align_with_prev(
    args: tuple[np.ndarray, ...],
    symbols: list[str],
    prev_pack: tuple[tuple[np.ndarray, ...], list[str]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Concatenate strictly preceding-year rows aligned by ticker name.

    Returns (o, h, l, c, atr, ob_high, ob_low, dates, minutes, offset)
    where cur_year occupies rows [offset : offset + T_cur].
    """
    o, h, l, c = args[0], args[1], args[2], args[3]
    atr = args[6]
    ob_high, ob_low = args[9], args[10]
    dates = _to_ymd_int(args[16])
    minutes = np.asarray(args[17], dtype=np.int64)
    t_cur, n_sym = c.shape

    if prev_pack is None or t_cur == 0:
        return (
            np.asarray(o, dtype=np.float64),
            np.asarray(h, dtype=np.float64),
            np.asarray(l, dtype=np.float64),
            np.asarray(c, dtype=np.float64),
            np.asarray(atr, dtype=np.float64),
            np.asarray(ob_high, dtype=np.float64),
            np.asarray(ob_low, dtype=np.float64),
            dates,
            minutes,
            0,
        )

    p_args, p_syms = prev_pack
    p_dates = _to_ymd_int(p_args[16])
    keep = p_dates < dates[0]
    if not np.any(keep):
        return (
            np.asarray(o, dtype=np.float64),
            np.asarray(h, dtype=np.float64),
            np.asarray(l, dtype=np.float64),
            np.asarray(c, dtype=np.float64),
            np.asarray(atr, dtype=np.float64),
            np.asarray(ob_high, dtype=np.float64),
            np.asarray(ob_low, dtype=np.float64),
            dates,
            minutes,
            0,
        )

    p_idx = np.flatnonzero(keep)
    t_prev = len(p_idx)
    n_atr = atr.shape[0]
    smap = {s: idx for idx, s in enumerate(p_syms)}

    po = np.full((t_prev, n_sym), np.nan, dtype=np.float64)
    ph = np.full((t_prev, n_sym), np.nan, dtype=np.float64)
    pl = np.full((t_prev, n_sym), np.nan, dtype=np.float64)
    pc = np.full((t_prev, n_sym), np.nan, dtype=np.float64)
    patr = np.full((n_atr, t_prev, n_sym), np.nan, dtype=np.float64)
    pobh = np.full((t_prev, n_sym), np.nan, dtype=np.float64)
    pobl = np.full((t_prev, n_sym), np.nan, dtype=np.float64)

    for j, sym in enumerate(symbols):
        pj = smap.get(sym)
        if pj is None:
            continue
        po[:, j] = p_args[0][p_idx, pj]
        ph[:, j] = p_args[1][p_idx, pj]
        pl[:, j] = p_args[2][p_idx, pj]
        pc[:, j] = p_args[3][p_idx, pj]
        patr[:, :, j] = p_args[6][:, p_idx, pj]
        pobh[:, j] = p_args[9][p_idx, pj]
        pobl[:, j] = p_args[10][p_idx, pj]

    return (
        np.vstack([po, np.asarray(o, dtype=np.float64)]),
        np.vstack([ph, np.asarray(h, dtype=np.float64)]),
        np.vstack([pl, np.asarray(l, dtype=np.float64)]),
        np.vstack([pc, np.asarray(c, dtype=np.float64)]),
        np.concatenate([patr, np.asarray(atr, dtype=np.float64)], axis=1),
        np.vstack([pobh, np.asarray(ob_high, dtype=np.float64)]),
        np.vstack([pobl, np.asarray(ob_low, dtype=np.float64)]),
        np.concatenate([p_dates[p_idx], dates]),
        np.concatenate([np.asarray(p_args[17], dtype=np.int64)[p_idx], minutes]),
        t_prev,
    )


def compute_ict_features(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr14: np.ndarray,
    ob_high: np.ndarray,
    ob_low: np.ndarray,
    dates: np.ndarray,
    is_intraday_tf: bool,
    offset: int = 0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal ICT masks on rows [offset : T].

    For each symbol j, all bar-level lags, swing confirmations, and 3-bar FVGs
    operate on compacted finite OHLC bars so missing NaN slots are never shifted
    across. Session levels group strictly completed sessions s < current_sess.

    Returns dict mapping rule_name -> {keep_long, keep_short, ready_long, ready_short},
    plus raw dealing-range levels (dr_high, dr_low, dr_mid, dr_ready) for Rule 4b.
    """
    t_all, n_sym = c.shape
    t_cur = t_all - offset
    dates_i = _to_ymd_int(dates)
    if t_cur < 0:
        raise ValueError(f"Invalid offset={offset} for t_all={t_all}")

    def _new_bool() -> np.ndarray:
        return np.zeros((t_cur, n_sym), dtype=bool)

    rule_keys = SINGLE_RULES[:4] + (SINGLE_RULES[5],) + TWOBYTWO_CELLS + ORDERED_RULES
    # Note: ext_room_15r is computed per-subject using baseline stop geometry & dr_*.
    keep_l = {k: _new_bool() for k in rule_keys}
    keep_s = {k: _new_bool() for k in rule_keys}
    ready_l = {k: _new_bool() for k in rule_keys}
    ready_s = {k: _new_bool() for k in rule_keys}

    dr_high_out = np.full((t_cur, n_sym), np.nan, dtype=np.float64)
    dr_low_out = np.full((t_cur, n_sym), np.nan, dtype=np.float64)
    dr_mid_out = np.full((t_cur, n_sym), np.nan, dtype=np.float64)
    dr_ready_out = _new_bool()

    valid_all = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        & (o > 0.0) & (h > 0.0) & (l > 0.0) & (c > 0.0) & (h >= l)
    )
    lr = MSS_PIVOT_LR

    for j in range(n_sym):
        idx = np.flatnonzero(valid_all[:, j])
        m = idx.size
        if m == 0:
            continue

        ov = o[idx, j]
        hv = h[idx, j]
        lv = l[idx, j]
        cv = c[idx, j]
        av = atr14[idx, j]
        dv = dates_i[idx]
        obh_v = ob_high[idx, j]
        obl_v = ob_low[idx, j]

        # Group compacted valid bars by calendar session date (YYYYMMDD).
        # Session indices s = 0..S-1 are guaranteed sorted & non-empty.
        is_new_sess = np.empty(m, dtype=bool)
        is_new_sess[0] = True
        if m > 1:
            is_new_sess[1:] = dv[1:] != dv[:-1]
        sess_starts = np.flatnonzero(is_new_sess)
        bar_sess = np.cumsum(is_new_sess, dtype=np.int64) - 1
        n_sess = sess_starts.size
        s_high = np.maximum.reduceat(hv, sess_starts)
        s_low = np.minimum.reduceat(lv, sess_starts)

        # Within-session bar ordinal (0, 1, 2, ...) for intraday 3-bar FVG check.
        sess_bar_ord = np.arange(m, dtype=np.int64) - sess_starts[bar_sess]

        # --- Rule 1: Liquidity Sweep (prior completed session level) ---
        has_prev1 = bar_sess >= 1
        prev1_idx = np.where(has_prev1, bar_sess - 1, 0)
        p1_low = np.where(has_prev1, s_low[prev1_idx], np.nan)
        p1_high = np.where(has_prev1, s_high[prev1_idx], np.nan)
        sw_bull_ev = has_prev1 & (lv < p1_low) & (cv > p1_low)
        sw_bear_ev = has_prev1 & (hv > p1_high) & (cv < p1_high)

        # --- Rule 5: Mechanical Daily Bias (s-1 vs s-2 completed sessions) ---
        has_prev2 = bar_sess >= 2
        prev2_idx = np.where(has_prev2, bar_sess - 2, 0)
        p2_low = np.where(has_prev2, s_low[prev2_idx], np.nan)
        p2_high = np.where(has_prev2, s_high[prev2_idx], np.nan)
        db_bull = has_prev2 & (p1_high > p2_high) & (p1_low > p2_low)
        db_bear = has_prev2 & (p1_high < p2_high) & (p1_low < p2_low)

        # --- Rule 4: 20 completed-session dealing range BEFORE signal session ---
        dr_h_v = np.full(m, np.nan, dtype=np.float64)
        dr_l_v = np.full(m, np.nan, dtype=np.float64)
        dr_m_v = np.full(m, np.nan, dtype=np.float64)
        dr_ok_v = np.zeros(m, dtype=bool)
        if n_sess > DEALING_RANGE_SESSIONS:
            # Sliding window over completed sessions [s - 20 : s].
            sh_win = np.lib.stride_tricks.sliding_window_view(s_high, DEALING_RANGE_SESSIONS)
            sl_win = np.lib.stride_tricks.sliding_window_view(s_low, DEALING_RANGE_SESSIONS)
            s_dr_h = np.full(n_sess, np.nan, dtype=np.float64)
            s_dr_l = np.full(n_sess, np.nan, dtype=np.float64)
            # For session s >= 20, window index is s - 20 (covers s-20 .. s-1).
            n_fill = n_sess - DEALING_RANGE_SESSIONS
            s_dr_h[DEALING_RANGE_SESSIONS:] = np.max(sh_win[:n_fill], axis=1)
            s_dr_l[DEALING_RANGE_SESSIONS:] = np.min(sl_win[:n_fill], axis=1)
            dr_h_v = s_dr_h[bar_sess]
            dr_l_v = s_dr_l[bar_sess]
            dr_ok_v = np.isfinite(dr_h_v) & np.isfinite(dr_l_v) & (dr_h_v >= dr_l_v) & (dr_l_v > 0.0)
            dr_m_v = np.where(dr_ok_v, 0.5 * (dr_h_v + dr_l_v), np.nan)

        dp_ready_l = dr_ok_v & np.isfinite(obh_v) & (obh_v > 0.0)
        dp_ready_s = dr_ok_v & np.isfinite(obl_v) & (obl_v > 0.0)
        dp_bull = dp_ready_l & (obh_v <= dr_m_v)
        dp_bear = dp_ready_s & (obl_v >= dr_m_v)

        # --- Rule 3: Fair Value Gap (3-bar wick gap + middle body > 0.5 ATR(14)) ---
        fvg_bull_ev = np.zeros(m, dtype=bool)
        fvg_bear_ev = np.zeros(m, dtype=bool)
        fvg_ready_v = np.zeros(m, dtype=bool)
        if m >= 3:
            av_ok = np.isfinite(av[2:]) & (av[2:] > 0.0)
            sess_ok = (sess_bar_ord[2:] >= 2) if is_intraday_tf else np.ones(m - 2, dtype=bool)
            fvg_ready_v[2:] = av_ok & sess_ok
            mid_body_b = cv[1:-1] - ov[1:-1]
            mid_body_s = ov[1:-1] - cv[1:-1]
            gap_b = lv[2:] - hv[:-2]
            gap_s = lv[:-2] - hv[2:]
            fvg_bull_ev[2:] = (
                av_ok & sess_ok
                & (lv[2:] > hv[:-2])
                & (gap_b >= FVG_MIN_GAP_ATR * av[2:])
                & (mid_body_b > FVG_MID_BODY_ATR_GT * av[2:])
            )
            fvg_bear_ev[2:] = (
                av_ok & sess_ok
                & (hv[2:] < lv[:-2])
                & (gap_s >= FVG_MIN_GAP_ATR * av[2:])
                & (mid_body_s > FVG_MID_BODY_ATR_GT * av[2:])
            )

        # --- Rule 2: MSS (2L/2R confirmed opposite swing, available strictly before bar k) ---
        # --- Plus sequential event trackers for sweep, MSS, FVG ---
        hv_list = hv.tolist()
        lv_list = lv.tolist()
        cv_list = cv.tolist()
        ov_list = ov.tolist()
        av_list = av.tolist()
        sw_b_list = sw_bull_ev.tolist()
        sw_s_list = sw_bear_ev.tolist()
        fvg_b_list = fvg_bull_ev.tolist()
        fvg_s_list = fvg_bear_ev.tolist()

        last_sh = math.nan
        last_sh_active = False
        has_sh = False
        last_sl = math.nan
        last_sl_active = False
        has_sl = False

        last_sw_b = -1
        last_sw_s = -1
        last_mss_b = -1
        last_mss_s = -1
        last_fvg_b = -1
        last_fvg_s = -1

        mss_ready_b_v = np.zeros(m, dtype=bool)
        mss_ready_s_v = np.zeros(m, dtype=bool)
        sw_gate_b_v = np.zeros(m, dtype=bool)
        sw_gate_s_v = np.zeros(m, dtype=bool)
        mss_gate_b_v = np.zeros(m, dtype=bool)
        mss_gate_s_v = np.zeros(m, dtype=bool)
        fvg_gate_b_v = np.zeros(m, dtype=bool)
        fvg_gate_s_v = np.zeros(m, dtype=bool)
        ord2_b_v = np.zeros(m, dtype=bool)
        ord2_s_v = np.zeros(m, dtype=bool)
        ord3_b_v = np.zeros(m, dtype=bool)
        ord3_s_v = np.zeros(m, dtype=bool)

        for k in range(m):
            # Confirm pivot p = k - lr - 1 whose right lr bars ended at k - 1 (< k).
            p = k - lr - 1
            if p >= lr:
                hp = hv_list[p]
                if (
                    hp > hv_list[p - 2] and hp > hv_list[p - 1]
                    and hp > hv_list[p + 1] and hp > hv_list[p + 2]
                ):
                    last_sh = hp
                    last_sh_active = True
                    has_sh = True
                lp = lv_list[p]
                if (
                    lp < lv_list[p - 2] and lp < lv_list[p - 1]
                    and lp < lv_list[p + 1] and lp < lv_list[p + 2]
                ):
                    last_sl = lp
                    last_sl_active = True
                    has_sl = True

            ak = av_list[k]
            atr_ok = math.isfinite(ak) and ak > 0.0
            mss_ready_b_v[k] = has_sh and atr_ok
            mss_ready_s_v[k] = has_sl and atr_ok

            if sw_b_list[k]:
                last_sw_b = k
            if sw_s_list[k]:
                last_sw_s = k
            if fvg_b_list[k]:
                last_fvg_b = k
            if fvg_s_list[k]:
                last_fvg_s = k

            if atr_ok:
                rng = hv_list[k] - lv_list[k]
                if rng > 0.0:
                    body_b = cv_list[k] - ov_list[k]
                    if (
                        last_sh_active
                        and cv_list[k] > last_sh
                        and body_b >= MSS_DISP_ATR_MIN * ak
                        and body_b >= MSS_DISP_BODY_FRAC * rng
                    ):
                        last_mss_b = k
                        last_sh_active = False
                    body_s = ov_list[k] - cv_list[k]
                    if (
                        last_sl_active
                        and cv_list[k] < last_sl
                        and body_s >= MSS_DISP_ATR_MIN * ak
                        and body_s >= MSS_DISP_BODY_FRAC * rng
                    ):
                        last_mss_s = k
                        last_sl_active = False

            sw_ok_b = last_sw_b >= 0 and (k - last_sw_b) <= SWEEP_LOOKBACK
            sw_ok_s = last_sw_s >= 0 and (k - last_sw_s) <= SWEEP_LOOKBACK
            ms_ok_b = last_mss_b >= 0 and (k - last_mss_b) <= MSS_LOOKBACK
            ms_ok_s = last_mss_s >= 0 and (k - last_mss_s) <= MSS_LOOKBACK
            fg_ok_b = last_fvg_b >= 0 and (k - last_fvg_b) <= FVG_LOOKBACK
            fg_ok_s = last_fvg_s >= 0 and (k - last_fvg_s) <= FVG_LOOKBACK

            sw_gate_b_v[k] = sw_ok_b
            sw_gate_s_v[k] = sw_ok_s
            mss_gate_b_v[k] = ms_ok_b
            mss_gate_s_v[k] = ms_ok_s
            fvg_gate_b_v[k] = fg_ok_b
            fvg_gate_s_v[k] = fg_ok_s

            if sw_ok_b and ms_ok_b and last_sw_b <= last_mss_b:
                ord2_b_v[k] = True
                if fg_ok_b and last_mss_b <= last_fvg_b:
                    ord3_b_v[k] = True
            if sw_ok_s and ms_ok_s and last_sw_s <= last_mss_s:
                ord2_s_v[k] = True
                if fg_ok_s and last_mss_s <= last_fvg_s:
                    ord3_s_v[k] = True

        # Map compacted valid bars inside [offset : t_all] back to cur_year rows.
        in_cur = idx >= offset
        if not np.any(in_cur):
            continue
        dst = idx[in_cur] - offset

        def _assign(name: str, kl: np.ndarray, ks: np.ndarray, rl: np.ndarray, rs: np.ndarray) -> None:
            keep_l[name][dst, j] = kl[in_cur]
            keep_s[name][dst, j] = ks[in_cur]
            ready_l[name][dst, j] = rl[in_cur]
            ready_s[name][dst, j] = rs[in_cur]

        _assign("sweep", sw_gate_b_v, sw_gate_s_v, has_prev1, has_prev1)
        _assign("mss", mss_gate_b_v, mss_gate_s_v, mss_ready_b_v, mss_ready_s_v)
        _assign("fvg", fvg_gate_b_v, fvg_gate_s_v, fvg_ready_v, fvg_ready_v)
        _assign("discount_premium", dp_bull, dp_bear, dp_ready_l, dp_ready_s)
        _assign("daily_bias", db_bull, db_bear, has_prev2, has_prev2)

        both_r_b = has_prev1 & mss_ready_b_v
        both_r_s = has_prev1 & mss_ready_s_v
        _assign("sw0_mss0", both_r_b & ~sw_gate_b_v & ~mss_gate_b_v, both_r_s & ~sw_gate_s_v & ~mss_gate_s_v, both_r_b, both_r_s)
        _assign("sw0_mss1", both_r_b & ~sw_gate_b_v & mss_gate_b_v, both_r_s & ~sw_gate_s_v & mss_gate_s_v, both_r_b, both_r_s)
        _assign("sw1_mss0", both_r_b & sw_gate_b_v & ~mss_gate_b_v, both_r_s & sw_gate_s_v & ~mss_gate_s_v, both_r_b, both_r_s)
        _assign("sw1_mss1", both_r_b & sw_gate_b_v & mss_gate_b_v, both_r_s & sw_gate_s_v & mss_gate_s_v, both_r_b, both_r_s)
        _assign("sweep_then_mss", ord2_b_v, ord2_s_v, both_r_b, both_r_s)

        all3_r_b = both_r_b & fvg_ready_v
        all3_r_s = both_r_s & fvg_ready_v
        _assign("sweep_then_mss_then_fvg", ord3_b_v, ord3_s_v, all3_r_b, all3_r_s)

        dr_high_out[dst, j] = dr_h_v[in_cur]
        dr_low_out[dst, j] = dr_l_v[in_cur]
        dr_mid_out[dst, j] = dr_m_v[in_cur]
        dr_ready_out[dst, j] = dr_ok_v[in_cur]

    masks: dict[str, dict[str, np.ndarray]] = {
        k: {
            "keep_long": keep_l[k],
            "keep_short": keep_s[k],
            "ready_long": ready_l[k],
            "ready_short": ready_s[k],
        }
        for k in rule_keys
    }
    return {
        "masks": masks,
        "dr_high": dr_high_out,
        "dr_low": dr_low_out,
        "dr_mid": dr_mid_out,
        "dr_ready": dr_ready_out,
    }


def compute_ext_room_mask(
    feats: dict[str, np.ndarray],
    atr: np.ndarray,
    ob_high: np.ndarray,
    ob_low: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Rule 4b: >=1.5R room from baseline OB limit to 20-session external bound."""
    atr_idx = int(cfg["atr_idx"])
    atr_buffer = float(cfg["atr_buffer"])
    stop_buffer_pct = float(cfg["stop_buffer_pct"])

    ob_h = np.asarray(ob_high, dtype=np.float64)
    ob_l = np.asarray(ob_low, dtype=np.float64)
    dr_h = feats["dr_high"]
    dr_l = feats["dr_low"]
    dr_ok = feats["dr_ready"]

    base_ok = (
        dr_ok & np.isfinite(ob_h) & np.isfinite(ob_l)
        & (ob_h > 0.0) & (ob_l > 0.0) & (ob_h >= ob_l)
    )
    if atr_buffer > 0.0:
        atr_cur = np.asarray(atr[atr_idx], dtype=np.float64)
        buf_ok = np.isfinite(atr_cur) & (atr_cur > 0.0)
        buf_l = np.where(buf_ok, atr_buffer * atr_cur, np.nan)
        buf_s = buf_l
    else:
        buf_ok = np.isfinite(ob_l) & np.isfinite(ob_h) & (stop_buffer_pct >= 0.0)
        buf_l = np.where(buf_ok, ob_l * stop_buffer_pct, np.nan)
        buf_s = np.where(buf_ok, ob_h * stop_buffer_pct, np.nan)

    entry_l = ob_h
    stop_l = ob_l - buf_l
    risk_l = entry_l - stop_l
    ready_l = base_ok & buf_ok & np.isfinite(risk_l) & (stop_l > 0.0) & (risk_l > 0.0)
    keep_l = ready_l & ((dr_h - entry_l) >= EXT_ROOM_MIN_R * risk_l)

    entry_s = ob_l
    stop_s = ob_h + buf_s
    risk_s = stop_s - entry_s
    ready_s = base_ok & buf_ok & np.isfinite(risk_s) & (stop_s > 0.0) & (risk_s > 0.0)
    keep_s = ready_s & ((entry_s - dr_l) >= EXT_ROOM_MIN_R * risk_s)

    return {
        "keep_long": keep_l,
        "keep_short": keep_s,
        "ready_long": ready_l,
        "ready_short": ready_s,
    }


def apply_directional_mask(
    ob: np.ndarray,
    keep_long: np.ndarray,
    keep_short: np.ndarray,
    ready_long: np.ndarray,
    ready_short: np.ndarray,
    univ_n: int,
    allow_long: bool,
    allow_short: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Safely mask bit 1 (bull) and bit 2 (bear) without ever adding bits."""
    ob_new = np.asarray(ob, dtype=np.int8).copy()
    bull_all = (ob_new & np.int8(1)) != 0
    bear_all = (ob_new & np.int8(2)) != 0

    drop_l = bull_all & ~keep_long
    drop_s = bear_all & ~keep_short
    ob_new[drop_l] = np.bitwise_and(ob_new[drop_l], np.int8(-2))  # clear bit 0 (1)
    ob_new[drop_s] = np.bitwise_and(ob_new[drop_s], np.int8(-3))  # clear bit 1 (2)

    # Hard safety invariant: masking may only clear bits, never set new bits.
    if np.any((ob_new & ~np.asarray(ob, dtype=np.int8)) != 0):
        raise RuntimeError("Directional OB mask illegally set a bit not present in raw OB.")

    # Coverage counts reported strictly on the strategy's active universe [:univ_n].
    bull_u = bull_all[:, :univ_n]
    bear_u = bear_all[:, :univ_n]
    kb_u = ((ob_new[:, :univ_n] & np.int8(1)) != 0)
    ks_u = ((ob_new[:, :univ_n] & np.int8(2)) != 0)
    nb_na = int((bull_u & ~ready_long[:, :univ_n]).sum())
    ns_na = int((bear_u & ~ready_short[:, :univ_n]).sum())
    raw_b = int(bull_u.sum())
    raw_s = int(bear_u.sum())
    kept_b = int(kb_u.sum())
    kept_s = int(ks_u.sum())

    raw_elig = (raw_b if allow_long else 0) + (raw_s if allow_short else 0)
    kept_elig = (kept_b if allow_long else 0) + (kept_s if allow_short else 0)
    na_elig = (nb_na if allow_long else 0) + (ns_na if allow_short else 0)

    cov = {
        "raw_bull_signals": raw_b,
        "kept_bull_signals": kept_b,
        "warmup_na_bull": nb_na,
        "raw_bear_signals": raw_s,
        "kept_bear_signals": kept_s,
        "warmup_na_bear": ns_na,
        "raw_eligible_signals": raw_elig,
        "kept_eligible_signals": kept_elig,
        "kept_eligible_pct": (100.0 * kept_elig / raw_elig) if raw_elig > 0 else np.nan,
        "warmup_na_eligible": na_elig,
        "raw_signals_both_bits": int((bull_u & bear_u).sum()),
    }
    return ob_new, cov


def build_fixed_density_placebo(
    ob: np.ndarray,
    dates: np.ndarray,
    target_keep_long: np.ndarray,
    target_keep_short: np.ndarray,
    univ_n: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Hindsight-stratified placebo keeping exact target signal count per (ticker, month, side).

    NON-DEPLOYABLE placebo control only: uses realized monthly counts to match
    signal density by ticker, year-month, and side.
    """
    rng = np.random.default_rng(seed)
    dates_i = _to_ymd_int(dates)
    ym = dates_i // 100
    uniq_ym = np.unique(ym)
    t_len = ob.shape[0]
    keep_l = np.zeros(ob.shape, dtype=bool)
    keep_s = np.zeros(ob.shape, dtype=bool)

    exact_match = True
    bull_all = (ob & np.int8(1)) != 0
    bear_all = (ob & np.int8(2)) != 0

    for j in range(univ_n):
        for mval in uniq_ym:
            rows = np.flatnonzero(ym == mval)
            if rows.size == 0:
                continue
            for side_raw, target_k, out_k in (
                (bull_all, target_keep_long, keep_l),
                (bear_all, target_keep_short, keep_s),
            ):
                base_hits = rows[side_raw[rows, j]]
                if base_hits.size == 0:
                    continue
                n_keep = int(np.sum(side_raw[rows, j] & target_k[rows, j]))
                if n_keep > base_hits.size:
                    raise RuntimeError("Placebo target count exceeds baseline stratum count.")
                if n_keep > 0:
                    chosen = rng.choice(base_hits, size=n_keep, replace=False)
                    out_k[chosen, j] = True
                if int(np.sum(side_raw[rows, j] & out_k[rows, j])) != n_keep:
                    exact_match = False

    # Preserve non-universe columns as untouched (never read by simulate).
    if univ_n < ob.shape[1]:
        keep_l[:, univ_n:] = target_keep_long[:, univ_n:]
        keep_s[:, univ_n:] = target_keep_short[:, univ_n:]

    return (
        keep_l,
        keep_s,
        {
            "density_exact_match": int(exact_match),
            "t_len": int(t_len),
        },
    )


# ---------------------------------------------------------------------------
# Built-in unit tests & causal prefix-invariance checks
# ---------------------------------------------------------------------------

def _make_synthetic(t_len: int, dates_list: list[int], intraday: bool = False):
    o = np.full((t_len, 1), 100.0, dtype=np.float64)
    h = np.full((t_len, 1), 101.0, dtype=np.float64)
    l = np.full((t_len, 1), 99.0, dtype=np.float64)
    c = np.full((t_len, 1), 100.0, dtype=np.float64)
    atr14 = np.full((t_len, 1), 2.0, dtype=np.float64)
    ob_h = np.full((t_len, 1), 101.0, dtype=np.float64)
    ob_l = np.full((t_len, 1), 99.0, dtype=np.float64)
    dates = np.asarray(dates_list, dtype=np.int64)
    return o, h, l, c, atr14, ob_h, ob_l, dates


def _assert_masks_equal(
    f1: dict[str, np.ndarray],
    f2: dict[str, np.ndarray],
    t_end: int,
    label: str,
) -> None:
    for name in f1["masks"]:
        for field in ("keep_long", "keep_short", "ready_long", "ready_short"):
            a = f1["masks"][name][field][:t_end]
            b = f2["masks"][name][field][:t_end]
            if not np.array_equal(a, b):
                diff_pos = np.argwhere(a != b)[0].tolist()
                raise AssertionError(
                    f"Causal/invariance FAIL [{label}] {name}.{field} differs at {diff_pos} (t_end={t_end})"
                )
    for field in ("dr_ready",):
        if not np.array_equal(f1[field][:t_end], f2[field][:t_end]):
            raise AssertionError(f"Causal/invariance FAIL [{label}] {field} differs")
    for field in ("dr_high", "dr_low", "dr_mid"):
        a = f1[field][:t_end]
        b = f2[field][:t_end]
        if not np.array_equal(a, b, equal_nan=True):
            raise AssertionError(f"Causal/invariance FAIL [{label}] {field} differs")


def run_self_tests(cache_dir: Path) -> dict[str, Any]:
    """Verify exact rule logic, NaN-slot invariance, bit masking, and causal prefix invariance."""
    results: dict[str, Any] = {"all_passed": False, "checks": []}

    def _record(name: str, detail: str) -> None:
        results["checks"].append({"test": name, "passed": True, "detail": detail})
        print(f"[SELF-TEST PASS] {name}: {detail}")

    # 1) Synthetic Rule 1 (sweep) + NaN gap invariance
    dates_d = [20240101 + i for i in range(10)]
    o, h, l, c, atr14, ob_h, ob_l, dates = _make_synthetic(10, dates_d)
    # Day 0: low=99, high=101. Day 1: sweeps low=98 < 99, closes 100 > 99 (bull sweep).
    l[1, 0], h[1, 0], o[1, 0], c[1, 0] = 98.0, 100.5, 99.5, 100.0
    # Day 2: breaks Day 1 high=100.5 and closes 102 > 100.5 (bear liquidity run, NOT sweep).
    o[2, 0], h[2, 0], l[2, 0], c[2, 0] = 100.5, 102.5, 100.0, 102.0
    # Day 6: sweeps Day 5 high=101 -> h=103, c=100.5 < 101 (bear sweep).
    o[6, 0], h[6, 0], l[6, 0], c[6, 0] = 100.8, 103.0, 100.2, 100.5
    f_syn = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    sw_l = f_syn["masks"]["sweep"]["keep_long"][:, 0]
    sw_s = f_syn["masks"]["sweep"]["keep_short"][:, 0]
    assert not sw_l[0] and np.all(sw_l[1:5]) and not sw_l[5], f"Unexpected bull sweep: {sw_l}"
    assert not sw_s[2] and np.all(sw_s[6:10]), f"Unexpected bear sweep: {sw_s}"
    assert not f_syn["masks"]["sweep"]["ready_long"][0, 0] and f_syn["masks"]["sweep"]["ready_long"][1, 0]

    # Insert NaN gap rows at indices 2 and 5 and confirm valid-bar masks match identically.
    ins_map = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    n_gap = 12
    og, hg, lg, cg, ag, ohg, olg = [np.full((n_gap, 1), np.nan) for _ in range(7)]
    valid_pos = [0, 1, 3, 4, 5, 7, 8, 9, 10, 11]
    dg = np.array(
        [20240101, 20240102, 20240103, 20240104, 20240105, 20240106,
         20240107, 20240108, 20240109, 20240110, 20240111, 20240112],
        dtype=np.int64,
    )
    for orig_k, new_k in zip(ins_map, valid_pos):
        og[new_k, 0], hg[new_k, 0], lg[new_k, 0], cg[new_k, 0] = o[orig_k, 0], h[orig_k, 0], l[orig_k, 0], c[orig_k, 0]
        ag[new_k, 0], ohg[new_k, 0], olg[new_k, 0] = atr14[orig_k, 0], ob_h[orig_k, 0], ob_l[orig_k, 0]
    f_gap = compute_ict_features(og, hg, lg, cg, ag, ohg, olg, dg, is_intraday_tf=False)
    for name in f_syn["masks"]:
        for fld in ("keep_long", "keep_short", "ready_long", "ready_short"):
            assert np.array_equal(
                f_syn["masks"][name][fld][:, 0],
                f_gap["masks"][name][fld][valid_pos, 0],
            ), f"NaN-gap mismatch for {name}.{fld}"
    _record("rule1_sweep_and_nan_gap_invariance", "Exact 4-bar window, run rejected, NaN gaps ignored.")

    # 2) Synthetic Rule 2 (MSS 2L/2R pivot confirmation lag + displacement + order)
    dates_m = [20240201 + i for i in range(15)]
    o, h, l, c, atr14, ob_h, ob_l, dates = _make_synthetic(15, dates_m)
    # Build swing high at p=2 (h=105), surrounded by lower highs at 0,1,3,4 (h=101).
    h[2, 0] = 105.0
    l[2, 0] = 100.0
    # Right bars end at p+2=4, so pivot p=2 is only usable starting at k=5.
    # Put a displacement break ON k=4 (should NOT fire MSS because pivot not confirmed before bar 4!).
    o[4, 0], h[4, 0], l[4, 0], c[4, 0] = 100.0, 106.0, 100.0, 105.5
    f_m0 = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    assert not f_m0["masks"]["mss"]["keep_long"][4, 0], "Pivot leaked before confirmation!"
    # Now put bar 4 back below 105 and sweep Day 5 low -> bar 5 weak close >105 (fails disp),
    # bar 6 strong displacement close >105 (body=3.0 >= 0.5*2=1.0 and 3.0/4.0=0.75>=0.60).
    o[4, 0], h[4, 0], l[4, 0], c[4, 0] = 100.0, 101.0, 99.0, 100.0
    o[5, 0], h[5, 0], l[5, 0], c[5, 0] = 104.5, 106.0, 100.0, 105.2  # body 0.7 < 1.0 ATR
    o[6, 0], h[6, 0], l[6, 0], c[6, 0] = 103.0, 107.0, 103.0, 106.0  # body 3.0, range 4.0 -> MSS!
    # Also test sweep_then_mss order: sweep at bar 5 (prior low=99 -> l=98, c=105.2) <= mss at bar 6
    l[5, 0] = 98.0
    f_m1 = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    ms_l = f_m1["masks"]["mss"]["keep_long"][:, 0]
    assert not ms_l[5] and np.all(ms_l[6:10]) and not ms_l[10], f"Unexpected MSS window: {ms_l}"
    assert f_m1["masks"]["sweep_then_mss"]["keep_long"][6, 0], "Expected sweep(5)<=mss(6) to pass"
    # If another sweep happens at bar 7 (after latest MSS at 6), sweep_then_mss must fail at 7.
    l[7, 0], c[7, 0], h[7, 0] = 98.0, 104.0, 104.5  # Day 6 low=103 -> 98<103 & 104>103!
    f_m2 = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    assert not f_m2["masks"]["sweep_then_mss"]["keep_long"][7, 0], "Latest sweep(7) > mss(6) must fail!"
    _record("rule2_mss_and_order", "2L/2R pivot lag enforced, displacement checked, sweep<=mss verified.")

    # 3) Synthetic Rule 3 (FVG + intraday same-session guard + triple order)
    d_intra = [20240301, 20240301, 20240302, 20240302, 20240302, 20240302, 20240302, 20240302]
    o, h, l, c, atr14, ob_h, ob_l, dates = _make_synthetic(8, d_intra, intraday=True)
    # Cross-session gap across bars 1 (20240301), 2 (20240302), 3 (20240302): must NOT fire intraday FVG!
    h[1, 0] = 100.0
    o[2, 0], h[2, 0], l[2, 0], c[2, 0] = 100.0, 104.0, 100.0, 103.0  # body 3.0 > 1.0 ATR
    l[3, 0], h[3, 0], o[3, 0], c[3, 0] = 101.0, 105.0, 102.0, 104.0  # gap 1.0 >= 0.2 ATR
    f_fi = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=True)
    assert not f_fi["masks"]["fvg"]["keep_long"][3, 0], "Intraday FVG leaked across session boundary!"
    # Same-session bars 2,3,4 on 20240302: SHOULD fire on 4,5,6 and expire on 7!
    h[2, 0] = 101.0
    o[3, 0], h[3, 0], l[3, 0], c[3, 0] = 101.0, 105.0, 101.0, 104.0  # body 3.0 > 1.0 ATR
    o[4, 0], h[4, 0], l[4, 0], c[4, 0] = 103.0, 106.0, 102.0, 105.0  # l[4]=102 > h[2]=101, gap=1.0>=0.2
    f_fs = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=True)
    fv_l = f_fs["masks"]["fvg"]["keep_long"][:, 0]
    assert not fv_l[3] and np.all(fv_l[4:7]) and not fv_l[7], f"Unexpected FVG window: {fv_l}"
    f_fd = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    assert f_fd["masks"]["fvg"]["keep_long"][3, 0], "Daily FVG should allow sequential daily bars."
    _record("rule3_fvg_and_session_guard", "3-bar wick gap window=3, intraday session guard enforced.")

    # 4) Synthetic Rule 4a/4b (20-session dealing range) & Rule 5 (daily bias)
    d_22 = [20240401 + i for i in range(22)]
    o, h, l, c, atr14, ob_h, ob_l, dates = _make_synthetic(22, d_22)
    h[:20, 0] = 120.0
    l[:20, 0] = 100.0
    # Midpoint for session 20 = 110.0; session 20 itself has huge high=500 (must NOT affect session 20!)
    h[20, 0], l[20, 0] = 500.0, 50.0
    ob_h[20, 0], ob_l[20, 0] = 110.0, 106.0  # long limit=110 <= 110 (pass); risk=4 + 0.5*2 = 5 -> 1.5R=7.5; room=120-110=10 >= 7.5 (pass!)
    ob_h[21, 0], ob_l[21, 0] = 111.0, 107.0
    # For session 21, session 20's high=500 enters the window, mid = (500+50)/2 = 275.
    # For Daily Bias: session 19 vs 18 -> equal (False); session 20 vs 19 -> 500>120 and 50<100 (outside bar -> False!)
    h[18, 0], l[18, 0] = 115.0, 100.0
    h[19, 0], l[19, 0] = 120.0, 101.0  # HH & HL vs 18, keeping min(l[:20])=100 -> db_bull True at 20!
    f_r4 = compute_ict_features(o, h, l, c, atr14, ob_h, ob_l, dates, is_intraday_tf=False)
    assert not f_r4["dr_ready"][19, 0] and f_r4["dr_ready"][20, 0]
    assert f_r4["dr_mid"][20, 0] == 110.0 and f_r4["dr_mid"][21, 0] == 275.0
    assert f_r4["masks"]["discount_premium"]["keep_long"][20, 0]
    assert f_r4["masks"]["daily_bias"]["keep_long"][20, 0] and not f_r4["masks"]["daily_bias"]["keep_long"][21, 0]
    atr4 = np.repeat(atr14[None, :, :], 4, axis=0)
    cfg_t = {"atr_idx": 1, "atr_buffer": 0.5, "stop_buffer_pct": 0.0}
    er_pass = compute_ext_room_mask(f_r4, atr4, ob_h, ob_l, cfg_t)
    assert er_pass["keep_long"][20, 0]
    cfg_tight = {"atr_idx": 1, "atr_buffer": 2.0, "stop_buffer_pct": 0.0}  # risk = 4 + 4 = 8; 1.5R = 12 > room 10
    er_fail = compute_ext_room_mask(f_r4, atr4, ob_h, ob_l, cfg_tight)
    assert not er_fail["keep_long"][20, 0]
    # Test stop_buffer_pct branch (atr_buffer == 0)
    cfg_pct = {"atr_idx": 1, "atr_buffer": 0.0, "stop_buffer_pct": 0.05}  # buf=5.3, risk=9.3, 1.5R=13.95 > room 10
    assert not compute_ext_room_mask(f_r4, atr4, ob_h, ob_l, cfg_pct)["keep_long"][20, 0]
    # Safe bit masking check (bit 3 = 1 | 2)
    ob_test = np.array([[0, 1, 2, 3]], dtype=np.int8)
    kl = np.array([[True, False, True, True]], dtype=bool)
    ks = np.array([[True, True, False, False]], dtype=bool)
    ob_out, _ = apply_directional_mask(ob_test, kl, ks, kl, ks, 4, True, True)
    assert ob_out.tolist() == [[0, 0, 0, 1]], f"Bitmasking error: {ob_out.tolist()}"
    _record("rule4_rule5_and_bitmasking", "20s dealing range, baseline stop geom (ATR & pct), daily bias, bit 1/2 masking exact.")

    # 5) Causal prefix-invariance on real cached data (1d, 2h, 1h) — future corruption + truncation + same-session leakage
    for tf, is_intra in (("1d", False), ("2h", True), ("1h", True)):
        args, _ = _load_cache_year(cache_dir, 2024, tf)
        o, h, l, c, atr, ob_h, ob_l = args[0], args[1], args[2], args[3], args[6], args[9], args[10]
        dates = _to_ymd_int(args[16])
        t_len = c.shape[0]
        # Pick cutoff mid-year; for intraday ensure cutoff is NOT last bar of session to catch same-session leakage!
        t_cut = int(t_len * 0.6)
        if is_intra:
            while t_cut < t_len - 2 and dates[t_cut + 1] != dates[t_cut]:
                t_cut += 1
        f_orig = compute_ict_features(o, h, l, c, atr[ATR14_IDX], ob_h, ob_l, dates, is_intra)

        # Future corruption test (multiply prices & ATR violently, invert, inject NaNs)
        o2, h2, l2, c2, a2, oh2, ol2 = [arr.copy() for arr in (o, h, l, c, atr[ATR14_IDX], ob_h, ob_l)]
        o2[t_cut + 1 :] *= 7.3
        h2[t_cut + 1 :] *= 9.9
        l2[t_cut + 1 :] *= 0.2
        c2[t_cut + 1 :] *= 5.1
        a2[t_cut + 1 :] *= 0.05
        oh2[t_cut + 1 :] *= 8.0
        ol2[t_cut + 1 :] *= 0.1
        if t_cut + 5 < t_len:
            c2[t_cut + 3 : t_cut + 5] = np.nan
        f_corr = compute_ict_features(o2, h2, l2, c2, a2, oh2, ol2, dates, is_intra)
        _assert_masks_equal(f_orig, f_corr, t_cut + 1, f"2024_{tf}_corrupt_future")

        # Hard truncation test
        f_trunc = compute_ict_features(
            o[: t_cut + 1], h[: t_cut + 1], l[: t_cut + 1], c[: t_cut + 1],
            atr[ATR14_IDX, : t_cut + 1], ob_h[: t_cut + 1], ob_l[: t_cut + 1],
            dates[: t_cut + 1], is_intra,
        )
        _assert_masks_equal(f_orig, f_trunc, t_cut + 1, f"2024_{tf}_truncate_future")
        _record(
            f"causal_prefix_invariance_2024_{tf}",
            f"Corrupt-future and truncate-future exact bit equality for t <= {t_cut}/{t_len - 1}.",
        )

    results["all_passed"] = True
    return results


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def _run_sim(
    args: tuple[np.ndarray, ...],
    p: np.ndarray,
    intraday: bool,
    bps: float,
    ob_mod: np.ndarray | None = None,
    adverse_market_sessions: int = 0,
) -> dict[str, float]:
    sim_args = args if ob_mod is None else (*args[:8], ob_mod, *args[9:])
    metrics, _ = ije.simulate(
        *sim_args, p, intraday, float(bps), 1.0, None, 0, int(adverse_market_sessions), 0.0
    )
    return dict(zip(METRIC_KEYS, (float(x) for x in metrics)))


def _reconcile_baseline(
    y_df: pd.DataFrame,
    frozen_entries: list[dict[str, Any]],
    scorecard_path: Path,
) -> pd.DataFrame:
    sc = pd.read_csv(scorecard_path).set_index("freeze_id")
    entry_map = {str(e["freeze_id"]): e for e in frozen_entries}
    base = y_df[y_df["variant"] == "baseline"]
    rec_rows: list[dict[str, Any]] = []
    for row in base.itertuples(index=False):
        fid = str(row.freeze_id)
        yr = int(row.year)
        bps = float(row.bps)
        sc_row = sc.loc[fid]
        ds = entry_map[fid].get("discovery_summary", {})
        ref_ret = np.nan
        ref_trades = np.nan
        ref_source = ""
        if yr in (2023, 2024) and bps == 5.0:
            ref_ret = float(sc_row[f"return_{yr}"])
            ref_trades = float(ds.get(f"trades_{yr}", np.nan))
            ref_source = "finalist_scorecard.csv(ret)+frozen.json(trades)"
        elif yr in (2025, 2026):
            bps_tag = "5bps" if bps == 5.0 else "10bps"
            ref_ret = float(sc_row[f"return_{yr}_{bps_tag}"])
            if bps == 5.0:
                ref_trades = float(sc_row[f"trades_{yr}"])
            ref_source = "finalist_scorecard.csv"
        else:
            ref_source = "not_in_scorecard_10bps_discovery"

        ret_diff = float(row.net_pct) - ref_ret if math.isfinite(ref_ret) else np.nan
        tr_diff = int(round(row.trades)) - int(round(ref_trades)) if math.isfinite(ref_trades) else np.nan
        ret_ok = (not math.isfinite(ref_ret)) or abs(ret_diff) <= 1e-4
        tr_ok = (not math.isfinite(ref_trades)) or tr_diff == 0
        rec_rows.append({
            "freeze_id": fid,
            "subject": row.subject,
            "year": yr,
            "bps": bps,
            "ref_source": ref_source,
            "ref_net_pct": ref_ret,
            "got_net_pct": float(row.net_pct),
            "ret_diff": ret_diff,
            "ref_trades": ref_trades,
            "got_trades": int(round(row.trades)),
            "trades_diff": tr_diff,
            "parity_ok": int(ret_ok and tr_ok),
        })
    return pd.DataFrame(rec_rows)


def _build_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    main_df = results_df[results_df["variant_kind"] != "placebo_hindsight_stratified"].copy()
    sum_rows: list[dict[str, Any]] = []
    for (fid, subj, tf, vname, vkind, bps), g in main_df.groupby(
        ["freeze_id", "subject", "tf", "variant", "variant_kind", "bps"], sort=False
    ):
        g_by_y = g.set_index("year")
        thr = int(TRADE_THRESHOLDS[tf])
        rets = [float(g_by_y.loc[y, "net_pct"]) if y in g_by_y.index else np.nan for y in ALL_YEARS]
        trs = [int(round(g_by_y.loc[y, "trades"])) if y in g_by_y.index else 0 for y in ALL_YEARS]
        dds = [float(g_by_y.loc[y, "maxdd_pct"]) if y in g_by_y.index else np.nan for y in ALL_YEARS]
        fees = [float(g_by_y.loc[y, "fees"]) if y in g_by_y.index else np.nan for y in ALL_YEARS]
        all_fin = all(math.isfinite(r) for r in rets)
        comp_4y = (float(np.prod([1.0 + r / 100.0 for r in rets]) - 1.0) * 100.0) if all_fin else np.nan
        disc_mean = float(np.mean(rets[:2])) if all(math.isfinite(r) for r in rets[:2]) else np.nan
        all_pos = int(all_fin and all(r > 0.0 for r in rets))
        all_tok = int(all(t >= thr for t in trs))
        kept_vals = g["kept_eligible_pct"].dropna().to_numpy(dtype=np.float64)
        sum_rows.append({
            "freeze_id": fid,
            "subject": subj,
            "tf": tf,
            "variant": vname,
            "variant_kind": vkind,
            "bps": float(bps),
            "trade_threshold": thr,
            "ret_2023": rets[0], "ret_2024": rets[1], "ret_2025": rets[2], "ret_2026": rets[3],
            "trades_2023": trs[0], "trades_2024": trs[1], "trades_2025": trs[2], "trades_2026": trs[3],
            "maxdd_2023": dds[0], "maxdd_2024": dds[1], "maxdd_2025": dds[2], "maxdd_2026": dds[3],
            "fees_total": float(np.nansum(fees)),
            "disc_mean_net_pct": disc_mean,
            "comp_4y_net_pct": comp_4y,
            "worst_year_net_pct": min(rets) if all_fin else np.nan,
            "worst_year_dd_pct": max(dds) if all(math.isfinite(d) for d in dds) else np.nan,
            "kept_eligible_pct_mean": float(kept_vals.mean()) if kept_vals.size else np.nan,
            "warmup_na_eligible_total": int(g["warmup_na_eligible"].sum()),
            "all_years_positive": all_pos,
            "all_years_trade_ok": all_tok,
            "all_years_pos_and_tok": int(all_pos and all_tok),
        })

    s_df = pd.DataFrame(sum_rows)
    # Mark whether variant is all-year positive (and trade_ok) under BOTH 5 and 10 bps.
    both_pos_map: dict[tuple[str, str], int] = {}
    both_robust_map: dict[tuple[str, str], int] = {}
    for (fid, vname), gg in s_df.groupby(["freeze_id", "variant"], sort=False):
        has_both = set(gg["bps"].tolist()) >= {5.0, 10.0}
        both_pos_map[(fid, vname)] = int(has_both and (gg["all_years_positive"] == 1).all())
        both_robust_map[(fid, vname)] = int(has_both and (gg["all_years_pos_and_tok"] == 1).all())
    s_df["all_years_pos_both_bps"] = [both_pos_map[(r.freeze_id, r.variant)] for r in s_df.itertuples(index=False)]
    s_df["all_years_pos_tok_both_bps"] = [both_robust_map[(r.freeze_id, r.variant)] for r in s_df.itertuples(index=False)]
    return s_df


def _build_report(
    out_dir: Path,
    results_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    rec_df: pd.DataFrame,
    placebo_df: pd.DataFrame,
    causal_res: dict[str, Any],
    best_singles: dict[str, str],
    craft_ref_df: pd.DataFrame | None,
) -> str:
    lines: list[str] = []
    lines.append("# ICT-Books Order-Block Repair Experiment Report")
    lines.append("")
    lines.append(
        "> **Evaluation Status:** 2023 and 2024 are **discovery** years; 2025 and 2026 are "
        "**previously seen historical checks**. No independent holdout exists in this study. "
        "Thin-sample and failed outputs are preserved in full. Placebo controls are hindsight-stratified "
        "and **non-deployable**. All candidate comparisons enforce full transaction costs (`fee_scale=1.0`) "
        "at both 5 and 10 bps slippage per side with zero unsupported carry."
    )
    lines.append("")

    # Section 1: Verdict
    lines.append("## Executive Verdict")
    lines.append("")
    ict_s = summary_df[summary_df["variant_kind"].isin(["single_rule", "2x2_cell", "ordered_sequence"])]
    robust_hits = ict_s[(ict_s["bps"] == 5.0) & (ict_s["all_years_pos_tok_both_bps"] == 1)]
    pos_hits = ict_s[(ict_s["bps"] == 5.0) & (ict_s["all_years_pos_both_bps"] == 1)]
    if robust_hits.empty:
        lines.append(
            "- **All-year profitability under both 5 and 10 bps AND meeting annual trade thresholds "
            "(15 daily / 25 2h / 40 1h):** **NONE** of the predeclared ICT-book rules, 2x2 cells, or "
            "ordered sequences passed."
        )
    else:
        desc = ", ".join(f"`{r.subject}:{r.variant}`" for r in robust_hits.itertuples(index=False))
        lines.append(
            f"- **All-year profitable under both 5 and 10 bps AND meeting annual trade thresholds:** {desc}."
        )
    if not pos_hits.empty and len(pos_hits) > len(robust_hits):
        thin = pos_hits[pos_hits["all_years_pos_tok_both_bps"] == 0]
        thin_desc = ", ".join(f"`{r.subject}:{r.variant}`" for r in thin.itertuples(index=False))
        lines.append(
            f"- **All-year positive under both 5 and 10 bps but BELOW annual trade thresholds (thin sample, non-robust):** {thin_desc}."
        )
    lines.append("")

    # Section 2: Hypotheses, PDF Citations, and Proxies
    lines.append("## Hypotheses, Local PDF Citations, and Proxy Notes")
    lines.append("")
    lines.append("| Rule | Local PDF & Pages | Operationalization | Why Tried |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(
        "| `sweep` | `ICT Liquidity Sweep and Liquidity Run PDF Download.pdf`, pp. 1–3 | "
        "Long: bar sweeps below prior completed session low (`l < p_low`) and closes back above (`c > p_low`); "
        "short mirror on prior high. Valid within current or preceding 3 valid bars. | "
        "Separates stop-hunt reversal rejections (sweeps) from breakout continuations (liquidity runs) before entry. |"
    )
    lines.append(
        "| `mss` | `ICT Market Structure Shift PDF Download.pdf`, pp. 1–4 | "
        "Directional close break of last confirmed 2L/2R opposite swing (pivot usable only after 2 right bars, "
        "before signal bar) with signed body >= 0.5 ATR(14) and >= 60% of range, within current or preceding 3 valid bars. "
        "Each swing level is deactivated once an MSS fires against it. | "
        "Requires displacement-backed structure shift rather than entering on passive/weak bounces. |"
    )
    lines.append(
        "| `fvg` | `ICT Fair Value Gap PDF Download.pdf`, pp. 1–4 | "
        "3-bar wick gap (`l[t] > h[t-2]` bull, `h[t] < l[t-2]` bear), gap >= 0.10 ATR(14) at close, "
        "middle signed body > 0.5 ATR(14); intraday restricted to same session; valid within last 3 valid bars. | "
        "Filters for institutional imbalance/inefficiency behind the order block. |"
    )
    lines.append(
        "| `discount_premium` | `Discount__Premium-TTrades_edu.pdf`, PDF pp. 3–6 (printed pp. 1–4; TOC PDF p. 2) | "
        "Proxy dealing range = 20 completed session highs/lows strictly before signal session. "
        "Long OB limit <= midpoint; short OB limit >= midpoint. | "
        "Avoids buying extended premium OBs (or shorting discounted OBs) where R:R is structurally poor. |"
    )
    lines.append(
        "| `ext_room_15r` | `Discount__Premium-TTrades_edu.pdf`, PDF pp. 3–6; "
        "`ICT Internal and External Range Liquidity PDF Download (1).pdf`, pp. 1–4 | "
        "Same 20-session proxy dealing range; require >= 1.5R room from baseline OB limit to external bound "
        "(20s high for long, 20s low for short) using baseline stop/risk geometry. Exit logic unchanged. | "
        "Tests whether sufficient room remains before external range liquidity opposes the trade. |"
    )
    lines.append(
        "| `daily_bias` | `ICT Daily Bias PDF Download.pdf`, pp. 1–4 | "
        "Mechanical proxy: prior completed session HH & HL vs preceding completed session for long; LH & LL for short. | "
        "Aligns entries with basic higher-level daily order-flow direction without discretionary HTF draws. |"
    )
    lines.append("")
    lines.append("**Explicit Proxy & Scope Disclosures:**")
    lines.append(
        "- The 20-session dealing range (`discount_premium`, `ext_room_15r`) and prior-session HH/HL comparison (`daily_bias`) "
        "are reproducible mechanical proxies, **not** canonical discretionary ICT dealing ranges or HTF bias narratives."
    )
    lines.append(
        "- `2022` is absent from `output/indian_joint/cache`, so `2023` experiences cold-start warmup (recorded in "
        "`warmup_na_eligible`). Years `2024`, `2025`, and `2026` warm up causally from the ticker-aligned preceding cached year."
    )
    lines.append(
        "- US ICT kill zones were **not** translated to NSE exchange hours, and no sub-hour features or accuracy claims "
        "are made (bars are >= 1h)."
    )
    lines.append(
        "- `raw_eligible_signals` and `kept_eligible_signals` are counted strictly over each setup's active universe "
        "(`0 : config['universe']`) and allowed `side_mode`."
    )
    lines.append(
        "- For `mss`, a confirmed swing level is deactivated when an MSS fires against it so continuation bars above the "
        "same already-broken swing do not repeatedly emit spurious shifts."
    )
    lines.append(
        "- **Why `daily_bias` retains `0.0%` on `1d` bars:** in `indian_joint_data.py` (`_compute_ob_and_clearance`), "
        "a raw bullish daily OB at bar `i` requires `l[i-1] < l[i-2]` (bearish: `h[i-1] > h[i-2]`). "
        "The mechanical prior-day HH+HL bias proxy requires `l[i-1] > l[i-2]` (bearish: `h[i-1] < h[i-2]`), "
        "which is algebraically mutually exclusive on daily bars. On intraday `2h`/`1h` bars the OB candle `i-1` is sub-daily, "
        "so `daily_bias` retains `37.5%` / `36.6%` of eligible signals."
    )
    lines.append(
        "- **Intraday `fvg` `Warmup NA` counts:** on `2h` and `1h`, `ready=False` includes the first 2 bars of "
        "**every** trading session where a new same-session 3-bar FVG cannot complete (`sess_bar_ord < 2`). "
        "A prior session's completed FVG may still satisfy `k - last_fvg_k <= 2` during those opening bars."
    )
    lines.append("")

    # Section 3: Reconciliation & Causal Verification
    lines.append("## Baseline Reconciliation & Causal Self-Tests")
    lines.append("")
    ref_rows = rec_df[rec_df["ref_net_pct"].notna()]
    n_ref = len(ref_rows)
    n_ref_ok = int(ref_rows["parity_ok"].sum())
    n_unref = len(rec_df) - n_ref
    max_ret_diff = float(ref_rows["ret_diff"].abs().max()) if n_ref else np.nan
    lines.append(
        f"- **Baseline parity:** {n_ref_ok}/{n_ref} referenced rows matched `finalist_scorecard.csv` "
        f"(and `frozen.json` `discovery_summary` for 2023/2024 trade counts), including 2025/2026 at both 5 and 10 bps "
        f"(max `|ret_diff|` = `{max_ret_diff:.2e}` percentage points; 0 trade-count mismatches). "
        f"The remaining {n_unref} rows are 2023/2024 at 10 bps, which are not stored in `finalist_scorecard.csv`."
    )
    n_ct = len(causal_res["checks"])
    n_ct_ok = sum(1 for ch in causal_res["checks"] if ch["passed"])
    lines.append(
        f"- **Causal & unit self-tests:** {n_ct_ok}/{n_ct} passed "
        "(rule exact-value fixtures, NaN-slot gap invariance, bit 1/2 directional masking, "
        "intraday session FVG guard, and corrupt-future / truncate-future prefix invariance on real `2024` 1d, 2h, and 1h caches)."
    )
    lines.append("")

    # Section 4: Fixed Comparators (b64ca02c)
    lines.append("## Fixed Comparators for Daily `b64ca02c`")
    lines.append("")
    lines.append("| Variant | Bps | 2023 (t) | 2024 (t) | 2025 (t) | 2026 (t) | Worst DD | All-Yr+ |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    b_sub = summary_df[
        (summary_df["subject"] == "b64ca02c")
        & (summary_df["variant"].isin(["baseline", "comp_adv_mkt_exit_1s", "comp_adv_mkt_exit_2s"]))
    ]
    for r in b_sub.itertuples(index=False):
        lines.append(
            f"| `{r.variant}` | {r.bps:.0f} | "
            f"{_fmt_pct(r.ret_2023)} ({r.trades_2023}) | {_fmt_pct(r.ret_2024)} ({r.trades_2024}) | "
            f"{_fmt_pct(r.ret_2025)} ({r.trades_2025}) | {_fmt_pct(r.ret_2026)} ({r.trades_2026}) | "
            f"{_fmt_num(r.worst_year_dd_pct)}% | {'Yes' if r.all_years_positive else 'No'} |"
        )
    if craft_ref_df is not None and not craft_ref_df.empty:
        rm = craft_ref_df[
            craft_ref_df["freeze_id"].str.contains("b64ca02c")
            & (craft_ref_df["variant"] == "rel_mom_and_market_exit")
        ]
        for bps in (5.0, 10.0):
            g = rm[rm["bps"] == bps].set_index("year")
            if set(ALL_YEARS).issubset(g.index):
                dd_max = float(g["maxdd_pct"].max())
                allp = all(float(g.loc[y, "net_pct"]) > 0.0 for y in ALL_YEARS)
                lines.append(
                    f"| `prior_diag:rel_mom_and_market_exit` (from `test_yearly.csv`) | {bps:.0f} | "
                    f"{_fmt_pct(g.loc[2023, 'net_pct'])} ({int(g.loc[2023, 'trades'])}) | "
                    f"{_fmt_pct(g.loc[2024, 'net_pct'])} ({int(g.loc[2024, 'trades'])}) | "
                    f"{_fmt_pct(g.loc[2025, 'net_pct'])} ({int(g.loc[2025, 'trades'])}) | "
                    f"{_fmt_pct(g.loc[2026, 'net_pct'])} ({int(g.loc[2026, 'trades'])}) | "
                    f"{_fmt_num(dd_max)}% | {'Yes' if allp else 'No'} |"
                )
    lines.append("")

    # Section 5: Per-Subject Results (5 & 10 bps, full retention & trade flags)
    lines.append("## ICT Rule Results by Subject (Full Retention & Trade-Threshold View)")
    lines.append("")
    ordered_show = ("baseline",) + SINGLE_RULES + TWOBYTWO_CELLS + ORDERED_RULES
    for subj in DEFAULT_SUBJECTS:
        sg = summary_df[summary_df["subject"] == subj]
        if sg.empty:
            continue
        tf = str(sg["tf"].iloc[0])
        thr = int(TRADE_THRESHOLDS[tf])
        lines.append(f"### `{subj}` (`{tf}`, trade threshold >= {thr}/yr)")
        lines.append("")
        lines.append(
            "| Variant | Bps | Kept% | Warmup NA | 2023 (t) | 2024 (t) | 2025 (t) | 2026 (t) | "
            "4y Comp | Worst DD | Fees | All+ | Thr OK |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        )
        for vname in ordered_show:
            vg = sg[sg["variant"] == vname].sort_values("bps")
            for r in vg.itertuples(index=False):
                lines.append(
                    f"| `{r.variant}` | {r.bps:.0f} | {_fmt_num(r.kept_eligible_pct_mean, 1)}% | "
                    f"{r.warmup_na_eligible_total} | "
                    f"{_fmt_pct(r.ret_2023)} ({r.trades_2023}) | {_fmt_pct(r.ret_2024)} ({r.trades_2024}) | "
                    f"{_fmt_pct(r.ret_2025)} ({r.trades_2025}) | {_fmt_pct(r.ret_2026)} ({r.trades_2026}) | "
                    f"{_fmt_pct(r.comp_4y_net_pct)} | {_fmt_num(r.worst_year_dd_pct)}% | "
                    f"{r.fees_total:,.0f} | {'Yes' if r.all_years_positive else 'No'} | "
                    f"{'Yes' if r.all_years_trade_ok else 'THIN'} |"
                )
        lines.append("")

    # Section 6: 2x2 sweep x mss and ordered sequence commentary
    lines.append("## 2x2 `sweep x mss` & Ordered Sequence Summary (5 bps, 4-year avg)")
    lines.append("")
    lines.append("| Subject | Cell / Sequence | Kept% | Disc Mean (23/24) | Check Mean (25/26) | 2026 (t) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for subj in DEFAULT_SUBJECTS:
        sg = summary_df[(summary_df["subject"] == subj) & (summary_df["bps"] == 5.0)]
        for vname in TWOBYTWO_CELLS + ORDERED_RULES:
            row = sg[sg["variant"] == vname]
            if row.empty:
                continue
            r = row.iloc[0]
            chk_m = 0.5 * (float(r["ret_2025"]) + float(r["ret_2026"]))
            lines.append(
                f"| `{subj}` | `{vname}` | {_fmt_num(r['kept_eligible_pct_mean'], 1)}% | "
                f"{_fmt_pct(r['disc_mean_net_pct'])} | {_fmt_pct(chk_m)} | "
                f"{_fmt_pct(r['ret_2026'])} ({int(r['trades_2026'])}) |"
            )
    lines.append("")

    # Section 7: Fixed-density matched placebo controls
    lines.append("## Fixed-Density Matched Placebo Controls (Hindsight-Stratified, Non-Deployable)")
    lines.append("")
    lines.append(
        "Each target rule is compared against 5 deterministic seeds keeping the **exact same count** of "
        "baseline signals per `(ticker, year_month, side)` stratum (`density_exact_match=1` for every run). "
        "Best single rule per subject was selected strictly on 2023/2024 discovery mean return at 5 bps "
        "(preferring rules meeting the trade threshold)."
    )
    lines.append("")
    lines.append(
        "| Subject | Target Rule | Bps | Year | Target Net% (t) | Placebo Mean Net% (range) | Target - Placebo Mean |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    if not placebo_df.empty:
        for (subj, tgt, bps, yr), pg in placebo_df.groupby(
            ["subject", "placebo_target", "bps", "year"], sort=False
        ):
            t_ret = float(pg["target_net_pct"].iloc[0])
            t_tr = int(pg["target_trades"].iloc[0])
            p_mean = float(pg["net_pct"].mean())
            p_min = float(pg["net_pct"].min())
            p_max = float(pg["net_pct"].max())
            lines.append(
                f"| `{subj}` | `{tgt}` | {bps:.0f} | {int(yr)} | "
                f"{_fmt_pct(t_ret)} ({t_tr}) | {_fmt_pct(p_mean)} [{_fmt_pct(p_min)}, {_fmt_pct(p_max)}] | "
                f"{_fmt_pct(t_ret - p_mean)} |"
            )
    lines.append("")
    lines.append("**Selected best discovery single per subject (2023/24, 5 bps):** " + ", ".join(
        f"`{s}` -> `{best_singles[s]}`" for s in DEFAULT_SUBJECTS if s in best_singles
    ))
    lines.append("")

    # Section 8: Key profitability / retention tradeoffs
    lines.append("## Profitability and Retention Tradeoffs")
    lines.append("")
    for subj in DEFAULT_SUBJECTS:
        sg5 = summary_df[(summary_df["subject"] == subj) & (summary_df["bps"] == 5.0)]
        sg10 = summary_df[(summary_df["subject"] == subj) & (summary_df["bps"] == 10.0)]
        if sg5.empty:
            continue
        base5 = sg5[sg5["variant"] == "baseline"].iloc[0]
        base10 = sg10[sg10["variant"] == "baseline"].iloc[0]
        ict5 = sg5[sg5["variant_kind"].isin(["single_rule", "ordered_sequence"])]
        active26 = ict5[ict5["trades_2026"] > 0]
        best26 = (active26 if not active26.empty else ict5).sort_values("ret_2026", ascending=False).iloc[0]
        best_comp = ict5.sort_values("comp_4y_net_pct", ascending=False).iloc[0]
        lines.append(
            f"- **`{subj}`:** Baseline 5/10 bps 2026 = {_fmt_pct(base5['ret_2026'])} / {_fmt_pct(base10['ret_2026'])} "
            f"(4y comp {_fmt_pct(base5['comp_4y_net_pct'])} / {_fmt_pct(base10['comp_4y_net_pct'])}). "
            f"Best active 2026 single/ordered ICT rule (5 bps, `trades_2026 > 0`): `{best26['variant']}` at {_fmt_pct(best26['ret_2026'])} "
            f"(kept {_fmt_num(best26['kept_eligible_pct_mean'], 1)}%, 2023/24={_fmt_pct(best26['ret_2023'])}/{_fmt_pct(best26['ret_2024'])}, "
            f"2025={_fmt_pct(best26['ret_2025'])}, min trades={int(min(best26['trades_2023'], best26['trades_2024'], best26['trades_2025'], best26['trades_2026']))}). "
            f"Best 4y compounded single/ordered ICT rule (5 bps): `{best_comp['variant']}` at {_fmt_pct(best_comp['comp_4y_net_pct'])} "
            f"(kept {_fmt_num(best_comp['kept_eligible_pct_mean'], 1)}%, 2026={_fmt_pct(best_comp['ret_2026'])})."
        )
    lines.append("")
    lines.append("**Key Cross-Rule Takeaways:**")
    lines.append(
        "- **No deployable ICT repair achieved robust all-year profitability:** `b6bc7575:fvg` is the only rule positive in all four years "
        "at both 5 and 10 bps, but it executes only 2–8 trades/yr versus the 40/yr threshold (non-robust thin sample)."
    )
    lines.append(
        "- **Ordered `sweep_then_mss` did not outperform fixed-density placebos or simpler cells consistently:** "
        "it trailed its matched placebo in 3/4 years on `b64ca02c` and 4/4 years on `ea6ac8df` at both cost levels, "
        "while `sweep_then_mss_then_fvg` starved entries to 0–1/yr on three of four setups."
    )
    lines.append(
        "- **Intraday `daily_bias` was the strongest discovery-selected active single rule**, especially on `9fe45c15` "
        "(+55.51% 4y comp at 5 bps, beating its fixed-density placebo in 2023–2025 with >=33 trades/yr), "
        "yet it still lost in 2026 (-1.76% at 5 bps / -3.30% at 10 bps)."
    )
    lines.append(
        "- **Two-session adverse benchmark exit (`comp_adv_mkt_exit_2s`) on `b64ca02c`** preserved more 2024 return than "
        "the 1-session exit (+22.45%/+20.10% vs +12.48%/+9.43%), but degraded 2026 to -6.85%/-6.62% (worse than baseline -4.75%/-5.89%)."
    )
    lines.append("")

    # Section 9: Reproducibility & Artifact Links
    lines.append("## Exact Executed Command & Artifacts")
    lines.append("")
    lines.append("```powershell")
    lines.append(EXECUTED_CMD)
    lines.append("```")
    lines.append("")
    lines.append(
        "- [results.csv](results.csv) — full year x bps x subject x variant metrics and coverage"
    )
    lines.append("- [summary.csv](summary.csv) — rolled-up 4-year summary and trade-threshold robustness flags")
    lines.append("- [reconciliation.csv](reconciliation.csv) — baseline parity checks")
    lines.append("- [placebo.csv](placebo.csv) — fixed-density hindsight-stratified placebo runs")
    lines.append("- [causal_tests.json](causal_tests.json) — unit and causal prefix-invariance test log")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_experiment(
    cache_dir: Path,
    frozen_path: Path,
    out_dir: Path,
    subjects_sel: tuple[str, ...],
) -> int:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = frozen_path.parent / "finalist_scorecard.csv"

    print("=== Phase 1: Causal & Unit Self-Tests ===", flush=True)
    causal_res = run_self_tests(cache_dir)
    (out_dir / "causal_tests.json").write_text(
        json.dumps(causal_res, indent=2, default=_json_default), encoding="utf-8"
    )

    print("=== Phase 2: Load Frozen Manifest & Precompute Causal ICT Features ===", flush=True)
    entries = _load_manifest_entries(frozen_path)
    subjects = _select_subjects(entries, subjects_sel)
    needed_tfs = sorted({str(e["tf"]) for e in subjects})

    data_cache: dict[tuple[int, str], tuple[tuple[np.ndarray, ...], list[str]]] = {}
    feat_cache: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for tf in needed_tfs:
        is_intra_tf = tf != "1d"
        for year in ALL_YEARS:
            args, symbols = _load_cache_year(cache_dir, year, tf)
            prev_pack = _try_load_prev_year(cache_dir, year - 1, tf)
            data_cache[(year, tf)] = (args, symbols)
            o, h, l, c, atr, ob_h, ob_l, dates, _, offset = _align_with_prev(args, symbols, prev_pack)
            t_f0 = time.perf_counter()
            feat_cache[(year, tf)] = compute_ict_features(
                o, h, l, c, atr[ATR14_IDX], ob_h, ob_l, dates, is_intra_tf, offset=offset
            )
            print(
                f"  features ready: {year}_{tf} (T={c.shape[0] - offset}, warmup_rows={offset}, "
                f"elapsed={time.perf_counter() - t_f0:.2f}s)",
                flush=True,
            )

    print("=== Phase 3: Run Baseline, Fixed Comparators, and Predeclared ICT Variants ===", flush=True)
    rows: list[dict[str, Any]] = []
    # Store per-(subject, year) active mask dicts for placebo generation in Phase 4.
    subject_masks: dict[tuple[str, int], dict[str, dict[str, np.ndarray]]] = {}

    for entry in subjects:
        fid = str(entry["freeze_id"])
        subj = _short_id(entry)
        tf = str(entry["tf"])
        intraday = bool(entry["intraday"])
        cfg = dict(entry["config"])
        p = config_to_param_array(cfg)
        side_mode = int(cfg["side_mode"])
        allow_long = side_mode in (0, 2)
        allow_short = intraday and side_mode in (1, 2)
        univ_n = min(int(cfg["universe"]), 160)
        thr = int(TRADE_THRESHOLDS[tf])
        print(f"  subject {subj} ({fid}, tf={tf}, intraday={intraday}, side_mode={side_mode}, U={univ_n})", flush=True)

        for year in ALL_YEARS:
            args, _ = data_cache[(year, tf)]
            feats = feat_cache[(year, tf)]
            ob_raw = np.asarray(args[8], dtype=np.int8)
            univ_eff = min(univ_n, ob_raw.shape[1])
            split = "discovery" if year in DISCOVERY_YEARS else "previously_seen_historical_check"

            bull_u = (ob_raw[:, :univ_eff] & np.int8(1)) != 0
            bear_u = (ob_raw[:, :univ_eff] & np.int8(2)) != 0
            raw_b = int(bull_u.sum())
            raw_s = int(bear_u.sum())
            raw_elig = (raw_b if allow_long else 0) + (raw_s if allow_short else 0)
            base_cov = {
                "raw_bull_signals": raw_b,
                "kept_bull_signals": raw_b,
                "warmup_na_bull": 0,
                "raw_bear_signals": raw_s,
                "kept_bear_signals": raw_s,
                "warmup_na_bear": 0,
                "raw_eligible_signals": raw_elig,
                "kept_eligible_signals": raw_elig,
                "kept_eligible_pct": 100.0 if raw_elig > 0 else np.nan,
                "warmup_na_eligible": 0,
                "raw_signals_both_bits": int((bull_u & bear_u).sum()),
            }

            def _emit(
                vname: str,
                cov: dict[str, Any],
                m: dict[str, float],
                adv_sess: int = 0,
                p_seed: str = "",
                p_tgt: str = "",
                vkind_override: str | None = None,
                deployable: int = 1,
            ) -> None:
                rows.append({
                    "freeze_id": fid,
                    "subject": subj,
                    "tf": tf,
                    "intraday": int(intraday),
                    "side_mode": side_mode,
                    "universe": univ_eff,
                    "trade_threshold": thr,
                    "year": year,
                    "split": split,
                    "bps": bps,
                    "fee_scale": 1.0,
                    "adverse_market_sessions": adv_sess,
                    "variant": vname,
                    "variant_kind": vkind_override or VARIANT_KINDS[vname],
                    "placebo_seed": p_seed,
                    "placebo_target": p_tgt,
                    "deployable": deployable,
                    "rule_desc": RULE_DESCS.get(vname, f"Fixed-density placebo for {p_tgt} seed={p_seed}"),
                    **cov,
                    **m,
                    "trades_ge_threshold": int(round(m["trades"]) >= thr),
                    "net_positive": int(m["net_pct"] > 0.0),
                })

            # Baseline
            for bps in BPS_LIST:
                _emit("baseline", base_cov, _run_sim(args, p, intraday, bps))

            # Fixed adverse-benchmark-exit comparators for daily b64ca02c
            if subj == "b64ca02c":
                for adv_s, cname in ((1, "comp_adv_mkt_exit_1s"), (2, "comp_adv_mkt_exit_2s")):
                    for bps in BPS_LIST:
                        _emit(cname, base_cov, _run_sim(args, p, intraday, bps, adverse_market_sessions=adv_s), adv_sess=adv_s)

            # Build all ICT masks for this (subject, year)
            ext_mask = compute_ext_room_mask(feats, args[6], args[9], args[10], cfg)
            all_masks: dict[str, dict[str, np.ndarray]] = dict(feats["masks"])
            all_masks["ext_room_15r"] = ext_mask
            subject_masks[(subj, year)] = all_masks

            for vname in ICT_VARIANTS:
                mk = all_masks[vname]
                ob_mod, cov = apply_directional_mask(
                    ob_raw,
                    mk["keep_long"], mk["keep_short"],
                    mk["ready_long"], mk["ready_short"],
                    univ_eff, allow_long, allow_short,
                )
                for bps in BPS_LIST:
                    _emit(vname, cov, _run_sim(args, p, intraday, bps, ob_mod=ob_mod))

    results_df = pd.DataFrame(rows)
    base_lookup = (
        results_df[results_df["variant"] == "baseline"]
        .set_index(["freeze_id", "bps", "year"])["net_pct"]
        .to_dict()
    )
    results_df["delta_net_vs_base"] = [
        float(r.net_pct) - float(base_lookup[(r.freeze_id, r.bps, r.year)])
        for r in results_df.itertuples(index=False)
    ]

    print("=== Phase 4: Reconcile Baseline Against Prior Scorecard ===", flush=True)
    rec_df = _reconcile_baseline(results_df, entries, scorecard_path)
    rec_df.to_csv(out_dir / "reconciliation.csv", index=False)
    for r in rec_df.itertuples(index=False):
        status = "OK" if r.parity_ok else "FAIL"
        print(
            f"  [{status}] {r.subject} {r.year} {r.bps:.0f}bps: got={r.got_net_pct:.6f}% "
            f"ref={r.ref_net_pct if math.isfinite(r.ref_net_pct) else 'n/a'} "
            f"trades={r.got_trades} ref_trades={r.ref_trades if math.isfinite(r.ref_trades) else 'n/a'}",
            flush=True,
        )
    if not (rec_df["parity_ok"] == 1).all():
        raise RuntimeError("Baseline parity check FAILED; see reconciliation.csv")

    print("=== Phase 5: Fixed-Density Matched Placebo Controls ===", flush=True)
    prelim_sum = _build_summary(results_df)
    best_singles: dict[str, str] = {}
    placebo_rows: list[dict[str, Any]] = []
    placebo_result_rows: list[dict[str, Any]] = []

    for entry in subjects:
        fid = str(entry["freeze_id"])
        subj = _short_id(entry)
        tf = str(entry["tf"])
        intraday = bool(entry["intraday"])
        cfg = dict(entry["config"])
        p = config_to_param_array(cfg)
        side_mode = int(cfg["side_mode"])
        allow_long = side_mode in (0, 2)
        allow_short = intraday and side_mode in (1, 2)
        univ_n = min(int(cfg["universe"]), 160)
        thr = int(TRADE_THRESHOLDS[tf])

        # Select best registered single strictly on 2023/2024 discovery at 5 bps.
        s5 = prelim_sum[
            (prelim_sum["subject"] == subj)
            & (prelim_sum["bps"] == 5.0)
            & (prelim_sum["variant"].isin(SINGLE_RULES))
        ].copy()
        s5["disc_tok"] = (s5["trades_2023"] >= thr) & (s5["trades_2024"] >= thr)
        pool = s5[s5["disc_tok"]] if s5["disc_tok"].any() else s5[s5["trades_2023"] + s5["trades_2024"] > 0]
        if pool.empty:
            pool = s5
        best_single = str(pool.sort_values("disc_mean_net_pct", ascending=False).iloc[0]["variant"])
        best_singles[subj] = best_single

        targets = list(dict.fromkeys(["sweep_then_mss", best_single]))
        print(f"  placebo targets for {subj}: {targets} (seeds={len(PLACEBO_SEEDS)})", flush=True)

        tgt_lookup = (
            results_df[(results_df["subject"] == subj) & (results_df["variant"].isin(targets))]
            .set_index(["variant", "year", "bps"])
        )

        for tgt in targets:
            for year in ALL_YEARS:
                args, _ = data_cache[(year, tf)]
                ob_raw = np.asarray(args[8], dtype=np.int8)
                univ_eff = min(univ_n, ob_raw.shape[1])
                mk = subject_masks[(subj, year)][tgt]
                split = "discovery" if year in DISCOVERY_YEARS else "previously_seen_historical_check"

                for seed in PLACEBO_SEEDS:
                    pl_kl, pl_ks, pmeta = build_fixed_density_placebo(
                        ob_raw, args[16], mk["keep_long"], mk["keep_short"], univ_eff, seed
                    )
                    ob_pl, cov = apply_directional_mask(
                        ob_raw, pl_kl, pl_ks,
                        np.ones_like(pl_kl), np.ones_like(pl_ks),
                        univ_eff, allow_long, allow_short,
                    )
                    vname = f"placebo_{tgt}_s{seed}"
                    for bps in BPS_LIST:
                        m = _run_sim(args, p, intraday, bps, ob_mod=ob_pl)
                        t_row = tgt_lookup.loc[(tgt, year, bps)]
                        placebo_rows.append({
                            "freeze_id": fid,
                            "subject": subj,
                            "tf": tf,
                            "year": year,
                            "split": split,
                            "bps": bps,
                            "placebo_target": tgt,
                            "placebo_seed": seed,
                            "deployable": 0,
                            "density_exact_match": pmeta["density_exact_match"],
                            "target_kept_eligible": int(t_row["kept_eligible_signals"]),
                            "placebo_kept_eligible": int(cov["kept_eligible_signals"]),
                            "target_net_pct": float(t_row["net_pct"]),
                            "target_trades": int(round(t_row["trades"])),
                            "net_pct": m["net_pct"],
                            "maxdd_pct": m["maxdd_pct"],
                            "trades": int(round(m["trades"])),
                            "fees": m["fees"],
                            "target_minus_placebo_net_pct": float(t_row["net_pct"]) - m["net_pct"],
                        })
                        placebo_result_rows.append({
                            "freeze_id": fid,
                            "subject": subj,
                            "tf": tf,
                            "intraday": int(intraday),
                            "side_mode": side_mode,
                            "universe": univ_eff,
                            "trade_threshold": thr,
                            "year": year,
                            "split": split,
                            "bps": bps,
                            "fee_scale": 1.0,
                            "adverse_market_sessions": 0,
                            "variant": vname,
                            "variant_kind": "placebo_hindsight_stratified",
                            "placebo_seed": str(seed),
                            "placebo_target": tgt,
                            "deployable": 0,
                            "rule_desc": f"Hindsight-stratified placebo matching {tgt} by (ticker, month, side), seed={seed}.",
                            **cov,
                            **m,
                            "trades_ge_threshold": int(round(m["trades"]) >= thr),
                            "net_positive": int(m["net_pct"] > 0.0),
                            "delta_net_vs_base": m["net_pct"] - float(base_lookup[(fid, bps, year)]),
                        })

    placebo_df = pd.DataFrame(placebo_rows)
    assert (placebo_df["density_exact_match"] == 1).all(), "Placebo stratum density mismatch!"
    assert (placebo_df["target_kept_eligible"] == placebo_df["placebo_kept_eligible"]).all(), (
        "Placebo total eligible count mismatch!"
    )

    full_results_df = pd.concat([results_df, pd.DataFrame(placebo_result_rows)], ignore_index=True)
    summary_df = _build_summary(full_results_df)

    # Save artifacts
    full_results_df.to_csv(out_dir / "results.csv", index=False)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    placebo_df.to_csv(out_dir / "placebo.csv", index=False)

    craft_ref_path = out_dir.parent / "test_yearly.csv"
    craft_ref_df = pd.read_csv(craft_ref_path) if craft_ref_path.is_file() else None
    report_md = _build_report(
        out_dir, full_results_df, summary_df, rec_df, placebo_df, causal_res, best_singles, craft_ref_df
    )
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    # Console summary
    robust_hits = summary_df[
        summary_df["variant_kind"].isin(["single_rule", "2x2_cell", "ordered_sequence"])
        & (summary_df["bps"] == 5.0)
        & (summary_df["all_years_pos_tok_both_bps"] == 1)
    ]
    print(
        f"=== DONE in {time.perf_counter() - t0:.2f}s | rows={len(full_results_df)} | "
        f"placebo_rows={len(placebo_df)} | all_yr_pos_tok_both_bps={len(robust_hits)} ===",
        flush=True,
    )
    print(f"Artifacts written under: {out_dir}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ICT-books-based causal OB repair experiment.")
    p.add_argument("--cache", type=Path, default=Path("output/indian_joint/cache"))
    p.add_argument("--frozen", type=Path, default=Path("output/indian_joint/frozen.json"))
    p.add_argument("--out", type=Path, default=Path("output/indian_ob_craft/ict_books"))
    return p


def main(argv: list[str] | None = None) -> int:
    cli = build_parser().parse_args(argv)
    return run_experiment(cli.cache, cli.frozen, cli.out, DEFAULT_SUBJECTS)


if __name__ == "__main__":
    raise SystemExit(main())
