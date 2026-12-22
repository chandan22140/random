"""Causal caption-traced structure & liquidity patches for NSE ICT research.

Implements the ``structure`` branch loaded by
``indian_ict_wide_caption_signals.py`` for the 12 scoped slugs:
  irl_to_erl, erl_to_irl, sons, htf_sons, broadening_reversal,
  liquidity_sweep, liquidity_run, turtle_soup, ote_retracement,
  smt_niftybees, rs_nifty_proxy, daily_bias_pullback.

All rules trace directly to the 15 assigned transcripts (logged with
timestamps in ``experiments/ict_caption_structure.json``) plus local PDFs for
Turtle Soup, Liquidity Sweep/Run, and HRLR/LRLR.

Contract:
  PATCHES[slug](features, profile) -> (side, entry, stop_anchor, policy, target)
    - side:        int8  [T, N] in {-1, 0, 1}
    - entry:       float32 [T, N] (NaN where inactive)
    - stop_anchor: float32 [T, N] (NaN where inactive)
    - policy:      scalar Python int (0 = limit touch, 3 = next available open)
    - target:      float32 [T, N] absolute price known at signal bar, or None
                   when the source does not define a mechanical target.
                   Non-None target NaN denotes no eligible target.

Strictly causal: no future bars, no invented NSE session alignment, no absent
external data (no 30s/1m sub-minute bars, no ES/NQ/YM futures, no FX killzones).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

import indian_ict_wide_signals as base


SignalResult = Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]


# ---------------------------------------------------------------------------
# Shared causal helpers
# ---------------------------------------------------------------------------

def _validate_profile(profile: int) -> int:
    if isinstance(profile, bool) or int(profile) not in base.VALID_PROFILES:
        raise ValueError(f"profile must be in {base.VALID_PROFILES}, got {profile!r}")
    return int(profile)


def _clean_target(
    side: np.ndarray,
    entry: np.ndarray,
    raw_target: np.ndarray,
) -> np.ndarray:
    """Return float32 target strictly on the profit side of entry; else NaN."""
    tgt = np.asarray(raw_target, dtype=np.float32)
    e = np.asarray(entry, dtype=np.float32)
    ok_num = np.isfinite(tgt) & np.isfinite(e) & (tgt > 0.0) & (e > 0.0)
    eps = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e), e, np.float32(1.0)), np.float32(1.0))
    long_ok = (side == 1) & ok_num & (tgt > e + eps)
    short_ok = (side == -1) & ok_num & (tgt + eps < e)
    return np.where(long_ok | short_ok, tgt, np.nan).astype(np.float32)


def _finalize_with_target(
    side: np.ndarray,
    entry: np.ndarray,
    stop: np.ndarray,
    features: Dict[str, Any],
    policy: int,
    raw_target: Optional[np.ndarray],
    require_target: bool = False,
) -> SignalResult:
    """Finalize signal via base helper and align optional absolute target."""
    s, e, st, pol = base._finalize_signal(side, entry, stop, features, policy)
    if raw_target is None:
        return s, e, st, int(pol), None

    tgt = _clean_target(s, e, raw_target)
    if require_target:
        keep = (s != 0) & np.isfinite(tgt)
        s = np.where(keep, s, np.int8(0)).astype(np.int8)
        e = np.where(keep, e, np.nan).astype(np.float32)
        st = np.where(keep, st, np.nan).astype(np.float32)
        tgt = np.where(keep, tgt, np.nan).astype(np.float32)
    return s, e, st, int(pol), tgt


def _pick_first_valid_target(
    primary: np.ndarray,
    fallback: np.ndarray,
    entry: np.ndarray,
    is_long: bool,
) -> np.ndarray:
    """Choose primary level if strictly on profit side of entry, else fallback."""
    e_safe = np.where(np.isfinite(entry), entry, np.float32(1.0))
    eps = np.float32(1e-6) * np.maximum(e_safe, np.float32(1.0))
    if is_long:
        ok_p = np.isfinite(primary) & np.isfinite(entry) & (primary > entry + eps)
        ok_f = np.isfinite(fallback) & np.isfinite(entry) & (fallback > entry + eps)
    else:
        ok_p = np.isfinite(primary) & np.isfinite(entry) & (primary + eps < entry)
        ok_f = np.isfinite(fallback) & np.isfinite(entry) & (fallback + eps < entry)
    return np.where(ok_p, primary, np.where(ok_f, fallback, np.nan)).astype(np.float32)


def _get_completed_week_bias(f: Dict[str, Any]) -> np.ndarray:
    """Reuse completed_week_bias if cached, else compute causally from week_id."""
    cached = f.get("completed_week_bias")
    if cached is not None:
        return cached
    periods = base._compute_group_ohlc(
        f["o"], f["h"], f["l"], f["c"], f["valid"],
        f["week_id"], need_running=False, need_prev2_bias=True,
    )
    return periods["daily_bias"]


def _get_bench_structure(f: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal 1D benchmark ms_trend, prev_sess_h/l, and running sess_h/l."""
    T = f["shape"][0]
    bo = f["bench_o"][:, None]
    bh = f["bench_h"][:, None]
    bl = f["bench_l"][:, None]
    bc = f["bench_c"][:, None]
    bv = f["bench_valid"][:, None]
    bat = f["bench_atr14"][:, None]
    sw = base._compute_swings_and_structure(bh, bl, bc, bv, bat)
    b_trend = sw["ms_trend"][:, 0]
    grp = base._compute_group_ohlc(
        bo, bh, bl, bc, bv, f["session_id"], need_running=True, need_prev2_bias=False
    )
    return (
        b_trend,
        grp["prev_h"][:, 0],
        grp["prev_l"][:, 0],
        grp["run_h"][:, 0],
        grp["run_l"][:, 0],
    ) if T > 0 else (b_trend, np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.float32))


# ---------------------------------------------------------------------------
# 1. irl_to_erl (3OivsP1j_UE, mwmWNCTEYtY, MlMsG7li9zY)
# ---------------------------------------------------------------------------

def _patch_irl_to_erl(f: Dict[str, Any], profile: int) -> SignalResult:
    """Internal FVG tag (with invalidation & discount/premium) -> ERL target.

    Research assumptions:
    - Single-TF 2L2R dealing range proxy (no multi-TF HTF/LTF FVG nesting).
    - Invalidates tracked FVG if a bar closes beyond its far edge (inversion,
      per 3OivsP1j_UE 03:27).
    - Profiles 0/1 require discount/premium alignment (MlMsG7li9zY 00:43-01:55).
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]

    min_dr = np.float32((2.00, 3.00, 1.40)[p])
    min_gap = np.float32((0.10, 0.20, 0.05)[p])
    tag_lb = (5, 3, 8)[p]
    fvg_max_age = (25, 18, 35)[p]
    k_disp = np.float32((0.80, 1.20, 0.50)[p])
    req_pd = p in (0, 1)

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    ib_lo = np.full(N, np.nan, dtype=np.float32)
    ib_hi = np.full(N, np.nan, dtype=np.float32)
    ib_ext = np.full(N, np.nan, dtype=np.float32)
    ib_age = np.full(N, 9999, dtype=np.int32)
    ib_tag = np.full(N, 9999, dtype=np.int32)

    is_lo = np.full(N, np.nan, dtype=np.float32)
    is_hi = np.full(N, np.nan, dtype=np.float32)
    is_ext = np.full(N, np.nan, dtype=np.float32)
    is_age = np.full(N, 9999, dtype=np.int32)
    is_tag = np.full(N, 9999, dtype=np.int32)

    body = np.abs(c - o)
    for t in range(4, T):
        ib_age += 1
        is_age += 1
        ib_tag += 1
        is_tag += 1
        vm = v[t] & np.isfinite(atr[t])
        dr_ok = vm & np.isfinite(lsh[t]) & np.isfinite(lsl[t]) & ((lsh[t] - lsl[t]) >= min_dr * atr[t])

        # Stage 2: displacement toward ERL after respected internal FVG tag
        bull = (
            dr_ok
            & (ib_age <= fvg_max_age)
            & (ib_tag >= 1)
            & (ib_tag <= tag_lb)
            & np.isfinite(ib_ext)
            & (c[t] >= ib_lo)
            & (c[t] > o[t])
            & (body[t] >= k_disp * atr[t])
            & ((lsh[t] - c[t]) >= np.float32(0.5) * atr[t])
        )
        bear = (
            dr_ok
            & (is_age <= fvg_max_age)
            & (is_tag >= 1)
            & (is_tag <= tag_lb)
            & np.isfinite(is_ext)
            & (c[t] <= is_hi)
            & (c[t] < o[t])
            & (body[t] >= k_disp * atr[t])
            & ((c[t] - lsl[t]) >= np.float32(0.5) * atr[t])
        )
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = np.minimum(ib_lo[only_b], ib_ext[only_b])
            target[t, only_b] = lsh[t, only_b]
            ib_age[only_b] = 9999
            ib_tag[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = np.maximum(is_hi[only_s], is_ext[only_s])
            target[t, only_s] = lsl[t, only_s]
            is_age[only_s] = 9999
            is_tag[only_s] = 9999

        # Invalidate internal FVGs decisively closed through (inversion, not respect)
        inv_b = vm & (ib_age <= fvg_max_age) & np.isfinite(ib_lo) & (c[t] < ib_lo)
        inv_s = vm & (is_age <= fvg_max_age) & np.isfinite(is_hi) & (c[t] > is_hi)
        if np.any(inv_b):
            ib_age[inv_b] = 9999
            ib_tag[inv_b] = 9999
            ib_ext[inv_b] = np.nan
        if np.any(inv_s):
            is_age[inv_s] = 9999
            is_tag[inv_s] = 9999
            is_ext[inv_s] = np.nan

        # Stage 1: record tag of valid un-inverted internal FVG (and track wick extreme)
        tb = vm & (ib_age >= 1) & (ib_age <= fvg_max_age) & (l[t] <= ib_hi) & (c[t] >= ib_lo)
        ts = vm & (is_age >= 1) & (is_age <= fvg_max_age) & (h[t] >= is_lo) & (c[t] <= is_hi)
        if np.any(tb):
            ib_ext[tb] = np.where(ib_tag[tb] <= tag_lb, np.minimum(ib_ext[tb], l[t, tb]), l[t, tb])
            ib_tag[tb] = 0
        if np.any(ts):
            is_ext[ts] = np.where(is_tag[ts] <= tag_lb, np.maximum(is_ext[ts], h[t, ts]), h[t, ts])
            is_tag[ts] = 0

        # Register new internal FVGs strictly inside dealing range (discount/premium gated on p=0,1)
        eq = np.float32(0.5) * (lsh[t] + lsl[t])
        f_mid = np.float32(0.5) * (flo[t] + fhi[t])
        gap_ok = (fhi[t] - flo[t]) >= min_gap * atr[t]
        nb = dr_ok & bf[t] & gap_ok & (flo[t] > lsl[t]) & (fhi[t] < lsh[t])
        ns = dr_ok & sf[t] & gap_ok & (flo[t] > lsl[t]) & (fhi[t] < lsh[t])
        if req_pd:
            nb &= f_mid <= eq
            ns &= f_mid >= eq
        if np.any(nb):
            ib_lo[nb] = flo[t, nb]
            ib_hi[nb] = fhi[t, nb]
            ib_ext[nb] = np.nan
            ib_age[nb] = 0
            ib_tag[nb] = 9999
        if np.any(ns):
            is_lo[ns] = flo[t, ns]
            is_hi[ns] = fhi[t, ns]
            is_ext[ns] = np.nan
            is_age[ns] = 0
            is_tag[ns] = 9999

    return _finalize_with_target(side, entry, stop, f, 3, target, require_target=True)


# ---------------------------------------------------------------------------
# 2. erl_to_irl (3OivsP1j_UE, mwmWNCTEYtY)
# ---------------------------------------------------------------------------

def _patch_erl_to_irl(f: Dict[str, Any], profile: int) -> SignalResult:
    """External sweep + reclaim -> reversal FVG limit -> opposing IRL FVG target.

    Fixes the semantic error in the baseline that targeted 0.5 equilibrium
    instead of an actual unmitigated opposing 3-candle FVG (IRL definition in
    3OivsP1j_UE 00:46 and mwmWNCTEYtY 00:34).
    """
    p = _validate_profile(profile)
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]

    sw_lb = (6, 4, 10)[p]
    min_gap = np.float32((0.15, 0.25, 0.08)[p])
    min_room = np.float32((0.80, 1.25, 0.45)[p])
    irl_max_age = (60, 40, 90)[p]
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])  # CE on p=0,1; near edge on p=2

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    # Track recent external sweep + reclaim state
    el_age = np.full(N, 9999, dtype=np.int32)
    el_ext = np.full(N, np.nan, dtype=np.float32)
    el_lvl = np.full(N, np.nan, dtype=np.float32)
    el_recl = np.zeros(N, dtype=bool)

    eh_age = np.full(N, 9999, dtype=np.int32)
    eh_ext = np.full(N, np.nan, dtype=np.float32)
    eh_lvl = np.full(N, np.nan, dtype=np.float32)
    eh_recl = np.zeros(N, dtype=bool)

    # Track most recent unmitigated opposing FVG (IRL target)
    tgt_sf_lo = np.full(N, np.nan, dtype=np.float32)  # bearish FVG above -> long IRL target
    tgt_sf_hi = np.full(N, np.nan, dtype=np.float32)
    tgt_sf_age = np.full(N, 9999, dtype=np.int32)

    tgt_bf_lo = np.full(N, np.nan, dtype=np.float32)  # bullish FVG below -> short IRL target
    tgt_bf_hi = np.full(N, np.nan, dtype=np.float32)
    tgt_bf_age = np.full(N, 9999, dtype=np.int32)

    for t in range(4, T):
        el_age += 1
        eh_age += 1
        tgt_sf_age += 1
        tgt_bf_age += 1
        vm = v[t] & np.isfinite(atr[t])

        # Track whether reclaimed after sweep (failure to displace beyond ERL)
        el_recl |= vm & (el_age <= sw_lb) & np.isfinite(el_lvl) & (c[t] > el_lvl)
        eh_recl |= vm & (eh_age <= sw_lb) & np.isfinite(eh_lvl) & (c[t] < eh_lvl)

        # Invalidate sweep if a later candle closes strictly beyond sweep extreme
        inv_el = vm & (el_age <= sw_lb) & np.isfinite(el_ext) & (c[t] < el_ext)
        inv_eh = vm & (eh_age <= sw_lb) & np.isfinite(eh_ext) & (c[t] > eh_ext)
        if np.any(inv_el):
            el_age[inv_el] = 9999
            el_recl[inv_el] = False
        if np.any(inv_eh):
            eh_age[inv_eh] = 9999
            eh_recl[inv_eh] = False

        gap = fhi[t] - flo[t]
        ok_gap = vm & (gap >= min_gap * atr[t])
        e_b = fhi[t] - fill_frac * gap
        e_s = flo[t] + fill_frac * gap

        # Target is the near edge of the unmitigated opposing FVG (IRL)
        t_b_ok = (tgt_sf_age >= 1) & (tgt_sf_age <= irl_max_age) & np.isfinite(tgt_sf_lo) & ((tgt_sf_lo - e_b) >= min_room * atr[t])
        t_s_ok = (tgt_bf_age >= 1) & (tgt_bf_age <= irl_max_age) & np.isfinite(tgt_bf_hi) & ((e_s - tgt_bf_hi) >= min_room * atr[t])

        bull = ok_gap & bf[t] & (el_age >= 1) & (el_age <= sw_lb) & el_recl & np.isfinite(el_ext) & t_b_ok
        bear = ok_gap & sf[t] & (eh_age >= 1) & (eh_age <= sw_lb) & eh_recl & np.isfinite(eh_ext) & t_s_ok
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = e_b[only_b]
            stop[t, only_b] = np.minimum(l[t - 2, only_b], el_ext[only_b])
            target[t, only_b] = tgt_sf_lo[only_b]
            el_age[only_b] = 9999
            el_recl[only_b] = False
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = e_s[only_s]
            stop[t, only_s] = np.maximum(h[t - 2, only_s], eh_ext[only_s])
            target[t, only_s] = tgt_bf_hi[only_s]
            eh_age[only_s] = 9999
            eh_recl[only_s] = False

        # Invalidate opposing target FVGs once filled (wick through far edge) or closed past midpoint
        sf_mid = np.float32(0.5) * (tgt_sf_lo + tgt_sf_hi)
        bf_mid = np.float32(0.5) * (tgt_bf_lo + tgt_bf_hi)
        clr_sf = vm & (tgt_sf_age <= irl_max_age) & np.isfinite(tgt_sf_hi) & ((h[t] >= tgt_sf_hi) | (c[t] >= sf_mid))
        clr_bf = vm & (tgt_bf_age <= irl_max_age) & np.isfinite(tgt_bf_lo) & ((l[t] <= tgt_bf_lo) | (c[t] <= bf_mid))
        tgt_sf_age[clr_sf] = 9999
        tgt_bf_age[clr_bf] = 9999

        # Register new external sweeps (strictly track swept reference level)
        sw_swl = vm & np.isfinite(lsl[t]) & (l[t] < lsl[t])
        sw_pdl = vm & np.isfinite(pdl[t]) & (l[t] < pdl[t])
        sw_l = sw_swl | sw_pdl
        if np.any(sw_l):
            lvl_l = np.where(sw_pdl, pdl[t], lsl[t])
            el_lvl[sw_l] = lvl_l[sw_l]
            el_ext[sw_l] = l[t, sw_l]
            el_recl[sw_l] = c[t, sw_l] > lvl_l[sw_l]
            el_age[sw_l] = 0

        sw_swh = vm & np.isfinite(lsh[t]) & (h[t] > lsh[t])
        sw_pdh = vm & np.isfinite(pdh[t]) & (h[t] > pdh[t])
        sw_h = sw_swh | sw_pdh
        if np.any(sw_h):
            lvl_h = np.where(sw_pdh, pdh[t], lsh[t])
            eh_lvl[sw_h] = lvl_h[sw_h]
            eh_ext[sw_h] = h[t, sw_h]
            eh_recl[sw_h] = c[t, sw_h] < lvl_h[sw_h]
            eh_age[sw_h] = 0

        # Register new candidate IRL opposing FVGs
        if np.any(ok_gap & sf[t]):
            m = ok_gap & sf[t]
            tgt_sf_lo[m] = flo[t, m]
            tgt_sf_hi[m] = fhi[t, m]
            tgt_sf_age[m] = 0
        if np.any(ok_gap & bf[t]):
            m = ok_gap & bf[t]
            tgt_bf_lo[m] = flo[t, m]
            tgt_bf_hi[m] = fhi[t, m]
            tgt_bf_age[m] = 0

    return _finalize_with_target(side, entry, stop, f, 0, target, require_target=True)


# ---------------------------------------------------------------------------
# 3. sons (q40pRwjuPYQ — ICT Son's / Cameron's Model)
# ---------------------------------------------------------------------------

def _patch_sons(f: Dict[str, Any], profile: int) -> SignalResult:
    """Major semantic fix: 3-component ICT Son's / Cameron's Model proxy.

    Replaces the unrelated equal-bar stop cluster proxy in the base module
    with q40pRwjuPYQ's actual structure:
      1. Draw on Liquidity (DOL): confirmed opposing swing (last_sw_h / last_sw_l).
      2. Opposite-direction stop raid (l < last_sw_l / h > last_sw_h) plus
         reclaim candle close (bullish close back above swept low for long;
         bearish close back below swept high for short).
      3. Subsequent same-direction 3-candle FVG limit entry (CE on p=0,1;
         near edge on p=2) targeting the frozen DOL.

    Limitations: 30s LTF entry chart and NQ 12-handle stop cap are unavailable/
    non-portable on NSE OHLCV; uses single-TF confirmed swings & FVG proxy.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]

    fvg_lb = (6, 4, 9)[p]
    min_gap = np.float32((0.15, 0.25, 0.08)[p])
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])
    req_reclaim_close = p in (0, 1)  # p=2 allows wick raid + directional close

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    b_age = np.full(N, 9999, dtype=np.int32)
    b_ext = np.full(N, np.nan, dtype=np.float32)
    b_dol = np.full(N, np.nan, dtype=np.float32)

    s_age = np.full(N, 9999, dtype=np.int32)
    s_ext = np.full(N, np.nan, dtype=np.float32)
    s_dol = np.full(N, np.nan, dtype=np.float32)

    for t in range(4, T):
        b_age += 1
        s_age += 1
        vm = v[t] & np.isfinite(atr[t])

        # Invalidate armed raid if DOL already hit or raid extreme closed beyond
        inv_b = vm & (b_age <= fvg_lb) & ((c[t] < b_ext) | (h[t] >= b_dol))
        inv_s = vm & (s_age <= fvg_lb) & ((c[t] > s_ext) | (l[t] <= s_dol))
        b_age[inv_b] = 9999
        s_age[inv_s] = 9999

        # Component 3: FVG limit entry after the stop-raid + reclaim candle
        gap = fhi[t] - flo[t]
        ok_g = vm & (gap >= min_gap * atr[t])
        e_b = fhi[t] - fill_frac * gap
        e_s = flo[t] + fill_frac * gap

        bull = ok_g & bf[t] & (b_age >= 1) & (b_age <= fvg_lb) & np.isfinite(b_ext) & np.isfinite(b_dol) & (b_dol > e_b)
        bear = ok_g & sf[t] & (s_age >= 1) & (s_age <= fvg_lb) & np.isfinite(s_ext) & np.isfinite(s_dol) & (s_dol < e_s)
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = e_b[only_b]
            stop[t, only_b] = np.minimum(l[t - 2, only_b], b_ext[only_b])
            target[t, only_b] = b_dol[only_b]
            b_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = e_s[only_s]
            stop[t, only_s] = np.maximum(h[t - 2, only_s], s_ext[only_s])
            target[t, only_s] = s_dol[only_s]
            s_age[only_s] = 9999

        # Components 1 & 2: stop raid opposite to unhit swing DOL + close confirmation
        raid_l = vm & np.isfinite(lsl[t]) & np.isfinite(lsh[t]) & (l[t] < lsl[t]) & (lsh[t] > c[t]) & (c[t] > o[t])
        raid_h = vm & np.isfinite(lsh[t]) & np.isfinite(lsl[t]) & (h[t] > lsh[t]) & (lsl[t] < c[t]) & (c[t] < o[t])
        if req_reclaim_close:
            raid_l &= c[t] > lsl[t]
            raid_h &= c[t] < lsh[t]

        if np.any(raid_l):
            b_age[raid_l] = 0
            b_ext[raid_l] = l[t, raid_l]
            b_dol[raid_l] = lsh[t, raid_l]
        if np.any(raid_h):
            s_age[raid_h] = 0
            s_ext[raid_h] = h[t, raid_h]
            s_dol[raid_h] = lsl[t, raid_h]

    return _finalize_with_target(side, entry, stop, f, 0, target, require_target=True)


# ---------------------------------------------------------------------------
# 4. htf_sons (AdmnWLjf8rY — HTF Son's Model)
# ---------------------------------------------------------------------------

def _patch_htf_sons(f: Dict[str, Any], profile: int) -> SignalResult:
    """HTF completed-period stop raid + subsequent FVG limit -> opposite HTF DOL.

    Framework A (profiles 0/1): requires directional close back inside the HTF
    range before arming the FVG entry (AdmnWLjf8rY 00:57).
    Framework B (profile 2): discretionary variant arming on wick raid alone
    (AdmnWLjf8rY 05:25).
    """
    p = _validate_profile(profile)
    if f["tf_mode"] == "weekly":
        s, e, st = base._empty_signal(*f["shape"])
        return _finalize_with_target(s, e, st, f, 0, np.full(f["shape"], np.nan, dtype=np.float32), require_target=True)

    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    use_weekly_ref = (f["tf_mode"] == "delivery") or (p == 1)
    ref_h = f["prev_week_h"] if use_weekly_ref else f["prev_sess_h"]
    ref_l = f["prev_week_l"] if use_weekly_ref else f["prev_sess_l"]

    lb = (8, 5, 12)[p]
    min_gap = np.float32((0.15, 0.25, 0.08)[p])
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])
    req_close_in = p in (0, 1)

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    sl_age = np.full(N, 9999, dtype=np.int32)
    sl_ext = np.full(N, np.nan, dtype=np.float32)
    sl_dol = np.full(N, np.nan, dtype=np.float32)

    sh_age = np.full(N, 9999, dtype=np.int32)
    sh_ext = np.full(N, np.nan, dtype=np.float32)
    sh_dol = np.full(N, np.nan, dtype=np.float32)

    for t in range(4, T):
        sl_age += 1
        sh_age += 1
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(ref_h[t]) & np.isfinite(ref_l[t])

        # Invalidate if HTF DOL already hit or close breaches raid extreme
        inv_l = vm & (sl_age <= lb) & ((h[t] >= sl_dol) | (c[t] < sl_ext))
        inv_h = vm & (sh_age <= lb) & ((l[t] <= sh_dol) | (c[t] > sh_ext))
        sl_age[inv_l] = 9999
        sh_age[inv_h] = 9999

        # Stage 2: subsequent same-direction 3-candle FVG limit entry
        gap = fhi[t] - flo[t]
        ok_g = vm & (gap >= min_gap * atr[t])
        e_b = fhi[t] - fill_frac * gap
        e_s = flo[t] + fill_frac * gap

        bull = ok_g & bf[t] & (sl_age >= 1) & (sl_age <= lb) & np.isfinite(sl_ext) & np.isfinite(sl_dol) & (sl_dol > e_b)
        bear = ok_g & sf[t] & (sh_age >= 1) & (sh_age <= lb) & np.isfinite(sh_ext) & np.isfinite(sh_dol) & (sh_dol < e_s)
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = e_b[only_b]
            stop[t, only_b] = np.minimum(l[t - 2, only_b], sl_ext[only_b])
            target[t, only_b] = sl_dol[only_b]
            sl_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = e_s[only_s]
            stop[t, only_s] = np.maximum(h[t - 2, only_s], sh_ext[only_s])
            target[t, only_s] = sh_dol[only_s]
            sh_age[only_s] = 9999

        # Stage 1: HTF stop raid in opposite direction of DOL
        new_l = vm & (l[t] < ref_l[t]) & (ref_h[t] > c[t])
        new_h = vm & (h[t] > ref_h[t]) & (ref_l[t] < c[t])
        if req_close_in:
            new_l &= (c[t] > ref_l[t]) & (c[t] > o[t])
            new_h &= (c[t] < ref_h[t]) & (c[t] < o[t])

        if np.any(new_l):
            sl_ext[new_l] = np.where(sl_age[new_l] <= lb, np.minimum(sl_ext[new_l], l[t, new_l]), l[t, new_l])
            sl_dol[new_l] = ref_h[t, new_l]
            sl_age[new_l] = 0
        if np.any(new_h):
            sh_ext[new_h] = np.where(sh_age[new_h] <= lb, np.maximum(sh_ext[new_h], h[t, new_h]), h[t, new_h])
            sh_dol[new_h] = ref_l[t, new_h]
            sh_age[new_h] = 0

    return _finalize_with_target(side, entry, stop, f, 0, target, require_target=True)


# ---------------------------------------------------------------------------
# 5. broadening_reversal (Tjk9bXERZy0)
# ---------------------------------------------------------------------------

def _patch_broadening_reversal(f: Dict[str, Any], profile: int) -> SignalResult:
    """Expanding swing megaphone failed break -> opposite expanded boundary target.

    Adds target (lsh long / lsl short), keeps close strictly inside the target
    side, edge-triggers to prevent repeated signals on consecutive wick taps,
    and requires stronger reclaim close (past bar t-1 midpoint) on profile 1.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, psh, lsl, psl = f["last_sw_h"], f["prev_sw_h"], f["last_sw_l"], f["prev_sw_l"]
    lsh_b, lsl_b = f["last_sw_h_bar"], f["last_sw_l_bar"]

    max_age = (60, 40, 90)[p]
    exp_atr = np.float32((0.30, 0.60, 0.10)[p])

    T, N = c.shape
    t_idx = np.arange(T, dtype=np.int32)[:, None]
    ok = (
        v
        & np.isfinite(atr)
        & np.isfinite(lsh)
        & np.isfinite(psh)
        & np.isfinite(lsl)
        & np.isfinite(psl)
        & (lsh > psh + exp_atr * atr)
        & (lsl < psl - exp_atr * atr)
        & (lsh_b >= 0)
        & (lsl_b >= 0)
        & ((t_idx - np.minimum(lsh_b, lsl_b)) <= max_age)
    )
    raw_b = ok & (l < lsl) & (c > lsl) & (c < lsh) & (c > o)
    raw_s = ok & (h > lsh) & (c < lsh) & (c > lsl) & (c < o)

    if p == 1 and T >= 2:
        pmid = np.float32(0.5) * (o[:-1] + c[:-1])
        raw_b[1:] &= v[:-1] & (c[1:] > pmid)
        raw_s[1:] &= v[:-1] & (c[1:] < pmid)

    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    if T >= 2:
        bull[1:] = raw_b[1:] & (~raw_b[:-1])
        bear[1:] = raw_s[1:] & (~raw_s[:-1])

    side, entry, stop = base._resolve_conflict(bull, bear, c, c, l, h)
    raw_target = np.where(side == 1, lsh, np.where(side == -1, lsl, np.nan)).astype(np.float32)
    return _finalize_with_target(side, entry, stop, f, 3, raw_target, require_target=True)


# ---------------------------------------------------------------------------
# 6. liquidity_sweep (U8xH2dEgH5A, YESqIoA7Wyg, Liquidity Sweep & Pool PDFs)
# ---------------------------------------------------------------------------

def _patch_liquidity_sweep(f: Dict[str, Any], profile: int) -> SignalResult:
    """Stop raid & reclaim with explicit opposing liquidity pool target.

    Adds opposing pool target (prev_sess_h/l if PD level swept, else
    last_sw_h/l) per ICT Liquidity Pool PDF p.2-3. Strict profile 1 gates
    sweeps to align with ms_trend per ICT Liquidity Sweep PDF p.2-3.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    tr = f["ms_trend"]

    min_pen = np.float32((0.02, 0.12, 0.0)[p])
    wick_frac = np.float32((0.40, 0.55, 0.28)[p])
    rng = np.maximum(h - l, np.float32(1e-9))
    dn_w = np.minimum(o, c) - l
    up_w = h - np.maximum(o, c)
    ok = v & np.isfinite(atr) & ((h - l) > 0.0)

    sw_l_sw = np.isfinite(lsl) & (l < lsl - min_pen * atr) & (c > lsl)
    sw_l_pd = np.isfinite(pdl) & (l < pdl - min_pen * atr) & (c > pdl)
    sw_h_sw = np.isfinite(lsh) & (h > lsh + min_pen * atr) & (c < lsh)
    sw_h_pd = np.isfinite(pdh) & (h > pdh + min_pen * atr) & (c < pdh)

    bull = ok & (sw_l_sw | sw_l_pd) & (dn_w >= wick_frac * rng)
    bear = ok & (sw_h_sw | sw_h_pd) & (up_w >= wick_frac * rng)
    if p == 1:
        bull &= tr == 1
        bear &= tr == -1

    side, entry, stop = base._resolve_conflict(bull, bear, c, c, l, h)
    long_tgt = np.where(
        sw_l_pd,
        _pick_first_valid_target(pdh, lsh, c, is_long=True),
        _pick_first_valid_target(lsh, pdh, c, is_long=True),
    )
    short_tgt = np.where(
        sw_h_pd,
        _pick_first_valid_target(pdl, lsl, c, is_long=False),
        _pick_first_valid_target(lsl, pdl, c, is_long=False),
    )
    raw_target = np.where(side == 1, long_tgt, np.where(side == -1, short_tgt, np.nan)).astype(np.float32)
    return _finalize_with_target(side, entry, stop, f, 3, raw_target, require_target=True)


# ---------------------------------------------------------------------------
# 7. liquidity_run (Liquidity Sweep/Run PDF p.3-5, HRLR/LRLR PDF p.1-4)
# ---------------------------------------------------------------------------

def _patch_liquidity_run(f: Dict[str, Any], profile: int) -> SignalResult:
    """Trend-aligned inducement sweep + decisive run through swing pool.

    Fixes missing prevailing trend alignment and missing prior opposite-side
    inducement sweep from ICT Liquidity Sweep and Liquidity Run PDF p.4-5.
    Target is None: source describes continuation to new highs/lows with no
    mechanical exit price.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, psh, lsl, psl = f["last_sw_h"], f["prev_sw_h"], f["last_sw_l"], f["prev_sw_l"]
    tr = f["ms_trend"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]

    ind_lb = (12, 8, 20)[p]
    clv_min = np.float32((0.70, 0.80, 0.60)[p])
    k_disp = np.float32((0.80, 1.20, 0.55)[p])
    eq_tol = np.float32((0.30, 0.18, 0.45)[p])
    req_fvg = p == 1

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    if T < 6:
        return _finalize_with_target(side, entry, stop, f, 3, None)

    rng = np.maximum(h - l, np.float32(1e-9))
    clv = (c - l) / rng
    body = np.abs(c - o)

    ind_b_age = np.full(N, 9999, dtype=np.int32)
    ind_s_age = np.full(N, 9999, dtype=np.int32)
    fvg_b_age = np.full(N, 9999, dtype=np.int32)
    fvg_s_age = np.full(N, 9999, dtype=np.int32)

    for t in range(4, T):
        ind_b_age += 1
        ind_s_age += 1
        fvg_b_age += 1
        fvg_s_age += 1
        vm = v[t] & v[t - 1] & np.isfinite(atr[t])

        if np.any(bf[t] & v[t]):
            fvg_b_age[bf[t] & v[t]] = 0
        if np.any(sf[t] & v[t]):
            fvg_s_age[sf[t] & v[t]] = 0

        # Pool level: EQH/EQL cluster when present, else confirmed prior swing
        has_eqh = np.isfinite(lsh[t]) & np.isfinite(psh[t]) & (np.abs(lsh[t] - psh[t]) <= eq_tol * atr[t])
        has_eql = np.isfinite(lsl[t]) & np.isfinite(psl[t]) & (np.abs(lsl[t] - psl[t]) <= eq_tol * atr[t])
        pool_h = np.where(has_eqh, np.maximum(lsh[t], psh[t]), lsh[t])
        pool_l = np.where(has_eql, np.minimum(lsl[t], psl[t]), lsl[t])

        ok_disp = vm & (body[t] >= k_disp * atr[t])
        bull = (
            ok_disp
            & (tr[t - 1] == 1)
            & (ind_b_age >= 1)
            & (ind_b_age <= ind_lb)
            & np.isfinite(pool_h)
            & (c[t] > pool_h)
            & (c[t - 1] <= pool_h)
            & (clv[t] >= clv_min)
        )
        bear = (
            ok_disp
            & (tr[t - 1] == -1)
            & (ind_s_age >= 1)
            & (ind_s_age <= ind_lb)
            & np.isfinite(pool_l)
            & (c[t] < pool_l)
            & (c[t - 1] >= pool_l)
            & ((np.float32(1.0) - clv[t]) >= clv_min)
        )
        if req_fvg:
            bull &= fvg_b_age <= 3
            bear &= fvg_s_age <= 3

        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = l[t, only_b]
            ind_b_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = h[t, only_s]
            ind_s_age[only_s] = 9999

        # Record opposite-side inducement sweep strictly prior to run bar
        sw_ind_l = vm & np.isfinite(lsl[t]) & (l[t] < lsl[t])
        sw_ind_h = vm & np.isfinite(lsh[t]) & (h[t] > lsh[t])
        ind_b_age[sw_ind_l] = 0
        ind_s_age[sw_ind_h] = 0

    return _finalize_with_target(side, entry, stop, f, 3, None)


# ---------------------------------------------------------------------------
# 8. turtle_soup (ICT Turtle Soup PDF p.1-3)
# ---------------------------------------------------------------------------

def _patch_turtle_soup(f: Dict[str, Any], profile: int) -> SignalResult:
    """Aged N-bar range fakeout with opposite-side range liquidity target.

    Adds target = full_hi (long) / full_lo (short) per ICT Turtle Soup PDF p.1.
    Strict profile 1 aligns with completed daily_bias (intraday/delivery) or
    ms_trend (weekly) per PDF p.2.
    """
    p = _validate_profile(profile)
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    win = (20, 30, 12)[p]
    min_sep = (4, 6, 2)[p]
    reclaim_atr = np.float32((0.0, 0.15, 0.0)[p])

    aged_hi, aged_lo = base._rolling_prev_max_min_sep(
        h, l, v, win, min_sep, min_valid=max(2, (win - min_sep) // 2)
    )
    full_hi, full_lo = base._rolling_prev_max_min_count(
        h, l, v, win, min_valid=max(2, win // 2)
    )
    ok = v & np.isfinite(atr) & np.isfinite(aged_hi) & np.isfinite(full_hi) & np.isfinite(aged_lo) & np.isfinite(full_lo)
    tol = np.float32(1e-5)
    is_aged_hi = ok & (aged_hi >= full_hi - tol * np.maximum(full_hi, np.float32(1.0)))
    is_aged_lo = ok & (aged_lo <= full_lo + tol * np.maximum(full_lo, np.float32(1.0)))
    bull = is_aged_lo & (l < aged_lo) & (c > aged_lo + reclaim_atr * atr) & (c < full_hi)
    bear = is_aged_hi & (h > aged_hi) & (c < aged_hi - reclaim_atr * atr) & (c > full_lo)

    if p == 1:
        htf_dir = f["ms_trend"] if f["tf_mode"] == "weekly" else f["daily_bias"]
        bull &= htf_dir == 1
        bear &= htf_dir == -1

    side, entry, stop = base._resolve_conflict(bull, bear, c, c, l, h)
    raw_target = np.where(side == 1, full_hi, np.where(side == -1, full_lo, np.nan)).astype(np.float32)
    return _finalize_with_target(side, entry, stop, f, 3, raw_target, require_target=True)


# ---------------------------------------------------------------------------
# 9. ote_retracement (1YRs4Z1lMws, MlMsG7li9zY)
# ---------------------------------------------------------------------------

def _patch_ote_retracement(f: Dict[str, Any], profile: int) -> SignalResult:
    """OTE Fib limit (0.705 / 0.79 / 0.62) targeting impulse leg endpoint (0 level).

    Fixes rounding to exact source Fib settings (0.62 / 0.705 / 0.79), adds
    origin-intact check across confirmation bars, adds missing endpoint target,
    and requires overlapping leg FVG confluence on strict profile 1.
    """
    p = _validate_profile(profile)
    l, h, c, v, atr = f["l"], f["h"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    lsh_b, lsl_b = f["last_sw_h_bar"], f["last_sw_l_bar"]
    sw_hc, sw_lc = f["sw_h_conf"], f["sw_l_conf"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    min_leg = np.float32((2.50, 3.50, 1.80)[p])
    fib = np.float32((0.705, 0.79, 0.62)[p])
    T, N = c.shape

    span = lsh - lsl
    ok = v & np.isfinite(atr) & np.isfinite(lsh) & np.isfinite(lsl) & (span >= min_leg * atr)
    ote_b = lsh - fib * span
    ote_s = lsl + fib * span

    bull = ok & sw_hc & (lsl_b >= 0) & (lsl_b < lsh_b) & (c > ote_b) & (c < lsh)
    bear = ok & sw_lc & (lsh_b >= 0) & (lsh_b < lsl_b) & (c < ote_s) & (c > lsl)

    # Confirm origin remained intact on the 2 right-hand confirmation bars
    if T >= 3:
        min_l2 = np.minimum(np.where(v[1:-1], l[1:-1], np.float32(np.inf)), l[2:])
        max_h2 = np.maximum(np.where(v[1:-1], h[1:-1], np.float32(-np.inf)), h[2:])
        bull[2:] &= min_l2 > lsl[2:]
        bear[2:] &= max_h2 < lsh[2:]

    # Strict profile 1: require same-side FVG in impulse leg overlapping [0.62, 0.79]
    if p == 1:
        b_rows, b_cols = np.nonzero(bull)
        for t, j in zip(b_rows, b_cols):
            z_hi = lsh[t, j] - np.float32(0.62) * span[t, j]
            z_lo = lsh[t, j] - np.float32(0.79) * span[t, j]
            a0 = max(2, int(lsl_b[t, j]) + 2)
            a1 = min(int(t), int(lsh_b[t, j]) + 1)
            hit = False
            for k in range(a0, a1 + 1):
                if bf[k, j] and fhi[k, j] >= z_lo and flo[k, j] <= z_hi:
                    hit = True
                    break
            if not hit:
                bull[t, j] = False

        s_rows, s_cols = np.nonzero(bear)
        for t, j in zip(s_rows, s_cols):
            z_lo = lsl[t, j] + np.float32(0.62) * span[t, j]
            z_hi = lsl[t, j] + np.float32(0.79) * span[t, j]
            a0 = max(2, int(lsh_b[t, j]) + 2)
            a1 = min(int(t), int(lsl_b[t, j]) + 1)
            hit = False
            for k in range(a0, a1 + 1):
                if sf[k, j] and fhi[k, j] >= z_lo and flo[k, j] <= z_hi:
                    hit = True
                    break
            if not hit:
                bear[t, j] = False

    side, entry, stop = base._resolve_conflict(bull, bear, ote_b, ote_s, lsl, lsh)
    raw_target = np.where(side == 1, lsh, np.where(side == -1, lsl, np.nan)).astype(np.float32)
    return _finalize_with_target(side, entry, stop, f, 0, raw_target, require_target=True)


# ---------------------------------------------------------------------------
# 10. smt_niftybees (27S9gjgcSlI, q1NmxUTm4n4)
# ---------------------------------------------------------------------------

def _patch_smt_niftybees(f: Dict[str, Any], profile: int) -> SignalResult:
    """Synchronous stock-vs-NIFTYBEES SMT with PDH/PDL & displacement confirmation.

    Fixes:
    - Removes negative div_atr on profile 2 (uses 0.0 so benchmark cannot also
      break its level and still count as SMT).
    - Adds synchronous session-level PDH/PDL SMT alongside swing-level SMT
      (27S9gjgcSlI 04:55).
    - Requires NIFTYBEES directional pullback in the sync window (not merely
      sitting above an old swing during a steady uptrend).
    - Requires displacement body confirmation (27S9gjgcSlI 02:55-05:10).
    - Exposes opposing stock liquidity pool target (prev_sess_h/l or last_sw_h/l).
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    bl, bh, bc, bv, bat = f["bench_l"], f["bench_h"], f["bench_c"], f["bench_valid"], f["bench_atr14"]
    blsh, blsl = f["bench_last_sw_h"], f["bench_last_sw_l"]

    div_atr = np.float32((0.0, 0.15, 0.0)[p])
    sync_w = (3, 4, 2)[p]
    k_disp = np.float32((0.60, 0.95, 0.35)[p])

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)
    if T < max(6, sync_w + 3):
        return _finalize_with_target(side, entry, stop, f, 3, target, require_target=True)

    _, b_pdh, b_pdl, b_sess_h, b_sess_l = _get_bench_structure(f)
    body = np.abs(c - o)

    # Strictly causal rolling benchmark extremes over [t-sync_w+1..t] and prior [t-2*sync_w+1..t-sync_w]
    b_rec_l = np.full(T, np.nan, dtype=np.float32)
    b_rec_h = np.full(T, np.nan, dtype=np.float32)
    b_prev_l = np.full(T, np.nan, dtype=np.float32)
    b_prev_h = np.full(T, np.nan, dtype=np.float32)
    for t in range(sync_w - 1, T):
        bv_s = bv[t - sync_w + 1 : t + 1]
        if np.any(bv_s):
            b_rec_l[t] = float(np.min(bl[t - sync_w + 1 : t + 1][bv_s]))
            b_rec_h[t] = float(np.max(bh[t - sync_w + 1 : t + 1][bv_s]))
        if t >= 2 * sync_w - 1:
            bv_p = bv[t - 2 * sync_w + 1 : t - sync_w + 1]
            if np.any(bv_p):
                b_prev_l[t] = float(np.min(bl[t - 2 * sync_w + 1 : t - sync_w + 1][bv_p]))
                b_prev_h[t] = float(np.max(bh[t - 2 * sync_w + 1 : t - sync_w + 1][bv_p]))

    for t in range(max(sync_w, 2), T):
        if not (bv[t] and np.isfinite(bat[t])):
            continue
        vm = v[t] & v[t - 1] & np.isfinite(atr[t])

        # Benchmark pullback guard: ensure benchmark actually tested downward/upward in window
        b_pull_dn = np.isfinite(b_rec_l[t]) and np.isfinite(b_prev_l[t]) and (b_rec_l[t] <= b_prev_l[t] or bc[t] <= bh[t - 1])
        b_pull_up = np.isfinite(b_rec_h[t]) and np.isfinite(b_prev_h[t]) and (b_rec_h[t] >= b_prev_h[t] or bc[t] >= bl[t - 1])

        b_sw_hl = b_pull_dn and np.isfinite(blsl[t]) and np.isfinite(b_rec_l[t]) and (b_rec_l[t] > blsl[t] + div_atr * bat[t])
        b_sw_lh = b_pull_up and np.isfinite(blsh[t]) and np.isfinite(b_rec_h[t]) and (b_rec_h[t] < blsh[t] - div_atr * bat[t])

        b_pd_hl = np.isfinite(b_pdl[t]) and np.isfinite(b_sess_l[t]) and (b_sess_l[t] > b_pdl[t] + div_atr * bat[t]) and b_pull_dn
        b_pd_lh = np.isfinite(b_pdh[t]) and np.isfinite(b_sess_h[t]) and (b_sess_h[t] < b_pdh[t] - div_atr * bat[t]) and b_pull_up

        # Stock raids key level and reclaims with displacement body
        st_sw_l = np.isfinite(lsl[t]) & (l[t] < lsl[t]) & (c[t] > lsl[t])
        st_pd_l = np.isfinite(pdl[t]) & (l[t] < pdl[t]) & (c[t] > pdl[t])
        st_sw_h = np.isfinite(lsh[t]) & (h[t] > lsh[t]) & (c[t] < lsh[t])
        st_pd_h = np.isfinite(pdh[t]) & (h[t] > pdh[t]) & (c[t] < pdh[t])

        disp_b = (c[t] > o[t]) & (body[t] >= k_disp * atr[t]) & (c[t] > h[t - 1])
        disp_s = (c[t] < o[t]) & (body[t] >= k_disp * atr[t]) & (c[t] < l[t - 1])

        hit_pd_b = st_pd_l & b_pd_hl
        hit_sw_b = st_sw_l & b_sw_hl
        hit_pd_s = st_pd_h & b_pd_lh
        hit_sw_s = st_sw_h & b_sw_lh

        bull = vm & disp_b & (hit_pd_b | hit_sw_b)
        bear = vm & disp_s & (hit_pd_s | hit_sw_s)

        s_t, e_t, st_t = base._resolve_conflict(bull, bear, c[t], c[t], l[t], h[t])
        lt_t = np.where(
            hit_pd_b,
            _pick_first_valid_target(pdh[t], lsh[t], c[t], is_long=True),
            _pick_first_valid_target(lsh[t], pdh[t], c[t], is_long=True),
        )
        st_tgt = np.where(
            hit_pd_s,
            _pick_first_valid_target(pdl[t], lsl[t], c[t], is_long=False),
            _pick_first_valid_target(lsl[t], pdl[t], c[t], is_long=False),
        )
        side[t] = s_t
        entry[t] = e_t
        stop[t] = st_t
        target[t] = np.where(s_t == 1, lt_t, np.where(s_t == -1, st_tgt, np.nan)).astype(np.float32)

    return _finalize_with_target(side, entry, stop, f, 3, target, require_target=True)


# ---------------------------------------------------------------------------
# 11. rs_nifty_proxy (c_mh19e3mhI, q1NmxUTm4n4)
# ---------------------------------------------------------------------------

def _patch_rs_nifty_proxy(f: Dict[str, Any], profile: int) -> SignalResult:
    """Ratio-chart leadership-gated FVG retracement limit (no target invented).

    Replaces the 10-bar breakout chase with c_mh19e3mhI's core workflow:
    use the stock/NIFTYBEES ratio return and slope to select the stronger asset
    for longs / weaker asset for shorts, align with NIFTYBEES structure, and
    enter on a same-side 3-candle FVG limit (CE on p=0,1; near edge on p=2).
    """
    p = _validate_profile(profile)
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    bc, bv = f["bench_c"], f["bench_valid"]
    blsh, blsl = f["bench_last_sw_h"], f["bench_last_sw_l"]

    look = (20, 30, 10)[p]
    rs_thr = np.float32((0.02, 0.04, 0.01)[p])
    min_gap = np.float32((0.15, 0.25, 0.08)[p])
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])

    T, N = c.shape
    side, entry, stop = base._empty_signal(T, N)
    if T <= look + 5:
        return _finalize_with_target(side, entry, stop, f, 0, None)

    b_trend, _, _, _, _ = _get_bench_structure(f)

    # Stock / NIFTYBEES excess log return over lookback + 5-bar slope
    b_ok = bv[look:] & bv[:-look] & (bc[look:] > 0) & (bc[:-look] > 0)
    b_ret = np.where(
        b_ok,
        np.log(bc[look:] / np.where(bc[:-look] > 0, bc[:-look], np.float32(1.0))),
        np.nan,
    ).astype(np.float32)

    s_ok = v[look:] & v[:-look] & np.isfinite(atr[look:])
    s_ret = np.where(
        s_ok,
        np.log(c[look:] / np.where(c[:-look] > 0, c[:-look], np.float32(1.0))),
        np.nan,
    ).astype(np.float32)
    rs = s_ret - b_ret[:, None]

    rs_slope = np.full(rs.shape, np.nan, dtype=np.float32)
    if rs.shape[0] > 5:
        rs_slope[5:] = rs[5:] - rs[:-5]

    b_bull_ctx = bv[look:] & np.isfinite(blsl[look:]) & (bc[look:] > blsl[look:])
    b_bear_ctx = bv[look:] & np.isfinite(blsh[look:]) & (bc[look:] < blsh[look:])
    if p in (0, 1):
        b_bull_ctx &= b_trend[look:] >= 0
        b_bear_ctx &= b_trend[look:] <= 0

    gap_s = fhi[look:] - flo[look:]
    ok_g = s_ok & (gap_s >= min_gap * atr[look:])
    bull_s = ok_g & bf[look:] & b_bull_ctx[:, None] & np.isfinite(rs) & np.isfinite(rs_slope) & (rs >= rs_thr) & (rs_slope > 0.0)
    bear_s = ok_g & sf[look:] & b_bear_ctx[:, None] & np.isfinite(rs) & np.isfinite(rs_slope) & (rs <= -rs_thr) & (rs_slope < 0.0)

    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    bull[look:] = bull_s
    bear[look:] = bear_s

    gap = fhi - flo
    e_b = fhi - fill_frac * gap
    e_s = flo + fill_frac * gap
    st_b = np.full((T, N), np.nan, dtype=np.float32)
    st_s = np.full((T, N), np.nan, dtype=np.float32)
    st_b[2:] = l[:-2]
    st_s[2:] = h[:-2]

    side, entry, stop = base._resolve_conflict(bull, bear, e_b, e_s, st_b, st_s)
    return _finalize_with_target(side, entry, stop, f, 0, None)


# ---------------------------------------------------------------------------
# 12. daily_bias_pullback (g3oDYq4P9ZE, YESqIoA7Wyg)
# ---------------------------------------------------------------------------

def _patch_daily_bias_pullback(f: Dict[str, Any], profile: int) -> SignalResult:
    """Two-completed-session bias pullback with PDH/PDL (or swing) DOL target.

    Adds explicit DOL target (prev_sess_h/l, falling back to last_sw_h/l when
    prior-session extreme is already surpassed per g3oDYq4P9ZE 10:15-10:35).
    Strict profile 1 additionally requires aligned completed_week_bias.
    """
    p = _validate_profile(profile)
    if f["tf_mode"] == "weekly":
        s, e, st = base._empty_signal(*f["shape"])
        return _finalize_with_target(s, e, st, f, 0, np.full(f["shape"], np.nan, dtype=np.float32), require_target=True)

    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    bias = f["daily_bias"]

    min_gap = np.float32((0.15, 0.30, 0.05)[p])
    req_fvg_only = p == 1
    wick_thr = np.float32((0.45, 0.55, 0.30)[p])
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])

    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)

    if T >= 3:
        ok = v[2:] & v[1:-1] & np.isfinite(atr[2:]) & np.isfinite(pdh[2:]) & np.isfinite(pdl[2:])
        gap = fhi[2:] - flo[2:]
        b_fvg = bf[2:] & (gap >= min_gap * atr[2:])
        s_fvg = sf[2:] & (gap >= min_gap * atr[2:])

        pmid = np.float32(0.5) * (o[1:-1] + c[1:-1])
        rng = np.maximum(h[2:] - l[2:], np.float32(1e-9))
        clv = (c[2:] - l[2:]) / rng
        b_rej = (l[2:] < pmid) & (c[2:] > o[2:]) & (clv >= np.float32(0.65)) & ((np.minimum(o[2:], c[2:]) - l[2:]) >= wick_thr * rng)
        s_rej = (h[2:] > pmid) & (c[2:] < o[2:]) & (clv <= np.float32(0.35)) & ((h[2:] - np.maximum(o[2:], c[2:])) >= wick_thr * rng)

        if req_fvg_only:
            b_trig, s_trig = b_fvg, s_fvg
        else:
            b_trig, s_trig = b_fvg | b_rej, s_fvg | s_rej

        b_ctx = bias[2:] == 1
        s_ctx = bias[2:] == -1
        if p == 1:
            wk_bias = _get_completed_week_bias(f)
            b_ctx &= wk_bias[2:] == 1
            s_ctx &= wk_bias[2:] == -1

        bull[2:] = ok & b_ctx & b_trig
        bear[2:] = ok & s_ctx & s_trig

        e_bfvg = fhi[2:] - fill_frac * gap
        e_sfvg = flo[2:] + fill_frac * gap
        mid = np.float32(0.5) * (o[2:] + c[2:])
        b_e[2:] = np.where(b_fvg, e_bfvg, mid)
        b_st[2:] = np.where(b_fvg, l[:-2], l[2:])
        s_e[2:] = np.where(s_fvg, e_sfvg, mid)
        s_st[2:] = np.where(s_fvg, h[:-2], h[2:])

    side, entry, stop = base._resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)
    long_tgt = _pick_first_valid_target(pdh, lsh, entry, is_long=True)
    short_tgt = _pick_first_valid_target(pdl, lsl, entry, is_long=False)
    raw_target = np.where(side == 1, long_tgt, np.where(side == -1, short_tgt, np.nan)).astype(np.float32)
    return _finalize_with_target(side, entry, stop, f, 0, raw_target, require_target=True)


# ---------------------------------------------------------------------------
# Public contract mappings
# ---------------------------------------------------------------------------

STYLES: Dict[str, Tuple[str, ...]] = {}
TIMEFRAMES: Dict[str, Tuple[str, ...]] = {}

PATCHES: Dict[str, Callable[[Dict[str, Any], int], SignalResult]] = {
    "irl_to_erl": _patch_irl_to_erl,
    "erl_to_irl": _patch_erl_to_irl,
    "sons": _patch_sons,
    "htf_sons": _patch_htf_sons,
    "broadening_reversal": _patch_broadening_reversal,
    "liquidity_sweep": _patch_liquidity_sweep,
    "liquidity_run": _patch_liquidity_run,
    "turtle_soup": _patch_turtle_soup,
    "ote_retracement": _patch_ote_retracement,
    "smt_niftybees": _patch_smt_niftybees,
    "rs_nifty_proxy": _patch_rs_nifty_proxy,
    "daily_bias_pullback": _patch_daily_bias_pullback,
}
