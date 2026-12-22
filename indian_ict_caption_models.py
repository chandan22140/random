"""Causal caption- and PDF-audited patches for NSE ICT research strategies.

Implements strictly causal fixes for the assigned scope (``mmxm`` and
supplemental ``ict22_*``, ``ndog_*`` / ``nwog_*``, ``dual_raid`` /
``single_raid``, and ``ipda_range_*``) derived from:
- ``5_l311HP87c`` (2022 Content.pdf [p.18])
- ``WwmS47Gb3M0`` (MMXM_Twitter_Model_TTrades.pdf [p.11])
- ``pkI4AgC4OPI`` (Lecture 1-20 COMPLETE.pdf [p.12], Lecture #2 livestream)
- ``ICT Market Maker Sell Model PDF Download.pdf``
- ``2022 mentorship ict.pdf`` (Ch 4, Ch 23, Ch 27, Ch 33)

Contract:
- ``PATCHES`` maps ``slug -> fn(features, profile)`` returning
  ``(side, entry, stop_anchor, policy, target)`` where ``side`` is ``int8``,
  ``entry`` and ``stop_anchor`` are ``float32`` 2D ``[T, N]`` arrays,
  ``policy`` is a scalar Python ``int`` (``0`` limit touch, ``3`` next open),
  and ``target`` is either an aligned ``float32`` 2D ``[T, N]`` array of
  absolute target prices known at signal time (``NaN`` = no eligible target)
  or ``None`` when the source does not define a mechanical target.
- ``STYLES`` and ``TIMEFRAMES`` expose compatible metadata mappings.

Evidence and limitations are recorded in ``experiments/ict_caption_models.json``.
No future bars, canonical FX/US session alignments, or absent external datasets
are used or invented.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from numba import njit

import indian_ict_wide_signals as base


VALID_PROFILES = (0, 1, 2)
INTRADAY_OR_DELIVERY = ("intraday", "delivery", "weekly")
STD_TIMEFRAMES = ("1h", "2h", "1d", "1w")

STYLES: Dict[str, Tuple[str, ...]] = {
    "mmxm": INTRADAY_OR_DELIVERY,
    "ict22_edge": INTRADAY_OR_DELIVERY,
    "ict22_mid": INTRADAY_OR_DELIVERY,
    "ict22_market": INTRADAY_OR_DELIVERY,
    "ict22_break_fvg": INTRADAY_OR_DELIVERY,
    "ict22_mid_htf": ("intraday", "delivery"),
    "ict22_mid_room": INTRADAY_OR_DELIVERY,
    "ndog_fade": INTRADAY_OR_DELIVERY,
    "ndog_continue": INTRADAY_OR_DELIVERY,
    "nwog_fade": INTRADAY_OR_DELIVERY,
    "nwog_continue": INTRADAY_OR_DELIVERY,
    "dual_raid": INTRADAY_OR_DELIVERY,
    "single_raid": INTRADAY_OR_DELIVERY,
    "ipda_range_fade": ("delivery",),
    "ipda_range_continue": ("delivery",),
}

TIMEFRAMES: Dict[str, Tuple[str, ...]] = {
    "mmxm": STD_TIMEFRAMES,
    "ict22_edge": STD_TIMEFRAMES,
    "ict22_mid": STD_TIMEFRAMES,
    "ict22_market": STD_TIMEFRAMES,
    "ict22_break_fvg": STD_TIMEFRAMES,
    # On 1w, week_id == session_id so completed_week_bias duplicates daily_bias.
    "ict22_mid_htf": ("1h", "2h", "1d"),
    "ict22_mid_room": STD_TIMEFRAMES,
    "ndog_fade": ("1h", "2h", "1d"),
    "ndog_continue": ("1h", "2h", "1d"),
    "nwog_fade": STD_TIMEFRAMES,
    "nwog_continue": STD_TIMEFRAMES,
    "dual_raid": STD_TIMEFRAMES,
    "single_raid": STD_TIMEFRAMES,
    # Ch 33: IPDA 20/40/60 data ranges apply strictly to the Daily timeframe.
    "ipda_range_fade": ("1d",),
    "ipda_range_continue": ("1d",),
}


# ---------------------------------------------------------------------------
# Shared validation & target helpers
# ---------------------------------------------------------------------------

def _check_profile(profile: int) -> int:
    if isinstance(profile, bool) or int(profile) not in VALID_PROFILES:
        raise ValueError(f"profile must be in {VALID_PROFILES}, got {profile!r}")
    return int(profile)


def _finalize_with_target(
    side: np.ndarray,
    entry: np.ndarray,
    stop_anchor: np.ndarray,
    target: Optional[np.ndarray],
    features: Dict[str, Any],
    policy: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]:
    s, e, st, pol = base._finalize_signal(side, entry, stop_anchor, features, int(policy))
    if target is None:
        return s, e, st, int(pol), None
    tgt = np.asarray(target, dtype=np.float32)
    if tgt.shape != s.shape:
        raise ValueError(f"target shape {tgt.shape} != signal shape {s.shape}")
    eps = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e), e, np.float32(1.0)), np.float32(1.0))
    valid_tgt = (
        np.isfinite(tgt)
        & (tgt > 0.0)
        & (((s == 1) & (tgt > e + eps)) | ((s == -1) & (tgt + eps < e)))
    )
    tgt_out = np.where(valid_tgt, tgt, np.nan).astype(np.float32)
    return s, e, st, int(pol), tgt_out


def _empty_result(
    features: Dict[str, Any], policy: int, has_target: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]:
    T, N = features["shape"]
    s, e, st = base._empty_signal(T, N)
    tgt = np.full((T, N), np.nan, dtype=np.float32) if has_target else None
    return s, e, st, int(policy), tgt


def _nearest_opposing_pool(
    side: np.ndarray, entry: np.ndarray, f: Dict[str, Any]
) -> np.ndarray:
    """Nearest strictly untouched causal liquidity pool beyond ``entry``.

    Explicit research assumption substituting for discretionary draw-on-
    liquidity selection: excludes ``last_sw_h``/``last_sw_l`` (already broken
    by the MSS candle) and chooses the closest strictly favorable level from
    ``(prev_sw_h/l, last_ith/itl, prev_sess_h/l, prev_week_h/l)``.
    Returns NaN where no eligible pool exists.
    """
    out = np.full(side.shape, np.nan, dtype=np.float32)
    long_m = side == 1
    short_m = side == -1
    if np.any(long_m):
        best_l = np.full(side.shape, np.inf, dtype=np.float32)
        e_l = entry[long_m]
        eps_l = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e_l), e_l, np.float32(1.0)), np.float32(1.0))
        for key in ("prev_sw_h", "last_ith", "prev_sess_h", "prev_week_h"):
            lvl = f[key][long_m]
            ok = np.isfinite(lvl) & (lvl > e_l + eps_l)
            cur = best_l[long_m]
            best_l[long_m] = np.where(ok & (lvl < cur), lvl, cur)
        has_l = long_m & np.isfinite(best_l)
        out[has_l] = best_l[has_l]
    if np.any(short_m):
        best_s = np.full(side.shape, -np.inf, dtype=np.float32)
        e_s = entry[short_m]
        eps_s = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e_s), e_s, np.float32(1.0)), np.float32(1.0))
        for key in ("prev_sw_l", "last_itl", "prev_sess_l", "prev_week_l"):
            lvl = f[key][short_m]
            ok = np.isfinite(lvl) & (lvl + eps_s < e_s)
            cur = best_s[short_m]
            best_s[short_m] = np.where(ok & (lvl > cur), lvl, cur)
        has_s = short_m & np.isfinite(best_s)
        out[has_s] = best_s[has_s]
    return out


# ---------------------------------------------------------------------------
# Numba causal state machines (cache=False to avoid writing cache artifacts)
# ---------------------------------------------------------------------------

@njit(cache=False, nogil=True)
def _mmxm_causal(
    o, h, l, c, valid, atr,
    oc_raw_hi, oc_raw_lo,
    sw_h, sw_l,
    bull_fvg, bear_fvg, fvg_lo, fvg_hi,
    oc_rng_max, exp_atr, disp_atr, max_exp_bars, smr_lb, min_rr,
):
    """4-stage causal MMBM/MMSM state machine.

    Stages per direction:
      0 (idle)      -> latch tight 8-bar Original Consolidation on departure
      1 (expanding) -> track farthest extreme since departure; require
                       expansion >= exp_atr * ATR outside OC before SMR MSS
      2 (SMR armed) -> require fresh post-SMR 3-candle FVG within smr_lb bars,
                       cancelling immediately if SMR extreme breaks or price
                       already reaches the frozen OC opposite-edge target.
    """
    n_bars, n_stocks = c.shape
    side = np.zeros(c.shape, np.int8)
    entry = np.full(c.shape, np.nan, np.float32)
    stop = np.full(c.shape, np.nan, np.float32)
    target = np.full(c.shape, np.nan, np.float32)

    for j in range(n_stocks):
        # Bullish MMBM state
        b_state = 0
        b_oc_hi = np.nan
        b_oc_lo = np.nan
        b_ext = np.nan
        b_exp_t = -1000
        b_expanded = False
        b_mss_t = -1000
        b_smr_lo = np.nan

        # Bearish MMSM state
        s_state = 0
        s_oc_hi = np.nan
        s_oc_lo = np.nan
        s_ext = np.nan
        s_exp_t = -1000
        s_expanded = False
        s_mss_t = -1000
        s_smr_hi = np.nan

        for t in range(2, n_bars):
            if not valid[t, j] or not np.isfinite(atr[t, j]) or atr[t, j] <= 0.0:
                b_state = 0
                s_state = 0
                b_expanded = False
                s_expanded = False
                continue

            at = atr[t, j]
            price = c[t, j]
            op = o[t, j]
            hi = h[t, j]
            lo = l[t, j]
            body = price - op
            prev_ok = valid[t - 1, j]
            prev_c = c[t - 1, j] if prev_ok else np.nan
            lsh = sw_h[t - 1, j]
            lsl = sw_l[t - 1, j]

            emit_b = False
            b_e_px = np.nan
            b_st_px = np.nan
            b_tg_px = np.nan

            # --- Bullish MMBM ---
            if b_state == 2:
                if lo < b_smr_lo or (t - b_mss_t) > smr_lb or price >= b_oc_hi:
                    b_state = 0
                elif bull_fvg[t, j]:
                    ce = np.float32(0.5) * (fvg_lo[t, j] + fvg_hi[t, j])
                    st_c = b_smr_lo
                    if valid[t - 2, j] and l[t - 2, j] < st_c:
                        st_c = l[t - 2, j]
                    risk = ce - st_c
                    reward = b_oc_hi - ce
                    if risk > 0.0 and reward > 0.0 and reward >= min_rr * risk:
                        emit_b = True
                        b_e_px = ce
                        b_st_px = st_c
                        b_tg_px = b_oc_hi
                        b_state = 0
            elif b_state == 1:
                if lo < b_ext:
                    b_ext = lo
                if (b_oc_lo - b_ext) >= exp_atr * at:
                    b_expanded = True
                if (t - b_exp_t) > max_exp_bars or price >= b_oc_hi:
                    b_state = 0
                    b_expanded = False
                elif (
                    b_expanded
                    and prev_ok
                    and np.isfinite(lsh)
                    and prev_c <= lsh < price
                    and body >= disp_atr * at
                ):
                    b_state = 2
                    b_mss_t = t
                    b_smr_lo = b_ext
                    if bull_fvg[t, j]:
                        ce = np.float32(0.5) * (fvg_lo[t, j] + fvg_hi[t, j])
                        st_c = b_smr_lo
                        if valid[t - 2, j] and l[t - 2, j] < st_c:
                            st_c = l[t - 2, j]
                        risk = ce - st_c
                        reward = b_oc_hi - ce
                        if risk > 0.0 and reward > 0.0 and reward >= min_rr * risk:
                            emit_b = True
                            b_e_px = ce
                            b_st_px = st_c
                            b_tg_px = b_oc_hi
                            b_state = 0
            else:
                ochi = oc_raw_hi[t, j]
                oclo = oc_raw_lo[t, j]
                if (
                    np.isfinite(ochi)
                    and np.isfinite(oclo)
                    and ochi > oclo
                    and (ochi - oclo) <= oc_rng_max * at
                    and price < oclo
                ):
                    b_state = 1
                    b_oc_hi = ochi
                    b_oc_lo = oclo
                    b_ext = lo
                    b_exp_t = t
                    b_expanded = (oclo - lo) >= exp_atr * at

            emit_s = False
            s_e_px = np.nan
            s_st_px = np.nan
            s_tg_px = np.nan

            # --- Bearish MMSM ---
            if s_state == 2:
                if hi > s_smr_hi or (t - s_mss_t) > smr_lb or price <= s_oc_lo:
                    s_state = 0
                elif bear_fvg[t, j]:
                    ce = np.float32(0.5) * (fvg_lo[t, j] + fvg_hi[t, j])
                    st_c = s_smr_hi
                    if valid[t - 2, j] and h[t - 2, j] > st_c:
                        st_c = h[t - 2, j]
                    risk = st_c - ce
                    reward = ce - s_oc_lo
                    if risk > 0.0 and reward > 0.0 and reward >= min_rr * risk:
                        emit_s = True
                        s_e_px = ce
                        s_st_px = st_c
                        s_tg_px = s_oc_lo
                        s_state = 0
            elif s_state == 1:
                if hi > s_ext:
                    s_ext = hi
                if (s_ext - s_oc_hi) >= exp_atr * at:
                    s_expanded = True
                if (t - s_exp_t) > max_exp_bars or price <= s_oc_lo:
                    s_state = 0
                    s_expanded = False
                elif (
                    s_expanded
                    and prev_ok
                    and np.isfinite(lsl)
                    and prev_c >= lsl > price
                    and -body >= disp_atr * at
                ):
                    s_state = 2
                    s_mss_t = t
                    s_smr_hi = s_ext
                    if bear_fvg[t, j]:
                        ce = np.float32(0.5) * (fvg_lo[t, j] + fvg_hi[t, j])
                        st_c = s_smr_hi
                        if valid[t - 2, j] and h[t - 2, j] > st_c:
                            st_c = h[t - 2, j]
                        risk = st_c - ce
                        reward = ce - s_oc_lo
                        if risk > 0.0 and reward > 0.0 and reward >= min_rr * risk:
                            emit_s = True
                            s_e_px = ce
                            s_st_px = st_c
                            s_tg_px = s_oc_lo
                            s_state = 0
            else:
                ochi = oc_raw_hi[t, j]
                oclo = oc_raw_lo[t, j]
                if (
                    np.isfinite(ochi)
                    and np.isfinite(oclo)
                    and ochi > oclo
                    and (ochi - oclo) <= oc_rng_max * at
                    and price > ochi
                ):
                    s_state = 1
                    s_oc_hi = ochi
                    s_oc_lo = oclo
                    s_ext = hi
                    s_exp_t = t
                    s_expanded = (hi - ochi) >= exp_atr * at

            # Suppress rare simultaneous dual emission
            if emit_b and not emit_s:
                side[t, j] = 1
                entry[t, j] = b_e_px
                stop[t, j] = b_st_px
                target[t, j] = b_tg_px
            elif emit_s and not emit_b:
                side[t, j] = -1
                entry[t, j] = s_e_px
                stop[t, j] = s_st_px
                target[t, j] = s_tg_px

    return side, entry, stop, target


@njit(cache=False, nogil=True)
def _sequence_causal(
    o, h, l, c, valid, atr, swing_hi, swing_lo, bull, bear, gap_lo, gap_hi,
    require_sweep, width, displacement,
):
    """Hardened causal ICT 2022 sequence: raid -> MSS -> fresh FVG.

    Fixes relative to ``indian_ict_wide_book_models._sequence``:
    - Tracks the true running sweep extreme (updating ``anchor`` on deeper
      sweeps before MSS) rather than freezing on the first reclaim wick.
    - Cancels pending raid/break setups immediately if price breaches
      ``anchor`` before the FVG completes.
    - Tightens FVG window to ``0 <= t - break_bar <= 2`` so the FVG belongs to
      the displacement leg (including completing on the MSS bar itself).
    - Extends ``stop_anchor`` to include FVG candle-1 extreme.
    - Guards ``valid[t - 1, j]`` and finite swing/ATR checks explicitly.
    """
    n_bars, n_stocks = c.shape
    side = np.zeros(c.shape, np.int8)
    entry = np.full(c.shape, np.nan, np.float32)
    stops = np.full(c.shape, np.nan, np.float32)

    for j in range(n_stocks):
        direction = 0
        raid_bar = -1000
        break_bar = -1000
        anchor = np.nan

        for t in range(1, n_bars):
            if not valid[t, j]:
                direction = 0
                raid_bar = -1000
                break_bar = -1000
                anchor = np.nan
                continue

            price = c[t, j]
            hi = h[t, j]
            lo = l[t, j]

            # Manage active post-break state waiting for fresh FVG
            if break_bar >= 0 and direction != 0:
                invalidated = (direction == 1 and lo < anchor) or (direction == -1 and hi > anchor)
                if invalidated or (t - break_bar) > 2:
                    direction = 0
                    raid_bar = -1000
                    break_bar = -1000
                    anchor = np.nan
                elif (direction == 1 and bull[t, j]) or (direction == -1 and bear[t, j]):
                    edge = gap_hi[t, j] if direction == 1 else gap_lo[t, j]
                    midpoint = np.float32(0.5) * (gap_hi[t, j] + gap_lo[t, j])
                    st = anchor
                    if t >= 2 and valid[t - 2, j]:
                        if direction == 1 and l[t - 2, j] < st:
                            st = l[t - 2, j]
                        elif direction == -1 and h[t - 2, j] > st:
                            st = h[t - 2, j]
                    side[t, j] = direction
                    entry[t, j] = edge * np.float32(1.0 - width) + midpoint * np.float32(width)
                    stops[t, j] = st
                    direction = 0
                    raid_bar = -1000
                    break_bar = -1000
                    anchor = np.nan
                    continue
                else:
                    continue

            # Expire stale pending raid and track true deeper sweep extreme
            if require_sweep and raid_bar >= 0 and direction != 0:
                if (t - raid_bar) > 8:
                    direction = 0
                    raid_bar = -1000
                    anchor = np.nan
                else:
                    if direction == 1 and lo < anchor:
                        anchor = lo
                    elif direction == -1 and hi > anchor:
                        anchor = hi

            # Check edge-triggered displacement MSS break
            prev_ok = valid[t - 1, j]
            at = atr[t, j]
            s_hi = swing_hi[t - 1, j]
            s_lo = swing_lo[t - 1, j]
            shift = 0
            if prev_ok and np.isfinite(at) and at > 0.0:
                body = price - o[t, j]
                if np.isfinite(s_hi) and c[t - 1, j] <= s_hi < price and body >= displacement * at:
                    shift = 1
                elif np.isfinite(s_lo) and c[t - 1, j] >= s_lo > price and -body >= displacement * at:
                    shift = -1

            if shift != 0 and (
                not require_sweep
                or (shift == direction and 1 <= (t - raid_bar) <= 8)
            ):
                if not require_sweep:
                    anchor = lo if shift == 1 else hi
                else:
                    if shift == 1 and lo < anchor:
                        anchor = lo
                    elif shift == -1 and hi > anchor:
                        anchor = hi
                direction = shift
                break_bar = t
                raid_bar = -1000

                # Also accept FVG completing right on the MSS displacement bar (t == break_bar)
                if (direction == 1 and bull[t, j]) or (direction == -1 and bear[t, j]):
                    edge = gap_hi[t, j] if direction == 1 else gap_lo[t, j]
                    midpoint = np.float32(0.5) * (gap_hi[t, j] + gap_lo[t, j])
                    st = anchor
                    if t >= 2 and valid[t - 2, j]:
                        if direction == 1 and l[t - 2, j] < st:
                            st = l[t - 2, j]
                        elif direction == -1 and h[t - 2, j] > st:
                            st = h[t - 2, j]
                    side[t, j] = direction
                    entry[t, j] = edge * np.float32(1.0 - width) + midpoint * np.float32(width)
                    stops[t, j] = st
                    direction = 0
                    break_bar = -1000
                    anchor = np.nan
                continue

            # Detect fresh single-bar liquidity sweep & reclaim
            if require_sweep:
                raid_long = np.isfinite(s_lo) and lo < s_lo < price
                raid_short = np.isfinite(s_hi) and hi > s_hi > price
                if raid_long != raid_short:
                    new_dir = 1 if raid_long else -1
                    if new_dir == direction and 1 <= (t - raid_bar) <= 8:
                        if new_dir == 1 and lo < anchor:
                            anchor = lo
                        elif new_dir == -1 and hi > anchor:
                            anchor = hi
                        raid_bar = t
                    else:
                        direction = new_dir
                        anchor = lo if new_dir == 1 else hi
                        raid_bar = t
                        break_bar = -1000

    return side, entry, stops


@njit(cache=False, nogil=True)
def _range_raids_causal(h, l, c, valid, prior_hi, prior_lo, dual, horizon, eq_target):
    """Causal single- and dual-sided prior-range raids with explicit targets.

    Fixes relative to ``indian_ict_wide_book_models._range_raids``:
    - Cancels pending ``dual_raid`` state immediately if an intervening bar
      closes strictly outside ``[bound_lo, bound_hi]`` (true breakout
      invalidates the range instead of swallowing state silently).
    - Requires strict favorable clearance to the target (opposing bound for
      ``single_raid``, range equilibrium midpoint for ``dual_raid`` and
      ``ipda_range_fade``).
    """
    n_bars, n_stocks = c.shape
    side = np.zeros(c.shape, np.int8)
    target = np.full(c.shape, np.nan, np.float32)

    for j in range(n_stocks):
        last_side = 0
        first_t = -1000
        bound_hi = np.nan
        bound_lo = np.nan

        for t in range(n_bars):
            if not valid[t, j]:
                last_side = 0
                continue
            close = c[t, j]
            if dual and last_side != 0:
                if (t - first_t) > horizon:
                    last_side = 0
                elif close > bound_hi or close < bound_lo:
                    # Breakout outside fixed prior range invalidates pending dual raid
                    last_side = 0
                    continue
                else:
                    mid = np.float32(0.5) * (bound_hi + bound_lo)
                    if last_side == 1 and h[t, j] > bound_hi > close:
                        if close > mid:
                            side[t, j] = -1
                            target[t, j] = mid
                        last_side = 0
                    elif last_side == -1 and l[t, j] < bound_lo < close:
                        if close < mid:
                            side[t, j] = 1
                            target[t, j] = mid
                        last_side = 0
                    continue

            hi = prior_hi[t, j]
            lo = prior_lo[t, j]
            if not (np.isfinite(hi) and np.isfinite(lo) and hi > lo):
                last_side = 0
                continue
            mid = np.float32(0.5) * (hi + lo)
            long_cap = mid if eq_target else hi
            short_cap = mid if eq_target else lo
            is_long = l[t, j] < lo < close < long_cap
            is_short = h[t, j] > hi > close > short_cap
            last_side = 0
            if is_long != is_short:
                last_side = 1 if is_long else -1
                first_t = t
                bound_hi = hi
                bound_lo = lo
                if not dual:
                    side[t, j] = last_side
                    target[t, j] = (mid if eq_target else hi) if is_long else (mid if eq_target else lo)

    return side, target


# ---------------------------------------------------------------------------
# Strategy patch functions
# ---------------------------------------------------------------------------

def _patch_mmxm(f: Dict[str, Any], profile: int):
    p = _check_profile(profile)
    h, l, c, v = f["h"], f["l"], f["c"], f["valid"]
    oc_raw_hi, oc_raw_lo = base._rolling_prev_max_min_count(h, l, v, 8, min_valid=5)
    oc_rng_max = np.float32((2.60, 2.00, 3.40)[p])
    exp_atr = np.float32((2.00, 2.80, 1.40)[p])
    disp_atr = np.float32((0.80, 1.15, 0.50)[p])
    max_exp_bars = int((30, 20, 45)[p])
    smr_lb = int((12, 8, 18)[p])
    min_rr = np.float32((1.00, 2.00, 0.00)[p])

    side, entry, stop, target = _mmxm_causal(
        f["o"], h, l, c, v, f["atr14"],
        oc_raw_hi, oc_raw_lo,
        f["last_sw_h"], f["last_sw_l"],
        f["bull_fvg"], f["bear_fvg"], f["fvg_lo"], f["fvg_hi"],
        oc_rng_max, exp_atr, disp_atr, max_exp_bars, smr_lb, min_rr,
    )
    return _finalize_with_target(side, entry, stop, target, f, 0)


def _make_ict22_patch(
    require_sweep: bool,
    width: float,
    policy: int,
    htf_filter: bool = False,
    room_filter: bool = False,
) -> Callable[[Dict[str, Any], int], Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]]:
    def _patch(f: Dict[str, Any], profile: int):
        p = _check_profile(profile)
        close, high, low = f["c"], f["h"], f["l"]
        disp = np.float32((0.80, 0.55, 1.15)[p])
        side, entry, stop = _sequence_causal(
            f["o"], high, low, close, f["valid"], f["atr14"],
            f["last_sw_h"], f["last_sw_l"],
            f["bull_fvg"], f["bear_fvg"], f["fvg_lo"], f["fvg_hi"],
            require_sweep, np.float32(width), disp,
        )
        if policy == 3:
            entry = close
        if htf_filter:
            if f["tf_mode"] == "weekly":
                return _empty_result(f, policy, has_target=True)
            wk_bias = f.get("completed_week_bias")
            if wk_bias is None:
                wk_bias = base._compute_group_ohlc(
                    f["o"], high, low, close, f["valid"],
                    f["week_id"], need_running=False, need_prev2_bias=True,
                )["daily_bias"]
            side = np.where(
                (side == wk_bias) & (side == f["daily_bias"]), side, np.int8(0)
            ).astype(np.int8)
        if room_filter:
            boundary = np.where(side > 0, f["prev_week_h"], f["prev_week_l"]).astype(np.float32)
            ok_room = (
                np.isfinite(boundary)
                & np.isfinite(entry)
                & np.isfinite(stop)
                & (side * (boundary - entry) >= np.float32(1.5) * np.abs(entry - stop))
            )
            side = np.where(ok_room, side, np.int8(0)).astype(np.int8)
            target = np.where(side != 0, boundary, np.nan).astype(np.float32)
        else:
            target = _nearest_opposing_pool(side, entry, f)
        return _finalize_with_target(side, entry, stop, target, f, policy)

    return _patch


def _make_gap_patch(weekly: bool, fade: bool):
    def _patch(f: Dict[str, Any], profile: int):
        p = _check_profile(profile)
        o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
        groups = f["week_id"] if weekly else f["session_id"]
        previous = f["prev_week_c"] if weekly else f["prev_sess_c"]
        threshold = np.float32((0.30, 0.15, 0.60)[p])
        T, N = c.shape

        # Per-symbol first valid bar of each session/week (handles halted bar 0)
        first_valid = np.zeros((T, N), dtype=bool)
        cur_g = -1
        seen = np.zeros(N, dtype=bool)
        for t in range(T):
            g = int(groups[t])
            if g != cur_g:
                cur_g = g
                seen.fill(False)
            fv = v[t] & (~seen)
            if np.any(fv):
                first_valid[t, fv] = True
                seen[fv] = True

        # Do not evaluate opening gap on the very first group with no prior close
        opening_gap = o - previous
        direction = np.where(opening_gap > 0.0, np.int8(1), np.int8(-1))
        substantial = (
            first_valid
            & np.isfinite(previous)
            & (previous > 0.0)
            & np.isfinite(atr)
            & (atr > 0.0)
            & (np.abs(opening_gap) >= threshold * atr)
        )
        move = direction * (c - o)
        if fade:
            rem = direction * (c - previous)
            confirms = (move < 0.0) & (rem >= np.float32(0.25) * np.abs(opening_gap))
            side = np.where(substantial & confirms, -direction, np.int8(0)).astype(np.int8)
            target: Optional[np.ndarray] = np.where(side != 0, previous, np.nan).astype(np.float32)
        else:
            ce = np.float32(0.5) * (o + previous)
            holds_ce = np.where(direction > 0, l >= ce, h <= ce)
            side = np.where(substantial & (move > 0.0) & holds_ce, direction, np.int8(0)).astype(np.int8)
            target = None

        stop = np.where(side > 0, l, h).astype(np.float32)
        return _finalize_with_target(side, c, stop, target, f, 3)

    return _patch


def _make_raid_patch(dual: bool):
    def _patch(f: Dict[str, Any], profile: int):
        p = _check_profile(profile)
        h, l, c, v = f["h"], f["l"], f["c"], f["valid"]
        window = int((10, 5, 20)[p])
        hi, lo = base._rolling_prev_max_min_count(h, l, v, window, min_valid=window)
        side, target = _range_raids_causal(h, l, c, v, hi, lo, dual, 6, dual)
        stop = np.where(side > 0, l, h).astype(np.float32)
        return _finalize_with_target(side, c, stop, target, f, 3)

    return _patch


def _patch_ipda_fade(f: Dict[str, Any], profile: int):
    p = _check_profile(profile)
    if f["tf_mode"] != "delivery":
        return _empty_result(f, 3, has_target=True)
    h, l, c, v = f["h"], f["l"], f["c"], f["valid"]
    window = int((40, 20, 60)[p])
    hi, lo = base._rolling_prev_max_min_count(h, l, v, window, min_valid=window)
    side, target = _range_raids_causal(h, l, c, v, hi, lo, False, 0, True)
    stop = np.where(side > 0, l, h).astype(np.float32)
    return _finalize_with_target(side, c, stop, target, f, 3)


def _patch_ipda_continue(f: Dict[str, Any], profile: int):
    p = _check_profile(profile)
    if f["tf_mode"] != "delivery":
        return _empty_result(f, 3, has_target=False)
    o, h, l, c, v = f["o"], f["h"], f["l"], f["c"], f["valid"]
    window = int((40, 20, 60)[p])
    hi, lo = base._rolling_prev_max_min_count(h, l, v, window, min_valid=window)
    T, N = c.shape
    side = np.zeros((T, N), dtype=np.int8)
    if T >= 2:
        body = c[1:] - o[1:]
        prev_in_hi = v[:-1] & np.isfinite(hi[:-1]) & (c[:-1] <= hi[:-1])
        prev_in_lo = v[:-1] & np.isfinite(lo[:-1]) & (c[:-1] >= lo[:-1])
        ok_hi = v[1:] & np.isfinite(hi[1:]) & prev_in_hi & (c[1:] > hi[1:]) & (body > 0.0)
        ok_lo = v[1:] & np.isfinite(lo[1:]) & prev_in_lo & (c[1:] < lo[1:]) & (body < 0.0)
        only_l = ok_hi & (~ok_lo)
        only_s = ok_lo & (~ok_hi)
        side[1:][only_l] = 1
        side[1:][only_s] = -1
    stop = np.where(side > 0, l, h).astype(np.float32)
    return _finalize_with_target(side, c, stop, None, f, 3)


PATCHES: Dict[
    str,
    Callable[[Dict[str, Any], int], Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[np.ndarray]]],
] = {
    "mmxm": _patch_mmxm,
    "ict22_edge": _make_ict22_patch(require_sweep=True, width=0.0, policy=0),
    "ict22_mid": _make_ict22_patch(require_sweep=True, width=1.0, policy=0),
    "ict22_market": _make_ict22_patch(require_sweep=True, width=1.0, policy=3),
    "ict22_break_fvg": _make_ict22_patch(require_sweep=False, width=1.0, policy=0),
    "ict22_mid_htf": _make_ict22_patch(require_sweep=True, width=1.0, policy=0, htf_filter=True),
    "ict22_mid_room": _make_ict22_patch(require_sweep=True, width=1.0, policy=0, room_filter=True),
    "ndog_fade": _make_gap_patch(weekly=False, fade=True),
    "ndog_continue": _make_gap_patch(weekly=False, fade=False),
    "nwog_fade": _make_gap_patch(weekly=True, fade=True),
    "nwog_continue": _make_gap_patch(weekly=True, fade=False),
    "dual_raid": _make_raid_patch(dual=True),
    "single_raid": _make_raid_patch(dual=False),
    "ipda_range_fade": _patch_ipda_fade,
    "ipda_range_continue": _patch_ipda_continue,
}
