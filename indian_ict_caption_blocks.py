"""Caption-traced causal patches for ICT block, FVG, MSS, and CISD strategies.

Source transcripts (all read completely; evidence logged in
``experiments/ict_caption_blocks.json``):
- ``75S4vwD4P1U`` (Breaker Blocks)
- ``9PKJ0U1gl4g`` (Propulsion Block)
- ``bbWPoajy2MY`` (Mitigation Blocks)
- ``DMUiDBnTYc8`` (Order Blocks)
- ``E89d1HArbgM`` (MSS vs CISD)
- ``ZVUDpCyvxfQ`` (Fair Value Gaps)
- ``_94CPMjWi9E`` (Market Structure Shift)
- ``uDJI2AbyyCs`` (Inversion FVG)

Exports:
- ``PATCHES``: dict mapping each scoped slug to ``fn(features, profile)``
  returning ``(side, entry, stop_anchor, policy, target)`` with aligned 2D
  NumPy arrays, scalar integer ``policy``, and ``target`` as an absolute
  ``float32`` price grid known at signal bar (``NaN`` where no eligible
  target exists) or ``None`` when the source defines no mechanical target.
- ``STYLES`` / ``TIMEFRAMES``: empty optional overrides (all 8 slugs remain
  valid across ``intraday``, ``delivery``, and ``weekly``).

All logic is strictly causal (no future bars) and reuses helpers from
``indian_ict_wide_signals``. No external data or canonical NSE session
alignments are invented.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

import indian_ict_wide_signals as base


STYLES: Dict[str, Tuple[str, ...]] = {}
TIMEFRAMES: Dict[str, Tuple[str, ...]] = {}


# ---------------------------------------------------------------------------
# Shared causal helpers
# ---------------------------------------------------------------------------

def _validate_profile(profile: int) -> int:
    if isinstance(profile, bool) or int(profile) not in base.VALID_PROFILES:
        raise ValueError(f"profile must be in {base.VALID_PROFILES}, got {profile!r}")
    return int(profile)


def _nearest_liquidity_target(
    entry: np.ndarray, side: np.ndarray, f: Dict[str, Any]
) -> np.ndarray:
    """Return nearest causal opposing liquidity pool strictly beyond entry.

    Candidates are strictly known at signal bar ``t``:
    - Long  (+1): ``last_sw_h``, ``prev_sw_h``, ``prev_sess_h``, ``prev_week_h``
    - Short (-1): ``last_sw_l``, ``prev_sw_l``, ``prev_sess_l``, ``prev_week_l``

    Returns ``float32 [T, N]`` with ``NaN`` where ``side == 0`` or no eligible
    opposing liquidity pool exists strictly beyond ``entry``.
    """
    e = np.asarray(entry, dtype=np.float32)
    s = np.asarray(side, dtype=np.int8)
    target = np.full(e.shape, np.nan, dtype=np.float32)
    eps = np.float32(1e-4) * np.maximum(np.where(np.isfinite(e), e, np.float32(1.0)), np.float32(1.0))

    long_m = (s == 1) & np.isfinite(e) & (e > 0.0)
    if np.any(long_m):
        best = np.full(e.shape, np.inf, dtype=np.float32)
        for key in ("last_sw_h", "prev_sw_h", "prev_sess_h", "prev_week_h"):
            cand = f[key]
            ok = long_m & np.isfinite(cand) & (cand > e + eps)
            best = np.where(ok & (cand < best), cand, best)
        valid_b = long_m & np.isfinite(best)
        target[valid_b] = best[valid_b]

    short_m = (s == -1) & np.isfinite(e) & (e > 0.0)
    if np.any(short_m):
        best = np.full(e.shape, -np.inf, dtype=np.float32)
        for key in ("last_sw_l", "prev_sw_l", "prev_sess_l", "prev_week_l"):
            cand = f[key]
            ok = short_m & np.isfinite(cand) & (cand > 0.0) & (cand < e - eps)
            best = np.where(ok & (cand > best), cand, best)
        valid_s = short_m & np.isfinite(best)
        target[valid_s] = best[valid_s]

    return target


def _zone_tapped(
    lo_t: np.ndarray,
    hi_t: np.ndarray,
    slot_lo: np.ndarray,
    slot_hi: np.ndarray,
    slot_age: np.ndarray,
    max_age: int,
) -> np.ndarray:
    """True for each symbol if bar ``t`` overlaps any active zone in [K, N]."""
    active = (slot_age >= 1) & (slot_age <= max_age) & np.isfinite(slot_lo) & np.isfinite(slot_hi)
    hit = active & (lo_t[None, :] <= slot_hi) & (hi_t[None, :] >= slot_lo)
    return np.any(hit, axis=0)


def _push_slot(
    slot_lo: np.ndarray,
    slot_hi: np.ndarray,
    slot_age: np.ndarray,
    slot_ptr: np.ndarray,
    mask: np.ndarray,
    new_lo: np.ndarray,
    new_hi: np.ndarray,
    slot_extra: Optional[np.ndarray] = None,
    new_extra: Optional[np.ndarray] = None,
) -> None:
    """Insert new zones into a fixed-size [K, N] circular buffer."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    k = slot_lo.shape[0]
    p = slot_ptr[idx]
    slot_lo[p, idx] = new_lo[idx]
    slot_hi[p, idx] = new_hi[idx]
    slot_age[p, idx] = 0
    if slot_extra is not None and new_extra is not None:
        slot_extra[p, idx] = new_extra[idx]
    slot_ptr[idx] = (p + 1) % k


def _sweep_masks_at_bar(
    h_t: np.ndarray,
    l_t: np.ndarray,
    vm: np.ndarray,
    f: Dict[str, Any],
    t: int,
    include_swing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Causal liquidity sweep flags strictly past known swing/session/week levels."""
    psl = f["prev_sess_l"][t]
    pwl = f["prev_week_l"][t]
    psh = f["prev_sess_h"][t]
    pwh = f["prev_week_h"][t]

    sw_b = (np.isfinite(psl) & (l_t < psl)) | (np.isfinite(pwl) & (l_t < pwl))
    sw_s = (np.isfinite(psh) & (h_t > psh)) | (np.isfinite(pwh) & (h_t > pwh))
    if include_swing:
        lsl = f["last_sw_l"][t]
        lsh = f["last_sw_h"][t]
        sw_b = sw_b | (np.isfinite(lsl) & (l_t < lsl))
        sw_s = sw_s | (np.isfinite(lsh) & (h_t > lsh))
    return vm & sw_b, vm & sw_s


def _extract_opposite_series(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    start_bar: int,
    end_bar: int,
    j: int,
    want_up_close: bool,
) -> Tuple[float, float]:
    """Extract wick-inclusive [lo, hi] of the last opposite-color candle series.

    Matches ``75S4vwD4P1U`` (00:52, 02:38, 07:21):
    - Bullish breaker: single or series of UP-close candles (``c > o``)
      between ``start_bar`` (Low) and ``end_bar`` (High), including wicks.
    - Bearish breaker: single or series of DOWN-close candles (``c < o``)
      between ``start_bar`` (High) and ``end_bar`` (Low), including wicks.

    Falls back to ``end_bar`` if no strictly matching candle lies in range.
    """
    s_b = max(0, int(start_bar))
    e_b = max(s_b, int(end_bar))
    found = False
    blk_lo = np.inf
    blk_hi = -np.inf
    for bar in range(e_b, s_b - 1, -1):
        if not v[bar, j]:
            if found:
                break
            continue
        is_match = (c[bar, j] > o[bar, j]) if want_up_close else (c[bar, j] < o[bar, j])
        if is_match:
            found = True
            if l[bar, j] < blk_lo:
                blk_lo = float(l[bar, j])
            if h[bar, j] > blk_hi:
                blk_hi = float(h[bar, j])
        elif found:
            break
    if not found:
        blk_lo = float(l[e_b, j])
        blk_hi = float(h[e_b, j])
    return blk_lo, blk_hi


def _structure_block_signal(
    f: Dict[str, Any],
    profile: int,
    require_sweep: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Shared causal detector for ``breaker_block`` and ``mitigation_block``.

    Enforces strict confirmed 2L2R swing chronology:
    - Bullish: ``prev_l_bar < cur_h_bar < cur_l_bar`` with ``LL < prev_L``
      (breaker) or ``HL > prev_L`` (mitigation), followed by displacement close
      above ``cur_H``.
    - Bearish: ``prev_h_bar < cur_l_bar < cur_h_bar`` with ``HH > prev_H``
      (breaker) or ``LH < prev_H`` (mitigation), followed by displacement close
      below ``cur_L``.
    """
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    sw_hc, sw_lc = f["sw_h_conf"], f["sw_l_conf"]
    lsh, psh = f["last_sw_h"], f["prev_sw_h"]
    lsl, psl = f["last_sw_l"], f["prev_sw_l"]
    lsh_bar, lsl_bar = f["last_sw_h_bar"], f["last_sw_l_bar"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]

    k_disp = np.float32((0.90, 1.20, 0.60)[profile])
    max_age = (40, 28, 60)[profile]
    sweep_buf = np.float32((0.0, 0.05, 0.0)[profile])
    min_hl_gap = np.float32((0.05, 0.15, 0.0)[profile])
    use_swing_stop = profile == 1

    # SMT proxy arrays for mitigation_block profile 1 (bbWPoajy2MY 02:29-03:45)
    use_mit_smt = (not require_sweep) and (profile == 1)
    use_mit_fvg = (not require_sweep) and (profile == 0)
    use_brk_fvg = require_sweep and (profile == 1)
    if use_mit_smt:
        b_lsl, b_psl = f["bench_last_sw_l"], f["bench_prev_sw_l"]
        b_lsh, b_psh = f["bench_last_sw_h"], f["bench_prev_sw_h"]
        b_valid = f["bench_valid"]
        bl_t_arr = f["bench_l"]
        bh_t_arr = f["bench_h"]

    T, N = c.shape
    if T < 6:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 0, np.full((T, N), np.nan, dtype=np.float32)

    bull_ev = np.zeros((T, N), dtype=bool)
    bear_ev = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    b_tgt = np.full((T, N), np.nan, dtype=np.float32)
    s_tgt = np.full((T, N), np.nan, dtype=np.float32)

    # Track previous confirmed swing bar indices for strict chronology checks.
    cur_h_b = np.full(N, -1, dtype=np.int32)
    prev_h_b = np.full(N, -1, dtype=np.int32)
    cur_l_b = np.full(N, -1, dtype=np.int32)
    prev_l_b = np.full(N, -1, dtype=np.int32)

    # Candidate state per symbol.
    cb_lvl = np.full(N, np.nan, dtype=np.float32)
    cb_blk_lo = np.full(N, np.nan, dtype=np.float32)
    cb_blk_hi = np.full(N, np.nan, dtype=np.float32)
    cb_ext_lo = np.full(N, np.nan, dtype=np.float32)
    cb_age = np.full(N, 9999, dtype=np.int32)
    cb_on = np.zeros(N, dtype=bool)

    cs_lvl = np.full(N, np.nan, dtype=np.float32)
    cs_blk_lo = np.full(N, np.nan, dtype=np.float32)
    cs_blk_hi = np.full(N, np.nan, dtype=np.float32)
    cs_ext_hi = np.full(N, np.nan, dtype=np.float32)
    cs_age = np.full(N, 9999, dtype=np.int32)
    cs_on = np.zeros(N, dtype=bool)

    # Track running benchmark low/high since last swing for causal SMT proxy.
    if use_mit_smt:
        b_recent_ll = np.zeros(T, dtype=bool)
        b_recent_hh = np.zeros(T, dtype=bool)
        for tt in range(1, T):
            lo_w = max(0, tt - 10)
            if np.isfinite(b_psl[tt]) and np.any(b_valid[lo_w : tt + 1]):
                b_min = np.nanmin(np.where(b_valid[lo_w : tt + 1], bl_t_arr[lo_w : tt + 1], np.nan))
                b_recent_ll[tt] = np.isfinite(b_min) and (
                    b_min < b_psl[tt] or (np.isfinite(b_lsl[tt]) and b_lsl[tt] < b_psl[tt])
                )
            if np.isfinite(b_psh[tt]) and np.any(b_valid[lo_w : tt + 1]):
                b_max = np.nanmax(np.where(b_valid[lo_w : tt + 1], bh_t_arr[lo_w : tt + 1], np.nan))
                b_recent_hh[tt] = np.isfinite(b_max) and (
                    b_max > b_psh[tt] or (np.isfinite(b_lsh[tt]) and b_lsh[tt] > b_psh[tt])
                )

    body = np.abs(c - o)
    for t in range(4, T):
        cb_age += 1
        cs_age += 1
        cb_on &= cb_age <= max_age
        cs_on &= cs_age <= max_age

        nh = sw_hc[t]
        if np.any(nh):
            prev_h_b[nh] = cur_h_b[nh]
            cur_h_b[nh] = lsh_bar[t, nh]
        nl = sw_lc[t]
        if np.any(nl):
            prev_l_b[nl] = cur_l_b[nl]
            cur_l_b[nl] = lsl_bar[t, nl]

        vm = v[t] & np.isfinite(atr[t])

        # Register bullish candidate on newly confirmed swing low.
        chron_b = (prev_l_b >= 0) & (prev_l_b < cur_h_b) & (cur_h_b < cur_l_b)
        if require_sweep:
            cond_b = (
                nl & vm & chron_b & np.isfinite(psl[t]) & np.isfinite(lsh[t])
                & (lsl[t] < psl[t] - sweep_buf * atr[t]) & (lsh[t] > lsl[t])
            )
        else:
            cond_b = (
                nl & vm & chron_b & np.isfinite(psl[t]) & np.isfinite(lsh[t])
                & (lsl[t] > psl[t] + min_hl_gap * atr[t]) & (lsh[t] > lsl[t])
            )
            if use_mit_smt and not b_recent_ll[t]:
                cond_b = np.zeros(N, dtype=bool)
        if np.any(cond_b):
            idx = np.flatnonzero(cond_b)
            for j in idx:
                blk_lo, blk_hi = _extract_opposite_series(
                    o, h, l, c, v, int(prev_l_b[j]), int(cur_h_b[j]), int(j), want_up_close=True
                )
                cb_lvl[j] = lsh[t, j]
                cb_blk_lo[j] = np.float32(blk_lo)
                cb_blk_hi[j] = np.float32(min(blk_hi, float(lsh[t, j])))
                cb_ext_lo[j] = lsl[t, j]
                cb_age[j] = 0
                cb_on[j] = True

        # Register bearish candidate on newly confirmed swing high.
        chron_s = (prev_h_b >= 0) & (prev_h_b < cur_l_b) & (cur_l_b < cur_h_b)
        if require_sweep:
            cond_s = (
                nh & vm & chron_s & np.isfinite(psh[t]) & np.isfinite(lsl[t])
                & (lsh[t] > psh[t] + sweep_buf * atr[t]) & (lsl[t] < lsh[t])
            )
        else:
            cond_s = (
                nh & vm & chron_s & np.isfinite(psh[t]) & np.isfinite(lsl[t])
                & (lsh[t] < psh[t] - min_hl_gap * atr[t]) & (lsl[t] < lsh[t])
            )
            if use_mit_smt and not b_recent_hh[t]:
                cond_s = np.zeros(N, dtype=bool)
        if np.any(cond_s):
            idx = np.flatnonzero(cond_s)
            for j in idx:
                blk_lo, blk_hi = _extract_opposite_series(
                    o, h, l, c, v, int(prev_h_b[j]), int(cur_l_b[j]), int(j), want_up_close=False
                )
                cs_lvl[j] = lsl[t, j]
                cs_blk_lo[j] = np.float32(max(blk_lo, float(lsl[t, j])))
                cs_blk_hi[j] = np.float32(blk_hi)
                cs_ext_hi[j] = lsh[t, j]
                cs_age[j] = 0
                cs_on[j] = True

        # Update/invalidate mitigation candidates if HL/LH breaks before BOS.
        if not require_sweep:
            cb_on &= ~(vm & (c[t] < cb_ext_lo))
            cs_on &= ~(vm & (c[t] > cs_ext_hi))
        else:
            # Track deepest wick of manipulation leg before breaker trigger.
            upd_b = cb_on & vm & (l[t] < cb_ext_lo)
            if np.any(upd_b):
                cb_ext_lo[upd_b] = l[t, upd_b]
            upd_s = cs_on & vm & (h[t] > cs_ext_hi)
            if np.any(upd_s):
                cs_ext_hi[upd_s] = h[t, upd_s]

        # Fresh displacement close past intermediate swing.
        fvg_ok_b = bf[t] | bf[t - 1]
        fvg_ok_s = sf[t] | sf[t - 1]

        tb = (
            cb_on & vm & (c[t - 1] <= cb_lvl) & (c[t] > cb_lvl)
            & (c[t] > o[t]) & (body[t] >= k_disp * atr[t])
        )
        if use_brk_fvg or use_mit_fvg:
            tb &= fvg_ok_b
        if np.any(tb):
            bull_ev[t, tb] = True
            b_e[t, tb] = cb_blk_hi[tb]
            b_st[t, tb] = cb_ext_lo[tb] if use_swing_stop else cb_blk_lo[tb]
            if require_sweep:
                # 75S4vwD4P1U 08:06-08:55: manipulation leg H -> LL projected -2.0 SD
                sd = base.sd_projection_levels(cb_ext_lo[tb], cb_lvl[tb], np.ones(np.count_nonzero(tb), dtype=np.int8))
                b_tgt[t, tb] = sd["-2.0"]
            cb_on[tb] = False

        ts = (
            cs_on & vm & (c[t - 1] >= cs_lvl) & (c[t] < cs_lvl)
            & (c[t] < o[t]) & (body[t] >= k_disp * atr[t])
        )
        if use_brk_fvg or use_mit_fvg:
            ts &= fvg_ok_s
        if np.any(ts):
            bear_ev[t, ts] = True
            s_e[t, ts] = cs_blk_lo[ts]
            s_st[t, ts] = cs_ext_hi[ts] if use_swing_stop else cs_blk_hi[ts]
            if require_sweep:
                # 75S4vwD4P1U 08:06-08:55: manipulation leg L -> HH projected -2.0 SD
                sd = base.sd_projection_levels(cs_lvl[ts], cs_ext_hi[ts], -np.ones(np.count_nonzero(ts), dtype=np.int8))
                s_tgt[t, ts] = sd["-2.0"]
            cs_on[ts] = False

    side, entry, stop = base._resolve_conflict(bull_ev, bear_ev, b_e, s_e, b_st, s_st)
    if require_sweep:
        target = np.full((T, N), np.nan, dtype=np.float32)
        long_m = side == 1
        short_m = side == -1
        target[long_m] = b_tgt[long_m]
        target[short_m] = s_tgt[short_m]
        # Ensure target lies strictly on profit side of entry; NaN otherwise.
        eps = np.float32(1e-4) * np.maximum(np.where(np.isfinite(entry), entry, np.float32(1.0)), np.float32(1.0))
        ok_t = (
            ((side == 1) & np.isfinite(target) & (target > entry + eps))
            | ((side == -1) & np.isfinite(target) & (target > 0.0) & (target < entry - eps))
        )
        target = np.where(ok_t, target, np.nan).astype(np.float32)
    else:
        target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 0, target


# ---------------------------------------------------------------------------
# Strategy patches (8 scope slugs)
# ---------------------------------------------------------------------------

def patch_order_block(f: Dict[str, Any], profile: int):
    """Order Block (DMUiDBnTYc8): multi-bar opposite series + important level + open/MT.

    Replaces the single-lag FVG+MSS-same-bar detector with a causal opposing
    candle-series state machine:
    - Taps an important level (active prior FVG, active prior OB, or sweep of
      confirmed 2L2R swing / prior-session / prior-week extreme).
    - Validates on a fresh displacement close past the opening price of the
      first candle in the consecutive opposite-close series.
    - Limit entry (``policy=0``) at series opening price (profiles 0/2) or true
      series body-range 50% mean threshold (profile 1, which also strictly
      requires a prior liquidity sweep).
    - Stop anchor at the full run/sweep extreme.
    - Target at nearest causal opposing BSL/SSL liquidity pool (``NaN`` if none).
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    k_disp = np.float32((0.75, 1.00, 0.45)[p])
    max_gap = 3
    max_run = 12
    fvg_max_age = 40
    ob_max_age = 50
    use_mt = p == 1
    require_sweep = p == 1

    T, N = c.shape
    if T < 6:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 0, np.full((T, N), np.nan, dtype=np.float32)

    side, entry, stop = base._empty_signal(T, N)
    body = np.abs(c - o)

    K = 8
    # Active un-invalidated FVG stacks (for important-level tap checks).
    bf_lo = np.full((K, N), np.nan, dtype=np.float32)
    bf_hi = np.full((K, N), np.nan, dtype=np.float32)
    bf_age = np.full((K, N), 9999, dtype=np.int32)
    bf_ptr = np.zeros(N, dtype=np.int32)

    sf_lo = np.full((K, N), np.nan, dtype=np.float32)
    sf_hi = np.full((K, N), np.nan, dtype=np.float32)
    sf_age = np.full((K, N), 9999, dtype=np.int32)
    sf_ptr = np.zeros(N, dtype=np.int32)

    # Active validated OB stacks (for continuation OB important-level taps).
    ob_b_lo = np.full((K, N), np.nan, dtype=np.float32)
    ob_b_hi = np.full((K, N), np.nan, dtype=np.float32)
    ob_b_age = np.full((K, N), 9999, dtype=np.int32)
    ob_b_ptr = np.zeros(N, dtype=np.int32)

    ob_s_lo = np.full((K, N), np.nan, dtype=np.float32)
    ob_s_hi = np.full((K, N), np.nan, dtype=np.float32)
    ob_s_age = np.full((K, N), 9999, dtype=np.int32)
    ob_s_ptr = np.zeros(N, dtype=np.int32)

    # Consecutive down-close (bullish OB candidate) and up-close (bearish OB candidate) runs.
    dn_len = np.zeros(N, dtype=np.int32)
    dn_open = np.full(N, np.nan, dtype=np.float32)
    dn_b_lo = np.full(N, np.nan, dtype=np.float32)
    dn_b_hi = np.full(N, np.nan, dtype=np.float32)
    dn_low = np.full(N, np.nan, dtype=np.float32)
    dn_imp = np.zeros(N, dtype=bool)
    dn_sw = np.zeros(N, dtype=bool)
    dn_age = np.full(N, 9999, dtype=np.int32)

    up_len = np.zeros(N, dtype=np.int32)
    up_open = np.full(N, np.nan, dtype=np.float32)
    up_b_lo = np.full(N, np.nan, dtype=np.float32)
    up_b_hi = np.full(N, np.nan, dtype=np.float32)
    up_high = np.full(N, np.nan, dtype=np.float32)
    up_imp = np.zeros(N, dtype=bool)
    up_sw = np.zeros(N, dtype=bool)
    up_age = np.full(N, 9999, dtype=np.int32)

    for t in range(2, T):
        bf_age += 1
        sf_age += 1
        ob_b_age += 1
        ob_s_age += 1
        dn_age += 1
        up_age += 1

        vm = v[t] & np.isfinite(atr[t])
        is_dn = vm & (c[t] < o[t])
        is_up = vm & (c[t] > o[t])

        sw_b, sw_s = _sweep_masks_at_bar(h[t], l[t], vm, f, t, include_swing=True)
        tap_b = sw_b | _zone_tapped(l[t], h[t], bf_lo, bf_hi, bf_age, fvg_max_age) | _zone_tapped(
            l[t], h[t], ob_b_lo, ob_b_hi, ob_b_age, ob_max_age
        )
        tap_s = sw_s | _zone_tapped(l[t], h[t], sf_lo, sf_hi, sf_age, fvg_max_age) | _zone_tapped(
            l[t], h[t], ob_s_lo, ob_s_hi, ob_s_age, ob_max_age
        )

        # Trigger check: fresh close past opening price of opposing run.
        ctx_b = dn_sw if require_sweep else dn_imp
        ctx_s = up_sw if require_sweep else up_imp
        cross_b = (dn_len >= 1) & (dn_age <= max_gap) & np.isfinite(dn_open) & (c[t - 1] <= dn_open) & (c[t] > dn_open)
        cross_s = (up_len >= 1) & (up_age <= max_gap) & np.isfinite(up_open) & (c[t - 1] >= up_open) & (c[t] < up_open)

        hit_b = is_up & cross_b & ctx_b & (body[t] >= k_disp * atr[t])
        hit_s = is_dn & cross_s & ctx_s & (body[t] >= k_disp * atr[t])
        only_b = hit_b & (~hit_s)
        only_s = hit_s & (~hit_b)

        if np.any(only_b):
            e_px = np.float32(0.5) * (dn_b_lo[only_b] + dn_b_hi[only_b]) if use_mt else dn_open[only_b]
            side[t, only_b] = 1
            entry[t, only_b] = e_px
            stop[t, only_b] = np.minimum(dn_low[only_b], l[t, only_b])
            _push_slot(
                ob_b_lo, ob_b_hi, ob_b_age, ob_b_ptr, only_b,
                np.minimum(dn_low, l[t]), dn_open,
            )
        if np.any(only_s):
            e_px = np.float32(0.5) * (up_b_lo[only_s] + up_b_hi[only_s]) if use_mt else up_open[only_s]
            side[t, only_s] = -1
            entry[t, only_s] = e_px
            stop[t, only_s] = np.maximum(up_high[only_s], h[t, only_s])
            _push_slot(
                ob_s_lo, ob_s_hi, ob_s_age, ob_s_ptr, only_s,
                up_open, np.maximum(up_high, h[t]),
            )

        # Clear any run already closed through (even if displacement was too small).
        clr_dn = vm & (dn_len >= 1) & np.isfinite(dn_open) & (c[t] > dn_open)
        if np.any(clr_dn):
            dn_len[clr_dn] = 0
            dn_imp[clr_dn] = False
            dn_sw[clr_dn] = False
            dn_age[clr_dn] = 9999
        clr_up = vm & (up_len >= 1) & np.isfinite(up_open) & (c[t] < up_open)
        if np.any(clr_up):
            up_len[clr_up] = 0
            up_imp[clr_up] = False
            up_sw[clr_up] = False
            up_age[clr_up] = 9999

        # Update consecutive down-close series.
        start_dn = is_dn & ((dn_age > 1) | (dn_len == 0) | (dn_len >= max_run))
        cont_dn = is_dn & (~start_dn)
        if np.any(start_dn):
            dn_len[start_dn] = 1
            dn_open[start_dn] = o[t, start_dn]
            dn_b_lo[start_dn] = c[t, start_dn]
            dn_b_hi[start_dn] = o[t, start_dn]
            dn_low[start_dn] = l[t, start_dn]
            dn_imp[start_dn] = tap_b[start_dn]
            dn_sw[start_dn] = sw_b[start_dn]
            dn_age[start_dn] = 0
        if np.any(cont_dn):
            dn_len[cont_dn] += 1
            dn_b_lo[cont_dn] = np.minimum(dn_b_lo[cont_dn], c[t, cont_dn])
            dn_b_hi[cont_dn] = np.maximum(dn_b_hi[cont_dn], o[t, cont_dn])
            dn_low[cont_dn] = np.minimum(dn_low[cont_dn], l[t, cont_dn])
            dn_imp[cont_dn] |= tap_b[cont_dn]
            dn_sw[cont_dn] |= sw_b[cont_dn]
            dn_age[cont_dn] = 0

        # Update consecutive up-close series.
        start_up = is_up & ((up_age > 1) | (up_len == 0) | (up_len >= max_run))
        cont_up = is_up & (~start_up)
        if np.any(start_up):
            up_len[start_up] = 1
            up_open[start_up] = o[t, start_up]
            up_b_lo[start_up] = o[t, start_up]
            up_b_hi[start_up] = c[t, start_up]
            up_high[start_up] = h[t, start_up]
            up_imp[start_up] = tap_s[start_up]
            up_sw[start_up] = sw_s[start_up]
            up_age[start_up] = 0
        if np.any(cont_up):
            up_len[cont_up] += 1
            up_b_lo[cont_up] = np.minimum(up_b_lo[cont_up], o[t, cont_up])
            up_b_hi[cont_up] = np.maximum(up_b_hi[cont_up], c[t, cont_up])
            up_high[cont_up] = np.maximum(up_high[cont_up], h[t, cont_up])
            up_imp[cont_up] |= tap_s[cont_up]
            up_sw[cont_up] |= sw_s[cont_up]
            up_age[cont_up] = 0

        # Invalidate violated FVG/OB slots on full close beyond far edge.
        inv_bf = vm[None, :] & (bf_age <= fvg_max_age) & np.isfinite(bf_lo) & (c[t][None, :] < bf_lo)
        bf_age[inv_bf] = 9999
        inv_sf = vm[None, :] & (sf_age <= fvg_max_age) & np.isfinite(sf_hi) & (c[t][None, :] > sf_hi)
        sf_age[inv_sf] = 9999
        inv_ob_b = vm[None, :] & (ob_b_age <= ob_max_age) & np.isfinite(ob_b_lo) & (c[t][None, :] < ob_b_lo)
        ob_b_age[inv_ob_b] = 9999
        inv_ob_s = vm[None, :] & (ob_s_age <= ob_max_age) & np.isfinite(ob_s_hi) & (c[t][None, :] > ob_s_hi)
        ob_s_age[inv_ob_s] = 9999

        # Register fresh FVGs after evaluating bar t.
        _push_slot(bf_lo, bf_hi, bf_age, bf_ptr, vm & bf[t], flo[t], fhi[t])
        _push_slot(sf_lo, sf_hi, sf_age, sf_ptr, vm & sf[t], flo[t], fhi[t])

    target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 0, target


def patch_breaker_block(f: Dict[str, Any], profile: int):
    """Breaker Block (75S4vwD4P1U): strict chronology + candle series + SD target."""
    p = _validate_profile(profile)
    return _structure_block_signal(f, p, require_sweep=True)


def patch_mitigation_block(f: Dict[str, Any], profile: int):
    """Mitigation Block (bbWPoajy2MY): failure swing + FVG/NIFTYBEES-SMT gating."""
    p = _validate_profile(profile)
    return _structure_block_signal(f, p, require_sweep=False)


def patch_propulsion_block(f: Dict[str, Any], profile: int):
    """Propulsion Block (9PKJ0U1gl4g): nested OB off validated base OB.

    Fixes single-bar and high-break discrepancies:
    - Base OB requires multi-bar opposing series tapping an important level
      (active FVG or liquidity sweep) and validated by close past opening price.
    - Retest series tracks multi-bar opposite-close candles dipping into an
      active base OB without invalidating it.
    - Triggers on fresh candle CLOSE past the propulsion series opening price
      (not candle high).
    - Entry at opening price (profiles 0/2) or series MT (profile 1).
    - Stop on the other side of the body (profiles 0/2, source preference) or
      series wick extreme (profile 1, safer ITL option).
    - Target at nearest causal opposing BSL/SSL liquidity pool.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    base_max_age = (35, 22, 50)[p]
    fvg_max_age = 35
    k_base_disp = np.float32((0.65, 0.90, 0.40)[p])
    k_prop_disp = np.float32((0.30, 0.50, 0.00)[p])
    max_gap = 3
    max_run = 10
    use_mt = p == 1
    use_wick_stop = p == 1

    T, N = c.shape
    if T < 6:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 0, np.full((T, N), np.nan, dtype=np.float32)

    side, entry, stop = base._empty_signal(T, N)
    body = np.abs(c - o)

    K = 8
    bf_lo = np.full((K, N), np.nan, dtype=np.float32)
    bf_hi = np.full((K, N), np.nan, dtype=np.float32)
    bf_age = np.full((K, N), 9999, dtype=np.int32)
    bf_ptr = np.zeros(N, dtype=np.int32)

    sf_lo = np.full((K, N), np.nan, dtype=np.float32)
    sf_hi = np.full((K, N), np.nan, dtype=np.float32)
    sf_age = np.full((K, N), 9999, dtype=np.int32)
    sf_ptr = np.zeros(N, dtype=np.int32)

    # Validated base OB stacks (extra slot holds mean threshold for profile 1 invalidation).
    ob_b_lo = np.full((K, N), np.nan, dtype=np.float32)
    ob_b_hi = np.full((K, N), np.nan, dtype=np.float32)
    ob_b_mt = np.full((K, N), np.nan, dtype=np.float32)
    ob_b_age = np.full((K, N), 9999, dtype=np.int32)
    ob_b_ptr = np.zeros(N, dtype=np.int32)

    ob_s_lo = np.full((K, N), np.nan, dtype=np.float32)
    ob_s_hi = np.full((K, N), np.nan, dtype=np.float32)
    ob_s_mt = np.full((K, N), np.nan, dtype=np.float32)
    ob_s_age = np.full((K, N), 9999, dtype=np.int32)
    ob_s_ptr = np.zeros(N, dtype=np.int32)

    dn_len = np.zeros(N, dtype=np.int32)
    dn_open = np.full(N, np.nan, dtype=np.float32)
    dn_b_lo = np.full(N, np.nan, dtype=np.float32)
    dn_b_hi = np.full(N, np.nan, dtype=np.float32)
    dn_low = np.full(N, np.nan, dtype=np.float32)
    dn_imp = np.zeros(N, dtype=bool)
    dn_retest_ob = np.zeros(N, dtype=bool)
    dn_age = np.full(N, 9999, dtype=np.int32)

    up_len = np.zeros(N, dtype=np.int32)
    up_open = np.full(N, np.nan, dtype=np.float32)
    up_b_lo = np.full(N, np.nan, dtype=np.float32)
    up_b_hi = np.full(N, np.nan, dtype=np.float32)
    up_high = np.full(N, np.nan, dtype=np.float32)
    up_imp = np.zeros(N, dtype=bool)
    up_retest_ob = np.zeros(N, dtype=bool)
    up_age = np.full(N, 9999, dtype=np.int32)

    for t in range(2, T):
        bf_age += 1
        sf_age += 1
        ob_b_age += 1
        ob_s_age += 1
        dn_age += 1
        up_age += 1

        vm = v[t] & np.isfinite(atr[t])
        is_dn = vm & (c[t] < o[t])
        is_up = vm & (c[t] > o[t])

        sw_b, sw_s = _sweep_masks_at_bar(h[t], l[t], vm, f, t, include_swing=True)
        tap_fvg_b = _zone_tapped(l[t], h[t], bf_lo, bf_hi, bf_age, fvg_max_age)
        tap_fvg_s = _zone_tapped(l[t], h[t], sf_lo, sf_hi, sf_age, fvg_max_age)
        tap_ob_b = _zone_tapped(l[t], h[t], ob_b_lo, ob_b_hi, ob_b_age, base_max_age)
        tap_ob_s = _zone_tapped(l[t], h[t], ob_s_lo, ob_s_hi, ob_s_age, base_max_age)

        # Fresh close past opening price of opposing run.
        cross_b = (dn_len >= 1) & (dn_age <= max_gap) & np.isfinite(dn_open) & (c[t - 1] <= dn_open) & (c[t] > dn_open)
        cross_s = (up_len >= 1) & (up_age <= max_gap) & np.isfinite(up_open) & (c[t - 1] >= up_open) & (c[t] < up_open)

        prop_b = is_up & cross_b & dn_retest_ob & (body[t] >= k_prop_disp * atr[t])
        prop_s = is_dn & cross_s & up_retest_ob & (body[t] >= k_prop_disp * atr[t])
        only_b = prop_b & (~prop_s)
        only_s = prop_s & (~prop_b)

        if np.any(only_b):
            e_px = np.float32(0.5) * (dn_b_lo[only_b] + dn_b_hi[only_b]) if use_mt else dn_open[only_b]
            st_px = np.minimum(dn_low[only_b], l[t, only_b]) if use_wick_stop else dn_b_lo[only_b]
            min_risk = np.float32(0.05) * atr[t, only_b]
            ok_r = (e_px - st_px) >= min_risk
            idx_b = np.flatnonzero(only_b)[ok_r]
            if idx_b.size:
                side[t, idx_b] = 1
                entry[t, idx_b] = e_px[ok_r]
                stop[t, idx_b] = st_px[ok_r]

        if np.any(only_s):
            e_px = np.float32(0.5) * (up_b_lo[only_s] + up_b_hi[only_s]) if use_mt else up_open[only_s]
            st_px = np.maximum(up_high[only_s], h[t, only_s]) if use_wick_stop else up_b_hi[only_s]
            min_risk = np.float32(0.05) * atr[t, only_s]
            ok_r = (st_px - e_px) >= min_risk
            idx_s = np.flatnonzero(only_s)[ok_r]
            if idx_s.size:
                side[t, idx_s] = -1
                entry[t, idx_s] = e_px[ok_r]
                stop[t, idx_s] = st_px[ok_r]

        # Register newly validated base OBs (important level + close past open).
        new_ob_b = is_up & cross_b & (dn_imp | dn_retest_ob) & (body[t] >= k_base_disp * atr[t])
        if np.any(new_ob_b):
            mt_b = np.float32(0.5) * (dn_b_lo + dn_b_hi)
            _push_slot(
                ob_b_lo, ob_b_hi, ob_b_age, ob_b_ptr, new_ob_b,
                np.minimum(dn_low, l[t]), dn_open, ob_b_mt, mt_b,
            )
        new_ob_s = is_dn & cross_s & (up_imp | up_retest_ob) & (body[t] >= k_base_disp * atr[t])
        if np.any(new_ob_s):
            mt_s = np.float32(0.5) * (up_b_lo + up_b_hi)
            _push_slot(
                ob_s_lo, ob_s_hi, ob_s_age, ob_s_ptr, new_ob_s,
                up_open, np.maximum(up_high, h[t]), ob_s_mt, mt_s,
            )

        # Clear any run already closed through.
        clr_dn = vm & (dn_len >= 1) & np.isfinite(dn_open) & (c[t] > dn_open)
        if np.any(clr_dn):
            dn_len[clr_dn] = 0
            dn_imp[clr_dn] = False
            dn_retest_ob[clr_dn] = False
            dn_age[clr_dn] = 9999
        clr_up = vm & (up_len >= 1) & np.isfinite(up_open) & (c[t] < up_open)
        if np.any(clr_up):
            up_len[clr_up] = 0
            up_imp[clr_up] = False
            up_retest_ob[clr_up] = False
            up_age[clr_up] = 9999

        # Update consecutive down-close series.
        start_dn = is_dn & ((dn_age > 1) | (dn_len == 0) | (dn_len >= max_run))
        cont_dn = is_dn & (~start_dn)
        if np.any(start_dn):
            dn_len[start_dn] = 1
            dn_open[start_dn] = o[t, start_dn]
            dn_b_lo[start_dn] = c[t, start_dn]
            dn_b_hi[start_dn] = o[t, start_dn]
            dn_low[start_dn] = l[t, start_dn]
            dn_imp[start_dn] = sw_b[start_dn] | tap_fvg_b[start_dn]
            dn_retest_ob[start_dn] = tap_ob_b[start_dn]
            dn_age[start_dn] = 0
        if np.any(cont_dn):
            dn_len[cont_dn] += 1
            dn_b_lo[cont_dn] = np.minimum(dn_b_lo[cont_dn], c[t, cont_dn])
            dn_b_hi[cont_dn] = np.maximum(dn_b_hi[cont_dn], o[t, cont_dn])
            dn_low[cont_dn] = np.minimum(dn_low[cont_dn], l[t, cont_dn])
            dn_imp[cont_dn] |= sw_b[cont_dn] | tap_fvg_b[cont_dn]
            dn_retest_ob[cont_dn] |= tap_ob_b[cont_dn]
            dn_age[cont_dn] = 0

        # Update consecutive up-close series.
        start_up = is_up & ((up_age > 1) | (up_len == 0) | (up_len >= max_run))
        cont_up = is_up & (~start_up)
        if np.any(start_up):
            up_len[start_up] = 1
            up_open[start_up] = o[t, start_up]
            up_b_lo[start_up] = o[t, start_up]
            up_b_hi[start_up] = c[t, start_up]
            up_high[start_up] = h[t, start_up]
            up_imp[start_up] = sw_s[start_up] | tap_fvg_s[start_up]
            up_retest_ob[start_up] = tap_ob_s[start_up]
            up_age[start_up] = 0
        if np.any(cont_up):
            up_len[cont_up] += 1
            up_b_lo[cont_up] = np.minimum(up_b_lo[cont_up], o[t, cont_up])
            up_b_hi[cont_up] = np.maximum(up_b_hi[cont_up], c[t, cont_up])
            up_high[cont_up] = np.maximum(up_high[cont_up], h[t, cont_up])
            up_imp[cont_up] |= sw_s[cont_up] | tap_fvg_s[cont_up]
            up_retest_ob[cont_up] |= tap_ob_s[cont_up]
            up_age[cont_up] = 0

        # Invalidate violated base OBs (profile 1 invalidates on close beyond MT).
        b_floor = ob_b_mt if use_mt else ob_b_lo
        s_ceil = ob_s_mt if use_mt else ob_s_hi
        inv_ob_b = vm[None, :] & (ob_b_age <= base_max_age) & np.isfinite(b_floor) & (c[t][None, :] < b_floor)
        ob_b_age[inv_ob_b] = 9999
        inv_ob_s = vm[None, :] & (ob_s_age <= base_max_age) & np.isfinite(s_ceil) & (c[t][None, :] > s_ceil)
        ob_s_age[inv_ob_s] = 9999

        # Invalidate violated FVG slots and register fresh ones.
        inv_bf = vm[None, :] & (bf_age <= fvg_max_age) & np.isfinite(bf_lo) & (c[t][None, :] < bf_lo)
        bf_age[inv_bf] = 9999
        inv_sf = vm[None, :] & (sf_age <= fvg_max_age) & np.isfinite(sf_hi) & (c[t][None, :] > sf_hi)
        sf_age[inv_sf] = 9999
        _push_slot(bf_lo, bf_hi, bf_age, bf_ptr, vm & bf[t], flo[t], fhi[t])
        _push_slot(sf_lo, sf_hi, sf_age, sf_ptr, vm & sf[t], flo[t], fhi[t])

    target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 0, target


def patch_fvg_retest(f: Dict[str, Any], profile: int):
    """FVG Retest (ZVUDpCyvxfQ): named levels (CE 0.50 / near edge 0.0) + PD filter.

    - Profiles 0/1 enter at CE (0.50), removing prior 0.62 entry deeper than
      the CE close-invalidation threshold (ZVUDpCyvxfQ 04:16-04:48).
    - Profile 1 additionally requires bullish FVGs in discount and bearish FVGs
      in premium of the active dealing range via ``base.compute_pd_arrays``.
    - Profile 2 enters at the FVG near edge (0.0).
    - Target is ``None`` because ``ZVUDpCyvxfQ`` defines no mechanical target.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    min_gap = np.float32((0.20, 0.35, 0.10)[p])
    mid_body = np.float32((0.80, 1.10, 0.50)[p])
    fill_frac = np.float32((0.50, 0.50, 0.00)[p])

    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 3:
        gap = fhi - flo
        mbody = np.abs(c[1:-1] - o[1:-1])
        ok = (
            v[2:] & np.isfinite(atr[2:]) & np.isfinite(atr[1:-1])
            & (gap[2:] >= min_gap * atr[2:]) & (mbody >= mid_body * atr[1:-1])
        )
        b_e[2:] = fhi[2:] - fill_frac * gap[2:]
        s_e[2:] = flo[2:] + fill_frac * gap[2:]
        b_st[2:] = l[:-2]
        s_st[2:] = h[:-2]
        bull[2:] = ok & bf[2:]
        bear[2:] = ok & sf[2:]
        if p == 1:
            pd = base.compute_pd_arrays(f)
            eq = pd["equilibrium"][2:]
            bull[2:] &= np.isfinite(eq) & (b_e[2:] <= eq)
            bear[2:] &= np.isfinite(eq) & (s_e[2:] >= eq)

    side, entry, stop = base._resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)
    return side, entry, stop, 0, None


def patch_ifvg(f: Dict[str, Any], profile: int):
    """Inversion FVG (uDJI2AbyyCs, ZVUDpCyvxfQ): 8-slot active FVG stack + full close.

    Fixes single-slot overwrite so older un-inverted opposing FVGs can invert
    later (non-back-to-back). Enforces fresh FULL CLOSE beyond far edge of FVG,
    consumes broken slots to avoid duplicate triggers, adds sweep gate on
    profile 1, and emits nearest causal opposing liquidity target.
    """
    p = _validate_profile(profile)
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    max_age = (40, 30, 60)[p]
    min_gap = np.float32((0.15, 0.25, 0.08)[p])
    inv_buf = np.float32((0.0, 0.05, 0.0)[p])
    use_near_edge = p == 2
    require_sweep = p == 1
    sweep_lb = 10

    T, N = c.shape
    if T < 4:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 0, np.full((T, N), np.nan, dtype=np.float32)

    side, entry, stop = base._empty_signal(T, N)

    K = 8
    sb_lo = np.full((K, N), np.nan, dtype=np.float32)
    sb_hi = np.full((K, N), np.nan, dtype=np.float32)
    sb_age = np.full((K, N), 9999, dtype=np.int32)
    sb_ptr = np.zeros(N, dtype=np.int32)

    bb_lo = np.full((K, N), np.nan, dtype=np.float32)
    bb_hi = np.full((K, N), np.nan, dtype=np.float32)
    bb_age = np.full((K, N), 9999, dtype=np.int32)
    bb_ptr = np.zeros(N, dtype=np.int32)

    # Recent sweep trackers for profile 1 (uDJI2AbyyCs 03:50-04:05, 05:45).
    sw_b_age = np.full(N, 9999, dtype=np.int32)
    sw_b_lo = np.full(N, np.nan, dtype=np.float32)
    sw_s_age = np.full(N, 9999, dtype=np.int32)
    sw_s_hi = np.full(N, np.nan, dtype=np.float32)

    for t in range(2, T):
        sb_age += 1
        bb_age += 1
        sw_b_age += 1
        sw_s_age += 1

        vm = v[t] & np.isfinite(atr[t])
        sw_b, sw_s = _sweep_masks_at_bar(h[t], l[t], vm, f, t, include_swing=True)
        if np.any(sw_b):
            sw_b_lo[sw_b] = np.where(sw_b_age[sw_b] <= sweep_lb, np.minimum(sw_b_lo[sw_b], l[t, sw_b]), l[t, sw_b])
            sw_b_age[sw_b] = 0
        if np.any(sw_s):
            sw_s_hi[sw_s] = np.where(sw_s_age[sw_s] <= sweep_lb, np.maximum(sw_s_hi[sw_s], h[t, sw_s]), h[t, sw_s])
            sw_s_age[sw_s] = 0

        # Check all K active opposing FVGs; pick most recent (smallest age) broken slot.
        buf_t = inv_buf * atr[t]
        sb_active = (sb_age >= 1) & (sb_age <= max_age) & np.isfinite(sb_hi) & np.isfinite(sb_lo)
        sb_brk = sb_active & vm[None, :] & (c[t][None, :] > (sb_hi + buf_t[None, :]))
        has_inv_b = np.any(sb_brk, axis=0)

        bb_active = (bb_age >= 1) & (bb_age <= max_age) & np.isfinite(bb_hi) & np.isfinite(bb_lo)
        bb_brk = bb_active & vm[None, :] & (c[t][None, :] < (bb_lo - buf_t[None, :]))
        has_inv_s = np.any(bb_brk, axis=0)

        if require_sweep:
            has_inv_b &= sw_b_age <= sweep_lb
            has_inv_s &= sw_s_age <= sweep_lb

        only_b = has_inv_b & (~has_inv_s)
        only_s = has_inv_s & (~has_inv_b)

        if np.any(only_b):
            idx = np.flatnonzero(only_b)
            # Pick most recent (smallest age) broken opposing FVG slot.
            ages_b = np.where(sb_brk[:, idx], sb_age[:, idx], 10**6)
            slot = np.argmin(ages_b, axis=0)
            s_lo = sb_lo[slot, idx]
            s_hi = sb_hi[slot, idx]
            side[t, idx] = 1
            entry[t, idx] = s_hi if use_near_edge else np.float32(0.5) * (s_lo + s_hi)
            stop[t, idx] = np.minimum(s_lo, sw_b_lo[idx]) if require_sweep else s_lo

        if np.any(only_s):
            idx = np.flatnonzero(only_s)
            # Pick most recent (smallest age) broken opposing FVG slot.
            ages_s = np.where(bb_brk[:, idx], bb_age[:, idx], 10**6)
            slot = np.argmin(ages_s, axis=0)
            b_lo = bb_lo[slot, idx]
            b_hi = bb_hi[slot, idx]
            side[t, idx] = -1
            entry[t, idx] = b_lo if use_near_edge else np.float32(0.5) * (b_lo + b_hi)
            stop[t, idx] = np.maximum(b_hi, sw_s_hi[idx]) if require_sweep else b_hi

        # Consume ALL inverted slots on bar t to avoid duplicate triggers.
        sb_age[sb_brk] = 9999
        bb_age[bb_brk] = 9999

        # Register fresh sufficiently large FVGs after checking inversions.
        ok_gap = vm & ((fhi[t] - flo[t]) >= min_gap * atr[t])
        _push_slot(bb_lo, bb_hi, bb_age, bb_ptr, ok_gap & bf[t], flo[t], fhi[t])
        _push_slot(sb_lo, sb_hi, sb_age, sb_ptr, ok_gap & sf[t], flo[t], fhi[t])

    target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 0, target


def patch_mss(f: Dict[str, Any], profile: int):
    """Market Structure Shift (_94CPMjWi9E, E89d1HArbgM): HTF level + retracement limit.

    - Enforces prior important-level engagement within ``eng_lb`` bars
      (``prev_sess_h/l``, ``prev_week_h/l``, confirmed swing raid, or active FVG
      tap; profile 1 strictly requires a liquidity sweep).
    - Requires fresh displacement close past opposing confirmed 2L2R swing with
      body threshold (and FVG creation on displacement leg for profiles 0/1).
    - Uses retracement limit entry (``policy=0``) into the displacement-leg FVG
      CE if present, else broken swing level, matching ``_94CPMjWi9E``
      (04:30-07:20) and ``E89d1HArbgM`` (07:39-08:30).
    - Target at nearest causal opposing BSL/SSL liquidity pool.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl, tr = f["last_sw_h"], f["last_sw_l"], f["ms_trend"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    k_disp = np.float32((0.85, 1.15, 0.55)[p])
    buf = np.float32((0.0, 0.10, 0.0)[p])
    eng_lb = (12, 8, 16)[p]
    fvg_max_age = 35
    strict_sweep = p == 1
    require_fvg_only = p == 1

    T, N = c.shape
    if T < 6:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 0, np.full((T, N), np.nan, dtype=np.float32)

    r5_hi, r5_lo = base._rolling_prev_max_min_count(h, l, v, 5, min_valid=2)
    body = np.abs(c - o)

    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)

    K = 8
    bf_lo = np.full((K, N), np.nan, dtype=np.float32)
    bf_hi = np.full((K, N), np.nan, dtype=np.float32)
    bf_age = np.full((K, N), 9999, dtype=np.int32)
    bf_ptr = np.zeros(N, dtype=np.int32)

    sf_lo = np.full((K, N), np.nan, dtype=np.float32)
    sf_hi = np.full((K, N), np.nan, dtype=np.float32)
    sf_age = np.full((K, N), 9999, dtype=np.int32)
    sf_ptr = np.zeros(N, dtype=np.int32)

    eng_b_age = np.full(N, 9999, dtype=np.int32)
    eng_b_lo = np.full(N, np.nan, dtype=np.float32)
    eng_s_age = np.full(N, 9999, dtype=np.int32)
    eng_s_hi = np.full(N, np.nan, dtype=np.float32)

    for t in range(2, T):
        bf_age += 1
        sf_age += 1
        eng_b_age += 1
        eng_s_age += 1

        vm = v[t] & np.isfinite(atr[t])
        sw_b, sw_s = _sweep_masks_at_bar(h[t], l[t], vm, f, t, include_swing=True)
        if strict_sweep:
            eb_t, es_t = sw_b, sw_s
        else:
            eb_t = sw_b | _zone_tapped(l[t], h[t], bf_lo, bf_hi, bf_age, fvg_max_age)
            es_t = sw_s | _zone_tapped(l[t], h[t], sf_lo, sf_hi, sf_age, fvg_max_age)

        if np.any(eb_t):
            eng_b_lo[eb_t] = np.where(eng_b_age[eb_t] <= eng_lb, np.minimum(eng_b_lo[eb_t], l[t, eb_t]), l[t, eb_t])
            eng_b_age[eb_t] = 0
        if np.any(es_t):
            eng_s_hi[es_t] = np.where(eng_s_age[es_t] <= eng_lb, np.maximum(eng_s_hi[es_t], h[t, es_t]), h[t, es_t])
            eng_s_age[es_t] = 0

        ok_lvl = vm & np.isfinite(lsh[t]) & np.isfinite(lsl[t])
        # Displacement confirmation (_94CPMjWi9E 00:31-00:46).
        fvg_b = bf[t] | bf[t - 1]
        fvg_s = sf[t] | sf[t - 1]
        disp_b = (body[t] >= k_disp * atr[t]) & (fvg_b if require_fvg_only else (fvg_b | (body[t] >= np.float32(1.15) * atr[t]) | (p == 2)))
        disp_s = (body[t] >= k_disp * atr[t]) & (fvg_s if require_fvg_only else (fvg_s | (body[t] >= np.float32(1.15) * atr[t]) | (p == 2)))

        tb = (
            ok_lvl & (tr[t - 1] == -1) & (eng_b_age <= eng_lb)
            & (c[t - 1] <= lsh[t]) & (c[t] > lsh[t] + buf * atr[t])
            & (c[t] > o[t]) & disp_b
        )
        ts = (
            ok_lvl & (tr[t - 1] == 1) & (eng_s_age <= eng_lb)
            & (c[t - 1] >= lsl[t]) & (c[t] < lsl[t] - buf * atr[t])
            & (c[t] < o[t]) & disp_s
        )

        if np.any(tb):
            ce0 = np.float32(0.5) * (flo[t] + fhi[t])
            ce1 = np.float32(0.5) * (flo[t - 1] + fhi[t - 1])
            ep = np.where(bf[t] & np.isfinite(ce0) & (ce0 <= c[t]), ce0,
                 np.where(bf[t - 1] & np.isfinite(ce1) & (ce1 <= c[t]), ce1, lsh[t]))
            st_base = np.where(np.isfinite(r5_lo[t]), np.minimum(l[t], r5_lo[t]), l[t])
            st = np.where(np.isfinite(eng_b_lo), np.minimum(st_base, eng_b_lo), st_base)
            bull[t, tb] = True
            b_e[t, tb] = ep[tb]
            b_st[t, tb] = st[tb]

        if np.any(ts):
            ce0 = np.float32(0.5) * (flo[t] + fhi[t])
            ce1 = np.float32(0.5) * (flo[t - 1] + fhi[t - 1])
            ep = np.where(sf[t] & np.isfinite(ce0) & (ce0 >= c[t]), ce0,
                 np.where(sf[t - 1] & np.isfinite(ce1) & (ce1 >= c[t]), ce1, lsl[t]))
            st_base = np.where(np.isfinite(r5_hi[t]), np.maximum(h[t], r5_hi[t]), h[t])
            st = np.where(np.isfinite(eng_s_hi), np.maximum(st_base, eng_s_hi), st_base)
            bear[t, ts] = True
            s_e[t, ts] = ep[ts]
            s_st[t, ts] = st[ts]

        inv_bf = vm[None, :] & (bf_age <= fvg_max_age) & np.isfinite(bf_lo) & (c[t][None, :] < bf_lo)
        bf_age[inv_bf] = 9999
        inv_sf = vm[None, :] & (sf_age <= fvg_max_age) & np.isfinite(sf_hi) & (c[t][None, :] > sf_hi)
        sf_age[inv_sf] = 9999
        _push_slot(bf_lo, bf_hi, bf_age, bf_ptr, vm & bf[t], flo[t], fhi[t])
        _push_slot(sf_lo, sf_hi, sf_age, sf_ptr, vm & sf[t], flo[t], fhi[t])

    side, entry, stop = base._resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)
    target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 0, target


def patch_cisd(f: Dict[str, Any], profile: int):
    """Change In State of Delivery (E89d1HArbgM): single/multi-bar run + important level.

    - Profile 0 allows single-or-multi-bar opposing runs (``min_run=1``,
      matching ``E89d1HArbgM`` 01:15).
    - Expands important-level gate beyond rolling N-bar extremes to include
      active FVG taps and strict sweeps of confirmed swings, prior-session, or
      prior-week extremes (profile 1 strictly requires swing/session/week sweep).
    - Enforces fresh close cross past the first bar opening price of the
      opposing run and clears already-crossed runs to avoid late duplicate hits.
    - Preserves ``policy=3`` (next-open) for clean experimental separation
      against limit-retest ``order_block`` and post-MSS retracement ``mss``.
    - Emits nearest causal opposing BSL/SSL liquidity target.
    """
    p = _validate_profile(profile)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]

    min_run = (1, 2, 1)[p]
    ext_win = (10, 20, 6)[p]
    k_body = np.float32((0.45, 0.75, 0.25)[p])
    fvg_max_age = 35
    strict_sweep = p == 1

    T, N = c.shape
    if T < 6:
        s0, e0, st0 = base._empty_signal(T, N)
        return s0, e0, st0, 3, np.full((T, N), np.nan, dtype=np.float32)

    side, entry, stop = base._empty_signal(T, N)
    r_hi, r_lo = base._rolling_prev_max_min_count(h, l, v, ext_win, min_valid=max(2, ext_win // 2))
    body = np.abs(c - o)

    K = 8
    bf_lo = np.full((K, N), np.nan, dtype=np.float32)
    bf_hi = np.full((K, N), np.nan, dtype=np.float32)
    bf_age = np.full((K, N), 9999, dtype=np.int32)
    bf_ptr = np.zeros(N, dtype=np.int32)

    sf_lo = np.full((K, N), np.nan, dtype=np.float32)
    sf_hi = np.full((K, N), np.nan, dtype=np.float32)
    sf_age = np.full((K, N), 9999, dtype=np.int32)
    sf_ptr = np.zeros(N, dtype=np.int32)

    dn_len = np.zeros(N, dtype=np.int32)
    dn_open = np.full(N, np.nan, dtype=np.float32)
    dn_low = np.full(N, np.nan, dtype=np.float32)
    dn_imp = np.zeros(N, dtype=bool)
    dn_age = np.full(N, 9999, dtype=np.int32)

    up_len = np.zeros(N, dtype=np.int32)
    up_open = np.full(N, np.nan, dtype=np.float32)
    up_high = np.full(N, np.nan, dtype=np.float32)
    up_imp = np.zeros(N, dtype=bool)
    up_age = np.full(N, 9999, dtype=np.int32)

    for t in range(2, T):
        bf_age += 1
        sf_age += 1
        dn_age += 1
        up_age += 1

        vm = v[t] & np.isfinite(atr[t])
        is_dn = vm & (c[t] < o[t])
        is_up = vm & (c[t] > o[t])

        sw_b, sw_s = _sweep_masks_at_bar(h[t], l[t], vm, f, t, include_swing=True)
        if strict_sweep:
            imp_b, imp_s = sw_b, sw_s
        else:
            r_sw_b = vm & np.isfinite(r_lo[t]) & (l[t] < r_lo[t])
            r_sw_s = vm & np.isfinite(r_hi[t]) & (h[t] > r_hi[t])
            imp_b = sw_b | r_sw_b | _zone_tapped(l[t], h[t], bf_lo, bf_hi, bf_age, fvg_max_age)
            imp_s = sw_s | r_sw_s | _zone_tapped(l[t], h[t], sf_lo, sf_hi, sf_age, fvg_max_age)

        b_hit = (
            is_up & (dn_len >= min_run) & dn_imp & (dn_age <= 3)
            & np.isfinite(dn_open) & (c[t - 1] <= dn_open) & (c[t] > dn_open)
            & (body[t] >= k_body * atr[t])
        )
        s_hit = (
            is_dn & (up_len >= min_run) & up_imp & (up_age <= 3)
            & np.isfinite(up_open) & (c[t - 1] >= up_open) & (c[t] < up_open)
            & (body[t] >= k_body * atr[t])
        )
        only_b = b_hit & (~s_hit)
        only_s = s_hit & (~b_hit)

        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = np.minimum(dn_low[only_b], l[t, only_b])
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = np.maximum(up_high[only_s], h[t, only_s])

        # Clear any run already crossed to prevent stale/duplicate triggers.
        clr_dn = vm & (dn_len >= 1) & np.isfinite(dn_open) & (c[t] > dn_open)
        if np.any(clr_dn):
            dn_len[clr_dn] = 0
            dn_imp[clr_dn] = False
            dn_age[clr_dn] = 9999
        clr_up = vm & (up_len >= 1) & np.isfinite(up_open) & (c[t] < up_open)
        if np.any(clr_up):
            up_len[clr_up] = 0
            up_imp[clr_up] = False
            up_age[clr_up] = 9999

        # Update consecutive down-run state.
        start_dn = is_dn & ((dn_age > 1) | (dn_len == 0))
        cont_dn = is_dn & (~start_dn)
        if np.any(start_dn):
            dn_len[start_dn] = 1
            dn_open[start_dn] = o[t, start_dn]
            dn_low[start_dn] = l[t, start_dn]
            dn_imp[start_dn] = imp_b[start_dn]
            dn_age[start_dn] = 0
        if np.any(cont_dn):
            dn_len[cont_dn] += 1
            dn_low[cont_dn] = np.minimum(dn_low[cont_dn], l[t, cont_dn])
            dn_imp[cont_dn] |= imp_b[cont_dn]
            dn_age[cont_dn] = 0

        # Update consecutive up-run state.
        start_up = is_up & ((up_age > 1) | (up_len == 0))
        cont_up = is_up & (~start_up)
        if np.any(start_up):
            up_len[start_up] = 1
            up_open[start_up] = o[t, start_up]
            up_high[start_up] = h[t, start_up]
            up_imp[start_up] = imp_s[start_up]
            up_age[start_up] = 0
        if np.any(cont_up):
            up_len[cont_up] += 1
            up_high[cont_up] = np.maximum(up_high[cont_up], h[t, cont_up])
            up_imp[cont_up] |= imp_s[cont_up]
            up_age[cont_up] = 0

        inv_bf = vm[None, :] & (bf_age <= fvg_max_age) & np.isfinite(bf_lo) & (c[t][None, :] < bf_lo)
        bf_age[inv_bf] = 9999
        inv_sf = vm[None, :] & (sf_age <= fvg_max_age) & np.isfinite(sf_hi) & (c[t][None, :] > sf_hi)
        sf_age[inv_sf] = 9999
        _push_slot(bf_lo, bf_hi, bf_age, bf_ptr, vm & bf[t], flo[t], fhi[t])
        _push_slot(sf_lo, sf_hi, sf_age, sf_ptr, vm & sf[t], flo[t], fhi[t])

    target = _nearest_liquidity_target(entry, side, f)
    return side, entry, stop, 3, target


PATCHES: Dict[str, Any] = {
    "order_block": patch_order_block,
    "breaker_block": patch_breaker_block,
    "mitigation_block": patch_mitigation_block,
    "propulsion_block": patch_propulsion_block,
    "fvg_retest": patch_fvg_retest,
    "ifvg": patch_ifvg,
    "mss": patch_mss,
    "cisd": patch_cisd,
}
