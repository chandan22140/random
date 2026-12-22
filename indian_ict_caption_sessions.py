"""Causal caption-audited revisions for NSE session, AMD, and weekly-profile setups.

Evidence and transcript dispositions live in ``experiments/ict_caption_sessions.json``.
All rules are strictly causal (bars ``<= t`` only), reuse shared helpers from
``indian_ict_wide_signals``, and keep NSE IST session windows explicitly framed
as coarse research substitutes rather than canonical US/FX killzone alignments.

Contract per patch function:
    fn(features, profile=0) -> (side, entry, stop_anchor, policy, target)
where ``side`` (int8), ``entry`` (float32), ``stop_anchor`` (float32), and
``target`` (float32 or None) are aligned 2D arrays of shape ``[T, N]``, and
``policy`` is a scalar int matching ``indian_joint_engine`` (0=limit, 3=next-open).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

import indian_ict_wide_signals as base


STYLES: Dict[str, Tuple[str, ...]] = {
    "amd_session": ("intraday",),
    "amd_swing": ("intraday", "delivery", "weekly"),
    "judas_swing_nse": ("intraday",),
    "silver_bullet_nse": ("intraday",),
    "nse_early_reversal": ("intraday",),
    "nse_late_reversal": ("intraday",),
    "weekly_range_profile": ("intraday", "delivery"),
}

TIMEFRAMES: Dict[str, Tuple[str, ...]] = {}


def _empty_with_target(T: int, N: int, policy: int):
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)
    return side, entry, stop, int(policy), target


def _clean_target(
    side: np.ndarray,
    entry: np.ndarray,
    raw_target: np.ndarray,
) -> np.ndarray:
    """Keep only finite absolute targets strictly ahead of entry; else NaN."""
    s = np.asarray(side, dtype=np.int8)
    e = np.asarray(entry, dtype=np.float32)
    tgt = np.asarray(raw_target, dtype=np.float32)
    eps = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e), e, np.float32(1.0)), np.float32(1.0))
    ok_num = np.isfinite(e) & np.isfinite(tgt) & (tgt > 0.0)
    ok_l = (s == 1) & ok_num & (tgt > e + eps)
    ok_s = (s == -1) & ok_num & (tgt + eps < e)
    return np.where(ok_l | ok_s, tgt, np.nan).astype(np.float32)


def _compute_prior_cisd_opens(
    o: np.ndarray,
    c: np.ndarray,
    valid: np.ndarray,
    reset_group: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal opposing-run CISD reference levels from bars ``<= t - 1``.

    Returns ``(bull_cisd_open, bear_cisd_open)`` where:
    - ``bull_cisd_open[t]`` is the opening price of the first candle of the most
      recent consecutive down-close (``c < o``) run ending at or before ``t - 1``.
    - ``bear_cisd_open[t]`` is the opening price of the first candle of the most
      recent consecutive up-close (``c > o``) run ending at or before ``t - 1``.
    """
    T, N = c.shape
    bull_lvl = np.full((T, N), np.nan, dtype=np.float32)
    bear_lvl = np.full((T, N), np.nan, dtype=np.float32)

    in_dn = np.zeros(N, dtype=bool)
    in_up = np.zeros(N, dtype=bool)
    dn_open = np.full(N, np.nan, dtype=np.float32)
    up_open = np.full(N, np.nan, dtype=np.float32)
    last_dn_open = np.full(N, np.nan, dtype=np.float32)
    last_up_open = np.full(N, np.nan, dtype=np.float32)

    for t in range(T):
        if reset_group[t]:
            in_dn.fill(False)
            in_up.fill(False)
            dn_open.fill(np.nan)
            up_open.fill(np.nan)
            last_dn_open.fill(np.nan)
            last_up_open.fill(np.nan)

        # Expose state from bars <= t - 1 before incorporating bar t.
        bull_lvl[t] = last_dn_open
        bear_lvl[t] = last_up_open

        vm = valid[t]
        bad = ~vm
        if np.any(bad):
            in_dn[bad] = False
            in_up[bad] = False

        if not np.any(vm):
            continue

        is_dn = vm & (c[t] < o[t])
        is_up = vm & (c[t] > o[t])
        is_flat = vm & (~is_dn) & (~is_up)

        start_dn = is_dn & (~in_dn)
        if np.any(start_dn):
            dn_open[start_dn] = o[t, start_dn]
        if np.any(is_dn):
            last_dn_open[is_dn] = dn_open[is_dn]
        in_dn[is_dn] = True
        in_dn[is_up | is_flat] = False

        start_up = is_up & (~in_up)
        if np.any(start_up):
            up_open[start_up] = o[t, start_up]
        if np.any(is_up):
            last_up_open[is_up] = up_open[is_up]
        in_up[is_up] = True
        in_up[is_dn | is_flat] = False

    return bull_lvl, bear_lvl


def _session_reset_mask(session_id: np.ndarray) -> np.ndarray:
    T = session_id.shape[0]
    reset = np.zeros(T, dtype=bool)
    if T > 0:
        reset[0] = True
    if T > 1:
        reset[1:] = session_id[1:] != session_id[:-1]
    return reset


def _patch_amd_session(f: Dict[str, Any], profile: int = 0):
    """Intraday NSE PO3/AMD proxy with CISD + displacement + -2.0 SD target."""
    policy = 3
    T, N = f["shape"]
    if not f["is_intraday"]:
        return _empty_with_target(T, N, policy)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_with_target(T, N, policy)

    # Explicit coarse NSE IST session proxies (NOT canonical Asia/London/NY EST).
    acc_end = (615, 645, 600)[profile]       # 10:15, 10:45, 10:00 IST
    cutoff = (840, 810, 870)[profile]        # 14:00, 13:30, 14:30 IST
    max_rng = np.float32((2.60, 2.00, 3.40)[profile])
    k_disp = np.float32((0.50, 0.80, 0.30)[profile])
    use_opp_edge = profile == 1

    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, _session_reset_mask(sid))
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    cur_s = -1
    acc_hi = np.full(N, np.nan, dtype=np.float32)
    acc_lo = np.full(N, np.nan, dtype=np.float32)
    acc_ok = np.zeros(N, dtype=bool)
    swept_lo = np.zeros(N, dtype=bool)
    swept_hi = np.zeros(N, dtype=bool)
    man_lo = np.full(N, np.nan, dtype=np.float32)
    man_hi = np.full(N, np.nan, dtype=np.float32)
    pre_sweep_hi = np.full(N, np.nan, dtype=np.float32)
    pre_sweep_lo = np.full(N, np.nan, dtype=np.float32)
    run_hi = np.full(N, np.nan, dtype=np.float32)
    run_lo = np.full(N, np.nan, dtype=np.float32)
    fired = np.zeros(N, dtype=bool)

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            acc_hi.fill(np.nan)
            acc_lo.fill(np.nan)
            acc_ok.fill(False)
            swept_lo.fill(False)
            swept_hi.fill(False)
            man_lo.fill(np.nan)
            man_hi.fill(np.nan)
            pre_sweep_hi.fill(np.nan)
            pre_sweep_lo.fill(np.nan)
            run_hi.fill(np.nan)
            run_lo.fill(np.nan)
            fired.fill(False)

        vm = v[t]
        if not np.any(vm):
            continue

        if m <= acc_end:
            first = vm & (~acc_ok)
            if np.any(first):
                acc_hi[first] = h[t, first]
                acc_lo[first] = l[t, first]
                run_hi[first] = h[t, first]
                run_lo[first] = l[t, first]
                acc_ok[first] = True
            upd = vm & (~first)
            if np.any(upd):
                acc_hi[upd] = np.maximum(acc_hi[upd], h[t, upd])
                acc_lo[upd] = np.minimum(acc_lo[upd], l[t, upd])
                run_hi[upd] = acc_hi[upd]
                run_lo[upd] = acc_lo[upd]
            continue

        if m > cutoff:
            continue

        box_rng = acc_hi - acc_lo
        tight = (
            acc_ok
            & vm
            & np.isfinite(atr[t])
            & (box_rng > 0.0)
            & (box_rng <= max_rng * atr[t])
            & (~fired)
        )
        if not np.any(tight):
            continue

        # Capture pre-sweep peak/trough before recording a new sweep extreme.
        new_sl = tight & (l[t] < acc_lo)
        if np.any(new_sl):
            first_sl = new_sl & (~swept_lo)
            if np.any(first_sl):
                pre_sweep_hi[first_sl] = run_hi[first_sl]
            man_lo[new_sl] = np.where(
                swept_lo[new_sl], np.minimum(man_lo[new_sl], l[t, new_sl]), l[t, new_sl]
            )
            swept_lo[new_sl] = True

        new_sh = tight & (h[t] > acc_hi)
        if np.any(new_sh):
            first_sh = new_sh & (~swept_hi)
            if np.any(first_sh):
                pre_sweep_lo[first_sh] = run_lo[first_sh]
            man_hi[new_sh] = np.where(
                swept_hi[new_sh], np.maximum(man_hi[new_sh], h[t, new_sh]), h[t, new_sh]
            )
            swept_hi[new_sh] = True

        # Advance running pre-sweep extremes for bars that have not swept yet.
        upd_rh = tight & (~swept_lo)
        if np.any(upd_rh):
            run_hi[upd_rh] = np.maximum(run_hi[upd_rh], h[t, upd_rh])
        upd_rl = tight & (~swept_hi)
        if np.any(upd_rl):
            run_lo[upd_rl] = np.minimum(run_lo[upd_rl], l[t, upd_rl])

        mid = np.float32(0.5) * (acc_hi + acc_lo)
        b_reclaim = acc_hi if use_opp_edge else mid
        s_reclaim = acc_lo if use_opp_edge else mid
        body = np.abs(c[t] - o[t])
        disp = body >= k_disp * atr[t]

        bull_cisd = np.isfinite(bull_cisd_lvl[t]) & (c[t] > bull_cisd_lvl[t])
        bear_cisd = np.isfinite(bear_cisd_lvl[t]) & (c[t] < bear_cisd_lvl[t])

        # Suppress double-swept sessions (6zTz7WMdMWg: sweeping both sides removes bias).
        bull = tight & swept_lo & (~swept_hi) & (c[t] > b_reclaim) & (c[t] > o[t]) & disp & bull_cisd
        bear = tight & swept_hi & (~swept_lo) & (c[t] < s_reclaim) & (c[t] < o[t]) & disp & bear_cisd

        if np.any(bull):
            leg_lo = man_lo[bull]
            leg_hi = np.maximum(acc_hi[bull], pre_sweep_hi[bull])
            sd_tgt = base.sd_projection_levels(leg_lo, leg_hi, np.ones(leg_lo.shape, dtype=np.int8))["-2.0"]
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = man_lo[bull]
            target[t, bull] = sd_tgt
            fired[bull] = True
        if np.any(bear):
            leg_lo = np.minimum(acc_lo[bear], pre_sweep_lo[bear])
            leg_hi = man_hi[bear]
            sd_tgt = base.sd_projection_levels(leg_lo, leg_hi, -np.ones(leg_hi.shape, dtype=np.int8))["-2.0"]
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = man_hi[bear]
            target[t, bear] = sd_tgt
            fired[bear] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


def _patch_amd_swing(f: Dict[str, Any], profile: int = 0):
    """Multi-bar swing PO3/AMD proxy with same-bar sweep, CISD, and -2.0 SD target."""
    policy = 3
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    box_w = (10, 15, 7)[profile]
    man_w = (5, 4, 7)[profile]
    max_rng = np.float32((3.00, 2.30, 3.80)[profile])
    k_disp = np.float32((0.60, 0.90, 0.40)[profile])
    use_opp = profile == 1
    T, N = c.shape
    if T <= box_w + man_w + 2:
        return _empty_with_target(T, N, policy)

    # Consolidation box strictly prior to manipulation leg: [t - man_w - box_w, t - man_w - 1].
    box_hi_raw, box_lo_raw = base._rolling_prev_max_min_count(
        h, l, v, box_w, min_valid=max(3, box_w // 2)
    )
    box_hi = np.full((T, N), np.nan, dtype=np.float32)
    box_lo = np.full((T, N), np.nan, dtype=np.float32)
    box_hi[man_w:] = box_hi_raw[:-man_w]
    box_lo[man_w:] = box_lo_raw[:-man_w]

    # Manipulation window includes bar t to capture same-bar sweep-and-reclaim.
    rec_hi, rec_lo = base._rolling_prev_max_min_count(
        h, l, v, man_w, min_valid=max(2, man_w // 2)
    )
    man_hi = np.where(v & np.isfinite(rec_hi), np.maximum(rec_hi, h), np.nan).astype(np.float32)
    man_lo = np.where(v & np.isfinite(rec_lo), np.minimum(rec_lo, l), np.nan).astype(np.float32)

    reset_none = np.zeros(T, dtype=bool)
    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, reset_none)

    rng = box_hi - box_lo
    mid = np.float32(0.5) * (box_hi + box_lo)
    body, _, is_bull, is_bear = base._body_metrics(o, h, l, c)
    ok = (
        v
        & np.isfinite(atr)
        & np.isfinite(box_hi)
        & np.isfinite(man_hi)
        & np.isfinite(man_lo)
        & (rng > 0.0)
        & (rng <= max_rng * atr)
    )
    b_reclaim = box_hi if use_opp else mid
    s_reclaim = box_lo if use_opp else mid
    sw_l = man_lo < box_lo
    sw_h = man_hi > box_hi
    disp = body >= k_disp * atr

    raw_b = (
        ok
        & sw_l
        & (~sw_h)
        & (c > b_reclaim)
        & is_bull
        & disp
        & np.isfinite(bull_cisd_lvl)
        & (c > bull_cisd_lvl)
    )
    raw_s = (
        ok
        & sw_h
        & (~sw_l)
        & (c < s_reclaim)
        & is_bear
        & disp
        & np.isfinite(bear_cisd_lvl)
        & (c < bear_cisd_lvl)
    )

    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    bull[1:] = raw_b[1:] & (~raw_b[:-1])
    bear[1:] = raw_s[1:] & (~raw_s[:-1])

    side, entry, stop = base._resolve_conflict(bull, bear, c, c, man_lo, man_hi)
    sd_bull = base.sd_projection_levels(man_lo, box_hi, np.ones((T, N), dtype=np.int8))["-2.0"]
    sd_bear = base.sd_projection_levels(box_lo, man_hi, -np.ones((T, N), dtype=np.int8))["-2.0"]
    raw_tgt = np.where(side == 1, sd_bull, np.where(side == -1, sd_bear, np.nan)).astype(np.float32)
    target = _clean_target(side, entry, raw_tgt)
    return side, entry, stop, policy, target


def _patch_judas_swing_nse(f: Dict[str, Any], profile: int = 0):
    """NSE 09:15 IST opening false-drive reversal with CISD/MSS and PDH/PDL target."""
    policy = 3
    T, N = f["shape"]
    if not f["is_intraday"]:
        return _empty_with_target(T, N, policy)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    sess_o, sess_h, sess_l = f["sess_o"], f["sess_h"], f["sess_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    if np.all(mod < 0):
        return _empty_with_target(T, N, policy)

    # Explicit NSE opening proxy (NOT canonical 00:00-05:00 EST Judas Swing).
    drive_end = (600, 585, 615)[profile]    # 10:00, 09:45, 10:15 IST
    rev_end = (630, 615, 660)[profile]      # 10:30, 10:15, 11:00 IST
    drive_atr = np.float32((0.40, 0.70, 0.25)[profile])
    disp_atr = np.float32((0.35, 0.60, 0.20)[profile])
    req_pd = profile == 1
    req_mss = profile == 1

    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, _session_reset_mask(sid))
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    cur_s = -1
    fired = np.zeros(N, dtype=bool)
    first_drive = np.zeros(N, dtype=np.int8)

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            fired.fill(False)
            first_drive.fill(0)
        if m > rev_end:
            continue
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(sess_o[t]) & (~fired)
        if not np.any(vm):
            continue
        if m <= drive_end:
            need_fd = vm & (first_drive == 0)
            dn_d = need_fd & ((sess_o[t] - sess_l[t]) >= drive_atr * atr[t])
            up_d = need_fd & ((sess_h[t] - sess_o[t]) >= drive_atr * atr[t])
            if req_pd:
                dn_d &= np.isfinite(pdl[t]) & (sess_l[t] < pdl[t])
                up_d &= np.isfinite(pdh[t]) & (sess_h[t] > pdh[t])
            first_drive[dn_d & (~up_d)] = -1
            first_drive[up_d & (~dn_d)] = 1

        if m < 560:
            continue

        body = np.abs(c[t] - o[t])
        disp = body >= disp_atr * atr[t]
        b_conf = np.isfinite(bull_cisd_lvl[t]) & (c[t] > bull_cisd_lvl[t])
        s_conf = np.isfinite(bear_cisd_lvl[t]) & (c[t] < bear_cisd_lvl[t])
        if req_mss:
            b_conf &= np.isfinite(lsh[t]) & (c[t] > lsh[t])
            s_conf &= np.isfinite(lsl[t]) & (c[t] < lsl[t])

        bull = vm & (first_drive == -1) & (c[t] > sess_o[t]) & (c[t] > o[t]) & disp & b_conf
        bear = vm & (first_drive == 1) & (c[t] < sess_o[t]) & (c[t] < o[t]) & disp & s_conf

        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = sess_l[t, bull]
            target[t, bull] = pdh[t, bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = sess_h[t, bear]
            target[t, bear] = pdl[t, bear]
            fired[bear] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


def _silver_bullet_windows(profile):
    if profile == 0:
        return ((555, 600, 600, 660), (750, 810, 810, 870))
    if profile == 1:
        return ((555, 600, 600, 660),)
    return ((555, 600, 600, 675), (750, 810, 810, 885))


def silver_bullet_cutoffs(minutes, profile):
    cutoff = np.zeros(len(minutes), dtype=np.int64)
    for _, _, start, end in _silver_bullet_windows(profile):
        cutoff[(minutes >= start) & (minutes < end)] = end
    return cutoff


def _patch_silver_bullet_nse(f: Dict[str, Any], profile: int = 0):
    """Coarse NSE substitute for o0v4KQxZbpU AM Silver Bullet prior-hour sweep + FVG."""
    policy = 0
    T, N = f["shape"]
    if not f["is_intraday"]:
        return _empty_with_target(T, N, policy)
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_with_target(T, N, policy)

    # Strictly disjoint prior reference buckets and active trade windows (IST).
    # Window 0: ref 09:15-09:59 IST -> active 10:00-11:00 (11:15 for profile 2).
    # Window 1 (profiles 0 & 2): ref 12:30-13:29 IST -> active 13:30-14:30 (14:45 for profile 2).
    windows = _silver_bullet_windows(profile)
    min_gap = np.float32((0.15, 0.25, 0.08)[profile])

    n_win = len(windows)
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    cur_s = -1
    ref_hi = np.full((n_win, N), np.nan, dtype=np.float32)
    ref_lo = np.full((n_win, N), np.nan, dtype=np.float32)
    ref_ok = np.zeros((n_win, N), dtype=bool)
    sw_l = np.zeros((n_win, N), dtype=bool)
    sw_h = np.zeros((n_win, N), dtype=bool)
    man_lo = np.full((n_win, N), np.nan, dtype=np.float32)
    man_hi = np.full((n_win, N), np.nan, dtype=np.float32)
    sw_l_bar = np.full((n_win, N), -1, dtype=np.int32)
    sw_h_bar = np.full((n_win, N), -1, dtype=np.int32)
    fired = np.zeros((n_win, N), dtype=bool)

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            ref_hi.fill(np.nan)
            ref_lo.fill(np.nan)
            ref_ok.fill(False)
            sw_l.fill(False)
            sw_h.fill(False)
            man_lo.fill(np.nan)
            man_hi.fill(np.nan)
            sw_l_bar.fill(-1)
            sw_h_bar.fill(-1)
            fired.fill(False)

        vm = v[t]
        if not np.any(vm):
            continue

        for wi, (r_lo, r_hi, a_lo, a_hi) in enumerate(windows):
            if r_lo <= m < r_hi:
                first = vm & (~ref_ok[wi])
                if np.any(first):
                    ref_hi[wi, first] = h[t, first]
                    ref_lo[wi, first] = l[t, first]
                    ref_ok[wi, first] = True
                upd = vm & (~first)
                if np.any(upd):
                    ref_hi[wi, upd] = np.maximum(ref_hi[wi, upd], h[t, upd])
                    ref_lo[wi, upd] = np.minimum(ref_lo[wi, upd], l[t, upd])
                continue

            if m < a_lo or m >= a_hi or t < 2:
                continue

            ok_w = (
                vm
                & ref_ok[wi]
                & np.isfinite(atr[t])
                & (ref_hi[wi] > ref_lo[wi])
                & (~fired[wi])
            )
            if not np.any(ok_w):
                continue

            # Track active-window stop raids of the strictly prior reference bucket.
            hit_l = ok_w & (l[t] < ref_lo[wi])
            if np.any(hit_l):
                first_l = hit_l & (~sw_l[wi])
                if np.any(first_l):
                    sw_l_bar[wi, first_l] = t
                man_lo[wi, hit_l] = np.where(
                    sw_l[wi, hit_l],
                    np.minimum(man_lo[wi, hit_l], l[t, hit_l]),
                    l[t, hit_l],
                )
                sw_l[wi, hit_l] = True

            hit_h = ok_w & (h[t] > ref_hi[wi])
            if np.any(hit_h):
                first_h = hit_h & (~sw_h[wi])
                if np.any(first_h):
                    sw_h_bar[wi, first_h] = t
                man_hi[wi, hit_h] = np.where(
                    sw_h[wi, hit_h],
                    np.maximum(man_hi[wi, hit_h], h[t, hit_h]),
                    h[t, hit_h],
                )
                sw_h[wi, hit_h] = True

            # Require chronological FVG completion strictly after the sweep began
            # and price reclaiming back inside the reference-hour range.
            ok_g = ok_w & ((fhi[t] - flo[t]) >= min_gap * atr[t])
            bull = (
                ok_g
                & bf[t]
                & sw_l[wi]
                & (~sw_h[wi])
                & (sw_l_bar[wi] >= 0)
                & (sw_l_bar[wi] < t)
                & (c[t] > ref_lo[wi])
            )
            bear = (
                ok_g
                & sf[t]
                & sw_h[wi]
                & (~sw_l[wi])
                & (sw_h_bar[wi] >= 0)
                & (sw_h_bar[wi] < t)
                & (c[t] < ref_hi[wi])
            )
            only_b = bull & (~bear)
            only_s = bear & (~bull)
            if np.any(only_b):
                side[t, only_b] = 1
                entry[t, only_b] = np.float32(0.5) * (flo[t, only_b] + fhi[t, only_b])
                stop[t, only_b] = np.minimum(l[t - 2, only_b], man_lo[wi, only_b])
                target[t, only_b] = ref_hi[wi, only_b]
                fired[wi, only_b] = True
            if np.any(only_s):
                side[t, only_s] = -1
                entry[t, only_s] = np.float32(0.5) * (flo[t, only_s] + fhi[t, only_s])
                stop[t, only_s] = np.maximum(h[t - 2, only_s], man_hi[wi, only_s])
                target[t, only_s] = ref_lo[wi, only_s]
                fired[wi, only_s] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


def _patch_nse_early_reversal(f: Dict[str, Any], profile: int = 0):
    """NSE early-session substitute (NOT London FX): real liquidity raid + CISD."""
    policy = 3
    T, N = f["shape"]
    if not f["is_intraday"]:
        return _empty_with_target(T, N, policy)
    o, c, v, atr = f["o"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    sess_o, sess_h, sess_l = f["sess_o"], f["sess_h"], f["sess_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    if np.all(mod < 0):
        return _empty_with_target(T, N, policy)

    w_lo, w_hi = ((585, 675), (600, 660), (570, 690))[profile]  # 09:45-11:15 / 10:00-11:00 / 09:30-11:30
    min_rng_atr = np.float32((0.80, 1.20, 0.50)[profile])
    req_mss = profile == 1
    allow_pre_sw = profile == 2

    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, _session_reset_mask(sid))
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    cur_s = -1
    fired = np.zeros(N, dtype=bool)
    pre_sw_h = np.full(N, np.nan, dtype=np.float32)
    pre_sw_l = np.full(N, np.nan, dtype=np.float32)

    for t in range(T):
        s = int(sid[t])
        if s != cur_s:
            cur_s = s
            fired.fill(False)
            if t > 0:
                pre_sw_h[:] = lsh[t - 1]
                pre_sw_l[:] = lsl[t - 1]
            else:
                pre_sw_h.fill(np.nan)
                pre_sw_l.fill(np.nan)
        m = int(mod[t])
        if t < 4 or m < w_lo or m > w_hi:
            continue
        vm = (
            v[t]
            & np.isfinite(atr[t])
            & np.isfinite(sess_o[t])
            & (~fired)
            & ((sess_h[t] - sess_l[t]) >= min_rng_atr * atr[t])
        )
        if not np.any(vm):
            continue

        # Require an actual liquidity raid (removed prior non-sweep 0.45*rng fallback).
        raid_l = np.isfinite(pdl[t]) & (sess_l[t] < pdl[t])
        raid_h = np.isfinite(pdh[t]) & (sess_h[t] > pdh[t])
        if allow_pre_sw:
            raid_l |= np.isfinite(pre_sw_l) & (sess_l[t] < pre_sw_l)
            raid_h |= np.isfinite(pre_sw_h) & (sess_h[t] > pre_sw_h)

        b_conf = np.isfinite(bull_cisd_lvl[t]) & (c[t] > bull_cisd_lvl[t])
        s_conf = np.isfinite(bear_cisd_lvl[t]) & (c[t] < bear_cisd_lvl[t])
        if req_mss:
            b_conf &= np.isfinite(lsh[t]) & (c[t] > lsh[t])
            s_conf &= np.isfinite(lsl[t]) & (c[t] < lsl[t])

        # Suppress sessions that already raided both sides (no directional bias).
        bull = vm & raid_l & (~raid_h) & (c[t] > sess_o[t]) & (c[t] > o[t]) & b_conf
        bear = vm & raid_h & (~raid_l) & (c[t] < sess_o[t]) & (c[t] < o[t]) & s_conf

        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = sess_l[t, bull]
            target[t, bull] = pdh[t, bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = sess_h[t, bear]
            target[t, bear] = pdl[t, bear]
            fired[bear] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


def _patch_nse_late_reversal(f: Dict[str, Any], profile: int = 0):
    """NSE afternoon substitute (NOT NY FX): morning-range sweep + CISD + opposite edge."""
    policy = 3
    T, N = f["shape"]
    if not f["is_intraday"]:
        return _empty_with_target(T, N, policy)
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_with_target(T, N, policy)

    w_lo, w_hi = ((795, 885), (810, 870), (780, 900))[profile]  # 13:15-14:45 / 13:30-14:30 / 13:00-15:00
    morn_end = 750  # 12:30 IST
    disp_atr = np.float32((0.20, 0.50, 0.0)[profile])
    req_p3 = profile == 1

    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, _session_reset_mask(sid))
    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)

    cur_s = -1
    m_hi = np.full(N, np.nan, dtype=np.float32)
    m_lo = np.full(N, np.nan, dtype=np.float32)
    m_ok = np.zeros(N, dtype=bool)
    aft_sw_l = np.zeros(N, dtype=bool)
    aft_sw_h = np.zeros(N, dtype=bool)
    aft_lo = np.full(N, np.nan, dtype=np.float32)
    aft_hi = np.full(N, np.nan, dtype=np.float32)
    fired = np.zeros(N, dtype=bool)

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            m_hi.fill(np.nan)
            m_lo.fill(np.nan)
            m_ok.fill(False)
            aft_sw_l.fill(False)
            aft_sw_h.fill(False)
            aft_lo.fill(np.nan)
            aft_hi.fill(np.nan)
            fired.fill(False)
        vm = v[t]
        if m <= morn_end:
            first = vm & (~m_ok)
            if np.any(first):
                m_hi[first] = h[t, first]
                m_lo[first] = l[t, first]
                m_ok[first] = True
            upd = vm & (~first)
            if np.any(upd):
                m_hi[upd] = np.maximum(m_hi[upd], h[t, upd])
                m_lo[upd] = np.minimum(m_lo[upd], l[t, upd])
            continue
        if t < 3 or m < w_lo or m > w_hi:
            continue
        ok = vm & m_ok & np.isfinite(atr[t]) & (m_hi > m_lo) & (~fired)
        if not np.any(ok):
            continue

        sl_hit = ok & (l[t] < m_lo)
        sh_hit = ok & (h[t] > m_hi)
        if np.any(sl_hit):
            aft_lo[sl_hit] = np.where(
                aft_sw_l[sl_hit], np.minimum(aft_lo[sl_hit], l[t, sl_hit]), l[t, sl_hit]
            )
            aft_sw_l[sl_hit] = True
        if np.any(sh_hit):
            aft_hi[sh_hit] = np.where(
                aft_sw_h[sh_hit], np.maximum(aft_hi[sh_hit], h[t, sh_hit]), h[t, sh_hit]
            )
            aft_sw_h[sh_hit] = True

        b_conf = np.isfinite(bull_cisd_lvl[t]) & (c[t] > bull_cisd_lvl[t])
        s_conf = np.isfinite(bear_cisd_lvl[t]) & (c[t] < bear_cisd_lvl[t])
        if req_p3:
            v3w = v[t - 3 : t]
            has3 = np.any(v3w, axis=0)
            p3_hi = np.where(has3, np.max(np.where(v3w, h[t - 3 : t], np.float32(-np.inf)), axis=0), np.nan)
            p3_lo = np.where(has3, np.min(np.where(v3w, l[t - 3 : t], np.float32(np.inf)), axis=0), np.nan)
            b_conf &= np.isfinite(p3_hi) & (c[t] > p3_hi)
            s_conf &= np.isfinite(p3_lo) & (c[t] < p3_lo)

        bull = (
            ok
            & aft_sw_l
            & (~aft_sw_h)
            & (c[t] > m_lo + disp_atr * atr[t])
            & (c[t] > o[t])
            & b_conf
        )
        bear = (
            ok
            & aft_sw_h
            & (~aft_sw_l)
            & (c[t] < m_hi - disp_atr * atr[t])
            & (c[t] < o[t])
            & s_conf
        )
        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = aft_lo[bull]
            target[t, bull] = m_hi[bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = aft_hi[bear]
            target[t, bear] = m_lo[bear]
            fired[bear] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


def _patch_weekly_range_profile(f: Dict[str, Any], profile: int = 0):
    """Prior-week external sweep, Tue-Thu window, Seek&Destroy guard, CISD, opp-week target."""
    policy = 3
    T, N = f["shape"]
    if f["tf_mode"] == "weekly":
        return _empty_with_target(T, N, policy)
    o, c, v, atr = f["o"], f["c"], f["valid"], f["atr14"]
    pwh, pwl = f["prev_week_h"], f["prev_week_l"]
    wid = f["week_id"]
    wo, wh, wl, diw = base._compute_week_open_running(f)

    # Skip diw == 0 (Monday / first session of week per hKCMqh0ZsY0 00:40).
    # Allow Tue-Thu (diw 1..3) for profiles 0/2; Tue-Wed (diw 1..2) for strict profile 1.
    max_diw = (3, 2, 3)[profile]
    k_disp = np.float32((0.60, 1.00, 0.40)[profile])

    # Do not reset CISD on session change so multi-session weekly reversal legs stay intact.
    reset_none = np.zeros(T, dtype=bool)
    bull_cisd_lvl, bear_cisd_lvl = _compute_prior_cisd_opens(o, c, v, reset_none)
    body, _, is_bull, is_bear = base._body_metrics(o, f["h"], f["l"], c)

    # Suppress Seek-and-Destroy weeks that have already swept both prior-week extremes.
    not_both = ~((wl < pwl) & (wh > pwh))
    ok = (
        v
        & np.isfinite(atr)
        & np.isfinite(pwh)
        & np.isfinite(pwl)
        & (pwh > pwl)
        & np.isfinite(wo)
        & (diw >= 1)[:, None]
        & (diw <= max_diw)[:, None]
        & not_both
    )
    raw_b = (
        ok
        & (wl < pwl)
        & (c > wo)
        & (c > pwl)
        & is_bull
        & (body >= k_disp * atr)
        & np.isfinite(bull_cisd_lvl)
        & (c > bull_cisd_lvl)
    )
    raw_s = (
        ok
        & (wh > pwh)
        & (c < wo)
        & (c < pwh)
        & is_bear
        & (body >= k_disp * atr)
        & np.isfinite(bear_cisd_lvl)
        & (c < bear_cisd_lvl)
    )

    side, entry, stop = base._empty_signal(T, N)
    target = np.full((T, N), np.nan, dtype=np.float32)
    cur_w = -1
    fired = np.zeros(N, dtype=bool)
    for t in range(T):
        w = int(wid[t])
        if w != cur_w:
            cur_w = w
            fired.fill(False)
        only_b = raw_b[t] & (~raw_s[t]) & (~fired)
        only_s = raw_s[t] & (~raw_b[t]) & (~fired)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = wl[t, only_b]
            target[t, only_b] = pwh[t, only_b]
            fired[only_b] = True
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = wh[t, only_s]
            target[t, only_s] = pwl[t, only_s]
            fired[only_s] = True

    target = _clean_target(side, entry, target)
    return side, entry, stop, policy, target


PATCHES = {
    "amd_session": _patch_amd_session,
    "amd_swing": _patch_amd_swing,
    "judas_swing_nse": _patch_judas_swing_nse,
    "silver_bullet_nse": _patch_silver_bullet_nse,
    "nse_early_reversal": _patch_nse_early_reversal,
    "nse_late_reversal": _patch_nse_late_reversal,
    "weekly_range_profile": _patch_weekly_range_profile,
}

TIMEFRAMES["silver_bullet_nse"] = ("1m", "5m")
MINUTE_EXECUTION = {"silver_bullet_nse": (silver_bullet_cutoffs, 3.0)}
