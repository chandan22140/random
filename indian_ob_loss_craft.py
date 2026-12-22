#!/usr/bin/env python3
"""Loss attribution audit and retrospective causal-filter test for NSE OB study."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import indian_joint_data as ijd
import indian_joint_engine as ije
from indian_ob_joint import config_to_param_array, verify_frozen_manifest

FEATURE_FIELDS = (
    "o", "h", "l", "c", "v", "vavg", "atr", "trend",
    "ob", "ob_high", "ob_low", "polarity", "sma",
    "room_long", "room_short", "market", "dates", "minutes",
)
AUDIT_FIELDS = (
    "exit_i", "symbol_i", "entry_i", "signal_i", "side", "qty",
    "raw_entry", "entry_px", "raw_exit", "exit_px",
    "entry_fee", "exit_fee", "reason", "planned_risk",
)
REASON_NAMES = {
    1: "squareoff_open",
    2: "trail",
    3: "stop_gap",
    4: "stop_intrabar",
    5: "tp1",
    6: "tp2",
    7: "timeout",
    8: "intraday_eod_close",
    9: "entry_through_stop",
    10: "entry_bar_stop",
    11: "window_end",
    12: "adverse_market_open",
}
STOP_CATEGORIES = {
    1: "squareoff", 2: "trail", 3: "stop_gap", 4: "stop_intrabar",
    5: "target", 6: "target", 7: "timeout", 8: "eod_close",
    9: "entry_stop_gap", 10: "entry_bar_stop", 11: "window_end", 12: "market_exit",
}
METRIC_KEYS = (
    "net_pct", "maxdd_pct", "trades", "win_pct",
    "profit_factor", "fees", "long_n", "short_n", "sharpe",
)
INT_METRIC_KEYS = {"trades", "long_n", "short_n"}
DEFAULT_SUBJECTS = ("b64ca02c", "9fe45c15", "ea6ac8df")
DEFAULT_YEARS = (2023, 2024, 2025, 2026)

# Causal lag/threshold constants (sessions for session metrics, bars for cooldown).
REL_MOM_SESSIONS = 20
SYM_TREND_SESSIONS = 20
BREADTH_CHG_SESSIONS = 5
OB_DISP_ATR_MIN = 0.25
CLOSE_POS_MIN = 0.70
WIDE_BAR_ATR_MULT = 2.0
WIDE_BAR_COOLDOWN_BARS = 3
MAX_NB_GAP_DAYS = 4

DEFAULT_VARIANTS = (
    "baseline", "no_fee", "rel_mom_20s", "mkt_trend_on", "sym_trend_20s",
    "breadth_chg5_pos", "ob_disp_atr_025", "close_pos_070", "wide_bar_cooldown_3",
)
COMBO_VARIANTS = ("rel_mom_and_market_exit",)
MECHANISM_VARIANTS = (
    "wait_after_touch", "close_reclaim", "tp2_at_2R", "tp2_at_3R",
    "single_exit_at_tp1", "single_exit_at_tp2",
    "exit_on_market_weakness", "cost_budget_015R",
)
ALL_VARIANTS = DEFAULT_VARIANTS + COMBO_VARIANTS + MECHANISM_VARIANTS


def _split_list(values, default=()):
    if not values:
        return list(default)
    out = []
    for item in values:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return out


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return str(obj)


def _sdiv(num, den):
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    out = np.full(np.broadcast_shapes(a.shape, b.shape), np.nan, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (b > 0.0)
    np.divide(a, b, out=out, where=mask)
    return out


def _nanmean(series):
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else np.nan


def _to_ymd_int(dates) -> np.ndarray:
    arr = np.asarray(dates)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64)
    return np.array([int(str(x).replace("-", "").strip()[:8]) for x in arr], dtype=np.int64)


def _ymd_gap_days(d_old: int, d_new: int) -> int:
    a = dt.date(d_old // 10000, (d_old // 100) % 100, d_old % 100)
    b = dt.date(d_new // 10000, (d_new // 100) % 100, d_new % 100)
    return (b - a).days


def _idx_from_cfg(cfg: dict, keys, limit: int) -> int:
    for k in keys:
        if k in cfg:
            try:
                return int(np.clip(int(cfg[k]), 0, max(0, limit - 1)))
            except (TypeError, ValueError):
                pass
    return 0


def _cfg_mkt_trend_enabled(cfg: dict) -> bool:
    keys = (
        "mkt_trend", "use_mkt_trend", "market_trend", "require_mkt_trend",
        "bench_trend", "mkt_trend_filter", "use_benchmark_trend", "trend_filter_market",
    )
    for k in keys:
        if k in cfg:
            v = cfg[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return v > 0
            if isinstance(v, str):
                return v.strip().lower() not in ("", "0", "false", "none", "off", "disabled")
    return False


def _load_manifest_entries(frozen_path: Path) -> list[dict]:
    verified = verify_frozen_manifest(frozen_path)
    raw = verified if isinstance(verified, (dict, list)) else json.loads(frozen_path.read_text(encoding="utf-8"))
    found = []

    def _walk(node):
        if isinstance(node, list):
            for el in node:
                _walk(el)
        elif isinstance(node, dict):
            if "freeze_id" in node and "config" in node:
                found.append(node)
                return
            for key in ("candidates", "baselines", "entries", "frozen", "subjects", "items"):
                if key in node:
                    _walk(node[key])

    _walk(raw)
    seen, unique = set(), []
    for entry in found:
        fid = str(entry["freeze_id"])
        if fid not in seen:
            seen.add(fid)
            unique.append(entry)
    return unique


def _select_subjects(entries: list[dict], selectors: list[str]) -> list[dict]:
    picked = []
    for sel in selectors:
        exact = [e for e in entries if str(e["freeze_id"]) == sel]
        hits = exact or [e for e in entries if str(e["freeze_id"]).startswith(sel)]
        if not hits:
            hits = [e for e in entries if str(e.get("config_hash", "")).startswith(sel)]
        if len(hits) != 1:
            raise ValueError(f"Selector '{sel}' matched {len(hits)} frozen entries")
        picked.append(hits[0])
    return picked


def _load_cache_year(cache_dir: Path, year: int, tf: str):
    if tuple(ijd.FEATURE_FIELDS) != FEATURE_FIELDS:
        raise ValueError(f"FEATURE_FIELDS mismatch: {ijd.FEATURE_FIELDS}")
    args = tuple(ijd.load_market(str(cache_dir), year, tf))
    npz_path = cache_dir / f"{year}_{tf}.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        symbols = [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in z["symbols"]]
    if len(symbols) != args[0].shape[1]:
        raise ValueError(f"Symbol count mismatch in {npz_path}: {len(symbols)} vs {args[0].shape[1]}")
    return args, symbols


def _try_load_prev_year(cache_dir: Path, year: int, tf: str):
    npz_path = cache_dir / f"{year}_{tf}.npz"
    if not npz_path.exists():
        return None
    return _load_cache_year(cache_dir, year, tf)


def _bull_mask(ob: np.ndarray) -> np.ndarray:
    return (ob & 1) != 0


def _collapse_sessions(dates_i: np.ndarray, close: np.ndarray, breadth: np.ndarray):
    order = np.argsort(dates_i, kind="mergesort")
    d_s = dates_i[order]
    ends = np.r_[np.flatnonzero(d_s[1:] != d_s[:-1]), len(d_s) - 1]
    last_i = order[ends]
    return d_s[ends], close[last_i].astype(np.float64), breadth[last_i].astype(np.float64)


def _find_niftybees_csv(explicit: str | None, cache_dir: Path) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"NIFTYBEES CSV not found: {p}")
        return p
    cands = []
    for root in (cache_dir.parent, cache_dir, Path("data"), Path("output"), Path(".")):
        if not root.exists():
            continue
        for pat in ("*niftybees*.csv", "*NIFTYBEES*.csv", "*/*niftybees*.csv", "*/*NIFTYBEES*.csv"):
            cands.extend(root.glob(pat))
    uniq = sorted({p.resolve() for p in cands if p.is_file()})
    if not uniq:
        raise FileNotFoundError("No local NIFTYBEES CSV found; pass --niftybees-csv <path>")
    uniq.sort(key=lambda p: (0 if any(k in p.name.lower() for k in ("hour", "60", "1h")) else 1, len(str(p))))
    return uniq[0]


def _load_niftybees_daily(csv_path: Path):
    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}
    tcol = next((cols[k] for k in ("datetime", "timestamp", "date", "time") if k in cols), None)
    ccol = next((cols[k] for k in ("close", "adj_close", "adj close", "ltp") if k in cols), None)
    if tcol is None or ccol is None:
        raise ValueError(f"NIFTYBEES CSV {csv_path} needs timestamp and close columns; got {list(df.columns)}")
    raw_ts = df[tcol].astype(str)
    has_tz = raw_ts.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False).any()
    if has_tz:
        ts = pd.to_datetime(df[tcol], utc=True, errors="coerce")
        ts = (ts + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
    else:
        ts = pd.to_datetime(df[tcol], errors="coerce")
    close = pd.to_numeric(df[ccol], errors="coerce")
    tmp = pd.DataFrame({"ts": ts, "close": close}).dropna()
    tmp = tmp[tmp["close"] > 0]
    mins = tmp["ts"].dt.hour * 60 + tmp["ts"].dt.minute
    if (mins != 0).any():
        tmp = tmp[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 30)]
    tmp = tmp.sort_values("ts")
    tmp["ymd"] = tmp["ts"].dt.year * 10000 + tmp["ts"].dt.month * 100 + tmp["ts"].dt.day
    daily = tmp.drop_duplicates(subset=["ymd"], keep="last")
    return daily["ymd"].to_numpy(dtype=np.int64), daily["close"].to_numpy(dtype=np.float64)


def _build_context(args, symbols, cfg, intraday: bool, prev_pack=None, nb_series=None) -> dict:
    o, h, l, c, v, vavg, atr, trend, ob, ob_high, ob_low, polarity, sma, room_l, room_s, mkt, dates, minutes = args
    dates_i = _to_ymd_int(dates)
    t_len, n_sym = c.shape
    atr_i = _idx_from_cfg(cfg, ("atr_idx", "atr_i", "atr_sel", "atr_period_idx"), atr.shape[0])
    trend_i = _idx_from_cfg(cfg, ("swing_idx", "trend_idx"), trend.shape[0])
    atr2 = np.asarray(atr[atr_i], dtype=np.float64)
    trend2 = np.asarray(trend[trend_i], dtype=np.float64)
    mkt_arr = np.asarray(mkt, dtype=np.float64)
    is_subdaily = bool(intraday) or (t_len > len(np.unique(dates_i)))
    lag_s = 1 if is_subdaily else 0

    prev_sess = None
    prev_wide = None
    if prev_pack is not None:
        p_args, p_syms = prev_pack
        p_h, p_l, p_c, p_atr, p_mkt, p_dates = p_args[1], p_args[2], p_args[3], p_args[6], p_args[15], _to_ymd_int(p_args[16])
        keep = p_dates < dates_i[0]
        if np.any(keep):
            smap = {s: idx for idx, s in enumerate(p_syms)}
            p_idx = np.flatnonzero(keep)
            p_c_al = np.full((len(p_idx), n_sym), np.nan, dtype=np.float64)
            p_h_al = np.full((min(WIDE_BAR_COOLDOWN_BARS, len(p_idx)), n_sym), np.nan, dtype=np.float64)
            p_l_al = np.full_like(p_h_al, np.nan)
            p_a_al = np.full_like(p_h_al, np.nan)
            tail = p_idx[-WIDE_BAR_COOLDOWN_BARS:]
            p_atr2 = np.asarray(p_atr[min(atr_i, p_atr.shape[0] - 1)], dtype=np.float64)
            for j, sym in enumerate(symbols):
                pj = smap.get(sym)
                if pj is not None:
                    p_c_al[:, j] = p_c[p_idx, pj]
                    p_h_al[:, j] = p_h[tail, pj]
                    p_l_al[:, j] = p_l[tail, pj]
                    p_a_al[:, j] = p_atr2[tail, pj]
            prev_sess = (p_dates[p_idx], p_c_al, np.asarray(p_mkt[p_idx, 2], dtype=np.float64))
            p_ra = _sdiv(p_h_al - p_l_al, p_a_al)
            prev_wide = np.isfinite(p_ra) & (p_ra >= WIDE_BAR_ATR_MULT)

    cur_u, cur_c, cur_b = _collapse_sessions(dates_i, c, mkt_arr[:, 2])
    if prev_sess is not None:
        pu, pc, pb = _collapse_sessions(*prev_sess)
        u_dates = np.concatenate([pu, cur_u])
        s_close = np.concatenate([pc, cur_c])
        s_breadth = np.concatenate([pb, cur_b])
    else:
        u_dates, s_close, s_breadth = cur_u, cur_c, cur_b
    bar_si = np.searchsorted(u_dates, dates_i)

    s_ret20 = np.full(s_close.shape, np.nan, dtype=np.float64)
    start = SYM_TREND_SESSIONS + lag_s
    if len(u_dates) > start:
        dst = np.arange(start, len(u_dates))
        s_ret20[dst] = _sdiv(s_close[dst - lag_s], s_close[dst - lag_s - SYM_TREND_SESSIONS]) - 1.0
    sym_ret_20s = s_ret20[bar_si]

    s_bchg = np.full(s_breadth.shape, np.nan, dtype=np.float64)
    if len(u_dates) > BREADTH_CHG_SESSIONS:
        dst = np.arange(BREADTH_CHG_SESSIONS, len(u_dates))
        s_bchg[dst] = s_breadth[dst] - s_breadth[dst - BREADTH_CHG_SESSIONS]
    breadth_chg5 = s_bchg[bar_si]

    nb_ret_20s = np.full(t_len, np.nan, dtype=np.float64)
    nb_nonexact = 0
    if nb_series is not None:
        nb_dates, nb_close = nb_series
        s_nb = np.full(len(u_dates), np.nan, dtype=np.float64)
        for si in range(lag_s, len(u_dates)):
            ref_d = int(u_dates[si - lag_s])
            idx = int(np.searchsorted(nb_dates, ref_d, side="right")) - 1
            if idx >= REL_MOM_SESSIONS:
                exact = nb_dates[idx] == ref_d
                if exact or _ymd_gap_days(int(nb_dates[idx]), ref_d) <= MAX_NB_GAP_DAYS:
                    if not exact:
                        nb_nonexact += 1
                    den = nb_close[idx - REL_MOM_SESSIONS]
                    if np.isfinite(den) and den > 0.0:
                        s_nb[si] = nb_close[idx] / den - 1.0
        nb_ret_20s = s_nb[bar_si]

    range_atr = _sdiv(np.asarray(h, dtype=np.float64) - np.asarray(l, dtype=np.float64), atr2)
    cur_wide = np.isfinite(range_atr) & (range_atr >= WIDE_BAR_ATR_MULT)
    pad = prev_wide.shape[0] if prev_wide is not None else 0
    wide_all = np.vstack([prev_wide, cur_wide]) if prev_wide is not None else cur_wide
    in_cooldown = np.zeros((t_len, n_sym), dtype=bool)
    for k in range(1, WIDE_BAR_COOLDOWN_BARS + 1):
        src_start = pad - k
        if src_start >= 0:
            in_cooldown |= wide_all[src_start : src_start + t_len]
        else:
            skip = -src_start
            if skip < t_len:
                in_cooldown[skip:] |= wide_all[: t_len - skip]

    return {
        "dates_i": dates_i, "minutes": np.asarray(minutes), "atr_i": atr_i, "trend_i": trend_i,
        "atr2": atr2, "trend2": trend2, "mkt": mkt_arr, "is_subdaily": is_subdaily, "lag_s": lag_s,
        "sym_ret_20s": sym_ret_20s, "breadth_chg5": breadth_chg5, "nb_ret_20s": nb_ret_20s,
        "nb_nonexact": nb_nonexact, "range_atr": range_atr,
        "close_pos": _sdiv(np.asarray(c, dtype=np.float64) - np.asarray(l, dtype=np.float64),
                           np.asarray(h, dtype=np.float64) - np.asarray(l, dtype=np.float64)),
        "disp_ob_high_atr": _sdiv(np.asarray(c, dtype=np.float64) - np.asarray(ob_high, dtype=np.float64), atr2),
        "in_cooldown": in_cooldown,
    }


def _run_sim_audited(args, p, intraday: bool, bps: float, fee_scale: float = 1.0):
    t_len, n_sym = args[0].shape
    cap = max(16384, min(200_000, (t_len * n_sym) // 10 + 4096))
    while True:
        buf = np.full((cap, len(AUDIT_FIELDS)), np.nan, dtype=np.float64)
        metrics, equity = ije.simulate(*args, p, intraday, float(bps), float(fee_scale), buf)
        if not np.isfinite(buf[-1, 0]) or cap >= 2_000_000:
            if np.isfinite(buf[-1, 0]):
                print(f"WARN: audit buffer hit cap={cap}", file=sys.stderr)
            rows = buf[np.isfinite(buf[:, 0])]
            return dict(zip(METRIC_KEYS, metrics)), equity, rows
        cap = min(cap * 2, 2_000_000)


def _float_eq(a, b, tol=1e-6) -> bool:
    fa, fb = float(a), float(b)
    if math.isnan(fa) and math.isnan(fb):
        return True
    if math.isinf(fa) or math.isinf(fb):
        return fa == fb
    return abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))


def _metrics_parity(m_ref: dict, m_got: dict, label: str) -> list[str]:
    issues = []
    for k in METRIC_KEYS:
        if k not in m_ref or k not in m_got:
            continue
        if k in INT_METRIC_KEYS:
            if int(m_ref[k]) != int(m_got[k]):
                issues.append(f"{label}.{k}: ref={m_ref[k]} got={m_got[k]}")
        elif not _float_eq(m_ref[k], m_got[k]):
            issues.append(f"{label}.{k}: ref={m_ref[k]} got={m_got[k]}")
    return issues


def _init_equity(metrics: dict, equity: np.ndarray) -> float:
    if equity.size == 0:
        return np.nan
    net_pct = float(metrics.get("net_pct", 0.0))
    denom = 1.0 + net_pct / 100.0
    if equity.size >= 2 and abs(denom) > 1e-9:
        return float(equity[-1] / denom)
    return float(equity[0])


def _group_trades(rows: np.ndarray, args, symbols, ctx, freeze_id: str, year: int, tf: str, intraday: bool) -> pd.DataFrame:
    if rows.shape[0] == 0:
        return pd.DataFrame()
    o, h, l, c, v, vavg, _, _, ob, ob_high, ob_low, polarity, sma, room_l, room_s, _, _, _ = args
    dates_i, mins = ctx["dates_i"], ctx["minutes"]
    atr2, trend2, mkt = ctx["atr2"], ctx["trend2"], ctx["mkt"]
    t_len = c.shape[0]

    leg_df = pd.DataFrame(rows, columns=AUDIT_FIELDS)
    leg_df["symbol_i"] = leg_df["symbol_i"].round().astype(np.int64)
    leg_df["entry_i"] = leg_df["entry_i"].round().astype(np.int64)
    leg_df["signal_i"] = leg_df["signal_i"].round().astype(np.int64)
    leg_df["exit_i"] = leg_df["exit_i"].round().astype(np.int64)
    leg_df["reason"] = leg_df["reason"].round().astype(np.int64)
    leg_df["ord"] = np.arange(len(leg_df))

    records = []
    period = "2026" if year == 2026 else "2023_2025"
    for (sym_i, ent_i, sig_i), g in leg_df.groupby(["symbol_i", "entry_i", "signal_i"], sort=False):
        qty = g["qty"].to_numpy(dtype=np.float64)
        tot_q = float(qty.sum())
        if tot_q <= 0.0:
            continue
        side_raw = float(g["side"].iloc[0])
        sgn = -1.0 if side_raw < 0 else 1.0
        raw_en = g["raw_entry"].to_numpy(dtype=np.float64)
        en_px = g["entry_px"].to_numpy(dtype=np.float64)
        raw_ex = g["raw_exit"].to_numpy(dtype=np.float64)
        ex_px = g["exit_px"].to_numpy(dtype=np.float64)
        entry_fee = float(g["entry_fee"].iloc[0])
        exit_fee = float(g["exit_fee"].sum())
        total_fee = entry_fee + exit_fee

        raw_gross = float(np.sum(sgn * qty * (raw_ex - raw_en)))
        act_gross = float(np.sum(sgn * qty * (ex_px - en_px)))
        en_slip = float(np.sum(sgn * qty * (en_px - raw_en)))
        ex_slip = float(np.sum(sgn * qty * (raw_ex - ex_px)))
        slip_cost = en_slip + ex_slip
        net_pnl = act_gross - total_fee
        raw_not = float(np.sum(qty * raw_en))
        act_not = float(np.sum(qty * en_px))
        raw_en_w = raw_not / tot_q
        en_px_w = act_not / tot_q

        reasons = g["reason"].to_numpy(dtype=np.int64)
        ex_is = g["exit_i"].to_numpy(dtype=np.int64)
        ranks = np.array([0 if r == 5 else (1 if r == 6 else 2) for r in reasons])
        term_pos = int(np.lexsort((g["ord"].to_numpy(), ranks, ex_is))[-1])
        term_r = int(reasons[term_pos])
        term_ex_i = int(ex_is[term_pos])
        all_r = "+".join(REASON_NAMES.get(int(r), str(int(r))) for r in reasons)
        had_tp1 = int(np.any(reasons == 5))
        had_tp2 = int(np.any(reasons == 6))
        planned_risk = float(g["planned_risk"].iloc[0])

        sd, ed, xd = int(dates_i[sig_i]), int(dates_i[ent_i]), int(dates_i[term_ex_i])
        sm = (sd // 100) % 100
        sv = float(v[sig_i, sym_i])
        sva = float(vavg[sig_i, sym_i])
        sa = float(atr2[sig_i, sym_i])
        sh, sl, sc, so = float(h[sig_i, sym_i]), float(l[sig_i, sym_i]), float(c[sig_i, sym_i]), float(o[sig_i, sym_i])
        ev, eva = float(v[ent_i, sym_i]), float(vavg[ent_i, sym_i])
        eh, el, ec, eo = float(h[ent_i, sym_i]), float(l[ent_i, sym_i]), float(c[ent_i, sym_i]), float(o[ent_i, sym_i])
        ea = float(atr2[ent_i, sym_i])
        ssma = float(sma[sig_i, sym_i])

        rec = {
            "freeze_id": freeze_id, "year": year, "period_bucket": period,
            "quarter": f"{sd // 10000}Q{(sm - 1) // 3 + 1}", "tf": tf, "intraday": int(intraday),
            "symbol_i": int(sym_i), "symbol": symbols[sym_i],
            "signal_i": int(sig_i), "entry_i": int(ent_i), "terminal_exit_i": term_ex_i,
            "signal_date": sd, "signal_minute": int(mins[sig_i]),
            "entry_date": ed, "entry_minute": int(mins[ent_i]),
            "exit_date": xd, "exit_minute": int(mins[term_ex_i]),
            "side": int(round(sgn)), "qty": tot_q, "n_legs": int(len(g)),
            "had_tp1": had_tp1, "had_tp2": had_tp2,
            "terminal_reason": term_r, "terminal_reason_name": REASON_NAMES.get(term_r, str(term_r)),
            "all_reasons": all_r, "stop_category": STOP_CATEGORIES.get(term_r, "other"),
            "is_closed": int(term_r != 11), "is_stop": int(term_r in (3, 4, 9, 10)),
            "is_initial_stop": int(term_r in (3, 4, 9, 10) and not had_tp1),
            "is_entry_stop": int(term_r in (9, 10)), "is_trail_stop": int(term_r == 2),
            "holding_bars": term_ex_i - int(ent_i), "entry_lag_bars": int(ent_i) - int(sig_i),
            "raw_entry": raw_en_w, "entry_px": en_px_w,
            "raw_exit_w": float(np.sum(qty * raw_ex) / tot_q), "exit_px_w": float(np.sum(qty * ex_px) / tot_q),
            "raw_notional": raw_not, "actual_notional": act_not, "planned_risk": planned_risk,
            "raw_gross_pnl": raw_gross, "actual_gross_pnl": act_gross,
            "entry_slip_cost": en_slip, "exit_slip_cost": ex_slip, "slip_cost": slip_cost,
            "entry_fee": entry_fee, "exit_fee": exit_fee, "total_fee": total_fee, "net_pnl": net_pnl,
            "raw_ret": raw_gross / raw_not if raw_not > 0 else np.nan,
            "actual_ret": act_gross / act_not if act_not > 0 else np.nan,
            "net_ret": net_pnl / act_not if act_not > 0 else np.nan,
            "slip_bps": (slip_cost / raw_not * 1e4) if raw_not > 0 else np.nan,
            "fee_bps": (total_fee / act_not * 1e4) if act_not > 0 else np.nan,
            "net_over_planned_risk": (net_pnl / planned_risk) if planned_risk > 0 else np.nan,
            "sig_mkt_trend": float(mkt[sig_i, 0]), "sig_mkt_dd": float(mkt[sig_i, 1]),
            "sig_mkt_breadth": float(mkt[sig_i, 2]), "sig_mkt_breadth_chg5": float(ctx["breadth_chg5"][sig_i]),
            "sig_o": so, "sig_h": sh, "sig_l": sl, "sig_c": sc, "sig_v": sv, "sig_vavg": sva,
            "sig_vol_ratio": (sv / sva) if sva > 0 else np.nan,
            "sig_atr": sa, "sig_trend": float(trend2[sig_i, sym_i]),
            "sig_ob": float(ob[sig_i, sym_i]), "sig_ob_high": float(ob_high[sig_i, sym_i]),
            "sig_ob_low": float(ob_low[sig_i, sym_i]), "sig_polarity": float(polarity[sig_i, sym_i]),
            "sig_sma": ssma, "sig_c_vs_sma": (sc / ssma - 1.0) if ssma > 0 else np.nan,
            "sig_room_long": float(room_l[sig_i, sym_i]), "sig_room_short": float(room_s[sig_i, sym_i]),
            "sig_range_atr": float(ctx["range_atr"][sig_i, sym_i]),
            "sig_body_atr": ((sc - so) / sa) if sa > 0 else np.nan,
            "sig_close_pos": float(ctx["close_pos"][sig_i, sym_i]),
            "sig_ob_width_atr": ((float(ob_high[sig_i, sym_i]) - float(ob_low[sig_i, sym_i])) / sa) if sa > 0 else np.nan,
            "sig_disp_ob_high_atr": float(ctx["disp_ob_high_atr"][sig_i, sym_i]),
            "sig_sym_ret_20s": float(ctx["sym_ret_20s"][sig_i, sym_i]),
            "sig_in_wide_cooldown": int(ctx["in_cooldown"][sig_i, sym_i]),
            "ent_o": eo, "ent_h": eh, "ent_l": el, "ent_c": ec, "ent_v": ev, "ent_vavg": eva,
            "ent_vol_ratio": (ev / eva) if eva > 0 else np.nan,
            "ent_atr": ea, "ent_range_atr": ((eh - el) / ea) if ea > 0 else np.nan,
            "ent_gap_signed": (sgn * (eo / sc - 1.0)) if sc > 0 else np.nan,
            "ent_close_pos": ((ec - el) / (eh - el)) if eh > el else np.nan,
            "ent_bar_ret_signed": (sgn * (ec / eo - 1.0)) if eo > 0 else np.nan,
            "ent_mkt_trend": float(mkt[ent_i, 0]), "ent_mkt_dd": float(mkt[ent_i, 1]),
            "ent_mkt_breadth": float(mkt[ent_i, 2]),
            "ent_same_session_as_sig": int(ed == sd),
        }
        for k in (3, 10, 20):
            fi = int(ent_i) + k
            fc = float(c[fi, sym_i]) if fi < t_len else np.nan
            rec[f"expost_fwd_{k}b_signed"] = (sgn * (fc / raw_en_w - 1.0)) if (fi < t_len and raw_en_w > 0 and np.isfinite(fc)) else np.nan
        records.append(rec)
    return pd.DataFrame(records)


def _agg_trades(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        key_t = key if isinstance(key, tuple) else (key,)
        n = len(g)
        wins = int((g["net_pnl"] > 0).sum())
        row = dict(zip(group_cols, key_t))
        row.update({
            "trades": n, "closed_trades": int(g["is_closed"].sum()),
            "open_window_end": int((g["is_closed"] == 0).sum()),
            "win_pct": 100.0 * wins / n if n else np.nan,
            "stop_trades": int(g["is_stop"].sum()),
            "initial_stops": int(g["is_initial_stop"].sum()),
            "entry_stops": int(g["is_entry_stop"].sum()),
            "trail_stops": int(g["is_trail_stop"].sum()),
            "raw_gross_pnl": float(g["raw_gross_pnl"].sum()),
            "slip_cost": float(g["slip_cost"].sum()),
            "entry_fee": float(g["entry_fee"].sum()),
            "exit_fee": float(g["exit_fee"].sum()),
            "total_fee": float(g["total_fee"].sum()),
            "net_pnl": float(g["net_pnl"].sum()),
            "avg_raw_ret": _nanmean(g["raw_ret"]),
            "avg_actual_ret": _nanmean(g["actual_ret"]),
            "avg_net_ret": _nanmean(g["net_ret"]),
            "mean_hold_bars": _nanmean(g["holding_bars"]),
            "mean_sig_vol_ratio": _nanmean(g["sig_vol_ratio"]),
            "mean_sig_close_pos": _nanmean(g["sig_close_pos"]),
            "mean_sig_disp_ob_atr": _nanmean(g["sig_disp_ob_high_atr"]),
            "mean_sig_range_atr": _nanmean(g["sig_range_atr"]),
            "mean_sig_sym_ret_20s": _nanmean(g["sig_sym_ret_20s"]),
            "mean_sig_mkt_trend": _nanmean(g["sig_mkt_trend"]),
            "mean_sig_mkt_dd": _nanmean(g["sig_mkt_dd"]),
            "mean_sig_mkt_breadth": _nanmean(g["sig_mkt_breadth"]),
            "mean_sig_breadth_chg5": _nanmean(g["sig_mkt_breadth_chg5"]),
            "mean_ent_range_atr": _nanmean(g["ent_range_atr"]),
            "mean_ent_gap_signed": _nanmean(g["ent_gap_signed"]),
            "mean_fwd_3b": _nanmean(g["expost_fwd_3b_signed"]),
            "mean_fwd_10b": _nanmean(g["expost_fwd_10b_signed"]),
            "mean_fwd_20b": _nanmean(g["expost_fwd_20b_signed"]),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def run_audit(cli) -> int:
    cache_dir, out_dir, frozen_path = Path(cli.cache), Path(cli.out), Path(cli.frozen)
    out_dir.mkdir(parents=True, exist_ok=True)
    years = [int(y) for y in _split_list(cli.years, DEFAULT_YEARS)]
    subjects = _select_subjects(_load_manifest_entries(frozen_path), _split_list(cli.subjects, DEFAULT_SUBJECTS))

    scorecard = pd.read_csv(frozen_path.parent / "finalist_scorecard.csv").set_index("freeze_id")
    all_trades, parity_rows, fee_rows = [], [], []
    parity_failures = []
    for entry in subjects:
        fid = str(entry["freeze_id"])
        tf = str(entry["tf"])
        intraday = bool(entry["intraday"])
        cfg = entry["config"]
        p = config_to_param_array(cfg)
        for year in years:
            args, symbols = _load_cache_year(cache_dir, year, tf)
            prev_pack = _try_load_prev_year(cache_dir, year - 1, tf)
            ctx = _build_context(args, symbols, cfg, intraday, prev_pack=prev_pack)

            m_orig, eq_orig = ije.simulate(*args, p, intraday, 5.0)
            m_5, eq_5, rows_5 = _run_sim_audited(args, p, intraday, 5.0, 1.0)
            m_nf, _, _ = _run_sim_audited(args, p, intraday, 5.0, 0.0)
            m_0, _, _ = _run_sim_audited(args, p, intraday, 0.0, 0.0)
            m_10, _, _ = _run_sim_audited(args, p, intraday, 10.0, 1.0)

            issues = _metrics_parity(dict(zip(METRIC_KEYS, m_orig)), m_5, f"{fid}.{year}.orig_vs_audit")
            score_row = scorecard.loc[fid]
            metric_suffix = str(year) if year <= 2024 else f"{year}_5bps"
            frozen_m = {"net_pct": score_row[f"return_{metric_suffix}"]}
            if year > 2024:
                frozen_m["trades"] = score_row[f"trades_{year}"]
            issues.extend(_metrics_parity(frozen_m, m_5, f"{fid}.{year}.frozen_vs_audit"))

            tdf = _group_trades(rows_5, args, symbols, ctx, fid, year, tf, intraday)
            g_trades = int(len(tdf))
            g_fees = float(tdf["total_fee"].sum()) if g_trades else 0.0
            g_raw = float(tdf["raw_gross_pnl"].sum()) if g_trades else 0.0
            g_eslip = float(tdf["entry_slip_cost"].sum()) if g_trades else 0.0
            g_xslip = float(tdf["exit_slip_cost"].sum()) if g_trades else 0.0
            g_efee = float(tdf["entry_fee"].sum()) if g_trades else 0.0
            g_xfee = float(tdf["exit_fee"].sum()) if g_trades else 0.0
            g_net = float(tdf["net_pnl"].sum()) if g_trades else 0.0
            g_long = int((tdf["side"] > 0).sum()) if g_trades else 0
            g_short = int((tdf["side"] < 0).sum()) if g_trades else 0

            if g_trades != int(m_5.get("trades", 0)):
                issues.append(f"{fid}.{year}.trades: grouped={g_trades} engine={m_5.get('trades')}")
            if not _float_eq(g_fees, m_5.get("fees", 0.0), tol=1e-4):
                issues.append(f"{fid}.{year}.fees: grouped={g_fees:.4f} engine={m_5.get('fees')}")
            if g_long != int(m_5.get("long_n", g_long)) or g_short != int(m_5.get("short_n", g_short)):
                issues.append(f"{fid}.{year}.sides: grouped=({g_long},{g_short}) engine=({m_5.get('long_n')},{m_5.get('short_n')})")
            parity_failures.extend(issues)

            init_eq = _init_equity(m_5, eq_5)
            eq_pnl = float(eq_5[-1] - ije.INITIAL_CAPITAL) if eq_5.size else np.nan
            if not _float_eq(g_net, eq_pnl, tol=1e-8):
                issues.append(f"{fid}.{year}.P&L: grouped={g_net:.4f} engine={eq_pnl:.4f}")
                parity_failures.append(issues[-1])
            scale = 100.0 / init_eq if (np.isfinite(init_eq) and init_eq > 0) else np.nan
            parity_rows.append({
                "freeze_id": fid, "tf": tf, "intraday": int(intraday), "year": year,
                "parity_ok": int(len(issues) == 0), "parity_issues": "; ".join(issues),
                "has_frozen_year_metrics": int(frozen_m is not None),
                "net_pct_5bps": m_5["net_pct"], "maxdd_pct_5bps": m_5["maxdd_pct"],
                "trades_5bps": m_5["trades"], "win_pct_5bps": m_5["win_pct"],
                "pf_5bps": m_5["profit_factor"], "fees_5bps": m_5["fees"],
                "long_n_5bps": m_5["long_n"], "short_n_5bps": m_5["short_n"], "sharpe_5bps": m_5["sharpe"],
                "orig_net_pct_5bps": m_orig[0], "grouped_trades": g_trades, "grouped_fees": g_fees,
                "init_equity": init_eq, "equity_pnl": eq_pnl, "pnl_vs_equity_diff": g_net - eq_pnl,
                "replay_0bps_net_pct": m_0["net_pct"], "replay_nofee_5bps_net_pct": m_nf["net_pct"],
                "replay_10bps_net_pct": m_10["net_pct"], "replay_10bps_maxdd_pct": m_10["maxdd_pct"],
            })
            fee_rows.append({
                "freeze_id": fid, "year": year, "period_bucket": "2026" if year == 2026 else "2023_2025",
                "trades": g_trades, "init_equity": init_eq,
                "raw_gross_pnl": g_raw, "entry_slip_cost": g_eslip, "exit_slip_cost": g_xslip,
                "entry_fee": g_efee, "exit_fee": g_xfee, "total_fee": g_fees, "net_pnl": g_net,
                "raw_gross_pct": g_raw * scale, "slip_pct": (g_eslip + g_xslip) * scale,
                "entry_fee_pct": g_efee * scale, "exit_fee_pct": g_xfee * scale,
                "net_pct_from_audit": g_net * scale,
                "replay_0bps_net_pct": m_0["net_pct"],
                "replay_slip_drag_pct": m_0["net_pct"] - m_nf["net_pct"],
                "replay_fee_drag_pct": m_nf["net_pct"] - m_5["net_pct"],
                "replay_5bps_net_pct": m_5["net_pct"], "replay_10bps_net_pct": m_10["net_pct"],
            })
            if not tdf.empty:
                all_trades.append(tdf)

    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    parity_df = pd.DataFrame(parity_rows)
    fee_df = pd.DataFrame(fee_rows)
    trades_df.to_csv(out_dir / "audit_trades.csv", index=False)
    parity_df.to_csv(out_dir / "audit_yearly_parity.csv", index=False)
    fee_df.to_csv(out_dir / "audit_fee_decomp.csv", index=False)

    if not trades_df.empty:
        qy_df = pd.concat([
            _agg_trades(trades_df, ["freeze_id", "year", "quarter"]).assign(level="quarter"),
            _agg_trades(trades_df, ["freeze_id", "year"]).assign(quarter="ALL", level="year"),
        ], ignore_index=True)
        er_df = _agg_trades(trades_df, ["freeze_id", "period_bucket", "terminal_reason", "terminal_reason_name", "stop_category"])
        tot_t = er_df.groupby(["freeze_id", "period_bucket"])["trades"].transform("sum")
        er_df["trade_share_pct"] = 100.0 * er_df["trades"] / tot_t
        fail_df = (trades_df.sort_values(["freeze_id", "period_bucket", "net_pnl"])
                   .groupby(["freeze_id", "period_bucket"], sort=False).head(25))
        comp_df = _agg_trades(trades_df, ["freeze_id", "period_bucket"])
        diff_rows = []
        for fid, g in comp_df.groupby("freeze_id"):
            pre = g[g["period_bucket"] == "2023_2025"]
            post = g[g["period_bucket"] == "2026"]
            if len(pre) == 1 and len(post) == 1:
                row = {"freeze_id": fid, "period_bucket": "diff_2026_minus_pre"}
                for col in g.columns:
                    if col not in ("freeze_id", "period_bucket"):
                        row[col] = float(post[col].iloc[0]) - float(pre[col].iloc[0])
                diff_rows.append(row)
        if diff_rows:
            comp_df = pd.concat([comp_df, pd.DataFrame(diff_rows)], ignore_index=True)
    else:
        qy_df = er_df = fail_df = comp_df = pd.DataFrame()

    qy_df.to_csv(out_dir / "audit_quarter_year.csv", index=False)
    er_df.to_csv(out_dir / "audit_exit_reasons.csv", index=False)
    fail_df.to_csv(out_dir / "audit_failure_cases.csv", index=False)
    comp_df.to_csv(out_dir / "audit_period_compare.csv", index=False)

    summary = {
        "evaluation_mode": "RETROSPECTIVE_POSTMORTEM",
        "holdout_role": "2026_postmortem_only",
        "frozen_path": str(frozen_path),
        "cache_dir": str(cache_dir),
        "years": years,
        "subjects": [str(e["freeze_id"]) for e in subjects],
        "all_parity_ok": len(parity_failures) == 0,
        "parity_failures": parity_failures,
        "total_trades_5bps": int(len(trades_df)),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    print(f"AUDIT complete: subjects={len(subjects)} trades={len(trades_df)} parity_ok={summary['all_parity_ok']}")
    for msg in parity_failures:
        print(f"PARITY FAIL: {msg}", file=sys.stderr)
    return 0 if summary["all_parity_ok"] else 2


def _build_variant_ob(name: str, ctx: dict, ob: np.ndarray, polarity: np.ndarray, cfg: dict):
    bull = _bull_mask(ob)
    raw_n = int(bull.sum())
    meta = {
        "variant": name, "diagnostic_only": int(name == "no_fee"), "fee_scale": 0.0 if name == "no_fee" else 1.0,
        "already_enabled": 0, "rule": "unchanged", "raw_bull_signals": raw_n,
        "kept_bull_signals": raw_n, "kept_pct": 100.0 if raw_n else np.nan, "warmup_na_signals": 0,
    }
    if name in ("baseline", "no_fee", *MECHANISM_VARIANTS):
        meta["rule"] = {
            "baseline": "frozen baseline",
            "no_fee": "fee_scale=0 (diagnostic only)",
            "wait_after_touch": "market entry next open after first limit touch",
            "close_reclaim": "market entry next open after a stop-safe retest closes beyond the limit",
            "tp2_at_2R": "final target set to 2R",
            "tp2_at_3R": "final target set to 3R",
            "single_exit_at_tp1": "exit full position at original TP1",
            "single_exit_at_tp2": "exit full position at original TP2",
            "exit_on_market_weakness": "exit at the open when the preceding benchmark trend opposes the position",
            "cost_budget_015R": "skip when fees plus fixed 5 bps per side exceed 0.15R",
        }[name]
        return ob, meta

    rel_valid = np.isfinite(ctx["sym_ret_20s"]) & np.isfinite(ctx["nb_ret_20s"][:, None])
    rel_pass = ctx["sym_ret_20s"] > ctx["nb_ret_20s"][:, None]
    mkt_pos = (ctx["mkt"][:, 0] > 0.0)[:, None]
    mkt_valid = np.isfinite(ctx["mkt"][:, 0])[:, None]
    sym_valid = np.isfinite(ctx["sym_ret_20s"])
    sym_pass = ctx["sym_ret_20s"] > 0.0
    br_valid = np.isfinite(ctx["breadth_chg5"])[:, None]
    br_pass = (ctx["breadth_chg5"] > 0.0)[:, None]
    disp_valid = np.isfinite(ctx["disp_ob_high_atr"])
    disp_pass = ctx["disp_ob_high_atr"] >= OB_DISP_ATR_MIN
    cp_valid = np.isfinite(ctx["close_pos"])
    cp_pass = ctx["close_pos"] >= CLOSE_POS_MIN
    cd_pass = ~ctx["in_cooldown"]
    lag_tag = f"lag={ctx['lag_s']}s"

    if name in ("rel_mom_20s", "rel_mom_and_market_exit"):
        valid, cond, meta["rule"] = rel_valid, rel_pass, f"sym_ret_{REL_MOM_SESSIONS}s > niftybees_ret_{REL_MOM_SESSIONS}s ({lag_tag})"
        if name == "rel_mom_and_market_exit":
            meta["rule"] += " with an exit at the open on adverse benchmark trend"
    elif name == "mkt_trend_on":
        if _cfg_mkt_trend_enabled(cfg):
            meta["already_enabled"] = 1
            meta["rule"] = "already enabled in config (unchanged)"
            return ob, meta
        valid, cond, meta["rule"] = mkt_valid, mkt_pos, "market[:,0] prior-session benchmark SMA trend > 0"
    elif name == "sym_trend_20s":
        valid, cond, meta["rule"] = sym_valid, sym_pass, f"sym_ret_{SYM_TREND_SESSIONS}s > 0 ({lag_tag})"
    elif name == "breadth_chg5_pos":
        valid, cond, meta["rule"] = br_valid, br_pass, f"breadth_chg_{BREADTH_CHG_SESSIONS}s > 0 (prior-session breadth)"
    elif name == "ob_disp_atr_025":
        valid, cond, meta["rule"] = disp_valid, disp_pass, f"(c - ob_high) / atr >= {OB_DISP_ATR_MIN}"
    elif name == "close_pos_070":
        valid, cond, meta["rule"] = cp_valid, cp_pass, f"(c - l) / (h - l) >= {CLOSE_POS_MIN}"
    elif name == "wide_bar_cooldown_3":
        valid, cond, meta["rule"] = np.ones_like(bull), cd_pass, f"no bar in prior {WIDE_BAR_COOLDOWN_BARS} bars with range/atr >= {WIDE_BAR_ATR_MULT}"
    else:
        raise ValueError(f"Unknown variant '{name}'. Valid: {ALL_VARIANTS}")

    valid_b = np.broadcast_to(valid, bull.shape)
    keep = np.broadcast_to(cond, bull.shape) & valid_b
    meta["warmup_na_signals"] = int((bull & ~valid_b).sum())
    ob_new = ob.copy()
    ob_new[bull & ~keep] &= np.int8(~1)
    kept_n = int((bull & keep).sum())
    meta["kept_bull_signals"] = kept_n
    meta["kept_pct"] = (100.0 * kept_n / raw_n) if raw_n else np.nan
    return ob_new, meta


def run_test(cli) -> int:
    cache_dir, out_dir, frozen_path = Path(cli.cache), Path(cli.out), Path(cli.frozen)
    out_dir.mkdir(parents=True, exist_ok=True)
    years = [int(y) for y in _split_list(cli.years, DEFAULT_YEARS)]
    bps_list = [float(b) for b in _split_list(cli.bps_list, ("5", "10"))]
    variants = _split_list(cli.variants, DEFAULT_VARIANTS)
    for vname in variants:
        if vname not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant '{vname}'. Valid: {ALL_VARIANTS}")
    if "baseline" not in variants:
        variants = ["baseline"] + variants

    subjects = _select_subjects(_load_manifest_entries(frozen_path), _split_list(cli.subjects, DEFAULT_SUBJECTS))
    needs_nb = any(v in ("rel_mom_20s", "rel_mom_and_market_exit") for v in variants)
    nb_path, nb_series = None, None
    if needs_nb:
        nb_path = _find_niftybees_csv(cli.niftybees_csv, cache_dir)
        nb_series = _load_niftybees_daily(nb_path)
        print(f"Loaded NIFTYBEES daily closes from {nb_path} ({len(nb_series[0])} sessions)")

    rows = []
    for entry in subjects:
        fid, tf, intraday, cfg = str(entry["freeze_id"]), str(entry["tf"]), bool(entry["intraday"]), entry["config"]
        p = config_to_param_array(cfg)
        for year in years:
            args, symbols = _load_cache_year(cache_dir, year, tf)
            prev_pack = _try_load_prev_year(cache_dir, year - 1, tf)
            ctx = _build_context(args, symbols, cfg, intraday, prev_pack=prev_pack, nb_series=nb_series)
            if ctx["nb_nonexact"] > 0:
                print(f"WARN: {fid} {year} used {ctx['nb_nonexact']} non-exact lagged NIFTYBEES dates (<= {MAX_NB_GAP_DAYS}d)")
            for vname in variants:
                if cfg["side_mode"] != 0 and vname not in ("baseline", "no_fee", *MECHANISM_VARIANTS):
                    continue
                changes = {}
                if vname == "tp2_at_2R" or vname == "tp2_at_3R":
                    changes["tp2"] = 2.0 if vname == "tp2_at_2R" else 3.0
                    if not cfg["tp1"] < changes["tp2"] < cfg["tp2"]:
                        continue
                elif vname == "single_exit_at_tp1":
                    changes["partial"] = 1.0
                elif vname == "single_exit_at_tp2":
                    if cfg["partial"] == 0:
                        continue
                    changes["partial"] = 0.0
                entry_policy = {"wait_after_touch": 1, "close_reclaim": 2}.get(vname, 0)
                active_params = config_to_param_array(cfg | changes) if changes else p
                ob_mod, meta = _build_variant_ob(vname, ctx, args[8], args[11], cfg)
                mod_args = args if ob_mod is args[8] else (*args[:8], ob_mod, *args[9:])
                for bps in bps_list:
                    values, _ = ije.simulate(
                        *mod_args, active_params, intraday, bps, meta["fee_scale"], None, entry_policy,
                        vname in ("exit_on_market_weakness", "rel_mom_and_market_exit"),
                        0.15 if vname == "cost_budget_015R" else 0.0,
                    )
                    m = dict(zip(METRIC_KEYS, values))
                    rows.append({
                        "freeze_id": fid, "tf": tf, "intraday": int(intraday), "year": year,
                        "bps": bps, "evaluation_mode": "RETROSPECTIVE_POSTMORTEM",
                        "holdout_role": "2026_postmortem_only", **meta, **m,
                        "nb_nonexact_sessions": ctx["nb_nonexact"],
                    })

    y_df = pd.DataFrame(rows)
    base_lookup = (y_df[y_df["variant"] == "baseline"]
                   .set_index(["freeze_id", "bps", "year"])["net_pct"].to_dict())
    y_df["delta_net_vs_base"] = [
        float(r.net_pct) - float(base_lookup[(r.freeze_id, r.bps, r.year)])
        for r in y_df.itertuples(index=False)
    ]
    y_df.to_csv(out_dir / "test_yearly.csv", index=False)

    sum_rows = []
    for (fid, vname, bps), g in y_df.groupby(["freeze_id", "variant", "bps"], sort=False):
        pre = g[g["year"].isin([2023, 2024, 2025])]
        y26 = g[g["year"] == 2026]
        pre_comp = float((np.prod(1.0 + pre["net_pct"].to_numpy(dtype=np.float64) / 100.0) - 1.0) * 100.0) if not pre.empty else np.nan
        pre_dds = pre["maxdd_pct"].to_numpy(dtype=np.float64)
        worst_pre_dd = float(pre_dds[np.argmax(np.abs(pre_dds))]) if pre_dds.size else np.nan
        sum_rows.append({
            "freeze_id": fid, "variant": vname, "bps": bps,
            "diagnostic_only": int(g["diagnostic_only"].iloc[0]),
            "already_enabled": int(g["already_enabled"].max()),
            "rule": str(g["rule"].iloc[0]),
            "evaluation_mode": "RETROSPECTIVE_POSTMORTEM",
            "pre_comp_net_pct": pre_comp,
            "pre_sum_net_pct": float(pre["net_pct"].sum()) if not pre.empty else np.nan,
            "pre_mean_net_pct": _nanmean(pre["net_pct"]),
            "pre_worst_year_dd_pct": worst_pre_dd,
            "pre_trades": int(pre["trades"].sum()) if not pre.empty else 0,
            "y2026_net_pct": float(y26["net_pct"].iloc[0]) if not y26.empty else np.nan,
            "y2026_delta_vs_base": float(y26["delta_net_vs_base"].iloc[0]) if not y26.empty else np.nan,
            "y2026_maxdd_pct": float(y26["maxdd_pct"].iloc[0]) if not y26.empty else np.nan,
            "y2026_trades": int(y26["trades"].iloc[0]) if not y26.empty else 0,
            "y2026_win_pct": float(y26["win_pct"].iloc[0]) if not y26.empty else np.nan,
            "y2026_pf": float(y26["profit_factor"].iloc[0]) if not y26.empty else np.nan,
            "kept_pct_mean": _nanmean(g["kept_pct"]),
            "warmup_na_signals_total": int(g["warmup_na_signals"].sum()),
        })
    s_df = pd.DataFrame(sum_rows)
    base_pre = s_df[s_df["variant"] == "baseline"].set_index(["freeze_id", "bps"])
    s_df["pre_comp_delta_vs_base"] = [
        float(r.pre_comp_net_pct) - float(base_pre.loc[(r.freeze_id, r.bps), "pre_comp_net_pct"])
        for r in s_df.itertuples(index=False)
    ]
    s_df["pre_trade_retention_pct"] = [
        (100.0 * r.pre_trades / bt) if (bt := float(base_pre.loc[(r.freeze_id, r.bps), "pre_trades"])) > 0 else np.nan
        for r in s_df.itertuples(index=False)
    ]
    s_df.to_csv(out_dir / "test_summary.csv", index=False)

    meta_out = {
        "evaluation_mode": "RETROSPECTIVE_POSTMORTEM",
        "holdout_role": "2026_postmortem_only",
        "subjects": [str(e["freeze_id"]) for e in subjects],
        "variants": variants, "years": years, "bps_list": bps_list,
        "niftybees_csv": str(nb_path) if nb_path else None,
        "constants": {
            "REL_MOM_SESSIONS": REL_MOM_SESSIONS, "SYM_TREND_SESSIONS": SYM_TREND_SESSIONS,
            "BREADTH_CHG_SESSIONS": BREADTH_CHG_SESSIONS, "OB_DISP_ATR_MIN": OB_DISP_ATR_MIN,
            "CLOSE_POS_MIN": CLOSE_POS_MIN, "WIDE_BAR_ATR_MULT": WIDE_BAR_ATR_MULT,
            "WIDE_BAR_COOLDOWN_BARS": WIDE_BAR_COOLDOWN_BARS,
        },
    }
    (out_dir / "test_summary.json").write_text(json.dumps(meta_out, indent=2, default=_json_default), encoding="utf-8")
    print(f"TEST complete (RETROSPECTIVE_POSTMORTEM): {len(s_df)} summary rows -> {out_dir / 'test_summary.csv'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache", default="output/indian_joint/cache")
    common.add_argument("--out", default="output/indian_ob_craft")
    common.add_argument("--frozen", default="output/indian_joint/frozen.json")
    common.add_argument("--years", action="append", help="Comma-separated or repeated years (default 2023-2026)")
    common.add_argument("--subjects", action="append", help="Comma-separated or repeated freeze_id selectors")
    common.add_argument("--niftybees-csv", default=None, help="Local NIFTYBEES hourly CSV path (no fetch)")

    parser = argparse.ArgumentParser(description="NSE order-block loss attribution and retrospective filter test.")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("audit", parents=[common], help="Audit 2023-2026 parity, fees, slippage, exits, and failures.")
    p_test = sub.add_parser("test", parents=[common], help="Run narrow retrospective causal-filter variants.")
    p_test.add_argument("--variants", action="append", help=f"Comma-separated or repeated variants from {ALL_VARIANTS}")
    p_test.add_argument("--bps-list", action="append", help="Comma-separated or repeated bps costs (default 5,10)")
    return parser


def main(argv=None) -> int:
    cli = build_parser().parse_args(argv)
    return run_audit(cli) if cli.stage == "audit" else run_test(cli)


if __name__ == "__main__":
    raise SystemExit(main())
