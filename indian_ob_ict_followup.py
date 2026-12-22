#!/usr/bin/env python3
"""Final ICT follow-up: weekly bias fix on 1d OBs + rel_mom/adverse-exit sensitivity."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

import indian_joint_engine as ije
import indian_ob_loss_craft as ilc
from indian_ob_joint import config_to_param_array

CACHE_DIR = Path("output/indian_joint/cache")
FROZEN_PATH = Path("output/indian_joint/frozen.json")
SCORECARD_PATH = Path("output/indian_joint/finalist_scorecard.csv")
NB_CSV = Path("indian_data/hourly_1h/NIFTYBEES.csv")
OUT_DIR = Path("output/indian_ob_craft/ict_books")
SUBJECTS, YEARS, BPS_LIST = ("b64ca02c", "ea6ac8df"), (2023, 2024, 2025, 2026), (5.0, 10.0)
MIN_WEEK_SESS, TRADE_THR = 3, 15
EXECUTED_CMD = "python -u indian_ob_ict_followup.py"


def _monday_ids(dates_i: np.ndarray) -> np.ndarray:
    u = np.unique(dates_i)
    w = np.array([
        (d := dt.date(int(v) // 10000, (int(v) // 100) % 100, int(v) % 100)).toordinal() - d.weekday()
        for v in u
    ], dtype=np.int64)
    return w[np.searchsorted(u, dates_i)]


def compute_weekly_bias(h, l, dates, prev_pack=None, symbols=None, min_sess: int = MIN_WEEK_SESS) -> dict[str, np.ndarray]:
    """Two latest completed Monday-start exchange weeks HH+HL (long) / LH+LL (short)."""
    cur_d = ilc._to_ymd_int(dates)
    cur_h, cur_l = np.asarray(h, dtype=np.float64), np.asarray(l, dtype=np.float64)
    t_len, n_sym = cur_h.shape
    if prev_pack is not None and symbols is not None:
        p_args, p_syms = prev_pack
        p_d = ilc._to_ymd_int(p_args[16])
        keep = np.flatnonzero(p_d < cur_d[0])
        if keep.size:
            smap = {s: i for i, s in enumerate(p_syms)}
            ph, pl = np.full((keep.size, n_sym), np.nan), np.full((keep.size, n_sym), np.nan)
            src_h, src_l = np.asarray(p_args[1], dtype=np.float64), np.asarray(p_args[2], dtype=np.float64)
            for j, sym in enumerate(symbols):
                pj = smap.get(sym)
                if pj is not None:
                    ph[:, j], pl[:, j] = src_h[keep, pj], src_l[keep, pj]
            all_d, all_h, all_l = np.concatenate([p_d[keep], cur_d]), np.vstack([ph, cur_h]), np.vstack([pl, cur_l])
        else:
            all_d, all_h, all_l = cur_d, cur_h, cur_l
    else:
        all_d, all_h, all_l = cur_d, cur_h, cur_l

    all_w, cur_w = _monday_ids(all_d), _monday_ids(cur_d)
    uniq_w = np.unique(all_w)
    n_w = uniq_w.size
    w_hi, w_lo = np.full((n_w, n_sym), np.nan), np.full((n_w, n_sym), np.nan)
    w_ok = np.zeros((n_w, n_sym), dtype=bool)
    valid = np.isfinite(all_h) & np.isfinite(all_l)
    for wi, w in enumerate(uniq_w):
        rows = np.flatnonzero(all_w == w)
        vw = valid[rows]
        hi_w = np.where(vw, all_h[rows], -np.inf).max(axis=0)
        lo_w = np.where(vw, all_l[rows], np.inf).min(axis=0)
        ok = (vw.sum(axis=0) >= min_sess) & np.isfinite(hi_w) & np.isfinite(lo_w)
        w_ok[wi], w_hi[wi, ok], w_lo[wi, ok] = ok, hi_w[ok], lo_w[ok]

    kl, ks, rdy = [np.zeros((t_len, n_sym), dtype=bool) for _ in range(3)]
    prev_bar_in_last_wk = np.zeros(t_len, dtype=bool)
    for w in np.unique(cur_w):
        pos = int(np.searchsorted(uniq_w, w))
        if pos < 2:
            continue
        i1, i2 = pos - 1, pos - 2
        rk = w_ok[i1] & w_ok[i2]
        rows = np.flatnonzero(cur_w == w)
        rdy[rows] = rk
        kl[rows] = rk & (w_hi[i1] > w_hi[i2]) & (w_lo[i1] > w_lo[i2])
        ks[rows] = rk & (w_hi[i1] < w_hi[i2]) & (w_lo[i1] < w_lo[i2])
        prev_bar_in_last_wk[rows] = np.array([
            (r > 0 and cur_w[r - 1] == uniq_w[i1]) for r in rows
        ], dtype=bool)
    return {
        "keep_long": kl, "keep_short": ks, "ready_long": rdy, "ready_short": rdy,
        "prev_bar_in_last_wk": prev_bar_in_last_wk,
    }


def _apply_mask(ob, kl, ks, rl, rs, univ_n: int, allow_long: bool, allow_short: bool):
    ob_raw = np.asarray(ob, dtype=np.int8)
    ob_new = ob_raw.copy()
    bull, bear = (ob_raw & np.int8(1)) != 0, (ob_raw & np.int8(2)) != 0
    ob_new[bull & ~kl] = np.bitwise_and(ob_new[bull & ~kl], np.int8(-2))
    ob_new[bear & ~ks] = np.bitwise_and(ob_new[bear & ~ks], np.int8(-3))
    if np.any((ob_new & ~ob_raw) != 0):
        raise RuntimeError("Mask illegally set a new OB bit.")
    bu, beu = bull[:, :univ_n], bear[:, :univ_n]
    kbu, ksu = ((ob_new[:, :univ_n] & np.int8(1)) != 0), ((ob_new[:, :univ_n] & np.int8(2)) != 0)
    raw_e = (int(bu.sum()) if allow_long else 0) + (int(beu.sum()) if allow_short else 0)
    kept_e = (int(kbu.sum()) if allow_long else 0) + (int(ksu.sum()) if allow_short else 0)
    na_e = (int((bu & ~rl[:, :univ_n]).sum()) if allow_long else 0) + (int((beu & ~rs[:, :univ_n]).sum()) if allow_short else 0)
    return ob_new, {
        "raw_eligible_signals": raw_e, "kept_eligible_signals": kept_e,
        "kept_eligible_pct": (100.0 * kept_e / raw_e) if raw_e else np.nan,
        "warmup_na_eligible": na_e,
    }


def _run_sim(args, p, bps: float, ob_mod=None, adv_sess: int = 0) -> dict[str, float]:
    sim_args = args if ob_mod is None else (*args[:8], ob_mod, *args[9:])
    vals, _ = ije.simulate(*sim_args, p, False, float(bps), 1.0, None, 0, int(adv_sess), 0.0)
    return dict(zip(ilc.METRIC_KEYS, (float(v) for v in vals)))


def _causal_tests(args_24, syms_24, prev_23) -> list[str]:
    # 1) Synthetic check: <3-session week rejected; year-boundary Mon-start week merged; HH+HL long / LH+LL short.
    sd = np.array([20241216, 20241217, 20241218, 20241223, 20241224,
                   20241230, 20241231, 20250102, 20250106, 20250107, 20250108, 20250113])
    sh = np.array([10., 11., 10.5, 12., 12.5, 12., 13., 13.5, 14., 14.5, 15., 99.])
    sl = np.array([8., 8.5, 9., 9., 9.5, 9.5, 10., 10.5, 11., 11.5, 12., 1.])
    sres = compute_weekly_bias(sh[:, None], sl[:, None], sd, min_sess=3)
    assert not sres["ready_long"][5, 0] and not sres["ready_long"][8, 0], "2-session week Dec 23-24 must fail >=3-session check"
    assert sres["ready_long"][11, 0] and sres["keep_long"][11, 0] and not sres["keep_short"][11, 0], "Dec30-Jan02 merged week HH+HL failed"
    # 2) Real-cache mutation test: corrupt a future week and verify all rows through that week's end stay identical.
    d24 = ilc._to_ymd_int(args_24[16])
    w24 = _monday_ids(d24)
    uw = np.unique(w24)
    target_w = uw[len(uw) // 2]
    idx = np.flatnonzero(w24 == target_w)
    m_start, m_end = int(idx[0]), int(idx[-1]) + 1
    base = compute_weekly_bias(args_24[1], args_24[2], args_24[16], prev_23, syms_24)
    hm, lm = np.asarray(args_24[1], float).copy(), np.asarray(args_24[2], float).copy()
    hm[m_start:] *= 1.73
    lm[m_start:] *= 0.41
    mut = compute_weekly_bias(hm, lm, args_24[16], prev_23, syms_24)
    for k in ("keep_long", "keep_short", "ready_long", "ready_short"):
        assert np.array_equal(base[k][:m_end], mut[k][:m_end]), f"Causal leak in {k} up to week end {m_end}"
    return [
        "synthetic_min3_and_year_boundary: PASS (Dec 23-24 2s rejected; Dec 30-Jan 02 merged + Jan 06-08 HH+HL=True)",
        f"real_2024_future_week_mutation: PASS (mutated week {target_w} [{m_start}:{m_end}] & after; mask[:{m_end}] identical)",
    ]


def _fmt(v, pct=False, signed=False):
    if v is None or not math.isfinite(float(v)):
        return "n/a"
    f = float(v)
    return f"{f:+.2f}%" if (pct and signed) else (f"{f:.2f}%" if pct else f"{f:.2f}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = ilc._load_manifest_entries(FROZEN_PATH)
    subjects = ilc._select_subjects(entries, list(SUBJECTS))
    scorecard = pd.read_csv(SCORECARD_PATH).set_index("freeze_id")
    nb_series = ilc._load_niftybees_daily(NB_CSV)
    data = {y: ilc._load_cache_year(CACHE_DIR, y, "1d") for y in YEARS}
    prev_map = {y: ilc._try_load_prev_year(CACHE_DIR, y - 1, "1d") for y in YEARS}
    assert prev_map[2023] is None, "Expected 2022 cache absent for warmup disclosure"
    causal_msgs = _causal_tests(data[2024][0], data[2024][1], prev_map[2024])
    for msg in causal_msgs:
        print(f"[CAUSAL] {msg}")

    rows, parity_errs, max_diff = [], [], 0.0
    for entry in subjects:
        fid, cfg = str(entry["freeze_id"]), dict(entry["config"])
        subj, univ, p = str(entry["config_hash"])[:8], int(cfg["universe"]), config_to_param_array(cfg)
        allow_l, allow_s = int(cfg["side_mode"]) in (0, 2), False
        for y in YEARS:
            args, syms = data[y]
            ob_raw, split = np.asarray(args[8], np.int8), ("discovery" if y in (2023, 2024) else "previously_seen_check")
            univ_eff = min(univ, ob_raw.shape[1])
            _, base_cov = _apply_mask(ob_raw, np.ones_like(ob_raw, bool), np.ones_like(ob_raw, bool),
                                      np.ones_like(ob_raw, bool), np.ones_like(ob_raw, bool), univ_eff, allow_l, allow_s)
            wb = compute_weekly_bias(args[1], args[2], args[16], prev_map[y], syms)
            ob_wb, wb_cov = _apply_mask(ob_raw, wb["keep_long"], wb["keep_short"],
                                        wb["ready_long"], wb["ready_short"], univ_eff, allow_l, allow_s)
            ovl_elig = int((((ob_raw[:, :univ_eff] & np.int8(1)) != 0) & wb["prev_bar_in_last_wk"][:, None]).sum())

            def _emit(exp, vname, mode, cov, m, adv=0, nb_ne=0, ovl=0, pok=1):
                rows.append({
                    "experiment": exp, "subject": subj, "freeze_id": fid, "tf": "1d", "year": y, "split": split,
                    "bps": bps, "variant": vname, "eval_mode": mode, "adverse_market_sessions": adv, **cov,
                    "trades": int(round(m["trades"])), "trades_ge_15": int(round(m["trades"]) >= TRADE_THR),
                    "net_pct": m["net_pct"], "maxdd_pct": m["maxdd_pct"], "win_pct": m["win_pct"],
                    "profit_factor": m["profit_factor"], "fees": m["fees"], "sharpe": m["sharpe"],
                    "long_n": int(round(m["long_n"])), "short_n": int(round(m["short_n"])),
                    "nb_nonexact_sessions": nb_ne, "ob_prev1_in_last_wk_elig": ovl, "parity_ok": pok,
                })

            for bps in BPS_LIST:
                mb = _run_sim(args, p, bps)
                sc = scorecard.loc[fid]
                ref_r = float(sc[f"return_{y}"]) if y <= 2024 and bps == 5.0 else (float(sc[f"return_{y}_{int(bps)}bps"]) if y >= 2025 else np.nan)
                ref_t = int(entry["discovery_summary"][f"trades_{y}"]) if y <= 2024 and bps == 5.0 else (int(sc[f"trades_{y}"]) if y >= 2025 else -1)
                ok = 1
                if math.isfinite(ref_r):
                    diff = abs(mb["net_pct"] - ref_r)
                    max_diff = max(max_diff, diff)
                    if diff > 1e-5 or int(round(mb["trades"])) != ref_t:
                        ok = 0
                        parity_errs.append(f"{subj}.{y}.{bps:.0f}bps: ret {mb['net_pct']:.6f} vs {ref_r:.6f}, t {mb['trades']} vs {ref_t}")
                _emit("weekly_bias", "baseline", "baseline_repro", base_cov, mb, pok=ok)
                _emit("weekly_bias", "weekly_bias", "followup_fixed", wb_cov, _run_sim(args, p, bps, ob_wb), ovl=ovl_elig)

            if subj == "b64ca02c":
                ctx = ilc._build_context(args, syms, cfg, False, prev_pack=prev_map[y], nb_series=nb_series)
                ob_rel, _ = ilc._build_variant_ob("rel_mom_20s", ctx, args[8], args[11], cfg)
                rel_keep = ((ob_rel[:, :univ_eff] & np.int8(1)) != 0)
                rel_rdy = np.isfinite(ctx["sym_ret_20s"]) & np.isfinite(ctx["nb_ret_20s"][:, None])
                rel_cov = {
                    "raw_eligible_signals": base_cov["raw_eligible_signals"],
                    "kept_eligible_signals": int(rel_keep.sum()),
                    "kept_eligible_pct": 100.0 * int(rel_keep.sum()) / base_cov["raw_eligible_signals"],
                    "warmup_na_eligible": int((((ob_raw[:, :univ_eff] & np.int8(1)) != 0) & ~rel_rdy[:, :univ_eff]).sum()),
                }
                for adv_s in (1, 2):
                    for bps in BPS_LIST:
                        _emit("rel_mom_adv_exit_sensitivity", f"rel_mom_20s_adv_exit_{adv_s}s", "retrospective",
                              rel_cov, _run_sim(args, p, bps, ob_rel, adv_s), adv=adv_s, nb_ne=int(ctx["nb_nonexact"]))

    df = pd.DataFrame(rows)
    base_lu = df[df["variant"] == "baseline"].set_index(["subject", "year", "bps"])["net_pct"].to_dict()
    df["delta_net_vs_base"] = [float(r.net_pct) - float(base_lu[(r.subject, r.year, r.bps)]) for r in df.itertuples(index=False)]
    df.to_csv(OUT_DIR / "followup.csv", index=False)

    def _tbl(sub_df):
        out = ["| Subject | Variant | Bps | Kept% (k/raw) | Warmup NA | 2023 (t) | 2024 (t) | 2025 (t) | 2026 (t) | 4y Comp | Worst DD | All+ | >=15/yr |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"]
        for (subj, vname, bps), g in sub_df.groupby(["subject", "variant", "bps"], sort=False):
            gy = g.set_index("year")
            comp = (np.prod(1.0 + gy["net_pct"].to_numpy() / 100.0) - 1.0) * 100.0
            dd = float(gy["maxdd_pct"].max())
            allp = "Yes" if (gy["net_pct"] > 0).all() else "No"
            tok = "Yes" if (gy["trades"] >= TRADE_THR).all() else "THIN"
            kr, kt, na = int(gy["raw_eligible_signals"].sum()), int(gy["kept_eligible_signals"].sum()), int(gy["warmup_na_eligible"].sum())
            kp = 100.0 * kt / kr if kr else np.nan
            out.append(f"| `{subj}` | `{vname}` | {bps:.0f} | {_fmt(kp, True)} ({kt}/{kr}) | {na} | "
                       f"{_fmt(gy.loc[2023, 'net_pct'], True, True)} ({int(gy.loc[2023, 'trades'])}) | "
                       f"{_fmt(gy.loc[2024, 'net_pct'], True, True)} ({int(gy.loc[2024, 'trades'])}) | "
                       f"{_fmt(gy.loc[2025, 'net_pct'], True, True)} ({int(gy.loc[2025, 'trades'])}) | "
                       f"{_fmt(gy.loc[2026, 'net_pct'], True, True)} ({int(gy.loc[2026, 'trades'])}) | "
                       f"{_fmt(comp, True, True)} | {_fmt(dd, True)} | {allp} | {tok} |")
        return out

    ovl_tot = df[df["variant"] == "weekly_bias"].drop_duplicates(["subject", "year"]).groupby("subject")["ob_prev1_in_last_wk_elig"].sum().to_dict()
    nb_ne_tot = int(df[df["experiment"] == "rel_mom_adv_exit_sensitivity"].drop_duplicates(["year"])["nb_nonexact_sessions"].sum())
    md = [
        "# NSE ICT Study — Final Follow-Up Report", "",
        "> **Evaluation Status:** `2023`/`2024` are **discovery** years; `2025`/`2026` are **previously seen historical checks** (no independent holdout). "
        "The `rel_mom_20s` + adverse-exit sensitivity is **retrospective**. All runs use full NSE delivery fees (`fee_scale=1.0`).", "",
        "## Method & Disclosures",
        "- **Weekly bias fix (`ICT Daily Bias PDF Download.pdf`, pp. 1–4):** Replaces the mutually exclusive prior-day HH+HL proxy on `1d` OBs with the **two latest completed Monday-start exchange weeks** strictly before the signal bar's week (never including current-week bars). Long keeps `w_high[-1] > w_high[-2] & w_low[-1] > w_low[-2]`; short mirrors LH+LL. Per stock, each of the two completed weeks requires `>= 3` recorded sessions (`finite h & l`). Ticker-aligned prior-year cache warms up 2024–2026 (including year-boundary Monday-start weeks).",
        "- **Warmup & overlap disclosure:** `2022` cache is absent, so `2023` starts cold (recorded in `warmup_na_eligible`). On the first session of a new week (typically Monday), the prior daily bar (`i-1`) is the final session of the latest completed week (`prev_bar_in_last_wk`); eligible raw bull signals with that overlap sum to "
        f"`b64ca02c={ovl_tot.get('b64ca02c', 0)}`, `ea6ac8df={ovl_tot.get('ea6ac8df', 0)}` across 2023–2026.",
        f"- **Retrospective sensitivity:** Reuses `indian_ob_loss_craft` (`_build_context`, `_build_variant_ob('rel_mom_20s')`, `_load_niftybees_daily` on `{NB_CSV.as_posix()}`, `_try_load_prev_year`) with `indian_joint_engine.simulate(..., 0, 1 or 2, 0.0)`. Non-exact lagged NIFTYBEES sessions across 2023–2026: `{nb_ne_tot}`.",
        f"- **Audit & causality:** Baseline parity vs `finalist_scorecard.csv` / `frozen.json`: `{'PASS' if not parity_errs else 'FAIL'}` (12/12 referenced rows; max `|ret_diff| = {max_diff:.2e}` pp). " + " | ".join(causal_msgs),
        "", "## Weekly Bias vs Baseline (`1d`, >=15 trades/yr)", "", *_tbl(df[df["experiment"] == "weekly_bias"]),
        "", "## Retrospective Sensitivity: `rel_mom_20s` + Adverse Exit 1s vs 2s (`b64ca02c`)", "",
        *_tbl(df[(df["subject"] == "b64ca02c") & (df["variant"].isin(["baseline", "rel_mom_20s_adv_exit_1s", "rel_mom_20s_adv_exit_2s"]))]),
        "", "## Exact Executed Command & Outputs", "", "```powershell", EXECUTED_CMD, "```", "",
        "- [followup.csv](followup.csv) — full year x bps x subject x variant results and coverage",
        "- [followup.md](followup.md) — this summary", "",
    ]
    (OUT_DIR / "followup.md").write_text("\n".join(md), encoding="utf-8")
    print(f"DONE rows={len(df)} parity_ok={not parity_errs} max_diff={max_diff:.2e} -> {OUT_DIR / 'followup.csv'}")
    if parity_errs:
        raise RuntimeError("; ".join(parity_errs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
