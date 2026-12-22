#!/usr/bin/env python3
"""Blind 2017-2021 historical test of the frozen weekly shortlist setups.

Uses daily (1d) NSE candles fetched into indian_data/daily_1d (2016 warm-up +
2017-2021 test years), aggregated to Monday-anchored weekly (1w) bars without
crossing calendar year boundaries, and evaluates via the exact same
PanelContext, indian_ict_wide_signals, and indian_joint_engine primitives.

Disclosure:
- AMFI cap.csv only covers 2023-2026. No historical AMFI size labels are
  fabricated for 2017-2021, so cap_mid and cap_unmapped are tested as
  all_ordinary_equity proxies and clearly flagged.
- Survivorship bias applies because instruments_filtered.csv is a current NSE
  snapshot (stocks delisted between 2016 and 2022 are absent).
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import indian_ict_wide_run as wr
import indian_ict_wide_signals as ws

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "indian_data"
DAILY_DIR = DATA_DIR / "daily_1d"
INSTRUMENTS_CSV = DATA_DIR / "instruments_filtered.csv"
MANIFEST_PATH = ROOT / "output" / "indian_ict_overnight" / "category_stress" / "selection_manifest.json"
OUT_DIR = ROOT / "output" / "indian_ict_overnight" / "shortlist_2017_2021"

TEST_YEARS = (2017, 2018, 2019, 2020, 2021)
COSTS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0)
BENCHMARK_SYMBOL = "NIFTYBEES"

# Exact frozen weekly configs from selection_manifest.json
RUN_SPECS = [
    ("rs_nifty_proxy", "liq_50cr_plus", "rs_nifty_proxy|liq_50cr_plus", "exact_causal_cohort"),
    ("fvg_retest", "hist_new_or_limited", "fvg_retest|hist_new_or_limited", "exact_causal_cohort"),
    ("rs_nifty_proxy", "all_ordinary_equity", "rs_nifty_proxy|cap_unmapped", "pooled_proxy_no_2017_2021_amfi"),
    ("breaker_block", "all_ordinary_equity", "breaker_block|cap_unmapped", "pooled_proxy_no_2017_2021_amfi"),
    ("ctrl_range_breakout_pullback", "all_ordinary_equity", "ctrl_range_breakout_pullback|cap_mid", "pooled_proxy_no_2017_2021_amfi"),
    ("fvg_retest", "all_ordinary_equity", "fvg_retest|all_ordinary_equity", "pooled_reference"),
    ("ctrl_raw_ob", "all_ordinary_equity", "ctrl_raw_ob|all_ordinary_equity", "pooled_control"),
]


def _date_to_int(s: str) -> int:
    # "2016-01-04T..." -> 20160104
    return int(s[0:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


def _int_to_monday_key(d_int: int) -> Tuple[int, int, int]:
    y = d_int // 10000
    m = (d_int // 100) % 100
    day = d_int % 100
    d = dt.date(y, m, day)
    iso = d.isocalendar()
    # Anchor to calendar year so weekly bars never cross calendar year boundaries
    return (y, iso.week if not (m == 1 and iso.week >= 52) else 0, 1 if (m == 12 and iso.week == 1) else 0)


def _load_raw_daily() -> Tuple[List[str], List[str], List[str], np.ndarray, Dict[str, Dict[int, Tuple[float, float, float, float, float]]]]:
    inst_meta: Dict[str, Tuple[str, str]] = {}
    with INSTRUMENTS_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sym = r["trading_symbol"].strip()
            inst_meta[sym] = (r.get("isin", "").strip(), r.get("security_type", "").strip())

    all_dates_set = set()
    raw_by_sym: Dict[str, Dict[int, Tuple[float, float, float, float, float]]] = {}

    for csv_path in sorted(DAILY_DIR.glob("*.csv")):
        sym = csv_path.stem
        rows_map: Dict[int, Tuple[float, float, float, float, float]] = {}
        with csv_path.open(encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                continue
            for r in reader:
                if len(r) < 6:
                    continue
                try:
                    d_int = _date_to_int(r[0])
                    o = float(r[1])
                    h = float(r[2])
                    l = float(r[3])
                    c = float(r[4])
                    v = float(r[5])
                except ValueError:
                    continue
                if not (o > 0 and h > 0 and l > 0 and c > 0 and h >= l and math.isfinite(c)):
                    continue
                rows_map[d_int] = (o, h, l, c, v)
                all_dates_set.add(d_int)
        if rows_map:
            raw_by_sym[sym] = rows_map

    all_dates = np.array(sorted(all_dates_set), dtype=np.int32)
    symbols = sorted(raw_by_sym.keys())
    isins = [inst_meta.get(s, ("", ""))[0] for s in symbols]
    secs = [inst_meta.get(s, ("", ""))[1] for s in symbols]
    return symbols, isins, secs, all_dates, raw_by_sym


def _build_weekly_panel_for_year(
    year: int,
    symbols: List[str],
    isins: List[str],
    secs: List[str],
    all_dates: np.ndarray,
    raw_by_sym: Dict[str, Dict[int, Tuple[float, float, float, float, float]]],
) -> Dict[str, Any]:
    # Include year-1 as warm-up and year as trade year (matching PanelContext contract)
    keep_mask = (all_dates >= (year - 1) * 10000 + 101) & (all_dates <= year * 10000 + 1231)
    daily_dates = all_dates[keep_mask]
    prior_dates = all_dates[(all_dates >= (year - 1) * 10000 + 101) & (all_dates <= (year - 1) * 10000 + 1231)]
    before_dates_set = set(int(d) for d in all_dates if d < (year - 1) * 10000 + 101)

    # Group daily dates into Monday-anchored weekly buckets (never crossing calendar year)
    buckets: List[List[int]] = []
    cur_key = None
    for d in daily_dates:
        d_i = int(d)
        wk_key = _int_to_monday_key(d_i)
        if wk_key != cur_key:
            buckets.append([d_i])
            cur_key = wk_key
        else:
            buckets[-1].append(d_i)

    week_dates = np.array([b[0] for b in buckets], dtype=np.int32)
    t_full = len(buckets)
    n_sym = len(symbols)
    trade_start = int(np.searchsorted(week_dates, year * 10000 + 101))

    o = np.full((t_full, n_sym), np.nan, dtype=np.float32)
    h = np.full((t_full, n_sym), np.nan, dtype=np.float32)
    l = np.full((t_full, n_sym), np.nan, dtype=np.float32)
    c = np.full((t_full, n_sym), np.nan, dtype=np.float32)
    v = np.full((t_full, n_sym), np.nan, dtype=np.float32)
    age = np.zeros((t_full, n_sym), dtype=np.float32)
    prior_days = np.zeros(n_sym, dtype=np.float64)
    prior_turnover = np.full(n_sym, np.nan, dtype=np.float64)

    prior_dates_int = [int(d) for d in prior_dates]

    for j, sym in enumerate(symbols):
        smap = raw_by_sym[sym]
        # Strictly prior calendar year stats
        tvs = []
        for pd_i in prior_dates_int:
            row = smap.get(pd_i)
            if row is not None:
                ro, rh, rl, rc, rv = row
                tvs.append(((rh + rl + rc) / 3.0) * rv)
        prior_days[j] = float(len(tvs))
        if tvs:
            prior_turnover[j] = float(np.median(tvs))

        # Running count of completed daily sessions strictly before each week's start
        obs_before = sum(1 for d_i in smap.keys() if d_i in before_dates_set)
        for t, b_days in enumerate(buckets):
            age[t, j] = float(obs_before)
            first_row = None
            last_row = None
            wk_h = -1.0
            wk_l = 1e30
            wk_v = 0.0
            cnt = 0
            for d_i in b_days:
                row = smap.get(d_i)
                if row is not None:
                    ro, rh, rl, rc, rv = row
                    if first_row is None:
                        first_row = row
                    last_row = row
                    if rh > wk_h:
                        wk_h = rh
                    if rl < wk_l:
                        wk_l = rl
                    wk_v += rv
                    cnt += 1
            if cnt > 0 and first_row is not None and last_row is not None:
                o[t, j] = first_row[0]
                h[t, j] = wk_h
                l[t, j] = wk_l
                c[t, j] = last_row[3]
                v[t, j] = wk_v
                obs_before += cnt

    bench_idx = symbols.index(BENCHMARK_SYMBOL)
    bench_o = o[:, bench_idx].copy()
    bench_h = h[:, bench_idx].copy()
    bench_l = l[:, bench_idx].copy()
    bench_c = c[:, bench_idx].copy()

    return {
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "age": age,
        "dates": week_dates,
        "minutes": np.full(t_full, 555, dtype=np.int32),
        "trade_start": trade_start,
        "symbols": np.array(symbols, dtype=object),
        "isin": np.array(isins, dtype=object),
        "security": np.array(secs, dtype=object),
        "prior_turnover": prior_turnover,
        "prior_days": prior_days,
        "bench_o": bench_o,
        "bench_h": bench_h,
        "bench_l": bench_l,
        "bench_c": bench_c,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Map (strategy) -> exact frozen config entry (prefer primary_top2)
    entry_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for e in manifest["entries"]:
        if e.get("tf") == "1w":
            entry_by_key[(e["strategy"], e["category"])] = e

    # Fallback lookup by strategy name for pooled proxy runs
    entry_by_strat: Dict[str, Dict[str, Any]] = {}
    for (st, cat), e in entry_by_key.items():
        entry_by_strat.setdefault(st, e)

    print("Loading 2016-2021 daily CSVs from indian_data/daily_1d ...", flush=True)
    symbols, isins, secs, all_dates, raw_by_sym = _load_raw_daily()
    print(f"Loaded {len(symbols)} symbols, {len(all_dates)} unique trading dates ({all_dates[0]}..{all_dates[-1]}).", flush=True)

    engine_mod = importlib.import_module("indian_joint_engine")
    wr._warmup_engine(engine_mod)

    rows_out: List[Dict[str, Any]] = []
    bench_summary: List[Dict[str, Any]] = []

    for year in TEST_YEARS:
        print(f"\n=== Building weekly panel for {year} (warm-up {year-1}) ===", flush=True)
        panel = _build_weekly_panel_for_year(year, symbols, isins, secs, all_dates, raw_by_sym)
        ctx = wr.PanelContext(
            year=year,
            tf="1w",
            panel=panel,
            signals_mod=ws,
            cap_map={},
            cap_available=False,
            ind_map={},
            ind_available=False,
        )
        bench_summary.append({
            "year": year,
            "bench_ret_pct": round(float(ctx.bench_ret_pct), 2),
            "bench_dd_pct": round(float(ctx.bench_max_dd_pct), 2),
            "t_trade": ctx.t_trade,
            "n_ord": len(ctx.cohorts["all_ordinary_equity"].indices),
            "n_liq50": len(ctx.cohorts["liq_50cr_plus"].indices),
            "n_hist_lt200": len(ctx.cohorts["hist_new_or_limited"].indices),
        })
        print(f"  bench={bench_summary[-1]}", flush=True)

        # Cache PreparedSignal per (strategy, profile)
        sig_cache: Dict[Tuple[str, int], Any] = {}
        for strat, category, label, note in RUN_SPECS:
            entry = entry_by_key.get((strat, category)) or entry_by_strat[strat]
            params = dict(entry["params"])
            entry_policy = int(entry["entry_policy"])
            participation = float(entry["participation"])
            profile = int(entry["profile"])

            skey = (strat, profile)
            if skey not in sig_cache:
                sig_cache[skey] = ctx.build_signal(ws, strat, profile)
            psig = sig_cache[skey]

            sp = ctx.cohorts[category]
            idx = sp.indices
            n_coh = int(idx.shape[0])
            cohort_base = ctx.get_cohort_base(category, 512.0)

            if category == "all_ordinary_equity" and n_coh == ctx.n_sym:
                sig_slice = {
                    "ob": psig.ob,
                    "ob_high": psig.ob_high,
                    "ob_low": psig.ob_low,
                    "trend": psig.trend,
                }
            else:
                sig_slice = {
                    "ob": np.ascontiguousarray(np.take(psig.ob, idx, axis=1), dtype=np.int8),
                    "ob_high": np.ascontiguousarray(np.take(psig.ob_high, idx, axis=1), dtype=np.float32),
                    "ob_low": np.ascontiguousarray(np.take(psig.ob_low, idx, axis=1), dtype=np.float32),
                    "trend": np.ascontiguousarray(np.take(psig.trend, idx, axis=2), dtype=np.int8),
                }

            for bps in COSTS_BPS:
                task = {
                    "strategy": strat,
                    "sleeve": "weekly",
                    "tf": "1w",
                    "side_mode": 0,
                    "category": category,
                    "stock_count": n_coh,
                    "cost_bps": bps,
                    "participation": participation,
                    "entry_policy": entry_policy,
                    "params": params,
                    "row_template": {
                        "strategy": strat,
                        "category": category,
                        "year": year,
                        "cost_bps": bps,
                    },
                }
                res = wr._run_sim_task(engine_mod, ctx, cohort_base, sig_slice, task)
                if res.get("status") != "ok":
                    raise RuntimeError(f"Sim error for {label} {year} @{bps}bps: {res.get('error_msg')}")
                rows_out.append({
                    "label": label,
                    "strategy": strat,
                    "category": category,
                    "mapping_note": note,
                    "year": year,
                    "cost_bps": bps,
                    "n_stocks": n_coh,
                    "net_return_pct": round(float(res["net_return_pct"]), 2),
                    "max_drawdown_pct": round(float(res["max_drawdown_pct"]), 2),
                    "trades": int(res["trades"]),
                    "sharpe": round(float(res.get("annualized_sharpe", float("nan"))), 2),
                    "fees_inr": round(float(res.get("total_fees_inr", 0.0)), 0),
                })

    # Write CSV
    csv_path = OUT_DIR / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Build Markdown report
    lines = [
        "# Blind 2017–2021 Weekly Test of Frozen Shortlist Setups",
        "",
        "## Data & Method Disclosures",
        "- **Data source:** Upstox V3 daily (`days/1`) candles fetched for `2016-01-01` to `2021-12-31` (`2016` warm-up; `2017–2021` test years), aggregated to Monday-anchored weekly (`1w`) bars matching the main study.",
        "- **Survivorship bias:** Uses today's `instruments_filtered.csv` snapshot; companies delisted between 2016 and 2022 are absent.",
        "- **Missing historical AMFI labels:** `cap.csv` only covers `2023–2026`. Rather than introducing lookahead bias with 2023 labels, `cap_mid` and `cap_unmapped` setups are shown on `all_ordinary_equity` as pooled proxies.",
        "- **Engine & rules:** Exact frozen Profile 0 parameters from `selection_manifest.json` run through `indian_ict_wide_signals` and `indian_joint_engine` with modeled Indian charges + `0/5/10/15/20 bps` slippage per side.",
        "",
        "## Universe & NIFTYBEES Weekly Benchmark (2017–2021)",
        "",
        "| Year | Weeks | Ord Stocks | ₹50Cr+ | <200d Prior | NIFTYBEES Ret% | NIFTYBEES DD% |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in bench_summary:
        lines.append(
            f"| {b['year']} | {b['t_trade']} | {b['n_ord']} | {b['n_liq50']} | {b['n_hist_lt200']} | {b['bench_ret_pct']:+.2f}% | {b['bench_dd_pct']:.2f}% |"
        )

    for target_bps in (20.0, 10.0, 0.0):
        lines.extend([
            "",
            f"## Results at {int(target_bps)} bps Slippage per Side (+ Modeled Charges)",
            "",
            "| Setup | Note | 2017 | 2018 | 2019 | 2020 | 2021 | Pos/5 | >=30t/yr |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for _, _, label, note in RUN_SPECS:
            sub = {r["year"]: r for r in rows_out if r["label"] == label and r["cost_bps"] == target_bps}
            cells = []
            pos = 0
            tr_ok = True
            for y in TEST_YEARS:
                r = sub[y]
                cells.append(f"{r['net_return_pct']:+.2f}% ({r['trades']}t)")
                if r["net_return_pct"] > 0:
                    pos += 1
                if r["trades"] < 30:
                    tr_ok = False
            lines.append(
                f"| `{label}` | {note} | " + " | ".join(cells) + f" | {pos}/5 | {'Y' if tr_ok else 'N'} |"
            )

    md_path = OUT_DIR / "report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {md_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
