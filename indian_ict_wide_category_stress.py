#!/usr/bin/env python3
"""Lightweight 0/5/10/15/20 bps fee & slippage stress runner by category.

Reuses PanelContext, _load_context, _queue_task_if_pending, and
_execute_tasks_for_signal from indian_ict_wide_run.py. Reads the main
results.sqlite strictly read-only, freezes a SHA-256 checksummed selection
from 2023/2024 @10 bps ONLY before any replay, reuses matching 5/10 bps
lookup rows when available, executes real 0/15/20 bps stresses, and writes
resumable outputs under <out>/category_stress.

Historical disclosure: 2023/2024 are selection folds; 2025/2026 are
previously examined historical folds (not a fresh out-of-sample holdout).
This script makes no live-trading recommendations.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import indian_ict_wide_run as wr  # noqa: E402

STRESS_VERSION = "1.0.0"
STRESS_COSTS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0)
LOOKUP_COSTS_BPS = (5.0, 10.0)
ALL_YEARS = (2023, 2024, 2025, 2026)
SELECTION_YEARS = (2023, 2024)
DEFAULT_TFS = ("1w", "1d")
DEFAULT_SELECTION_STAGES = ("A_core", "B_categories")
VARIANT_SELECTION_STAGES = ("A_core", "B_categories", "C_variants", "D_sensitivity", "F_deeper_selection")
TRADE_FLOOR = 30
SECONDARY_TRADE_FLOOR = 10
MAX_CACHE_MB = 256
MAX_MEM_MB = 4096.0
STOP_RESERVE_SEC = 30.0
SECONDARY_MIN_BUDGET_SEC = 120.0

FIXED_CONTROL_KEY = ("ctrl_raw_ob", "weekly", "1w", 0, "all_ordinary_equity", 0)
PREDECLARED_COHORTS = ("liq_50cr_plus", "liq_5_50cr", "cap_large", "cap_mid")
TIER_ORDER = {"fixed_control": 0, "primary_top2": 1, "predeclared_cohort": 2, "secondary_control": 3}


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"Main SQLite not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def _init_provenance_table(db: wr.ResultDB) -> None:
    db.conn.execute(
        """
        CREATE TABLE IF NOT EXISTS stress_provenance (
            sim_id TEXT PRIMARY KEY,
            source TEXT,
            selection_tier TEXT,
            recorded_utc TEXT
        )
        """
    )
    db.conn.commit()


def _row_to_entry(r: sqlite3.Row, tier: str, rank: int, score: float, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = json.loads(r["params_json"])
    entry = {
        "config_id": str(r["config_id"]),
        "source_stage": str(r["stage"]),
        "strategy": str(r["strategy"]),
        "family_status": str(r["family_status"]),
        "profile": int(r["profile"]),
        "sleeve": str(r["sleeve"]),
        "tf": str(r["tf"]),
        "side_mode": int(r["side_mode"]),
        "side_label": wr.SIDE_LABELS.get(int(r["side_mode"]), str(r["side_mode"])),
        "category": str(r["category"]),
        "participation": float(r["participation"]),
        "entry_policy": int(r["entry_policy"]),
        "params": params,
        "selection_tier": tier,
        "rank": int(rank),
        "stability_metric": "worst_year_net_return_pct_2023_2024_at_10bps",
        "worst_yr_ret_10bps": round(float(score), 6),
    }
    if extra:
        entry.update(extra)
    return entry


def _select_configs(
    ro_conn: sqlite3.Connection,
    tfs: Sequence[str],
    smoke: bool,
    include_variants: bool = False,
) -> Dict[str, Any]:
    """Select top-2 primary + secondary controls strictly on 2023 & 2024 @10 bps."""
    stage_list = VARIANT_SELECTION_STAGES if include_variants else DEFAULT_SELECTION_STAGES
    stage_ph = ",".join("?" for _ in stage_list)
    tf_ph = ",".join("?" for _ in tfs)
    rows = ro_conn.execute(
        f"""
        SELECT config_id, stage, strategy, family_status, profile, sleeve, tf, side_mode,
               category, year, participation, entry_policy, params_json,
               net_return_pct, max_drawdown_pct, trades, annualized_sharpe
        FROM evaluations
        WHERE status='ok'
          AND descriptive_only=0
          AND cost_bps=10.0
          AND year IN (2023, 2024)
          AND stage IN ({stage_ph})
          AND tf IN ({tf_ph})
        ORDER BY CASE stage
            WHEN 'A_core' THEN 0
            WHEN 'B_categories' THEN 1
            WHEN 'C_variants' THEN 2
            WHEN 'D_sensitivity' THEN 3
            WHEN 'F_deeper_selection' THEN 4
            ELSE 5
        END ASC
        """,
        tuple(stage_list) + tuple(tfs),
    ).fetchall()

    grouped: Dict[Tuple[str, str, str, int, str], Dict[int, sqlite3.Row]] = {}
    for r in rows:
        key = (str(r["category"]), str(r["tf"]), str(r["sleeve"]), int(r["side_mode"]), str(r["config_id"]))
        by_yr = grouped.setdefault(key, {})
        yr = int(r["year"])
        if yr not in by_yr:
            by_yr[yr] = r

    buckets: Dict[Tuple[str, str, str, int], List[Tuple[float, float, int, sqlite3.Row, sqlite3.Row]]] = {}
    for key, by_yr in grouped.items():
        if 2023 not in by_yr or 2024 not in by_yr:
            continue
        r23, r24 = by_yr[2023], by_yr[2024]
        ret23, ret24 = wr._safe_float(r23["net_return_pct"]), wr._safe_float(r24["net_return_pct"])
        if ret23 is None or ret24 is None or ret23 <= 0.0 or ret24 <= 0.0:
            continue
        tr23, tr24 = int(r23["trades"] or 0), int(r24["trades"] or 0)
        worst_ret = min(ret23, ret24)
        mean_ret = 0.5 * (ret23 + ret24)
        min_tr = min(tr23, tr24)
        buckets.setdefault(key[:4], []).append((worst_ret, mean_ret, min_tr, r23, r24))

    selected: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _put(entry: Dict[str, Any]) -> None:
        dk = (entry["config_id"], entry["category"])
        prev = selected.get(dk)
        if prev is None or TIER_ORDER.get(entry["selection_tier"], 9) < TIER_ORDER.get(prev["selection_tier"], 9):
            selected[dk] = entry

    def _sel_extra(r23: sqlite3.Row, r24: sqlite3.Row) -> Dict[str, Any]:
        extra = {
            "sel_2023_ret_10bps": round(float(r23["net_return_pct"]), 4),
            "sel_2024_ret_10bps": round(float(r24["net_return_pct"]), 4),
            "sel_2023_trades_10bps": int(r23["trades"] or 0),
            "sel_2024_trades_10bps": int(r24["trades"] or 0),
            "sel_2023_dd_10bps": round(float(r23["max_drawdown_pct"] or 0.0), 4),
            "sel_2024_dd_10bps": round(float(r24["max_drawdown_pct"] or 0.0), 4),
        }
        if include_variants:
            extra["source_stage_2023"] = str(r23["stage"])
            extra["source_stage_2024"] = str(r24["stage"])
        return extra

    # 1) Primary top-2 and secondary controls per (category, tf, sleeve, side_mode).
    for bkey in sorted(buckets.keys()):
        cands = sorted(buckets[bkey], key=lambda x: (-x[0], -x[1], -x[2], str(x[3]["config_id"])))
        prim = [c for c in cands if c[2] >= TRADE_FLOOR]
        for rk, (worst_ret, _mean_ret, _min_tr, r23, r24) in enumerate(prim[:2], start=1):
            _put(_row_to_entry(r23, "primary_top2", rk, worst_ret, _sel_extra(r23, r24)))
        chosen_ids = {c[3]["config_id"] for c in prim[:2]}
        sec = [c for c in cands if c[2] >= SECONDARY_TRADE_FLOOR and c[3]["config_id"] not in chosen_ids]
        if sec:
            worst_ret, _mean_ret, _min_tr, r23, r24 = sec[0]
            _put(_row_to_entry(r23, "secondary_control", 1, worst_ret, _sel_extra(r23, r24)))

    # 2) Forced fixed control: ctrl_raw_ob weekly pooled (profile=0, side_mode=0).
    fc_strat, fc_sleeve, fc_tf, fc_side, fc_cat, fc_prof = FIXED_CONTROL_KEY
    fc_row = ro_conn.execute(
        """
        SELECT * FROM evaluations
        WHERE strategy=? AND sleeve=? AND tf=? AND side_mode=? AND category=? AND profile=?
          AND stage='A_core' AND cost_bps=10.0 AND status='ok'
        ORDER BY year ASC LIMIT 1
        """,
        (fc_strat, fc_sleeve, fc_tf, fc_side, fc_cat, fc_prof),
    ).fetchone()
    if fc_row is not None:
        fc_entry = _row_to_entry(fc_row, "fixed_control", 0, 0.0, {"forced_fixed_control": True})
    else:
        fc_params = wr._core_params_for(fc_sleeve, fc_tf, fc_side, 0)
        fc_cid = wr._make_config_id(fc_strat, fc_prof, fc_sleeve, fc_tf, fc_side, wr.DEFAULT_PARTICIPATION, fc_params)
        fc_entry = {
            "config_id": fc_cid,
            "source_stage": "forced_default",
            "strategy": fc_strat,
            "family_status": "direct",
            "profile": fc_prof,
            "sleeve": fc_sleeve,
            "tf": fc_tf,
            "side_mode": fc_side,
            "side_label": wr.SIDE_LABELS[fc_side],
            "category": fc_cat,
            "participation": wr.DEFAULT_PARTICIPATION,
            "entry_policy": 0,
            "params": wr._normalize_param_dict(fc_params),
            "selection_tier": "fixed_control",
            "rank": 0,
            "stability_metric": "forced_fixed_control_no_selection",
            "worst_yr_ret_10bps": None,
            "forced_fixed_control": True,
        }
    _put(fc_entry)

    # 3) Small predeclared liquid/size cohorts attached to the fixed control on requested TFs.
    base_seeds = [fc_entry]
    for e in list(selected.values()):
        if e["selection_tier"] == "primary_top2" and e["category"] == "all_ordinary_equity" and e["tf"] in tfs:
            if (e["strategy"], e["sleeve"], e["tf"], e["side_mode"]) != (fc_strat, fc_sleeve, fc_tf, fc_side):
                base_seeds.append(e)
                break
    for seed in base_seeds:
        for coh in PREDECLARED_COHORTS:
            if (seed["config_id"], coh) in selected:
                continue
            ce = dict(seed)
            ce["category"] = coh
            ce["selection_tier"] = "predeclared_cohort"
            ce["rank"] = 0
            ce["forced_fixed_control"] = False
            ce["stability_metric"] = "predeclared_liquid_size_cohort"
            _put(ce)

    entries = sorted(
        selected.values(),
        key=lambda e: (TIER_ORDER.get(e["selection_tier"], 9), e["tf"], e["category"], e["strategy"], e["rank"]),
    )
    if smoke:
        # Compact smoke set: fixed control + up to 2 other configs.
        sm_entries = [e for e in entries if e["selection_tier"] == "fixed_control"]
        sm_entries.extend([e for e in entries if e["selection_tier"] != "fixed_control"][:2])
        entries = sm_entries

    payload = {
        "version": STRESS_VERSION,
        "created_utc": wr._iso_utc(wr._utc_now()),
        "selection_years": list(SELECTION_YEARS),
        "selection_cost_bps": 10.0,
        "trade_floor_primary": TRADE_FLOOR,
        "trade_floor_secondary": SECONDARY_TRADE_FLOOR,
        "stability_metric": "worst_year_net_return_pct_2023_2024_at_10bps",
        "tfs": list(tfs),
        "stress_costs_bps": list(STRESS_COSTS_BPS),
        "fixed_control": list(FIXED_CONTROL_KEY),
        "predeclared_cohorts": list(PREDECLARED_COHORTS),
        "note": (
            "Selection uses 2023 and 2024 at 10 bps ONLY (never 2025/2026). "
            "2025/2026 are historical previously examined folds."
        ),
        "n_selected": len(entries),
        "entries": entries,
    }
    if include_variants:
        payload["include_variants"] = True
        payload["selection_stages"] = list(stage_list)
        payload["candidate_source"] = "main_results_sqlite_expanded_ABCDF"
    sha = wr._sha256_text(wr._canonical_json(payload))
    full = dict(payload)
    full["sha256"] = sha
    return full


def _load_or_freeze_manifest(
    manifest_path: Path,
    ro_conn: sqlite3.Connection,
    tfs: Sequence[str],
    smoke: bool,
    include_variants: bool = False,
) -> Dict[str, Any]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored = str(data.get("sha256", ""))
        payload = {k: v for k, v in data.items() if k != "sha256"}
        calc = wr._sha256_text(wr._canonical_json(payload))
        if not stored or calc != stored:
            raise RuntimeError(f"Selection manifest checksum mismatch: stored={stored}, calc={calc}")
        return data
    manifest = _select_configs(ro_conn, tfs, smoke, include_variants=include_variants)
    wr._atomic_write_json(manifest_path, manifest)
    return manifest


def _import_matching_lookups(
    ro_conn: sqlite3.Connection,
    db: wr.ResultDB,
    done_ids: set,
    entries: Sequence[Mapping[str, Any]],
    years: Sequence[int],
) -> Tuple[int, int]:
    """Copy exact matching 5/10 bps rows from main DB snapshot into stress.sqlite."""
    imported_rows: List[Dict[str, Any]] = []
    prov_items: List[Tuple[str, str]] = []
    skipped_existing = 0

    for e in entries:
        cid = e["config_id"]
        cat = e["category"]
        for yr in years:
            for bps in LOOKUP_COSTS_BPS:
                r = ro_conn.execute(
                    """
                    SELECT * FROM evaluations
                    WHERE config_id=? AND category=? AND year=? AND cost_bps=?
                      AND participation=? AND entry_policy=? AND status='ok'
                    ORDER BY CASE stage
                        WHEN 'A_core' THEN 0
                        WHEN 'B_categories' THEN 1
                        WHEN 'C_variants' THEN 2
                        WHEN 'D_sensitivity' THEN 3
                        WHEN 'F_deeper_selection' THEN 4
                        WHEN 'E_frozen_replay' THEN 5
                        ELSE 6
                    END ASC
                    LIMIT 1
                    """,
                    (cid, cat, int(yr), float(bps), float(e["participation"]), int(e["entry_policy"])),
                ).fetchone()
                if r is None:
                    continue
                sid = str(r["sim_id"])
                if sid in done_ids:
                    skipped_existing += 1
                    continue
                d = dict(r)
                imported_rows.append(d)
                prov_items.append((sid, e["selection_tier"]))
                done_ids.add(sid)

    if imported_rows:
        db.insert_evaluations(imported_rows)
        now = wr._iso_utc(wr._utc_now())
        db.conn.executemany(
            "INSERT OR REPLACE INTO stress_provenance(sim_id, source, selection_tier, recorded_utc) VALUES(?, 'main_db_lookup', ?, ?)",
            [(sid, tier, now) for sid, tier in prov_items],
        )
        db.conn.commit()
    return len(imported_rows), skipped_existing


def _export_summary_and_report(
    db: wr.ResultDB,
    manifest: Mapping[str, Any],
    out_dir: Path,
    years: Sequence[int],
    status: str,
) -> None:
    entries = list(manifest.get("entries", []))
    prov_map = {
        str(r[0]): (str(r[1]), str(r[2]))
        for r in db.conn.execute("SELECT sim_id, source, selection_tier FROM stress_provenance").fetchall()
    }

    # Index latest ok rows per (config_id, category, year, cost_bps).
    eval_map: Dict[Tuple[str, str, int, float], sqlite3.Row] = {}
    for r in db.conn.execute(
        "SELECT * FROM evaluations WHERE status IN ('ok', 'sparse_zero_signals') ORDER BY created_utc ASC"
    ).fetchall():
        k = (str(r["config_id"]), str(r["category"]), int(r["year"]), round(float(r["cost_bps"]), 4))
        eval_map[k] = r

    # Report return and drawdown deltas for cases with the same number of trades.
    csv_path = out_dir / "summary.csv"
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    cols = [
        "selection_tier", "rank", "config_id", "strategy", "profile", "sleeve", "tf", "side_label",
        "category", "year", "fold_role", "cost_bps", "status", "source", "net_return_pct",
        "max_drawdown_pct", "trades", "total_fees", "annualized_sharpe",
        "delta_ret_vs_10bps_equal_trade_count", "delta_dd_vs_10bps_equal_trade_count",
        "equal_trade_count_10bps", "trade_diff_vs_10bps",
    ]
    csv_rows: List[List[Any]] = []
    agg_lines: List[str] = []
    pos20_lines: List[str] = []
    has_four_years = tuple(sorted(int(y) for y in years)) == ALL_YEARS

    for e in entries:
        cid, cat = e["config_id"], e["category"]
        pos_by_bps: Dict[float, bool] = {}
        floor_by_bps: Dict[float, bool] = {}
        yr_cov_by_bps: Dict[float, int] = {}
        for bps in STRESS_COSTS_BPS:
            rets, trs = [], []
            for yr in years:
                r = eval_map.get((cid, cat, int(yr), round(float(bps), 4)))
                base10 = eval_map.get((cid, cat, int(yr), 10.0))
                if r is None:
                    continue
                src = prov_map.get(str(r["sim_id"]), ("replayed", e["selection_tier"]))[0]
                matched = False
                d_ret = ""
                d_dd = ""
                tr_diff = ""
                if (
                    r["status"] == "ok" and base10 is not None and base10["status"] == "ok"
                    and r["net_return_pct"] is not None and base10["net_return_pct"] is not None
                ):
                    tr_d = int(r["trades"] or 0) - int(base10["trades"] or 0)
                    tr_diff = tr_d
                    if tr_d == 0:
                        matched = True
                        d_ret = round(float(r["net_return_pct"]) - float(base10["net_return_pct"]), 4)
                        if r["max_drawdown_pct"] is not None and base10["max_drawdown_pct"] is not None:
                            d_dd = round(float(r["max_drawdown_pct"]) - float(base10["max_drawdown_pct"]), 4)
                csv_rows.append([
                    e["selection_tier"], e["rank"], cid, e["strategy"], e["profile"], e["sleeve"],
                    e["tf"], e["side_label"], cat, int(yr), wr.FOLD_ROLES.get(int(yr), "examined_latest"),
                    bps, r["status"], src, r["net_return_pct"], r["max_drawdown_pct"], r["trades"],
                    r["total_fees"], r["annualized_sharpe"], d_ret, d_dd, int(matched), tr_diff,
                ])
                if r["net_return_pct"] is not None:
                    rets.append(float(r["net_return_pct"]))
                trs.append(int(r["trades"] or 0))
            yr_cov_by_bps[bps] = len(rets)
            pos_by_bps[bps] = (len(rets) == len(years)) and all(v > 0.0 for v in rets)
            floor_by_bps[bps] = (len(trs) == len(years)) and all(v >= TRADE_FLOOR for v in trs)

        if has_four_years and pos_by_bps.get(20.0, False) and floor_by_bps.get(20.0, False):
            b20_parts = []
            for yr in ALL_YEARS:
                r20 = eval_map.get((cid, cat, int(yr), 20.0))
                if r20 is None:
                    b20_parts.append("NA")
                else:
                    b20_parts.append(f"{wr._fmt_num(r20['net_return_pct'], 1)}%/{int(r20['trades'] or 0)}t")
            pos20_lines.append(
                f"| {e['selection_tier']} | {e.get('source_stage', '')} | {e['strategy']} | {e['tf']} | "
                f"{e['sleeve']} | {e['side_label']} | {cat} | {' | '.join(b20_parts)} |"
            )

        # Compact per-config summary line across bps for fixed control & primary configs.
        if e["selection_tier"] in ("fixed_control", "primary_top2", "predeclared_cohort"):
            b10_parts = []
            for yr in years:
                r10 = eval_map.get((cid, cat, int(yr), 10.0))
                if r10 is None:
                    b10_parts.append(f"{yr}:NA")
                else:
                    b10_parts.append(f"{yr}:{wr._fmt_num(r10['net_return_pct'],1)}%/{int(r10['trades'] or 0)}t")
            p_flags = "/".join(f"{int(b)}:{'Y' if pos_by_bps[b] else 'N'}" for b in STRESS_COSTS_BPS)
            f_flags = "/".join(f"{int(b)}:{'Y' if floor_by_bps[b] else 'N'}" for b in STRESS_COSTS_BPS)
            agg_lines.append(
                f"| {e['selection_tier']} | {e['strategy']} | {e['tf']} | {e['sleeve']} | {e['side_label']} | "
                f"{cat} | {' ; '.join(b10_parts)} | {p_flags} | {f_flags} |"
            )

    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(csv_rows)
    os.replace(tmp_csv, csv_path)

    # Compact UTF-8 report.md
    src_counts = {
        str(r[0]): int(r[1])
        for r in db.conn.execute("SELECT source, COUNT(*) FROM stress_provenance GROUP BY source").fetchall()
    }
    lines = [
        "# Category Cost/Slippage Stress Report (0/5/10/15/20 bps per side)",
        "",
        f"- **Status**: `{status}` | **Updated (UTC)**: `{wr._iso_utc(wr._utc_now())}`",
        f"- **Selection Manifest SHA-256**: `{manifest.get('sha256')}` | **Selected configs**: `{len(entries)}`",
        f"- **Years checked**: `{list(years)}` | **Timeframes**: `{manifest.get('tfs')}`",
        f"- **Provenance counts**: `{json.dumps(src_counts, sort_keys=True)}`",
        f"- **Stability ranking**: `{manifest.get('stability_metric')}` (strictly 2023/2024 @10 bps, both >0, >= {TRADE_FLOOR} trades/yr)",
        f"- **Include variants**: `{bool(manifest.get('include_variants', False))}` | **Selection stages**: `{manifest.get('selection_stages', list(DEFAULT_SELECTION_STAGES))}`",
        "",
        "## Disclosures",
        "- 2023/2024 are historical selection folds; 2025/2026 were previously examined (no new independent holdout).",
        "- Sector/security cohorts are treated as descriptive only (excluded from selection ranking).",
        "- The cost runs show net returns with modeled charges. The deltas in `summary.csv` compare runs with the same trade count. Fills and position sizes can still differ.",
        "- Original matching 5/10 bps rows from main `results.sqlite` are reused read-only as lookup; 0/15/20 bps are replayed directly via `indian_ict_wide_run.py` primitives.",
        "",
        "## Config Summary (Fixed Control, Primary Top-2, Predeclared Cohorts)",
        "",
        "| Tier | Strategy | TF | Sleeve | Side | Category | @10 bps (yr:ret%/trades) | PosAllFolds (0/5/10/15/20) | >=30TrAllFolds (0/5/10/15/20) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines.extend(agg_lines[:120])
    if has_four_years:
        lines.extend([
            "",
            "## Descriptive 20 bps Four-Positive-Year (>=30 Trades/Yr) Table",
            "",
            "Ordered by selection manifest order (not ranked on 2025/2026).",
            "",
        ])
        if pos20_lines:
            lines.extend([
                "| Tier | Source | Strategy | TF | Sleeve | Side | Category | 2023 | 2024 | 2025 | 2026 |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ])
            lines.extend(pos20_lines[:60])
        else:
            lines.append("- None.")
    lines.append("")
    lines.append("See `summary.csv` for annual returns, drawdowns, trade counts, fees, Sharpe ratios, and cost sensitivity.")
    wr._atomic_write_text(out_dir / "report.md", "\n".join(lines) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent category 0/5/10/15/20 bps stress test.")
    p.add_argument("--out", default=str(wr.DEFAULT_OUT_DIR), help="Main output dir containing results.sqlite.")
    p.add_argument("--deadline", default="", help="ISO deadline (UTC or offset). Optional on resume.")
    p.add_argument("--workers", type=int, default=2, help="Worker threads for simulation replay.")
    p.add_argument("--tfs", default=",".join(DEFAULT_TFS), help="Comma-separated timeframes (default: 1w,1d).")
    p.add_argument("--smoke", action="store_true", help="Compact smoke run.")
    p.add_argument("--include-variants", action="store_true", help="Include completed A/B/C/D/F variants into separate category_stress_expanded output.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    wr._install_signal_handlers()
    args = _build_parser().parse_args(argv)
    main_out = Path(args.out)
    if args.include_variants:
        out_name = "category_stress_expanded_smoke" if args.smoke else "category_stress_expanded"
    else:
        out_name = "category_stress_smoke" if args.smoke else "category_stress"
    stress_dir = main_out / out_name
    stress_dir.mkdir(parents=True, exist_ok=True)
    run_cfg_path = stress_dir / "run_config.json"

    start_utc = wr._utc_now()
    if args.deadline:
        deadline_utc = wr._parse_deadline_utc(args.deadline)
    elif run_cfg_path.exists():
        deadline_utc = wr._parse_deadline_utc(json.loads(run_cfg_path.read_text(encoding="utf-8"))["deadline_utc"])
    else:
        raise ValueError("--deadline is required on initial run.")

    tfs = tuple(x.strip() for x in str(args.tfs).split(",") if x.strip())
    years = (2023, 2024) if args.smoke else ALL_YEARS
    workers = max(1, int(args.workers))
    selection_stages = VARIANT_SELECTION_STAGES if args.include_variants else DEFAULT_SELECTION_STAGES

    wr._atomic_write_json(run_cfg_path, {
        "version": STRESS_VERSION,
        "main_out": str(main_out),
        "deadline_utc": wr._iso_utc(deadline_utc),
        "workers": workers,
        "tfs": list(tfs),
        "years": list(years),
        "smoke": bool(args.smoke),
        "include_variants": bool(args.include_variants),
        "selection_stages": list(selection_stages),
        "updated_utc": wr._iso_utc(start_utc),
    })

    main_cfg_path = main_out / "run_config.json"
    main_cfg = json.loads(main_cfg_path.read_text(encoding="utf-8")) if main_cfg_path.exists() else {}
    data_dir = Path(main_cfg.get("data_dir", "indian_data"))
    cache_dir = Path(main_cfg.get("cache_dir", main_out / "cache"))
    cap_csv = Path(main_cfg.get("cap_csv", main_out / "metadata" / "cap.csv"))
    ind_csv = Path(main_cfg.get("industry_csv", main_out / "metadata" / "industry.csv"))

    ro_conn = _open_readonly(main_out / "results.sqlite")
    db = wr.ResultDB(stress_dir / "stress.sqlite")
    _init_provenance_table(db)

    try:
        manifest = _load_or_freeze_manifest(
            stress_dir / "selection_manifest.json",
            ro_conn,
            tfs,
            bool(args.smoke),
            include_variants=bool(args.include_variants),
        )
        entries = list(manifest.get("entries", []))
        done_ids = db.load_done_ids(retry_errors=False)
        n_lookup, n_skip = _import_matching_lookups(ro_conn, db, done_ids, entries, years)
        ro_conn.close()
        ro_conn = None

        import indian_ict_wide_data as data_mod
        import indian_ict_wide_signals as signals_mod
        import indian_joint_engine as engine_mod

        cap_map, cap_avail, cw = wr._load_cap_csv(cap_csv)
        ind_map, ind_avail, iw = wr._load_industry_csv(ind_csv)
        warnings = cw + iw
        wr._warmup_engine(engine_mod)

        tracker = wr.ProgressTracker(
            db=db, out_dir=stress_dir, start_utc=start_utc, deadline_utc=deadline_utc,
            workers=workers, cap_available=cap_avail, industry_available=ind_avail,
            families=dict(signals_mod.FAMILIES), warnings=warnings,
        )
        tracker.stage = "category_stress_replay"
        tracker.freeze_sha256 = manifest.get("sha256")
        tracker.write(current={"lookups_imported": n_lookup, "skipped_existing": n_skip}, force=True)

        stats_counter = {"done": 0, "errors": 0}
        stopped = False

        # Run primary/fixed/predeclared first, then secondary controls if time remains.
        phases = [
            ("primary_and_controls", [e for e in entries if e["selection_tier"] != "secondary_control"]),
            ("secondary_controls", [e for e in entries if e["selection_tier"] == "secondary_control"]),
        ]

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for phase_name, phase_entries in phases:
                if stopped or wr.STOP_EVENT.is_set():
                    break
                if not phase_entries:
                    continue
                rem = (deadline_utc - wr._utc_now()).total_seconds()
                if phase_name == "secondary_controls" and rem < SECONDARY_MIN_BUDGET_SEC:
                    break
                by_tf: Dict[str, List[Dict[str, Any]]] = {}
                for e in phase_entries:
                    by_tf.setdefault(e["tf"], []).append(e)

                for tf in tfs:
                    if stopped or wr.STOP_EVENT.is_set():
                        break
                    if tf not in by_tf:
                        continue
                    tf_entries = by_tf[tf]
                    for yr in years:
                        rem = (deadline_utc - wr._utc_now()).total_seconds()
                        if wr.STOP_EVENT.is_set() or (not args.smoke and rem <= STOP_RESERVE_SEC):
                            stopped = True
                            break

                        ctx = wr._load_context(
                            data_mod, signals_mod, data_dir, cache_dir, yr, tf,
                            cap_map, cap_avail, ind_map, ind_avail, db, tracker, max_cache_mb=MAX_CACHE_MB,
                        )
                        if ctx is None:
                            continue

                        by_sig: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
                        for e in tf_entries:
                            if e["category"] in ctx.cohorts and ctx.cohorts[e["category"]].stock_count > 0:
                                by_sig.setdefault((e["strategy"], int(e["profile"])), []).append(e)

                        for (slug, prof), sig_entries in sorted(by_sig.items()):
                            if wr.STOP_EVENT.is_set() or (not args.smoke and (deadline_utc - wr._utc_now()).total_seconds() <= STOP_RESERVE_SEC):
                                stopped = True
                                break
                            tasks_by_cat: Dict[str, List[Dict[str, Any]]] = {}
                            queued_meta: List[Tuple[str, str]] = []
                            for e in sig_entries:
                                sp = ctx.cohorts[e["category"]]
                                for bps in STRESS_COSTS_BPS:
                                    if wr._queue_task_if_pending(
                                        tasks_by_cat, done_ids, tracker, "category_stress",
                                        f"stress_{int(bps)}bps", slug, e["family_status"], prof,
                                        ctx, e["sleeve"], int(e["side_mode"]), sp, float(bps),
                                        float(e["participation"]), int(e["entry_policy"]), e["params"],
                                        extra_limitation=f"tier={e['selection_tier']}",
                                    ):
                                        sid = tasks_by_cat[sp.category][-1]["row_template"]["sim_id"]
                                        queued_meta.append((sid, e["selection_tier"]))
                            if not tasks_by_cat:
                                continue

                            psig = ctx.build_signal(signals_mod, slug, prof)
                            hit_stop = wr._execute_tasks_for_signal(
                                executor, engine_mod, ctx, psig, tasks_by_cat, db, done_ids,
                                MAX_MEM_MB, stats_counter,
                                lambda desc: tracker.write(current={"task": desc, "phase": phase_name, "rss_mb": round(wr._get_rss_mb(), 1)}),
                                deadline_utc, 0.0 if args.smoke else STOP_RESERVE_SEC,
                            )
                            now_done = [sid for sid, _t in queued_meta if sid in done_ids]
                            tier_by_sid = {sid: t for sid, t in queued_meta}
                            if now_done:
                                now_utc = wr._iso_utc(wr._utc_now())
                                db.conn.executemany(
                                    "INSERT OR IGNORE INTO stress_provenance(sim_id, source, selection_tier, recorded_utc) VALUES(?, 'replayed', ?, ?)",
                                    [(sid, tier_by_sid[sid], now_utc) for sid in now_done],
                                )
                                db.conn.commit()
                            del psig
                            if hit_stop:
                                stopped = True
                                break

                        ctx.clear_cohort_cache()
                        del ctx
                        gc.collect()
                        if stopped:
                            break

        final_status = "stopped_deadline_or_signal" if stopped else "complete"
        _export_summary_and_report(db, manifest, stress_dir, years, final_status)
        tracker.status = final_status
        tracker.write(current={"status": final_status, "replayed_session": stats_counter["done"], "errors": stats_counter["errors"]}, force=True, final=True)
        return 0
    finally:
        if ro_conn is not None:
            ro_conn.close()
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
