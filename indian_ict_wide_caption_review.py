"""Source coverage and comparisons for the caption-revised NSE backtests."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import indian_ict_wide_caption_signals as signals


ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "output" / "indian_ict_overnight"
KEYS = ("stage", "strategy", "year", "tf", "sleeve", "side_label", "category", "cohort_hash", "cost_bps")
METRICS = ("status", "stock_count", "signal_count_long", "signal_count_short", "trades", "net_return_pct",
           "max_drawdown_pct", "total_fees", "win_rate_pct", "profit_factor", "signal_fingerprint")


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def source_audit(out):
    captions = {}
    rules = {}
    for source in signals.EVIDENCE.values():
        for row in source["captions"]:
            video = row["id"]
            if video in captions:
                raise ValueError(f"Duplicate transcript evidence for {video}")
            captions[video] = row
        for row in source["strategies"]:
            rules[row["slug"]] = row

    index = ROOT / "output" / "ict_books_yt" / "captions_index.csv"
    if not index.is_file():
        index = ROOT / "experiments" / "ict_caption_index.csv"
    with index.open(newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    audited_rows = []
    for row in source_rows:
        audit = captions.get(row["video_id"], {})
        audited_rows.append({
            **row,
            "read_full": audit.get("read_full", False),
            "disposition": audit.get("disposition", row["status"]),
            "affected_slugs": ", ".join(audit.get("affected_slugs", [])),
            "evidence": json.dumps(audit.get("evidence", []), ensure_ascii=False),
        })
    write_csv(out / "transcript_coverage.csv", audited_rows, (
        "video_id", "status", "read_full", "words", "txt_path", "source_pdfs", "disposition",
        "affected_slugs", "evidence", "error",
    ))

    family_rows = []
    for slug, info in sorted(signals.FAMILIES.items()):
        rule = rules.get(slug, {})
        code_status = "caption_revised" if slug in signals.PATCHES else "prior_rules_retained"
        family_rows.append({
            "strategy": slug, "status": info["status"], "code_status": code_status,
            "timeframes": ", ".join(info.get("timeframes", ("1h", "2h", "1d", "1w"))),
            "change": rule.get("change", info["definition"]),
            "stop": rule.get("stop", ""), "target": rule.get("target", ""),
            "limitations": rule.get("limitations", info.get("limitations", "")),
            "evidence_status": "source_rule_revision" if slug in signals.PATCHES else (
                "benchmark_control" if slug.startswith("ctrl_") else "existing_catalog_definition"
            ),
            "sources": json.dumps(rule.get("sources", list(info.get("sources", ()))), ensure_ascii=False),
        })
    write_csv(out / "strategy_rules.csv", family_rows, tuple(family_rows[0]))

    available = {row["video_id"] for row in source_rows if row["status"] == "ok"}
    reviewed = {video for video, row in captions.items() if row.get("read_full") and row.get("evidence")}
    undocumented = set(signals.PATCHES) - set(rules)
    return {
        "links": len(source_rows), "available": len(available), "reviewed": len(reviewed & available),
        "missing_transcript_reviews": sorted(available - reviewed),
        "undocumented_rules": sorted(undocumented), "statuses": dict(Counter(row["status"] for row in family_rows)),
        "patched_families": sorted(signals.PATCHES), "signal_revision": signals.SIGNAL_REVISION,
    }


def core_rows(path):
    if not path.exists():
        return []
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        columns = {column[1] for column in conn.execute("PRAGMA table_info(evaluations)")}
        if not columns:
            return []
        eval_columns = [f"e.{field}" for field in KEYS + METRICS if field != "cohort_hash"]
        fields = ", ".join(eval_columns + ["c.cohort_hash", "e.limitations", "e.descriptive_only"])
        return [dict(row) for row in conn.execute(
            f"SELECT {fields} FROM evaluations AS e JOIN cohorts AS c "
            "ON c.year=e.year AND c.tf=e.tf AND c.category=e.category "
            "WHERE e.stage IN ('A_core','B_categories') AND e.profile=0"
        )]


def cell_key(row):
    return tuple(row[field] for field in KEYS)


def diff(left, right, metric):
    if left is None or right is None or left["status"] != "ok" or right["status"] != "ok":
        return None
    if left[metric] is None or right[metric] is None:
        return None
    return left[metric] - right[metric]


def compare(out):
    baseline = {}
    for folder in (STUDY, STUDY / "book_models"):
        baseline.update((cell_key(row), row) for row in core_rows(folder / "results.sqlite"))
    replay = {cell_key(row): row for row in core_rows(out / "pilot" / "results.sqlite")}
    matched = {cell_key(row): row for row in core_rows(out / "matched_pilot" / "results.sqlite")}
    matched.update((cell_key(row), row) for row in core_rows(out / "ict22_mid_2r_followup" / "results.sqlite"))
    for part in ("daily_weekly", "hourly"):
        replay.update((cell_key(row), row) for row in core_rows(out / part / "results.sqlite"))
        matched.update((cell_key(row), row) for row in core_rows(out / f"matched_{part}" / "results.sqlite"))

    comparisons = []
    folds = defaultdict(dict)
    for row in replay.values():
        key = cell_key(row)
        old = baseline.get(key)
        same_setup = matched.get(key)
        structural = "structural target" in (row["limitations"] or "")
        if not structural or (same_setup and row["signal_fingerprint"] != same_setup["signal_fingerprint"]):
            same_setup = None
        comparisons.append({
            **row, "new_target_policy": "structural" if structural else "fixed_2r_reference",
            "prior_status": old["status"] if old else "unmatched",
            "prior_net_return_pct": old["net_return_pct"] if old else None,
            "prior_trades": old["trades"] if old else None,
            "prior_signal_count": (int(old["signal_count_long"] or 0) + int(old["signal_count_short"] or 0)) if old else None,
            "rule_change_pp": diff(row, old, "net_return_pct"),
            "matched_2r_status": same_setup["status"] if same_setup else "unmatched",
            "matched_2r_net_return_pct": same_setup["net_return_pct"] if same_setup else None,
            "target_change_pp": diff(row, same_setup, "net_return_pct"),
        })
        if row["cost_bps"] == 10 and row["status"] == "ok" and row["descriptive_only"] == 0:
            fold_key = tuple(row[field] for field in ("strategy", "tf", "sleeve", "side_label", "category"))
            folds[fold_key][row["year"]] = row
    write_csv(out / "matched_comparison.csv", comparisons, KEYS + METRICS + (
        "new_target_policy", "prior_status", "prior_net_return_pct", "prior_trades", "prior_signal_count", "rule_change_pp",
        "matched_2r_status", "matched_2r_net_return_pct", "target_change_pp",
    ))

    positives = []
    years = (2023, 2024, 2025, 2026)
    for key, data in folds.items():
        if not all(year in data and data[year]["trades"] > 0 and data[year]["net_return_pct"] > 0 for year in years):
            continue
        results = [data[year]["net_return_pct"] for year in years]
        candidate = dict(zip(("strategy", "tf", "sleeve", "side_label", "category"), key))
        candidate.update({f"return_{year}_pct": value for year, value in zip(years, results)})
        candidate["trades"] = sum(data[year]["trades"] for year in years)
        candidate["selection_mean_pct"] = (results[0] + results[1]) / 2
        positives.append(candidate)
    positives.sort(key=lambda row: -row["selection_mean_pct"])
    write_csv(out / "positive_all_folds.csv", positives, (
        "strategy", "tf", "sleeve", "side_label", "category", "return_2023_pct", "return_2024_pct",
        "return_2025_pct", "return_2026_pct", "trades", "selection_mean_pct",
    ))
    return {
        "rows": len(replay), "statuses": dict(Counter(row["status"] for row in replay.values())),
        "historical_pairs": sum(row["rule_change_pp"] is not None for row in comparisons),
        "exit_only_pairs": sum(row["target_change_pp"] is not None for row in comparisons),
        "positive_all_folds": len(positives),
        "positive_all_folds_preview": positives[:10],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "caption_revision")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"audit": source_audit(args.out), "backtests": compare(args.out)}
    (args.out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
