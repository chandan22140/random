"""Run portfolio coverage first and spend the remaining research budget on diagnostics."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UTC = timezone.utc


def run_job(out, name, module, deadline, arguments):
    print(f"[pipeline] {name}, deadline {deadline.isoformat()}", flush=True)
    with (out / f"{name}.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, "-u", str(ROOT / module), "--deadline", deadline.isoformat(), *arguments],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    print(f"[pipeline] {name} exited {result.returncode}", flush=True)
    return result.returncode


def coverage_ready(out):
    if not (out / "results.sqlite").exists() or not (out / "selection_freeze.json").exists():
        return False
    styles_by_timeframe = {
        "1d": {"delivery": (0,)},
        "1w": {"weekly": (0,)},
        "1h": {"delivery": (0,), "intraday": (0, 1, 2)},
        "2h": {"delivery": (0,), "intraday": (0, 1, 2)},
    }
    with sqlite3.connect((out / "results.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        families = [(slug, set(json.loads(styles))) for slug, styles in db.execute(
            "SELECT slug, styles_json FROM families WHERE status IN ('direct', 'proxy')"
        )]
        actual = set(db.execute(
            "SELECT year, tf, category, strategy, sleeve, side_mode, cost_bps, stage "
            "FROM evaluations WHERE profile=0 AND stage IN ('A_core', 'B_categories') "
            "AND status IN ('ok', 'sparse_zero_signals', 'sparse_skipped', 'zero_stocks')"
        ))
        panels = set()
        for year, tf, category in db.execute("SELECT year, tf, category FROM cohorts"):
            panels.add((year, tf))
            stage = "A_core" if category == "all_ordinary_equity" else "B_categories"
            for strategy, styles in families:
                for style, sides in styles_by_timeframe[tf].items():
                    if style in styles and any(
                        (year, tf, category, strategy, style, side, cost, stage) not in actual
                        for side, cost in product(sides, (5, 10))
                    ):
                        return False
    return bool(families) and panels == set(product(range(2023, 2027), styles_by_timeframe))


def write_state(out, state):
    target = out / "pipeline.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temporary, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).astimezone(UTC)
    common = ["--out", str(out), "--workers", str(args.workers)]
    portfolio = [*common, "--skip-prepare", "--min-cohort-stocks", "1",
                 "--profile-limit", "3", "--max-mem-gb", "2.6"]
    state = {"deadline_utc": deadline.isoformat(), "stage": "portfolio", "exit_codes": {}}
    write_state(out, state)
    portfolio_cutoff = deadline - timedelta(minutes=70)
    state["exit_codes"]["portfolio"] = run_job(
        out, "portfolio", "indian_ict_wide_run.py", portfolio_cutoff, portfolio,
    )
    if not coverage_ready(out):
        state["stage"] = "portfolio_resume"
        write_state(out, state)
        state["exit_codes"]["portfolio_resume"] = run_job(
            out, "portfolio", "indian_ict_wide_run.py", deadline - timedelta(minutes=5),
            [*portfolio, "--retry-errors"],
        )
    ready = coverage_ready(out)
    interaction = ROOT / "indian_ict_wide_interactions.py"
    interaction_cutoff = deadline - timedelta(minutes=29)
    if ready and interaction.exists() and interaction_cutoff - datetime.now(UTC) >= timedelta(minutes=8):
        state["stage"] = "matched_interactions"
        write_state(out, state)
        state["exit_codes"]["matched_interactions"] = run_job(
            out, "matched_interactions", interaction.name, interaction_cutoff, common,
        )
    if ready and deadline - datetime.now(UTC) >= timedelta(minutes=8):
        state["stage"] = "per_stock"
        write_state(out, state)
        state["exit_codes"]["per_stock"] = run_job(
            out, "per_stock", "indian_ict_wide_robustness.py", deadline - timedelta(minutes=5),
            [*common, "--include-weekly"],
        )
    if ready and deadline - datetime.now(UTC) >= timedelta(minutes=12):
        state["stage"] = "portfolio_interactions"
        write_state(out, state)
        state["exit_codes"]["portfolio_interactions"] = run_job(
            out, "portfolio", "indian_ict_wide_run.py", deadline - timedelta(minutes=5),
            portfolio,
        )
    review = ROOT / "indian_ict_wide_review.py"
    if review.exists():
        state["stage"] = "final_review"
        write_state(out, state)
        with (out / "final_review.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(review), "--out", str(out)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        state["exit_codes"]["final_review"] = result.returncode
    state["stage"] = "finished"
    state["finished_utc"] = datetime.now(UTC).isoformat()
    state["portfolio_coverage_checkpoint"] = coverage_ready(out)
    write_state(out, state)
    return state["exit_codes"].get("portfolio_resume", state["exit_codes"]["portfolio"])


if __name__ == "__main__":
    raise SystemExit(main())
