"""Finish the outstanding NSE research and replay the expanded historical shortlist."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

from indian_ict_wide_pipeline import ROOT, run_job, write_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deeper-rounds", type=int, default=32)
    args = parser.parse_args()
    out = args.out.resolve()
    status_dir = out / "continuation"
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).astimezone(timezone.utc)
    state = {
        "deadline_utc": deadline.isoformat(),
        "deeper_rounds": args.deeper_rounds,
        "exit_codes": {},
    }
    portfolio_args = ["--skip-prepare", "--workers", "4", "--max-mem-gb", "2.6",
                      "--min-cohort-stocks", "1", "--profile-limit", "3"]
    robust_status = json.loads((out / "robustness" / "status.json").read_text(encoding="utf-8"))
    state["per_stock_status"] = robust_status.get("status")
    jobs = (
        ("theory_exits", "indian_ict_wide_theory_exits.py", deadline - timedelta(hours=18), [
            "--out", str(out), "--workers", "4", "--max-mem-gb", "2.6",
        ]),
        ("book_hourly", "indian_ict_wide_run.py", deadline - timedelta(hours=12), [
            *portfolio_args, "--out", str(out / "book_models"), "--signals-module", "indian_ict_wide_book_models",
            "--timeframes", "2h,1h", "--cache-dir", str(out / "cache"),
            "--cap-csv", str(out / "metadata" / "cap.csv"), "--industry-csv", str(out / "metadata" / "industry.csv"),
            "--deeper-rounds", "0",
        ]),
        ("matched_search", "indian_ict_wide_run.py", deadline - timedelta(hours=3), [
            *portfolio_args, "--out", str(out), "--deeper-rounds", str(args.deeper_rounds),
        ]),
        ("expanded_replay", "indian_ict_wide_category_stress.py", deadline - timedelta(minutes=10), [
            "--out", str(out), "--tfs", "1w,1d,2h,1h", "--workers", "4", "--include-variants",
        ]),
    )
    for name, script, cutoff, arguments in jobs:
        state["stage"] = name
        write_state(status_dir, state)
        if datetime.now(timezone.utc) >= cutoff:
            state["exit_codes"][name] = "time_budget_elapsed"
            continue
        state["exit_codes"][name] = run_job(status_dir, name, script, cutoff, arguments)

    state["stage"] = "final_review"
    write_state(status_dir, state)
    with (status_dir / "final_review.log").open("a", encoding="utf-8") as log:
        review = subprocess.run(
            [sys.executable, "-u", str(ROOT / "indian_ict_wide_review.py"), "--out", str(out)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    state["exit_codes"]["final_review"] = review.returncode
    ok = state["per_stock_status"] == "completed" and all(code == 0 for code in state["exit_codes"].values())
    state["stage"] = "finished" if ok else "finished_with_incomplete_stages"
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_state(status_dir, state)
    # Release the supervisor's wake request as soon as the finite job sequence ends.
    (status_dir / "stop.request").touch()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
