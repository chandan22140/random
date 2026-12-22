"""Run the book-driven supplement and image-page audit inside the overnight deadline."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from indian_ict_wide_pipeline import run_job, write_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    now = datetime.now(timezone.utc)
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
    status_dir = out / "book_workflow"
    status_dir.mkdir(parents=True, exist_ok=True)
    state = {"stage": "book_ocr", "deadline_utc": deadline.isoformat(), "exit_codes": {}}
    write_state(status_dir, state)
    ocr_cutoff = min(now + timedelta(hours=3, minutes=30), deadline - timedelta(minutes=40))
    state["exit_codes"]["book_ocr"] = run_job(
        status_dir, "book_ocr", "indian_ict_wide_book_ocr.py", ocr_cutoff,
        ["--out", str(out / "book_audit" / "ocr")],
    )
    state["stage"] = "book_models_daily_weekly"
    write_state(status_dir, state)
    model_cutoff = min(datetime.now(timezone.utc) + timedelta(minutes=33), deadline - timedelta(minutes=5))
    state["exit_codes"]["book_models"] = run_job(
        status_dir, "book_models", "indian_ict_wide_run.py", model_cutoff,
        [
            "--out", str(out / "book_models"), "--signals-module", "indian_ict_wide_book_models",
            "--cache-dir", str(out / "cache"), "--cap-csv", str(out / "metadata" / "cap.csv"),
            "--industry-csv", str(out / "metadata" / "industry.csv"), "--skip-prepare",
            "--workers", "1", "--timeframes", "1d,1w", "--profile-limit", "3",
            "--min-cohort-stocks", "1", "--max-mem-gb", "1.6",
        ],
    )
    state["stage"] = "finished"
    write_state(status_dir, state)
    return max(state["exit_codes"].values())


if __name__ == "__main__":
    raise SystemExit(main())
