"""Serial, resumable caption replay using existing NSE caches and minute data."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import indian_ict_wide_caption_review as review
import indian_ict_wide_caption_signals as signals
import indian_ict_wide_run as wide
import indian_ict_wide_signals as base


ROOT = Path(__file__).resolve().parent
STUDY = review.STUDY
WIDE_TFS = ("1d", "1w", "2h", "1h")
MINUTE_TFS = ("1m", "5m")
MINUTE_REPLAY = ("fvg_retest", "mss", "turtle_soup", "amd_session", "judas_swing_nse",
                 "silver_bullet_nse", "nse_early_reversal", "nse_late_reversal")


def preflight(out):
    audit = review.source_audit(out)
    if audit["missing_transcript_reviews"] or audit["undocumented_rules"]:
        raise ValueError(f"Missing caption audit evidence: {audit}")
    checks = []
    for timeframe in WIDE_TFS + MINUTE_TFS:
        panel = base._make_synthetic_panel(T=480, N=4, tf=timeframe)
        cut = 300
        features = signals.build_features(panel, timeframe)
        changed = signals.build_features(base._mutate_panel_future(panel, cut), timeframe)
        for slug in sorted(signals.PATCHES):
            if timeframe not in signals.FAMILIES[slug].get("timeframes", WIDE_TFS):
                if timeframe not in MINUTE_TFS or slug not in MINUTE_REPLAY:
                    continue
            for profile in (0, 1, 2):
                plan = signals.strategy_plan(slug, features, profile)
                other = signals.strategy_plan(slug, changed, profile)
                count = base._assert_signal_invariants(slug, profile, plan[:4], features)
                assert plan[3] == other[3], (slug, timeframe, profile, "entry policy drift")
                for index in (0, 1, 2, 4):
                    before, after = plan[index], other[index]
                    if before is None or after is None:
                        assert before is after, (slug, timeframe, profile, "target policy drift")
                    else:
                        np.testing.assert_array_equal(before[:cut+1], after[:cut+1], err_msg=f"{slug}/{timeframe}/p{profile} field {index}")
                target = plan[4]
                if target is not None:
                    ready, _ = wide._prepare_structural_target(target, plan[0], plan[1], 0, plan[0].shape)
                    usable_targets = int(np.count_nonzero(ready))
                else:
                    usable_targets = None
                checks.append({"strategy": slug, "timeframe": timeframe, "profile": profile,
                               "signals": count, "on_profit_side_targets": usable_targets})
    wide._atomic_write_json(out / "preflight.json", {"revision": signals.SIGNAL_REVISION, "checks": checks})
    print(f"Verified {len(checks)} signal profiles and future-perturbation checks", flush=True)
    return checks


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "pipeline.json"
    deadline = wide._parse_deadline_utc(args.deadline)
    previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if previous and previous.get("signal_revision") != signals.SIGNAL_REVISION:
        raise ValueError("Use a new caption output directory for changed strategy files.")
    state = {
        "signal_revision": signals.SIGNAL_REVISION, "pid": os.getpid(), "deadline_utc": deadline.isoformat(),
        "completed": previous.get("completed", []), "phase": "starting", "status": "running",
    }

    def checkpoint(**updates):
        state.update(updates)
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        wide._atomic_write_json(state_path, state)

    def run_stage(name, command, progress_path, expected_status):
        if name in state["completed"]:
            return
        checkpoint(phase=name)
        with (out / f"{name}.log").open("a", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", *map(str, command)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                checkpoint(worker_pid=proc.pid)
                while proc.poll() is None:
                    time.sleep(10)
                    checkpoint()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        checkpoint(worker_pid=None)
        if proc.returncode:
            raise RuntimeError(f"{name} exited with {proc.returncode}. See {name}.log.")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["status"] != expected_status:
            if progress["status"] in ("deadline_reached", "checkpointed_stopped"):
                raise TimeoutError(f"{name} checkpointed for resume")
            raise RuntimeError(f"{name} returned status {progress['status']}")
        if progress.get("error_count", 0):
            raise RuntimeError(f"{name} recorded simulation errors: {progress.get('recent_errors', [])[:3]}")
        state["completed"].append(name)
        checkpoint()

    def summarize():
        wide._atomic_write_json(out / "review.json", {"audit": review.source_audit(out), "backtests": review.compare(out)})

    def wait_for_wide_worker():
        legacy = STUDY / "continuation" / "supervisor.json"
        checkpoint(phase="waiting_for_earlier_hourly_study")
        while legacy.exists():
            current = json.loads(legacy.read_text(encoding="utf-8"))
            if current.get("state") != "running":
                return
            updated = datetime.fromisoformat(current["updated_utc"])
            if (datetime.now(timezone.utc) - updated).total_seconds() > 300:
                return
            if datetime.now(timezone.utc) >= deadline:
                raise TimeoutError("Earlier replay still active at the caption replay checkpoint")
            time.sleep(20)
            checkpoint()

    def run_wide(name, timeframes, matched=False):
        part = out / name
        command = ["indian_ict_wide_run.py", "--signals-module", "indian_ict_wide_caption_signals",
                   "--out", part, "--deadline", args.deadline, "--timeframes", ",".join(timeframes),
                   "--cache-dir", STUDY / "cache", "--cap-csv", STUDY / "metadata" / "cap.csv",
                   "--industry-csv", STUDY / "metadata" / "industry.csv", "--skip-prepare",
                   "--workers", "2", "--min-cohort-stocks", "1", "--max-mem-gb", "2.6"]
        if matched:
            candidates = [slug for slug in signals.PATCHES if any(
                wide._supported_sleeve_modes(signals.FAMILIES[slug], tf) for tf in timeframes)]
            if not candidates:
                return
            command += ["--pooled-only", "--target-exit-mode", "2", "--strategies", ",".join(sorted(candidates))]
        else:
            command += ["--core-only"]
        run_stage(name, command, part / "progress.json", "core_completed")
        summarize()

    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        checkpoint(phase="preflight")
        preflight_path = out / "preflight.json"
        validated = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.exists() else {}
        if validated.get("revision") != signals.SIGNAL_REVISION:
            preflight(out)
        else:
            review.source_audit(out)
        if args.preflight_only:
            checkpoint(status="preflight_completed")
            return 0
        run_wide("daily_weekly", ("1d", "1w"))
        run_wide("matched_daily_weekly", ("1d", "1w"), matched=True)
        minute_out = out / "minute"
        minute_slugs = [slug for slug in MINUTE_REPLAY if slug in signals.PATCHES]
        if minute_slugs:
            run_stage("minute", ["indian_ict_wide_minutes_test.py", "--caption-rules", "--out", minute_out,
                      "--raw-dir", STUDY / "external_data" / "upstox_1m", "--years", "2023,2024,2025,2026",
                      "--timeframes", ",".join(MINUTE_TFS), "--strategies", ",".join(minute_slugs),
                      "--deadline", args.deadline], minute_out / "minute_tests" / "summary_status.json", "completed")
        wait_for_wide_worker()
        run_wide("hourly", ("2h", "1h"))
        run_wide("matched_hourly", ("2h", "1h"), matched=True)
        checkpoint(status="completed", phase="done")
        return 0
    except TimeoutError as error:
        checkpoint(status="checkpointed", error=str(error))
        return 0
    except Exception as error:
        checkpoint(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "caption_revision")
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
