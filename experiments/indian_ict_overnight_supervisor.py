"""Supervise a bounded, resumable local NSE research run on Windows."""

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def utc_now():
    return datetime.now(UTC)


def keep_awake():
    if os.name == "nt":
        # Request system availability while this process lives, without keeping the display on.
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    return False


def stop_worker(worker):
    if worker is None or worker.poll() is not None:
        return
    try:
        worker.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        worker.wait(timeout=12)
    except (OSError, subprocess.TimeoutExpired):
        worker.terminate()
        try:
            worker.wait(timeout=8)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).astimezone(UTC)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "supervisor.json"
    request_path = out / "run_request.json"
    stop_path = out / "stop.request"
    start = utc_now()
    awake = keep_awake()
    worker = None
    last_sequence = None
    current_script = None
    completed = []
    log = None
    state = "preparing"
    try:
        while utc_now() < deadline and not stop_path.exists():
            if worker is not None and worker.poll() is not None:
                code = worker.returncode
                completed.append({"sequence": last_sequence, "script": current_script, "exit_code": code,
                                  "ended_utc": utc_now().isoformat()})
                worker = None
                if log is not None:
                    log.close()
                    log = None
                state = "waiting_for_next_stage" if code == 0 else "stage_failed"

            if worker is None and request_path.exists():
                request = json.loads(request_path.read_text(encoding="utf-8"))
                sequence = request["sequence"]
                if sequence != last_sequence:
                    script = (ROOT / request["script"]).resolve()
                    if script.parent != ROOT or not script.name.startswith("indian_ict_wide_"):
                        raise ValueError("Expected an NSE research runner at the workspace root")
                    current_script = script.name
                    arguments = [str(argument) for argument in request.get("arguments", [])]
                    log_path = out / f"worker_{int(sequence):03d}.log"
                    log = log_path.open("a", encoding="utf-8")
                    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                    worker = subprocess.Popen(
                        [sys.executable, "-u", str(script), *arguments],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
                    )
                    last_sequence = sequence
                    state = "running"

            write_json(status_path, {
                "state": state, "supervisor_pid": os.getpid(),
                "worker_pid": worker.pid if worker is not None else None,
                "script": current_script, "sequence": last_sequence, "completed_stages": completed,
                "start_utc": start.isoformat(), "updated_utc": utc_now().isoformat(),
                "deadline_utc": deadline.isoformat(), "system_awake_request": awake,
            })
            time.sleep(min(12.0, max(0.1, (deadline - utc_now()).total_seconds())))
        state = "stopped" if stop_path.exists() else "deadline_reached"
    finally:
        stop_worker(worker)
        if log is not None:
            log.close()
        if awake and os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        write_json(status_path, {
            "state": state, "supervisor_pid": os.getpid(), "worker_pid": None,
            "script": current_script, "sequence": last_sequence, "completed_stages": completed,
            "start_utc": start.isoformat(), "updated_utc": utc_now().isoformat(),
            "deadline_utc": deadline.isoformat(), "system_awake_request": False,
        })


if __name__ == "__main__":
    main()
