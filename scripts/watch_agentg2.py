"""Persist Slurm status and deliver job events to the originating Codex session."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def save(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def job_state(job):
    query = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], text=True, capture_output=True, timeout=20)
    if query.returncode == 0 and query.stdout.strip():
        return query.stdout.strip().splitlines()[0], None
    accounting = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job, "--format=JobIDRaw,State,ExitCode"], text=True, capture_output=True, timeout=20, check=True)
    for line in accounting.stdout.splitlines():
        fields = line.split("|")
        if fields[0] == job:
            return fields[1].split()[0].rstrip("+"), fields[2]
    return "UNKNOWN", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    lock = (args.run.parent / ".monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = args.run.parent / "monitor.json"
    state = json.loads(path.read_text()) if path.exists() else {"notifications": {}}
    state.update(pid=os.getpid(), session_id=os.getsid(0), host=socket.gethostname())
    while True:
        run = json.loads(args.run.read_text())
        job, thread = str(run["job_id"]), run["thread_id"]
        state.update(job_id=job, thread_id=thread, updated_utc=datetime.now(timezone.utc).isoformat())
        try:
            status, exit_code = job_state(job)
            state.update(job_state=status, exit_code=exit_code)
            state.pop("query_error", None)
        except (OSError, subprocess.SubprocessError) as error:
            status = "UNKNOWN"
            state["query_error"] = str(error)
        event = f"{job}:{status}" if status in TERMINAL else f"{job}:monitor-ready"
        notification = state["notifications"].setdefault(event, {"delivery": "pending", "attempts": 0})
        save(path, state)
        if notification["delivery"] != "queued":
            notification["attempts"] += 1
            save(path, state)
            if status in TERMINAL:
                message = (f"[Automatic Agent-G2 replay event] Job {job}: {status}, exit={exit_code}. "
                           f"Read {args.run} and {path}. Full replay was explicitly requested by the user, "
                           "including real no-op transitions. Inspect logs and final report. On success, "
                           "independently verify training-only IDs, real observations, complete terminal states, "
                           "and export counts, then create the project training-data link and report results. "
                           "For mechanical failures or TIMEOUT, resume only unfinished records from the journal "
                           "using the frozen importer, update run.json and keep the persistent monitor attached. "
                           "Do not restart intentionally canceled work. Escalate conceptual issues; never relax "
                           "the training-ID allowlist, repair actions, or start model training. Check current "
                           "run.json first to avoid handling an obsolete event twice.")
            else:
                message = (f"[Agent-G2 monitor ready] Job {job} is monitored by PID {os.getpid()} "
                           f"(session {os.getsid(0)}) on {socket.gethostname()}; status file {path}. "
                           "Continue the current Agent-G2 replay task. This readiness receipt requires no "
                           "new submission or change of task; terminal job events will be delivered here.")
            try:
                result = subprocess.run(["codex", "queue", "--thread", thread, "--message", message],
                                        text=True, capture_output=True, timeout=30, check=True)
                notification.update(delivery="queued", receipt=result.stdout.strip(), queued_utc=datetime.now(timezone.utc).isoformat())
                notification.pop("error", None)
            except (OSError, subprocess.SubprocessError) as error:
                notification["error"] = str(error)
            save(path, state)
        print(json.dumps({"job": job, "state": status, "notification": notification["delivery"]}), flush=True)
        if status in TERMINAL and notification["delivery"] == "queued":
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
