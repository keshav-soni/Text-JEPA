"""Persist job events and finish verified dataset publication between chat turns."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from import_agentg2 import write_json
from watch_agentg2 import job_state, TERMINAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    lock = (args.run_dir / f".monitor_{args.job}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = args.run_dir / f"monitor_{args.job}.json"
    state = json.loads(path.read_text()) if path.exists() else dict(notifications={})
    state.update(pid=os.getpid(), session_id=os.getsid(0), host=socket.gethostname(), job_id=args.job)
    while True:
        run = json.loads((args.run_dir / "run.json").read_text())
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            status, exit_code = job_state(args.job)
            state.update(job_state=status, exit_code=exit_code)
            state.pop("query_error", None)
        except (OSError, subprocess.SubprocessError) as error:
            state["query_error"] = str(error)
            status = "UNKNOWN"
        if status == "COMPLETED" and not (args.run_dir / "publication_verified.json").exists():
            try:
                with (args.run_dir / "publication.log").open("a") as stream:
                    subprocess.run(run["publisher_command"], stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=180, check=True)
                state["publication"] = "verified"
                state.pop("publication_error", None)
            except (OSError, subprocess.SubprocessError) as error:
                state["publication_error"] = str(error)
        ready = f"{args.job}:monitor-ready"
        state["notifications"].setdefault(ready, dict(delivery="pending", attempts=0))
        event = ready if state["notifications"][ready]["delivery"] != "queued" else (
            f"{args.job}:{status}" if status in TERMINAL else ready)
        receipt = state["notifications"].setdefault(event, dict(delivery="pending", attempts=0))
        write_json(path, state)
        if receipt["delivery"] != "queued":
            receipt["attempts"] += 1
            message = (f"[Automatic AgentTraj-L dataset expansion event] Job {args.job}: {status}. "
                f"Read {args.run_dir}/run.json and {path} first, checking current jobs and handled status. "
                f"User authorized {run['expected_candidates']} explicit-training-ID AgentTraj-L replay candidates. "
                f"Translation policy: {run.get('action_translation', 'none')}. "
                "For put_in_on_to_move_to_v1, translate only put OBJECT in/on RECEPTACLE to move OBJECT to RECEPTACLE, "
                "retain original source_action and per-step translation flags, reuse unchanged successes from parent_run, "
                "and publish a distinct translated corpus identity. "
                "Replay only unchanged extracted commands in real ALFWorld, retain real no-ops, exclude unsuccessful "
                "episodes, deduplicate executed sequences after actual termination, independently verify, then "
                "publish combined dataset/report/metrics/rendered dataset_comparison.png and atomically activate "
                "the project alfworld_train.jsonl link. Preserve the original Agent-G2 bytes, checkpoints and "
                "historical results. AgentInstruct, unknown and validation games stay excluded. No model training. "
                "Inspect pilot_report.json, progress.json, replay_report.json, replay_verification.json, job log "
                "and publication.log. Expected source actions_exhausted failures are excluded data, not a reason "
                "to repair actions. Diagnose environment exceptions or verification failures; discuss conceptual "
                "changes. For mechanical failures or TIMEOUT, preserve journal and run resume_command from "
                "run.json; verify its replacement monitor PID/session/delivery. Do not restart canceled work. "
                "On completion the monitor attempts publisher_command; keep monitoring through verified "
                "publication, view the rendered figure and independently recount saved CSV/corpus before "
                "marking handled and reporting actual additions. No commits. "
                f"Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. "
                "A monitor-ready receipt requires no duplicate action; continue current work.")
            try:
                result = subprocess.run(["codex", "queue", "--thread", run["thread_id"], "--message", message],
                                        capture_output=True, text=True, check=True, timeout=30)
                receipt.update(delivery="queued", receipt=result.stdout.strip(),
                               queued_utc=datetime.now(timezone.utc).isoformat())
                receipt.pop("error", None)
            except (OSError, subprocess.SubprocessError) as error:
                receipt["error"] = str(error)
            write_json(path, state)
        print(json.dumps(dict(job=args.job, state=status, notification=receipt["delivery"],
                              publication=state.get("publication"))), flush=True)
        published = (args.run_dir / "publication_verified.json").exists()
        if status in TERMINAL and receipt["delivery"] == "queued" and (status != "COMPLETED" or published):
            if published:
                current = json.loads((args.run_dir / "run.json").read_text())
                current.update(completed=True, publication_verified=True)
                write_json(args.run_dir / "run.json", current)
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
