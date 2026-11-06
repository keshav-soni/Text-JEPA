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
                message = (f"[Automatic Text-JEPA GPU pilot event] Job {job}: {status}, exit={exit_code}. "
                           f"Read {args.run} and {path}; inspect progress.json, summary.json, memory.jsonl, "
                           "trials.jsonl, steps.jsonl, and allocation.log in the run directory. "
                           "The user authorized interactive GPU profiling and a small training-only "
                           "hyperparameter screen (learning rate, batch size, SIGReg weight). "
                           "On success, analyze timings, peak GPU memory/OOM, identity-normalized prediction, "
                           "and latent collapse diagnostics before recommending settings. Then publish "
                           "per-candidate curves, CSVs, and READMEs by executing publisher_command "
                           "from run.json (including its learning_rates and sigreg_weights); independently verify the published "
                           "artifacts before marking the workflow handled. Batch 16 is retired: never "
                           "restore its published results or recommendations. The new SIGReg "
                           "discrepancy has no batch multiplier; do not mix old scaled results with it. "
                           "If only part of the grid finished or there is a mechanical failure, "
                           "resume unfinished trials using the frozen source in another short interactive "
                           "A40/A100 allocation and attach persistent monitoring. Do not restart "
                           "intentionally canceled work. Escalate conceptual failures. Do not start "
                           "a full training run. Check run.json first to avoid obsolete duplicate events.")
            else:
                message = (f"[Text-JEPA GPU pilot monitor ready] Job {job} is monitored by PID {os.getpid()} "
                           f"(session {os.getsid(0)}) on {socket.gethostname()}; status file {path}. "
                           "Continue the current GPU pilot. This receipt requires no duplicate submission; "
                           "terminal events will be delivered here.")
            if run.get('workflow') == 'fixed_update_training':
                if status in TERMINAL:
                    message = (f"[Automatic Text-JEPA training event] Job {job}: {status}, exit={exit_code}. "
                               f"Read {args.run} first and {path}. The user authorized batch {run['batch_size']}, LR {run['learning_rate']:g}, "
                               f"SIGReg weight {run['sigreg_weight']:g} for {run['updates']} updates on all real official training episodes, "
                               "with no batch multiplier. Check handled/job identity before acting. Inspect "
                               "progress.json, summary.json, steps.jsonl, probes.jsonl, hardware.json and allocation.log. "
                               "On success, analyze prediction/identity, action scrambling, latent std/effective rank, "
                               "timings and memory. Execute publisher_command from run.json; independently verify "
                               "CSV values/counts and view the rendered curves before marking handled. Read study.json "
                               "via study_file; when its run_directories are complete, execute comparison_publisher_command "
                               "(respecting any plot-sigreg-weights filter) and verify the aggregate artifacts. "
                               "Weight1 results are preserved but excluded from the active comparison plot; "
                               "never delete them. Reuse the completed baseline identified in the study; do not duplicate "
                               "an existing run with the same batch/weight. When comparing different batches at equal "
                               "updates, report their different window exposures and keep the batch comparison separate "
                               "from the weights-10/25/50 study. Continue monitoring through publication. For mechanical "
                               "failures, timeout, or checkpointed partial exit 75, resume the same frozen source and "
                               "same run directory from checkpoints/latest.pt using resume_command in run.json. "
                               "Attach a persistent monitor to the replacement job and update job history; do not "
                               "restart completed updates. Never restart intentionally canceled jobs. Escalate "
                               "conceptual failures (nonfinite/collapse), never relax the training allowlist, "
                               "never restore SIGReg weights below 1 or batch16, and do not start additional experiments.")
                else:
                    message = (f"[Text-JEPA training monitor ready] Job {job} is monitored by PID {os.getpid()} "
                               f"(session {os.getsid(0)}) on {socket.gethostname()}; status file {path}. "
                               "Continue the current 1000-update training task. No duplicate submission is needed; "
                               "terminal events will be delivered here.")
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
