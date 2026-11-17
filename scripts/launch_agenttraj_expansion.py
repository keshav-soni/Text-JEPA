"""Freeze, submit and persistently monitor an AgentTraj-L corpus expansion."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from import_agentg2 import load_manifests, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    project = Path("/projects/bgzj/Text-JEPA")
    runtime = Path("/work/hdd/bgzj/skumar4/text-jepa")
    run_dir = args.run_dir.resolve()
    if not (run_dir / "run.json").exists():
        run_dir.mkdir(parents=True, exist_ok=False)
        source = run_dir / "source"
        source.mkdir()
        names = ['results_paths.py', "import_agentg2.py", "audit_public_trajectories.py", "import_agenttraj_l.py",
                 "verify_agenttraj_l.py", "publish_agenttraj_expansion.py", "watch_agenttraj_expansion.py",
                 "launch_agenttraj_expansion.py", "watch_agentg2.py"]
        for name in names:
            shutil.copyfile(project / "scripts" / name, source / name)
        shutil.copyfile(project / "configs/alfworld.yaml", source / "alfworld.yaml")
        audit = runtime / "datasets/public_trajectory_audit/audits/agenttraj_l_agentinstruct_training_admission"
        assert json.loads((audit / "verification.json").read_text())["status"] == "passed"
        evidence = json.loads((audit / "audit.json").read_text())
        inputs = run_dir / "inputs"
        inputs.mkdir()
        for name in ["replay_candidates.jsonl", "audit.json", "verification.json"]:
            shutil.copyfile(audit / name, inputs / name)
        _, manifest_hashes = load_manifests(runtime / "alfworld")
        baseline = Path(evidence["baseline_path"])
        assert sha256(baseline.read_bytes()) == evidence["baseline_sha256"]
        raw_source = evidence["sources"][0]
        manifest = dict(workflow="agenttraj_l_dataset_expansion", experiment="agentg2_agenttraj_l_training_expansion",
            thread_id=os.environ["CODEX_THREAD_ID"], created_utc=datetime.now(timezone.utc).isoformat(),
            data_root=str(runtime / "alfworld"), baseline_path=str(baseline), baseline_sha256=evidence["baseline_sha256"],
            candidate_path=str(inputs / "replay_candidates.jsonl"), candidate_sha256=sha256((inputs / "replay_candidates.jsonl").read_bytes()),
            raw_source=raw_source["path"], raw_source_sha256=raw_source["sha256"], manifest_sha256=manifest_hashes,
            game_archive_sha256=sha256((runtime / "alfworld/downloads/json_2.1.3_tw-pddl.zip").read_bytes()),
            source_sha256={p.name: sha256(p.read_bytes()) for p in source.iterdir()},
            workers=16, seed=42, jobs=[], completed=False, handled=False,
            expected_candidates=2156, original_training_link=str((project / "data/trajectories/alfworld_train.jsonl").resolve()))
        manifest["resume_command"] = [str(project / ".venv/bin/python"), "-B", str(source / "launch_agenttraj_expansion.py"), "--run-dir", str(run_dir)]
        manifest["publisher_command"] = ["/tmp/text-jepa-results/bin/python", "-B", str(source / "publish_agenttraj_expansion.py"), "--run-dir", str(run_dir)]
        write_json(run_dir / "run.json", manifest)
    else:
        manifest = json.loads((run_dir / "run.json").read_text())
        source = run_dir / "source"
    for name, expected in manifest["source_sha256"].items():
        assert sha256((source / name).read_bytes()) == expected, name
    assert not (run_dir / "publication_verified.json").exists(), "Already published; do not resubmit"
    for entry in manifest["jobs"]:
        state = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", entry["job_id"], "--format=State"], text=True).strip()
        assert state.split("|")[0].split()[0].rstrip("+") in ["COMPLETED", "FAILED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY", "BOOT_FAIL"], state
    if args.prepare_only:
        print(json.dumps(dict(run_directory=str(run_dir), prepared=True)))
        return
    worker = run_dir / "replay_and_verify.sh"
    python = str(project / ".venv/bin/python")
    lines = ["#!/bin/bash", "set -euo pipefail", f"source {shlex.quote(str(project / 'env.sh'))}",
             "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
             "export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0",
             shlex.join([python, "-u", "-B", str(source / "import_agenttraj_l.py"), "--run-dir", str(run_dir)]),
             shlex.join([python, "-u", "-B", str(source / "verify_agenttraj_l.py"), "--run-dir", str(run_dir)])]
    worker.write_text("\n".join(lines)+"\n")
    log = run_dir / f"allocation_{len(manifest['jobs'])+1}.log"
    command = ["sbatch", "--parsable", "--account=bgzj-delta-gpu", "--partition=gpuA40x4,gpuA100x4",
               "--nodes=1", "--ntasks=1", "--cpus-per-task=16", "--gpus-per-node=1", "--mem=12G",
               "--time=00:15:00", "--job-name=tj-agenttraj-replay", f"--output={log}", "--open-mode=append", str(worker)]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    entry = dict(job_id=job, command=command, log=str(log), walltime_minutes=15,
                 submitted_utc=datetime.now(timezone.utc).isoformat())
    manifest["jobs"].append(entry)
    write_json(run_dir / "run.json", manifest)
    monitor = subprocess.Popen([python, "-u", "-B", str(source / "watch_agenttraj_expansion.py"), str(run_dir), "--job", job],
        stdin=subprocess.DEVNULL, stdout=(run_dir / f"monitor_{job}.log").open("a"),
        stderr=subprocess.STDOUT, start_new_session=True)
    entry.update(monitor_pid=monitor.pid, monitor_session_id=monitor.pid,
                 monitor_status_path=str(run_dir / f"monitor_{job}.json"))
    write_json(run_dir / "run.json", manifest)
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
