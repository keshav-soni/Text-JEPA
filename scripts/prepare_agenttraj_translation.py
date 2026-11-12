"""Audit a distinct, narrowly translated replay of previously unsuccessful traces."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from import_agentg2 import sha256, write_json
from import_agenttraj_l import read_jsonl, sequence_key, translate_actions
from publish_agenttraj_expansion import actions, PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    parent = args.parent_run.resolve()
    run_dir = args.run_dir.resolve()
    parent_run = json.loads((parent / "run.json").read_text())
    parent_verified = json.loads((parent / "publication_verified.json").read_text())
    assert parent_verified["verified"] and not parent_run.get("action_translation")
    assert json.loads((parent / "replay_verification.json").read_text())["verified"]
    failures_path = parent / "failed_replays.jsonl"
    failures = read_jsonl(failures_path)
    original_candidates = {c["trajectory_id"]: c for c in read_jsonl(parent_run["candidate_path"])}
    baseline_bytes = Path(parent_run["baseline_path"]).read_bytes()
    assert sha256(baseline_bytes) == parent_run["baseline_sha256"]
    baseline = [json.loads(line) for line in baseline_bytes.splitlines()]
    reused_bytes = (parent / "added_agenttraj_l.jsonl").read_bytes()
    assert sha256(reused_bytes) == parent_verified["added_sha256"]
    reused = [json.loads(line) for line in reused_bytes.splitlines()]
    existing = {sequence_key(e["task_id"], actions(e)) for e in baseline+reused}
    candidates, ledger, seen = [], [], set()
    for episode in failures:
        assert not episode["success"] and episode["termination"] != "exception"
        original = original_candidates[episode["trajectory_id"]]
        translated = translate_actions(original["actions"])
        changed = sum(a != b for a, b in zip(original["actions"], translated))
        key = sequence_key(original["game_id"], translated)
        status = "candidate"
        if not changed:
            status = "no_applicable_translation"
        elif key in existing:
            status = "exact_full_sequence_already_in_training"
        elif key in seen:
            status = "duplicate_translated_candidate"
        else:
            seen.add(key)
            candidate = dict(original, source_trajectory_id=original["trajectory_id"],
                             trajectory_id=key, actions=translated, translation_rule="put_in_on_to_move_to_v1")
            candidates.append(candidate)
        ledger.append(dict(source_row=original["row_index"], game_id=original["game_id"],
            source_trajectory_id=original["trajectory_id"], translated_trajectory_id=key,
            translated_commands=changed, action_count=len(translated), status=status))
    assert candidates
    run_dir.mkdir(parents=True, exist_ok=False)
    source = run_dir / "source"
    source.mkdir()
    names = ["import_agentg2.py", "audit_public_trajectories.py", "import_agenttraj_l.py",
             "verify_agenttraj_l.py", "publish_agenttraj_expansion.py", "publish_translated_agenttraj.py",
             "watch_agenttraj_expansion.py", "launch_agenttraj_expansion.py", "watch_agentg2.py",
             "prepare_agenttraj_translation.py"]
    for name in names:
        shutil.copyfile(PROJECT / "scripts" / name, source / name)
    shutil.copyfile(PROJECT / "configs/alfworld.yaml", source / "alfworld.yaml")
    inputs = run_dir / "inputs"
    inputs.mkdir()
    candidate_path = inputs / "translation_candidates.jsonl"
    with candidate_path.open("w") as stream:
        for candidate in candidates:
            stream.write(json.dumps(candidate)+"\n")
    with (run_dir / "translation_ledger.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    audit = dict(rule="put_in_on_to_move_to_v1", rule_input="put OBJECT in/on RECEPTACLE",
        rule_output="move OBJECT to RECEPTACLE", authorization="Explicit user approval of separately versioned translated replay",
        parent_run=str(parent), parent_failed_replays=len(failures), status_counts=dict(Counter(r["status"] for r in ledger)),
        replay_candidates=len(candidates), translated_commands=sum(r["translated_commands"] for r in ledger if r["status"] == "candidate"),
        projected_candidate_three_step_windows=sum(max(0, len(c["actions"])-2) for c in candidates),
        candidate_task_types=dict(Counter(c["game_id"].split("-")[0] for c in candidates)),
        candidate_sha256=sha256(candidate_path.read_bytes()),
        parent_failure_sha256=sha256(failures_path.read_bytes()),
        source_command_repair="Only the declared placement translation; retain every other command unchanged")
    write_json(run_dir / "translation_audit.json", audit)
    keys = ["data_root", "baseline_path", "baseline_sha256", "raw_source", "raw_source_sha256",
            "manifest_sha256", "game_archive_sha256"]
    run = {k: parent_run[k] for k in keys}
    run.update(workflow="agenttraj_l_translated_dataset_expansion",
        experiment="agentg2_agenttraj_l_placement_translation_expansion", thread_id=os.environ["CODEX_THREAD_ID"],
        created_utc=datetime.now(timezone.utc).isoformat(), parent_run=str(parent),
        parent_failures_path=str(failures_path), parent_failures_sha256=sha256(failures_path.read_bytes()),
        reused_added_sha256=sha256(reused_bytes), expected_candidates=len(candidates),
        action_translation="put_in_on_to_move_to_v1", candidate_path=str(candidate_path),
        candidate_sha256=sha256(candidate_path.read_bytes()),
        source_sha256={p.name: sha256(p.read_bytes()) for p in source.iterdir()},
        workers=16, seed=42, jobs=[], completed=False, handled=False,
        allocation_choice="User explicitly selected keeping BGZJ GPU allocation; replay is CPU-only")
    run["resume_command"] = [str(PROJECT / ".venv/bin/python"), "-B", str(source / "launch_agenttraj_expansion.py"), "--run-dir", str(run_dir)]
    run["publisher_command"] = ["/tmp/text-jepa-results/bin/python", "-B", str(source / "publish_translated_agenttraj.py"), "--run-dir", str(run_dir)]
    write_json(run_dir / "run.json", run)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
