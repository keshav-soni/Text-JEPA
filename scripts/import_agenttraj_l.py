"""Replay the audited AgentTraj-L training candidates, preserving real transitions."""

import argparse
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import re
import sys
import time

from audit_public_trajectories import parse_record, SOURCES
from import_agentg2 import (load_journal, load_manifests, replay_report, replay_worker,
                           select_pilot, sha256, staged_games, write_json)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sequence_key(game, actions):
    return sha256(json.dumps([game, actions], separators=(",", ":")).encode())


def translate_actions(actions):
    """Only the user-authorized placement dialect conversion; preserve all else."""
    result = []
    for action in actions:
        match = re.fullmatch(r"put (.+?) in/on (.+)", action)
        result.append(f"move {match[1]} to {match[2]}" if match else action)
    return result


def prepare(run_dir):
    run = json.loads((run_dir / "run.json").read_text())
    for name, expected in run["source_sha256"].items():
        assert sha256((run_dir / "source" / name).read_bytes()) == expected, name
    manifests, hashes = load_manifests(Path(run["data_root"]))
    assert hashes == run["manifest_sha256"]
    baseline = Path(run["baseline_path"]).read_bytes()
    assert sha256(baseline) == run["baseline_sha256"]
    payload = Path(run["candidate_path"]).read_bytes()
    assert sha256(payload) == run["candidate_sha256"]
    candidates = [json.loads(line) for line in payload.splitlines()]
    source_bytes = Path(run["raw_source"]).read_bytes()
    assert sha256(source_bytes) == SOURCES[0]["sha256"] == run["raw_source_sha256"]
    source = json.loads(source_bytes)
    assert len(source) == 2420 and len(candidates) == run["expected_candidates"]
    translation = run.get("action_translation")
    if translation:
        assert translation == "put_in_on_to_move_to_v1"
        assert sha256(Path(run["parent_failures_path"]).read_bytes()) == run["parent_failures_sha256"]
        failed_ids = {e["trajectory_id"] for e in read_jsonl(run["parent_failures_path"])}
    baseline_keys = {sequence_key(e["task_id"], [s["action"] for s in e["steps"]
                       if s.get("action") is not None]) for e in map(json.loads, baseline.splitlines())}
    traces = []
    for candidate in candidates:
        assert candidate["source"] == "agenttraj_l" and not candidate["replay_verified"]
        row = source[candidate["row_index"]]
        original_commands, _, _ = parse_record(row)
        actions = translate_actions(original_commands) if translation else original_commands
        game_id = row["item_id"].replace("_trial_", "/trial_")
        assert game_id == candidate["game_id"] and game_id in manifests["train"]
        assert game_id not in manifests["valid_seen"] and game_id not in manifests["valid_unseen"]
        key = sequence_key(game_id, actions)
        assert actions == candidate["actions"] and key == candidate["trajectory_id"]
        if translation:
            assert sequence_key(game_id, original_commands) == candidate["source_trajectory_id"]
            assert candidate["source_trajectory_id"] in failed_ids and actions != original_commands
        assert key not in baseline_keys
        original = []
        for message in row["conversations"][3::2]:
            markers = list(re.finditer(r"(?:^|\n)[ \t]*ACTION[ \t]*:", message["value"], re.I))
            assert len(markers) == 1
            original.append(message["value"][markers[0].end():])
        assert [a.strip() for a in original] == original_commands
        game = manifests["train"][game_id]
        traces.append(dict(trajectory_id=key, game_id=game_id, task_type=game["task_type"],
                           game_file=game["game_file"], actions=actions, original_actions=original,
                           source_id=row["item_id"], source_rows=[candidate["row_index"]]))
    assert len({t["trajectory_id"] for t in traces}) == run["expected_candidates"]
    data_root = Path(run["data_root"])
    archive = data_root / "downloads/json_2.1.3_tw-pddl.zip"
    assert sha256(archive.read_bytes()) == run["game_archive_sha256"]
    provenance = dict(repository=SOURCES[0]["repository"], revision=SOURCES[0]["revision"],
        filename=SOURCES[0]["filename"], source_sha256=run["raw_source_sha256"],
        manifest_sha256=hashes, game_archive_sha256=run["game_archive_sha256"],
        candidate_sha256=run["candidate_sha256"], seed=42, max_steps=200,
        expert_enabled=False, action_normalization="explicit_action_envelope_then_strip_only_no_aliases",
        invalid_action_policy="retain_real_noop_and_continue", workers=16, max_tasks_per_worker=25,
        packages={n: importlib.metadata.version(n) for n in ["alfworld", "textworld"]},
        python=sys.version.split()[0], implementation_sha256=run["source_sha256"])
    if translation:
        provenance.update(action_translation=translation, parent_run=run["parent_run"],
                          parent_failures_sha256=run["parent_failures_sha256"])
    provenance["run_fingerprint"] = sha256(json.dumps(provenance, sort_keys=True).encode())
    return run, data_root, traces, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    run, data_root, traces, provenance = prepare(args.run_dir)
    write_json(args.run_dir / "provenance.json", provenance)
    if args.audit_only:
        print(json.dumps(dict(verified_candidates=len(traces), provenance=provenance)), flush=True)
        return
    path = args.run_dir / "replay.jsonl"
    completed = load_journal(path, provenance["run_fingerprint"])
    assert not completed.keys() - {t["trajectory_id"] for t in traces}
    pilot = select_pilot(traces, per_type=5, seed=42)
    write_json(args.run_dir / "pilot_selection.json", [t["trajectory_id"] for t in pilot])
    start = time.monotonic()
    with staged_games(data_root, traces) as local_root, path.open("a", buffering=1) as journal:
        with multiprocessing.get_context("spawn").Pool(16, maxtasksperchild=25) as pool:
            def replay(batch, phase):
                pending = [t for t in batch if t["trajectory_id"] not in completed]
                arguments = ((t, local_root, provenance) for t in pending)
                for index, episode in enumerate(pool.imap_unordered(replay_worker, arguments, chunksize=1), 1):
                    if run.get("action_translation"):
                        for step in episode["steps"][:-1]:
                            step["action_translated"] = step["source_action"].strip() != step["action"]
                            step["translation_rule"] = run["action_translation"] if step["action_translated"] else None
                    completed[episode["trajectory_id"]] = episode
                    journal.write(json.dumps(episode) + "\n")
                    if index % 50 == 0 or index == len(pending):
                        progress = dict(phase=phase, completed=len(completed), total=len(traces),
                            successful=sum(e["success"] for e in completed.values()),
                            exceptions=sum(e["termination"] == "exception" for e in completed.values()),
                            elapsed_seconds=round(time.monotonic()-start, 1))
                        write_json(args.run_dir / "progress.json", progress)
                        print(json.dumps(progress), flush=True)
            replay(pilot, "pilot")
            pilot_report = replay_report([completed[t["trajectory_id"]] for t in pilot])
            write_json(args.run_dir / "pilot_report.json", pilot_report)
            # A source that exhausts its commands without winning is excluded data.
            # An environment exception requires diagnosis before continuing.
            if pilot_report["terminations"].get("exception", 0):
                raise RuntimeError("Environment exception in pilot; inspect journal before resuming")
            replay(traces, "full")
    episodes = [completed[t["trajectory_id"]] for t in traces]
    for success, name in [(True, "successful_replays.jsonl"), (False, "failed_replays.jsonl")]:
        temporary = args.run_dir / (name + ".tmp")
        with temporary.open("w") as stream:
            for episode in episodes:
                if episode["success"] == success:
                    stream.write(json.dumps(episode) + "\n")
        temporary.replace(args.run_dir / name)
    report = replay_report(episodes)
    report["elapsed_seconds"] = round(time.monotonic()-start, 1)
    report["all_candidates_attempted"] = len(episodes) == len(traces)
    write_json(args.run_dir / "replay_report.json", report)
    if report["terminations"].get("exception", 0):
        raise RuntimeError("Exceptions require diagnosis; combined corpus not activated")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
