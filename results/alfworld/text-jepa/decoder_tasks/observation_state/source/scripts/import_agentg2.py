"""Audit and replay the pinned Agent-G2 ALFWorld release; training games only."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.request
import zipfile

REPO = "xiamoent/Agent-G2-ALFWorld-Webshop-sft-data"
REVISION = "b7df19d089710a581c1d7bdd1127379ae7f2d72d"
FILENAME = "alfworld_sft_data.jsonl"
GIT_BLOB = "cb76bdce816cbd6460721f4fbbf7d3b216ba0ecd"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}"
GAME_ARCHIVE = "json_2.1.3_tw-pddl.zip"
SPLITS = ("train", "valid_seen", "valid_unseen")
REPLAY_VERSION = 3


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def download_source(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".jsonl.partial")
        with urllib.request.urlopen(URL, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        payload = temporary.read_bytes()
        digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if digest != GIT_BLOB:
            raise ValueError("Downloaded source does not match the pinned Git blob")
        temporary.replace(path)
    payload = path.read_bytes()
    if hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() != GIT_BLOB:
        raise ValueError("Cached source does not match the pinned Git blob")
    return payload


def canonical_id(source_id):
    if not isinstance(source_id, str):
        raise ValueError("missing_id")
    match = re.fullmatch(r"([^/\\]+)_trial_([A-Za-z0-9_]+)", source_id)
    if not match:
        raise ValueError("malformed_id")
    return f"{match[1]}/trial_{match[2]}"


def load_manifests(data_root):
    folder = data_root / "manifests"
    summary = json.loads((folder / "summary.json").read_text())
    manifests, hashes = {}, {}
    seen = set()
    for split in SPLITS:
        payload = (folder / f"{split}.json").read_bytes()
        hashes[split] = sha256(payload)
        if hashes[split] != summary["splits"][split]["manifest_sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {split}")
        games = json.loads(payload)["games"]
        manifests[split] = {game["game_id"]: game for game in games}
        if not games or len(manifests[split]) != len(games) or seen & manifests[split].keys():
            raise ValueError(f"Invalid or overlapping manifest: {split}")
        for game in games:
            expected = f"json_2.1.1/{split}/{game['game_id']}/game.tw-pddl"
            if game["game_file"] != expected:
                raise ValueError(f"Unexpected game path: {game['game_file']}")
        seen.update(manifests[split])
    return manifests, hashes


def audit_rows(rows, manifests):
    admitted, errors, duplicate_rows = {}, [], []
    for index, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise ValueError("invalid_record")
            game_id = canonical_id(row.get("id"))
            heldout = next((split for split in SPLITS[1:] if game_id in manifests[split]), None)
            if heldout:
                raise ValueError(f"heldout_{heldout}")
            if game_id not in manifests["train"]:
                raise ValueError("unknown_game_id")
            game = manifests["train"][game_id]
            if row.get("task_type") != game["task_type"]:
                raise ValueError("task_type_mismatch")
            actions = row.get("actions")
            if not isinstance(actions, list) or not actions or any(not isinstance(a, str) or not a.strip() for a in actions):
                raise ValueError("invalid_actions")
            actions = [action.strip() for action in actions]
            fingerprint = sha256(json.dumps([game_id, actions], separators=(",", ":")).encode())
            if fingerprint in admitted:
                admitted[fingerprint]["source_rows"].append(index)
                duplicate_rows.append(index)
                continue
            admitted[fingerprint] = {
                "trajectory_id": fingerprint, "game_id": game_id,
                "task_type": game["task_type"], "game_file": game["game_file"],
                "actions": actions, "original_actions": row["actions"],
                "source_id": row["id"], "source_rows": [index],
            }
        except ValueError as error:
            errors.append({"row": index, "source_id": row.get("id") if isinstance(row, dict) else None, "reason": str(error)})
    traces = list(admitted.values())
    by_game = Counter(trace["game_id"] for trace in traces)
    report = {
        "source_records": len(rows), "admitted_distinct_trajectories": len(traces),
        "unique_training_games": len(by_game), "exact_duplicate_rows_removed": len(duplicate_rows),
        "games_with_multiple_distinct_trajectories": sum(count > 1 for count in by_game.values()),
        "source_actions": sum(len(trace["actions"]) for trace in traces),
        "task_types": dict(Counter(trace["task_type"] for trace in traces)),
        "missing_training_game_ids": sorted(manifests["train"].keys() - by_game.keys()),
        "rejected_records": len(errors), "rejection_reasons": dict(Counter(error["reason"] for error in errors)),
        "rejections": errors, "duplicate_rows": duplicate_rows,
        "official_split": "train", "training_fraction": 1.0,
    }
    return traces, report


def select_pilot(traces, per_type=5, seed=42):
    groups = defaultdict(dict)
    for trace in traces:
        groups[trace["task_type"]].setdefault(trace["game_id"], trace)
    rng = random.Random(seed)
    result = []
    for task_type in sorted(groups):
        candidates = sorted(groups[task_type].values(), key=lambda trace: trace["trajectory_id"])
        rng.shuffle(candidates)
        result.extend(candidates[:per_type])
    return result


@contextmanager
def staged_games(data_root, traces):
    with tempfile.TemporaryDirectory(prefix="agentg2-replay-", dir="/tmp") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(data_root / "downloads" / GAME_ARCHIVE) as archive:
            for filename in sorted({trace["game_file"] for trace in traces}):
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(filename))
        yield root


def open_environment(game_file):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
    infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
    # These are the same non-expert wrappers used by AlfredTWEnv.init_env.
    return textworld.start(str(game_file), request_infos=infos,
                           wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])


def replay_trace(trace, local_root, provenance, max_steps=200, factory=open_environment):
    episode = {
        "trajectory_id": trace["trajectory_id"], "task_id": trace["game_id"],
        "task_type": trace["task_type"], "task_desc": "", "official_split": "train",
        "split": "train", "steps": [], "success": False, "termination": "exception",
        "source": {**provenance, "source_id": trace["source_id"], "source_rows": trace["source_rows"]},
        "source_action_count": len(trace["actions"]), "unused_source_actions": 0,
    }
    env, state = None, None
    try:
        game_file = local_root / trace["game_file"]
        episode["source"]["game_sha256"] = sha256(game_file.read_bytes())
        import numpy as np
        random.seed(provenance["seed"])
        np.random.seed(provenance["seed"])
        env = factory(game_file)
        env.seed(provenance["seed"])
        state = env.reset()
        observed_file = Path(state["extra.gamefile"]).resolve()
        if observed_file != game_file.resolve():
            raise ValueError("Reset returned a different game file")
        if "extra.expert_plan" in state:
            raise ValueError("Expert wrapper unexpectedly enabled")
        goal = re.search(r"Your task is to:\s*([^\n]+)", state.feedback)
        if not goal:
            raise ValueError("Environment observation is missing its task instruction")
        episode["task_desc"] = goal[1].strip()
        for index, action in enumerate(trace["actions"]):
            if index >= max_steps:
                episode["termination"] = "step_limit"
                break
            previous = state.feedback
            valid = action in state["admissible_commands"]
            next_state, score, done = env.step(action)
            episode["steps"].append({
                "obs": previous, "action": action, "source_action": trace["original_actions"][index],
                "reward": float(score), "done": bool(done), "success": bool(next_state["won"]),
                "valid_action": valid, "no_op": not valid,
            })
            state = next_state
            if not valid:
                episode.setdefault("invalid_actions", []).append({"index": index, "action": action})
            if done or state["won"]:
                episode["success"] = bool(state["won"])
                episode["termination"] = "success" if episode["success"] else "environment_terminated"
                break
        else:
            episode["termination"] = "actions_exhausted"
    except Exception as error:
        episode["error"] = f"{type(error).__name__}: {error}"
    finally:
        if state is not None:
            episode["steps"].append({"obs": state.feedback, "action": None})
        if env is not None:
            env.close()
    episode["num_transitions"] = sum(step["action"] is not None for step in episode["steps"])
    episode["unused_source_actions"] = len(trace["actions"]) - episode["num_transitions"]
    episode["no_op_transitions"] = sum(step.get("no_op", False) for step in episode["steps"])
    return episode


def replay_worker(arguments):
    return replay_trace(*arguments)


def replay_report(episodes):
    successful = [episode for episode in episodes if episode["success"]]
    lengths = [episode["num_transitions"] for episode in successful]
    return {
        "attempted_trajectories": len(episodes), "successful_trajectories": len(successful),
        "failed_trajectories": len(episodes) - len(successful),
        "unique_successful_games": len({episode["task_id"] for episode in successful}),
        "successful_transitions": sum(lengths),
        "successful_no_op_transitions": sum(episode["no_op_transitions"] for episode in successful),
        "successful_trajectories_with_no_ops": sum(episode["no_op_transitions"] > 0 for episode in successful),
        "three_step_windows": sum(max(length - 2, 0) for length in lengths),
        "successful_trajectories_shorter_than_three_steps": sum(length < 3 for length in lengths),
        "lengths": {"min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)} if lengths else {},
        "terminations": dict(Counter(episode["termination"] for episode in episodes)),
        "task_types": {task: {
            "attempted": sum(episode["task_type"] == task for episode in episodes),
            "successful": sum(episode["task_type"] == task for episode in successful),
        } for task in sorted({episode["task_type"] for episode in episodes})},
        "official_split": "train", "training_fraction": 1.0,
    }


def load_journal(path, run_fingerprint):
    if not path.exists():
        return {}
    payload = path.read_bytes()
    # An interrupted final write may leave one partial line. Recover only the
    # complete, newline-terminated records and explicitly report the repair.
    if payload and not payload.endswith(b"\n"):
        complete = payload.rfind(b"\n") + 1
        print(f"Recovering interrupted journal: dropping {len(payload) - complete} trailing bytes", flush=True)
        payload = payload[:complete]
        with path.open("r+b") as output:
            output.truncate(complete)
    result = {}
    for line in payload.splitlines():
        episode = json.loads(line)
        if episode["source"]["run_fingerprint"] != run_fingerprint:
            raise ValueError("Replay journal provenance changed; use a new output directory")
        key = episode["trajectory_id"]
        if key in result:
            raise ValueError("Duplicate trajectory in replay journal")
        result[key] = episode
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Independent CPU replay processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not os.environ.get("ALFWORLD_DATA"):
        parser.error("Source env.sh first")
    data_root = Path(os.environ["ALFWORLD_DATA"]).resolve()
    output = args.output_dir or data_root.parent / "datasets" / "agentg2" / REVISION[:12]
    output.mkdir(parents=True, exist_ok=True)
    payload = download_source(output / "raw" / FILENAME)
    manifests, manifest_hashes = load_manifests(data_root)
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    traces, audit = audit_rows(rows, manifests)
    provenance = {
        "repository": REPO, "revision": REVISION, "filename": FILENAME,
        "url": URL, "git_blob": GIT_BLOB, "source_sha256": sha256(payload),
        "manifest_sha256": manifest_hashes, "replay_version": REPLAY_VERSION,
        "seed": 42, "max_steps": 200, "action_normalization": "strip_only_no_aliases",
        "invalid_action_policy": "retain_real_noop_and_continue",
        "workers": args.workers, "max_tasks_per_worker": 25,
        "packages": {name: importlib.metadata.version(name) for name in ("alfworld", "textworld")},
        "python": sys.version.split()[0], "expert_enabled": False,
    }
    audit["source"] = provenance
    write_json(output / "audit.json", audit)
    print(json.dumps({key: value for key, value in audit.items() if key not in ("rejections", "missing_training_game_ids", "source", "duplicate_rows")}, indent=2), flush=True)
    if audit["rejected_records"] or not traces:
        raise ValueError(f"Source audit failed; inspect {output / 'audit.json'}. No replay started.")
    if args.audit_only:
        return
    archive = data_root / "downloads" / GAME_ARCHIVE
    provenance["game_archive_sha256"] = sha256(archive.read_bytes())
    asset_sources = json.loads((data_root / "downloads" / "sources.json").read_text())
    expected_archive_hash = next(entry["sha256"] for entry in asset_sources if entry["url"].endswith("/" + GAME_ARCHIVE))
    if provenance["game_archive_sha256"] != expected_archive_hash:
        raise ValueError("Game archive differs from the verified environment setup")
    provenance["implementation_sha256"] = sha256(Path(__file__).read_bytes())
    provenance["run_fingerprint"] = sha256(json.dumps(provenance, sort_keys=True).encode())
    journal_path = output / "replay.jsonl"
    completed = load_journal(journal_path, provenance["run_fingerprint"])
    write_json(output / "provenance.json", provenance)
    if completed.keys() - {trace["trajectory_id"] for trace in traces}:
        raise ValueError("Journal contains trajectories absent from the audited source")
    pilot = select_pilot(traces)
    write_json(output / "pilot_selection.json", [trace["trajectory_id"] for trace in pilot])
    requested = pilot if args.pilot_only else traces
    with staged_games(data_root, requested) as local_root, journal_path.open("a", buffering=1024 * 1024) as journal:
        start = time.monotonic()
        # Restart workers regularly to bound native parser/state caches.
        with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=25) as pool:
            def run_batch(batch, phase):
                pending = [trace for trace in batch if trace["trajectory_id"] not in completed]
                arguments = ((trace, local_root, provenance) for trace in pending)
                for index, episode in enumerate(pool.imap_unordered(replay_worker, arguments, chunksize=1), 1):
                    completed[episode["trajectory_id"]] = episode
                    journal.write(json.dumps(episode) + "\n")
                    if index % 100 == 0 or index == len(pending):
                        journal.flush()
                        progress = {"phase": phase, "completed": len(completed), "total": len(traces), "elapsed_seconds": round(time.monotonic() - start, 1)}
                        write_json(output / "progress.json", progress)
                        print("Progress: " + json.dumps(progress), flush=True)

            run_batch(pilot, "pilot")
            journal.flush()
            pilot_results = [completed[trace["trajectory_id"]] for trace in pilot]
            report = replay_report(pilot_results)
            report["elapsed_seconds"] = round(time.monotonic() - start, 1)
            write_json(output / "pilot_report.json", report)
            print("Pilot: " + json.dumps(report), flush=True)
            if report["failed_trajectories"]:
                raise ValueError(f"Pilot replay failed; inspect {journal_path}. Full replay paused.")
            if args.pilot_only:
                return
            run_batch(traces, "full")
    ordered = [completed[trace["trajectory_id"]] for trace in traces]
    for success, name in ((True, "alfworld_train.jsonl"), (False, "failures.jsonl")):
        temporary = output / (name + ".tmp")
        with temporary.open("w") as destination:
            for episode in ordered:
                if episode["success"] == success:
                    destination.write(json.dumps(episode) + "\n")
        temporary.replace(output / name)
    report = replay_report(ordered)
    report["missing_successful_training_games"] = sorted(manifests["train"].keys() - {episode["task_id"] for episode in ordered if episode["success"]})
    report["source"] = provenance
    write_json(output / "report.json", report)
    print("Final report: " + json.dumps({key: value for key, value in report.items() if key not in ("source", "missing_successful_training_games")}, indent=2), flush=True)
    print(f"Outputs saved to {output}", flush=True)


if __name__ == "__main__":
    main()
