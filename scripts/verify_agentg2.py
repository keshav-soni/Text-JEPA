"""Independently check training-only membership, source actions, and replay exports."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import random
import zipfile

from import_agentg2 import FILENAME, GAME_ARCHIVE, GIT_BLOB, REVISION, audit_rows, load_manifests, sha256, staged_games


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def verify(output, data_root):
    provenance = json.loads((output / "provenance.json").read_text())
    manifests, hashes = load_manifests(data_root)
    assert provenance["manifest_sha256"] == hashes
    payload = (output / "raw" / FILENAME).read_bytes()
    assert sha256(payload) == provenance["source_sha256"]
    assert hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == GIT_BLOB
    source = [json.loads(line) for line in payload.splitlines() if line.strip()]
    traces, audit = audit_rows(source, manifests)
    assert not audit["rejected_records"]
    expected = {trace["trajectory_id"]: trace for trace in traces}
    successful = read_jsonl(output / "alfworld_train.jsonl")
    failures = read_jsonl(output / "failures.jsonl")
    journal = read_jsonl(output / "replay.jsonl")
    episodes = successful + failures
    assert len(episodes) == len(expected) == len(journal)
    assert len({episode["trajectory_id"] for episode in episodes}) == len(episodes)
    assert {episode["trajectory_id"] for episode in episodes} == expected.keys()
    journal_by_id = {episode["trajectory_id"]: episode for episode in journal}
    assert len(journal_by_id) == len(journal)
    for episode in episodes:
        assert episode == journal_by_id[episode["trajectory_id"]]
        trace = expected[episode["trajectory_id"]]
        assert episode["task_id"] == trace["game_id"]
        assert episode["task_id"] in manifests["train"]
        assert episode["task_id"] not in manifests["valid_seen"]
        assert episode["task_id"] not in manifests["valid_unseen"]
        assert episode["official_split"] == episode["split"] == "train"
        assert episode["task_type"] == trace["task_type"]
        assert episode["source"]["source_rows"] == trace["source_rows"]
        assert all(episode["source"][key] == value for key, value in provenance.items())
    assert all(episode["success"] for episode in successful)
    assert not any(episode["success"] for episode in failures)

    transitions = no_ops = windows = 0
    assert sha256((data_root / "downloads" / GAME_ARCHIVE).read_bytes()) == provenance["game_archive_sha256"]
    with zipfile.ZipFile(data_root / "downloads" / GAME_ARCHIVE) as archive:
        for episode in successful:
            trace = expected[episode["trajectory_id"]]
            steps = episode["steps"]
            assert len(steps) >= 2 and steps[-1]["action"] is None
            assert all(isinstance(step["obs"], str) and step["obs"] for step in steps)
            commands = [step["action"] for step in steps[:-1]]
            assert commands == trace["actions"][:len(commands)]
            assert len(commands) == episode["num_transitions"]
            assert episode["source_action_count"] == len(trace["actions"])
            assert episode["unused_source_actions"] == len(trace["actions"]) - len(commands)
            assert not any(step["done"] or step["success"] for step in steps[:-2])
            assert steps[-2]["done"] and steps[-2]["success"]
            assert episode["termination"] == "success"
            goal = re.search(r"Your task is to:\s*([^\n]+)", steps[0]["obs"])
            assert goal and goal[1].strip() == episode["task_desc"]
            assert "think" not in episode and "thoughts" not in episode
            count = 0
            for index, step in enumerate(steps[:-1]):
                assert step["source_action"] == trace["original_actions"][index]
                assert step["no_op"] == (not step["valid_action"])
                if step["no_op"]:
                    assert steps[index + 1]["obs"] == "Nothing happens."
                    count += 1
            assert count == episode["no_op_transitions"]
            assert sha256(archive.read(trace["game_file"])) == episode["source"]["game_sha256"]
            transitions += len(commands)
            no_ops += count
            windows += max(len(commands) - 2, 0)
    report = json.loads((output / "report.json").read_text())
    assert report["successful_trajectories"] == len(successful)
    assert report["failed_trajectories"] == len(failures)
    assert report["successful_transitions"] == transitions
    assert report["successful_no_op_transitions"] == no_ops
    assert report["three_step_windows"] == windows
    assert report["training_fraction"] == 1.0
    return {
        "verified": True, "source_records": len(source), "training_trajectories": len(successful),
        "unique_training_games": len({episode["task_id"] for episode in successful}),
        "heldout_or_unknown_ids": 0, "failed_trajectories": len(failures),
        "transitions": transitions, "no_op_transitions": no_ops, "three_step_windows": windows,
        "task_types": dict(Counter(episode["task_type"] for episode in successful)),
        "training_file_sha256": sha256((output / "alfworld_train.jsonl").read_bytes()),
    }


def check_observations(output, data_root):
    """Spot-check causal observation/action alignment through upstream Gym API."""
    import numpy as np
    import yaml
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    manifests, _ = load_manifests(data_root)
    episodes = read_jsonl(output / "alfworld_train.jsonl")
    selected = {}
    for episode in episodes:
        selected.setdefault(episode["task_type"], episode)
    sample = list(selected.values())
    noop = next((episode for episode in episodes if episode["no_op_transitions"]), None)
    if noop and noop["trajectory_id"] not in {episode["trajectory_id"] for episode in sample}:
        sample.append(noop)
    games = [manifests["train"][episode["task_id"]] for episode in sample]
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/alfworld.yaml").read_text())
    transitions = 0
    with staged_games(data_root, games) as local, zipfile.ZipFile(data_root / "downloads/json_2.1.1_json.zip") as metadata:
        for episode, game in zip(sample, games):
            game_file = local / game["game_file"]
            relative_metadata = str(Path(game["game_file"]).parent / "traj_data.json")
            (game_file.parent / "traj_data.json").write_bytes(metadata.read(relative_metadata))
            scoped = dict(config, dataset=dict(config["dataset"]))
            scoped["dataset"]["data_path"] = str(game_file.parent)
            random.seed(42)
            np.random.seed(42)
            env = AlfredTWEnv(scoped, train_eval="train").init_env(batch_size=1)
            try:
                obs, info = env.reset()
                assert Path(info["extra.gamefile"][0]).resolve() == game_file.resolve()
                assert "extra.expert_plan" not in info
                for index, step in enumerate(episode["steps"][:-1]):
                    assert obs[0] == step["obs"], (episode["task_id"], index, "prior observation mismatch")
                    valid = step["action"] in info["admissible_commands"][0]
                    assert valid == step["valid_action"]
                    obs, scores, dones, info = env.step([step["action"]])
                    assert obs[0] == episode["steps"][index + 1]["obs"], (episode["task_id"], index, "next observation mismatch")
                    assert float(scores[0]) == step["reward"]
                    assert bool(dones[0]) == step["done"]
                    assert bool(info["won"][0]) == step["success"]
                    transitions += 1
                assert bool(info["won"][0])
            finally:
                env.close()
    return {"matched": True, "trajectories": len(sample), "transitions": transitions,
            "task_types": len(selected), "includes_no_op_trajectory": noop is not None,
            "api": "upstream AlfredTWEnv Gym interface"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-observations", action="store_true", help="Also replay one episode per task type plus a no-op example through the upstream Gym API")
    args = parser.parse_args()
    data_root = Path(os.environ["ALFWORLD_DATA"]).resolve()
    output = args.output_dir or data_root.parent / "datasets" / "agentg2" / REVISION[:12]
    result = verify(output, data_root)
    if args.check_observations:
        result["observation_spot_checks"] = check_observations(output, data_root)
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
