"""Verify complete AgentTraj-L replay records and cross-check the upstream Gym API."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import zipfile

from import_agentg2 import load_manifests, sha256, staged_games, write_json
from import_agenttraj_l import read_jsonl, sequence_key


def gym_checks(run_dir, episodes, manifests, data_root):
    import numpy as np
    import yaml
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    by_type = {}
    for episode in episodes:
        if episode["success"]:
            by_type.setdefault(episode["task_type"], episode)
    for episode in episodes:
        by_type.setdefault(episode["task_type"], episode)
    selected = list(by_type.values())
    for predicate in [lambda e: e["success"] and e["no_op_transitions"] > 0,
                      lambda e: not e["success"]]:
        example = next((e for e in episodes if predicate(e)), None)
        if example and example not in selected:
            selected.append(example)
    games = [manifests["train"][e["task_id"]] for e in selected]
    config = yaml.safe_load((run_dir / "source/alfworld.yaml").read_text())
    transitions = 0
    with staged_games(data_root, games) as local, zipfile.ZipFile(data_root / "downloads/json_2.1.1_json.zip") as metadata:
        for episode, game in zip(selected, games):
            game_file = local / game["game_file"]
            member = str(Path(game["game_file"]).parent / "traj_data.json")
            (game_file.parent / "traj_data.json").write_bytes(metadata.read(member))
            scoped = dict(config, dataset=dict(config["dataset"]))
            scoped["dataset"]["data_path"] = str(game_file.parent)
            random.seed(42)
            np.random.seed(42)
            env = AlfredTWEnv(scoped, train_eval="train").init_env(batch_size=1)
            try:
                obs, info = env.reset()
                assert "extra.expert_plan" not in info
                assert Path(info["extra.gamefile"][0]).resolve() == game_file.resolve()
                for index, step in enumerate(episode["steps"][:-1]):
                    assert obs[0] == step["obs"]
                    assert (step["action"] in info["admissible_commands"][0]) == step["valid_action"]
                    obs, scores, dones, info = env.step([step["action"]])
                    assert obs[0] == episode["steps"][index+1]["obs"]
                    assert float(scores[0]) == step["reward"]
                    assert bool(dones[0]) == step["done"]
                    assert bool(info["won"][0]) == step["success"]
                    transitions += 1
                assert bool(info["won"][0]) == episode["success"]
            finally:
                env.close()
    return dict(matched=True, trajectories=len(selected), transitions=transitions,
                task_types=len(by_type), api="upstream AlfredTWEnv Gym",
                includes_failure=any(not e["success"] for e in selected),
                includes_noop=any(e["no_op_transitions"] for e in selected))


def verify(run_dir, spot_check=True):
    run = json.loads((run_dir / "run.json").read_text())
    data_root = Path(run["data_root"])
    manifests, manifest_hashes = load_manifests(data_root)
    assert manifest_hashes == run["manifest_sha256"]
    raw = Path(run["raw_source"]).read_bytes()
    assert sha256(raw) == run["raw_source_sha256"]
    source = json.loads(raw)
    candidate_bytes = Path(run["candidate_path"]).read_bytes()
    assert sha256(candidate_bytes) == run["candidate_sha256"]
    candidates = {c["trajectory_id"]: c for c in map(json.loads, candidate_bytes.splitlines())}
    successes = read_jsonl(run_dir / "successful_replays.jsonl")
    failures = read_jsonl(run_dir / "failed_replays.jsonl")
    journal = read_jsonl(run_dir / "replay.jsonl")
    episodes = successes + failures
    expected_count = run["expected_candidates"]
    assert len(candidates) == len(episodes) == len(journal) == expected_count
    journal_by_id = {e["trajectory_id"]: e for e in journal}
    assert len(journal_by_id) == expected_count and journal_by_id.keys() == candidates.keys()
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert not provenance["expert_enabled"]
    archive_path = data_root / "downloads/json_2.1.3_tw-pddl.zip"
    assert sha256(archive_path.read_bytes()) == run["game_archive_sha256"]
    with zipfile.ZipFile(archive_path) as archive:
        for episode in episodes:
            assert episode == journal_by_id[episode["trajectory_id"]]
            candidate = candidates[episode["trajectory_id"]]
            game = candidate["game_id"]
            assert game in manifests["train"] and game not in manifests["valid_seen"] and game not in manifests["valid_unseen"]
            assert episode["task_id"] == game and episode["task_type"] == manifests["train"][game]["task_type"]
            assert episode["official_split"] == episode["split"] == "train"
            row = source[candidate["row_index"]]
            assert row["item_id"].replace("_trial_", "/trial_") == game
            # Independent line-based action extraction; do not call importer parser.
            commands = []
            for message in row["conversations"][3::2]:
                lines = message["value"].splitlines()
                action_lines = [i for i, line in enumerate(lines) if re.match(r"^\s*action\s*:", line, re.I)]
                assert len(action_lines) == 1
                index = action_lines[0]
                assert not any(line.strip() for line in lines[index+1:])
                commands.append(lines[index].split(":", 1)[1].strip())
            executed_commands = []
            for command in commands:
                match = re.fullmatch(r"put (.+?) in/on (.+)", command)
                executed_commands.append(f"move {match[1]} to {match[2]}" if match and run.get("action_translation") else command)
            assert executed_commands == candidate["actions"]
            assert sequence_key(game, executed_commands) == episode["trajectory_id"]
            if run.get("action_translation"):
                assert run["action_translation"] == "put_in_on_to_move_to_v1"
                assert sequence_key(game, commands) == candidate["source_trajectory_id"]
            assert episode["source"]["source_rows"] == [candidate["row_index"]]
            assert episode["source"]["source_id"] == row["item_id"]
            assert all(episode["source"][k] == v for k, v in provenance.items())
            steps = episode["steps"]
            assert len(steps) >= 2 and steps[-1]["action"] is None
            assert all(isinstance(s["obs"], str) and s["obs"] for s in steps)
            actions = [s["action"] for s in steps[:-1]]
            assert actions == executed_commands[:len(actions)]
            assert [s["source_action"].strip() for s in steps[:-1]] == commands[:len(actions)]
            if run.get("action_translation"):
                for step in steps[:-1]:
                    changed = step["source_action"].strip() != step["action"]
                    assert step["action_translated"] == changed
                    assert step["translation_rule"] == (run["action_translation"] if changed else None)
            assert len(actions) == episode["num_transitions"]
            assert episode["source_action_count"] == len(commands)
            assert episode["unused_source_actions"] == len(commands)-len(actions)
            assert not any(s["done"] or s["success"] for s in steps[:-2])
            if episode["success"]:
                assert episode["termination"] == "success" and steps[-2]["success"]
            else:
                assert episode["termination"] in ["actions_exhausted", "environment_terminated", "step_limit"]
                assert not steps[-2]["success"]
            for i, step in enumerate(steps[:-1]):
                assert step["no_op"] == (not step["valid_action"])
                if step["no_op"]:
                    assert steps[i+1]["obs"] == "Nothing happens."
            assert episode["no_op_transitions"] == sum(s["no_op"] for s in steps[:-1])
            assert sha256(archive.read(manifests["train"][game]["game_file"])) == episode["source"]["game_sha256"]
            goal = re.search(r"Your task is to:\s*([^\n]+)", steps[0]["obs"])
            assert goal and goal[1].strip() == episode["task_desc"]
    assert all(e["success"] for e in successes) and not any(e["success"] for e in failures)
    replay_report = json.loads((run_dir / "replay_report.json").read_text())
    observed = dict(attempted_trajectories=len(episodes), successful_trajectories=len(successes),
                    failed_trajectories=len(failures), successful_transitions=sum(e["num_transitions"] for e in successes),
                    successful_no_op_transitions=sum(e["no_op_transitions"] for e in successes),
                    three_step_windows=sum(max(0, e["num_transitions"]-2) for e in successes))
    assert all(replay_report[k] == v for k, v in observed.items())
    assert replay_report["all_candidates_attempted"]
    result = dict(verified=True, **observed, training_only=True,
                  source_task_types=dict(Counter(e["task_type"] for e in successes)),
                  journal_sha256=sha256((run_dir / "replay.jsonl").read_bytes()),
                  successful_export_sha256=sha256((run_dir / "successful_replays.jsonl").read_bytes()))
    if spot_check:
        result["observation_spot_checks"] = gym_checks(run_dir, episodes, manifests, data_root)
    write_json(run_dir / "replay_verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir), indent=2), flush=True)
