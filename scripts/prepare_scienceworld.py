"""Generate and replay gold paths on the official ScienceWorld splits."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import random
import sys

from scienceworld import ScienceWorldEnv

from replay_scienceworld import replay


SPLITS = ("train", "dev", "test")


def variation_splits(env, task):
    env.load(task)
    splits = {
        "train": set(env.get_variations_train()),
        "dev": set(env.get_variations_dev()),
        "test": set(env.get_variations_test()),
    }
    if len(set.union(*splits.values())) != sum(map(len, splits.values())):
        raise ValueError(f"Official ScienceWorld variations overlap for {task}")
    return splits


def write_episode(trace, split, trajectories, labels):
    episode_id = f"{trace['task']}/{trace['variation']}"
    frames = [trace["initial"], *trace["transitions"]]
    actions = [row["action"] for row in trace["transitions"]]
    episode = {
        "trajectory_id": episode_id,
        "task_id": episode_id,
        "task_type": trace["task"],
        "task_desc": trace["goal"].removeprefix("Task Description:").strip(),
        "official_split": split,
        "split": split,
        "steps": [
            {"obs": frame["observation"], "action": action}
            for frame, action in zip(frames, [*actions, None])
        ],
    }
    state_labels = {
        "trajectory_id": episode_id,
        "states": [
            {"room": frame["room"], "inventory": frame["inventory"]}
            for frame in frames
        ],
    }
    trajectories.write(json.dumps(episode) + "\n")
    labels.write(json.dumps(state_labels) + "\n")

    stats = Counter(episodes=1, transitions=len(actions))
    for start, end in zip(frames, frames[3:]):
        stats["windows"] += 1
        stats["room_changes"] += start["room"] != end["room"]
        # Compare items as a multiset to ignore display-order changes.
        before = Counter(line.strip() for line in start["inventory"].splitlines()[1:])
        after = Counter(line.strip() for line in end["inventory"].splitlines()[1:])
        stats["inventory_text_changes"] += before != after
        stats["inventory_count_changes"] += sum(before.values()) != sum(after.values())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", help="Task names (default: all tasks)")
    parser.add_argument("--limit-per-split", nargs=3, type=int, metavar=("TRAIN", "DEV", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit_per_split and min(args.limit_per_split) < 1:
        parser.error("split limits must be positive")
    rng = random.Random(args.seed)

    env = ScienceWorldEnv()
    try:
        available_tasks = env.get_task_names()
        tasks = list(dict.fromkeys(args.tasks or available_tasks))
        unknown = set(tasks) - set(available_tasks)
        if unknown:
            parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")

        args.out.mkdir(parents=True, exist_ok=False)
        report = {"seed": args.seed, "tasks": {}, "failures": []}
        with ExitStack() as stack:
            outputs = {
                split: [
                    stack.enter_context((args.out / f"{split}{suffix}.jsonl").open("w"))
                    for suffix in ("", "_labels")
                ]
                for split in SPLITS
            }
            for task in tasks:
                report["tasks"][task] = {}
                task_splits = variation_splits(env, task)
                for index, split in enumerate(SPLITS):
                    variations = sorted(task_splits[split])
                    if args.limit_per_split and len(variations) > args.limit_per_split[index]:
                        variations = sorted(rng.sample(variations, args.limit_per_split[index]))
                    stats = Counter(attempted=len(variations))
                    for variation in variations:
                        trace = replay(env, task, variation)
                        if trace.get("done") and trace["score"] == 100:
                            stats.update(write_episode(trace, split, *outputs[split]))
                        else:
                            stats["failed"] += 1
                            report["failures"].append({
                                "task": task,
                                "variation": variation,
                                "split": split,
                                "score": trace.get("score"),
                                "done": trace.get("done"),
                                "error": trace.get("error"),
                            })
                    report["tasks"][task][split] = dict(stats)
                    print(task, split, dict(stats), file=sys.stderr, flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
