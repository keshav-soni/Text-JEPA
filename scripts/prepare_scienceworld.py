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
MIN_TRANSITIONS = 3

DEFAULT_TASKS = (
    "boil",
    "melt",
    "freeze",
    "use-thermometer",
    "measure-melting-point-known-substance",
    "chemistry-mix",
    "chemistry-mix-paint-secondary-color",
    "grow-plant",
    "grow-fruit",
    "find-living-thing",
    "find-non-living-thing",
    "find-plant",
)

SCORE_BINS = ("low", "mid", "high")


def score_bin(score):
    if score is None or score < 0:
        return None
    if score <= 49:
        return "low"
    if score <= 99:
        return "mid"
    return "high"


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


def is_eligible(trace, min_transitions=MIN_TRANSITIONS):
    if trace.get("error"):
        return False
    if trace.get("score") is not None and trace["score"] < 0:
        return False
    return len(trace.get("transitions") or []) >= min_transitions


def stratified_take(traces, limit, rng):
    """Keep up to `limit` traces, drawing evenly across score bins when possible."""
    if limit is None or len(traces) <= limit:
        return list(traces)
    buckets = {name: [] for name in SCORE_BINS}
    for trace in traces:
        bucket = score_bin(trace.get("score"))
        if bucket is not None:
            buckets[bucket].append(trace)
    for name in SCORE_BINS:
        rng.shuffle(buckets[name])
    chosen = []
    while len(chosen) < limit and any(buckets.values()):
        for name in SCORE_BINS:
            if buckets[name] and len(chosen) < limit:
                chosen.append(buckets[name].pop())
    return chosen


def write_episode(trace, split, trajectories, labels, episode_id=None):
    game_id = f"{trace['task']}/{trace['variation']}"
    episode_id = episode_id or game_id
    frames = [trace["initial"], *trace["transitions"]]
    actions = [row["action"] for row in trace["transitions"]]
    episode = {
        "trajectory_id": episode_id,
        "task_id": game_id,
        "task_type": trace["task"],
        "task_desc": trace["goal"].removeprefix("Task Description:").strip(),
        "official_split": split,
        "split": split,
        "score": trace.get("score"),
        "done": trace.get("done"),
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
    stats[f"score_bin_{score_bin(trace.get('score'))}"] += 1
    for start, end in zip(frames, frames[3:]):
        stats["windows"] += 1
        stats["room_changes"] += start["room"] != end["room"]
        before = Counter(line.strip() for line in start["inventory"].splitlines()[1:])
        after = Counter(line.strip() for line in end["inventory"].splitlines()[1:])
        stats["inventory_text_changes"] += before != after
        stats["inventory_count_changes"] += sum(before.values()) != sum(after.values())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        help="Task names (default: 12-task expanded set)",
    )
    parser.add_argument("--limit-per-split", nargs=3, type=int, metavar=("TRAIN", "DEV", "TEST"))
    parser.add_argument("--min-transitions", type=int, default=MIN_TRANSITIONS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit_per_split and min(args.limit_per_split) < 1:
        parser.error("split limits must be positive")
    if args.min_transitions < 1:
        parser.error("min-transitions must be positive")
    rng = random.Random(args.seed)

    env = ScienceWorldEnv()
    try:
        available_tasks = env.get_task_names()
        tasks = list(dict.fromkeys(args.tasks))
        unknown = set(tasks) - set(available_tasks)
        if unknown:
            parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")

        args.out.mkdir(parents=True, exist_ok=False)
        report = {
            "seed": args.seed,
            "min_transitions": args.min_transitions,
            "limit_per_split": args.limit_per_split,
            "admission": "transitions>=min and score>=0; stratified downsample by score bin when limited",
            "tasks": {},
            "skipped": [],
        }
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
                    stats = Counter(attempted=len(variations), eligible=0)
                    eligible = []
                    limit = args.limit_per_split[index] if args.limit_per_split else None
                    for i, variation in enumerate(variations, 1):
                        try:
                            trace = replay(env, task, variation)
                        except Exception as exc:  # noqa: BLE001
                            stats["skipped_error"] += 1
                            report["skipped"].append({
                                "task": task,
                                "variation": variation,
                                "split": split,
                                "error": f"{type(exc).__name__}: {exc}",
                                "reason": "error",
                            })
                            print(
                                f"{task} {split} {i}/{len(variations)} var={variation} ERROR {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        n_transitions = len(trace.get("transitions") or [])
                        if is_eligible(trace, args.min_transitions):
                            stats["eligible"] += 1
                            if limit is None:
                                stats.update(write_episode(trace, split, *outputs[split]))
                                outputs[split][0].flush()
                                outputs[split][1].flush()
                            else:
                                eligible.append(trace)
                            print(
                                f"{task} {split} {i}/{len(variations)} var={variation} "
                                f"score={trace.get('score')} done={trace.get('done')} "
                                f"transitions={n_transitions} kept",
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            reason = "error" if trace.get("error") else (
                                "negative_score" if (trace.get("score") is not None and trace["score"] < 0)
                                else "short"
                            )
                            stats[f"skipped_{reason}"] += 1
                            report["skipped"].append({
                                "task": task,
                                "variation": variation,
                                "split": split,
                                "score": trace.get("score"),
                                "done": trace.get("done"),
                                "transitions": n_transitions,
                                "error": trace.get("error"),
                                "reason": reason,
                            })
                            print(
                                f"{task} {split} {i}/{len(variations)} var={variation} "
                                f"score={trace.get('score')} transitions={n_transitions} skip={reason}",
                                file=sys.stderr,
                                flush=True,
                            )
                    if limit is not None:
                        kept = stratified_take(eligible, limit, rng)
                        stats["dropped_for_limit"] = max(0, len(eligible) - len(kept))
                        for trace in kept:
                            stats.update(write_episode(trace, split, *outputs[split]))
                        outputs[split][0].flush()
                        outputs[split][1].flush()
                    report["tasks"][task][split] = dict(stats)
                    print(task, split, "SUMMARY", dict(stats), file=sys.stderr, flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
