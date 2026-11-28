"""Build BabyAI LLM-decoder tasks from collected trajectories (no env replay).

Mirrors data/decoder_tasks/alfworld schema so train/infer scripts can be reused
with BabyAI-specific prompts and answer types.

Tasks
-----
- reconstruction (implicit; scored from frames.obs)
- holding: held object name or ``none``
- holding_correct: yes/no for mission object in hand
- dist_to_target: Manhattan distance as a single integer string
- inverse: command between consecutive states

``previous_valid`` is omitted: Local Bot demos in this corpus have ~0 invalid
actions, so the label is uninformative without injected failures.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = {
    "holding": (
        "Which object are you holding? Answer with the color and type "
        "(for example: red ball), or none if empty-handed."
    ),
    "holding_correct": (
        "Are you holding the object required by the mission? Answer yes or no."
    ),
    "dist_to_target": (
        "What is the Manhattan distance to the mission target? "
        "Answer with a single integer."
    ),
    "inverse": (
        "Which single BabyAI-Text command took you from the first state to the "
        "second? Output only the command."
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_episodes(path: Path) -> list[dict]:
    episodes = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                episodes.append(json.loads(line))
    return episodes


def writeline(stream, value) -> None:
    stream.write(json.dumps(value, separators=(",", ":")) + "\n")


def emit(episodes: list[dict], split: str, files, counters: Counter, offset: Counter) -> None:
    for ep in episodes:
        tid = ep["trajectory_id"]
        game = ep["task_id"]
        goal = ep["task_desc"]
        steps = ep["steps"]
        for t, step in enumerate(steps):
            row = offset["current"]
            offset["current"] += 1
            current = {"view": "current", "row": row}
            holding = step.get("holding")
            frame = {
                "trajectory_id": tid,
                "timestep": t,
                "game": game,
                "task_type": ep["task_type"],
                "split": split,
                "obs": step["obs"],
                "action": step.get("action"),
                "goal": goal,
                "current": row,
                "holding": holding,
                "holding_correct_instance": bool(step.get("holding_correct_instance")),
                "dist_to_target": int(step["dist_to_target"]),
                "dist_to_target_bin": step.get("dist_to_target_bin"),
                "valid_action": bool(step.get("valid_action", True)),
            }
            writeline(files["frames"], frame)

            def add(task, answers, family="state", inputs=None, **meta):
                example = {
                    "id": f"{tid}/{t}/{task}",
                    "trajectory_id": tid,
                    "timestep": t,
                    "game": game,
                    "task_type": ep["task_type"],
                    "task": task,
                    "inputs": inputs or [current],
                    "prompt": PROMPTS[task],
                    "answers": answers,
                    **meta,
                }
                writeline(files[split, family], example)
                counters[split][task] += 1

            add("holding", [holding if holding else "none"])
            add(
                "holding_correct",
                ["yes" if step.get("holding_correct_instance") else "no"],
            )
            add("dist_to_target", [str(int(step["dist_to_target"]))])
            if t:
                prev = steps[t - 1]
                assert prev.get("action") is not None
                add(
                    "inverse",
                    [prev["action"]],
                    family="inverse",
                    admissible=bool(prev.get("valid_action", True)),
                    inputs=[{"view": "current", "row": row - 1}, current],
                )
        counters[split]["trajectories"] += 1
        counters[split]["frames"] += len(steps)


def build(args) -> None:
    train = load_episodes(args.train)
    dev = load_episodes(args.val)
    test = load_episodes(args.test)
    assert train and dev and test
    train_ids = {e["trajectory_id"] for e in train}
    dev_ids = {e["trajectory_id"] for e in dev}
    test_ids = {e["trajectory_id"] for e in test}
    assert train_ids.isdisjoint(dev_ids)
    assert test_ids.isdisjoint(train_ids | dev_ids)

    args.out.mkdir(parents=True, exist_ok=True)
    blocked = [
        p.name
        for p in args.out.iterdir()
        if p.name.endswith(".gz") or p.name in {"manifest.json", "split.json"}
    ]
    if blocked:
        raise FileExistsError(f"{args.out} already has {sorted(blocked)}")

    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        staging = Path(tmp) / "data"
        staging.mkdir()
        counts = {part: Counter() for part in ("train", "dev", "test")}
        offset = Counter()
        with ExitStack() as stack:
            files = {}

            def writer(name):
                return stack.enter_context(
                    gzip.open(staging / name, "wt", compresslevel=6)
                )

            files["frames"] = writer("frames.jsonl.gz")
            for part in counts:
                for family in ("state", "inverse"):
                    files[part, family] = writer(f"{family}_{part}.jsonl.gz")
            emit(train, "train", files, counts, offset)
            emit(dev, "dev", files, counts, offset)
            emit(test, "test", files, counts, offset)

        split = {
            "environment": "babyai",
            "assignment": {
                **{tid: "train" for tid in sorted(train_ids)},
                **{tid: "dev" for tid in sorted(dev_ids)},
                **{tid: "test" for tid in sorted(test_ids)},
            },
        }
        save(staging / "split.json", split)
        manifest = {
            "environment": "babyai",
            "counts": {k: dict(v) for k, v in counts.items()},
            "games": {
                "train": len({e["task_id"] for e in train}),
                "dev": len({e["task_id"] for e in dev}),
                "test": len({e["task_id"] for e in test}),
            },
            "trajectories": {
                "train": len(train),
                "dev": len(dev),
                "test": len(test),
            },
            "views": dict(offset),
            "tasks": sorted(PROMPTS),
            "train_sha256": digest(args.train),
            "val_sha256": digest(args.val),
            "test_sha256": digest(args.test),
            "split_sha256": digest(staging / "split.json"),
            "generator_sha256": digest(Path(__file__)),
            "notes": (
                "previous_valid omitted (Bot demos have essentially no invalid actions). "
                "Answers come from engine fields stored on trajectories."
            ),
            "sha256": {p.name: digest(p) for p in sorted(staging.glob("*.gz"))},
        }
        manifest["sha256"]["split.json"] = digest(staging / "split.json")
        save(staging / "manifest.json", manifest)
        for path in staging.iterdir():
            os.replace(path, args.out / path.name)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "views": dict(offset),
                "counts": {k: dict(v) for k, v in counts.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "data/trajectories/babyai_train.jsonl",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=ROOT / "data/trajectories/babyai_val.jsonl",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=ROOT / "data/trajectories/babyai_test.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/decoder_tasks/babyai",
    )
    build(parser.parse_args())
