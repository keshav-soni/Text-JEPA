"""Validate BabyAI JSONL trajectories against the shared Text-JEPA schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_EPISODE = {
    "trajectory_id",
    "task_id",
    "task_type",
    "task_desc",
    "split",
    "steps",
    "success",
}
REQUIRED_STEP = {"obs", "action"}


def load_jsonl(path: Path) -> list[dict]:
    episodes = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                episodes.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return episodes


def check_episode(episode: dict, path: Path, index: int, min_transitions: int) -> None:
    missing = REQUIRED_EPISODE - set(episode)
    if missing:
        raise ValueError(f"{path} episode {index}: missing {sorted(missing)}")
    steps = episode["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{path} episode {index}: steps must be a non-empty list")
    transitions = sum(1 for step in steps if step.get("action") is not None)
    if transitions < min_transitions:
        raise ValueError(
            f"{path} episode {index}: need >= {min_transitions} actions, found {transitions}"
        )
    for step_index, step in enumerate(steps):
        missing_step = REQUIRED_STEP - set(step)
        if missing_step:
            raise ValueError(
                f"{path} episode {index} step {step_index}: missing {sorted(missing_step)}"
            )
        if not isinstance(step["obs"], str) or not step["obs"].strip():
            raise ValueError(f"{path} episode {index} step {step_index}: empty obs")


def check_disjoint(train: list[dict], test: list[dict]) -> None:
    train_ids = {ep["task_id"] for ep in train}
    test_ids = {ep["task_id"] for ep in test}
    overlap = train_ids & test_ids
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"train/test task_id overlap ({len(overlap)}), e.g. {sample}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "data/trajectories/babyai_train.jsonl",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=ROOT / "data/trajectories/babyai_test.jsonl",
    )
    parser.add_argument(
        "--min-transitions",
        type=int,
        default=3,
        help="Minimum actions per episode for K=3 windows",
    )
    args = parser.parse_args()

    if not args.train.is_file():
        raise SystemExit(f"Missing train file: {args.train}")

    train = load_jsonl(args.train)
    for index, episode in enumerate(train):
        check_episode(episode, args.train, index, args.min_transitions)

    test = []
    if args.test.is_file():
        test = load_jsonl(args.test)
        for index, episode in enumerate(test):
            check_episode(episode, args.test, index, args.min_transitions)
        check_disjoint(train, test)

    print(
        json.dumps(
            {
                "train_episodes": len(train),
                "test_episodes": len(test),
                "min_transitions": args.min_transitions,
                "ok": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
