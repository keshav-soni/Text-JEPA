"""Export BabyAI engine-fact probe labels from collected trajectories.

Archived engine fields (also used for distance evaluation):
  - holding_correct_instance: carrying matches the task primary ObjDesc
  - dist_to_target_bin: manhattan distance to primary target, binned {1,2,3,>=4}

The current probe runner joins these frames with the trajectory to derive relative heading.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data/probes/babyai_engine_facts"
DIST_BINS = ("1", "2", "3", ">=4")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_step(step: dict) -> dict:
    if "holding_correct_instance" not in step or "dist_to_target_bin" not in step:
        raise ValueError(
            "Missing engine-fact probe fields; re-collect with collect_babyai.py v3+"
        )
    bin_name = step["dist_to_target_bin"]
    if bin_name not in DIST_BINS:
        raise ValueError(f"Unexpected dist_to_target_bin={bin_name!r}")
    return {
        "holding_correct_instance": bool(step["holding_correct_instance"]),
        "dist_to_target": step.get("dist_to_target"),
        "dist_to_target_bin": bin_name,
        "target_name": step.get("target_name"),
        "target_positions": step.get("target_positions"),
        "holding_object": step.get("holding"),
        "holding_anything": step.get("holding") is not None,
        "agent_pos": step.get("agent_pos"),
    }


def label_episode(episode: dict, split: str) -> list[dict]:
    rows = []
    for timestep, step in enumerate(episode["steps"]):
        labels = label_step(step)
        rows.append(
            {
                "trajectory_id": episode["trajectory_id"],
                "task_id": episode["task_id"],
                "task_type": episode.get("task_type"),
                "task_desc": episode.get("task_desc"),
                "official_split": episode.get("official_split"),
                "split": split,
                "timestep": timestep,
                "obs": step["obs"],
                "action": step.get("action"),
                "terminal": step.get("action") is None,
                **labels,
            }
        )
    return rows


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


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
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if not args.train.is_file():
        raise SystemExit(f"Missing train trajectories: {args.train}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for path, split in ((args.train, "probe_train"), (args.test, "probe_eval")):
        if not path.is_file():
            continue
        for episode in load_jsonl(path):
            if episode.get("task_type") == "open":
                continue
            examples.extend(label_episode(episode, split))

    out = args.output_dir / "labelled_frames.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as handle:
        for row in examples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    holding_yes = sum(int(r["holding_correct_instance"]) for r in examples)
    bin_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for row in examples:
        bin_counts[row["dist_to_target_bin"]] = bin_counts.get(row["dist_to_target_bin"], 0) + 1
        type_counts[row["task_type"]] = type_counts.get(row["task_type"], 0) + 1

    split = {
        "seed": 42,
        "grouping": "train/test trajectory files",
        "probe_train_source": str(args.train),
        "probe_eval_source": str(args.test) if args.test.is_file() else None,
        "assignment_rule": "train jsonl -> probe_train; test jsonl -> probe_eval",
        "counts": {
            "frames": len(examples),
            "probe_train": sum(r["split"] == "probe_train" for r in examples),
            "probe_eval": sum(r["split"] == "probe_eval" for r in examples),
            "holding_correct_instance": holding_yes,
            "dist_to_target_bin": bin_counts,
            "task_type": type_counts,
        },
    }
    (args.output_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")

    summary = {
        "status": "ok",
        "probes": ["relative_heading", "dist_to_target_bin"],
        "dist_bins": list(DIST_BINS),
        "frames": len(examples),
        "labelled_frames_sha256": digest(out),
        "train_sha256": digest(args.train),
        "test_sha256": digest(args.test) if args.test.is_file() else None,
        "outputs": {
            "labelled_frames": str(out.relative_to(ROOT)),
            "split": str((args.output_dir / "split.json").relative_to(ROOT)),
        },
    }
    (args.output_dir / "labels_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "README.md").write_text(
        "# BabyAI engine-fact probes\n\n"
        "- `relative_heading` is computed by the probe runner from current and initial facing.\n"
        "- `holding_correct_instance` is retained for the historical probes and visibility slices.\n"
        "- `dist_to_target_bin`: manhattan to primary target in {1,2,3,>=4} "
        "(d==0 merges into 1)\n"
        "- No open-door episodes\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
