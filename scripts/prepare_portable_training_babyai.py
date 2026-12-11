"""Prepare BabyAI world-model runs without touching the ALFWorld helper.

Points train_updates.py at:
- config: configs/babyai_fixed_mean.json
- dataset: data/trajectories/babyai_train.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/babyai_fixed_mean.json"
DEFAULT_DATASET = ROOT / "data/trajectories/babyai_train.jsonl"
DEFAULT_TEST = ROOT / "data/trajectories/babyai_test.jsonl"


def frozen_backbone(manifest: dict) -> str:
    if manifest["model"].get("observation_pooling") != "masked_mean" or manifest["sigreg_weight"] != 0:
        raise ValueError("BabyAI requires frozen masked-mean observations and prediction loss alone")
    path = Path(manifest["backbone"])
    if not path.is_dir() and path.parent.name == "snapshots":
        path = ROOT / ".cache/runtime/hf-home/hub" / path.parent.parent.name / "snapshots" / path.name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing BabyAI backbone snapshot: {path}")
    return str(path)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def freeze_source(run: Path, root: Path = ROOT) -> dict:
    files = [root / name for name in ["train.py", "evaluate.py",
             "requirements-training.lock.txt", "requirements-results.txt"]]
    for folder in ["scripts", "models", "data", "losses"]:
        files.extend(sorted((root / folder).glob("*.py")))
    hashes = {}
    for path in files:
        if not path.is_file():
            continue
        target = run / "source" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(path.relative_to(root))] = digest(target)
    return hashes


def load_episodes(dataset: Path) -> list[dict]:
    episodes = []
    with dataset.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            episodes.append(json.loads(line))
    return episodes


def verify_babyai_dataset(dataset: Path) -> list[dict]:
    if not dataset.is_file():
        raise FileNotFoundError(
            f"Missing BabyAI dataset: {dataset}. "
            "Collect trajectories with scripts/collect_babyai.py first."
        )
    episodes = load_episodes(dataset)
    if not episodes:
        raise ValueError(f"Empty dataset: {dataset}")
    for episode in episodes:
        if episode.get("split") != "train" or episode.get("official_split") != "train":
            raise ValueError(
                f"Non-train episode in {dataset}: {episode.get('task_id')} "
                f"split={episode.get('split')} official_split={episode.get('official_split')}"
            )
    return episodes


def babyai_split(train_episodes: list[dict], test_path: Path, seed: int) -> dict:
    train_ids = sorted({ep["task_id"] for ep in train_episodes})
    eval_ids = []
    if test_path.is_file():
        eval_ids = sorted({ep["task_id"] for ep in load_episodes(test_path)})
    overlap = set(train_ids) & set(eval_ids)
    if overlap:
        raise ValueError(f"train/test task_id overlap: {sorted(overlap)[:5]}")
    return {
        "seed": seed,
        "train_game_ids": train_ids,
        "eval_game_ids": eval_ids,
        "n_train_episodes": len(train_episodes),
        "n_eval_episodes": len(eval_ids),
        "environment": "babyai",
    }


def prepare_world_model(run: Path, config_path: Path, dataset: Path, backbone: Path,
                        test_path: Path = DEFAULT_TEST) -> list[str]:
    config = load(config_path)
    frozen_backbone(dict(config, backbone=str(backbone)))
    if config.get("sigreg_batch_scaling"):
        raise ValueError("BabyAI portable recipe keeps sigreg_batch_scaling=false")
    train_episodes = verify_babyai_dataset(dataset)
    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run)
    # Keep only keys train_updates expects from the ALFWorld recipe.
    train_config = {k: v for k, v in config.items() if k not in {"dataset", "probes"}}
    save(run / "config.yaml", train_config)
    split = babyai_split(train_episodes, test_path, train_config.get("seed", 42))
    save(run / "split.json", split)
    save(run / "training_ids.json", split["train_game_ids"])
    save(
        run / "run.json",
        dict(
            workflow="fixed_update_training",
            environment="babyai",
            experiment=run.name,
            dataset=str(dataset.resolve()),
            dataset_sha256=digest(dataset),
            backbone=str(backbone.resolve()),
            training_manifest_sha256=None,
            held_out=True,
            split_sha256=digest(run / "split.json"),
            source_sha256=sources,
            batch_size=train_config["batch_size"],
            learning_rate=train_config["learning_rate"],
            sigreg_weight=train_config["sigreg_weight"],
            updates=train_config["updates"],
            warmup_updates=train_config.get("warmup_updates"),
            model=train_config["model"],
            sigreg_scope=train_config.get("sigreg_scope"),
            sigreg_batch_scaling=False,
            probes=config.get("probes", ["relative_heading", "dist_to_target_bin"]),
        ),
    )
    return [
        sys.executable,
        "-u",
        str(run / "source/scripts/train_updates.py"),
        "--run-dir",
        str(run),
        "--max-seconds",
        "2147483647",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    commands.add_parser("verify-data", help="Check that the BabyAI train JSONL exists and parses")
    world = commands.add_parser("world-model", help="Prepare a BabyAI world-model run directory")
    world.add_argument("--run-dir", type=Path, required=True)
    world.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    world.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    world.add_argument("--test-dataset", type=Path, default=DEFAULT_TEST)
    world.add_argument(
        "--backbone",
        type=Path,
        default=os.environ.get("TEXT_JEPA_BACKBONE"),
        help="Local encoder snapshot (same convention as ALFWorld portable training)",
    )
    args = parser.parse_args()

    if args.kind == "verify-data":
        episodes = verify_babyai_dataset(DEFAULT_DATASET)
        print(f"Verified BabyAI dataset with {len(episodes)} episodes: {DEFAULT_DATASET}")
        return

    if args.backbone is None or not Path(args.backbone).is_dir():
        parser.error("Set TEXT_JEPA_BACKBONE or --backbone to a local encoder snapshot")
    run = args.run_dir.resolve()
    if run.exists():
        parser.error("Choose a new run directory; existing experiments are never overwritten")
    command = prepare_world_model(
        run, args.config, args.dataset, Path(args.backbone), test_path=args.test_dataset
    )
    import shlex

    print("Prepared a fresh BabyAI run; no training was started. Run on a GPU:")
    print(shlex.join(command))


if __name__ == "__main__":
    main()
