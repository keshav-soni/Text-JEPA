"""Prepare official game assets and split manifests; never collect trajectories."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Same game archives used by upstream alfworld-download. No expert datasets,
# pretrained agents, or visual detector weights are downloaded.
ASSETS = {
    "json_2.1.1_json.zip": "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip",
    "json_2.1.3_tw-pddl.zip": "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip",
}
SPLITS = {
    "train": "train",
    "valid_seen": "eval_in_distribution",
    "valid_unseen": "eval_out_of_distribution",
}


def prepare_assets(data_root):
    downloads = data_root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in ASSETS.items():
        archive = downloads / name
        if not archive.exists():
            print(f"Downloading {name}", flush=True)
            temporary = archive.with_suffix(".zip.partial")
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            temporary.replace(archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        marker = downloads / (name + ".extracted")
        if not marker.exists() or marker.read_text().strip() != digest:
            print(f"Extracting {name}", flush=True)
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    target = (data_root / member.filename).resolve()
                    if not target.is_relative_to(data_root.resolve()):
                        raise ValueError(f"Archive member escapes data root: {member.filename}")
                bundle.extractall(data_root)
            marker.write_text(digest + "\n")
        records.append({"url": url, "sha256": digest})

    (downloads / "sources.json").write_text(json.dumps(records, indent=2) + "\n")


def prepare_logic(data_root):
    from alfworld.info import ALFRED_PDDL_PATH, ALFRED_TWL2_PATH
    logic = data_root / "logic"
    logic.mkdir(exist_ok=True)
    for source in (ALFRED_PDDL_PATH, ALFRED_TWL2_PATH):
        shutil.copyfile(source, logic / Path(source).name)


def build_manifests(config, data_root):
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    manifests = {}
    for split, mode in SPLITS.items():
        environment = AlfredTWEnv(config, train_eval=mode)
        games = []
        for filename in sorted(environment.game_files):
            game = Path(filename)
            task_dir, trial_dir = game.parts[-3:-1]
            with (game.parent / "traj_data.json").open() as source:
                metadata = json.load(source)
            games.append({
                "game_id": f"{task_dir}/{trial_dir}",
                "game_file": game.relative_to(data_root).as_posix(),
                "task_type": metadata["task_type"],
            })
        ids = [game["game_id"] for game in games]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Empty or duplicate game IDs in {split}")
        manifests[split] = {"split": split, "num_games": len(games), "games": games}

    seen = set()
    for split, manifest in manifests.items():
        ids = {game["game_id"] for game in manifest["games"]}
        if seen & ids:
            raise ValueError(f"Game IDs overlap across splits: {split}")
        seen.update(ids)
    destination = data_root / "manifests"
    destination.mkdir(exist_ok=True)
    summary = {"packages": {name: importlib.metadata.version(name) for name in ("alfworld", "textworld")}, "splits": {}}
    for split, manifest in manifests.items():
        path = destination / (split + ".json")
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        summary["splits"][split] = {
            "num_games": manifest["num_games"],
            "task_types": dict(Counter(game["task_type"] for game in manifest["games"])),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return manifests


def smoke_test(config, data_root, manifest):
    """Reset one official game and issue look, without invoking an expert."""
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    # Limit loader enumeration to the selected trial instead of rescanning train.
    config = dict(config, dataset=dict(config["dataset"]))
    game_file = data_root / manifest["games"][0]["game_file"]
    config["dataset"]["data_path"] = str(game_file.parent)
    environment = AlfredTWEnv(config, train_eval="train")
    env = environment.init_env(batch_size=1)
    try:
        observations, info = env.reset()
        assert observations[0] and info["extra.gamefile"][0]
        assert "extra.expert_plan" not in info
        next_observations, scores, dones, _ = env.step(["look"])
        assert next_observations[0]
        print(f"Reset/step passed: {manifest['games'][0]['game_id']}", flush=True)
    finally:
        env.close()


def check_setup(config, data_root, run_smoke_test):
    manifests = build_manifests(config, data_root)
    if run_smoke_test:
        smoke_test(config, data_root, manifests["train"])


def check_locally(config, data_root, run_smoke_test):
    # Lustre metadata scans are slow on Delta. Read the exact pinned archives into
    # node-local storage, use the official loader there, then persist the results.
    with tempfile.TemporaryDirectory(prefix="text-jepa-alfworld-", dir="/tmp") as temporary:
        local_root = Path(temporary)
        for name in ASSETS:
            archive = data_root / "downloads" / name
            if not archive.exists():
                raise FileNotFoundError(f"Missing {archive}; run with --download first")
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    if not (local_root / member.filename).resolve().is_relative_to(local_root):
                        raise ValueError(f"Archive member escapes data root: {member.filename}")
                bundle.extractall(local_root)
        shutil.copytree(data_root / "logic", local_root / "logic")
        original_data = os.environ["ALFWORLD_DATA"]
        os.environ["ALFWORLD_DATA"] = str(local_root)
        try:
            check_setup(config, local_root, run_smoke_test)
        finally:
            os.environ["ALFWORLD_DATA"] = original_data
        shutil.copytree(local_root / "manifests", data_root / "manifests", dirs_exist_ok=True)
        print(f"Verified split manifests saved to {data_root / 'manifests'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download official environment assets only")
    parser.add_argument("--smoke-test", action="store_true", help="Reset and step one real game; do not save a trajectory")
    parser.add_argument("--stage-local", action="store_true", help="Verify from official archives in node-local /tmp, then save manifests persistently")
    args = parser.parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    if not os.environ.get("ALFWORLD_DATA"):
        parser.error("ALFWORLD_DATA is not set; source env.sh first")
    data_root = Path(os.environ["ALFWORLD_DATA"]).resolve()
    if args.download:
        prepare_assets(data_root)
    prepare_logic(data_root)
    with (ROOT / "configs/alfworld.yaml").open() as source:
        config = yaml.safe_load(source)
    if args.stage_local:
        check_locally(config, data_root, args.smoke_test)
    else:
        check_setup(config, data_root, args.smoke_test)


if __name__ == "__main__":
    main()
