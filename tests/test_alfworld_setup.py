"""Check split manifest integrity without downloading data or running experts."""

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def setup_module():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/prepare_alfworld.py"))


def install_loader(monkeypatch, files):
    class Loader:
        def __init__(self, config, train_eval):
            self.game_files = files[train_eval]
    monkeypatch.setitem(sys.modules, "alfworld.agents.environment.alfred_tw_env", SimpleNamespace(AlfredTWEnv=Loader))


def game(root, split, task, trial):
    directory = root / "json_2.1.1" / split / task / trial
    directory.mkdir(parents=True)
    (directory / "traj_data.json").write_text(json.dumps({"task_type": "pick_and_place_simple"}))
    return str(directory / "game.tw-pddl")


def test_manifests_preserve_full_game_ids(setup_module, tmp_path, monkeypatch):
    files = {
        "train": [game(tmp_path, "train", "task", "trial_2"), game(tmp_path, "train", "task", "trial_1")],
        "eval_in_distribution": [game(tmp_path, "valid_seen", "task", "trial_3")],
        "eval_out_of_distribution": [game(tmp_path, "valid_unseen", "task", "trial_4")],
    }
    install_loader(monkeypatch, files)
    manifests = setup_module["build_manifests"]({}, tmp_path)
    train = manifests["train"]
    assert [entry["game_id"] for entry in train["games"]] == ["task/trial_1", "task/trial_2"]
    saved = json.loads((tmp_path / "manifests/train.json").read_text())
    assert saved == train
    assert saved["games"][0]["game_file"] == "json_2.1.1/train/task/trial_1/game.tw-pddl"


def test_manifests_reject_cross_split_leakage(setup_module, tmp_path, monkeypatch):
    files = {
        "train": [game(tmp_path, "train", "task", "same_trial")],
        "eval_in_distribution": [game(tmp_path, "valid_seen", "task", "same_trial")],
        "eval_out_of_distribution": [game(tmp_path, "valid_unseen", "task", "other_trial")],
    }
    install_loader(monkeypatch, files)
    with pytest.raises(ValueError, match="overlap across splits"):
        setup_module["build_manifests"]({}, tmp_path)
    assert not (tmp_path / "manifests").exists()


def test_manifests_reject_missing_assets(setup_module, tmp_path, monkeypatch):
    install_loader(monkeypatch, {mode: [] for mode in setup_module["SPLITS"].values()})
    with pytest.raises(ValueError, match="Empty or duplicate"):
        setup_module["build_manifests"]({}, tmp_path)
