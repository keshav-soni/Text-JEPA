"""Unit tests for trajectory collection."""

import os
import tempfile
import pytest
from data.collect_trajectories import generate_synthetic_alfworld_episode, collect_dataset
from data.dataset import TrajectoryDataset


def test_generate_synthetic_episode():
    ep = generate_synthetic_alfworld_episode(task_idx=1)
    assert "task_id" in ep
    assert "task_desc" in ep
    assert len(ep["steps"]) >= 4
    # Last step must have action == None
    assert ep["steps"][-1]["action"] is None


def test_collect_dataset_and_load():
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        tmp_path = f.name

    try:
        collect_dataset(output_path=tmp_path, num_episodes=5, seed=123)
        assert os.path.exists(tmp_path)

        dataset = TrajectoryDataset(tmp_path, horizon_k=3)
        assert len(dataset) > 0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
