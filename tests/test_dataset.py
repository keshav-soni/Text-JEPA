"""Unit tests for dataset, tokenizer utilities, and collator."""

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from data.tokenizer_utils import build_history_string, format_step
from data.dataset import TrajectoryDataset, TextJEPACollator


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("roberta-base")


@pytest.fixture
def sample_episodes():
    return [
        {
            "task_id": "test_task_1",
            "task_desc": "put a clean mug on desk 1",
            "steps": [
                {"obs": "You are in the middle of a room. Looking around you see desk 1, countertop 1.", "action": "go to countertop 1"},
                {"obs": "On the countertop 1 you see a mug 1 and a spoon.", "action": "take mug 1"},
                {"obs": "You pick up the mug 1 from the countertop 1.", "action": "go to desk 1"},
                {"obs": "On the desk 1 you see a laptop.", "action": "put mug 1 in/on desk 1"},
                {"obs": "You put the mug 1 on the desk 1.", "action": None},
            ]
        }
    ]


def test_build_history_string_short(tokenizer):
    steps = [
        {"obs": "You are in a room.", "action": "go to table 1"},
        {"obs": "You see a cup.", "action": None},
    ]
    history = build_history_string(
        task_desc="find a cup",
        history_steps=steps,
        max_tokens=480,
        tokenizer=tokenizer,
    )
    assert "Goal: find a cup" in history
    assert "Observation: You are in a room." in history
    assert "Action: go to table 1" in history
    assert "Observation: You see a cup." in history


def test_build_history_string_truncation(tokenizer):
    """Verify that a long trajectory is truncated without losing the goal or initial step."""
    steps = [{"obs": "Initial room observation.", "action": "action 0"}]
    # Add 40 repetitive long steps to easily exceed 100 tokens
    for i in range(1, 40):
        steps.append({
            "obs": f"Step {i} very long description of objects in the room and shelves and counters.",
            "action": f"action {i}",
        })

    history = build_history_string(
        task_desc="find the treasure",
        history_steps=steps,
        max_tokens=80,
        tokenizer=tokenizer,
    )

    # Goal and initial step must be preserved
    assert "Goal: find the treasure" in history
    assert "Initial room observation" in history
    # Must indicate intermediate truncation
    assert "... [intermediate history omitted] ..." in history
    # Most recent step should be preserved
    assert "action 39" in history


def test_trajectory_dataset_sampling(sample_episodes, tokenizer):
    dataset = TrajectoryDataset(
        file_path_or_data=sample_episodes,
        horizon_k=3,
        tokenizer=tokenizer,
    )
    # The episode has 4 action steps: [0->1, 1->2, 2->3, 3->4]
    # For horizon K=3, there are 4 - 3 + 1 = 2 valid samples (t=0, t=1)
    assert len(dataset) == 2

    sample_0 = dataset[0]
    assert len(sample_0["actions"]) == 3
    assert len(sample_0["target_histories"]) == 3
    assert sample_0["actions"] == ["go to countertop 1", "take mug 1", "go to desk 1"]


def test_collator_and_dataloader(sample_episodes, tokenizer):
    dataset = TrajectoryDataset(
        file_path_or_data=sample_episodes,
        horizon_k=3,
        tokenizer=tokenizer,
    )
    collator = TextJEPACollator(tokenizer=tokenizer, max_obs_length=256, max_action_length=16)
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collator)

    batch = next(iter(dataloader))

    # Verify tensor shapes
    assert batch["obs_0_input_ids"].shape[0] == 2
    assert batch["obs_0_attention_mask"].shape[0] == 2
    assert batch["action_input_ids"].shape[:2] == (2, 3)  # [B, K, L_act]
    assert batch["target_obs_input_ids"].shape[:2] == (2, 3)  # [B, K, L_targ]
