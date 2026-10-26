"""PyTorch Dataset and Collator for Text-JEPA Trajectories.

Handles:
- Loading offline JSONL trajectory files.
- Generating (H_t, [a_t, ..., a_{t+K-1}], [H_{t+1}, ..., H_{t+K}]) sliding window samples.
- Batched tokenization with padding and attention masks.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import json
import os
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from data.tokenizer_utils import build_history_string


class TrajectoryDataset(Dataset):
    """Dataset extracting K-step rollout sub-trajectories from episode logs."""

    def __init__(
        self,
        file_path_or_data: Union[str, List[Dict[str, Any]]],
        horizon_k: int = 3,
        max_tokens: int = 480,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ):
        """Args:

            file_path_or_data: Path to .jsonl trajectory file or list of trajectory dicts.
            horizon_k: Number of rollout steps into the future (default: 3).
            max_tokens: Max tokens allowed per history before sliding-window truncation.
            tokenizer: Optional tokenizer for precise token budgeting.
        """
        self.horizon_k = horizon_k
        self.max_tokens = max_tokens
        self.tokenizer = tokenizer
        self.samples: List[Dict[str, Any]] = []

        if isinstance(file_path_or_data, str):
            with open(file_path_or_data, "r", encoding="utf-8") as f:
                raw_episodes = [json.loads(line) for line in f if line.strip()]
        else:
            raw_episodes = file_path_or_data

        self._process_episodes(raw_episodes)

    def _process_episodes(self, episodes: List[Dict[str, Any]]) -> None:
        """Processes episodes into K-step rollout sliding-window samples."""
        for ep_idx, ep in enumerate(episodes):
            task_desc = ep.get("task_desc", "")
            steps = ep.get("steps", [])

            # Filter valid action steps (each action transitions from step t to t+1)
            # steps: [ {obs: o_0, action: a_0}, {obs: o_1, action: a_1}, ..., {obs: o_T, action: None} ]
            num_transitions = len([s for s in steps if s.get("action") is not None])

            if num_transitions < self.horizon_k:
                # Trajectory too short for K-step rollout
                continue

            for t in range(num_transitions - self.horizon_k + 1):
                # 1. Base history H_t: includes all turns up to observation t (without action t)
                base_steps = steps[:t]
                current_obs = steps[t]["obs"]
                h_0_steps = base_steps + [{"obs": current_obs, "action": None}]
                h_0_text = build_history_string(
                    task_desc=task_desc,
                    history_steps=h_0_steps,
                    max_tokens=self.max_tokens,
                    tokenizer=self.tokenizer,
                )

                # 2. Extract sequence of K actions: [a_t, a_{t+1}, ..., a_{t+K-1}]
                actions: List[str] = []
                # 3. Extract sequence of K target observation histories: [H_{t+1}, ..., H_{t+K}]
                target_histories: List[str] = []

                for k in range(self.horizon_k):
                    step_idx = t + k
                    act_k = steps[step_idx]["action"]
                    actions.append(act_k)

                    # Target history H_{t+k+1} includes execution of action act_k and resulting observation
                    history_up_to_k = steps[:step_idx + 1]  # contains {obs_k, action_k}
                    next_obs = steps[step_idx + 1]["obs"]
                    target_steps = history_up_to_k + [{"obs": next_obs, "action": None}]

                    target_h_text = build_history_string(
                        task_desc=task_desc,
                        history_steps=target_steps,
                        max_tokens=self.max_tokens,
                        tokenizer=self.tokenizer,
                    )
                    target_histories.append(target_h_text)

                self.samples.append({
                    "task_id": ep.get("task_id", f"ep_{ep_idx}"),
                    "h_0_text": h_0_text,
                    "actions": actions,
                    "target_histories": target_histories,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


class TextJEPACollator:
    """Collator that tokenizes observations and actions for batched Text-JEPA training."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_obs_length: int = 512,
        max_action_length: int = 32,
    ):
        self.tokenizer = tokenizer
        self.max_obs_length = max_obs_length
        self.max_action_length = max_action_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Tokenizes and collates a batch of trajectory samples.

        Returns:
            dict containing:
            - obs_0_input_ids: [B, L_obs]
            - obs_0_attention_mask: [B, L_obs]
            - action_input_ids: [B, K, L_act]
            - action_attention_mask: [B, K, L_act]
            - target_obs_input_ids: [B, K, L_targ]
            - target_obs_attention_mask: [B, K, L_targ]
        """
        batch_size = len(batch)
        horizon_k = len(batch[0]["actions"])

        # 1. Tokenize initial observation histories H_0
        h_0_texts = [item["h_0_text"] for item in batch]
        h_0_encoded = self.tokenizer(
            h_0_texts,
            padding=True,
            truncation=True,
            max_length=self.max_obs_length,
            return_tensors="pt",
        )

        # 2. Tokenize actions (flatten B x K -> tokenize -> reshape [B, K, L_act])
        flat_actions = [act for item in batch for act in item["actions"]]
        actions_encoded = self.tokenizer(
            flat_actions,
            padding=True,
            truncation=True,
            max_length=self.max_action_length,
            return_tensors="pt",
        )
        act_len = actions_encoded["input_ids"].shape[-1]
        action_input_ids = actions_encoded["input_ids"].view(batch_size, horizon_k, act_len)
        action_attention_mask = actions_encoded["attention_mask"].view(batch_size, horizon_k, act_len)

        # 3. Tokenize target histories (flatten B x K -> tokenize -> reshape [B, K, L_targ])
        flat_targets = [targ for item in batch for targ in item["target_histories"]]
        targets_encoded = self.tokenizer(
            flat_targets,
            padding=True,
            truncation=True,
            max_length=self.max_obs_length,
            return_tensors="pt",
        )
        targ_len = targets_encoded["input_ids"].shape[-1]
        target_obs_input_ids = targets_encoded["input_ids"].view(batch_size, horizon_k, targ_len)
        target_obs_attention_mask = targets_encoded["attention_mask"].view(batch_size, horizon_k, targ_len)

        return {
            "obs_0_input_ids": h_0_encoded["input_ids"],
            "obs_0_attention_mask": h_0_encoded["attention_mask"],
            "action_input_ids": action_input_ids,
            "action_attention_mask": action_attention_mask,
            "target_obs_input_ids": target_obs_input_ids,
            "target_obs_attention_mask": target_obs_attention_mask,
            "raw_actions": [item["actions"] for item in batch],
        }
