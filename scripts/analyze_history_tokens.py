"""Sample real trajectories and measure untruncated RoBERTa history lengths."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

import numpy as np
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from data.tokenizer_utils import build_history_string


def summarize(values):
    if not values:
        return None
    result = {"count": len(values), "min": min(values), "max": max(values),
              "mean": round(float(np.mean(values)), 3)}
    for percentile in (50, 90, 95, 99):
        result[f"p{percentile}"] = round(float(np.percentile(values, percentile)), 3)
    result["over_text_budget"] = {
        str(budget): {"count": sum(value > budget for value in values),
                      "percent": round(100 * sum(value > budget for value in values) / len(values), 3)}
        for budget in (480, 510, 1024, 2048, 4096)
    }
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data/trajectories/alfworld_train.jsonl")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="roberta-base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = args.dataset.read_bytes()
    lines = [line for line in payload.splitlines() if line.strip()]
    if not 1 <= args.sample_size <= len(lines) or args.horizon < 1:
        parser.error("sample size must fit the dataset and horizon must be positive")
    indices = sorted(random.Random(args.seed).sample(range(len(lines)), args.sample_size))
    selected = [(index, json.loads(lines[index])) for index in indices]
    if any(ep.get("split") != "train" or ep.get("official_split") != "train" for _, ep in selected):
        raise ValueError("This analysis requires training-only trajectories")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    cached = try_to_load_from_cache(args.tokenizer, "tokenizer.json", revision=args.revision)
    resolved_revision = Path(cached).parent.name if isinstance(cached, str) else None

    def lengths(texts):
        if not texts:
            return []
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False, return_token_type_ids=False, verbose=False)
        return [len(tokens) for tokens in encoded["input_ids"]]

    trajectory_rows, history_rows = [], []
    full_histories, all_histories, initial_histories, history_uses = [], [], [], []
    observations, actions = [], []
    sampled_no_ops = sampled_windows = sampled_transitions = 0
    for index, ep in selected:
        steps = ep["steps"]
        assert steps[-1]["action"] is None
        assert all(step["action"] is not None for step in steps[:-1])
        transition_count = len(steps) - 1
        windows = max(transition_count - args.horizon + 1, 0)
        uses = Counter(position for start in range(windows)
                       for position in range(start, start + args.horizon + 1))
        # tokenizer=None takes the existing formatter's full, untruncated path.
        texts = [build_history_string(ep["task_desc"],
                 steps[:position] + [{"obs": step["obs"], "action": None}], tokenizer=None)
                 for position, step in enumerate(steps)]
        token_counts = lengths(texts)
        observation_counts = lengths([step["obs"] for step in steps])
        action_counts = lengths([step["action"] for step in steps[:-1]])
        observations.extend(observation_counts)
        actions.extend(action_counts)
        full_histories.append(token_counts[-1])
        all_histories.extend(token_counts)
        initial_histories.extend(token_counts[:windows])
        history_uses.extend(count for position, count in enumerate(token_counts) for _ in range(uses[position]))
        sampled_no_ops += sum(bool(step.get("no_op", False)) for step in steps[:-1])
        sampled_windows += windows
        sampled_transitions += transition_count
        trajectory_rows.append({
            "dataset_record_1based": index + 1, "trajectory_id": ep["trajectory_id"],
            "task_id": ep["task_id"], "task_type": ep["task_type"],
            "transitions": transition_count, "three_step_windows": windows,
            "initial_history_text_tokens": token_counts[0],
            "full_history_text_tokens": token_counts[-1],
            "full_history_tokens_with_specials": token_counts[-1] + special_tokens,
            "prefixes_over_510": sum(count > 510 for count in token_counts),
            "history_prefixes": len(token_counts),
            "first_prefix_over_510": next((i for i, count in enumerate(token_counts) if count > 510), None),
        })
        for position, count in enumerate(token_counts):
            initial_uses = int(position < windows)
            history_rows.append({
                "dataset_record_1based": index + 1, "trajectory_id": ep["trajectory_id"],
                "task_id": ep["task_id"], "history_step": position,
                "text_tokens": count, "tokens_with_specials": count + special_tokens,
                "current_observation_text_tokens": observation_counts[position],
                "training_input_uses": initial_uses,
                "training_target_uses": uses[position] - initial_uses,
            })

    assert len(history_uses) == sampled_windows * (args.horizon + 1)
    report = {
        "dataset": str(args.dataset.resolve()), "dataset_sha256": hashlib.sha256(payload).hexdigest(),
        "population_trajectories": len(lines), "sample_size": args.sample_size, "seed": args.seed,
        "sampling": "Uniform sample without replacement over trajectory records; sorted in dataset order",
        "tokenizer": args.tokenizer, "tokenizer_revision": resolved_revision,
        "tokenizer_backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "transformers_version": version("transformers"), "tokenizers_version": version("tokenizers"),
        "special_tokens_per_history": special_tokens, "model_max_length": tokenizer.model_max_length,
        "measurement": "Exact training history format without truncation; text-token statistics exclude special tokens",
        "training_horizon": args.horizon, "sampled_transitions": sampled_transitions,
        "sampled_no_op_transitions": sampled_no_ops, "sampled_training_windows": sampled_windows,
        "unique_sampled_game_ids": len({ep["task_id"] for _, ep in selected}),
        "task_type_counts": dict(Counter(ep["task_type"] for _, ep in selected)),
        "statistics": {
            "complete_trajectory_histories": summarize(full_histories),
            "all_unique_history_prefixes": summarize(all_histories),
            "training_initial_histories": summarize(initial_histories),
            "training_history_uses_including_targets": summarize(history_uses),
            "raw_observations": summarize(observations), "raw_actions": summarize(actions),
        },
        "sampled_trajectories": trajectory_rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(args.output / "trajectories.csv", trajectory_rows)
    write_csv(args.output / "history_prefixes.csv", history_rows)
    print(json.dumps({key: value for key, value in report.items() if key != "sampled_trajectories"}, indent=2))


if __name__ == "__main__":
    main()
