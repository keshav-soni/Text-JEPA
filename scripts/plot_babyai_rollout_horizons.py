"""Score the frozen-mean BabyAI model and its linear probes on test rollouts through ten actions."""
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
from transformers import AutoTokenizer

from run_babyai_probes import (
    PRIMARY_TARGETS, ROOT, TextJEPA, encode_actions, encode_histories,
    history_for_frame, load_episodes, target_matrix,
)

METHODS = {"forecast": ("Forecast", "-", "o"), "persistence": ("Persistence", ":", None),
           "encoded_endpoint": ("Encoded endpoint", "--", None)}
OUT = ROOT / "results/babyai/text-jepa/frozen_modernbert"


@torch.inference_mode()
def evaluate(identity, episodes, frames, device):
    run = ROOT / "runs/babyai_fixed_mean"
    assert {e["task_id"] for e in episodes.values()} == set(json.loads((run / "split.json").read_text())["eval_game_ids"])
    snapshot = ROOT / ".cache/runtime/hf-home/hub/models--answerdotai--ModernBERT-base/snapshots" / identity["backbone"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    config = identity["config"]
    model = TextJEPA(model_name=str(snapshot), **config["model"]).to(device).eval()
    path = run / "checkpoints/step_006000.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == identity["checkpoint_sha256"]
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")
    for key, module in (("observation", model.encoders.obs_head), ("action", model.encoders.action_head),
                        ("predictor", model.predictor)):
        module.load_state_dict(checkpoint["modules"][key])
    budget = config["max_history_tokens"]
    histories = [history_for_frame(episodes[f["trajectory_id"]], f["timestep"], tokenizer, budget) for f in frames]
    z = encode_histories(model, tokenizer, histories, device, budget + tokenizer.num_special_tokens_to_add(pair=False))
    targets, probes = {}, {}
    for target in PRIMARY_TARGETS:
        y, names = target_matrix(frames, target, episodes)
        targets[target] = y.argmax(axis=1)
        probe_dir = run.with_name(run.name + "_probes") / "probes"
        with np.load(probe_dir / f"step_006000__{target}.npz") as probe:
            assert list(probe["vocabulary"]) == names
            probes[target] = dict(probe)
    actions = sorted({f["action"] for f in frames if f["action"] is not None})
    action_vectors = encode_actions(model, tokenizer, actions, device)
    action_indices = np.array([actions.index(f["action"]) if f["action"] is not None else -1 for f in frames])
    # Frames are flattened in episode order. A terminal frame has no outgoing action.
    starts = np.arange(len(frames))
    ends = starts
    forecast = torch.from_numpy(z).to(device)
    rows = []
    for h in range(11):
        values = {"forecast": forecast.cpu().numpy(), "persistence": z[starts], "encoded_endpoint": z[ends]}
        for target, y in targets.items():
            p = probes[target]
            subsets = {"all": np.ones(len(ends), dtype=bool), "changed": y[starts] != y[ends]}
            for method, states in values.items():
                normalized = (states - p["feature_mean"]) / p["feature_std"]
                labels = (normalized @ p["weight"].T + p["bias"]).argmax(axis=1)
                for subset, mask in subsets.items():
                    if mask.any():
                        correct = int(np.sum(labels[mask] == y[ends[mask]]))
                        n = int(mask.sum())
                        rows.append(dict(model="fixed_mean", target=target, horizon=h, method=method,
                                         subset=subset, n=n, correct=correct, accuracy=correct/n))
        if h < 10:
            keep = np.flatnonzero(action_indices[ends] >= 0)
            starts, ends = starts[keep], ends[keep]
            forecast = model.predictor(forecast[keep], action_vectors[action_indices[ends]])
            ends = ends + 1
    return rows


def plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.1), sharex=True, sharey=True)
    colors = {"forecast": "#00776a", "persistence": "#666666", "encoded_endpoint": "#365792"}
    for i, subset in enumerate(("all", "changed")):
        for j, (target, title) in enumerate(zip(PRIMARY_TARGETS, ("Heading from episode start", "Distance to target"))):
            ax = axes[i, j]
            for method, (label, style, marker) in METHODS.items():
                series = [r for r in rows if (r["method"], r["subset"], r["target"]) ==
                          (method, subset, target)]
                ax.plot([r["horizon"] for r in series], [r["accuracy"] for r in series],
                        linestyle=style, marker=marker, ms=3.7, color=colors[method],
                        lw=2.4 if marker else 1.6, label=label)
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Actions ahead")
            if j == 0:
                ax.set_ylabel(("All windows" if i == 0 else "Changed-label windows") + "\nTest accuracy")
            ax.set_xticks(range(11))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.22)
            ax.spines[["right", "top"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.subplots_adjust(bottom=.12, top=.94, left=.10, right=.98, hspace=.16, wspace=.07)
    fig.savefig(OUT / "test_rollouts.png", dpi=180)
    plt.close(fig)


def plot_training_curve():
    metrics = json.loads((OUT / "fixed_mean_probe_metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, target, title in zip(axes, PRIMARY_TARGETS, ("Heading from episode start", "Distance to target")):
        for method, label, style, color in (("predicted_next", "Forecast", "-o", "#00776a"),
                                            ("persistence", "Persistence", ":", "#666666")):
            series = sorted((r for r in metrics if r["target"] == target and r["method"] == method
                             and r["horizon"] == 3 and r["split"] == "probe_eval"
                             and r["subset"] == r["task_type"] == "all"), key=lambda r: r["update"])
            ax.plot([r["update"] for r in series], [r["scores"]["argmax_accuracy"] for r in series],
                    style, color=color, label=label)
        ax.set(title=title, xlabel="Training updates", xticks=[0, 2000, 4000, 6000], ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Three-action test accuracy")
    axes[1].legend()
    fig.savefig(OUT / "three_step_probes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    identity = json.loads((OUT / "training.json").read_text())["fixed_mean"]
    test = ROOT / "data/trajectories/babyai_test.jsonl"
    test_hash = hashlib.sha256(test.read_bytes()).hexdigest()
    episodes = {ep["trajectory_id"]: ep for ep in load_episodes(test)}
    frames = [dict(trajectory_id=tid, timestep=t, action=step["action"], dist_to_target_bin=step["dist_to_target_bin"])
              for tid, ep in episodes.items() for t, step in enumerate(ep["steps"])]
    assert test_hash == identity["test_sha256"]
    print(f"Scoring frozen-mean model on {len(episodes)} episodes", flush=True)
    rows = evaluate(identity, episodes, frames, torch.device(args.device))
    with (OUT / "test_rollouts.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    plot_training_curve()


if __name__ == "__main__":
    main()
