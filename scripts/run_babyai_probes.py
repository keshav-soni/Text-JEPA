"""Fit BabyAI engine-fact readouts and score current states and action-conditioned forecasts.

Primary probes (ALFWorld-aligned):
  - relative_heading: softmax over {same, right, opposite, left} from episode start
  - dist_to_target_bin: softmax over {1,2,3,>=4}
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from prepare_portable_training_babyai import frozen_backbone
from state_probe_metrics import binary_metrics

DIST_BINS = ["1", "2", "3", ">=4"]
HEADINGS = ["same", "right", "opposite", "left"]
PRIMARY_TARGETS = ("relative_heading", "dist_to_target_bin")

def load_frames(path: Path) -> list[dict]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_episodes(*paths: Path) -> list[dict]:
    episodes = []
    for path in paths:
        with path.open() as handle:
            episodes.extend(json.loads(line) for line in handle if line.strip())
    return episodes


def history_for_frame(episode: dict, timestep: int, tokenizer, max_tokens: int) -> str:
    steps = episode["steps"][:timestep]
    current = {"obs": episode["steps"][timestep]["obs"], "action": None}
    return build_history_string(
        task_desc=episode.get("task_desc", ""),
        history_steps=steps + [current],
        max_tokens=max_tokens,
        tokenizer=tokenizer,
    )


def _lbfgs_fit(weight, bias, objective, max_iterations=300):
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=5,
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    previous = -1
    while optimizer.state[weight].get("n_iter", 0) < max_iterations:
        def closure():
            optimizer.zero_grad()
            total = objective()
            total.backward()
            return total

        optimizer.step(closure)
        iterations = optimizer.state[weight]["n_iter"]
        total = objective()
        grads = torch.autograd.grad(total, [weight, bias])
        max_grad = max(float(g.abs().max()) for g in grads)
        if max_grad < 1e-7 or iterations == previous:
            break
        previous = iterations
    return weight.detach().numpy(), bias.detach().numpy()


def fit_softmax(x, y_onehot, l2=0.001, max_iterations=300):
    """Fit a linear classifier with mutually exclusive outputs."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    classes = torch.as_tensor(y_onehot.argmax(axis=1), dtype=torch.int64)
    outputs = y_onehot.shape[1]
    weight = torch.zeros((outputs, x.shape[1]), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(outputs, dtype=torch.float64, requires_grad=True)

    def objective():
        logits = xt @ weight.T + bias
        pred = F.cross_entropy(logits, classes, reduction="mean")
        penalty = 0.5 * l2 * weight.square().sum()
        return pred + penalty

    return _lbfgs_fit(weight, bias, objective, max_iterations=max_iterations)

@torch.inference_mode()
def encode_histories(model, tokenizer, texts, device, max_length):
    out = []
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        z = model.encoders.encode_observation(tokens.input_ids, tokens.attention_mask)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.inference_mode()
def encode_actions(model, tokenizer, actions, device):
    unique = sorted(set(actions))
    index = {a: i for i, a in enumerate(unique)}
    pieces = []
    for start in range(0, len(unique), 128):
        batch = unique[start : start + 128]
        tokens = tokenizer(
            batch, padding=True, truncation=True, max_length=32, return_tensors="pt"
        ).to(device)
        pieces.append(model.encoders.encode_action(tokens.input_ids, tokens.attention_mask))
    emb = torch.cat(pieces, dim=0)
    return emb[[index[a] for a in actions]]


def target_matrix(frames, name, episodes):
    if name == "relative_heading":
        classes = []
        for frame in frames:
            steps = episodes[frame["trajectory_id"]]["steps"]
            initial = steps[0]["facing"]
            current = steps[frame["timestep"]]["facing"]
            if initial not in range(4) or current not in range(4):
                raise ValueError(f"Invalid compass heading in {frame['trajectory_id']}")
            classes.append((current - initial) % 4)
        vocabulary = HEADINGS
    elif name == "dist_to_target_bin":
        vocabulary = DIST_BINS
        classes = [vocabulary.index(frame[name]) for frame in frames]
    else:
        raise ValueError(f"Unknown probe target: {name}")
    return np.eye(len(vocabulary), dtype=np.uint8)[classes], vocabulary


def predict_from_logits(logits, kind: str):
    if kind == "softmax":
        pred = np.zeros_like(logits, dtype=np.uint8)
        pred[np.arange(len(logits)), logits.argmax(axis=1)] = 1
        return pred
    return (logits >= 0).astype(np.uint8)


def majority_matrix(y_train, n_rows):
    if y_train.shape[1] == 1:
        vec = (y_train.mean(axis=0) >= 0.5).astype(np.uint8)
    else:
        vec = np.zeros(y_train.shape[1], dtype=np.uint8)
        vec[int(y_train.sum(axis=0).argmax())] = 1
    return np.broadcast_to(vec, (n_rows, y_train.shape[1])).copy(), vec


def score_block(y, predicted, majority):
    return {
        "probe": binary_metrics(y, predicted),
        "majority_baseline": binary_metrics(y, majority),
        "argmax_accuracy": float((y.argmax(1) == predicted.argmax(1)).mean())
        if y.shape[1] > 1
        else float((y[:, 0] == predicted[:, 0]).mean()),
    }


def plot_metrics(rows, path: Path):
    updates = sorted({r["update"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    for ax, target in zip(axes, PRIMARY_TARGETS):
        for method, style in (
            ("current", "-"),
            ("predicted_next", "--"),
            ("encoded_next", ":"),
            ("persistence", "-."),
        ):
            xs, ys = [], []
            for update in updates:
                match = [
                    r
                    for r in rows
                    if r["update"] == update
                    and r["target"] == target
                    and r["method"] == method
                    and r["split"] == "probe_eval"
                    and r["horizon"] <= 1 and r["subset"] == "all"
                ]
                if not match:
                    continue
                xs.append(update)
                ys.append(match[0]["scores"]["argmax_accuracy"])
            if xs:
                ax.plot(xs, ys, style, marker="o", label=method)
        ax.set_title(target)
        ax.set_xlabel("updates")
        ax.set_ylabel("Classification accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-run",
        type=Path,
        default=ROOT / "runs/babyai_fixed_mean",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "data/probes/babyai_engine_facts/labelled_frames.jsonl.gz",
    )
    parser.add_argument(
        "--train-trajectories",
        type=Path,
        default=ROOT / "data/trajectories/babyai_train.jsonl",
    )
    parser.add_argument(
        "--test-trajectories",
        type=Path,
        default=ROOT / "data/trajectories/babyai_test.jsonl",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "runs/babyai_fixed_mean_probes",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not args.labels.is_file():
        raise SystemExit(f"Missing labels: {args.labels}. Run scripts/label_babyai_states.py first.")
    if args.run_dir.exists():
        raise SystemExit(f"Choose a new --run-dir; refusing to overwrite {args.run_dir}")

    frames = load_frames(args.labels)
    episodes = {ep["trajectory_id"]: ep for ep in load_episodes(args.train_trajectories, args.test_trajectories)}
    missing = sorted({row["trajectory_id"] for row in frames} - set(episodes))
    if missing:
        raise SystemExit(f"Labelled frames missing episodes: {missing[:5]}")

    manifest = json.loads((args.training_run / "run.json").read_text())
    config = json.loads((args.training_run / "config.yaml").read_text())
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    backbone = frozen_backbone(manifest)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    max_tokens = int(config.get("max_history_tokens", 510))
    context = max_tokens + tokenizer.num_special_tokens_to_add(pair=False)

    # Build histories once.
    texts = []
    for row in frames:
        texts.append(
            history_for_frame(episodes[row["trajectory_id"]], row["timestep"], tokenizer, max_tokens)
        )

    train_mask = np.array([row["split"] == "probe_train" for row in frames])
    eval_mask = np.array([row["split"] == "probe_eval" for row in frames])
    split = json.loads((args.training_run / "split.json").read_text())
    for mask, key in ((train_mask, "train_game_ids"), (eval_mask, "eval_game_ids")):
        expected = set(split[key])
        if not mask.any() or any(row["task_id"] not in expected for row, use in zip(frames, mask) if use):
            raise ValueError(f"Probe assignment differs from the world-model split for {key}")
    if not (train_mask | eval_mask).all():
        raise ValueError("Unrecognized probe split")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "probes").mkdir()
    (args.run_dir / "dist_bins.json").write_text(
        json.dumps({"vocabulary": DIST_BINS}, indent=2) + "\n"
    )

    model = TextJEPA(model_name=backbone, **manifest["model"]).to(device).eval()
    checkpoints = sorted((args.training_run / "checkpoints").glob("step_*.pt"))
    if not checkpoints:
        raise SystemExit(f"No checkpoints in {args.training_run / 'checkpoints'}")

    frame_index = {(row["trajectory_id"], row["timestep"]): i for i, row in enumerate(frames)}
    next_index = np.array([
        frame_index[(row["trajectory_id"], row["timestep"] + 1)] if row["action"] is not None else -1
        for row in frames
    ])
    targets = {name: target_matrix(frames, name, episodes) for name in PRIMARY_TARGETS}
    task_types = np.array([row["task_type"] for row in frames])
    all_rows = []
    z = None
    for ckpt_path in checkpoints:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(checkpoint["completed_updates"])
        for key, module in (
            ("observation", model.encoders.obs_head),
            ("action", model.encoders.action_head),
            ("predictor", model.predictor),
        ):
            module.load_state_dict(checkpoint["modules"][key])

        if z is None:
            z = encode_histories(model, tokenizer, texts, device, context)
            train_states = z[train_mask].astype(np.float64)
            mean = train_states.mean(axis=0)
            std = np.maximum(train_states.std(axis=0), 1e-8)
            train_states = (train_states - mean) / std
            probes = {
                name: fit_softmax(train_states, y[train_mask])
                for name, (y, _) in targets.items()
            }

        for name, (y, vocabulary) in targets.items():
            weight, bias = probes[name]
            np.savez(args.run_dir / "probes" / f"step_{step:06d}__{name}.npz",
                     weight=weight, bias=bias, feature_mean=mean, feature_std=std,
                     vocabulary=np.array(vocabulary), kind=np.array("softmax"))

        def score_states(states, starts, ends, method, horizon):
            normalized = (states - mean) / std
            for name, (y, vocabulary) in targets.items():
                weight, bias = probes[name]
                predictions = predict_from_logits(normalized @ weight.T + bias, "softmax")
                majority, _ = majority_matrix(y[train_mask], len(ends))
                masks = [("probe_eval", "all", "all", eval_mask[ends]),
                         ("probe_train", "all", "all", train_mask[ends])]
                if horizon == 0:
                    masks.extend(("probe_eval", task, "all", eval_mask[ends] & (task_types[ends] == task))
                                 for task in sorted(set(task_types)))
                else:
                    changed = (y[starts] != y[ends]).any(axis=1)
                    masks.append(("probe_eval", "all", "changed", eval_mask[ends] & changed))
                for split, task, subset, mask in masks:
                    if mask.any():
                        all_rows.append(dict(
                            update=step, target=name, method=method, horizon=horizon,
                            split=split, task_type=task, subset=subset, vocabulary=vocabulary,
                            kind="softmax", scores=score_block(y[ends[mask]], predictions[mask], majority[mask]),
                        ))

        starts = np.arange(len(frames))
        ends = starts
        score_states(z, starts, ends, "current", 0)
        with torch.inference_mode():
            actions = sorted({row["action"] for row in frames if row["action"] is not None})
            action_latents = encode_actions(model, tokenizer, actions, device)
            action_index = np.array([actions.index(row["action"]) if row["action"] else -1 for row in frames])
            forecast = torch.from_numpy(z).to(device)
            for horizon in range(1, 4):
                keep = np.flatnonzero(next_index[ends] >= 0)
                if not len(keep):
                    break
                starts, ends = starts[keep], ends[keep]
                forecast = model.predictor(forecast[keep], action_latents[action_index[ends]])
                ends = next_index[ends]
                if horizon in (1, 3):
                    score_states(forecast.cpu().numpy(), starts, ends, "predicted_next", horizon)
                    score_states(z[ends], starts, ends, "encoded_next", horizon)
                    score_states(z[starts], starts, ends, "persistence", horizon)
        print(f"Scored checkpoint {step}", flush=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    plot_metrics(
        [r for r in all_rows if r.get("task_type", "all") == "all"],
        args.run_dir / "probe_curves.png",
    )

    lines = [
        "# BabyAI relative heading and distance probes", "",
        "Heading is measured clockwise from the episode's initial facing. "
        "Both probes use train-fitted softmax classifiers.", "",
        "| Updates | Target | Steps ahead | Method | Test frames | Accuracy |",
        "| ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for row in all_rows:
        if row["split"] == "probe_eval" and row["task_type"] == row["subset"] == "all":
            scores = row["scores"]
            lines.append(f"| {row['update']} | {row['target']} | {row['horizon']} | {row['method']} | "
                         f"{scores['probe']['n']} | {scores['argmax_accuracy']:.3f} |")
    (args.run_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(complete=True, run_dir=str(args.run_dir), rows=len(all_rows)), indent=2))


if __name__ == "__main__":
    main()
