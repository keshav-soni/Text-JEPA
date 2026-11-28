"""Fit BabyAI engine-fact readouts and score current + one-step predicted states.

Primary probes (ALFWorld-aligned):
  - holding_correct_instance: binary sigmoid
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
from state_probe_metrics import binary_metrics

DIST_BINS = ["1", "2", "3", ">=4"]
PRIMARY_TARGETS = ("holding_correct_instance", "dist_to_target_bin")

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


def fit_linear(x, y, outputs, l2=0.001, max_iterations=300):
    """Independent sigmoid outputs for binary / multi-label probes."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64).reshape(len(y), outputs)
    weight = torch.zeros((outputs, x.shape[1]), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(outputs, dtype=torch.float64, requires_grad=True)

    def objective():
        pred = F.binary_cross_entropy_with_logits(
            xt @ weight.T + bias, yt, reduction="none"
        ).mean(dim=0).sum()
        penalty = 0.5 * l2 * weight.square().sum()
        return pred + penalty

    return _lbfgs_fit(weight, bias, objective, max_iterations=max_iterations)


def fit_softmax(x, y_onehot, l2=0.001, max_iterations=300):
    """Mutually exclusive multiclass probe (e.g. holding_object)."""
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


def target_matrix(frames, name):
    if name == "holding_correct_instance":
        y = np.array(
            [[1 if row["holding_correct_instance"] else 0] for row in frames],
            dtype=np.uint8,
        )
        return y, ["holding_correct_instance"]
    if name == "dist_to_target_bin":
        y = np.zeros((len(frames), len(DIST_BINS)), dtype=np.uint8)
        index = {name_: i for i, name_ in enumerate(DIST_BINS)}
        for i, row in enumerate(frames):
            y[i, index[row["dist_to_target_bin"]]] = 1
        return y, list(DIST_BINS)
    raise ValueError(f"Unknown probe target: {name}")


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
    for ax, target, key in (
        (axes[0], "holding_correct_instance", "accuracy"),
        (axes[1], "dist_to_target_bin", "argmax_accuracy"),
    ):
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
                ]
                if not match:
                    continue
                xs.append(update)
                value = match[0]["scores"]["probe"].get(key)
                if value is None:
                    value = match[0]["scores"].get(key)
                ys.append(value)
            if xs:
                ax.plot(xs, ys, style, marker="o", label=method)
        ax.set_title(target)
        ax.set_xlabel("updates")
        ax.set_ylabel(key)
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
        default=ROOT / "runs/babyai_world_model_v3",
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
        default=ROOT / "runs/babyai_probes_v3_engine",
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
    tokenizer = AutoTokenizer.from_pretrained(manifest["backbone"], local_files_only=True)
    max_tokens = int(config.get("max_history_tokens", 510))
    context = max_tokens + tokenizer.num_special_tokens_to_add(pair=False)

    # Build histories once.
    texts = []
    for row in frames:
        texts.append(
            history_for_frame(episodes[row["trajectory_id"]], row["timestep"], tokenizer, max_tokens)
        )

    train_mask = np.array([row["split"] == "probe_train" for row in frames])
    eval_mask = ~train_mask
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "probes").mkdir()
    (args.run_dir / "dist_bins.json").write_text(
        json.dumps({"vocabulary": DIST_BINS}, indent=2) + "\n"
    )

    model = TextJEPA(model_name=manifest["backbone"], **manifest["model"]).to(device).eval()
    checkpoints = sorted((args.training_run / "checkpoints").glob("step_*.pt"))
    if not checkpoints:
        raise SystemExit(f"No checkpoints in {args.training_run / 'checkpoints'}")

    # Transition index: non-terminal frames with a next frame.
    frame_index = {(row["trajectory_id"], row["timestep"]): i for i, row in enumerate(frames)}
    transitions = []
    for row in frames:
        if row["action"] is None:
            continue
        nxt = frame_index.get((row["trajectory_id"], row["timestep"] + 1))
        if nxt is None:
            continue
        transitions.append((frame_index[(row["trajectory_id"], row["timestep"])], nxt, row["action"]))

    all_rows = []
    for ckpt_path in checkpoints:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(checkpoint["completed_updates"])
        for key, module in (
            ("observation", model.encoders.obs_head),
            ("action", model.encoders.action_head),
            ("predictor", model.predictor),
        ):
            module.load_state_dict(checkpoint["modules"][key])

        z = encode_histories(model, tokenizer, texts, device, context)
        current_actions = [frames[i]["action"] for i, _, _ in transitions]
        action_latents = encode_actions(model, tokenizer, current_actions, device)
        with torch.inference_mode():
            src = torch.from_numpy(z[[i for i, _, _ in transitions]]).to(device)
            predicted_next = model.predictor(src, action_latents).float().cpu().numpy()
        encoded_next = z[[j for _, j, _ in transitions]]
        persistence = z[[i for i, _, _ in transitions]]
        transition_split = np.array([frames[i]["split"] for i, _, _ in transitions])

        for target in PRIMARY_TARGETS:
            y_all, vocabulary = target_matrix(frames, target)
            kind = "softmax" if target == "dist_to_target_bin" else "sigmoid"
            mean = z[train_mask].astype(np.float64).mean(axis=0)
            std = np.maximum(z[train_mask].astype(np.float64).std(axis=0), 1e-8)
            normalized = (z - mean) / std
            if kind == "softmax":
                w, b = fit_softmax(normalized[train_mask], y_all[train_mask])
            else:
                w, b = fit_linear(normalized[train_mask], y_all[train_mask], len(vocabulary))
            np.savez(
                args.run_dir / "probes" / f"step_{step:06d}__{target}.npz",
                weight=w,
                bias=b,
                feature_mean=mean,
                feature_std=std,
                vocabulary=np.array(vocabulary),
                kind=np.array(kind),
            )
            logits = normalized @ w.T + b
            predicted = predict_from_logits(logits, kind)
            majority, majority_vec = majority_matrix(y_all[train_mask], len(y_all))

            task_types = np.array([row.get("task_type") for row in frames])
            for split_name, mask in (("probe_train", train_mask), ("probe_eval", eval_mask)):
                scores = score_block(y_all[mask], predicted[mask], majority[mask])
                all_rows.append(
                    dict(
                        update=step,
                        target=target,
                        method="current",
                        split=split_name,
                        task_type="all",
                        vocabulary=vocabulary,
                        kind=kind,
                        scores=scores,
                    )
                )
                print(
                    json.dumps(
                        dict(
                            stage="current",
                            update=step,
                            target=target,
                            kind=kind,
                            split=split_name,
                            accuracy=scores["probe"]["accuracy"],
                            exact_match=scores["probe"]["exact_match_accuracy"],
                            argmax_accuracy=scores["argmax_accuracy"],
                        )
                    ),
                    flush=True,
                )
                if split_name == "probe_eval":
                    for task in sorted({t for t in task_types if t}):
                        tmask = mask & (task_types == task)
                        if not tmask.any():
                            continue
                        tscores = score_block(y_all[tmask], predicted[tmask], majority[tmask])
                        all_rows.append(
                            dict(
                                update=step,
                                target=target,
                                method="current",
                                split=split_name,
                                task_type=task,
                                vocabulary=vocabulary,
                                kind=kind,
                                scores=tscores,
                            )
                        )

            # One-step transition evaluation on the same readout.
            y_next = y_all[[j for _, j, _ in transitions]]
            for method, values in (
                ("predicted_next", predicted_next),
                ("encoded_next", encoded_next),
                ("persistence", persistence),
            ):
                norm = (values - mean) / std
                pred = predict_from_logits(norm @ w.T + b, kind)
                for split_name in ("probe_train", "probe_eval"):
                    mask = transition_split == split_name
                    if not mask.any():
                        continue
                    maj = np.broadcast_to(majority_vec, y_next[mask].shape)
                    scores = score_block(y_next[mask], pred[mask], maj)
                    all_rows.append(
                        dict(
                            update=step,
                            target=target,
                            method=method,
                            split=split_name,
                            task_type="all",
                            vocabulary=vocabulary,
                            kind=kind,
                            scores=scores,
                        )
                    )
    (args.run_dir / "metrics.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    plot_metrics(
        [r for r in all_rows if r.get("task_type", "all") == "all"],
        args.run_dir / "probe_curves.png",
    )

    # Compact markdown summary for results/
    eval_rows = [
        r
        for r in all_rows
        if r["split"] == "probe_eval"
        and r.get("task_type", "all") == "all"
        and r["method"] in {"current", "predicted_next", "persistence"}
    ]
    lines = [
        "# BabyAI holding_correct_instance / dist_to_target_bin probes",
        "",
        f"Training run: `{args.training_run}`",
        f"Labels: `{args.labels}`",
        "",
        "holding_correct_instance: sigmoid; "
        "dist_to_target_bin: softmax over {1,2,3,>=4}.",
        "",
        "| Updates | Target | Method | Primary score | Argmax acc |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for row in sorted(eval_rows, key=lambda r: (r["update"], r["target"], r["method"])):
        primary = (
            row["scores"]["argmax_accuracy"]
            if row["target"] == "dist_to_target_bin"
            else row["scores"]["probe"]["accuracy"]
        )
        lines.append(
            f"| {row['update']} | {row['target']} | {row['method']} | "
            f"{primary:.3f} | {row['scores']['argmax_accuracy']:.3f} |"
        )

    final_update = max(r["update"] for r in all_rows) if all_rows else 0
    lines.extend(["", f"## Per-task_type @ update {final_update} (current / probe_eval)", ""])
    lines.append("| Task | holding_correct acc | dist_bin argmax |")
    lines.append("| --- | ---: | ---: |")
    tasks = sorted(
        {
            r["task_type"]
            for r in all_rows
            if r.get("task_type") not in (None, "all")
        }
    )
    for task in tasks:
        hold = next(
            (
                r
                for r in all_rows
                if r["update"] == final_update
                and r["target"] == "holding_correct_instance"
                and r["method"] == "current"
                and r["split"] == "probe_eval"
                and r.get("task_type") == task
            ),
            None,
        )
        dist = next(
            (
                r
                for r in all_rows
                if r["update"] == final_update
                and r["target"] == "dist_to_target_bin"
                and r["method"] == "current"
                and r["split"] == "probe_eval"
                and r.get("task_type") == task
            ),
            None,
        )
        hold_s = f"{hold['scores']['probe']['accuracy']:.3f}" if hold else "n/a"
        dist_s = f"{dist['scores']['argmax_accuracy']:.3f}" if dist else "n/a"
        lines.append(f"| {task} | {hold_s} | {dist_s} |")
    (args.run_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(complete=True, run_dir=str(args.run_dir), rows=len(all_rows)), indent=2))


if __name__ == "__main__":
    main()
