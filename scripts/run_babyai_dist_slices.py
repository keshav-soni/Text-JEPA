"""Re-score BabyAI distance probes with Target-Seen slices + continuous regression.

Uses the existing world-model checkpoints (no encoder retrain):
  1) dist_to_target_bin softmax (same as main probes)
  2) continuous dist regression (SmoothL1 on linear readout)
  3) eval slices: all / seen_so_far / unseen_so_far / visible_now / not_visible_now
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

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
from run_babyai_probes import (
    DIST_BINS,
    encode_actions,
    encode_histories,
    fit_softmax,
    history_for_frame,
    load_episodes,
    load_frames,
    predict_from_logits,
    score_block,
)


def target_visible_now(row: dict) -> bool:
    if row.get("holding_correct_instance"):
        return True
    name = (row.get("target_name") or "").lower().strip()
    if not name:
        return False
    return name in (row.get("obs") or "").lower()


def annotate_seen_flags(frames: list[dict]) -> None:
    """Add visible_now and seen_so_far in-place (episode-ordered)."""
    by_traj: dict[str, list[dict]] = {}
    for row in frames:
        by_traj.setdefault(row["trajectory_id"], []).append(row)
    for rows in by_traj.values():
        rows.sort(key=lambda r: r["timestep"])
        ever = False
        for row in rows:
            now = target_visible_now(row)
            row["visible_now"] = now
            if now:
                ever = True
            row["seen_so_far"] = ever


def fit_smooth_l1_regression(x, y, l2=0.001, max_iterations=300):
    """Scalar linear regression with SmoothL1 (beta=1)."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    weight = torch.zeros((1, x.shape[1]), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    def objective():
        pred = (xt @ weight.T + bias).reshape(-1)
        loss = F.smooth_l1_loss(pred, yt, beta=1.0, reduction="mean")
        penalty = 0.5 * l2 * weight.square().sum()
        return loss + penalty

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


def regression_scores(y_true, y_pred):
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    if len(y_true) < 2 or float(np.std(y_true)) < 1e-8 or float(np.std(y_pred)) < 1e-8:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {"mae": mae, "rmse": rmse, "corr": corr, "n": int(len(y_true))}


def bin_matrix(frames):
    y = np.zeros((len(frames), len(DIST_BINS)), dtype=np.uint8)
    index = {name: i for i, name in enumerate(DIST_BINS)}
    for i, row in enumerate(frames):
        y[i, index[row["dist_to_target_bin"]]] = 1
    return y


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
        default=ROOT / "runs/babyai_fixed_mean_dist_slices",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.run_dir.exists():
        raise SystemExit(f"Refuse to overwrite {args.run_dir}")

    frames = load_frames(args.labels)
    annotate_seen_flags(frames)
    episodes = {
        ep["trajectory_id"]: ep
        for ep in load_episodes(args.train_trajectories, args.test_trajectories)
    }

    manifest = json.loads((args.training_run / "run.json").read_text())
    config = json.loads((args.training_run / "config.yaml").read_text())
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    backbone = frozen_backbone(manifest)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    max_tokens = int(config.get("max_history_tokens", 510))
    context = max_tokens + tokenizer.num_special_tokens_to_add(pair=False)

    texts = [
        history_for_frame(episodes[row["trajectory_id"]], row["timestep"], tokenizer, max_tokens)
        for row in frames
    ]
    train_mask = np.array([row["split"] == "probe_train" for row in frames])
    eval_mask = ~train_mask
    y_dist = np.array(
        [float(row["dist_to_target"]) if row.get("dist_to_target") is not None else np.nan for row in frames],
        dtype=np.float64,
    )
    valid_dist = np.isfinite(y_dist)
    y_bin = bin_matrix(frames)

    slice_defs = {
        "all": np.ones(len(frames), dtype=bool),
        "seen_so_far": np.array([bool(row["seen_so_far"]) for row in frames]),
        "unseen_so_far": np.array([not bool(row["seen_so_far"]) for row in frames]),
        "visible_now": np.array([bool(row["visible_now"]) for row in frames]),
        "not_visible_now": np.array([not bool(row["visible_now"]) for row in frames]),
    }

    args.run_dir.mkdir(parents=True, exist_ok=False)
    model = TextJEPA(model_name=backbone, **manifest["model"]).to(device).eval()
    checkpoints = sorted((args.training_run / "checkpoints").glob("step_*.pt"))

    frame_index = {(row["trajectory_id"], row["timestep"]): i for i, row in enumerate(frames)}
    transitions = []
    for row in frames:
        if row["action"] is None:
            continue
        nxt = frame_index.get((row["trajectory_id"], row["timestep"] + 1))
        if nxt is None:
            continue
        transitions.append((frame_index[(row["trajectory_id"], row["timestep"])], nxt, row["action"]))
    transition_split = np.array([frames[i]["split"] for i, _, _ in transitions])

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
        mean = z[train_mask].astype(np.float64).mean(axis=0)
        std = np.maximum(z[train_mask].astype(np.float64).std(axis=0), 1e-8)
        normalized = (z - mean) / std

        # --- bin probe ---
        w_bin, b_bin = fit_softmax(normalized[train_mask], y_bin[train_mask])
        logits = normalized @ w_bin.T + b_bin
        pred_bin = predict_from_logits(logits, "softmax")

        # --- continuous regression (fit on train frames with valid dist) ---
        fit_mask = train_mask & valid_dist
        y_fit = y_dist[fit_mask]
        y_mean = float(y_fit.mean())
        y_scale = float(max(y_fit.std(), 1e-6))
        y_fit_n = (y_fit - y_mean) / y_scale
        w_reg, b_reg = fit_smooth_l1_regression(normalized[fit_mask], y_fit_n)
        pred_dist = (normalized @ w_reg.T + b_reg).reshape(-1) * y_scale + y_mean

        action_latents = encode_actions(
            model, tokenizer, [frames[i]["action"] for i, _, _ in transitions], device
        )
        with torch.inference_mode():
            src = torch.from_numpy(z[[i for i, _, _ in transitions]]).to(device)
            predicted_next = model.predictor(src, action_latents).float().cpu().numpy()
        persistence = z[[i for i, _, _ in transitions]]
        next_idx = np.array([j for _, j, _ in transitions])

        for slice_name, slice_mask in slice_defs.items():
            # current-state eval
            mask = eval_mask & slice_mask
            if mask.any():
                scores = score_block(y_bin[mask], pred_bin[mask], pred_bin[mask])  # majority unused below
                # proper majority for reporting
                maj = np.zeros_like(y_bin[mask])
                maj_cls = int(y_bin[train_mask].sum(axis=0).argmax())
                maj[:, maj_cls] = 1
                bin_scores = score_block(y_bin[mask], pred_bin[mask], maj)
                reg_mask = mask & valid_dist
                reg_scores = (
                    regression_scores(y_dist[reg_mask], pred_dist[reg_mask])
                    if reg_mask.any()
                    else {"mae": None, "rmse": None, "corr": None, "n": 0}
                )
                row = dict(
                    update=step,
                    method="current",
                    split="probe_eval",
                    slice=slice_name,
                    n=int(mask.sum()),
                    bin_argmax_accuracy=bin_scores["argmax_accuracy"],
                    regression=reg_scores,
                )
                all_rows.append(row)
                print(json.dumps({"stage": "current", **row}, default=float), flush=True)

            # one-step transfer on same slice of *next* state
            for method, values in (
                ("predicted_next", predicted_next),
                ("persistence", persistence),
            ):
                norm = (values - mean) / std
                pred_b = predict_from_logits(norm @ w_bin.T + b_bin, "softmax")
                pred_d = (norm @ w_reg.T + b_reg).reshape(-1) * y_scale + y_mean
                for split_name in ("probe_eval",):
                    tmask = transition_split == split_name
                    # slice by whether the *next* frame is in the slice
                    next_slice = slice_mask[next_idx]
                    mask = tmask & next_slice
                    if not mask.any():
                        continue
                    yb = y_bin[next_idx][mask]
                    maj = np.zeros_like(yb)
                    maj[:, maj_cls] = 1
                    bin_scores = score_block(yb, pred_b[mask], maj)
                    yd = y_dist[next_idx][mask]
                    ok = np.isfinite(yd)
                    reg_scores = (
                        regression_scores(yd[ok], pred_d[mask][ok])
                        if ok.any()
                        else {"mae": None, "rmse": None, "corr": None, "n": 0}
                    )
                    row = dict(
                        update=step,
                        method=method,
                        split=split_name,
                        slice=slice_name,
                        n=int(mask.sum()),
                        bin_argmax_accuracy=bin_scores["argmax_accuracy"],
                        regression=reg_scores,
                    )
                    all_rows.append(row)
                    print(json.dumps({"stage": method, **row}, default=float), flush=True)

        np.savez(
            args.run_dir / f"step_{step:06d}_dist_readouts.npz",
            bin_weight=w_bin,
            bin_bias=b_bin,
            reg_weight=w_reg,
            reg_bias=b_reg,
            feature_mean=mean,
            feature_std=std,
            y_mean=y_mean,
            y_scale=y_scale,
        )

    (args.run_dir / "metrics.json").write_text(json.dumps(all_rows, indent=2) + "\n")

    # README focus: update 6000
    final = max(r["update"] for r in all_rows)
    lines = [
        "# BabyAI distance slices + continuous regression",
        "",
        f"Training run: `{args.training_run}`",
        "",
        "Slices: `seen_so_far` = target appeared in any obs up to t (or held); "
        "`visible_now` = target in current obs / held.",
        "",
        f"## Update {final} / probe_eval",
        "",
        "| Slice | Method | N | Bin argmax | Reg MAE | Reg corr |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for slice_name in slice_defs:
        for method in ("current", "predicted_next", "persistence"):
            match = [
                r
                for r in all_rows
                if r["update"] == final
                and r["slice"] == slice_name
                and r["method"] == method
                and r["split"] == "probe_eval"
            ]
            if not match:
                continue
            r = match[0]
            reg = r["regression"]
            mae = "n/a" if reg["mae"] is None else f"{reg['mae']:.3f}"
            corr = "n/a" if reg["corr"] is None or reg["corr"] != reg["corr"] else f"{reg['corr']:.3f}"
            lines.append(
                f"| {slice_name} | {method} | {r['n']} | {r['bin_argmax_accuracy']:.3f} | {mae} | {corr} |"
            )
    (args.run_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"complete": True, "run_dir": str(args.run_dir), "rows": len(all_rows)}))


if __name__ == "__main__":
    main()
