"""Evaluation and diagnostic suite for Text-JEPA baseline.

Evaluates:
1. Multi-Step Prediction Loss (k=1, 2, 3) of the trained model.
2. Identity Baseline (z_hat_{t+k} = z_0): checks if model beats the trivial shortcut
   of simply copying the current state.
3. Action-Scramble Test: randomly permutes actions across the batch to mathematically
   verify whether the predictor genuinely conditions on actions or is action-blind.
4. Latent Space Health: measures standard deviation and condition number to confirm non-collapse.
"""

from typing import Any, Dict, List, Tuple
import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import yaml
from tqdm import tqdm

from models.text_jepa import TextJEPA
from data.dataset import TrajectoryDataset, TextJEPACollator
from losses.prediction_loss import MultiStepPredictionLoss


@torch.no_grad()
def run_diagnostics(
    model: TextJEPA,
    dataloader: DataLoader,
    horizon_k: int = 3,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Runs model evaluation and diagnostic baselines."""
    model.eval()

    model_step_errors = [0.0] * horizon_k
    identity_step_errors = [0.0] * horizon_k
    scramble_step_errors = [0.0] * horizon_k

    all_z0: List[torch.Tensor] = []
    num_samples = 0

    for batch in tqdm(dataloader, desc="Running Diagnostics"):
        obs_0_ids = batch["obs_0_input_ids"].to(device)
        obs_0_mask = batch["obs_0_attention_mask"].to(device)
        act_ids = batch["action_input_ids"].to(device)
        act_mask = batch["action_attention_mask"].to(device)
        targ_ids = batch["target_obs_input_ids"].to(device)
        targ_mask = batch["target_obs_attention_mask"].to(device)

        batch_size = obs_0_ids.shape[0]
        if batch_size < 2:
            continue

        # 1. Real encodings
        z_0 = model.encoders.encode_observation(obs_0_ids, obs_0_mask)
        all_z0.append(z_0.cpu())

        act_latents = torch.stack(
            [model.encoders.encode_action(act_ids[:, k, :], act_mask[:, k, :]) for k in range(horizon_k)],
            dim=1,
        )
        target_latents = torch.stack(
            [model.encoders.encode_observation(targ_ids[:, k, :], targ_mask[:, k, :]) for k in range(horizon_k)],
            dim=1,
        )

        # 2. Model rollout predictions
        pred_latents = model.rollout(z_0, act_latents)

        # 3. Action-scrambled predictions (permute actions across batch dimension)
        perm = torch.randperm(batch_size)
        scrambled_act_latents = act_latents[perm]
        scrambled_pred_latents = model.rollout(z_0, scrambled_act_latents)

        # 4. Compute per-horizon MSE
        for k in range(horizon_k):
            targ_k = target_latents[:, k, :]

            # Model error
            mse_model = F.mse_loss(pred_latents[:, k, :], targ_k, reduction="sum").item()
            model_step_errors[k] += mse_model

            # Identity baseline error: z_hat = z_0
            mse_identity = F.mse_loss(z_0, targ_k, reduction="sum").item()
            identity_step_errors[k] += mse_identity

            # Scrambled action error
            mse_scramble = F.mse_loss(scrambled_pred_latents[:, k, :], targ_k, reduction="sum").item()
            scramble_step_errors[k] += mse_scramble

        num_samples += batch_size

    if num_samples == 0:
        return {}

    # Average errors per sample
    model_mse = [err / num_samples for err in model_step_errors]
    identity_mse = [err / num_samples for err in identity_step_errors]
    scramble_mse = [err / num_samples for err in scramble_step_errors]

    # Latent space diagnostics
    all_z = torch.cat(all_z0, dim=0)
    std_per_dim = all_z.std(dim=0)
    mean_norm = all_z.mean(dim=0).norm().item()

    # Effective rank estimation via SVD
    centered = all_z - all_z.mean(dim=0, keepdim=True)
    _, s, _ = torch.linalg.svd(centered, full_matrices=False)
    p = s / s.sum()
    effective_rank = torch.exp(-torch.sum(p * torch.log(p + 1e-12))).item()

    results = {
        "num_evaluated_samples": num_samples,
        "model_mse_per_step": model_mse,
        "identity_mse_per_step": identity_mse,
        "scramble_mse_per_step": scramble_mse,
        "latent_avg_std": std_per_dim.mean().item(),
        "latent_min_std": std_per_dim.min().item(),
        "latent_mean_norm": mean_norm,
        "latent_effective_rank": effective_rank,
    }
    return results


def print_diagnostic_report(results: Dict[str, Any]) -> None:
    """Prints a formatted diagnostic report table."""
    print("\n" + "=" * 65)
    print("           TEXT-JEPA EVALUATION & DIAGNOSTIC REPORT")
    print("=" * 65)
    print(f"Evaluated Samples: {results.get('num_evaluated_samples', 0)}")
    print(f"Latent Effective Rank (sample-limited): {results.get('latent_effective_rank', 0.0):.2f}")
    print(f"Latent Dimension Avg Std: {results.get('latent_avg_std', 0.0):.3f} (Min Std: {results.get('latent_min_std', 0.0):.3f})")
    print("-" * 65)
    print(f"{'Horizon':<10} | {'Model MSE':<12} | {'Identity Baseline':<18} | {'Scramble MSE':<12}")
    print("-" * 65)

    model_mse = results.get("model_mse_per_step", [])
    id_mse = results.get("identity_mse_per_step", [])
    sc_mse = results.get("scramble_mse_per_step", [])

    for k in range(len(model_mse)):
        print(f"k = {k+1:<6} | {model_mse[k]:<12.4f} | {id_mse[k]:<18.4f} | {sc_mse[k]:<12.4f}")

    print("=" * 65)
    # Senior engineer verdict check
    beats_id = all(m < i for m, i in zip(model_mse, id_mse)) if model_mse else False
    is_sensitive = all(m < s for m, s in zip(model_mse, sc_mse)) if model_mse else False

    print(f"Beats Identity Baseline:       {'✅ YES' if beats_id else '❌ NO (Warning: Check representation drift)'}")
    print(f"Action Sensitivity Confirmed:  {'✅ YES' if is_sensitive else '❌ NO (Warning: Action-blind predictor)'}")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Text-JEPA Model")
    parser.add_argument("--config", type=str, default="configs/baseline_alfworld.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[Text-JEPA] Evaluation device: {device}")

    # Load model
    model = TextJEPA(
        model_name=cfg["model"]["backbone_name"],
        latent_dim=cfg["model"]["latent_dim"],
        action_dim=cfg["model"]["action_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        use_layer_norm=cfg["model"].get("use_layer_norm", True),
    ).to(device)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Text-JEPA] Loaded weights from {args.checkpoint} (Epoch {ckpt.get('epoch', '?')})")
    else:
        print(f"[Text-JEPA] Warning: Checkpoint {args.checkpoint} not found. Running on initialized weights.")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_name"])
    collator = TextJEPACollator(
        tokenizer=tokenizer,
        max_obs_length=cfg["data"]["max_obs_length"],
        max_action_length=cfg["data"]["max_action_length"],
    )

    val_dataset = TrajectoryDataset(
        cfg["data"]["val_path"],
        horizon_k=cfg["loss"]["horizon_k"],
        max_tokens=cfg["data"]["max_history_tokens"],
        tokenizer=tokenizer,
    )
    val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collator)

    results = run_diagnostics(
        model=model,
        dataloader=val_loader,
        horizon_k=cfg["loss"]["horizon_k"],
        device=device,
    )
    print_diagnostic_report(results)


if __name__ == "__main__":
    main()
