"""Training pipeline for Text-JEPA baseline.

Features:
- Frozen RoBERTa backbone with optimized attention heads and predictor MLP.
- Multi-step prediction loss (K=3) with strict prediction-target stop-gradients.
- SIGReg averaged over initial and encoded future states to prevent collapse.
- Latent distribution monitoring (standard deviation and mean norm per epoch).
- Best checkpoint saving and TensorBoard metric logging.
"""

from typing import Any, Dict, Optional, Tuple
import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml
from tqdm import tqdm

from models.text_jepa import TextJEPA
from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from data.dataset import TrajectoryDataset, TextJEPACollator


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_pref: str = "auto") -> torch.device:
    """Selects compute device (CUDA, Apple MPS, or CPU)."""
    if device_pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_pref)


def state_regularization(states, sigreg_loss_fn):
    if sigreg_loss_fn is not None:
        return sigreg_loss_fn(states)
    with torch.no_grad():
        pooled = states.flatten(0, 1)
        diagnostics = {
            "latent_mean_norm": pooled.mean(dim=0).norm().item(),
            "latent_avg_std": pooled.std(dim=0, unbiased=False).mean().item(),
        }
    return states.new_zeros(()), diagnostics


def train_epoch(
    model: TextJEPA,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    pred_loss_fn: MultiStepPredictionLoss,
    sigreg_loss_fn: Optional[SIGRegLoss],
    lambda_sigreg: float,
    max_grad_norm: float,
    device: torch.device,
) -> Dict[str, float]:
    """Runs a single training epoch."""
    model.train()
    model.encoders.backbone.eval()  # Strictly keep frozen backbone in eval mode

    total_loss_accum = 0.0
    pred_loss_accum = 0.0
    sigreg_loss_accum = 0.0
    step_losses_accum = {f"loss_step_{k+1}": 0.0 for k in range(pred_loss_fn.gamma != 0 and 3 or 3)}
    num_batches = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        optimizer.zero_grad()

        if 'cached_actions' in batch:
            if 'pooled_states' in batch:
                z_0, *targ_latents_list = batch['pooled_states']
            else:
                z_0, *targ_latents_list = [model.encoders.obs_head(x, mask) for x, mask in batch['cached_states']]
            action_latents = torch.stack([model.encoders.action_head(x, mask)
                                          for x, mask in batch['cached_actions']], dim=1)
            predicted_latents = model.rollout(z_0, action_latents)
            target_latents = torch.stack(targ_latents_list, dim=1)
        else:
            # Move tensors to device
            obs_0_ids = batch["obs_0_input_ids"].to(device)
            obs_0_mask = batch["obs_0_attention_mask"].to(device)
            act_ids = batch["action_input_ids"].to(device)         # [B, K, L_a]
            act_mask = batch["action_attention_mask"].to(device)   # [B, K, L_a]
            targ_ids = batch["target_obs_input_ids"].to(device)    # [B, K, L_o]
            targ_mask = batch["target_obs_attention_mask"].to(device) # [B, K, L_o]

            batch_size, horizon_k, _ = act_ids.shape

            # 1. Encode initial state z_0
            z_0 = model.encoders.encode_observation(obs_0_ids, obs_0_mask)

            # 2. Encode action sequence [a_0, ..., a_{K-1}]
            act_latents_list = []
            for k in range(horizon_k):
                a_k = model.encoders.encode_action(act_ids[:, k, :], act_mask[:, k, :])
                act_latents_list.append(a_k)
            action_latents = torch.stack(act_latents_list, dim=1)  # [B, K, D]

            # 3. Rollout in latent space
            predicted_latents = model.rollout(z_0, action_latents)  # [B, K, D]

            # 4. Encode future observations with gradients for SIGReg only.
            targ_latents_list = [
                model.encoders.encode_observation(targ_ids[:, k, :], targ_mask[:, k, :])
                for k in range(horizon_k)
            ]
            target_latents = torch.stack(targ_latents_list, dim=1)  # [B, K, D]

        # 5. Compute losses
        l_pred, pred_metrics = pred_loss_fn(predicted_latents, target_latents.detach())
        # The configured regularizer pools all encoded positions for this recipe.
        encoded_states = torch.stack([z_0, *targ_latents_list], dim=0)
        l_sigreg, sig_metrics = state_regularization(encoded_states, sigreg_loss_fn)
        loss = l_pred + lambda_sigreg * l_sigreg

        # 6. Backward and step
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=max_grad_norm,
            )
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Accumulate metrics
        total_loss_accum += loss.item()
        pred_loss_accum += l_pred.item()
        sigreg_loss_accum += l_sigreg.item()
        for k_key in step_losses_accum:
            if k_key in pred_metrics:
                step_losses_accum[k_key] += pred_metrics[k_key]
        num_batches += 1

    if num_batches == 0:
        return {}

    metrics = {
        "train/total_loss": total_loss_accum / num_batches,
        "train/pred_loss": pred_loss_accum / num_batches,
        "train/sigreg_loss": sigreg_loss_accum / num_batches,
        "train/latent_avg_std": sig_metrics.get("latent_avg_std", 0.0),
        "train/latent_mean_norm": sig_metrics.get("latent_mean_norm", 0.0),
    }
    for k_key, v in step_losses_accum.items():
        metrics[f"train/{k_key}"] = v / num_batches
    return metrics


@torch.no_grad()
def evaluate_epoch(
    model: TextJEPA,
    dataloader: DataLoader,
    pred_loss_fn: MultiStepPredictionLoss,
    sigreg_loss_fn: Optional[SIGRegLoss],
    lambda_sigreg: float,
    device: torch.device,
) -> Dict[str, float]:
    """Runs evaluation on validation dataset."""
    model.eval()

    total_loss_accum = 0.0
    pred_loss_accum = 0.0
    sigreg_loss_accum = 0.0
    step_losses_accum = {f"loss_step_{k+1}": 0.0 for k in range(3)}
    num_batches = 0
    last_sig_metrics: Dict[str, float] = {}

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        obs_0_ids = batch["obs_0_input_ids"].to(device)
        obs_0_mask = batch["obs_0_attention_mask"].to(device)
        act_ids = batch["action_input_ids"].to(device)
        act_mask = batch["action_attention_mask"].to(device)
        targ_ids = batch["target_obs_input_ids"].to(device)
        targ_mask = batch["target_obs_attention_mask"].to(device)

        batch_size, horizon_k, _ = act_ids.shape

        z_0 = model.encoders.encode_observation(obs_0_ids, obs_0_mask)
        act_latents = torch.stack(
            [model.encoders.encode_action(act_ids[:, k, :], act_mask[:, k, :]) for k in range(horizon_k)],
            dim=1,
        )
        predicted_latents = model.rollout(z_0, act_latents)

        target_latents = torch.stack(
            [model.encoders.encode_observation(targ_ids[:, k, :], targ_mask[:, k, :]).detach() for k in range(horizon_k)],
            dim=1,
        )

        l_pred, pred_metrics = pred_loss_fn(predicted_latents, target_latents)
        encoded_states = torch.cat([z_0.unsqueeze(0), target_latents.transpose(0, 1)], dim=0)
        l_sigreg, sig_metrics = state_regularization(encoded_states, sigreg_loss_fn)
        loss = l_pred + lambda_sigreg * l_sigreg
        last_sig_metrics = sig_metrics

        total_loss_accum += loss.item()
        pred_loss_accum += l_pred.item()
        sigreg_loss_accum += l_sigreg.item()
        for k_key in step_losses_accum:
            if k_key in pred_metrics:
                step_losses_accum[k_key] += pred_metrics[k_key]
        num_batches += 1

    if num_batches == 0:
        return {}

    metrics = {
        "val/total_loss": total_loss_accum / num_batches,
        "val/pred_loss": pred_loss_accum / num_batches,
        "val/sigreg_loss": sigreg_loss_accum / num_batches,
        "val/latent_avg_std": last_sig_metrics.get("latent_avg_std", 0.0),
        "val/latent_mean_norm": last_sig_metrics.get("latent_mean_norm", 0.0),
    }
    for k_key, v in step_losses_accum.items():
        metrics[f"val/{k_key}"] = v / num_batches
    return metrics


def train(config: Dict[str, Any]) -> None:
    """Main training orchestrator."""
    set_seed(42)
    device = get_device(config["training"].get("device", "auto"))
    print(f"[Text-JEPA] Using device: {device}")

    # Create directories
    ckpt_dir = config["output"]["checkpoint_dir"]
    log_dir = config["output"]["log_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)

    # Initialize Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["backbone_name"])
    observation_pooling = config["model"].get("observation_pooling", "learned")
    model = TextJEPA(
        observation_pooling=observation_pooling,
        model_name=config["model"]["backbone_name"],
        latent_dim=config["model"]["latent_dim"],
        action_dim=config["model"]["action_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        use_layer_norm=config["model"].get("use_layer_norm", True),
    ).to(device)

    # Losses
    pred_loss_fn = MultiStepPredictionLoss(gamma=config["loss"]["gamma"])
    lambda_sigreg = config["loss"]["lambda_sigreg"]
    if observation_pooling == "masked_mean" and lambda_sigreg != 0:
        raise ValueError("Use zero SIGReg weight for frozen masked-mean targets")
    sigreg_loss_fn = None if observation_pooling == "masked_mean" else SIGRegLoss(
        num_projections=config["loss"]["sigreg_num_projections"],
        knots=config["loss"].get("sigreg_knots", 17),
    ).to(device)

    # Datasets
    collator = TextJEPACollator(
        tokenizer=tokenizer,
        max_obs_length=config["data"]["max_obs_length"],
        max_action_length=config["data"]["max_action_length"],
    )

    train_path = config["data"]["train_path"]
    val_path = config["data"]["val_path"]

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training dataset not found at {train_path}.")

    train_dataset = TrajectoryDataset(
        train_path,
        horizon_k=config["loss"]["horizon_k"],
        max_tokens=config["data"]["max_history_tokens"],
        tokenizer=tokenizer,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=collator,
    )

    val_loader = None
    if os.path.exists(val_path):
        val_dataset = TrajectoryDataset(
            val_path,
            horizon_k=config["loss"]["horizon_k"],
            max_tokens=config["data"]["max_history_tokens"],
            tokenizer=tokenizer,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            collate_fn=collator,
        )

    # Optimizer: optimize ONLY parameters that require gradients (heads and predictor)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    num_epochs = config["training"]["num_epochs"]
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * config["training"].get("warmup_ratio", 0.1))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")

    print(f"[Text-JEPA] Starting training for {num_epochs} epochs ({total_steps} steps)...")
    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            pred_loss_fn=pred_loss_fn,
            sigreg_loss_fn=sigreg_loss_fn,
            lambda_sigreg=lambda_sigreg,
            max_grad_norm=config["training"]["max_grad_norm"],
            device=device,
        )

        val_metrics = {}
        if val_loader is not None:
            val_metrics = evaluate_epoch(
                model=model,
                dataloader=val_loader,
                pred_loss_fn=pred_loss_fn,
                sigreg_loss_fn=sigreg_loss_fn,
                lambda_sigreg=lambda_sigreg,
                device=device,
            )

        # Logging
        for k, v in {**train_metrics, **val_metrics}.items():
            writer.add_scalar(k, v, epoch)

        val_info = f" | Val Pred Loss: {val_metrics.get('val/pred_loss', 0.0):.4f}" if val_metrics else ""
        print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train Pred Loss: {train_metrics.get('train/pred_loss', 0.0):.4f}{val_info} | Latent Std: {train_metrics.get('train/latent_avg_std', 0.0):.3f}")

        # Checkpointing
        current_val_loss = val_metrics.get("val/pred_loss", train_metrics.get("train/pred_loss", 0.0))
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "config": config,
            }, ckpt_path)

    writer.close()
    print(f"[Text-JEPA] Training complete. Best checkpoint saved to {os.path.join(ckpt_dir, 'best_model.pt')}")


if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
    from train_updates import main
    sys.exit(main())
