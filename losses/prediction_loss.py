"""Multi-step Rollout Prediction Loss for Text-JEPA.

L_pred = sum_{k=1}^K gamma^k * || z_hat_{t+k} - z*_{t+k} ||_2^2

CRITICAL SENIOR ENGINEER SAFEGUARD:
Gradients must NEVER propagate into the target representations z*_{t+k}.
Targets are detached for the one-sided prediction objective. SIGReg encourages
representation diversity; stop-gradient alone does not prevent collapse.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStepPredictionLoss(nn.Module):
    """Discounted L2 multi-step prediction loss over horizon K."""

    def __init__(self, gamma: float = 1.0):
        super().__init__()
        self.gamma = gamma

    def forward(
        self,
        predicted_latents: torch.Tensor,
        target_latents: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Args:

            predicted_latents: Tensor of shape [B, K, D] from PredictorMLP.rollout().
            target_latents: Tensor of shape [B, K, D] from ObservationEncoder (detached).

        Returns:
            total_loss: Scalar loss tensor with gradients attached for backprop.
            step_losses: Dictionary of per-horizon MSE floats for monitoring.
        """
        # Strict safeguard: ensure targets do not track gradients
        targets = target_latents.detach()

        batch_size, horizon, dim = predicted_latents.shape
        total_loss = torch.tensor(0.0, device=predicted_latents.device, dtype=predicted_latents.dtype)
        step_metrics: Dict[str, float] = {}

        for k in range(horizon):
            pred_k = predicted_latents[:, k, :]
            targ_k = targets[:, k, :]

            # MSE for step k+1: mean over batch and feature dims
            mse_k = F.mse_loss(pred_k, targ_k, reduction="mean")
            discount = self.gamma ** (k + 1)
            total_loss = total_loss + discount * mse_k

            step_metrics[f"loss_step_{k+1}"] = mse_k.item()

        step_metrics["total_pred_loss"] = total_loss.item()
        return total_loss, step_metrics
