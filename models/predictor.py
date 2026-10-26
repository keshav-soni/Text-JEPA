"""Dynamics Predictor for Text-JEPA.

Architecture:
- 3-layer MLP: 128 -> 512 -> 512 -> 64 with GELU non-linearities.
- Input: Concatenation of current latent state z_t (64-d) and action latent a_t (64-d).
- Output: Predicted next latent state z_hat_{t+1} (64-d).
- Autoregressive multi-step rollout in latent space for horizon K (e.g., K=3).
"""

from typing import List, Tuple
import torch
import torch.nn as nn


class PredictorMLP(nn.Module):
    """3-layer MLP predicting next latent state from current latent state and action."""

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 64,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        input_dim = latent_dim + action_dim  # 64 + 64 = 128

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        """Single-step transition: z_hat_{t+1} = P([z_t; a_t]).

        Args:
            z_t: Current latent state tensor of shape [B, latent_dim].
            a_t: Action latent vector of shape [B, action_dim].

        Returns:
            z_hat_{t+1}: Predicted next latent state of shape [B, latent_dim].
        """
        x = torch.cat([z_t, a_t], dim=-1)  # [B, 128]
        return self.net(x)                 # [B, 64]

    def rollout(self, z_0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive multi-step rollout in latent space.

        Args:
            z_0: Initial latent state [B, latent_dim].
            actions: Sequence of action latents [B, K, action_dim].

        Returns:
            predictions: Tensor of shape [B, K, latent_dim] containing
                         [z_hat_{t+1}, z_hat_{t+2}, ..., z_hat_{t+K}].
        """
        batch_size, horizon, _ = actions.shape
        preds: List[torch.Tensor] = []
        z_curr = z_0

        for k in range(horizon):
            a_curr = actions[:, k, :]
            z_next = self.forward(z_curr, a_curr)
            preds.append(z_next)
            z_curr = z_next  # Feed predicted state into next transition step

        return torch.stack(preds, dim=1)  # [B, K, latent_dim]
