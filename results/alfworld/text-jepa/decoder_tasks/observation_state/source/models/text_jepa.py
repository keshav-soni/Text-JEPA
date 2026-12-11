"""Text-JEPA Full Model Orchestrator.

Combines:
- Observation Encoder psi_O
- Action Encoder psi_A
- Residual latent transition z_next = z + MLP([z; action])
- Multi-step rollout mechanics with strict target detachment
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from models.encoders import TextJEPAEncoders
from models.predictor import PredictorMLP


class TextJEPA(nn.Module):
    """Integrated Text-JEPA baseline model for textual environments."""

    def __init__(
        self,
        model_name: str = "roberta-base",
        latent_dim: int = 64,
        action_dim: int = 64,
        hidden_dim: int = 512,
        use_layer_norm: bool = True,
        observation_pooling: str = "learned",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        # Observation state uses the configured pooling head.
        # Action MLP: 1024-wide optional LayerNorm/GELU, then unnormalized output.
        self.encoders = TextJEPAEncoders(
            model_name=model_name,
            latent_dim=latent_dim,
            use_layer_norm=use_layer_norm,
            observation_pooling=observation_pooling,
            action_dim=action_dim,
        )

        # Residual transition: z_hat_{t+1} = z_t + MLP([z_t; a_t])
        self.predictor = PredictorMLP(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )

    def forward(
        self,
        obs_input_ids: torch.Tensor,
        obs_attention_mask: torch.Tensor,
        action_input_ids: torch.Tensor,
        action_attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward pass.

        Returns:
            z_t: Current latent state [B, latent_dim]
            a_t: Current action latent [B, action_dim]
            z_hat_next: Predicted next latent state [B, latent_dim]
        """
        z_t = self.encoders.encode_observation(obs_input_ids, obs_attention_mask)
        a_t = self.encoders.encode_action(action_input_ids, action_attention_mask)
        z_hat_next = self.predictor(z_t, a_t)
        return z_t, a_t, z_hat_next

    def rollout(
        self,
        z_0: torch.Tensor,
        action_latents: torch.Tensor,
    ) -> torch.Tensor:
        """Rolls out predictions autoregressively in latent space.

        Args:
            z_0: Initial latent state [B, latent_dim]
            action_latents: Tensor of action latents [B, K, action_dim]

        Returns:
            predicted_latents: [B, K, latent_dim]
        """
        return self.predictor.rollout(z_0, action_latents)
