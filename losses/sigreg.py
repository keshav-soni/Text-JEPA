"""LeWM SIGReg with the Text-JEPA loss/diagnostics interface.

The vendored upstream routine uses 17 trapezoidal knots over [0, 3],
reflects the integral to negative frequencies, and multiplies the entire
characteristic-function discrepancy by batch size. Random directions are
normalized; input embeddings are not. Only the current observation batch is
regularized here, represented as one time slice for the upstream [T, B, D] API.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from losses.lewm_sigreg import SIGReg


class SIGRegLoss(nn.Module):
    """Upstream LeWM statistic plus finite representation-health diagnostics."""

    def __init__(self, num_projections: int = 1024, knots: int = 17):
        super().__init__()
        if num_projections < 1 or knots < 2:
            raise ValueError("num_projections must be positive and knots at least 2")
        self.num_projections = num_projections
        self.regularizer = SIGReg(knots=knots, num_proj=num_projections)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Regularize unnormalized observation latents of shape [B, D]."""
        if z.ndim != 2 or not z.shape[0] or not z.shape[1]:
            raise ValueError("SIGReg expects a nonempty [B, D] tensor")

        loss = self.regularizer(z.unsqueeze(0))

        with torch.no_grad():
            std_per_dim = z.std(dim=0, unbiased=False)
            diagnostics = {
                "sigreg_loss": loss.item(),
                "latent_mean_norm": z.mean(dim=0).norm().item(),
                "latent_avg_std": std_per_dim.mean().item(),
                "latent_min_std": std_per_dim.min().item(),
                "latent_max_std": std_per_dim.max().item(),
            }
        return loss, diagnostics
