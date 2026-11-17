"""Unscaled LeWM-style SIGReg with the Text-JEPA diagnostics interface.

The adapted routine uses 17 trapezoidal knots over [0, 3],
reflects the integral to negative frequencies, and averages the discrepancy
without any multiplication by batch size. Random directions are
normalized; input embeddings are not. Each time slice is regularized across
its batch independently, then discrepancies are averaged over time slices.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from losses.lewm_sigreg import SIGReg


class SIGRegLoss(nn.Module):
    """Unscaled characteristic-function discrepancy and latent diagnostics."""

    def __init__(self, num_projections: int = 1024, knots: int = 17, pool_over_time: bool = False):
        super().__init__()
        if num_projections < 1 or knots < 2:
            raise ValueError("num_projections must be positive and knots at least 2")
        self.pool_over_time = pool_over_time
        self.num_projections = num_projections
        self.regularizer = SIGReg(knots=knots, num_proj=num_projections)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Accept [B, D] or [T, B, D]; diagnostics also average over time.

        The time axis contains encoded observations, including the initial
        state and future horizons. With pool_over_time, all time positions enter one empirical distribution.
        """
        if z.ndim not in (2, 3) or any(size == 0 for size in z.shape):
            raise ValueError("SIGReg expects a nonempty [B, D] or [T, B, D] tensor")
        states = z.unsqueeze(0) if z.ndim == 2 else z

        if self.pool_over_time:
            states = states.flatten(0, 1).unsqueeze(0)
        loss = self.regularizer(states)

        with torch.no_grad():
            std_per_dim = states.std(dim=1, unbiased=False)
            diagnostics = {
                "sigreg_loss": loss.item(),
                "latent_mean_norm": states.mean(dim=1).norm(dim=-1).mean().item(),
                "latent_avg_std": std_per_dim.mean().item(),
                "latent_min_std": std_per_dim.min(dim=-1).values.mean().item(),
                "latent_max_std": std_per_dim.max(dim=-1).values.mean().item(),
            }
        return loss, diagnostics
