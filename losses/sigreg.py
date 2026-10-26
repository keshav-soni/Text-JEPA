"""Sketched Isotropic Gaussian Regularizer (SIGReg) for Text-JEPA.

References:
- Maes et al. (2026), "LeWorldModel: Stable End-to-End Joint-Embedding Predictive
  Architecture from Pixels", arXiv:2603.19312.
- Platnick et al. (2026), "Plan for Text-JEPA" (Phase 1 Baseline).

How it works:
1. Samples M random unit projection vectors U ~ N(0, I), normalized to ||u|| = 1.
2. Projects latent vectors z in R^{B x D} down to 1D marginals: S = z @ U in R^{B x M}.
3. Under an isotropic Gaussian N(0, I_D), every 1D projection is distributed as N(0, 1).
4. Computes the Epps-Pulley characteristic function test statistic against N(0, 1)
   in closed-form for each 1D projection.
5. Returns the mean test statistic as the regularizer loss, blocking representation collapse.
"""

from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (SIGReg)."""

    def __init__(
        self,
        num_projections: int = 64,
        alpha: float = 1.0,
    ):
        """Args:

            num_projections: Number of random 1D projection directions M (default: 64).
            alpha: Weighting parameter for the Epps-Pulley test statistic (default: 1.0).
        """
        super().__init__()
        self.num_projections = num_projections
        self.alpha = alpha

    def _epps_pulley_statistic(self, s: torch.Tensor) -> torch.Tensor:
        """Computes the Epps-Pulley test statistic for 1D projections against N(0, 1).

        Args:
            s: Projected tensor of shape [B, M] (B samples, M projections).

        Returns:
            Normalized Epps-Pulley statistic averaged over the M projections.
        """
        # Transpose to [M, B] for batch processing across projections
        x = s.t()  # [M, B]
        M, B = x.shape

        if B < 2:
            # Need at least 2 samples to compute pairwise distances
            return torch.tensor(0.0, device=s.device, dtype=s.dtype)

        alpha = self.alpha

        # Term 1: Pairwise sample interaction: sum_{j, k} exp(-0.5 * alpha * (x_j - x_k)^2)
        # x.unsqueeze(2): [M, B, 1], x.unsqueeze(1): [M, 1, B]
        pairwise_diff_sq = (x.unsqueeze(2) - x.unsqueeze(1)) ** 2  # [M, B, B]
        t1 = torch.exp(-0.5 * alpha * pairwise_diff_sq).sum(dim=(1, 2))  # [M]

        # Term 2: Cross term with standard normal: 2 / sqrt(1 + alpha) * sum_j exp(-0.5 * alpha / (1 + alpha) * x_j^2)
        factor_2 = 2.0 / math.sqrt(1.0 + alpha)
        c2 = 0.5 * alpha / (1.0 + alpha)
        t2 = factor_2 * torch.exp(-c2 * (x ** 2)).sum(dim=1)  # [M]

        # Term 3: Constant term: B / sqrt(1 + 2*alpha)
        t3 = B / math.sqrt(1.0 + 2.0 * alpha)

        # Statistic for each projection: T = (t1 - t2 + t3) / B
        stat = (t1 - t2 + t3) / B  # [M]

        # Average over projections
        return stat.mean()

    def forward(
        self,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Args:

            z: Latent state tensor of shape [B, D].

        Returns:
            sigreg_loss: Differentiable scalar loss.
            diagnostics: Dictionary containing latent stats (mean, std, min_std, max_std).
        """
        B, D = z.shape

        # Sample M random directions on the unit sphere S^{D-1}
        # Random projections are sampled without grad
        u = torch.randn(D, self.num_projections, device=z.device, dtype=z.dtype)
        u = F.normalize(u, p=2, dim=0)  # [D, M]

        # Project representations: [B, D] @ [D, M] -> [B, M]
        s = torch.matmul(z, u)

        # Compute regularizer loss via Epps-Pulley normality test
        loss = self._epps_pulley_statistic(s)

        # Compute diagnostics for representation health monitoring
        with torch.no_grad():
            std_per_dim = z.std(dim=0)
            mean_norm = z.mean(dim=0).norm().item()
            avg_std = std_per_dim.mean().item()
            min_std = std_per_dim.min().item()
            max_std = std_per_dim.max().item()

        diagnostics = {
            "sigreg_loss": loss.item(),
            "latent_mean_norm": mean_norm,
            "latent_avg_std": avg_std,
            "latent_min_std": min_std,
            "latent_max_std": max_std,
        }

        return loss, diagnostics
