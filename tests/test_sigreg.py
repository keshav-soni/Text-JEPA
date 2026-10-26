"""Unit tests for SIGReg loss (Sketched Isotropic Gaussian Regularizer)."""

import pytest
import torch
from losses.sigreg import SIGRegLoss


def test_sigreg_gaussian_vs_collapsed():
    """Verify that a collapsed representation incurs much higher loss than isotropic Gaussian."""
    sigreg = SIGRegLoss(num_projections=64, alpha=1.0)
    batch_size = 64
    dim = 64

    # Case 1: True standard normal samples
    z_gaussian = torch.randn(batch_size, dim)
    loss_gaussian, diag_g = sigreg(z_gaussian)

    # Case 2: Degenerate collapsed representations (all samples identical)
    z_collapsed = torch.zeros(batch_size, dim)
    loss_collapsed, diag_c = sigreg(z_collapsed)

    # Collapsed representation MUST have significantly higher regularizer penalty
    assert loss_collapsed.item() > loss_gaussian.item()
    assert diag_c["latent_avg_std"] == 0.0
    assert diag_g["latent_avg_std"] > 0.8


def test_sigreg_backward():
    """Verify gradients properly backpropagate through SIGReg into representations."""
    sigreg = SIGRegLoss(num_projections=32, alpha=1.0)
    z = torch.randn(16, 64, requires_grad=True)

    loss, _ = sigreg(z)
    loss.backward()

    assert z.grad is not None
    assert not torch.isnan(z.grad).any()
