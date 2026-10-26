"""End-to-end integration test for Text-JEPA baseline model."""

import pytest
import torch
from models.text_jepa import TextJEPA
from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss


def test_text_jepa_end_to_end_step():
    """Verify integrated model forward pass and loss computation."""
    latent_dim = 64
    batch_size = 2
    horizon_k = 3

    # Instantiate model (mock or standard with tiny dims for quick unit test)
    model = TextJEPA(latent_dim=latent_dim, action_dim=latent_dim, hidden_dim=128)
    loss_pred_fn = MultiStepPredictionLoss(gamma=1.0)
    loss_sigreg_fn = SIGRegLoss(num_projections=16)

    # Synthetic observation and action latents
    z_0 = torch.randn(batch_size, latent_dim, requires_grad=True)
    action_latents = torch.randn(batch_size, horizon_k, latent_dim, requires_grad=True)
    target_latents = torch.randn(batch_size, horizon_k, latent_dim)

    # 1. Rollout in latent space
    predicted_latents = model.rollout(z_0, action_latents)
    assert predicted_latents.shape == (batch_size, horizon_k, latent_dim)

    # 2. Compute losses
    l_pred, pred_metrics = loss_pred_fn(predicted_latents, target_latents)
    l_sigreg, sig_metrics = loss_sigreg_fn(z_0)

    lambda_sig = 0.01
    total_loss = l_pred + lambda_sig * l_sigreg

    # 3. Backward
    total_loss.backward()

    # Predictor weights must have gradients
    for p in model.predictor.parameters():
        assert p.grad is not None
