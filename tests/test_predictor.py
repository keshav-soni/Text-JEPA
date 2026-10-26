"""Unit tests for PredictorMLP dynamics predictor."""

import pytest
import torch
from models.predictor import PredictorMLP


def test_predictor_single_step():
    batch_size = 4
    latent_dim = 64
    action_dim = 64

    model = PredictorMLP(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=512)

    z_t = torch.randn(batch_size, latent_dim)
    a_t = torch.randn(batch_size, action_dim)

    z_next = model(z_t, a_t)
    assert z_next.shape == (batch_size, latent_dim)


def test_predictor_multi_step_rollout():
    batch_size = 4
    latent_dim = 64
    action_dim = 64
    horizon_k = 3

    model = PredictorMLP(latent_dim=latent_dim, action_dim=action_dim, hidden_dim=512)

    z_0 = torch.randn(batch_size, latent_dim)
    actions = torch.randn(batch_size, horizon_k, action_dim)

    preds = model.rollout(z_0, actions)
    assert preds.shape == (batch_size, horizon_k, latent_dim)

    # Test backward pass
    loss = preds.sum()
    loss.backward()

    # Check gradients exist in all predictor layers
    for param in model.parameters():
        assert param.grad is not None
