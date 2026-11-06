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


@pytest.mark.parametrize("horizon", [1, 3])
def test_zero_residual_preserves_state_through_rollout(horizon):
    model = PredictorMLP(latent_dim=3, action_dim=2, hidden_dim=8)
    with torch.no_grad():
        model.net[-1].weight.zero_()
        model.net[-1].bias.zero_()
    state = torch.randn(4, 3)
    actions = torch.randn(4, horizon, 2)
    torch.testing.assert_close(model(state, actions[:, 0]), state)
    expected = state[:, None, :].expand(-1, horizon, -1)
    torch.testing.assert_close(model.rollout(state, actions), expected)


@pytest.mark.parametrize("horizon", [1, 3])
def test_constant_residual_accumulates_at_each_step(horizon):
    model = PredictorMLP(latent_dim=3, action_dim=2, hidden_dim=8)
    delta = torch.tensor([0.25, -0.5, 1.0])
    with torch.no_grad():
        model.net[-1].weight.zero_()
        model.net[-1].bias.copy_(delta)
    state = torch.randn(4, 3)
    predictions = model.rollout(state, torch.randn(4, horizon, 2))
    steps = torch.arange(1, horizon + 1).reshape(1, horizon, 1)
    torch.testing.assert_close(predictions, state[:, None, :] + steps * delta)


def test_residual_rollout_feeds_back_state_and_preserves_temporal_gradients():
    model = PredictorMLP(latent_dim=2, action_dim=2, hidden_dim=8)
    # An analytically solvable residual: delta = -0.5 * current_state + action.
    model.net = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.net.weight.copy_(torch.cat([-0.5 * torch.eye(2), torch.eye(2)], dim=1))
    state = torch.tensor([[2.0, -4.0]], requires_grad=True)
    actions = torch.tensor([[[1.0, 2.0], [-2.0, 1.0], [0.5, -1.0]]], requires_grad=True)
    predictions = model.rollout(state, actions)
    expected = torch.tensor([[[2.0, 0.0], [-1.0, 1.0], [0.0, -0.5]]])
    torch.testing.assert_close(predictions, expected)
    # Supervision at the last horizon must reach the initial state and all actions.
    predictions[:, -1].sum().backward()
    torch.testing.assert_close(state.grad, torch.full_like(state, 0.125))
    expected_action_grad = torch.tensor([[[0.25, 0.25], [0.5, 0.5], [1.0, 1.0]]])
    torch.testing.assert_close(actions.grad, expected_action_grad)
    assert model.net.weight.grad is not None and torch.isfinite(model.net.weight.grad).all()
