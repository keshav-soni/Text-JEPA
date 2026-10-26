"""Unit tests for MultiStepPredictionLoss and target detachment."""

import pytest
import torch
from losses.prediction_loss import MultiStepPredictionLoss


def test_multistep_prediction_loss():
    loss_fn = MultiStepPredictionLoss(gamma=0.9)
    batch_size = 4
    horizon_k = 3
    dim = 64

    preds = torch.randn(batch_size, horizon_k, dim, requires_grad=True)
    targets = torch.randn(batch_size, horizon_k, dim, requires_grad=True)

    total_loss, metrics = loss_fn(preds, targets)

    # Check metrics keys
    assert "loss_step_1" in metrics
    assert "loss_step_2" in metrics
    assert "loss_step_3" in metrics
    assert "total_pred_loss" in metrics

    # Backward pass
    total_loss.backward()

    # Predictions MUST have gradients
    assert preds.grad is not None

    # SENIOR ENGINEER SAFEGUARD: Targets must NOT receive any gradient!
    assert targets.grad is None
