"""Integration test for training and evaluation pipeline."""

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from models.text_jepa import TextJEPA
from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from data.dataset import TrajectoryDataset, TextJEPACollator
from train import train_epoch, evaluate_epoch
from evaluate import run_diagnostics


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("roberta-base")


@pytest.fixture
def mock_dataset(tokenizer):
    episodes = [
        {
            "task_id": f"task_{i}",
            "task_desc": "clean the kitchen",
            "steps": [
                {"obs": f"You see kitchen area {j}", "action": f"clean counter {j}"}
                for j in range(5)
            ] + [{"obs": "Kitchen is clean", "action": None}]
        }
        for i in range(4)
    ]
    return TrajectoryDataset(episodes, horizon_k=3, tokenizer=tokenizer)


def test_train_and_eval_pipeline(tokenizer, mock_dataset):
    device = torch.device("cpu")
    model = TextJEPA(
        model_name="roberta-base",
        latent_dim=64,
        action_dim=64,
        hidden_dim=128,
    ).to(device)

    # Record initial weights of frozen backbone and trainable predictor
    initial_backbone_param = next(model.encoders.backbone.parameters()).clone()
    initial_predictor_param = next(model.predictor.parameters()).clone()

    collator = TextJEPACollator(tokenizer=tokenizer, max_obs_length=128, max_action_length=16)
    dataloader = DataLoader(mock_dataset, batch_size=2, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    pred_loss_fn = MultiStepPredictionLoss(gamma=1.0)
    sigreg_loss_fn = SIGRegLoss(num_projections=16)

    # 1. Run 1 training epoch
    train_metrics = train_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=None,
        pred_loss_fn=pred_loss_fn,
        sigreg_loss_fn=sigreg_loss_fn,
        lambda_sigreg=0.01,
        max_grad_norm=1.0,
        device=device,
    )

    assert "train/total_loss" in train_metrics
    assert not torch.isnan(torch.tensor(train_metrics["train/total_loss"]))
    assert train_metrics["train/total_loss"] > 0

    # 2. Verify frozen backbone was NOT updated
    final_backbone_param = next(model.encoders.backbone.parameters())
    assert torch.equal(initial_backbone_param, final_backbone_param)

    # 3. Verify trainable predictor WAS updated
    final_predictor_param = next(model.predictor.parameters())
    assert not torch.equal(initial_predictor_param, final_predictor_param)

    # 4. Run diagnostics evaluation
    diag_results = run_diagnostics(
        model=model,
        dataloader=dataloader,
        horizon_k=3,
        device=device,
    )

    assert len(diag_results["model_mse_per_step"]) == 3
    assert len(diag_results["identity_mse_per_step"]) == 3
    assert len(diag_results["scramble_mse_per_step"]) == 3
    assert diag_results["latent_effective_rank"] > 1.0
