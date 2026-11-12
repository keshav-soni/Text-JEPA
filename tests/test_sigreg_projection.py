"""Offline architecture and gradient tests using a tiny real RoBERTa model."""

import pytest
import torch
from torch import nn
from transformers import AutoModel, RobertaConfig, RobertaModel

from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from models.encoders import ObservationProjectionHead, TextJEPAEncoders
from models.text_jepa import TextJEPA
from train import train_epoch, evaluate_epoch


@pytest.fixture
def offline_backbone(monkeypatch):
    def load(*args, **kwargs):
        config = RobertaConfig(vocab_size=32, hidden_size=24, intermediate_size=48,
                               num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=64)
        return RobertaModel(config)
    monkeypatch.setattr(AutoModel, "from_pretrained", load)


def test_observation_projection_architecture_and_full_output_rank():
    torch.manual_seed(31)
    head = ObservationProjectionHead()
    assert head.proj.in_features == 768 and head.proj.out_features == 1024
    assert isinstance(head.bn, nn.BatchNorm1d) and head.bn.num_features == 1024
    assert isinstance(head.activation, nn.GELU)
    assert head.output_proj.in_features == 1024 and head.output_proj.out_features == 64
    assert not any(isinstance(module, nn.LayerNorm) for module in head.modules())
    latents = head(torch.randn(128, 3, 768))
    assert latents.shape == (128, 64)
    # Regression for the old 64-D LayerNorm's rank-at-most-63 restriction.
    assert torch.linalg.matrix_rank(latents - latents.mean(dim=0)).item() == 64


@pytest.mark.parametrize("use_layer_norm", [True, False])
def test_observation_mlp_is_independent_of_action_layer_norm(offline_backbone, use_layer_norm):
    encoders = TextJEPAEncoders(latent_dim=8, use_layer_norm=use_layer_norm)
    assert isinstance(encoders.obs_head, ObservationProjectionHead)
    assert isinstance(encoders.obs_head.bn, nn.BatchNorm1d)
    assert isinstance(encoders.action_head.ln, nn.LayerNorm if use_layer_norm else nn.Identity)
    if use_layer_norm:
        assert encoders.action_head.ln.normalized_shape == (1024,)
    assert encoders.action_head.output_proj.in_features == 1024
    assert encoders.action_head.output_proj.out_features == 8
    assert all(not parameter.requires_grad for parameter in encoders.backbone.parameters())
    assert all(parameter.requires_grad for parameter in encoders.obs_head.parameters())


def test_batchnorm_tracks_training_batches_and_uses_fixed_stats_in_eval():
    head = ObservationProjectionHead(embed_dim=24, latent_dim=8)
    features = torch.randn(8, 7, 24)
    head(features)
    assert head.bn.num_batches_tracked.item() == 1
    before = {name: buffer.clone() for name, buffer in head.bn.named_buffers()}
    head.eval()
    output = head(features)
    # Eval encodings must not depend on the other examples in the batch.
    torch.testing.assert_close(output[:1], head(features[:1]), atol=1e-6, rtol=1e-5)
    for name, buffer in head.bn.named_buffers():
        torch.testing.assert_close(buffer, before[name])


def test_singleton_training_keeps_gradients_without_updating_running_stats():
    head = ObservationProjectionHead(embed_dim=24, latent_dim=8)
    head(torch.randn(4, 7, 24))
    before = {name: buffer.clone() for name, buffer in head.bn.named_buffers()}
    features = torch.randn(1, 7, 24)
    output = head(features)
    assert output.shape == (1, 8) and torch.isfinite(output).all()
    with torch.no_grad():
        pooled = head.proj(head.pooler(features))
        normalized = nn.functional.batch_norm(
            pooled, head.bn.running_mean, head.bn.running_var,
            head.bn.weight, head.bn.bias, training=False, eps=head.bn.eps,
        )
        expected = head.output_proj(head.activation(normalized))
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    for parameter in (head.proj.weight, head.bn.weight, head.bn.bias, head.output_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    for name, buffer in head.bn.named_buffers():
        torch.testing.assert_close(buffer, before[name])


def test_sigreg_gradients_reach_final_projection_and_observation_head(offline_backbone):
    torch.manual_seed(7)
    model = TextJEPA(latent_dim=8, action_dim=8, hidden_dim=16)
    tokens = torch.randint(3, 32, (8, 7))
    z = model.encoders.encode_observation(tokens, torch.ones_like(tokens))
    loss, _ = SIGRegLoss(num_projections=16)(z)
    loss.backward()
    head = model.encoders.obs_head
    for parameter in (head.output_proj.weight, head.output_proj.bias, head.bn.weight, head.bn.bias, head.proj.weight, head.pooler.query):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.encoders.backbone.parameters())
    assert all(parameter.grad is None for parameter in model.encoders.action_head.parameters())
    assert all(parameter.grad is None for parameter in model.predictor.parameters())


class RecordingSIGReg(SIGRegLoss):
    def forward(self, z):
        self.input = z.detach().clone()
        return super().forward(z)


class RecordingPredictionLoss(MultiStepPredictionLoss):
    def forward(self, predicted, target):
        assert not target.requires_grad
        return super().forward(predicted, target)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_train_and_validation_use_same_unnormalized_state_space(offline_backbone, batch_size):
    torch.manual_seed(11)
    model = TextJEPA(latent_dim=8, action_dim=8, hidden_dim=16)
    with torch.no_grad():
        model.encoders.obs_head.output_proj.weight.mul_(2)
        model.encoders.obs_head.output_proj.bias.fill_(3)
    batch = {
        "obs_0_input_ids": torch.randint(3, 32, (batch_size, 7)),
        "obs_0_attention_mask": torch.ones(batch_size, 7, dtype=torch.long),
        "action_input_ids": torch.randint(3, 32, (batch_size, 3, 4)),
        "action_attention_mask": torch.ones(batch_size, 3, 4, dtype=torch.long),
        "target_obs_input_ids": torch.randint(3, 32, (batch_size, 3, 7)),
        "target_obs_attention_mask": torch.ones(batch_size, 3, 7, dtype=torch.long),
    }
    with torch.no_grad():
        expected = torch.stack([
            model.encoders.encode_observation(batch["obs_0_input_ids"], batch["obs_0_attention_mask"]),
            *[model.encoders.encode_observation(batch["target_obs_input_ids"][:, k],
                                               batch["target_obs_attention_mask"][:, k]) for k in range(3)],
        ])
    initial_batches = model.encoders.obs_head.bn.num_batches_tracked.item()
    initial_backbone = next(model.encoders.backbone.parameters()).detach().clone()
    initial_output = model.encoders.obs_head.output_proj.weight.detach().clone()
    sigreg = RecordingSIGReg(num_projections=16)
    pred = RecordingPredictionLoss()
    optimizer = torch.optim.SGD((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-3)
    metrics = train_epoch(model, [batch], optimizer, None, pred, sigreg, 0.01, 1.0, torch.device("cpu"))
    torch.testing.assert_close(sigreg.input, expected)
    assert not torch.equal(initial_output, model.encoders.obs_head.output_proj.weight)
    torch.testing.assert_close(initial_backbone, next(model.encoders.backbone.parameters()))
    assert not model.encoders.backbone.training
    # Initial observation plus three future observation batches update BatchNorm.
    assert model.encoders.obs_head.bn.num_batches_tracked.item() == initial_batches + (4 if batch_size > 1 else 0)
    assert torch.isfinite(torch.tensor(metrics["train/total_loss"]))
    model.eval()
    before_eval = {name: buffer.clone() for name, buffer in model.encoders.obs_head.bn.named_buffers()}
    with torch.no_grad():
        expected_eval = torch.stack([
            model.encoders.encode_observation(batch["obs_0_input_ids"], batch["obs_0_attention_mask"]),
            *[model.encoders.encode_observation(batch["target_obs_input_ids"][:, k],
                                               batch["target_obs_attention_mask"][:, k]) for k in range(3)],
        ])
    metrics = evaluate_epoch(model, [batch], pred, sigreg, 0.01, torch.device("cpu"))
    torch.testing.assert_close(sigreg.input, expected_eval)
    assert torch.isfinite(torch.tensor(metrics["val/total_loss"]))
    for name, buffer in model.encoders.obs_head.bn.named_buffers():
        torch.testing.assert_close(buffer, before_eval[name])


@pytest.mark.parametrize("sigreg_weight", [0., 1.])
@pytest.mark.parametrize("horizon", [1, 3])
def test_future_observation_gradients_come_only_from_sigreg(offline_backbone, sigreg_weight, horizon):
    torch.manual_seed(23)
    model = TextJEPA(latent_dim=8, action_dim=8, hidden_dim=16)
    batch_size = 4
    batch = {
        "obs_0_input_ids": torch.randint(3, 32, (batch_size, 7)),
        "obs_0_attention_mask": torch.ones(batch_size, 7, dtype=torch.long),
        "action_input_ids": torch.randint(3, 32, (batch_size, horizon, 4)),
        "action_attention_mask": torch.ones(batch_size, horizon, 4, dtype=torch.long),
        "target_obs_input_ids": torch.randint(3, 32, (batch_size, horizon, 7)),
        "target_obs_attention_mask": torch.ones(batch_size, horizon, 7, dtype=torch.long),
    }
    observations = []
    def record_observation(module, args, output):
        assert output.requires_grad
        output.retain_grad()
        observations.append(output)
    handle = model.encoders.obs_head.register_forward_hook(record_observation)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.)
    sigreg = RecordingSIGReg(num_projections=16)
    try:
        metrics = train_epoch(model, [batch], optimizer, None, RecordingPredictionLoss(),
                              sigreg, sigreg_weight, 0., torch.device("cpu"))
    finally:
        handle.remove()
    assert sigreg.input.shape == (horizon + 1, batch_size, 8)
    assert len(observations) == horizon + 1
    assert observations[0].grad.abs().sum() > 0
    for future in observations[1:]:
        assert future.grad is not None and torch.isfinite(future.grad).all()
        if sigreg_weight:
            assert future.grad.abs().sum() > 0
        else:
            assert torch.count_nonzero(future.grad) == 0
    assert all(p.grad is None for p in model.encoders.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders.action_head.parameters())
    assert metrics['train/total_loss'] == pytest.approx(
        metrics['train/pred_loss'] + sigreg_weight * metrics['train/sigreg_loss'])


def test_prediction_loss_trains_entire_action_projection(offline_backbone):
    torch.manual_seed(19)
    model = TextJEPA(latent_dim=8, action_dim=8, hidden_dim=16)
    tokens = torch.randint(3, 32, (4, 7))
    with torch.no_grad():
        state = model.encoders.encode_observation(tokens, torch.ones_like(tokens))
    action = model.encoders.encode_action(tokens, torch.ones_like(tokens))
    prediction = model.predictor(state, action)
    target = torch.randn_like(prediction)
    nn.functional.mse_loss(prediction, target).backward()
    for name, parameter in model.encoders.action_head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    assert all(parameter.grad is None for parameter in model.encoders.backbone.parameters())
    assert all(parameter.grad is None for parameter in model.encoders.obs_head.parameters())
