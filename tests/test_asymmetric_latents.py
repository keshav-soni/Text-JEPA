"""Exercise unequal state/action dimensions without downloading a backbone."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from models.encoders import TextJEPAEncoders
from models.text_jepa import TextJEPA


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768)
        self.embedding = nn.Embedding(32, 768)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


@pytest.fixture
def offline_backbone(monkeypatch):
    monkeypatch.setattr("models.encoders.AutoModel.from_pretrained", lambda _: TinyBackbone())


@pytest.mark.parametrize("state,hidden,counts", [
    (64, 512, (855872, 855872, 361536)),
])
def test_state_action_dimensions_through_encoding_rollout_and_backward(offline_backbone, state, hidden, counts):
    torch.manual_seed(42)
    model = TextJEPA(model_name="offline", latent_dim=state, action_dim=64, hidden_dim=hidden)
    modules = (model.encoders.obs_head, model.encoders.action_head, model.predictor)
    assert tuple(sum(p.numel() for p in m.parameters()) for m in modules) == counts
    ids = torch.randint(0, 32, (4, 8))
    mask = torch.ones_like(ids)
    mask[:, -2:] = 0
    z, action, next_z = model(ids, mask, ids.flip(1), mask)
    assert z.shape == next_z.shape == (4, state)
    assert action.shape == (4, 64)
    predicted = model.rollout(z, action[:, None].expand(-1, 3, -1))
    assert predicted.shape == (4, 3, state)
    targets = model.encoders.encode_observation(ids.flip(1), mask)
    targets.retain_grad()
    prediction_loss, _ = MultiStepPredictionLoss()(predicted, targets[:, None].expand(-1, 3, -1))
    prediction_loss.backward(retain_graph=True)
    assert targets.grad is None
    for module in modules:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.encoders.backbone.parameters())
    # Future encodings still receive regularization gradients after prediction detachment.
    regularization, _ = SIGRegLoss(num_projections=8)(torch.stack([z, targets]))
    regularization.backward()
    assert targets.grad is not None and torch.isfinite(targets.grad).all()
    model.eval()
    with torch.no_grad():
        assert model.encoders.encode_observation(ids[:1], mask[:1]).shape == (1, state)
        assert model.encoders.encode_action(ids[:1], mask[:1]).shape == (1, 64)


def test_standalone_encoder_preserves_implicit_shared_dimension(offline_backbone):
    encoders = TextJEPAEncoders(model_name="offline", latent_dim=24)
    assert encoders.obs_head.output_proj.out_features == 24
    assert encoders.action_head.output_proj.out_features == 24


def test_fixed_mean_uses_nonpadding_backbone_features_for_dynamics(offline_backbone):
    model = TextJEPA(model_name="offline", latent_dim=768, observation_pooling="masked_mean")
    encoders = model.encoders
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    tokens = encoders.extract_features(ids, mask)
    expected = torch.stack([tokens[0].mean(0), tokens[1, :2].mean(0)])
    state, action, _ = model(ids, mask, ids, mask)
    torch.testing.assert_close(state, expected)
    assert not state.requires_grad and not list(encoders.obs_head.parameters())
    predicted = model.rollout(state, action[:, None].expand(-1, 3, -1))
    targets = encoders.encode_observation(ids.flip(0), mask.flip(0))
    loss, _ = MultiStepPredictionLoss()(predicted, targets[:, None].expand_as(predicted))
    loss.backward()
    for module in (encoders.action_head, model.predictor):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
