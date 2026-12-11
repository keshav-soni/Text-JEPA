"""The probe runner must bind checkpoints to their training configuration."""

import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import probe_scienceworld


@pytest.mark.parametrize('history_budget', [8190, 510])
def test_probe_checkpoint_must_match_run_configuration(tmp_path, monkeypatch, history_budget):
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(train_game_ids=['train/0'], dev_game_ids=['dev/0'])))
    config = dict(model={'latent_dim': 768}, max_history_tokens=8190, updates=6000)
    (tmp_path / 'config.yaml').write_text(json.dumps(config))
    manifest = dict(environment='scienceworld', model=config['model'], backbone='modernbert',
                    split_sha256=probe_scienceworld.digest(split), dataset_sha256='dataset-hash')
    (tmp_path / 'run.json').write_text(json.dumps(manifest))

    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save(dict(config={**config, 'max_history_tokens': history_budget},
                    backbone=manifest['backbone'], split_sha256=manifest['split_sha256'],
                    dataset_sha256=manifest['dataset_sha256']), checkpoint)
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['probe_scienceworld.py', '--run-dir', str(tmp_path),
                                    '--checkpoint', str(checkpoint), '--out', str(out), '--device', 'cpu'])

    class EncoderLoadReached(Exception):
        pass

    def stop_before_loading_encoder(*args, **kwargs):
        raise EncoderLoadReached

    monkeypatch.setattr(probe_scienceworld.AutoTokenizer, 'from_pretrained', stop_before_loading_encoder)
    if history_budget == config['max_history_tokens']:
        with pytest.raises(EncoderLoadReached):
            probe_scienceworld.main()
    else:
        with pytest.raises(ValueError, match='Checkpoint training configuration'):
            probe_scienceworld.main()
    assert not out.exists()


def test_rollout_controls_keep_episode_boundaries(monkeypatch):
    import numpy as np
    from types import SimpleNamespace

    # A command moves the state up by one. Observations in the second
    # episode have a different origin; no command connects the episodes.
    observed = np.array([[0.], [1.], [2.], [10.], [11.]], dtype=np.float32)
    edges = [(0, 1), (1, 2), (3, 4)]
    monkeypatch.setattr(probe_scienceworld, 'encode',
                        lambda texts, *args: np.ones((len(texts), 1), dtype=np.float32))
    seen = []
    def capture(probes, labels, starts, ends, features):
        np.testing.assert_equal(features['observed_endpoint'], observed[ends])
        np.testing.assert_equal(features['unchanged_start'], observed[starts])
        np.testing.assert_equal(features['forecast'], observed[ends])
        seen.append((starts.tolist(), ends.tolist()))
        return []
    monkeypatch.setattr(probe_scienceworld, 'score', capture)
    model = SimpleNamespace(encoders=SimpleNamespace(encode_action=None), predictor=torch.add)
    probe_scienceworld.score_rollout_curve(model, None, observed, {}, edges, [['advance']]*3,
                                           {}, 10, 4, torch.device('cpu'))
    assert seen == [([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]), ([0, 1, 3], [1, 2, 4]), ([0], [2])]


def test_prepooled_batch_matches_cached_token_optimizer_update():
    import copy
    from models.encoders import MaskedMeanPooling
    from losses.prediction_loss import MultiStepPredictionLoss
    from frozen_token_cache import FrozenTokenCache
    from train import train_epoch

    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoders = torch.nn.Module()
            self.encoders.backbone = torch.nn.Identity()
            self.encoders.obs_head = MaskedMeanPooling()
            self.encoders.action_head = ActionHead()
            self.predictor = torch.nn.Linear(4, 4)

        def rollout(self, start, actions):
            return self.predictor(start[:, None] + actions.cumsum(dim=1))

    class ActionHead(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 4)

        def forward(self, tokens, mask):
            return super().forward(MaskedMeanPooling()(tokens, mask))

    tokens = torch.randn(6, 3, 4)
    masks = torch.tensor([[True, True, False]] * 6)
    cache = FrozenTokenCache.__new__(FrozenTokenCache)
    cache.state_windows = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]])
    cache.action_windows = cache.state_windows[:, :3]
    cache.actions = (tokens, masks)
    cache.packed = False
    model = SmallModel()
    cached_model = copy.deepcopy(model)
    for current, pooled in [(model, False), (cached_model, True)]:
        cache.pool_observations = pooled
        cache.states = MaskedMeanPooling()(tokens, masks) if pooled else (tokens, masks)
        train_epoch(current, [cache.batch([0, 1])], torch.optim.SGD(current.parameters(), lr=.1),
                    None, MultiStepPredictionLoss(), None, 0., 1., torch.device('cpu'))
    for a, b in zip(model.parameters(), cached_model.parameters()):
        torch.testing.assert_close(a, b)
