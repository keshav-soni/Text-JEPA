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
