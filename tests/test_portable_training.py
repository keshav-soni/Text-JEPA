"""Portable run preparation must preserve dataset admission and experiment identity."""
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_portable_training import check_dataset, digest, prepare_probes, prepare_world_model, save


@pytest.fixture
def portable_root(tmp_path):
    root = tmp_path / 'server with spaces' / 'Text-JEPA'
    (root / 'data/manifests/alfworld').mkdir(parents=True)
    manifest = root / 'data/manifests/alfworld/train.json'
    save(manifest, dict(games=[dict(game_id='training/game')]))
    dataset = root / 'episodes.jsonl'
    episode = dict(split='train', official_split='train', task_id='training/game',
                   source={'manifest_sha256': {'train': digest(manifest)}})
    dataset.write_text(json.dumps(episode) + '\n')
    for name in ['train.py', 'evaluate.py', 'requirements-training.lock.txt', 'requirements-results.txt']:
        (root / name).write_text('original source\n')
    save(root / 'data/training_inputs.json', dict(files=[]))
    config = root / 'config.json'
    save(config, dict(seed=42, horizon_k=3, max_history_tokens=510,
        sigreg_batch_scaling=False, sigreg_scope='initial_and_future_horizon_mean',
        full_training_corpus=True, batch_size=64, sigreg_weight=50,
        updates=3000, warmup_updates=300, learning_rate=.001,
        model=dict(latent_dim=64, action_dim=64, hidden_dim=512)))
    return root, dataset, config


@pytest.mark.parametrize('change', ['official_split', 'game', 'manifest'])
def test_dataset_admission_rejects_leakage_and_different_provenance(portable_root, change):
    root, dataset, _ = portable_root
    episode = json.loads(dataset.read_text())
    if change == 'official_split':
        episode['official_split'] = 'valid_seen'
    elif change == 'game':
        episode['task_id'] = 'validation/game'
    else:
        episode['source']['manifest_sha256']['train'] = 'different source'
    dataset.write_text(json.dumps(episode) + '\n')
    with pytest.raises(ValueError, match='nontraining episode or different manifest'):
        check_dataset(dataset, root)


def test_preparation_uses_new_server_paths_and_freezes_source(portable_root):
    root, dataset, config = portable_root
    run = root / 'runs/new_experiment'
    command = prepare_world_model(run, config, dataset, root / 'backbone', root)
    manifest = json.loads((run / 'run.json').read_text())
    assert manifest['dataset'] == str(dataset.resolve())
    assert manifest['backbone'] == str((root / 'backbone').resolve())
    assert not manifest['held_out'] and not manifest['sigreg_batch_scaling']
    assert json.loads((run / 'training_ids.json').read_text()) == ['training/game']
    assert command[2] == str(run / 'source/scripts/train_updates.py')
    (root / 'train.py').write_text('changed after preparation\n')
    assert (run / 'source/train.py').read_text() == 'original source\n'
    with pytest.raises(FileExistsError):
        prepare_world_model(run, config, dataset, root / 'backbone', root)


def test_preparation_rejects_scaled_sigreg_before_creating_run(portable_root):
    root, dataset, config = portable_root
    values = json.loads(config.read_text())
    values['sigreg_batch_scaling'] = True
    save(config, values)
    run = root / 'runs/invalid_experiment'
    with pytest.raises(ValueError, match='unscaled SIGReg'):
        prepare_world_model(run, config, dataset, root / 'backbone', root)
    assert not run.exists()


def test_probe_preparation_preserves_labels_split_and_new_checkpoint_identity(portable_root):
    import torch
    root, dataset, _ = portable_root
    trajectories = root / 'data/trajectories'
    trajectories.mkdir()
    for name in ['alfworld_agentg2_train.jsonl', 'alfworld_train.jsonl']:
        (trajectories / name).write_bytes(dataset.read_bytes())
    source = root / 'data/probes/holding_receptacle'
    source.mkdir(parents=True)
    labels = b'{"trajectory_id":"a","steps":[{"state_labels":{"holding_anything":false}}]}\n'
    (source / 'labelled_trajectories.jsonl.gz').write_bytes(gzip.compress(labels))
    (source / 'examples.jsonl.gz').write_bytes(gzip.compress(b'{"trajectory_id":"a"}\n'))
    save(source / 'split.json', dict(assignment={'a': 'probe_train'}))
    import hashlib
    save(source / 'labels_summary.json', dict(dataset_sha256=digest(dataset),
        labelled_sha256=hashlib.sha256(labels).hexdigest(), split_sha256=digest(source / 'split.json')))
    checkpoint = root / 'newly_trained.pt'
    model = dict(latent_dim=768, action_dim=64, hidden_dim=1024, use_layer_norm=True)
    torch.save(dict(modules={'observation': {}}, config={'model': model},
                    dataset_sha256=digest(dataset), completed_updates=3000), checkpoint)
    run = root / 'runs/new_probes'
    prepare_probes(run, checkpoint, root / 'backbone', root)
    manifest = json.loads((run / 'run.json').read_text())
    assert manifest['model'] == model
    assert manifest['candidates']['world_model']['encoder_updates'] == 3000
    assert manifest['candidates']['world_model']['checkpoint_sha256'] == digest(checkpoint)
    assert (run / 'labelled_trajectories.jsonl').read_bytes() == labels
    assert (run / 'split.json').read_bytes() == (source / 'split.json').read_bytes()
    assert not any(path.suffix == '.pt' for path in run.rglob('*'))
