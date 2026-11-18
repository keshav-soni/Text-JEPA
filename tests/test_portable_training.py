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
    games = [f'training/game{i}' for i in range(10)]
    save(manifest, dict(games=[dict(game_id=game) for game in games]))
    dataset = root / 'data/trajectories/alfworld_train.jsonl'
    dataset.parent.mkdir()
    episodes = [dict(split='train', official_split='train', task_id=g, trajectory_id=g,
                     task_type='test', source={'manifest_sha256': {'train': digest(manifest)}})
                for g in games]
    dataset.write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    for name in ['train.py', 'evaluate.py', 'requirements-training.lock.txt', 'requirements-results.txt']:
        (root / name).write_text('original source\n')
    save(root / 'data/training_inputs.json', dict(files=[]))
    config = root / 'config.json'
    config.write_bytes((Path(__file__).resolve().parents[1] / 'configs/rollout_probes.json').read_bytes())
    return root, dataset, config


@pytest.mark.parametrize('change', ['official_split', 'game', 'manifest'])
def test_dataset_admission_rejects_leakage_and_different_provenance(portable_root, change):
    root, dataset, _ = portable_root
    episode = json.loads(dataset.read_text().splitlines()[0])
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
    assert (manifest['batch_size'], manifest['updates'], manifest['warmup_updates']) == (64, 6000, 600)
    assert manifest['dataset'] == str(dataset.resolve())
    assert manifest['backbone'] == str((root / 'backbone').resolve())
    assert manifest['held_out'] and not manifest['sigreg_batch_scaling']
    split = json.loads((run / 'split.json').read_text())
    assert split['counts'] == {'probe_train': 9, 'probe_eval': 1}
    assert set(split['eval_game_ids']).isdisjoint(json.loads((run / 'training_ids.json').read_text()))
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


@pytest.mark.parametrize('variant, expected_steps', [
    ({}, [0, 2000, 4000, 6000]),
    ({'batch_128_3k': True}, [0, 1000, 2000, 3000]),
    ({'matched_batch_64': True}, [0, 2000, 4000, 6000]),
    ({'matched_batch_32': True}, [0, 4000, 8000, 12000]),
    ({'batch_128_6k': True}, [0, 2000, 3000, 6000]),
    ({'batch_64_12k': True}, [0, 4000, 6000, 12000]),
])
def test_probe_preparation_preserves_labels_split_and_new_checkpoint_identity(portable_root, variant, expected_steps):
    import torch
    root, dataset, _ = portable_root
    train = root / 'runs/world'
    prepare_world_model(train, root / 'config.json', dataset, root / 'backbone', root,
                        **variant)
    checkpoints = train / 'checkpoints'
    checkpoints.mkdir()
    for step in expected_steps:
        torch.save(dict(completed_updates=step, split_sha256=digest(train/'split.json'),
                        dataset_sha256=digest(dataset)), checkpoints / f'step_{step:06d}.pt')
    run = root / 'runs/probes'
    prepare_probes(run, train, root / 'alfworld', root)
    manifest = json.loads((run / 'run.json').read_text())
    assert manifest['split_sha256'] == digest(run / 'split.json') == digest(train / 'split.json')
    assert [c['encoder_updates'] for c in manifest['candidates'].values()] == expected_steps
