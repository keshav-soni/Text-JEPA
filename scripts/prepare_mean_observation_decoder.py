"""Prepare current-observation reconstruction from the existing frozen ModernBERT mean features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from observation_decoder import atomic_torch
from state_probe_common import digest, records, save


def prepare(features_run, corpus, split_path, qwen, run):
    manifest = json.loads((features_run / 'run.json').read_text())
    cache = features_run / 'features'
    summary = json.loads((cache / 'summary.json').read_text())
    assert manifest['workflow'] == 'direct_frozen_current_state'
    assert digest(corpus) == manifest['dataset_sha256']
    assert digest(split_path) == manifest['split_sha256']
    assert digest(cache / 'examples.jsonl') == manifest['examples_sha256'] == summary['examples_sha256']
    split = json.loads(split_path.read_text())
    assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    assert json.loads((qwen / 'config.json').read_text())['model_type'] == 'qwen3'

    examples = records(cache / 'examples.jsonl')
    observations = [(ep, t, step['obs']) for ep in records(corpus) for t, step in enumerate(ep['steps'])]
    states, fit, heldout = [], [], []
    games = {name: set(split[key]) for name, key in [('probe_train', 'train_game_ids'), ('probe_eval', 'eval_game_ids')]}
    for i, ((ep, t, obs), frame) in enumerate(zip(observations, examples, strict=True)):
        assert (ep['trajectory_id'], ep['task_id'], t) == (frame['trajectory_id'], frame['task_id'], frame['timestep'])
        partition = split['assignment'][ep['trajectory_id']]
        assert partition == frame['split'] and ep['task_id'] in games[partition]
        states.append(dict(trajectory_id=ep['trajectory_id'], task_id=ep['task_id'], timestep=t, obs=obs))
        (fit if partition == 'probe_train' else heldout).append(i)

    parts = []
    for filename, expected in sorted(summary['shards'].items()):
        assert digest(cache / filename) == expected
        with np.load(cache / filename) as shard:
            parts.append(torch.from_numpy(shard['masked_mean']))
    z = torch.cat(parts)
    assert z.shape == (len(states), 768) and z.isfinite().all()
    std, mean = torch.std_mean(z[fit], dim=0, unbiased=False)
    run.mkdir(parents=True, exist_ok=False)
    atomic_torch(run / 'features.pt', dict(z=z, states=states, mean=mean, std=std,
                                          train_indices=fit, eval_indices=heldout))
    scripts_dir = Path(__file__).resolve().parent
    source_hashes = {'scripts/' + name: digest(scripts_dir / name) for name in
                     ['observation_decoder.py', 'prepare_mean_observation_decoder.py', 'state_probe_common.py']}
    save(run / 'run.json', dict(source_sha256=source_hashes, representation='frozen_modernbert_masked_mean', current_only=True,
         qwen_path=str(qwen.resolve()), backbone=manifest['backbone'], encoder_weights_sha256=manifest['weight_sha256'],
         dataset_sha256=manifest['dataset_sha256'], split_sha256=manifest['split_sha256'],
         example_identities_sha256=manifest['examples_sha256'], features_sha256=digest(run / 'features.pt'),
         feature_source=str(features_run.resolve()), source_summary_sha256=digest(cache / 'summary.json'),
         train_frames=len(fit), val_frames=len(heldout), panel_size=256, seed=42))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['features-run', 'corpus', 'split', 'qwen', 'run']:
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.features_run, args.corpus, args.split, args.qwen, args.run)
