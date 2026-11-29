"""Linear probes for ScienceWorld Conduct / Thermal / Find families."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from probe_scienceworld import encode, forecast, inventory_items
from scienceworld_families import FAMILY_TARGETS, family_label, family_of
from state_probe_common import digest, records, save
from state_probe_metrics import binary_metrics
from train_state_probes import fit_linear


def load_family_split(split, manifest, split_ids, tokenizer, budget, horizon):
    path = ROOT / 'data/scienceworld' / f'{split}.jsonl'
    label_path = path.with_name(f'{split}_labels.jsonl')
    if digest(path) != manifest['split_dataset_sha256'][split]:
        raise ValueError(f'{split} trajectories differ from the training run')
    episodes = records(path)
    labels = {row['trajectory_id']: row['states'] for row in records(label_path)}
    ids = [ep['task_id'] for ep in episodes]
    if sorted(ids) != split_ids[f'{split}_game_ids'] or set(ids) != labels.keys():
        raise ValueError(f'{split} IDs do not match the run split and labels')

    by_family = {
        family: dict(histories=[], values=[], windows=[], actions=[], episodes=0)
        for family in FAMILY_TARGETS
    }
    for ep in episodes:
        family = family_of(ep['task_id'])
        if family is None:
            continue
        steps = ep['steps']
        states = labels[ep['trajectory_id']]
        if (ep['split'] != split or ep['official_split'] != split
                or len(steps) != len(states) or steps[-1]['action'] is not None
                or any(not step['action'] for step in steps[:-1])):
            raise ValueError(f"Invalid trajectory or labels for {ep['trajectory_id']}")
        if inventory_items(states[0]) != ['an orange']:
            raise ValueError(f"Unexpected starting inventory for {ep['trajectory_id']}")
        bucket = by_family[family]
        offset = len(bucket['histories'])
        bucket['episodes'] += 1
        for t, (step, state) in enumerate(zip(steps, states)):
            history = steps[:t] + [{'obs': step['obs'], 'action': None}]
            bucket['histories'].append(build_history_string(ep['task_desc'], history, budget, tokenizer))
            bucket['values'].append(family_label(family, step['obs'], state['inventory']))
        if split != 'train':
            for t in range(len(steps) - horizon):
                bucket['windows'].append((offset + t, offset + t + horizon))
                bucket['actions'].append([step['action'] for step in steps[t:t + horizon]])
    for family, bucket in by_family.items():
        if not bucket['histories']:
            raise ValueError(f'No {family} episodes in {split}')
        bucket['values'] = np.asarray(bucket['values'], dtype=bool)
        if bucket['values'].sum() == 0 or (~bucket['values']).sum() == 0:
            raise ValueError(f'{split}/{family} labels are not binary')
    return by_family


def fit_probe(features, values, path):
    mean = features.mean(axis=0, dtype=np.float64)
    std = features.std(axis=0, dtype=np.float64).clip(min=1e-8)
    normalized = (features - mean) / std
    classes = np.array([True])
    weights, bias, _, _ = fit_linear(normalized, values[:, None] == classes, 1)
    probe = dict(vocabulary=np.array([False, True]), feature_mean=mean, feature_std=std,
                 weight=weights, bias=bias)
    np.savez(path, **probe)
    return probe


def score_family(probe, values, starts, ends, features):
    expected = values[ends]
    changed = values[starts] != expected
    rows = []
    for method, matrix in features.items():
        normalized = (matrix - probe['feature_mean']) / probe['feature_std']
        logits = np.einsum('ij,kj->ik', normalized, probe['weight']) + probe['bias']
        if not np.isfinite(logits).all():
            raise ValueError(f'Nonfinite scores for {method}')
        predicted = logits[:, 0] >= 0
        for subset, keep in [('all', np.ones(len(ends), dtype=bool)), ('changed', changed)]:
            y, pred = expected[keep], predicted[keep]
            accuracy = float((y == pred).mean()) if len(y) else None
            row = dict(method=method, subset=subset, windows=len(y), accuracy=accuracy,
                       positive_windows=int(y.sum()) if len(y) else 0)
            if len(y):
                row.update({key: value for key, value in binary_metrics(y, pred).items()
                            if key in ('balanced_accuracy', 'macro_f1')})
            rows.append(row)
    return rows


def macro_average(family_rows):
    """Equal-weight average of the three family scores for each method/subset/metric."""
    grouped = defaultdict(list)
    for family, rows in family_rows.items():
        for row in rows:
            key = (row['method'], row['subset'])
            grouped[key].append(row)
    out = []
    for (method, subset), rows in sorted(grouped.items()):
        if len(rows) != len(FAMILY_TARGETS):
            raise ValueError(f'Missing family rows for {method}/{subset}')
        item = dict(method=method, subset=subset, families=len(rows))
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            values = [row[metric] for row in rows if row.get(metric) is not None]
            item[metric] = float(np.mean(values)) if values else None
        out.append(item)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    torch.set_num_threads(4)
    device = torch.device(args.device)

    manifest = json.loads((args.run_dir / 'run.json').read_text())
    config = json.loads((args.run_dir / 'config.yaml').read_text())
    split_path = args.run_dir / 'split.json'
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['config'] != config:
        raise ValueError('Checkpoint training configuration does not match the ScienceWorld run')
    if (manifest['environment'] != 'scienceworld' or digest(split_path) != manifest['split_sha256']
            or checkpoint['split_sha256'] != manifest['split_sha256']
            or checkpoint['dataset_sha256'] != manifest['dataset_sha256']
            or config['model'] != manifest['model'] or checkpoint['backbone'] != manifest['backbone']):
        raise ValueError('Checkpoint does not match the ScienceWorld run')
    split_ids = json.loads(split_path.read_text())
    if set(split_ids['train_game_ids']) & set(split_ids[f'{args.split}_game_ids']):
        raise ValueError('Probe train and evaluation splits overlap')
    tokenizer = AutoTokenizer.from_pretrained(manifest['backbone'], local_files_only=True)
    model = TextJEPA(model_name=manifest['backbone'], **config['model']).to(device).eval()
    model.encoders.obs_head.load_state_dict(checkpoint['modules']['observation'])
    model.encoders.action_head.load_state_dict(checkpoint['modules']['action'])
    model.predictor.load_state_dict(checkpoint['modules']['predictor'])
    budget, horizon = config['max_history_tokens'], config['horizon_k']
    context = budget + tokenizer.num_special_tokens_to_add(pair=False)

    args.out.mkdir(parents=True, exist_ok=False)
    train = load_family_split('train', manifest, split_ids, tokenizer, budget, horizon)
    eval_split = load_family_split(args.split, manifest, split_ids, tokenizer, budget, horizon)

    family_metrics = {}
    episode_counts = {}
    for family, target in FAMILY_TARGETS.items():
        print(f'Encoding train/{family}: {len(train[family]["histories"])} states '
              f'({train[family]["episodes"]} episodes)', flush=True)
        train_features = encode(train[family]['histories'], tokenizer,
                                model.encoders.encode_observation, context, args.batch_size, device)
        probe = fit_probe(train_features, train[family]['values'], args.out / f'{target}_probe.npz')

        print(f'Encoding {args.split}/{family}: {len(eval_split[family]["histories"])} states '
              f'({eval_split[family]["episodes"]} episodes)', flush=True)
        observed = encode(eval_split[family]['histories'], tokenizer,
                          model.encoders.encode_observation, context, args.batch_size, device)
        starts, ends = np.array(eval_split[family]['windows']).T
        predictions = forecast(model, observed[starts], eval_split[family]['actions'],
                               tokenizer, args.batch_size, device)
        rows = score_family(probe, eval_split[family]['values'], starts, ends,
                            {'unchanged_start': observed[starts],
                             'observed_endpoint': observed[ends],
                             'forecast': predictions})
        for row in rows:
            row['family'] = family
            row['target'] = target
        family_metrics[family] = rows
        episode_counts[family] = dict(train=train[family]['episodes'],
                                      eval=eval_split[family]['episodes'],
                                      train_states=len(train[family]['histories']),
                                      eval_states=len(eval_split[family]['histories']),
                                      train_positive_rate=float(train[family]['values'].mean()),
                                      eval_positive_rate=float(eval_split[family]['values'].mean()))
        print(f'{family} forecast/all accuracy='
              f'{next(r["accuracy"] for r in rows if r["method"]=="forecast" and r["subset"]=="all"):.4f}',
              flush=True)

    flat = [row for rows in family_metrics.values() for row in rows]
    macros = macro_average(family_metrics)
    save(args.out / 'metrics.json', dict(
        checkpoint_sha256=digest(args.checkpoint),
        updates=checkpoint['completed_updates'],
        smoke=manifest['smoke'],
        split=args.split,
        horizon=horizon,
        training_split_sha256=manifest['split_sha256'],
        families=list(FAMILY_TARGETS),
        episode_counts=episode_counts,
        metrics=flat,
        macro_average=macros,
    ))
    print('Macro-average forecast/all:',
          next(m for m in macros if m['method'] == 'forecast' and m['subset'] == 'all'), flush=True)
    print(f'Saved family probe metrics to {args.out / "metrics.json"}')


if __name__ == '__main__':
    main()
