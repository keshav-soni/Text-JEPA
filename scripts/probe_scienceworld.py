"""Read room and inventory from observed and forecast ScienceWorld states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from state_probe_common import digest, records, save
from state_probe_metrics import binary_metrics
from train_state_probes import fit_linear


def inventory_items(state):
    return [line.strip() for line in state['inventory'].splitlines()[1:]]


def load_split(split, manifest, split_ids, tokenizer, budget, horizon):
    path = ROOT / 'data/scienceworld' / f'{split}.jsonl'
    label_path = path.with_name(f'{split}_labels.jsonl')
    if digest(path) != manifest['split_dataset_sha256'][split]:
        raise ValueError(f'{split} trajectories differ from the training run')
    episodes = records(path)
    labels = {row['trajectory_id']: row['states'] for row in records(label_path)}
    ids = [ep['task_id'] for ep in episodes]
    if sorted(ids) != split_ids[f'{split}_game_ids'] or set(ids) != labels.keys():
        raise ValueError(f'{split} IDs do not match the run split and labels')

    histories, rooms, holding, windows, actions = [], [], [], [], []
    for ep in episodes:
        steps = ep['steps']
        states = labels[ep['trajectory_id']]
        if (ep['split'] != split or ep['official_split'] != split
                or len(steps) != len(states) or steps[-1]['action'] is not None
                or any(not step['action'] for step in steps[:-1])):
            raise ValueError(f"Invalid trajectory or labels for {ep['trajectory_id']}")
        if inventory_items(states[0]) != ['an orange']:
            raise ValueError(f"Unexpected starting inventory for {ep['trajectory_id']}")
        offset = len(histories)
        for t, (step, state) in enumerate(zip(steps, states)):
            history = steps[:t] + [{'obs': step['obs'], 'action': None}]
            histories.append(build_history_string(ep['task_desc'], history, budget, tokenizer))
            rooms.append(state['room'])
            items = inventory_items(state)
            holding.append(bool(items) and items != ['an orange'])
        if split != 'train':
            for t in range(len(steps) - horizon):
                windows.append((offset + t, offset + t + horizon))
                actions.append([step['action'] for step in steps[t:t + horizon]])
    return histories, {'room': np.array(rooms), 'holding_other_item': np.array(holding)}, windows, actions


@torch.inference_mode()
def encode(texts, tokenizer, encoder, limit, batch_size, device):
    tokens = tokenizer(texts, truncation=True, max_length=limit)['input_ids']
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    features = []
    for start in range(0, len(order), batch_size):
        batch = tokenizer.pad({'input_ids': [tokens[i] for i in order[start:start + batch_size]]},
                              return_tensors='pt').to(device)
        features.append(encoder(batch.input_ids, batch.attention_mask).cpu())
    values = torch.cat(features)[np.argsort(order)].numpy()
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite encoder features')
    return values


@torch.inference_mode()
def forecast(model, start_features, actions, tokenizer, batch_size, device, *, all_steps=False):
    commands = list(dict.fromkeys(command for window in actions for command in window))
    command_index = {command: i for i, command in enumerate(commands)}
    features = encode(commands, tokenizer, model.encoders.encode_action, 32, batch_size, device)
    indices = np.array([[command_index[command] for command in window] for window in actions])
    predictions = []
    for start in range(0, len(actions), batch_size):
        stop = start + batch_size
        initial = torch.from_numpy(start_features[start:stop]).to(device)
        sequence = torch.from_numpy(features[indices[start:stop]]).to(device)
        rollout = model.rollout(initial, sequence)
        predictions.append((rollout if all_steps else rollout[:, -1]).cpu().numpy())
    values = np.concatenate(predictions)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite rollout features')
    return values


def fit_probes(features, labels, out):
    mean = features.mean(axis=0, dtype=np.float64)
    std = features.std(axis=0, dtype=np.float64).clip(min=1e-8)
    normalized = (features - mean) / std
    probes = {}
    for target, values in labels.items():
        vocabulary = np.unique(values)
        binary = target == 'holding_other_item'
        if len(vocabulary) < 2:
            raise ValueError(f'Need at least two training labels for {target}')
        classes = vocabulary[1:] if binary else vocabulary
        weights, bias, _, _ = fit_linear(normalized, values[:, None] == classes, len(classes))
        probe = dict(vocabulary=vocabulary, feature_mean=mean, feature_std=std,
                     weight=weights, bias=bias)
        np.savez(out / f'{target}_probe.npz', **probe)
        probes[target] = probe
    return probes


def score(probes, labels, starts, ends, features):
    rows = []
    for target, probe in probes.items():
        expected = labels[target][ends]
        changed = labels[target][starts] != expected
        binary = target == 'holding_other_item'
        for method, values in features.items():
            normalized = (values - probe['feature_mean']) / probe['feature_std']
            logits = np.einsum('ij,kj->ik', normalized, probe['weight']) + probe['bias']
            if not np.isfinite(logits).all():
                raise ValueError(f'Nonfinite {target} scores for {method}')
            predicted = logits[:, 0] >= 0 if binary else probe['vocabulary'][logits.argmax(axis=1)]
            for subset, keep in [('all', np.ones(len(ends), dtype=bool)), ('changed', changed)]:
                y, pred = expected[keep], predicted[keep]
                accuracy = float((y == pred).mean()) if len(y) else None
                row = dict(target=target, method=method, subset=subset, windows=len(y), accuracy=accuracy)
                if binary and len(y):
                    row.update(positive_windows=int(y.sum()), **{
                        key: value for key, value in binary_metrics(y, pred).items()
                        if key in ('balanced_accuracy', 'macro_f1')
                    })
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    torch.set_num_threads(4)
    device = torch.device(args.device)

    manifest = json.loads((args.run_dir / 'run.json').read_text())
    config = json.loads((args.run_dir / 'config.yaml').read_text())
    split_path = args.run_dir / 'split.json'
    # Local training checkpoints include NumPy RNG state for resuming training.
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
    features, labels = {}, {}
    for split in ('train', args.split):
        histories, labels[split], windows, actions = load_split(
            split, manifest, split_ids, tokenizer, budget, horizon
        )
        print(f'Encoding {len(histories)} {split} states', flush=True)
        features[split] = encode(histories, tokenizer, model.encoders.encode_observation,
                                 context, args.batch_size, device)
    probes = fit_probes(features['train'], labels['train'], args.out)
    starts, ends = np.array(windows).T
    observed = features[args.split]
    predictions = forecast(model, observed[starts], actions, tokenizer, args.batch_size, device)
    rows = score(probes, labels[args.split], starts, ends,
                 {'unchanged_start': observed[starts], 'observed_endpoint': observed[ends],
                  'forecast': predictions})
    save(args.out / 'metrics.json', dict(checkpoint_sha256=digest(args.checkpoint),
         updates=checkpoint['completed_updates'], smoke=manifest['smoke'], split=args.split,
         horizon=horizon, training_states=len(features['train']), evaluation_states=len(observed),
         training_split_sha256=manifest['split_sha256'], metrics=rows))
    print(f'Saved probe metrics to {args.out / "metrics.json"}')


if __name__ == '__main__':
    main()
