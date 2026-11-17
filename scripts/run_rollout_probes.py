"""Fit frozen current-state readouts and score open-loop trajectories on held-out games."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.text_jepa import TextJEPA
from next_state_probe_common import TARGETS, readout_logits, target_matrix
from state_probe_common import digest, records, save
from state_probe_metrics import binary_metrics
from train_state_probes import extract, fit_and_score


def validation_steps(episodes, examples):
    """Index each validation frame and its outgoing action, including terminal starts at h=0."""
    index = {(r['trajectory_id'], r['timestep']): i for i, r in enumerate(examples)}
    starts, games, remaining, actions = [], [], [], {}
    next_frame = np.full(len(examples), -1, dtype=int)
    action_ids = np.full(len(examples), -1, dtype=int)
    for ep in episodes:
        tid = ep['trajectory_id']
        if examples[index[tid, 0]]['split'] != 'probe_eval':
            continue
        for t, step in enumerate(ep['steps']):
            i = index[tid, t]
            starts.append(i)
            games.append(ep['task_id'])
            remaining.append(len(ep['steps']) - 1 - t)
            if t + 1 < len(ep['steps']):
                next_frame[i] = index[tid, t + 1]
                action_ids[i] = actions.setdefault(step['action'], len(actions))
    return (np.asarray(starts), np.asarray(games), np.asarray(remaining),
            next_frame, action_ids, list(actions))


def score_horizon(rows, step, horizon, games, start, end, features, probes):
    for target, (probe, y) in probes.items():
        changed = np.any(y[start] != y[end], axis=1)
        vocabulary = probe['vocabulary'].tolist()
        for method, values in features.items():
            predicted = readout_logits(values, probe) >= 0
            for subset, keep in [('all', np.ones(len(start), bool)), ('changed', changed)]:
                scores = binary_metrics(y[end][keep], predicted[keep]) if keep.any() else {}
                rows.append(dict(update=step, horizon=horizon, target=target, method=method,
                                 subset=subset, starts=int(keep.sum()), games=len(set(games[keep])),
                                 vocabulary=vocabulary, **scores))


@torch.inference_mode()
def evaluate(run, episodes, examples, cache):
    manifest = json.loads((run / 'run.json').read_text())
    starts, games, remaining, next_frame, action_ids, actions = validation_steps(episodes, examples)
    model = TextJEPA(model_name=manifest['backbone'], **manifest['model']).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(manifest['backbone'], local_files_only=True)
    rows = []
    for name, candidate in manifest['candidates'].items():
        checkpoint = torch.load(candidate['checkpoint'], weights_only=False, map_location='cpu')
        for key, module in [('observation', model.encoders.obs_head), ('action', model.encoders.action_head),
                            ('predictor', model.predictor)]:
            module.load_state_dict(checkpoint['modules'][key])
        encoded_actions = []
        for offset in range(0, len(actions), 128):
            tokens = tokenizer(actions[offset:offset+128], padding=True, truncation=True,
                               max_length=32, return_tensors='pt').to('cuda')
            encoded_actions.append(model.encoders.encode_action(tokens.input_ids, tokens.attention_mask))
        embeddings = torch.cat(encoded_actions)
        pieces = []
        for shard in sorted(cache.glob('*.npz')):
            with np.load(shard) as values:
                pieces.append(values[name])
        z = np.concatenate(pieces)
        probes = {}
        for target in TARGETS:
            with np.load(run / 'probes' / f'{name}__{target}.npz') as saved:
                probe = dict(saved)
            probes[target] = probe, target_matrix(examples, target, probe['vocabulary'])
        origin = starts.copy()
        end = starts.copy()
        predicted = torch.from_numpy(z[origin]).cuda()
        active_games = games
        steps_left = remaining
        for horizon in range(11):
            features = {'rollout': predicted.cpu().numpy(), 'encoded': z[end], 'persistence': z[origin]}
            score_horizon(rows, candidate['encoder_updates'], horizon, active_games, origin,
                          end, features, probes)
            keep = steps_left > 0
            if horizon == 10 or not keep.any():
                break
            live = end[keep]
            predicted = model.predictor(predicted[keep], embeddings[action_ids[live]])
            origin, end = origin[keep], next_frame[live]
            active_games, steps_left = active_games[keep], steps_left[keep] - 1
    return rows


def publish(run, rows):
    save(run / 'rollout_metrics.json', rows)
    columns = ['update', 'horizon', 'target', 'method', 'subset', 'starts', 'games',
               'accuracy', 'exact_match_accuracy', 'macro_f1']
    with (run / 'rollout_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    metrics = [('holding_anything', 'accuracy', 'Holding accuracy'),
               ('current_receptacle_types', 'exact_match_accuracy', 'Location exact set'),
               ('current_receptacle_types', 'macro_f1', 'Location macro F1')]
    for subset in ['all', 'changed']:
        updates = sorted({r['update'] for r in rows})
        fig, axes = plt.subplots(len(updates), 3, figsize=(12, 10), sharex=True, sharey=True, squeeze=False)
        for i, update in enumerate(updates):
            for ax, (target, metric, title) in zip(axes[i], metrics):
                for method in ['rollout', 'encoded', 'persistence']:
                    points = [r for r in rows if (r['update'],r['subset'],r['target'],r['method']) ==
                              (update,subset,target,method) and r['starts']]
                    ax.plot([r['horizon'] for r in points], [100*r[metric] for r in points],
                            label=method, marker='.', lw=1.5)
                ax.set_ylim(0, 100)
                if i == 0:
                    ax.set_title(title)
                if i == len(updates)-1:
                    ax.set_xlabel('Environment steps ahead')
            axes[i, 0].set_ylabel(f'Update {update}\nScore (%)')
        axes[0, -1].legend()
        counts = [r for r in rows if r['update'] == updates[0] and r['subset'] == subset
                  and r['method'] == 'rollout']
        coverage = fig.add_axes([.16, .015, .82, .07])
        coverage.axis('off')
        headers = sorted({r['horizon'] for r in counts})
        targets = [TARGETS[0]] if subset == 'all' else TARGETS
        coverage_rows = []
        row_names = []
        for target in targets:
            points = sorted((r for r in counts if r['target'] == target), key=lambda r: r['horizon'])
            prefix = '' if subset == 'all' else ('Holding ' if target == TARGETS[0] else 'Location ')
            for field in ['starts', 'games']:
                row_names.append(prefix + field)
                coverage_rows.append([p[field] for p in points])
        coverage.table(cellText=coverage_rows, rowLabels=row_names, colLabels=headers,
                       cellLoc='center', loc='center')
        fig.subplots_adjust(bottom=.16, left=.09, right=.98, top=.96, hspace=.26, wspace=.12)
        fig.savefig(run / f'rollout_{subset}.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run / 'run.json').read_text())
    if digest(run / 'split.json') != manifest['split_sha256']:
        raise ValueError('Split differs from world-model training')
    if not (run / 'labels_summary.json').is_file():
        subprocess.run([sys.executable, str(Path(__file__).with_name('label_alfworld_states.py')),
                        '--run-dir', str(run), '--workers', str(args.workers)], check=True)
    labels = json.loads((run / 'labels_summary.json').read_text())
    if labels['dataset_sha256'] != manifest['dataset_sha256']:
        raise ValueError('Labels differ from world-model corpus')
    examples, cache = extract(run)
    fit_and_score(run, cache)
    rows = evaluate(run, records(run/'labelled_trajectories.jsonl'), examples, cache)
    publish(run, rows)


if __name__ == '__main__':
    main()
