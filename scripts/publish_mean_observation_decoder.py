"""Export the projection and held-out current-observation reconstruction measurements."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from observation_decoder import StateToken, atomic_torch, panel
from state_probe_common import digest, records, save


def publish(run, out):
    def load(name):
        return json.loads((run / name).read_text())

    complete = load('training_complete.json')
    assert complete['complete'] and complete['frozen_verified']
    final = complete['steps']
    manifest = load('run.json')
    assert manifest['representation'] == 'frozen_modernbert_masked_mean'
    history = records(run / 'steps.jsonl')
    assert [r['step'] for r in history] == list(range(1, final + 1))
    assert history[-1]['processed_encoded_states'] == final * 64
    assert digest(run / 'features.pt') == manifest['features_sha256']
    data = torch.load(run / 'features.pt', weights_only=True)
    current, = panel(data)
    heldout = {data['states'][i]['task_id'] for i in data['eval_indices']}
    assert heldout.isdisjoint(data['states'][i]['task_id'] for i in data['train_indices'])
    out.mkdir(parents=True, exist_ok=True)

    metrics, generations = [], {}
    for path in sorted(run.glob('eval_*_0_*.json')):
        row = json.loads(path.read_text())
        assert row['count'] == len(current) and row['scope'] == 'heldout_games'
        metrics.append({k:v for k,v in row.items() if k not in ['examples', 'generation_reuse_source']})
        if row['step'] == final:
            matches, f1s = [], []
            for (_, i), example in zip(current, row['examples'], strict=True):
                state = data['states'][i]
                assert state['obs'] == example['target']
                assert all(example[k] == v for k, v in state.items())
                a, b = Counter(example['generated'].split()), Counter(state['obs'].split())
                matches.append(example['generated'] == state['obs'])
                f1s.append(2 * sum((a & b).values()) / max(1, a.total() + b.total()))
            np.testing.assert_allclose([np.mean(matches), np.mean(f1s)], [row['exact_match'], row['word_f1']])
            generations[row['control']] = row['examples']
    assert set(generations) == {'correct', 'shuffled', 'constant'}
    expected = [r['generated'] for r in generations['correct']]
    assert [r['generated'] for r in generations['shuffled']] == expected[1:] + expected[:1]
    assert len({r['generated'] for r in generations['constant']}) == 1
    columns = ['step','scope','state_type','control','count','loss','exact_match',
               'word_f1','output_tokens','terminated','limit_hit']
    with (out/'validation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(metrics)
    with (out/'heldout_generations.jsonl').open('w') as stream:
        for i, item in enumerate(generations['correct']):
            state = {k:item[k] for k in ('trajectory_id', 'task_id', 'timestep', 'target')}
            state.update({k:rows[i]['generated'] for k, rows in generations.items()})
            stream.write(json.dumps(state) + '\n')
    curve = [r for r in metrics if r['control'] == 'correct']
    assert [r['step'] for r in curve] == list(range(0, final+1, 100))
    fig, ax = plt.subplots(figsize=(7, 4))
    loss = np.array([r['current_loss'] for r in history])
    ax.plot(np.arange(25, final+1), np.convolve(loss, np.ones(25)/25, 'valid'),
            label='Training (25-update average)')
    ax.plot([r['step'] for r in curve], [r['loss'] for r in curve], 'o-', label='Held-out panel')
    ax.set(xlabel='Projection updates', ylabel='Reconstruction cross-entropy (nats/token)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'convergence.png', dpi=160)
    plt.close(fig)

    ck = torch.load(run/'adapter.pt', map_location='cpu', weights_only=False)
    assert ck['step'] == final
    adapter = StateToken(data['mean'], data['std'])
    adapter.load_state_dict(ck['adapter'])
    torch.testing.assert_close(adapter.mean, data['mean'])
    torch.testing.assert_close(adapter.std, data['std'].clamp_min(1e-6))
    atomic_torch(run/'projection.pt', adapter.state_dict())
    training_text = {data['states'][i]['obs'] for i in data['train_indices']}
    groups = {'seen': [], 'unseen': []}
    for example in generations['correct']:
        groups['seen' if example['target'] in training_text else 'unseen'].append(example)
    with (out/'by_target_text.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['exact_text_in_training', 'count', 'exact_match', 'word_f1'])
        writer.writeheader()
        for name, examples in groups.items():
            if examples:
                writer.writerow(dict(exact_text_in_training=name, count=len(examples),
                                     exact_match=np.mean([e['exact_match'] for e in examples]),
                                     word_f1=np.mean([e['word_f1'] for e in examples])))
    save(out/'provenance.json', dict(**manifest, frozen_decoder_verified=True,
         qwen_revision=Path(manifest['qwen_path']).name, steps=final,
         trainable_parameters=sum(p.numel() for p in adapter.parameters()),
         validation_games=len(heldout), panel_games=len({data['states'][i]['task_id'] for _,i in current}),
         projection_sha256=digest(run/'projection.pt'), final_resume_checkpoint_sha256=digest(run/'adapter.pt')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    publish(args.run, args.out)
