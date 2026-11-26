"""Compare held-out rollout probes across world-model training recipes."""
import argparse
import csv
import json
import hashlib
import random
from pathlib import Path
import shutil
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


METRICS = [(TARGETS[0], 'accuracy', 'Holding accuracy'),
           (TARGETS[1], 'exact_match_accuracy', 'Location exact set'),
           (TARGETS[1], 'macro_f1', 'Location macro F1')]


def load(path):
    return json.loads(path.read_text())


def score_index(run):
    rows = load(run/'rollout_metrics.json')
    return {(r['update'], r['horizon'], r['subset'], r['method'], r['target']): r for r in rows}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_rows(reference, candidate, batch_comparison=False, batch_size=64, duration=False, encoders=False, fixed_mean=False):
    factor = 128 // batch_size if batch_comparison else 1
    names = ('batch_128', f'batch_{batch_size}') if batch_comparison else ('pooled', 'horizon_mean')
    if encoders:
        names = ('roberta', 'modernbert')
    if fixed_mean:
        names = ('learned_state', 'fixed_mean')
    if duration:
        short = max(k[0] for k in reference)
        long = max(k[0] for k in candidate)
        names = (f'schedule_{short//1000}k', f'schedule_{long//1000}k')
        assert {k[0] for k in reference} == {0, short//3, 2*short//3, short}
        assert {k[0] for k in candidate} == {0, 2*short//3, short, long}
    assert len(reference) == len(candidate) == 528
    rows = []
    for key, b in sorted(candidate.items()):
        candidate_step, horizon, subset, method, target = key
        step = min(candidate_step, short) if duration else candidate_step // factor
        a = reference[(step, horizon, subset, method, target)]
        for field in ['starts', 'games', 'vocabulary', 'per_label_positive_support']:
            assert a.get(field) == b.get(field)
        if step == 0 and not (encoders or fixed_mean):
            assert a == b
        if duration:
            checkpoint = {names[0]+'_update': step, names[1]+'_update': candidate_step}
        elif batch_comparison:
            checkpoint = dict(windows=step * 128, batch_128_update=step, **{f'batch_{batch_size}_update': candidate_step})
        else:
            checkpoint = dict(update=step)
        for probe, metric, title in METRICS:
            if target != probe:
                continue
            x, y = a.get(metric), b.get(metric)
            rows.append(dict(**checkpoint, horizon=horizon, subset=subset, method=method,
                             metric=title, starts=a['starts'], games=a['games'],
                             **{names[0]: x, names[1]: y},
                             delta_pp=None if x is None else 100*(y-x)))
    return rows


def verify_batch_order(train, logs, batch_size=64):
    """Reconstruct each reference group and verify both runs' recorded batch hashes."""
    a, b = logs
    selection = load(train[0]/'selection.json')
    population = selection['dataset_windows']
    assert digest(train[0]/'dataset_cache.pt') == digest(train[1]/'dataset_cache.pt')
    factor = 128 // batch_size
    assert len(a) == load(train[0]/'config.yaml')['updates'] and len(b) == factor * len(a)
    groups_per_epoch = population // 128
    for step, ref in enumerate(a):
        epoch, offset = divmod(step, groups_per_epoch)
        if offset == 0:
            order = list(range(population))
            random.Random(42 + epoch).shuffle(order)
        group = order[offset*128:(offset+1)*128]
        base = step * factor
        assert ref['step'] == step
        assert ref['applied_learning_rate'] == b[base]['applied_learning_rate']
        assert ref['batch_indices_sha256'] == hashlib.sha256(json.dumps(group).encode()).hexdigest()
        for part in range(factor):
            row = b[base + part]
            assert row['step'] == base + part
            indices = group[part * batch_size:(part + 1) * batch_size]
            assert row['batch_indices_sha256'] == hashlib.sha256(json.dumps(indices).encode()).hexdigest()


@torch.inference_mode()
def final_game_counts(run, examples, episodes, eligible_starts=None):
    """Independently rebuild every eligible open-loop forecast from its start and actions."""
    manifest = load(run/'run.json')
    name = max(manifest['candidates'], key=lambda k: manifest['candidates'][k]['encoder_updates'])
    cp = torch.load(manifest['candidates'][name]['checkpoint'], map_location='cpu', weights_only=False)
    model = TextJEPA(model_name=manifest['backbone'], **manifest['model']).cuda().eval()
    model.predictor.load_state_dict(cp['modules']['predictor'])
    model.encoders.action_head.load_state_dict(cp['modules']['action'])
    index = {(e['trajectory_id'], e['timestep']): i for i,e in enumerate(examples)}
    games = set(load(run/'split.json')['eval_game_ids'])
    traces = [e for e in episodes if e['task_id'] in games]
    commands = sorted({s['action'] for e in traces for s in e['steps'][:-1]})
    action_ids = {cmd:i for i,cmd in enumerate(commands)}
    tokenizer = AutoTokenizer.from_pretrained(manifest['backbone'], local_files_only=True)
    actions = []
    for i in range(0,len(commands),128):
        tokens = tokenizer(commands[i:i+128], padding=True, truncation=True, max_length=32,
                           return_tensors='pt').to('cuda')
        actions.append(model.encoders.encode_action(tokens.input_ids, tokens.attention_mask))
    actions = torch.cat(actions)
    pieces = []
    for shard in sorted((run/'features').glob('*.npz')):
        with np.load(shard) as f:
            pieces.append(f[name])
    states = torch.from_numpy(np.concatenate(pieces)).cuda()
    probes, labels = [], []
    for target in TARGETS:
        with np.load(run/'probes'/f'{name}__{target}.npz') as f:
            probes.append(dict(f))
        labels.append(target_matrix(examples, target, probes[-1]['vocabulary']).astype(bool))
    counts = []
    for h in range(11):
        starts, ends, owners, sequences = [], [], [], []
        for e in traces:
            tid = e['trajectory_id']
            for t in range(len(e['steps'])-h):
                if eligible_starts is not None and index[tid,t] not in eligible_starts:
                    continue
                starts.append(index[tid,t])
                ends.append(index[tid,t+h])
                owners.append(e['task_id'])
                if h:
                    sequences.append([action_ids[s['action']] for s in e['steps'][t:t+h]])
        if not starts:
            break
        z = states[starts]
        if h:
            z = model.rollout(z, actions[torch.tensor(sequences, device='cuda')])[:, -1]
        z = z.cpu().numpy()
        holding, location = [readout_logits(z,p) >= 0 for p in probes]
        actual = labels[1][ends]
        # Sufficient statistics for exact-match accuracy and fixed-vocabulary macro F1.
        values = np.column_stack((np.ones(len(z)), (holding == labels[0][ends]).all(axis=1),
                                   (location == actual).all(axis=1), location & actual,
                                   location.astype(int) + actual.astype(int)))
        ids, inverse = np.unique(owners, return_inverse=True)
        by_game = np.zeros((len(ids), values.shape[1]))
        np.add.at(by_game, inverse, values)
        counts.append((ids, by_game))
    return counts


def scores(totals):
    n, hold, location = totals[:, :3].T
    tp, denom = np.split(totals[:, 3:], 2, axis=1)
    f1 = np.divide(2*tp, denom, out=np.zeros_like(tp), where=denom>0)
    return np.column_stack((hold/n, location/n, f1.mean(axis=1)))


def bootstrap(counts, indices):
    rng = np.random.default_rng(42)
    rows = []
    endpoints = [max(key[0] for key in idx) for idx in indices]
    for h, ((games, a), (other_games, b)) in enumerate(zip(*counts)):
        np.testing.assert_array_equal(games, other_games)
        n = len(games)
        weights = rng.multinomial(n, np.full(n, 1/n), size=2000).astype(float)
        paired = 100 * (scores(weights @ b) - scores(weights @ a))
        for j,(target,metric,title) in enumerate(METRICS):
            measured = [idx[end,h,'all','rollout',target][metric] for idx,end in zip(indices,endpoints)]
            for table, value in zip((a,b),measured):
                np.testing.assert_allclose(scores(table.sum(0,keepdims=True))[0,j], value,
                                           atol=1e-10, rtol=0)
            lo,hi = np.percentile(paired[:,j], [2.5,97.5])
            rows.append(dict(horizon=h,metric=title,games=n,starts=int(a[:,0].sum()),
                             delta_pp=100*(measured[1]-measured[0]),
                             lower_pp=lo,upper_pp=hi))
    return rows


def plot(rows, output, subset, batch_comparison=False):
    axis = 'windows' if batch_comparison else 'update'
    treatments = ([('batch_128','Batch 128','o-'),('batch_64','Batch 64','s--')] if batch_comparison
                  else [('pooled','Pooled','o-'),('horizon_mean','Horizon mean','s--')])
    if 'fixed_mean' in rows[0]:
        treatments = [('learned_state', 'Learned state', 'o-'), ('fixed_mean', 'Frozen token mean', 's--')]
    if 'modernbert' in rows[0]:
        treatments = [('roberta','RoBERTa-base','o-'), ('modernbert','ModernBERT-base','s--')]
    if 'batch_32' in rows[0]:
        treatments.append(('batch_32','Batch 32','^-.'))
    schedules = [key for key in rows[0] if key.startswith('schedule_') and key.endswith('_update')]
    if schedules:
        reference_axis, axis = schedules
        treatments = [(key.removesuffix('_update'), key.split('_')[1]+' schedule', style)
                      for key, style in zip(schedules, ('o-', 's--'))]
    fig, axes = plt.subplots(4, 3, figsize=(12, 10), sharex=True, sharey=True)
    for i,step in enumerate(sorted({r[axis] for r in rows})):
        for j,(_,_,title) in enumerate(METRICS):
            points = [r for r in rows if r[axis]==step and r['metric']==title and
                      r['method']=='rollout' and r['subset']==subset and r['starts']]
            ax = axes[i,j]
            for key,label,style in treatments:
                ax.plot([r['horizon'] for r in points],[100*r[key] for r in points],
                        style, label=label, markersize=3)
            ax.grid(axis='y',alpha=.2)
            ax.set_ylim(-2,102)
            if not i:
                ax.set_title(title)
            if j==0:
                if schedules:
                    reference_step = next(r[reference_axis] for r in rows if r[axis] == step)
                    label = f'{reference_step:,} / {step:,} updates'
                else:
                    label = f'{step:,} updates' if axis == 'update' else f'{step:,} windows'
                ax.set_ylabel(f'{label}\nScore (%)')
            if i==3:
                ax.set_xlabel('Environment steps ahead')
    axes[0,2].legend()
    fig.tight_layout()
    fig.savefig(output,dpi=160)
    plt.close(fig)


def encoder_context_audit(runs, manifests, examples, episodes, out):
    """Measure causal history lengths before clipping and group forecasts by starting history."""
    from data.tokenizer_utils import build_history_string
    ids = {(e['trajectory_id'], e['timestep']): i for i,e in enumerate(examples)}
    encoders = ('roberta', 'modernbert')
    tokenizers = [AutoTokenizer.from_pretrained(m['backbone'], local_files_only=True) for m in manifests]
    groups = {'fits_roberta': set(), 'exceeds_roberta': set()}
    audit = {}
    for episode in episodes:
        tid = episode['trajectory_id']
        split = examples[ids[tid, 0]]['split']
        steps = episode['steps']
        histories = [build_history_string(episode['task_desc'], steps[:t]+[dict(obs=s['obs'],action=None)])
                     for t,s in enumerate(steps)]
        for encoder, tokenizer in zip(encoders, tokenizers):
            limit = tokenizer.model_max_length
            lengths = tokenizer(histories, truncation=False, return_length=True, verbose=False)['length']
            n_clipped = sum(length > limit for length in lengths)
            stats = audit.setdefault(encoder, {}).setdefault(split, dict(limit=limit, states=0, over_limit=0,
                        max_tokens=0, episodes=0, episodes_over_limit=0))
            stats['states'] += len(lengths)
            stats['over_limit'] += n_clipped
            stats['max_tokens'] = max(stats['max_tokens'], max(lengths))
            stats['episodes'] += 1
            stats['episodes_over_limit'] += int(n_clipped > 0)
            if encoder == 'roberta' and split == 'probe_eval':
                for t,length in enumerate(lengths):
                    groups['exceeds_roberta' if length > limit else 'fits_roberta'].add(ids[tid,t])
    save(out/'context_lengths.json', audit)
    rows = []
    for group, start_ids in groups.items():
        if not start_ids:
            continue
        for encoder, run in zip(encoders, runs):
            counts = final_game_counts(run, examples, episodes, start_ids)
            for h,(games, by_game) in enumerate(counts):
                if not len(games):
                    continue
                row = dict(starting_history=group, encoder=encoder, horizon=h,
                           starts=int(by_game[:,0].sum()), games=len(games))
                row.update(zip([name for _,_,name in METRICS], scores(by_game.sum(0, keepdims=True))[0]))
                rows.append(row)
    write_csv(out/'final_by_starting_history.csv', rows)


def export_run(run, train_dir, config, manifest, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ['rollout_metrics.json', 'rollout_metrics.csv', 'rollout_all.png', 'rollout_changed.png']:
        shutil.copyfile(run/name, dest/name)
    save(dest/'provenance.json', dict(config=config, dataset_sha256=manifest['dataset_sha256'],
        split_sha256=manifest['split_sha256'], labelled_sha256=load(run/'labels_summary.json')['labelled_sha256'],
        checkpoint_sha256={k:v['checkpoint_sha256'] for k,v in manifest['candidates'].items()},
        train_source=load(train_dir/'run.json')['source_sha256'], probe_source=manifest['source_sha256']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variant = parser.add_mutually_exclusive_group(required=True)
    variant.add_argument('--fixed-mean', type=Path, help='Compare learned and raw token-mean states on ModernBERT')
    variant.add_argument('--modernbert', type=Path, help='Compare the two native encoder contexts at batch 64')
    variant.add_argument('--horizon-mean', type=Path)
    variant.add_argument('--batch-64', type=Path)
    variant.add_argument('--batch-128-6k', type=Path, help='Compare the 3k and 6k pooled schedules at batch 128')
    variant.add_argument('--batch-64-12k', type=Path, help='Compare the 6k and 12k pooled schedules at batch 64')
    parser.add_argument('--batch-32', type=Path, help='Add batch 32 to the batch 128/64 comparison')
    for arg in ['pooled','out']:
        parser.add_argument('--'+arg, type=Path, required=True)
    args=parser.parse_args()
    batch_comparison = args.batch_64 is not None
    duration = args.batch_128_6k or args.batch_64_12k
    runs = [args.pooled,args.batch_64 or args.horizon_mean or duration or args.modernbert or args.fixed_mean]
    if args.batch_32:
        if not batch_comparison:
            parser.error('--batch-32 requires --batch-64')
        runs.append(args.batch_32)
    manifests = [load(p/'run.json') for p in runs]
    matched_fields = ['dataset_sha256', 'split_sha256', 'seed']
    if not args.fixed_mean:
        matched_fields.append('model')
    for field in matched_fields:
        assert all(m[field] == manifests[0][field] for m in manifests[1:])
    for path in ['split.json','labelled_trajectories.jsonl']:
        assert len({digest(run/path) for run in runs}) == 1
    if args.modernbert:
        metadata = [records(run/'features/examples.jsonl') for run in runs]
        for a,b in zip(*metadata, strict=True):
            for row in (a,b):
                row.pop('input_sha256')
                row.pop('input_tokens')
            assert a == b
        assert [load(Path(m['backbone'])/'config.json')['model_type'] for m in manifests] == ['roberta','modernbert']
    else:
        assert all(m['backbone'] == manifests[0]['backbone'] for m in manifests)
        assert len({digest(run/'features/examples.jsonl') for run in runs}) == 1
    train = [Path(next(iter(m['candidates'].values()))['checkpoint']).parents[1] for m in manifests]
    configs = [load(t/'config.yaml') for t in train]
    assert configs[0]['sigreg_scope']=='pooled_encoded_states'
    logs = [records(t/'steps.jsonl') for t in train]
    if batch_comparison:
        for i, cfg in enumerate(configs[1:], 1):
            size = 128 // (2**i)
            factor = 128 // size
            assert cfg == dict(configs[0], batch_size=size, updates=3000*factor,
                               warmup_updates=300*factor, sampler_group_size=128,
                               probe_updates=[s*factor for s in configs[0]['probe_updates']])
            verify_batch_order([train[0], train[i]], [logs[0], logs[i]], size)
    elif duration:
        batch, short = (64, 6000) if args.batch_64_12k else (128, 3000)
        assert configs[0]['batch_size'] == batch and configs[0]['updates'] == short
        assert configs[1] == dict(configs[0], updates=2*short, probe_updates=[0, 2*short//3, short, 2*short])
        assert len(logs[0]) == short and len(logs[1]) == 2*short
        for i, (a, b) in enumerate(zip(*logs)):
            assert a['step'] == b['step'] == i
            assert a['batch_indices_sha256'] == b['batch_indices_sha256']
            if i <= configs[0]['warmup_updates']:
                assert a['applied_learning_rate'] == b['applied_learning_rate']
    elif args.modernbert or args.fixed_mean:
        assert configs[0]['batch_size'] == 64 and configs[0]['updates'] == 6000
        if args.fixed_mean:
            backbone = load(Path(manifests[0]['backbone'])/'config.json')
            assert backbone['model_type'] == 'modernbert'
            model = dict(configs[0]['model'], latent_dim=backbone['hidden_size'], observation_pooling='masked_mean')
            assert configs[1] == dict(configs[0], model=model, sigreg_scope='none', sigreg_weight=0)
        else:
            assert configs[1] == dict(configs[0], max_history_tokens=8190)
        assert len(logs[0]) == len(logs[1]) == 6000
        for a,b in zip(*logs):
            assert all(a[k]==b[k] for k in ['step','batch_indices_sha256','applied_learning_rate'])
        init = [torch.load(t/'checkpoints/step_000000.pt', weights_only=False, map_location='cpu') for t in train]
        shared_modules = ['action'] if args.fixed_mean else init[0]['modules']
        for module in shared_modules:
            for key,value in init[0]['modules'][module].items():
                assert torch.equal(value, init[1]['modules'][module][key])
    else:
        assert configs[1] == dict(configs[0],sigreg_scope='initial_and_future_horizon_mean')
        assert load(train[0]/'run.json')['source_sha256']==load(train[1]/'run.json')['source_sha256']
        assert len(logs[0])==len(logs[1])==3000
        for a,b in zip(*logs):
            assert all(a[k]==b[k] for k in ['step','batch_indices_sha256','applied_learning_rate'])
    indices = [score_index(r) for r in runs]
    rows = compare_rows(*indices[:2], batch_comparison=batch_comparison, duration=duration, encoders=bool(args.modernbert),
                        fixed_mean=bool(args.fixed_mean))
    if args.batch_32:
        smaller = compare_rows(indices[0], indices[2], batch_comparison=True, batch_size=32)
        for row, extra in zip(rows, smaller, strict=True):
            for field in ('windows','horizon','metric','subset','method','starts','games','batch_128'):
                assert row[field] == extra[field]
            row['batch_32_update'] = extra['batch_32_update']
            row['batch_32'] = extra['batch_32']
            row['delta_64_minus_128_pp'] = row.pop('delta_pp')
            row['delta_32_minus_128_pp'] = extra['delta_pp']
            row['delta_32_minus_64_pp'] = 100*(row['batch_32']-row['batch_64']) if row['starts'] else None
    examples = records(runs[0]/'features/examples.jsonl')
    episodes = records(runs[0]/'labelled_trajectories.jsonl')
    counts = [final_game_counts(r,examples,episodes) for r in runs]
    if args.batch_32:
        intervals = []
        for a,b in [(0,1),(0,2),(1,2)]:
            pair = bootstrap([counts[a],counts[b]], [indices[a],indices[b]])
            intervals.extend(dict(reference_batch=configs[a]['batch_size'],
                                  candidate_batch=configs[b]['batch_size'], **r) for r in pair)
    else:
        intervals = bootstrap(counts,indices)
    if args.fixed_mean:
        out = args.out/'frozen_modernbert'
        dest = out/'fixed_mean'
        export_run(runs[0], train[0], configs[0], manifests[0], args.out/'modernbert_sigreg')
    elif args.modernbert:
        out = args.out/'frozen_encoder_comparison'
        dest = out/'modernbert'
    elif duration:
        out = args.out/f'batch_{batch}_training_duration'
        dest = out/('twelve_thousand_updates' if args.batch_64_12k else 'six_thousand_updates')
    elif batch_comparison:
        out = args.out/'batch_size_comparison'
        dest = out/f"batch_{configs[-1]['batch_size']}"
    else:
        out = args.out
        dest = out/'horizon_mean'
    m = manifests[-1]
    export_run(runs[-1], train[-1], configs[-1], m, dest)
    if args.fixed_mean:
        backbone = Path(m['backbone'])
        save(out/'models.json', dict(
            backbone_revision=backbone.name, weight_sha256=digest(backbone/'model.safetensors'),
            tokenizer_sha256=digest(backbone/'tokenizer.json'),
            tokenized_examples_sha256=digest(runs[-1]/'features/examples.jsonl'),
            architectures={name: load(path/'architecture.json')
                           for name, path in zip(('learned_state', 'fixed_mean'), train)},
            reference_checkpoint_sha256={k:v['checkpoint_sha256'] for k,v in manifests[0]['candidates'].items()},
        ))
    if args.modernbert:
        encoder_context_audit(runs, manifests, examples, episodes, out)
        save(out/'encoders.json', [dict(backbone=m['backbone'], config=config,
             weight_sha256=digest(Path(m['backbone'])/'model.safetensors'),
             tokenizer_sha256=digest(Path(m['backbone'])/'tokenizer.json'),
             initial_checkpoint_sha256=m['candidates']['step_000000']['checkpoint_sha256'])
             for m,config in zip(manifests,configs)])
    prefix = 'three_batches_' if args.batch_32 else ''
    write_csv(out/(prefix+'comparison.csv'),rows)
    write_csv(out/(prefix+'paired_game_intervals.csv'),intervals)
    for subset in ['all','changed']:
        plot(rows,out/f'{prefix}comparison_{subset}.png',subset,batch_comparison)


if __name__=='__main__':
    main()
