"""Prepare ScienceWorld decoder examples and frozen ModernBERT input vectors."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from probe_scienceworld import ROOT, encode, forecast, inventory_items
import numpy as np
import torch
from transformers import AutoTokenizer

from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from observation_decoder import INSTRUCTION
from state_probe_common import digest, records, save


PROMPTS = {
    'reconstruction': INSTRUCTION,
    'agent_location': 'What room is the agent in? Output only the room name.',
    'holding': 'Is the agent carrying anything besides its starting orange? Answer only yes or no.',
    'inverse': 'Which single ScienceWorld command took the agent from the first state to the second? Output only the command.',
    'inventory_set': 'Which items is the agent carrying besides its starting orange? List the item names in alphabetical order, separated by commas, or answer none.',
    'temperature': 'What temperature did the thermometer just measure? Output only the number in degrees Celsius.',
}
FAMILIES = {'reconstruction': 'reconstruction', 'agent_location': 'state', 'holding': 'state',
            'inverse': 'inverse', 'inventory_set': 'state', 'temperature': 'state'}


def phase_answers(frame, state):
    items = set()
    for item in inventory_items(state):
        name = re.sub(r'^(?:a|an|the) ', '', item.split(' (containing')[0].split(',')[0].lower())
        name = name.removeprefix('substance called ')
        if name != 'orange':
            items.add(name)
    answers = {'reconstruction': frame['obs'], 'agent_location': state['room'],
               'inventory_set': ', '.join(sorted(items)) or 'none'}
    reading = re.fullmatch(r'the thermometer measures a temperature of (-?\d+(?:\.\d+)?) degrees celsius[.]?',
                           frame['obs'], re.IGNORECASE)
    if reading:
        answers['temperature'] = reading[1]
    return answers


def reference(view, row):
    return {'view': view, 'row': row}


def task_row(frame, task, answer, inputs):
    return dict(id=f"{frame['trajectory_id']}/{frame['timestep']}/{task}",
                trajectory_id=frame['trajectory_id'], game=frame['game'], timestep=frame['timestep'],
                task=task, prompt=PROMPTS[task], answers=[answer], inputs=inputs)


def examples(data, run, split_ids, phase=False):
    frames, tasks = [], defaultdict(list)
    for split in ('train', 'dev', 'test'):
        path = data / f'{split}.jsonl'
        if digest(path) != run['split_dataset_sha256'][split]:
            raise ValueError(f'ScienceWorld {split} data differs from the training run')
        episodes = records(path)
        label_path = data / f'{split}_labels.jsonl'
        if 'split_labels_sha256' in run and digest(label_path) != run['split_labels_sha256'][split]:
            raise ValueError(f'ScienceWorld {split} labels differ from the training run')
        labels = records(label_path)
        if (len(episodes) != len(labels)
                or len({e['trajectory_id'] for e in episodes}) != len(episodes)
                or sorted({e['task_id'] for e in episodes}) != split_ids[f'{split}_game_ids']):
            raise ValueError(f'ScienceWorld {split} IDs differ from the training run')
        for episode, label in zip(episodes, labels):
            tid = episode['trajectory_id']
            steps, states = episode['steps'], label['states']
            if (label['trajectory_id'] != tid or episode['official_split'] != split
                    or episode['split'] != split or len(steps) != len(states)
                    or steps[-1]['action'] is not None
                    or inventory_items(states[0]) != ['an orange']):
                raise ValueError(f'Misaligned episode or labels for {tid}')
            for t, (step, state) in enumerate(zip(steps, states)):
                idx = len(frames)
                frame = dict(trajectory_id=tid, game=episode['task_id'], split=split, timestep=t,
                             current=idx, goal=episode['task_desc'], obs=step['obs'].strip(),
                             action=step['action'])
                frames.append(frame)
                inputs = [reference('current', idx)]
                items = inventory_items(state)
                answers = {'reconstruction': frame['obs'], 'agent_location': state['room'],
                           'holding': 'yes' if items and items != ['an orange'] else 'no'}
                if phase:
                    answers = phase_answers(frame, state)
                for task, answer in answers.items():
                    tasks[FAMILIES[task], split].append(task_row(frame, task, answer, inputs))
                if t:
                    previous = frames[idx - 1]['action']
                    if not previous:
                        raise ValueError(f'Missing command before {tid}/{t}')
                    row = task_row(frame, 'inverse', previous, [reference('current', idx - 1), *inputs])
                    if phase:
                        row['prompt'] = 'Which single ScienceWorld command immediately preceded the final state shown? Output only the command.'
                    tasks['inverse', split].append(row)
    return frames, tasks


def rollout_panel(frames, tasks, split, horizon):
    starts, commands = [], []
    for f in frames:
        if f['split'] == split and f['timestep'] >= horizon:
            end = f['current']
            start = end - horizon
            starts.append(start)
            commands.append([p['action'] for p in frames[start:end]])
    window = {start + horizon: (i, start) for i, start in enumerate(starts)}
    rows = []
    for family in ('reconstruction', 'state', 'inverse'):
        for row in tasks[family, split]:
            end = row['inputs'][-1]['row']
            if end not in window:
                continue
            i, start = window[end]
            observed_start = reference('current', start)
            advanced = reference('forecast', i * horizon + horizon - 1)
            held, predicted = [observed_start], [advanced]
            if family == 'inverse':
                held.insert(0, observed_start)
                predecessor = observed_start if horizon == 1 else reference('forecast', i * horizon + horizon - 2)
                predicted.insert(0, predecessor)
            rows.append({**row, 'rollout_inputs': dict(observed_endpoint=row['inputs'],
                         unchanged_start=held, forecast=predicted)})
    return starts, commands, rows


def histories(frames, tokenizer, budget):
    previous = []
    for frame in frames:
        if frame['timestep'] == 0:
            previous = []
        observed = {'obs': frame['obs'], 'action': None}
        yield build_history_string(frame['goal'], [*previous, observed], budget, tokenizer)
        previous.append({'obs': frame['obs'], 'action': frame['action']})


def write_rows(path, rows):
    content = ''.join(json.dumps(row) + '\n' for row in rows).encode()
    path.write_bytes(gzip.compress(content, mtime=0))


def prepare(args):
    run = json.loads((args.run_dir / 'run.json').read_text())
    config = json.loads((args.run_dir / 'config.yaml').read_text())
    split_path = args.run_dir / 'split.json'
    split_ids = json.loads(split_path.read_text())
    ids = [set(split_ids[f'{name}_game_ids']) for name in ('train', 'dev', 'test')]
    if (run['environment'] != 'scienceworld' or digest(split_path) != run['split_sha256']
            or len(set.union(*ids)) != sum(map(len, ids))
            or config['model'] != run['model'] or run['model']['observation_pooling'] != 'masked_mean'):
        raise ValueError('Expected a prepared ScienceWorld frozen-mean run with disjoint splits')
    source = Path(run['dataset']).parent
    frames, tasks = examples(source, run, split_ids, args.phase_qa)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    backbone = Path(run['backbone'])
    weights_hash = digest(backbone / 'model.safetensors')
    tokenizer_hash = digest(backbone / 'tokenizer.json')
    reference_model = json.loads((ROOT / 'results/alfworld/text-jepa/frozen_modernbert/models.json').read_text())
    if (weights_hash, tokenizer_hash) != (reference_model['weight_sha256'], reference_model['tokenizer_sha256']):
        raise ValueError('ModernBERT snapshot differs from the baseline')
    model = TextJEPA(model_name=str(backbone), **run['model']).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    budget, horizon = config['max_history_tokens'], config['horizon_k']
    context = budget + tokenizer.num_special_tokens_to_add(pair=False)
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if (checkpoint['config'] != config or checkpoint['split_sha256'] != run['split_sha256']
                or checkpoint['dataset_sha256'] != run['dataset_sha256']
                or checkpoint['backbone'] != run['backbone']):
            raise ValueError('Checkpoint differs from the ScienceWorld baseline run')
        model.encoders.action_head.load_state_dict(checkpoint['modules']['action'])
        model.predictor.load_state_dict(checkpoint['modules']['predictor'])
    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / 'bundle'
        views = dest / 'views'
        views.mkdir(parents=True)
        blocks = []
        for split in ('train', 'dev', 'test'):
            part = [f for f in frames if f['split'] == split]
            print(f'Encoding {len(part)} {split} states', flush=True)
            texts = list(histories(part, tokenizer, budget))
            unique = {text: i for i, text in enumerate(dict.fromkeys(texts))}
            vectors = encode(list(unique), tokenizer, model.encoders.encode_observation,
                             context, args.batch_size, device)
            blocks.append(vectors[[unique[t] for t in texts]])
        current = np.concatenate(blocks)
        np.save(views / 'current.npy', current)
        counts = {'current': len(current)}
        if checkpoint is not None:
            starts, commands, panel = rollout_panel(frames, tasks, args.rollout_split, horizon)
            values = forecast(model, current[starts], commands, tokenizer,
                              args.batch_size, device, all_steps=True)
            flat = values.reshape(-1, current.shape[-1])
            np.save(views / 'forecast.npy', flat)
            counts['forecast'] = len(flat)
            tasks['rollout', args.rollout_split] = panel
        write_rows(dest / 'frames.jsonl.gz', frames)
        for (family, split), rows in tasks.items():
            write_rows(dest / f'{family}_{split}.jsonl.gz', rows)
        manifest = dict(environment='scienceworld', dataset_sha256=run['dataset_sha256'],
                        split_sha256=run['split_sha256'], views=counts, context=context,
                        counts={f'{family}_{split}': dict(Counter(r['task'] for r in rows))
                                for (family, split), rows in tasks.items()},
                        sha256={p.name: digest(p) for p in sorted(dest.glob('*.jsonl.gz'))})
        if checkpoint is not None:
            manifest['rollout'] = dict(split=args.rollout_split, horizon=horizon, smoke=run['smoke'],
                                       updates=checkpoint['completed_updates'],
                                       checkpoint_sha256=digest(args.checkpoint))
        if args.phase_qa:
            manifest['state_qa'] = ['agent_location', 'inventory_set', 'temperature']
        save(dest / 'manifest.json', manifest)
        save(views / 'manifest.json', dict(dataset_manifest_sha256=digest(dest / 'manifest.json'),
             backbone=str(backbone), backbone_revision=run['backbone_revision'], context=context,
             encoder_weights_sha256=weights_hash, tokenizer_sha256=tokenizer_hash, views=counts,
             sha256={p.name: digest(p) for p in sorted(views.glob('*.npy'))}))
        dest.rename(out)
    print(f'Saved decoder tasks and state vectors to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--phase-qa', action='store_true', help='Use phase-change room, inventory set and measurement QA')
    parser.add_argument('--rollout-split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    prepare(args)


if __name__ == '__main__':
    main()
