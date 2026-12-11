"""Rewrite ScienceWorld decoder state QA for Conduct / Thermal / Find families.

Reuses frames, inverse, reconstruction and frozen state vectors from an existing
prepare_scienceworld_decoder bundle; only state_*.jsonl.gz and rollout panels change.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from decoder_task_io import rows as read_rows
from prepare_scienceworld_decoder import reference, write_rows
from scienceworld_families import (
    DECODER_PROMPTS,
    FAMILY_TARGETS,
    decoder_answer,
    family_label,
    family_of,
)
from state_probe_common import digest, records, save


def family_task_row(frame, task, answer):
    return dict(
        id=f"{frame['trajectory_id']}/{frame['timestep']}/{task}",
        trajectory_id=frame['trajectory_id'],
        game=frame['game'],
        timestep=frame['timestep'],
        task=task,
        prompt=DECODER_PROMPTS[task],
        answers=[answer],
        inputs=[reference('current', frame['current'])],
    )


def family_state_tasks(source_frames, run, split_ids, data_root):
    frames = list(read_rows(source_frames))
    by_tid = defaultdict(list)
    for frame in frames:
        by_tid[frame['trajectory_id']].append(frame)
    for items in by_tid.values():
        items.sort(key=lambda f: f['timestep'])

    tasks = defaultdict(list)
    for split in ('train', 'dev', 'test'):
        path = data_root / f'{split}.jsonl'
        if digest(path) != run['split_dataset_sha256'][split]:
            raise ValueError(f'ScienceWorld {split} data differs from the training run')
        episodes = {ep['trajectory_id']: ep for ep in records(path)}
        labels = {row['trajectory_id']: row['states'] for row in records(data_root / f'{split}_labels.jsonl')}
        if sorted(ep['task_id'] for ep in episodes.values()) != split_ids[f'{split}_game_ids']:
            raise ValueError(f'{split} IDs differ from the training run')
        for tid, episode in episodes.items():
            family = family_of(episode['task_id'])
            if family is None:
                continue
            target = FAMILY_TARGETS[family]
            states = labels[tid]
            packed = by_tid[tid]
            if len(packed) != len(states) or len(packed) != len(episode['steps']):
                raise ValueError(f'Frame/label mismatch for {tid}')
            for frame, step, state in zip(packed, episode['steps'], states):
                if frame['split'] != split or frame['obs'] != step['obs'].strip():
                    raise ValueError(f'Misaligned frame for {tid}/{frame["timestep"]}')
                value = family_label(family, step['obs'], state['inventory'])
                tasks[split].append(family_task_row(frame, target, decoder_answer(value)))
    return frames, tasks


def rebuild_rollout(frames, state_rows, inverse_rows, reconstruction_rows, horizon, split):
    starts = []
    for frame in frames:
        if frame['split'] == split and frame['timestep'] >= horizon:
            starts.append(frame['current'] - horizon)
    window = {start + horizon: (i, start) for i, start in enumerate(starts)}
    panel = []
    for family_name, rows in (
        ('reconstruction', reconstruction_rows),
        ('state', state_rows),
        ('inverse', inverse_rows),
    ):
        for row in rows:
            end = row['inputs'][-1]['row']
            if end not in window:
                continue
            i, start = window[end]
            observed_start = reference('current', start)
            advanced = reference('forecast', i * horizon + horizon - 1)
            held, predicted = [observed_start], [advanced]
            if family_name == 'inverse':
                held.insert(0, observed_start)
                predicted.insert(0, reference('forecast', i * horizon + horizon - 2))
            panel.append({**row, 'rollout_inputs': dict(
                observed_endpoint=row['inputs'],
                unchanged_start=held,
                forecast=predicted,
            )})
    return panel, len(starts) * horizon


def prepare(args):
    source = args.source.resolve()
    run = json.loads((args.run_dir / 'run.json').read_text())
    split_ids = json.loads((args.run_dir / 'split.json').read_text())
    old = json.loads((source / 'manifest.json').read_text())
    if (run['environment'] != 'scienceworld' or old['environment'] != 'scienceworld'
            or old['split_sha256'] != run['split_sha256']
            or old['dataset_sha256'] != run['dataset_sha256']):
        raise ValueError('Source decoder bundle does not match the ScienceWorld run')
    for name, sha in old['sha256'].items():
        if digest(source / name) != sha:
            raise ValueError(f'Source file drift: {name}')

    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    data_root = ROOT / 'data/scienceworld'
    frames, state_tasks = family_state_tasks(source / 'frames.jsonl.gz', run, split_ids, data_root)
    horizon = json.loads((args.run_dir / 'config.yaml').read_text())['horizon_k']

    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / 'bundle'
        dest.mkdir()
        # Reuse heavy artifacts by hardlink when possible.
        for name in [
            'frames.jsonl.gz',
            'inverse_train.jsonl.gz', 'inverse_dev.jsonl.gz', 'inverse_test.jsonl.gz',
            'reconstruction_train.jsonl.gz', 'reconstruction_dev.jsonl.gz',
            'reconstruction_test.jsonl.gz',
        ]:
            try:
                (dest / name).hardlink_to(source / name)
            except OSError:
                shutil.copy2(source / name, dest / name)
        views = dest / 'views'
        views.mkdir()
        for name in ('current.npy', 'forecast.npy'):
            src = source / 'views' / name
            if not src.exists():
                continue
            try:
                (views / name).hardlink_to(src)
            except OSError:
                shutil.copy2(src, views / name)

        for split, rows_list in state_tasks.items():
            write_rows(dest / f'state_{split}.jsonl.gz', rows_list)

        # Rebuild rollout panels for every split that has a forecast view from the source.
        if (views / 'forecast.npy').exists() and old.get('rollout'):
            split = old['rollout']['split']
            inverse = list(read_rows(dest / f'inverse_{split}.jsonl.gz'))
            reconstruction = list(read_rows(dest / f'reconstruction_{split}.jsonl.gz'))
            panel, expected = rebuild_rollout(
                frames, state_tasks[split], inverse, reconstruction, horizon, split
            )
            write_rows(dest / f'rollout_{split}.jsonl.gz', panel)
            forecast = np.load(views / 'forecast.npy')
            if forecast.shape[0] != expected:
                raise ValueError('Forecast view length does not match rebuilt rollout windows')

        counts = {}
        for path in sorted(dest.glob('*.jsonl.gz')):
            if path.name.startswith('frames'):
                continue
            task_counts = Counter(r['task'] for r in read_rows(path))
            counts[path.name.replace('.jsonl.gz', '')] = dict(task_counts)

        manifest = dict(
            environment='scienceworld',
            dataset_sha256=run['dataset_sha256'],
            split_sha256=run['split_sha256'],
            views=old['views'],
            context=old['context'],
            family_qa=list(FAMILY_TARGETS.values()),
            counts=counts,
            sha256={p.name: digest(p) for p in sorted(dest.glob('*.jsonl.gz'))},
            source_bundle=str(source),
        )
        if old.get('rollout'):
            manifest['rollout'] = old['rollout']
        save(dest / 'manifest.json', manifest)

        old_views = json.loads((source / 'views' / 'manifest.json').read_text())
        save(views / 'manifest.json', dict(
            dataset_manifest_sha256=digest(dest / 'manifest.json'),
            backbone=old_views['backbone'],
            backbone_revision=old_views['backbone_revision'],
            context=old_views['context'],
            encoder_weights_sha256=old_views['encoder_weights_sha256'],
            tokenizer_sha256=old_views['tokenizer_sha256'],
            views=old_views['views'],
            sha256={p.name: digest(p) for p in sorted(views.glob('*.npy'))},
        ))
        dest.rename(out)
    print(f'Saved family decoder bundle to {out}')
    print(json.dumps({k: v for k, v in counts.items() if k.startswith('state_')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True,
                        help='Existing prepare_scienceworld_decoder output')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args)


if __name__ == '__main__':
    main()
