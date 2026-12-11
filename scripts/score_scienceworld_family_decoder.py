"""Score ScienceWorld family decoder QA and report a three-family macro-average."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from decoder_task_io import task_rows
from score_decoder_tasks import normalized
from scienceworld_families import FAMILY_TARGETS
from state_probe_common import digest, records, save


FAMILY_TASKS = set(FAMILY_TARGETS.values())


def score(data, split, path, rollout):
    manifest = json.loads((data / 'manifest.json').read_text())
    for filename, sha in manifest['sha256'].items():
        if filename.endswith(f'_{split}.jsonl.gz') and digest(data / filename) != sha:
            raise ValueError(f'Decoder task file differs from manifest: {filename}')
    rows = {r['id']: r for r in task_rows(data, split, rollout) if r['task'] in FAMILY_TASKS}
    predictions = records(path)
    ids = {r['id'] for r in predictions}
    if not ids or len(ids) != len(predictions) or not ids <= rows.keys():
        raise ValueError('Predictions must have unique IDs from the requested family tasks')
    measurements = defaultdict(lambda: defaultdict(list))
    for pred in predictions:
        row = rows[pred['id']]
        task = row['task']
        guess = normalized(pred['prediction'])
        answer = normalized(row['answers'][0])
        metrics = measurements[task]
        metrics['terminated'].append(pred['terminated'])
        metrics['exact_match'].append(guess == answer)
        metrics[f'recall_{answer}'].append(guess == answer)
    tasks = {}
    for task, scores in sorted(measurements.items()):
        tasks[task] = {key: {'count': len(values), 'rate': mean(values)}
                       for key, values in scores.items()}
    missing = FAMILY_TASKS - tasks.keys()
    if missing:
        raise ValueError(f'Missing family tasks in predictions: {sorted(missing)}')
    macro = {
        'exact_match': mean(tasks[task]['exact_match']['rate'] for task in FAMILY_TARGETS.values()),
        'families': list(FAMILY_TARGETS.values()),
    }
    result = dict(split=split, panel='rollout' if rollout else 'current',
                  dataset_manifest_sha256=digest(data / 'manifest.json'),
                  rows=len(predictions), tasks=tasks, macro_average=macro)
    meta = path.with_suffix('.meta.json')
    if meta.exists():
        provenance = json.loads(meta.read_text())
        if (provenance['dataset_manifest_sha256'] != result['dataset_manifest_sha256']
                or provenance['predictions_sha256'] != digest(path)
                or provenance['split'] != split or provenance['rows'] != len(predictions)
                or bool(provenance.get('rollout_method')) != rollout):
            raise ValueError('Prediction metadata differs from the selected panel')
        result['generation'] = provenance
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--rollout', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = score(args.data, args.split, args.predictions, args.rollout)
    save(args.out, result)
    print(json.dumps({'macro_average': result['macro_average'],
                      'tasks': {k: v['exact_match'] for k, v in result['tasks'].items()}},
                     indent=2))


if __name__ == '__main__':
    main()
