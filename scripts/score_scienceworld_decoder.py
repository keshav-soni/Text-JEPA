"""Score ScienceWorld decoder reconstruction, state answers and commands."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from decoder_task_io import task_rows
from score_decoder_tasks import normalized
from state_probe_common import digest, records, save


def score(data, split, path, rollout):
    manifest = json.loads((data / 'manifest.json').read_text())
    for filename, sha in manifest['sha256'].items():
        if filename.endswith(f'_{split}.jsonl.gz') and digest(data / filename) != sha:
            raise ValueError(f'Decoder task file differs from manifest: {filename}')
    rows = {r['id']: r for r in task_rows(data, split, rollout)}
    predictions = records(path)
    ids = {r['id'] for r in predictions}
    if not ids or len(ids) != len(predictions) or not ids <= rows.keys():
        raise ValueError('Predictions must have unique IDs from the requested split and panel')
    measurements = defaultdict(lambda: defaultdict(list))
    for pred in predictions:
        row = rows[pred['id']]
        task = row['task']
        guess, answer = pred['prediction'], row['answers'][0]
        metrics = measurements[task]
        metrics['terminated'].append(pred['terminated'])
        if task == 'reconstruction':
            metrics['exact_match'].append(guess.strip() == answer.strip())
            a, b = Counter(guess.split()), Counter(answer.split())
            metrics['word_f1'].append(2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values())))
        else:
            guess, answer = normalized(guess), normalized(answer)
            metrics['exact_match'].append(guess == answer)
            if task == 'inverse':
                metrics['verb_match'].append(guess.split()[:1] == answer.split()[:1])
            if task == 'holding':
                metrics[f'recall_{answer}'].append(guess == answer)
    meta = path.with_suffix('.meta.json')
    result = dict(split=split, panel='rollout' if rollout else 'current',
                  dataset_manifest_sha256=digest(data / 'manifest.json'), rows=len(predictions),
                  tasks={task: {key: {'count': len(values), 'rate': mean(values)}
                                for key, values in scores.items()}
                         for task, scores in sorted(measurements.items())})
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
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--rollout', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    save(args.out, score(args.data, args.split, args.predictions, args.rollout))


if __name__ == '__main__':
    main()
