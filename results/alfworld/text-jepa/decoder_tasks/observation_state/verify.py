"""Verify input integrity, exposure counts and paired evaluation coverage from the bundle."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent

def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()

inputs = root / 'inputs'
for name, expected in json.loads((inputs / 'manifest.json').read_text())['sha256'].items():
    path = inputs / name
    assert not path.is_symlink() and sha(path) == expected, name
meta = json.loads((root / 'provenance.json').read_text())
config = json.loads((root / 'training/run.json').read_text())
counts = json.loads((root / 'expected_counts.json').read_text())
assert config['source_sha256'] == sha(root / 'source/scripts/train_mixed_decoder.py')
assert config['dataset_manifest_sha256'] == sha(inputs / 'data/manifest.json') == meta['dataset_sha256']
assert sha(root / 'training/projection.pt') == meta['projection_sha256']
assert counts['training'] == meta['training_counts']
assert meta['training_updates'] == config['steps'] == 3000
predictions = root / 'predictions.jsonl.gz'
assert sha(predictions) == meta['predictions_sha256']
windows = set()
actual = Counter()
with gzip.open(predictions, 'rt') as stream:
    for line in stream:
        r = json.loads(line)
        k = r['trajectory_id'], r['start'], r['end'], r['task']
        assert k not in windows
        windows.add(k)
        assert r['horizon'] == r['end'] - r['start']
        assert set(r['predictions']) == {'encoded', 'rollout', 'persistence'}
        actual[r['task'], r['horizon']] += 1
expected = {(task,h):n for task, ns in counts['evaluation'].items() for h,n in enumerate(ns)}
assert actual == expected and len(windows) == meta['task_windows']
with (root / 'metrics.csv').open() as stream:
    measured = {(r['task'], int(r['horizon'])):int(r['n']) for r in csv.DictReader(stream) if r['metric']=='exact_match'}
assert measured == expected
print(f"Verified all frozen inputs, the fitted projection, and {len(windows):,} unique task windows.")
