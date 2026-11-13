"""Fit new current-state readouts, then evaluate frozen next-state predictions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from state_probe_common import digest, save
from next_state_probe_common import TARGETS


def prepare_next(run, manifest):
    nxt = run/'next_state'
    if (nxt/'run.json').exists():
        return nxt
    nxt.mkdir(exist_ok=True)
    source = Path(manifest['source_directory'])
    previous = Path(manifest['reused_next_run'])
    predictions = nxt/'predictions'
    predictions.mkdir(exist_ok=True)
    for key in manifest['reused_points']:
        for suffix in ['.npz', '_scores.json', '_transition_weights.npz']:
            target = predictions/(key+suffix)
            if not target.exists():
                target.symlink_to(previous/'predictions'/(key+suffix))
    if not (nxt/'action_backbone_features.npz').exists():
        (nxt/'action_backbone_features.npz').symlink_to(previous/'action_backbone_features.npz')
    artifacts = {}
    for cache in {point['cache_dir'] for point in manifest['points'].values()}:
        cache = Path(cache)
        summary = json.loads((cache/'summary.json').read_text())
        assert summary['complete'] and summary['examples_sha256'] == manifest['reference_examples_sha256']
        for path in [cache/'summary.json', cache/'examples.jsonl']:
            artifacts[str(path)] = digest(path)
        for name, sha in summary['shards'].items():
            artifacts[str(cache/name)] = sha
    for point in manifest['points'].values():
        for target in TARGETS:
            path = Path(point['probe_dir'])/(point['probe_candidate']+'__'+target+'.npz')
            artifacts[str(path)] = digest(path)
    for path in predictions.iterdir():
        artifacts[str(path)] = digest(path)
    artifacts[str(nxt/'action_backbone_features.npz')] = digest(nxt/'action_backbone_features.npz')
    old = json.loads((previous/'run.json').read_text())
    m = dict(workflow='horizon_next_state_evaluation', prior_run=manifest['prior_run'],
        original_dynamics=manifest['prior_dynamics'], backbone=manifest['backbone'], seed=42,
        initialization_references=manifest['initialization_references'], dataset_sha256=manifest['dataset_sha256'],
        source_directory=str(source), points=manifest['points'], curves=manifest['curves'],
        reused_points=manifest['reused_points'],
        input_sha256=old['input_sha256'], source_artifact_sha256=artifacts)
    save(nxt/'run.json', m)
    return nxt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    m = json.loads((run/'run.json').read_text())
    source = Path(m['source_directory'])
    if args.preflight or not (run/'summary.json').exists():
        subprocess.run([sys.executable, str(source/'scripts/train_expanded_probe_dynamics.py'),
                        '--run-dir', str(run), *(['--preflight'] if args.preflight else [])], check=True)
    if args.preflight:
        return
    nxt = prepare_next(run, m)
    for preflight, filename in [(True, 'preflight.json'), (False, 'summary.json')]:
        if (nxt/filename).exists():
            assert json.loads((nxt/filename).read_text())['complete']
            continue
        subprocess.run([sys.executable, str(source/'scripts/evaluate_next_state_probes.py'),
                        '--run-dir', str(nxt), *(['--preflight'] if preflight else [])], check=True)
    save(run/'workflow_summary.json', dict(complete=True, new_current_state_points=len(m['new_points']),
        reused_current_state_points=len(m['reused_points']),
        displayed_points=sum(len(c['points']) for c in m['curves'].values()),curves=list(m['curves']),
        weights=sorted({c['sigreg_weight'] for c in m['curves'].values()}), probe_split_unchanged=True,
        world_model_training_performed=False, official_validation_test_used=False))


if __name__ == '__main__':
    main()
