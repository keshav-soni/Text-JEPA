"""Prepare a matched 3,000-update SIGReg50/75/100 readout comparison."""

try:
    from results_paths import result_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from state_probe_common import digest, save

PROJECT = Path('/projects/bgzj/Text-JEPA')
RUNTIME = Path('/work/hdd/bgzj/skumar4/text-jepa')
COMPARISON = 'expanded_corpus_3000_updates_horizon_mean_sigreg_50_75_100_comparison'
STEPS = [0, 100, 300, 600, 1000, 2000, 3000]


def build_grid(run, training_runs, training_manifests, reference):
    curve50 = 'horizon_sigreg_50_3000'
    curves = {curve50: copy.deepcopy(reference['curves'][curve50])}
    curves[curve50]['label'] = 'SIGReg 50 · horizon mean · 3k'
    reused = sorted(set(curves[curve50]['points'].values()))
    points = {key: copy.deepcopy(reference['points'][key]) for key in reused}
    new_points = {}
    for weight in [75, 100]:
        training = training_runs[weight]
        manifest = training_manifests[weight]
        curve = f'horizon_sigreg_{weight}_3000'
        ids = {'0': 'shared_init_step_000000'}
        for step in STEPS[1:]:
            key = f'{curve}_step_{step:06d}'
            checkpoint = training / 'checkpoints' / f'step_{step:06d}.pt'
            sha = digest(checkpoint)
            new_points[key] = dict(encoder_updates=step, encoder_processed_windows=step*64,
                sigreg_weight=weight, checkpoint=str(checkpoint), checkpoint_sha256=sha)
            points[key] = dict(encoder_optimizer_step=step, cache_dir=str(run/'features'), cache_candidate=key,
                probe_dir=str(run/'points'/key/'probes'), probe_candidate=key,
                checkpoint=str(checkpoint), checkpoint_sha256=sha,
                training_dataset_sha256=manifest['dataset_sha256'])
            ids[str(step)] = key
        curves[curve] = dict(label=f'SIGReg {weight} · horizon mean · 3k', corpus='expanded',
            sigreg_weight=weight, dataset_windows=42078, points=ids, training_updates=3000,
            warmup_updates=300, sigreg_scope='initial_and_future_horizon_mean')
    assert len(points) == 19 and len(new_points) == 12 and len(reused) == 7
    return curves, points, new_points, reused


def prepare(run):
    reference_run = RUNTIME/'probe-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50_probes'
    reference = json.loads((reference_run/'run.json').read_text())
    assert reference['handled'] and reference['independent_publication_verified']
    assert json.loads((reference_run/'publication_verified.json').read_text())['verified']
    training_runs = {w:RUNTIME/'training-runs'/f'expanded_corpus_3000_updates_horizon_mean_sigreg_{w}'
                     for w in [50, 75, 100]}
    manifests = {w:json.loads((path/'run.json').read_text()) for w, path in training_runs.items()}
    configs = {w:json.loads((path/'config.yaml').read_text()) for w, path in training_runs.items()}
    expected = {k:v for k,v in configs[50].items() if k != 'sigreg_weight'}
    for w, m in manifests.items():
        assert m['handled'] and m['independent_publication_verified']
        assert m['sigreg_weight'] == w and m['updates'] == 3000 and m['batch_size'] == 64
        assert m['sigreg_scope'] == 'initial_and_future_horizon_mean' and not m['sigreg_batch_scaling']
        assert m['dataset_sha256'] == manifests[50]['dataset_sha256']
        assert {k:v for k,v in configs[w].items() if k != 'sigreg_weight'} == expected
        assert (training_runs[w]/'baseline.json').read_bytes() == (training_runs[50]/'baseline.json').read_bytes()
    parent = result_path(PROJECT / 'results', COMPARISON)
    assert not (parent/'probes').exists()
    for w in [75, 100]:
        assert not (result_path(PROJECT / 'results', training_runs[w].name)/'probes').exists()
    run.mkdir(parents=True, exist_ok=False)
    source = run/'source'
    for folder in ['models', 'data', 'losses']:
        for path in (training_runs[75]/'source'/folder).glob('*.py'):
            target = source/path.relative_to(training_runs[75]/'source')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ['train.py', 'evaluate.py']:
        shutil.copy2(training_runs[75]/'source'/name, source/name)
    for folder in ['scripts', 'tests']:
        for path in (PROJECT/folder).glob('*.py'):
            target = source/path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    frozen = Path(reference['source_directory'])
    for name in ['scripts/train_state_probes.py', 'scripts/state_probe_metrics.py', 'scripts/next_state_probe_common.py']:
        shutil.copy2(frozen/name, source/name)
    for name in ['models/encoders.py', 'models/predictor.py', 'models/text_jepa.py', 'data/dataset.py',
                 'data/tokenizer_utils.py', 'scripts/train_state_probes.py', 'scripts/state_probe_metrics.py',
                 'scripts/next_state_probe_common.py']:
        assert digest(source/name) == digest(frozen/name), name
    prior = Path(reference['prior_run'])
    inputs = ['split.json', 'labelled_trajectories.jsonl', 'labels_summary.json', 'constant_random_baselines.json']
    for name in inputs:
        (run/name).symlink_to(prior/name)
    curves, points, new_points, reused = build_grid(run, training_runs, manifests, reference)
    protected = {}
    parents = [parent, *(result_path(PROJECT / 'results', training_runs[w].name) for w in [75, 100])]
    reference_results = Path(reference['results_dir'])
    for folder in [*parents, reference_results, reference_results.parent]:
        for name in ['README.md', 'metrics.csv', 'convergence.png']:
            protected[str(folder/name)] = digest(folder/name)
    old = Path(reference['prior_dynamics'])
    previous = reference_run/'next_state'
    reused_paths = [old/'reconstructed_initial.pt', reference_run/'publication_verified.json',
                    previous/'run.json', previous/'action_backbone_features.npz']
    reused_paths += [path/name for path in training_runs.values() for name in ['baseline.json','selection.json']]
    m = dict(workflow='horizon_sigreg_probe_comparison', experiment=COMPARISON+'_probes',
        created_utc=datetime.now(timezone.utc).isoformat(), thread_id=os.environ['CODEX_THREAD_ID'],
        source_directory=str(source), prior_run=str(prior), prior_dynamics=str(old),
        final_probe_run=reference['final_probe_run'], training_run=str(training_runs[75]),
        training_runs={str(w):str(path) for w,path in training_runs.items()}, training_updates=3000,
        training_dataset_sha256=manifests[75]['dataset_sha256'], backbone=reference['backbone'],
        dataset_sha256=reference['dataset_sha256'], seed=42, probe_steps=STEPS,
        comparison_weights=[50,75,100], candidates=reference['candidates'],
        reference_probe_run=str(reference_run), reference_examples_sha256=reference['reference_examples_sha256'],
        initialization_references=reference['initialization_references'], new_points=new_points,
        points=points, curves=curves, reused_points=reused, reused_next_run=str(previous),
        input_sha256={name:digest(run/name) for name in inputs},
        reused_sha256={str(path):digest(path) for path in reused_paths},
        protected_artifact_sha256=protected, parent_results_dir=str(parent), results_dir=str(parent/'probes'),
        results_targets=[dict(parent=str(parent),curves=list(curves)),
            *[dict(parent=str(result_path(PROJECT / 'results', training_runs[w].name)),
                   curves=[f'horizon_sigreg_{w}_3000']) for w in [75,100]]],
        parent_artifact_sha256={name:digest(parent/name) for name in ['README.md','metrics.csv','convergence.png']},
        source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},
        jobs=[], completed=False, handled=False)
    m['production_command'] = [sys.executable,str(source/'scripts/launch_horizon_state_probes.py'),
        '--run-dir',str(run),'--phase','production','--minutes','10']
    m['publisher_command'] = ['/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4',
        '/tmp/text-jepa-results/bin/python','-B',str(source/'scripts/publish_horizon_weight_probes.py'),
        '--run-dir',str(run)]
    m['production_budget_basis'] = 'Weight50 production:393s, including203s extraction for6 heads. Doubling new readout pairs and allowing modest setup margin:10min.'
    save(run/'run.json',m)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','production'],default='preflight')
    parser.add_argument('--minutes',type=int)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    m = prepare(run) if not (run/'run.json').exists() else json.loads((run/'run.json').read_text())
    command = [sys.executable,str(Path(m['source_directory'])/'scripts/launch_horizon_state_probes.py'),
               '--run-dir',str(run),'--phase',args.phase,'--minutes',str(args.minutes or (5 if args.phase=='preflight' else 10))]
    subprocess.run(command,check=True)


if __name__ == '__main__':
    main()
