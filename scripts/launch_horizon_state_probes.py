"""Launch matched weight-50 current/next-state probes without retraining encoders."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

from state_probe_common import digest, save

PROJECT = Path('/projects/bgzj/Text-JEPA')
RUNTIME = Path('/work/hdd/bgzj/skumar4/text-jepa')
EXPERIMENT = 'expanded_corpus_1000_updates_horizon_mean_sigreg_50'


def prepare(run):
    training = RUNTIME/'training-runs'/EXPERIMENT
    trained = json.loads((training/'run.json').read_text())
    assert trained['handled'] and trained['independent_publication_verified']
    assert trained['sigreg_weight'] == 50 and trained['sigreg_scope'] == 'initial_and_future_horizon_mean'
    reused = RUNTIME/'probe-runs/linear_state_probes_next_state_dynamics_original_and_expanded_corpus'
    reference = json.loads((reused/'run.json').read_text())
    assert json.loads((reused/'publication_verified.json').read_text())['verified']
    prior = Path(reference['prior_run'])
    old = Path(reference['original_dynamics'])
    expanded = Path(reference['expanded_dynamics'])
    final = Path(json.loads((expanded/'run.json').read_text())['final_probe_run'])
    run.mkdir(parents=True, exist_ok=False)
    source = run/'source'
    # Model/data implementations must match both trained checkpoint collections.
    for folder in ['models', 'data', 'losses']:
        for path in (training/'source'/folder).glob('*.py'):
            target = source/path.relative_to(training/'source')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ['train.py', 'evaluate.py']:
        shutil.copy2(training/'source'/name, source/name)
    for folder in ['scripts', 'tests']:
        for path in (PROJECT/folder).glob('*.py'):
            target = source/path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ['scripts/train_state_probes.py', 'scripts/state_probe_metrics.py', 'scripts/next_state_probe_common.py']:
        shutil.copy2(Path(reference['source_directory'])/name, source/name)
    for name in ['models/encoders.py', 'models/predictor.py', 'models/text_jepa.py',
                 'data/dataset.py', 'data/tokenizer_utils.py', 'scripts/train_state_probes.py',
                 'scripts/state_probe_metrics.py', 'scripts/next_state_probe_common.py']:
        assert digest(source/name) == digest(Path(reference['source_directory'])/name), name
    inputs = ['split.json', 'labelled_trajectories.jsonl', 'labels_summary.json', 'constant_random_baselines.json']
    for name in inputs:
        (run/name).symlink_to(prior/name)
    curves = {key: reference['curves'][key] for key in ['original_sigreg_50', 'expanded_sigreg_50']}
    reused_keys = {key for curve in curves.values() for key in curve['points'].values()}
    points = {key: reference['points'][key] for key in sorted(reused_keys)}
    new_points = {}
    ids = {'0': 'shared_init_step_000000'}
    for step in [100, 300, 600, 1000]:
        key = f'horizon_sigreg_50_step_{step:06d}'
        checkpoint = training/'checkpoints'/f'step_{step:06d}.pt'
        new_points[key] = dict(encoder_updates=step, encoder_processed_windows=step*64,
                               sigreg_weight=50, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
        points[key] = dict(encoder_optimizer_step=step, cache_dir=str(run/'features'), cache_candidate=key,
                           probe_dir=str(run/'points'/key/'probes'), probe_candidate=key,
                           checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                           training_dataset_sha256=trained['dataset_sha256'])
        ids[str(step)] = key
    curves['horizon_sigreg_50'] = dict(label='SIGReg 50 · horizon mean (expanded)', corpus='expanded',
                                      sigreg_weight=50, dataset_windows=42078, points=ids)
    assert all(c['sigreg_weight'] == 50 for c in curves.values())
    parent = PROJECT/'results/alfworld/text-jepa'/EXPERIMENT
    manifest = dict(workflow='horizon_sigreg_probe_comparison', experiment=EXPERIMENT+'_probes',
        created_utc=datetime.now(timezone.utc).isoformat(), thread_id=os.environ['CODEX_THREAD_ID'],
        source_directory=str(source), prior_run=str(prior), prior_dynamics=str(old), final_probe_run=str(final),
        training_run=str(training), training_dataset_sha256=trained['dataset_sha256'],
        backbone=reference['backbone'], dataset_sha256=reference['dataset_sha256'], seed=42,
        candidates={'expanded_sigreg_50': dict(checkpoint=reference['points']['expanded_sigreg_50_step_001000']['checkpoint'])},
        reference_examples_sha256=digest(prior/'features/examples.jsonl'),
        initialization_references=reference['initialization_references'], new_points=new_points,
        points=points, curves=curves, reused_points=sorted(reused_keys), reused_next_run=str(reused),
        input_sha256={name:digest(run/name) for name in inputs},
        reused_sha256={str(path):digest(path) for path in [old/'reconstructed_initial.pt', reused/'publication_verified.json',
            reused/'run.json', reused/'action_backbone_features.npz', training/'baseline.json', training/'selection.json']},
        parent_results_dir=str(parent), results_dir=str(parent/'probes'),
        parent_artifact_sha256={name:digest(parent/name) for name in ['README.md', 'metrics.csv', 'convergence.png']},
        source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')}, jobs=[], completed=False, handled=False)
    manifest['production_command'] = [sys.executable, str(source/'scripts/launch_horizon_state_probes.py'),
                                       '--run-dir', str(run), '--phase', 'production', '--minutes', '10']
    manifest['publisher_command'] = ['/tmp/text-jepa-results/bin/python', '-B', str(source/'scripts/publish_horizon_state_probes.py'),
                                      '--run-dir', str(run)]
    save(run/'run.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--phase', choices=['preflight', 'production'], required=True)
    parser.add_argument('--minutes', type=int)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    preflight = args.phase == 'preflight'
    minutes = args.minutes or (5 if preflight else 10)
    assert 1 <= minutes <= 60
    m = prepare(run) if not (run/'run.json').exists() else json.loads((run/'run.json').read_text())
    assert not (run/'workflow_summary.json').exists(), 'Workflow already complete; publish instead'
    if not preflight:
        assert json.loads((run/'preflight.json').read_text())['complete']
    for job in m['jobs']:
        state = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job['job_id'], '--format=State'], text=True).strip().split('|')[0].split()[0].rstrip('+')
        assert state in ['COMPLETED', 'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'], state
    source = Path(m['source_directory'])
    for name, sha in m['source_sha256'].items():
        assert digest(source/name) == sha
    for name, sha in m['input_sha256'].items():
        assert digest(run/name) == sha
    worker = run/f'run_{args.phase}.sh'
    variables = dict(HF_HOME=str(RUNTIME/'hf-home'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    lines = ['#!/bin/bash', 'set -euo pipefail', f'cd {shlex.quote(str(source))}']
    lines += [f'export {key}={shlex.quote(value)}' for key, value in variables.items()]
    lines += ['text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"', 'mkdir -p "$text_jepa_stage"',
        f'tar -xf {shlex.quote(str(RUNTIME/"training-env-cu128.tar"))} -C "$text_jepa_stage"',
        'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv',
        '"$text_jepa_stage/venv/bin/python" -m pytest -q tests/test_state_probes.py tests/test_linear_state_readout.py tests/test_next_state_probes.py',
        '"$text_jepa_stage/venv/bin/python" -u '+shlex.join([str(source/'scripts/run_horizon_state_probes.py'),
            '--run-dir', str(run), *(['--preflight'] if preflight else [])])]
    worker.write_text('\n'.join(lines)+'\n')
    partitions = 'gpuA40x4-interactive,gpuA100x4-interactive' if preflight else 'gpuA40x4,gpuA100x4'
    flags = ['--account=bgzj-delta-gpu', f'--partition={partitions}', '--nodes=1', '--ntasks=1',
             '--cpus-per-task=8', '--gpus-per-node=1', '--mem=24G', f'--time=00:{minutes:02d}:00',
             '--job-name=tj-horizon-probes-'+args.phase]
    log = run/f'{args.phase}_{len(m["jobs"])+1}_allocation.log'
    if preflight:
        command = ['salloc', *flags, 'srun', '--ntasks=1', '--cpu-bind=cores', 'bash', str(worker)]
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log.open('a'), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(30):
            time.sleep(1)
            matches = re.findall(r'(?:Pending|Granted) job allocation (\d+)', log.read_text())
            if matches:
                job = matches[-1]
                break
            if process.poll() is not None:
                raise RuntimeError(log.read_text())
        else:
            raise RuntimeError('Inspect allocation log for job identity')
        entry = dict(job_id=job, allocation_pid=process.pid, allocation_session_id=process.pid)
    else:
        command = ['sbatch', '--parsable', *flags, f'--output={log}', str(worker)]
        job = subprocess.check_output(command, text=True).strip().split(';')[0]
        entry = dict(job_id=job)
    entry.update(phase=args.phase, command=command, minutes=minutes, log=str(log), partitions=partitions.split(','))
    m['jobs'].append(entry)
    save(run/'run.json', m)
    monitor = subprocess.Popen([sys.executable, '-u', str(source/'scripts/watch_state_probes.py'), str(run), '--job', job, '--phase', args.phase],
        stdin=subprocess.DEVNULL, stdout=(run/f'monitor_{job}.log').open('a'), stderr=subprocess.STDOUT, start_new_session=True)
    entry.update(monitor_pid=monitor.pid, monitor_session_id=monitor.pid)
    save(run/'run.json', m)
    print(json.dumps(entry))


if __name__ == '__main__':
    main()
