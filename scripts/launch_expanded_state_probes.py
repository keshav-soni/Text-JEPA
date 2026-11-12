"""Run matched linear probes of the expanded encoder using the original fixed states."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

from state_probe_common import digest,save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','production'],required=True)
    parser.add_argument('--minutes',type=int)
    parser.add_argument('--dynamics',action='store_true',help='Fit the missing 100/300/600-update probes')
    args=parser.parse_args()
    project=Path('/projects/bgzj/Text-JEPA');runtime=Path('/work/hdd/bgzj/skumar4/text-jepa')
    run=args.run_dir.resolve();preflight=args.phase=='preflight';minutes=args.minutes or (5 if preflight else 10)
    assert 1<=minutes<=60
    if not (run/'run.json').exists():
        assert preflight
        run.mkdir(parents=True,exist_ok=False);source=run/'source'
        for name in ['train.py','evaluate.py']:
            (source/name).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/name,source/name)
        for folder in ['scripts','models','data','losses','tests']:
            for original in (project/folder).glob('*.py'):
                target=source/original.relative_to(project);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,target)
        prior=runtime/'probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50'
        original=json.loads((prior/'run.json').read_text());assert original['handled'] and original['verified']
        training=runtime/'training-runs/expanded_corpus_1000_updates_sigreg_50';trained=json.loads((training/'run.json').read_text())
        assert trained['handled'] and trained['verified'] and trained['batch_size']==64 and trained['sigreg_weight']==50
        checkpoint=training/'checkpoints/step_001000.pt'
        inputs=['split.json','labelled_trajectories.jsonl','labels_summary.json',
                'preflight_labelled_trajectories.jsonl','preflight_labels_summary.json','constant_random_baselines.json']
        for name in inputs:(run/name).symlink_to(prior/name)
        manifest=dict(workflow='expanded_corpus_linear_probes',experiment='linear_state_probes_expanded_corpus_sigreg_50',
            comparison_experiment='linear_state_probes_original_vs_expanded_corpus_sigreg_50',
            created_utc=datetime.now(timezone.utc).isoformat(),thread_id=os.environ['CODEX_THREAD_ID'],
            prior_run=str(prior),dataset=original['dataset'],dataset_sha256=original['dataset_sha256'],
            data_root=original['data_root'],seed=42,backbone=original['backbone'],
            candidates=dict(expanded_sigreg_50=dict(sigreg_weight=50,batch_size=64,encoder_updates=1000,
                encoder_processed_windows=64000,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                training_run=str(training),training_dataset_sha256=trained['dataset_sha256'])),
            reference_candidate='sigreg_50',reference_checkpoint_sha256=original['candidates']['sigreg_50']['checkpoint_sha256'],
            reference_examples_sha256=digest(prior/'features/examples.jsonl'),
            preflight_reference_examples_sha256=digest(prior/'preflight_features/examples.jsonl'),
            input_sha256={name:digest(prior/name) for name in inputs},
            source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},
            location_label_policy='all_colocated_types_true',jobs=[],completed=False,handled=False)
        manifest['production_command']=[sys.executable,str(source/'scripts/launch_expanded_state_probes.py'),'--run-dir',str(run),'--phase','production']
        manifest['publisher_command']=['/tmp/text-jepa-results/bin/python','-B',str(source/'scripts/publish_expanded_state_probes.py'),'--run-dir',str(run)]
        if args.dynamics:
            old_dynamics=runtime/'probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50'
            final_probe=runtime/'probe-runs/linear_state_probes_expanded_corpus_sigreg_50'
            assert json.loads((old_dynamics/'run.json').read_text())['handled']
            assert json.loads((final_probe/'run.json').read_text())['handled']
            points={}
            for step in [100,300,600]:
                path=training/'checkpoints'/f'step_{step:06d}.pt'
                points[f'expanded_sigreg_50_step_{step:06d}']=dict(encoder_updates=step,
                    encoder_processed_windows=step*64,sigreg_weight=50,checkpoint=str(path),checkpoint_sha256=digest(path))
            manifest.update(workflow='expanded_corpus_probe_dynamics',
                experiment='linear_state_probes_training_dynamics_original_and_expanded_corpus',
                comparison_experiment='linear_state_probes_training_dynamics_original_and_expanded_corpus',
                prior_dynamics=str(old_dynamics),final_probe_run=str(final_probe),training_run=str(training),
                training_dataset_sha256=trained['dataset_sha256'],new_points=points,
                reused_sha256={str(path):digest(path) for path in [old_dynamics/'dynamics_scores.json',
                    old_dynamics/'reconstructed_initial.pt',old_dynamics/'initialization_validation.json',
                    final_probe/'probe_metrics.json',training/'baseline.json',training/'selection.json',
                    project/'results/alfworld/text-jepa/linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50/metrics.csv']},
                training_script='train_expanded_probe_dynamics.py',steps=[0,100,300,600,1000])
            manifest['publisher_command']=['/tmp/text-jepa-results/bin/python','-B',str(source/'scripts/publish_expanded_probe_dynamics.py'),'--run-dir',str(run)]
        save(run/'run.json',manifest)
    else:
        manifest=json.loads((run/'run.json').read_text());source=run/'source'
        assert not (run/'summary.json').exists(),'Probe fit complete; publish instead of resubmitting'
        if not preflight:assert json.loads((run/'preflight.json').read_text())['complete']
        for job in manifest['jobs']:
            state=subprocess.check_output(['sacct','-X','-n','-P','-j',job['job_id'],'--format=State'],text=True).strip().split('|')[0].split()[0].rstrip('+')
            assert state in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'],state
    for name,sha in manifest['source_sha256'].items():assert digest(source/name)==sha
    for name,sha in manifest['input_sha256'].items():assert digest(run/name)==sha
    for name,sha in manifest.get('reused_sha256',{}).items():assert digest(name)==sha
    worker=run/f'run_{args.phase}.sh'
    variables=dict(HF_HOME=str(runtime/'hf-home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',
        TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    lines=['#!/bin/bash','set -euo pipefail',f'cd {shlex.quote(str(project))}']
    lines += [f'export {key}={shlex.quote(value)}' for key,value in variables.items()]
    lines += ['text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"','mkdir -p "$text_jepa_stage"',
        f'tar -xf {shlex.quote(str(runtime/"training-env-cu128.tar"))} -C "$text_jepa_stage"',
        'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv',
        '"$text_jepa_stage/venv/bin/python" -m pytest -q '+shlex.join([str(source/'tests/test_state_probes.py'),str(source/'tests/test_linear_state_readout.py')]),
        '"$text_jepa_stage/venv/bin/python" -u '+shlex.join([str(source/'scripts'/manifest.get('training_script','train_state_probes.py')),'--run-dir',str(run),*(['--preflight'] if preflight else [])])]
    worker.write_text('\n'.join(lines)+'\n')
    partition='gpuA40x4-interactive,gpuA100x4-interactive' if preflight else 'gpuA40x4,gpuA100x4'
    flags=['--account=bgzj-delta-gpu',f'--partition={partition}','--nodes=1','--ntasks=1','--cpus-per-task=8',
           '--gpus-per-node=1','--mem=24G',f'--time=00:{minutes:02d}:00','--job-name=tj-expanded-probes-'+args.phase]
    log=run/f'{args.phase}_{len(manifest["jobs"])+1}_allocation.log'
    if preflight:
        command=['salloc',*flags,'srun','--ntasks=1','--cpu-bind=cores','bash',str(worker)]
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log.open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            time.sleep(1);matches=re.findall(r'(?:Pending|Granted) job allocation (\d+)',log.read_text())
            if matches:job=matches[-1];break
            if process.poll() is not None:raise RuntimeError(log.read_text())
        else:raise RuntimeError('Inspect allocation log for job ID')
        entry=dict(job_id=job,allocation_pid=process.pid,allocation_session_id=process.pid)
    else:
        command=['sbatch','--parsable',*flags,f'--output={log}',str(worker)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0];entry=dict(job_id=job)
    entry.update(phase=args.phase,command=command,minutes=minutes,log=str(log),partitions=partition.split(','))
    manifest['jobs'].append(entry);save(run/'run.json',manifest)
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'scripts/watch_state_probes.py'),str(run),'--job',job,'--phase',args.phase],
        stdin=subprocess.DEVNULL,stdout=(run/f'monitor_{job}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    entry.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid);save(run/'run.json',manifest)
    print(json.dumps(entry))


if __name__=='__main__':main()
