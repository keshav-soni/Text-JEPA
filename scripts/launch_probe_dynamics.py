"""Launch the frozen five-checkpoint probe study with persistent session notifications."""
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
from probe_dynamics_common import STEPS,WEIGHTS,point_id

PROJECT=Path('/projects/bgzj/Text-JEPA')
RUNTIME=Path('/work/hdd/bgzj/skumar4/text-jepa')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','production'],required=True)
    parser.add_argument('--minutes',type=int)
    args=parser.parse_args();run=args.run_dir.resolve();preflight=args.phase=='preflight'
    minutes=args.minutes or (8 if preflight else 20)
    assert 1<=minutes<=(60 if preflight else 60)
    if not (run/'run.json').exists():
        assert preflight
        run.mkdir(parents=True,exist_ok=False)
        prior=RUNTIME/'probe-runs/linear_state_probes_holding_receptacle_sigreg_10_25_50'
        previous=json.loads((prior/'run.json').read_text());assert previous['completed']
        source=run/'source'
        files=[PROJECT/'train.py',PROJECT/'evaluate.py']
        files += [p for folder in ['scripts','models','data','losses','tests'] for p in (PROJECT/folder).glob('*.py')]
        for path in files:
            target=source/path.relative_to(PROJECT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        new_points={point_id(10,0):dict(encoder_updates=0,encoder_processed_windows=0,reconstructed=True,sigreg_weights=list(WEIGHTS))}
        references={}
        for weight in WEIGHTS:
            old=previous['candidates'][f'sigreg_{weight}'];training=Path(old['training_run'])
            manifest=json.loads((training/'run.json').read_text())
            assert manifest['batch_size']==64 and not manifest['sigreg_batch_scaling']
            for name in ['models/encoders.py','models/text_jepa.py','models/predictor.py','train.py','evaluate.py','data/tokenizer_utils.py']:
                assert digest(PROJECT/name)==manifest['source_sha256'][name]
            references[f'sigreg_{weight}']=dict(training_run=str(training),config_sha256=digest(training/'config.yaml'),
                baseline_sha256=digest(training/'baseline.json'),selection_sha256=digest(training/'selection.json'))
            for step in [100,300,600]:
                path=training/'checkpoints'/f'step_{step:06d}.pt';assert path.is_file()
                new_points[point_id(weight,step)]=dict(encoder_updates=step,encoder_processed_windows=64*step,
                    sigreg_weight=weight,checkpoint=str(path),checkpoint_sha256=digest(path))
        manifest=dict(workflow='probe_training_dynamics',created_utc=datetime.now(timezone.utc).isoformat(),
            thread_id=os.environ['CODEX_THREAD_ID'],prior_run=str(prior),
            experiment='linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50',
            parent_experiment=previous['experiment'],source_directory=str(source),
            source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},
            dataset=previous['dataset'],dataset_sha256=previous['dataset_sha256'],seed=42,backbone=previous['backbone'],
            split_sha256=digest(prior/'split.json'),labelled_sha256=digest(prior/'labelled_trajectories.jsonl'),
            examples_sha256=digest(prior/'features/examples.jsonl'),baseline_accuracy_sha256=digest(prior/'constant_random_baselines.json'),
            initialization_references=references,new_points=new_points,encoder_updates=list(STEPS),sigreg_weights=list(WEIGHTS),
            window_population=18042,encoder_batch_size=64,location_label_policy='all_colocated_types_true',
            jobs=[],completed=False,handled=False)
        manifest['production_command']=[sys.executable,str(source/'scripts/launch_probe_dynamics.py'),'--run-dir',str(run),'--phase','production']
        manifest['publisher_command']=['/tmp/text-jepa-results/bin/python',str(source/'scripts/publish_probe_dynamics.py'),'--run-dir',str(run)]
    else:
        manifest=json.loads((run/'run.json').read_text());source=Path(manifest['source_directory'])
        assert not (run/'summary.json').exists(),'Study complete; publish instead'
        if not preflight:assert json.loads((run/'preflight.json').read_text())['complete']
        for job in manifest['jobs']:
            state=subprocess.check_output(['sacct','-X','-n','-P','-j',job['job_id'],'--format=State'],text=True).strip().split('|')[0].split()[0].rstrip('+')
            assert state in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'],state
    for name,sha in manifest['source_sha256'].items():assert digest(source/name)==sha
    worker=run/f'run_{args.phase}.sh'
    variables=dict(HF_HOME=str(RUNTIME/'hf-home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',
        TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    lines=['#!/bin/bash','set -euo pipefail',f'cd {shlex.quote(str(PROJECT))}']
    lines += [f'export {key}={shlex.quote(value)}' for key,value in variables.items()]
    lines += ['text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"','mkdir -p "$text_jepa_stage"',
        f'tar -xf {shlex.quote(str(RUNTIME/"training-env-cu128.tar"))} -C "$text_jepa_stage"',
        'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv',
        '"$text_jepa_stage/venv/bin/python" -m pytest -q '+shlex.join([str(source/'tests/test_probe_dynamics.py')]),
        '"$text_jepa_stage/venv/bin/python" -u '+shlex.join([str(source/'scripts/train_probe_dynamics.py'),'--run-dir',str(run),*(['--preflight'] if preflight else [])])]
    worker.write_text('\n'.join(lines)+'\n')
    partition='gpuA40x4-interactive,gpuA100x4-interactive' if preflight else 'gpuA40x4,gpuA100x4'
    flags=['--account=bgzj-delta-gpu',f'--partition={partition}','--nodes=1','--ntasks=1',
           '--cpus-per-task=8','--gpus-per-node=1','--mem=24G',f'--time={minutes//60:02d}:{minutes%60:02d}:00',
           '--job-name=tj-probe-dynamics-'+args.phase]
    log=run/f'{args.phase}_{len(manifest["jobs"])+1}_allocation.log'
    save(run/'run.json',manifest)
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
    entry.update(phase=args.phase,command=command,minutes=minutes,partitions=partition.split(','),log=str(log))
    manifest['jobs'].append(entry);save(run/'run.json',manifest)
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'scripts/watch_state_probes.py'),str(run),'--job',job,'--phase',args.phase],
        stdin=subprocess.DEVNULL,stdout=(run/f'monitor_{job}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    entry.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid);save(run/'run.json',manifest)
    print(json.dumps(entry))


if __name__=='__main__':main()
