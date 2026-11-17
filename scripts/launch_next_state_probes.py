"""Freeze and launch matched next-state evaluation for the two published probe studies."""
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
from next_state_probe_common import STEPS,TARGETS

PROJECT=Path('/projects/bgzj/Text-JEPA')
RUNTIME=Path('/work/hdd/bgzj/skumar4/text-jepa')


def prepare(run):
    original=RUNTIME/'probe-runs/linear_state_probes_training_dynamics_sigreg_10_25_50'
    expanded=RUNTIME/'probe-runs/linear_state_probes_training_dynamics_original_and_expanded_corpus'
    om=json.loads((original/'run.json').read_text());em=json.loads((expanded/'run.json').read_text())
    prior=Path(om['prior_run']);pm=json.loads((prior/'run.json').read_text())
    final=Path(em['final_probe_run']);fm=json.loads((final/'run.json').read_text())
    assert json.loads((original/'publication_verified.json').read_text())['verified']
    assert json.loads((expanded/'publication_verified.json').read_text())['verified']
    run.mkdir(parents=True,exist_ok=False);source=run/'source';frozen=Path(om['source_directory'])
    # Reproduce the original scientific code even if the live repo has newer training changes.
    for folder in ['models','data','losses']:
        for path in (frozen/folder).glob('*.py'):
            target=source/path.relative_to(frozen);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for name in ['train.py','evaluate.py','scripts/train_probe_dynamics.py','scripts/train_state_probes.py']:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(frozen/name,target)
    names=['results_paths.py', 'next_state_probe_common.py','evaluate_next_state_probes.py','launch_next_state_probes.py',
        'publish_next_state_probes.py','state_probe_common.py','state_probe_metrics.py','state_probe_baselines.py',
        'publish_state_probes.py','watch_state_probes.py','watch_training.py']
    for name in names:
        target=source/'scripts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/'scripts'/name,target)
    target=source/'tests/test_next_state_probes.py';target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(PROJECT/'tests/test_next_state_probes.py',target)
    points={};curves={}
    shared='shared_init_step_000000'
    points[shared]=dict(encoder_optimizer_step=0,cache_dir=str(original/'features'),cache_candidate=shared,
        probe_dir=str(original/'points'/shared/'probes'),probe_candidate=shared,reconstructed=True)
    for weight in [10,25,50]:
        curve=f'original_sigreg_{weight}';training=Path(pm['candidates'][f'sigreg_{weight}']['training_run'])
        tm=json.loads((training/'run.json').read_text())
        for file in ['models/encoders.py','models/text_jepa.py','models/predictor.py']:
            assert digest(frozen/file)==tm['source_sha256'][file]
        ids={'0':shared}
        for step in [100,300,600,1000]:
            key=f'original_sigreg_{weight}_step_{step:06d}';raw=f'sigreg_{weight}_step_{step:06d}'
            cache=original/'features';probe=original/'points'/raw/'probes'
            if step==1000:cache=prior/'features';probe=prior/'probes';raw=f'sigreg_{weight}'
            checkpoint=training/'checkpoints'/f'step_{step:06d}.pt';assert checkpoint.is_file()
            points[key]=dict(encoder_optimizer_step=step,cache_dir=str(cache),cache_candidate=raw,
                probe_dir=str(probe),probe_candidate=raw,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                training_dataset_sha256=tm['dataset_sha256'])
            ids[str(step)]=key
        curves[curve]=dict(label=f'SIGReg {weight} · original',corpus='original',sigreg_weight=weight,dataset_windows=18042,points=ids)
    training=Path(em['training_run']);tm=json.loads((training/'run.json').read_text())
    for file in ['models/encoders.py','models/text_jepa.py','models/predictor.py']:assert digest(frozen/file)==tm['source_sha256'][file]
    ids={'0':shared}
    for step in [100,300,600,1000]:
        key=f'expanded_sigreg_50_step_{step:06d}';raw=key;cache=expanded/'features';probe=expanded/'points'/key/'probes'
        if step==1000:raw='expanded_sigreg_50';cache=final/'features';probe=final/'probes'
        checkpoint=training/'checkpoints'/f'step_{step:06d}.pt'
        points[key]=dict(encoder_optimizer_step=step,cache_dir=str(cache),cache_candidate=raw,probe_dir=str(probe),
            probe_candidate=raw,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),training_dataset_sha256=tm['dataset_sha256'])
        ids[str(step)]=key
    curves['expanded_sigreg_50']=dict(label='SIGReg 50 · expanded',corpus='expanded',sigreg_weight=50,dataset_windows=42078,points=ids)
    artifacts={}
    for cache in {point['cache_dir'] for point in points.values()}:
        path=Path(cache);summary=json.loads((path/'summary.json').read_text())
        assert summary['complete'];assert summary['examples_sha256']==digest(prior/'features/examples.jsonl')
        artifacts[str(path/'summary.json')]=digest(path/'summary.json')
        artifacts[str(path/'examples.jsonl')]=digest(path/'examples.jsonl')
        for name,sha in summary['shards'].items():artifacts[str(path/name)]=sha
    for point in points.values():
        for target in TARGETS:
            path=Path(point['probe_dir'])/(point['probe_candidate']+'__'+target+'.npz');assert path.is_file()
            artifacts[str(path)]=digest(path)
    m=dict(workflow='next_state_probe_dynamics',created_utc=datetime.now(timezone.utc).isoformat(),
        thread_id=os.environ['CODEX_THREAD_ID'],source_directory=str(source),
        source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},
        prior_run=str(prior),original_dynamics=str(original),expanded_dynamics=str(expanded),
        backbone=om['backbone'],dataset_sha256=om['dataset_sha256'],seed=42,
        initialization_references=om['initialization_references'],points=points,curves=curves,
        input_sha256={str(p):digest(p) for p in [prior/'labelled_trajectories.jsonl',prior/'features/examples.jsonl',
            prior/'split.json',original/'reconstructed_initial.pt']},source_artifact_sha256=artifacts,
        parent_experiments=['linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50',
            'linear_state_probes_training_dynamics_original_and_expanded_corpus'],
        experiment='linear_state_probes_next_state_dynamics_original_and_expanded_corpus',jobs=[],completed=False,handled=False)
    m['production_command']=[sys.executable,str(source/'scripts/launch_next_state_probes.py'),'--run-dir',str(run),'--phase','production']
    m['publisher_command']=['/tmp/text-jepa-results/bin/python',str(source/'scripts/publish_next_state_probes.py'),'--run-dir',str(run)]
    save(run/'run.json',m);return m


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','production'],required=True);parser.add_argument('--minutes',type=int)
    args=parser.parse_args();run=args.run_dir.resolve();preflight=args.phase=='preflight';minutes=args.minutes or (5 if preflight else 6)
    assert 1<=minutes<=60
    m=prepare(run) if not (run/'run.json').exists() else json.loads((run/'run.json').read_text())
    if not preflight:assert json.loads((run/'preflight.json').read_text())['complete']
    assert not (run/'summary.json').exists(),'Evaluation complete; publish instead'
    for job in m['jobs']:
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',job['job_id'],'--format=State'],text=True).strip().split('|')[0].split()[0].rstrip('+')
        assert state in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'],state
    source=Path(m['source_directory'])
    for name,sha in m['source_sha256'].items():assert digest(source/name)==sha
    worker=run/f'run_{args.phase}.sh'
    variables=dict(HF_HOME=str(RUNTIME/'hf-home'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',
        TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    lines=['#!/bin/bash','set -euo pipefail',f'cd {shlex.quote(str(PROJECT))}']+[f'export {k}={shlex.quote(v)}' for k,v in variables.items()]
    lines += ['text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"','mkdir -p "$text_jepa_stage"',
        f'tar -xf {shlex.quote(str(RUNTIME/"training-env-cu128.tar"))} -C "$text_jepa_stage"',
        '"$text_jepa_stage/venv/bin/python" -m pytest -q '+shlex.quote(str(source/'tests/test_next_state_probes.py')),
        '"$text_jepa_stage/venv/bin/python" -u '+shlex.join([str(source/'scripts/evaluate_next_state_probes.py'),'--run-dir',str(run),*(['--preflight'] if preflight else [])])]
    worker.write_text('\n'.join(lines)+'\n')
    partition='gpuA40x4-interactive,gpuA100x4-interactive' if preflight else 'gpuA40x4,gpuA100x4'
    flags=['--account=bgzj-delta-gpu',f'--partition={partition}','--nodes=1','--ntasks=1','--cpus-per-task=8','--gpus-per-node=1',
        '--mem=24G',f'--time={minutes//60:02d}:{minutes%60:02d}:00','--job-name=tj-next-state-'+args.phase]
    log=run/f'{args.phase}_{len(m["jobs"])+1}_allocation.log'
    if preflight:
        command=['salloc',*flags,'srun','--ntasks=1','--cpu-bind=cores','bash',str(worker)]
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log.open('a'),stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            time.sleep(1);matches=re.findall(r'(?:Pending|Granted) job allocation (\d+)',log.read_text())
            if matches:job=matches[-1];break
            if process.poll() is not None:raise RuntimeError(log.read_text())
        else:raise RuntimeError('Inspect allocation log for job identity')
        entry=dict(job_id=job,allocation_pid=process.pid,allocation_session_id=process.pid)
    else:
        command=['sbatch','--parsable',*flags,f'--output={log}',str(worker)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0];entry=dict(job_id=job)
    entry.update(phase=args.phase,command=command,minutes=minutes,partitions=partition.split(','),log=str(log))
    m['jobs'].append(entry);save(run/'run.json',m)
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'scripts/watch_state_probes.py'),str(run),'--job',job,'--phase',args.phase],
        stdin=subprocess.DEVNULL,stdout=(run/f'monitor_{job}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    entry.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid);save(run/'run.json',m);print(json.dumps(entry))


if __name__=='__main__':main()
