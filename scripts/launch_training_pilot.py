"""Freeze current source, request an interactive A40/A100, and attach monitoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--minutes',type=int,default=12)
    parser.add_argument('--experiment',default='lr_batch_sigreg_weights_1_10')
    parser.add_argument('--batch-sizes',type=int,nargs='+',choices=(32,64),default=[32,64])
    parser.add_argument('--learning-rates',type=float,nargs='+',default=[3e-4,1e-3])
    parser.add_argument('--sigreg-weights',type=float,nargs='+',default=[1.0,10.0])
    args=parser.parse_args()
    if not 5 <= args.minutes <= 60:
        parser.error("Interactive allocations must be between 5 and 60 minutes")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*",args.experiment):
        parser.error("Use a descriptive experiment name with lowercase letters, digits, underscores or hyphens")
    batches=sorted(set(args.batch_sizes))
    learning_rates=list(dict.fromkeys(args.learning_rates))
    sigreg_weights=list(dict.fromkeys(args.sigreg_weights))
    if any(not math.isfinite(v) or v<=0 for v in learning_rates) or any(not math.isfinite(v) or v<0 for v in sigreg_weights):
        parser.error("Learning rates must be positive and SIGReg weights nonnegative, all finite")
    grid_args=['--batch-sizes',*[str(b) for b in batches],
               '--learning-rates',*[str(v) for v in learning_rates],
               '--sigreg-weights',*[str(v) for v in sigreg_weights]]
    max_seconds=args.minutes*60-120
    project=Path(__file__).resolve().parents[1]
    runtime=Path('/work/hdd/bgzj/skumar4/text-jepa')
    run=args.run_dir.resolve()
    run.mkdir(parents=True,exist_ok=False)
    source=run/'source'
    source.mkdir()
    files=[project/'requirements-training.lock.txt',project/'requirements-results.txt',project/'LICENSES/lewm-MIT.txt',project/'train.py',project/'evaluate.py',project/'scripts/pilot_training.py',project/'scripts/watch_training.py',project/'scripts/publish_training_pilot.py',project/'scripts/results_paths.py']
    for directory,pattern in [('models','*.py'),('losses','*.py'),('data','*.py'),('configs','*.yaml')]:
        files.extend((project/directory).glob(pattern))
    hashes={}
    for original in files:
        relative=original.relative_to(project)
        target=source/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(original,target)
        hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
    (run/'source.diff').write_text(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=project,text=True))
    model=runtime/'hf-home/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b'
    assert (model/'model.safetensors').exists()
    worker=run/'run_gpu.sh'
    variables={'TEXT_JEPA_PROJECT':str(project),'TEXT_JEPA_BACKBONE':str(model),
               'HF_HOME':str(runtime/'hf-home'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
               'TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','PYTHONNOUSERSITE':'1',
               'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
    commands=['#!/usr/bin/env bash','set -euo pipefail',f'cd {shlex.quote(str(project))}']
    commands += [f'export {key}={shlex.quote(value)}' for key,value in variables.items()]
    commands += ['nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv',
                 'text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"',
                 'mkdir -p "$text_jepa_stage"',
                 'tar -xf '+shlex.quote(str(runtime/'training-env-cu128.tar'))+' -C "$text_jepa_stage"',
                 'touch "$text_jepa_stage/.ready"',
                 'exec "$text_jepa_stage/venv/bin/python" '+shlex.join(['-u',str(source/'scripts/pilot_training.py'),
                                    '--run-dir',str(run),'--max-seconds',str(max_seconds),*grid_args])]
    worker.write_text('\n'.join(commands)+'\n')
    name='tj-pilot-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S')
    command=['salloc','--account=bgzj-delta-gpu','--partition=gpuA40x4-interactive,gpuA100x4-interactive',
             '--nodes=1','--ntasks=1','--cpus-per-task=8','--gpus-per-node=1','--mem=32G',f'--time={args.minutes//60:02d}:{args.minutes%60:02d}:00',
             '--job-name='+name,'srun','--ntasks=1','--cpu-bind=cores','/bin/bash',str(worker)]
    manifest={'thread_id':os.environ['CODEX_THREAD_ID'],'created_utc':datetime.now(timezone.utc).isoformat(),
              'job_name':name,'interactive':True,'walltime_minutes':args.minutes,'max_worker_seconds':max_seconds,
              'experiment':args.experiment,'batch_sizes':batches,'learning_rates':learning_rates,'sigreg_weights':sigreg_weights,'sigreg_batch_scaling':False,
              'publisher_command':[str(Path('/tmp/text-jepa-results/bin/python')),str(source/'scripts/publish_training_pilot.py'),'--run-dir',str(run),'--results-root',str(project/'results'),'--experiment',args.experiment,*grid_args],
              'command':command,'source_sha256':hashes,'source_git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip(),
              'dataset':str((project/'data/trajectories/alfworld_train.jsonl').resolve()),
              'dataset_sha256':hashlib.sha256((project/'data/trajectories/alfworld_train.jsonl').read_bytes()).hexdigest(),
              'training_only':True,'held_out':False,'full_training_authorized':False,
              'runtime_archive':str(runtime/'training-env-cu128.tar'),
              'runtime_lock_sha256':hashlib.sha256((project/'requirements-training.lock.txt').read_bytes()).hexdigest(),
              'partitions':['gpuA40x4-interactive','gpuA100x4-interactive'],'handled':False}
    manifest_path=run/'run.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    output=(run/'allocation.log').open('a')
    allocation=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    manifest.update(allocation_pid=allocation.pid,allocation_session_id=allocation.pid)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    for attempt in range(30):
        time.sleep(1)
        log=(run/'allocation.log').read_text()
        match=re.search(r'(?:Pending|Granted) job allocation (\d+)',log)
        if match:
            manifest['job_id']=match[1]
            break
        if allocation.poll() is not None:
            raise RuntimeError('Interactive allocation failed: '+log)
    else:
        raise RuntimeError('Could not discover interactive job ID; inspect allocation.log')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    monitor_log=(run/'monitor.log').open('a')
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'scripts/watch_training.py'),str(manifest_path)],
                             stdin=subprocess.DEVNULL,stdout=monitor_log,stderr=subprocess.STDOUT,start_new_session=True)
    manifest.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'run_dir':str(run),'job_id':manifest['job_id'],'allocation_pid':allocation.pid,'monitor_pid':monitor.pid},indent=2))


if __name__=='__main__':
    main()
