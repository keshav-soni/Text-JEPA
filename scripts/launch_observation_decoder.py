"""Create an immutable reconstruction run and supervise its entire Slurm workflow."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from state_probe_common import digest,save
from watch_training import job_state,TERMINAL

PROJECT=Path('/projects/bgzj/Text-JEPA')
ROOT=Path('/work/hdd/bgzj/skumar4/text-jepa')
NAME='single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot'
BASELINE_NAME='single_token_qwen3_4b_frozen_roberta_current_only_pilot'
PYTHON='/tmp/text-jepa-train-cu128/venv/bin/python'

def notify(run,key,message):
    p=run/'monitor_notifications.json';state=json.loads(p.read_text()) if p.exists() else {}
    r=state.setdefault(key,dict(delivery='pending',attempts=0))
    if r['delivery']=='queued':return True
    r['attempts']+=1
    m=json.loads((run/'run.json').read_text())
    recipe=('Frozen RoBERTa-base masked-mean 768D features, no WM heads or predictions; only a current-state adapter is trained. Compare with the existing mixed-supervision WM adapter, explicitly noting supervision, width and pooling confounds. ' if m.get('current_only') else 'Frozen SIGReg50 step3000 WM, current and predicted states. ')
    try:
        out=subprocess.run(['codex','queue','--thread',m['thread_id'],'--message',f'[Automatic observation reconstruction event] {message} Read {run}/run.json, monitor.json, progress.json and allocation logs. {recipe}Frozen Qwen3-4B thinking off, one-token MLP, 1000 adapter updates, full-corpus TRAINING DIAGNOSTICS only. Supervisor automatically advances successful phases and resumes production timeouts. Inspect current job IDs before acting; do not duplicate work. Mechanical failures: fix and resume with verified persistent monitoring. Conceptual failures: discuss with user. Verify final CSV, rendered curve, README and generated observations before reporting completion. No commits.'],capture_output=True,text=True,timeout=30,check=True)
        r.update(delivery='queued',receipt=out.stdout,delivered_at=time.time())
    except Exception as e:r['error']=str(e)
    save(p,state);return r['delivery']=='queued'

def init(run,baseline=False):
    run.mkdir(parents=True,exist_ok=False)
    source=run/'source'
    for folder in ['scripts','models','data','tests']:
        for p in (PROJECT/folder).glob('*.py'):
            dest=source/p.relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    training=ROOT/'training-runs/expanded_corpus_3000_updates_horizon_mean_sigreg_50'
    old=json.loads((training/'run.json').read_text());checkpoint=training/'checkpoints/step_003000.pt'
    m=dict(experiment=NAME,workflow='single_token_observation_reconstruction',thread_id=os.environ['CODEX_THREAD_ID'],dataset=old['dataset'],dataset_sha256=old['dataset_sha256'],checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),seed=42,steps=1000,effective_batch=64,scope='full_corpus_training_diagnostics',jobs=[],stage='prepare',source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},created=time.time(),handled=False)
    if baseline:
        reference=ROOT/'decoder-runs'/NAME
        prior=json.loads((reference/'run.json').read_text());assert prior['verified'] and prior['completed']
        m.update(experiment=BASELINE_NAME,representation='frozen_roberta_masked_mean',current_only=True,production_mode='interactive',reference_run=str(reference),reference_features_sha256=digest(reference/'features.pt'),publisher_script='publish_backbone_decoder.py',checkpoint_used=False)
        for key in ['qwen_path','qwen_revision','roberta_path','roberta_revision']:m[key]=prior[key]
    save(run/'run.json',m)

def prepare(run):
    env=dict(os.environ,HF_HOME=str(ROOT/'hf-home'),TOKENIZERS_PARALLELISM='false')
    # Pin the snapshot revision returned by the Hub; subsequent jobs use only these immutable paths.
    code="""import json,sys
from huggingface_hub import snapshot_download
from pathlib import Path
r=Path(sys.argv[1]);m=json.loads((r/'run.json').read_text())
for key,repo in [('qwen','Qwen/Qwen3-4B'),('roberta','roberta-base')]:
 p=snapshot_download(repo,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','merges.txt','vocab.json'])
 m[key+'_path']=p;m[key+'_revision']=Path(p).name
(r/'prepared.json').write_text(json.dumps(m))
"""
    with (run/'prepare.log').open('a') as f:subprocess.run([PYTHON,'-c',code,str(run)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    prepared=json.loads((run/'prepared.json').read_text());latest=json.loads((run/'run.json').read_text())
    for key in ['qwen_path','qwen_revision','roberta_path','roberta_revision']:latest[key]=prepared[key]
    save(run/'run.json',latest)

def submit(run,phase,minutes):
    m=json.loads((run/'run.json').read_text());source=run/'source';log=run/f'{phase}_{len(m["jobs"])}.log'
    worker=run/f'{phase}.sh'
    command=[PYTHON,'-u',str(source/'scripts/observation_decoder.py'),str(run)]
    if phase=='preflight':command+=['--preflight']
    worker.write_text('\n'.join(['#!/bin/bash','set -euo pipefail',f'source {PROJECT}/env-train.sh','export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',shlex.join([PYTHON,'-m','pytest','-q',str(source/'tests/test_observation_decoder.py')]),shlex.join(command)])+'\n')
    interactive=phase=='preflight' or m.get('production_mode')=='interactive'
    if interactive:minutes=min(minutes,60)
    parts='gpuA40x4-interactive,gpuA100x4-interactive' if interactive else 'gpuA40x4,gpuA100x4'
    flags=['--account=bgzj-delta-gpu',f'--partition={parts}','--nodes=1','--ntasks=1','--cpus-per-task=8','--gpus-per-node=1','--mem=48G',f'--time={minutes//60:02d}:{minutes%60:02d}:00',f'--job-name=tj-state-token-{phase}']
    if interactive:
        out=log.open('a');p=subprocess.Popen(['salloc',*flags,'srun','--cpu-bind=cores','bash',str(worker)],stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        import re
        for _ in range(90):
            text=log.read_text();match=re.findall(r'(?:Pending|Granted) job allocation (\d+)',text)
            if match:job=match[-1];break
            if p.poll() is not None:raise RuntimeError(text)
            time.sleep(1)
        else:raise RuntimeError('Cannot identify interactive job')
    else:job=subprocess.check_output(['sbatch','--parsable',*flags,f'--output={log}',str(worker)],text=True).strip().split(';')[0]
    m['jobs'].append(dict(job_id=job,phase=phase,minutes=minutes,log=str(log),submitted=time.time(),mode='interactive' if interactive else 'batch'));m['stage']=phase;save(run/'run.json',m)
    return job

def submit_with_retry(run,phase,minutes):
    while True:
        try:return submit(run,phase,minutes)
        except (RuntimeError,subprocess.CalledProcessError) as error:
            if 'QOSMaxSubmitJobPerUserLimit' not in str(error):raise
            path=run/'monitor.json';state=json.loads(path.read_text())
            state.update(stage='waiting_for_interactive_slot',submission_error=str(error),updated=time.time());save(path,state)
            time.sleep(30)

def supervise(run):
    lock=(run/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),session_id=os.getsid(0),host=socket.gethostname(),stage='starting')
    save(run/'monitor.json',state)
    while not notify(run,f'monitor-ready:{os.getpid()}',f'Monitor ready PID {os.getpid()}, session {os.getsid(0)} on {socket.gethostname()}. No action needed.'):
        time.sleep(30)
    try:
        m=json.loads((run/'run.json').read_text())
        if 'qwen_path' not in m:prepare(run)
        while True:
            m=json.loads((run/'run.json').read_text())
            state.update(stage=m['stage'],updated=time.time());save(run/'monitor.json',state)
            if not m['jobs']:
                try:submit(run,'preflight',10)
                except RuntimeError as error:
                    if 'QOSMaxSubmitJobPerUserLimit' not in str(error):raise
                    state.update(stage='waiting_for_interactive_slot',submission_error=str(error));save(run/'monitor.json',state);time.sleep(30)
                continue
            if m.get('replacement_pending'):
                submit_with_retry(run,'production',60)
                m=json.loads((run/'run.json').read_text());m.pop('replacement_pending',None);save(run/'run.json',m);continue
            current=m['jobs'][-1];status,exitcode=job_state(current['job_id'])
            state.update(job_id=current['job_id'],job_state=status,exit_code=exitcode);save(run/'monitor.json',state)
            if status not in TERMINAL:time.sleep(30);continue
            if not notify(run,current['job_id']+':'+status,f'{current["phase"]} job {current["job_id"]}: {status}.'):time.sleep(30);continue
            if current['phase']=='preflight' and status=='COMPLETED':
                pf=json.loads((run/'preflight.json').read_text());assert pf['complete']
                # Measured 1000 updates plus evaluation/decode allowance; runtime is checkpoint-resumable.
                minutes=math.ceil((pf['seconds_per_update']*1000*1.15+pf['generation_batch_seconds']*(33 if m.get('current_only') else 832)*1.1+300)/60)
                submit_with_retry(run,'production',min(60 if m.get('production_mode')=='interactive' else 240,max(30,minutes)));continue
            if current['phase']=='production' and status=='COMPLETED':
                subprocess.run(['/tmp/text-jepa-results/bin/python',str(run/'source/scripts'/m.get('publisher_script','publish_observation_decoder.py')),str(run)],check=True,timeout=180)
                while not notify(run,'published','Training, generation diagnostics and compact result export completed; inspect publication verification and figure before final reporting.'):time.sleep(30)
                state['stage']='published';save(run/'monitor.json',state);return
            # Preserve checkpoints; bounded timeout recovery with progress, not unbounded time increases.
            if current['phase']=='production' and status in ['TIMEOUT','PREEMPTED','NODE_FAIL']:
                progress=json.loads((run/'progress.json').read_text()) if (run/'progress.json').exists() else {}
                done=progress.get('step',0)*100000+len(list(run.glob('eval_*.json')))*1000+len(list((run/'feature_shards').glob('*.pt')))
                previous=m.get('last_recovery_step',-1)
                if done>previous and sum(j['phase']=='production' and not j.get('superseded') for j in m['jobs'])<(8 if m.get('production_mode')=='interactive' else 4):
                    m['last_recovery_step']=done;save(run/'run.json',m);submit_with_retry(run,'production',current['minutes']);continue
            state['stage']='needs_attention';save(run/'monitor.json',state)
            while not notify(run,'attention:'+current['job_id'],f'Job requires diagnosis: {status}. Supervisor stopped automatic advancement.'):time.sleep(30)
            return
    except Exception as error:
        state.update(stage='needs_attention',error=repr(error));save(run/'monitor.json',state)
        while not notify(run,'supervisor-error',f'Supervisor error: {error!r}; inspect logs and repair mechanical issues.'):time.sleep(30)
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--backbone-baseline',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
    if a.run is None:a.run=ROOT/'decoder-runs'/(BASELINE_NAME if a.backbone_baseline else NAME)
    if a.supervise:supervise(a.run);return
    if not (a.run/'run.json').exists():init(a.run,a.backbone_baseline)
    log=(a.run/'supervisor.log').open('a')
    proc=subprocess.Popen([sys.executable,str(a.run/'source/scripts/launch_observation_decoder.py'),'--run',str(a.run),'--supervise'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    print(json.dumps(dict(run=str(a.run),monitor_pid=proc.pid,monitor_session_id=proc.pid)))
if __name__=='__main__':main()
