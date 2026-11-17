"""Freeze a fixed-update experiment, launch it on A40/A100, and attach notifications."""

try:
    from results_paths import result_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def save(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--study-file',type=Path)
    parser.add_argument('--sigreg-weight',type=float,choices=[1.,10.,25.,50.,75.,100.])
    parser.add_argument('--batch-size',type=int,choices=[64,128],default=64)
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--latent-dim',type=int,default=64)
    parser.add_argument('--action-dim',type=int,default=64)
    parser.add_argument('--hidden-dim',type=int,default=512)
    parser.add_argument('--experiment')
    parser.add_argument('--minutes',type=int,default=40)
    parser.add_argument('--interactive',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--debug-resume',action='store_true')
    parser.add_argument('--stop-after',type=int,help='Stop after this many updates with a restart checkpoint (GPU preflight)')
    parser.add_argument('--resume-minutes',type=int,help='Initial estimate for the production allocation after preflight')
    parser.add_argument('--reuse-dataset-cache-from',type=Path,
                        help='Reuse an existing tokenized pool after checking dataset and tokenization identity')
    parser.add_argument('--monitor-script',default='watch_training.py',
                        choices=['watch_training.py','watch_corpus_training.py'])
    args=parser.parse_args()
    assert 5<=args.minutes<=(60 if args.interactive else 120)
    assert args.updates>=100 and args.updates%100==0
    assert min(args.latent_dim,args.action_dim,args.hidden_dim)>0
    if args.stop_after is not None:
        assert 1<=args.stop_after<=args.updates and not args.debug_resume
    project=Path(__file__).resolve().parents[1]
    runtime=Path('/work/hdd/bgzj/skumar4/text-jepa')
    run=args.run_dir.resolve()
    if args.resume:
        manifest=json.loads((run/'run.json').read_text())
        assert not manifest.get('completed') and (run/'checkpoints/latest.pt').is_file()
        if (run/'summary.json').exists():
            assert not json.loads((run/'summary.json').read_text()).get('complete'), 'Training already completed'
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',str(manifest['job_id']),'--format=State'],text=True).strip().splitlines()[0].split('|')[0]
        state=state.split()[0].rstrip('+')
        assert state in {'FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','COMPLETED'}, state
        manifest.setdefault('job_history',[]).append({key:manifest.get(key) for key in ['job_id','monitor_pid','monitor_session_id','command']})
        manifest['preflight_only']=False
        # Resume only frozen source; verify every source hash.
        for name,digest in manifest['source_sha256'].items():
            assert hashlib.sha256((run/'source'/name).read_bytes()).hexdigest()==digest
    else:
        assert args.sigreg_weight is not None and args.experiment and args.study_file
        assert args.experiment.replace('_','').replace('-','').isalnum()
        assert not (result_path(project / 'results', args.experiment)).exists()
        run.mkdir(parents=True,exist_ok=False)
        source=run/'source'
        files=[project/name for name in ['train.py','evaluate.py','requirements-training.lock.txt','requirements-results.txt','LICENSES/lewm-MIT.txt']]
        for folder,pattern in [('scripts','*.py'),('models','*.py'),('losses','*.py'),('data','*.py'),('configs','*.yaml')]:
            files.extend((project/folder).glob(pattern))
        hashes={}
        for original in files:
            relative=original.relative_to(project)
            target=source/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(original,target)
            hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
        (run/'source.diff').write_text(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=project,text=True))
        dataset=(project/'data/trajectories/alfworld_train.jsonl').resolve()
        train_manifest=runtime/'alfworld/manifests/train.json'
        train_data=json.loads(train_manifest.read_text())
        ids=sorted(game['game_id'] for game in train_data['games'])
        train_digest=hashlib.sha256(train_manifest.read_bytes()).hexdigest()
        episodes=[json.loads(line) for line in dataset.read_text().splitlines()]
        assert all(ep['split']==ep['official_split']=='train' and ep['task_id'] in ids and ep['source']['manifest_sha256']['train']==train_digest for ep in episodes)
        save(run/'training_ids.json',ids)
        config={'model':{'latent_dim':args.latent_dim,'action_dim':args.action_dim,'hidden_dim':args.hidden_dim,'use_layer_norm':True},
                'batch_size':args.batch_size,'learning_rate':.001,'sigreg_weight':args.sigreg_weight,'updates':args.updates,
                'warmup_updates':int(args.updates*.1),'scheduler':'linear_warmup_cosine','weight_decay':.01,
                'max_grad_norm':1.,'seed':42,'horizon_k':3,'max_history_tokens':510,
                'sigreg_scope':'initial_and_future_horizon_mean',
                'sigreg_batch_scaling':False,'full_training_corpus':True}
        # JSON is a valid YAML document, avoiding a launcher PyYAML dependency.
        save(run/'config.yaml',config)
        manifest=dict(workflow='fixed_update_training',created_utc=datetime.now(timezone.utc).isoformat(),
                      thread_id=os.environ['CODEX_THREAD_ID'],source_sha256=hashes,
                      source_git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip(),
                      dataset=str(dataset),dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                      training_manifest_sha256=train_digest,training_only=True,held_out=False,
                      batch_size=args.batch_size,learning_rate=.001,sigreg_weight=args.sigreg_weight,updates=args.updates,
                      sigreg_batch_scaling=False,full_training_authorized=True,
                      sigreg_scope=config['sigreg_scope'],
                      model=config['model'],
                      warmup_updates=config['warmup_updates'],
                      experiment=args.experiment,study_file=str(args.study_file.resolve()),handled=False,
                      runtime_archive=str(runtime/'training-env-cu128.tar'))
        manifest['publisher_command']=['/tmp/text-jepa-results/bin/python',str(source/'scripts/publish_training_run.py'),
                  '--run-dir',str(run),'--results-root',str(project/'results'),'--experiment',args.experiment]
        study=json.loads(args.study_file.read_text())
        if study.get('publisher_command'):
            manifest['publisher_command']=study['publisher_command']
        manifest['resume_command']=[sys.executable,str(source/'scripts/launch_update_training.py'),'--run-dir',str(run),'--resume','--minutes',str(args.resume_minutes or args.minutes)]
        manifest['preflight_only']=args.stop_after is not None
        manifest['preflight_updates']=args.stop_after
        manifest['monitor_script']=args.monitor_script
        if args.reuse_dataset_cache_from is not None:
            previous=args.reuse_dataset_cache_from.resolve()
            previous_manifest=json.loads((previous/'run.json').read_text())
            previous_config=json.loads((previous/'config.yaml').read_text())
            assert previous_manifest['dataset_sha256']==manifest['dataset_sha256']
            assert previous_manifest['training_manifest_sha256']==manifest['training_manifest_sha256']
            for key in ['horizon_k','max_history_tokens']:
                assert previous_config[key]==config[key]
            for name in ['data/dataset.py','data/tokenizer_utils.py']:
                assert previous_manifest['source_sha256'][name]==hashes[name]
            cache=previous/'dataset_cache.pt'
            shutil.copyfile(cache,run/'dataset_cache.pt')
            manifest['dataset_cache_reuse']=dict(source=str(cache),sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    worker=run/'run_gpu.sh'
    model=runtime/'hf-home/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b'
    variables={'TEXT_JEPA_BACKBONE':str(model),'HF_HOME':str(runtime/'hf-home'),
               'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
               'PYTHONUNBUFFERED':'1','PYTHONNOUSERSITE':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
    lines=['#!/usr/bin/env bash','set -euo pipefail',f'cd {shlex.quote(str(project))}']
    lines += [f'export {key}={shlex.quote(value)}' for key,value in variables.items()]
    lines += ['text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"','mkdir -p "$text_jepa_stage"',
              'tar -xf '+shlex.quote(manifest['runtime_archive'])+' -C "$text_jepa_stage"',
              'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv']
    invocation='"$text_jepa_stage/venv/bin/python" '+shlex.join(['-u',str(run/'source/scripts/train_updates.py'),'--run-dir',str(run)])
    budget=args.minutes*60-90
    if args.debug_resume and not args.resume:
        # Exercise the same production checkpoint and resume path before continuing.
        lines += [f'{invocation} --max-seconds "$(({budget} - SECONDS))" --stop-after 2 || test "$?" -eq 75',
                  f'{invocation} --max-seconds "$(({budget} - SECONDS))" --stop-after 4 || test "$?" -eq 75']
    stop_args=f' --stop-after {args.stop_after}' if args.stop_after is not None else ''
    if manifest.get('monitor_script')=='watch_corpus_training.py':
        lines += [f'{invocation} --max-seconds "$(({budget} - SECONDS))"{stop_args}',
                  'exec "$text_jepa_stage/venv/bin/python" '+shlex.join(['-B',str(run/'source/scripts/verify_corpus_checkpoint.py'),'--run-dir',str(run)])]
    else:
        lines += [f'exec {invocation} --max-seconds "$(({budget} - SECONDS))"{stop_args}']
    worker.write_text('\n'.join(lines)+'\n')
    partitions='gpuA40x4-interactive,gpuA100x4-interactive' if args.interactive else 'gpuA40x4,gpuA100x4'
    name=f"tj-{manifest['updates']}-b{manifest['batch_size']}-sig{manifest['sigreg_weight']:g}"
    flags=['--account=bgzj-delta-gpu',f'--partition={partitions}','--nodes=1','--ntasks=1',
           '--cpus-per-task=8','--gpus-per-node=1','--mem=32G',f'--time={args.minutes//60:02d}:{args.minutes%60:02d}:00','--job-name='+name]
    manifest.update(interactive=args.interactive,partitions=partitions.split(','),walltime_minutes=args.minutes)
    save(run/'run.json',manifest)
    if args.interactive:
        import time,re
        command=['salloc',*flags,'srun','--ntasks=1','--cpu-bind=cores','/bin/bash',str(worker)]
        output=(run/'allocation.log').open('a')
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        manifest.update(allocation_pid=process.pid,allocation_session_id=process.pid)
        for _ in range(30):
            time.sleep(1)
            match=re.search(r'(?:Pending|Granted) job allocation (\d+)',(run/'allocation.log').read_text())
            if match:
                job=match[1]
                break
            if process.poll() is not None:
                raise RuntimeError((run/'allocation.log').read_text())
        else:
            raise RuntimeError('Inspect allocation.log for job identity')
    else:
        command=['sbatch','--parsable',*flags,'--output='+str(run/'allocation.log'),'--open-mode=append',str(worker)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
    manifest.update(command=command,job_id=job,handled=False)
    save(run/'run.json',manifest)
    monitor=subprocess.Popen([sys.executable,'-u',str(run/'source/scripts'/manifest.get('monitor_script','watch_training.py')),str(run/'run.json')],
               stdin=subprocess.DEVNULL,stdout=(run/'monitor.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    manifest.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid)
    save(run/'run.json',manifest)
    print(json.dumps(dict(run_dir=str(run),job_id=job,monitor_pid=monitor.pid)))


if __name__=='__main__':
    main()
