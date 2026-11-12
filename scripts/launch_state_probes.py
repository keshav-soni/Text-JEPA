"""Freeze and launch a monitored interactive preflight or production probe workflow."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','production'],required=True)
    parser.add_argument('--minutes',type=int)
    args=parser.parse_args()
    # Launchers can run from a frozen source tree; the environment lives in the project.
    project=Path('/projects/bgzj/Text-JEPA')
    runtime=Path('/work/hdd/bgzj/skumar4/text-jepa')
    run=args.run_dir.resolve()
    preflight=args.phase=='preflight'
    minutes=args.minutes or (8 if preflight else 22)
    assert 1<=minutes<=60
    if not (run/'run.json').exists():
        assert preflight
        run.mkdir(parents=True,exist_ok=False)
        source=run/'source'
        files=[p for folder in ['scripts','models','data','tests'] for p in (project/folder).glob('*.py')]
        for original in files:
            relative=original.relative_to(project)
            dest=source/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(original,dest)
        dataset=runtime/'datasets/agentg2/b7df19d08971/alfworld_train.jsonl'
        candidates={}
        for weight,folder in [(10,'full_corpus_1000_updates_20261106T173145Z'),
                              (25,'full_corpus_sigreg_25_50_20261106T182007Z'),
                              (50,'full_corpus_sigreg_25_50_20261106T182007Z')]:
            training=runtime/'training-runs'/folder/f'sigreg_{weight}'
            original=json.loads((training/'run.json').read_text())
            assert original['batch_size']==64 and original['sigreg_weight']==weight and not original['sigreg_batch_scaling']
            assert json.loads((training/'summary.json').read_text())['complete']
            checkpoint=training/'checkpoints/step_001000.pt'
            assert checkpoint.is_file()
            candidates[f'sigreg_{weight}']=dict(sigreg_weight=weight,batch_size=64,encoder_updates=1000,
                encoder_processed_windows=64000,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
                training_run=str(training))
        manifest=dict(workflow='linear_state_probes',experiment='linear_state_probes_holding_receptacle_sigreg_10_25_50',
            created_utc=datetime.now(timezone.utc).isoformat(),thread_id=os.environ['CODEX_THREAD_ID'],
            dataset=str(dataset),dataset_sha256=digest(dataset),data_root=str(runtime/'alfworld'),seed=42,
            candidates=candidates,backbone=str(runtime/'hf-home/hub/models--FacebookAI--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b'),
            source_sha256={str(p.relative_to(source)):digest(p) for p in source.rglob('*.py')},
            jobs=[],completed=False,handled=False,location_label_policy='all_colocated_types_true')
        manifest['production_command']=[sys.executable,str(source/'scripts/launch_state_probes.py'),
                                      '--run-dir',str(run),'--phase','production']
        manifest['publisher_command']=['/tmp/text-jepa-results/bin/python',str(source/'scripts/publish_state_probes.py'),'--run-dir',str(run)]
    else:
        manifest=json.loads((run/'run.json').read_text())
        if manifest.get('needs_conceptual_decision',{}).get('status') == 'awaiting_user_reply':
            raise RuntimeError('Location label policy needs the user decision recorded in run.json')
        source=Path(manifest.get('source_directory',run/'source'))
        if not preflight:
            assert json.loads((run/'preflight.json').read_text())['complete']
        assert not (run/'summary.json').exists(), 'Probes already complete; publish instead of resubmitting'
        for job in manifest['jobs']:
            state=subprocess.check_output(['sacct','-X','-n','-P','-j',job['job_id'],'--format=State'],text=True).strip()
            assert state.split('|')[0].split()[0].rstrip('+') in {'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'}, state
    for name,sha in manifest['source_sha256'].items():
        assert digest(source/name)==sha
    worker=run/f'run_{args.phase}.sh'
    lines=['#!/bin/bash','set -euo pipefail',f'cd {shlex.quote(str(project))}']
    variables=dict(ALFWORLD_DATA=manifest['data_root'],HF_HOME=str(runtime/'hf-home'),
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',
                   TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONHASHSEED='0')
    lines += [f'export {key}={shlex.quote(value)}' for key,value in variables.items()]
    flag=['--preflight'] if preflight else []
    labels=shlex.join([str(project/'.venv/bin/python'),'-u',str(source/'scripts/label_alfworld_states.py'),
                      '--run-dir',str(run),'--workers','16',*flag])
    lines += [labels,'text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"',
              'mkdir -p "$text_jepa_stage"',f'tar -xf {shlex.quote(str(runtime/"training-env-cu128.tar"))} -C "$text_jepa_stage"',
              'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv',
              '"$text_jepa_stage/venv/bin/python" -m pytest -q '+shlex.join([str(source/'tests/test_state_probes.py'),str(source/'tests/test_linear_state_readout.py')]),
              '"$text_jepa_stage/venv/bin/python" -u '+shlex.join([str(source/'scripts/train_state_probes.py'),'--run-dir',str(run),*flag])]
    worker.write_text('\n'.join(lines)+'\n')
    partitions='gpuA40x4-interactive,gpuA100x4-interactive' if preflight else 'gpuA40x4,gpuA100x4'
    flags=['--account=bgzj-delta-gpu',f'--partition={partitions}','--nodes=1','--ntasks=1',
           '--cpus-per-task=16','--gpus-per-node=1','--mem=24G',f'--time=00:{minutes:02d}:00',
           '--job-name=tj-state-probes-'+args.phase]
    log=run/f'{args.phase}_{len(manifest["jobs"])+1}_allocation.log'
    save(run/'run.json',manifest)
    if preflight:
        command=['salloc',*flags,'srun','--ntasks=1','--cpu-bind=cores','bash',str(worker)]
        output=log.open('a')
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(30):
            time.sleep(1)
            matches=re.findall(r'(?:Pending|Granted) job allocation (\d+)',log.read_text())
            if matches:
                job=matches[-1]
                break
            if process.poll() is not None:
                raise RuntimeError(log.read_text())
        else:
            raise RuntimeError('Inspect allocation log for job ID')
        entry=dict(job_id=job,phase=args.phase,allocation_pid=process.pid,allocation_session_id=process.pid)
    else:
        command=['sbatch','--parsable',*flags,f'--output={log}','--open-mode=append',str(worker)]
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        entry=dict(job_id=job,phase=args.phase)
    entry.update(command=command,minutes=minutes,partitions=partitions.split(','),log=str(log))
    manifest['jobs'].append(entry)
    save(run/'run.json',manifest)
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'scripts/watch_state_probes.py'),str(run),
                              '--job',job,'--phase',args.phase],stdin=subprocess.DEVNULL,
                             stdout=(run/f'monitor_{job}.log').open('a'),stderr=subprocess.STDOUT,start_new_session=True)
    entry.update(monitor_pid=monitor.pid,monitor_session_id=monitor.pid)
    save(run/'run.json',manifest)
    print(json.dumps(entry))


if __name__=='__main__':
    main()
