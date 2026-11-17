"""Monitor a corpus comparison through preflight, resume and verified publication."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time

from watch_training import job_state,TERMINAL,save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    args=parser.parse_args()
    run_dir=args.manifest.parent
    initial=json.loads(args.manifest.read_text())
    job=str(initial['job_id'])
    lock=(run_dir/f'.monitor_{job}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=run_dir/f'monitor_{job}.json'
    state=json.loads(path.read_text()) if path.exists() else dict(notifications={})
    state.update(pid=os.getpid(),session_id=os.getsid(0),host=socket.gethostname(),job_id=job)
    while True:
        run=json.loads(args.manifest.read_text())
        study=json.loads(Path(run['study_file']).read_text())
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        try:
            status,exit_code=job_state(job)
            state.update(job_state=status,exit_code=exit_code)
            state.pop('query_error',None)
        except (OSError,subprocess.SubprocessError) as error:
            state['query_error']=str(error)
            status='UNKNOWN'
        terminal=status in TERMINAL
        partial=False
        if terminal and not run.get('handled') and str(run['job_id'])==job:
            events=[json.loads(line) for line in (run_dir/'events.jsonl').read_text().splitlines()] if (run_dir/'events.jsonl').exists() else []
            progress=events[-1] if events else {}
            summary=json.loads((run_dir/'summary.json').read_text()) if (run_dir/'summary.json').exists() else {}
            partial=(status not in {'CANCELLED','REVOKED'} and progress.get('event')=='checkpointed_partial'
                     and (run_dir/'checkpoints/latest.pt').is_file() and not summary.get('complete'))
            if partial and not state.get('replacement_submitted'):
                steps=[json.loads(line) for line in (run_dir/'steps.jsonl').read_text().splitlines()]
                assert [s['step'] for s in steps]==list(range(progress['completed_updates']))
                assert steps and all(math.isfinite(v) for row in steps for v in row.values() if isinstance(v,(int,float)))
                measured=statistics.median(s['compute_seconds']+s['collation_seconds'] for s in steps[3:] or steps)
                estimate=max(measured,1.915) # The production allocation may land on an A40.
                minutes=min(120,max(10,math.ceil(((run['updates']-progress['completed_updates'])*estimate*1.12+90)/60)))
                command=list(run['resume_command'])
                command[command.index('--minutes')+1]=str(minutes)
                save(run_dir/'preflight_verification.json',dict(verified=True,completed_updates=progress['completed_updates'],
                    finite_steps=True,measured_seconds_per_update=measured,production_minutes=minutes,
                    source_job=job,checkpoint=str(run_dir/'checkpoints/latest.pt')))
                try:
                    result=subprocess.run(command,text=True,capture_output=True,check=True,timeout=90)
                    state.update(replacement_submitted=True,replacement_receipt=result.stdout.strip())
                    state.pop('downstream_error',None)
                except (OSError,subprocess.SubprocessError) as error:
                    state['downstream_error']=str(error)
            elif summary.get('complete') and not (run_dir/'publication_verified.json').exists():
                try:
                    with (run_dir/'publication.log').open('a') as stream:
                        subprocess.run(study['checkpoint_verifier_command'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
                        subprocess.run(study['publisher_command'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
                    state['publication']='verified'
                    state.pop('downstream_error',None)
                    updated=json.loads(args.manifest.read_text())
                    updated.update(completed=True,publication_verified=True)
                    save(args.manifest,updated)
                except (OSError,subprocess.SubprocessError) as error:
                    state['downstream_error']=str(error)
        ready=f'{job}:monitor-ready'
        state['notifications'].setdefault(ready,dict(delivery='pending',attempts=0))
        event=ready if state['notifications'][ready]['delivery']!='queued' else (f'{job}:{status}' if terminal else ready)
        receipt=state['notifications'].setdefault(event,dict(delivery='pending',attempts=0))
        save(path,state)
        if receipt['delivery']!='queued':
            receipt['attempts']+=1
            message=(f'[Automatic Text-JEPA corpus comparison event] Job {job}: {status}. '
                f'Read {args.manifest} and {path} first; check current job and handled status before acting. '
                'User authorized a fresh 1000-update batch64 LR1e-3 SIGReg50 seed42 run on the expanded '
                '5567-trajectory/42078-window corpus, matching the completed original 3553-trajectory/18042-window '
                'SIGReg50 run. No batch multiplier or held-out split. The model/loss/data/training implementation '
                'and config match the old frozen source. Preserve old results/checkpoints. '
                'This monitor automatically resumes a checkpointed interactive preflight and attempts final '
                'checkpoint verification and publisher_command from study_file. Do not duplicate its replacement job. '
                'Inspect progress, step logs, summary, checkpoint_verification.json and publication.log. '
                'Mechanical failures/timeouts: preserve checkpoint and frozen source, use resume_command and '
                'verify replacement monitor PID/session/notification delivery. Discuss conceptual nonfinite/collapse issues. '
                'Continue through compact CSV, README and rendered convergence.png for the new run and separate '
                'original-versus-expanded corpus comparison. Independently verify the saved curves/CSV and view '
                'the figures before marking handled. Probe sets differ by corpus; no held-out generalization claim. '
                'Both runs see 64000 windows but 3.547 versus 1.521 corpus passes. No additional experiments or commits. '
                f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                'A monitor-ready receipt requires no duplicate action; continue current work.')
            if run.get('sigreg_scope')=='initial_and_future_horizon_mean':
                message=(f'[Automatic Text-JEPA horizon-averaged SIGReg event] Job {job}: {status}, exit={state.get("exit_code")}. '
                    f'Read {args.manifest}, {path} and {run["study_file"]} before acting; check current job identity and handled status. '
                    f'User authorized a fresh {run["updates"]}-update run, batch {run["batch_size"]}, '
                    f'peak LR {run["learning_rate"]}, SIGReg weight {run["sigreg_weight"]}, seed 42, on the current expanded training corpus. '
                    'SIGReg is averaged across initial and encoded future horizons; prediction targets remain detached. '
                    'No batch multiplier, held-out split, extra experiments or commits. Preserve all prior runs. '
                    'This monitor automatically resumes checkpointed preflight/partial runs and verifies/publishes completed results; '
                    'do not duplicate a replacement job. Check preflight_verification.json, progress.json, steps.jsonl, '
                    'summary.json, checkpoint_verification.json and publication.log. If mechanical failures/timeouts require '
                    'intervention, resume frozen source/checkpoint using resume_command and verify the replacement monitor PID/session/delivery. '
                    'Discuss conceptual nonfinite/collapse issues. Continue through verified metrics.csv, README.md and rendered convergence.png '
                    'in the new project experiment folder; independently verify CSV against logs and view the figure before marking handled. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'A monitor-ready receipt requires no duplicate action; continue current work.')
                if study.get('global_study_file'):
                    message += (f' This candidate belongs to the SIGReg-75/100 study at {study["global_study_file"]}. '
                        'Reuse the completed 3000-update weight50 reference. The workflow publisher creates each candidate report '
                        'and, once both new runs finish, a separate 50/75/100 aggregate comparison. Continue through aggregate '
                        'CSV/README/rendered curves and selection rationale before marking the whole study complete. '
                        'Weights, data, seed, batch64, 300-update warmup and horizon averaging are fixed in the manifests. '
                        'No new supervised readouts were authorized by this training task. Do not compare differently weighted '
                        'total objectives as the same metric. Do not overwrite the reference or earlier experiments.')
                if study.get('architecture_comparison'):
                    message += (f' This is the authorized architecture experiment: {study["model"]}. '
                        f'Reuse baseline {study["reference_run"]}; never retrain or overwrite it. '
                        'The workflow publisher must export the new candidate and a separate architecture comparison. '
                        'Keep actions at 64, state at 768, predictor hidden width 1024. '
                        'The fixed 64-example effective-rank probe has a centered rank ceiling of 63, '
                        'so it cannot measure the full rank of a 768-dimensional representation. '
                        'No supervised readouts are authorized. Mark the study complete only after both reports are verified.')
            try:
                result=subprocess.run(['codex','queue','--thread',run['thread_id'],'--message',message],text=True,capture_output=True,check=True,timeout=30)
                receipt.update(delivery='queued',receipt=result.stdout.strip(),queued_utc=datetime.now(timezone.utc).isoformat())
                receipt.pop('error',None)
            except (OSError,subprocess.SubprocessError) as error:
                receipt['error']=str(error)
            save(path,state)
        done=bool(state.get('replacement_submitted') or (run_dir/'publication_verified.json').exists() or run.get('handled'))
        if terminal and not partial and not state.get('downstream_error') and status!='COMPLETED':
            done=True
        if terminal and receipt['delivery']=='queued' and done:
            return
        print(json.dumps(dict(job=job,state=status,notification=receipt['delivery'],publication=state.get('publication'))),flush=True)
        time.sleep(20)


if __name__=='__main__':
    main()
