"""Persist job notifications and downstream publication for the state-probe study."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from state_probe_common import save
from watch_training import job_state, TERMINAL


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--job',required=True)
    parser.add_argument('--phase',required=True)
    args=parser.parse_args()
    lock=(args.run/f'.monitor_{args.job}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=args.run/f'monitor_{args.job}.json'
    state=json.loads(path.read_text()) if path.exists() else dict(notifications={})
    state.update(pid=os.getpid(),session_id=os.getsid(0),host=socket.gethostname(),job_id=args.job,phase=args.phase)
    while True:
        manifest=json.loads((args.run/'run.json').read_text())
        try:
            status,exit_code=job_state(args.job)
            state.update(job_state=status,exit_code=exit_code)
        except (OSError,subprocess.SubprocessError) as error:
            state['query_error']=str(error)
            status='UNKNOWN'
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        if (manifest.get('workflow') in ['expanded_corpus_linear_probes','expanded_corpus_probe_dynamics','horizon_sigreg_probe_comparison'] and args.phase=='preflight'
                and status=='COMPLETED' and not state.get('production_submitted')
                and not any(job['phase']=='production' for job in manifest['jobs'])):
            try:
                assert json.loads((args.run/'preflight.json').read_text())['complete']
                result=subprocess.run(manifest['production_command'],text=True,capture_output=True,check=True,timeout=90)
                state.update(production_submitted=True,production_receipt=result.stdout.strip())
                state.pop('production_error',None)
            except (OSError,subprocess.SubprocessError,AssertionError) as error:
                state['production_error']=str(error)
        # Export is part of the workflow; it is retried until verified publication exists.
        if status=='COMPLETED' and args.phase=='production' and not (args.run/'publication_verified.json').exists():
            try:
                with (args.run/'publication.log').open('a') as stream:
                    subprocess.run(manifest['publisher_command'],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
                state['publication']='verified'
            except (OSError,subprocess.SubprocessError) as error:
                state['publication_error']=str(error)
        # Confirm routing once per job, including jobs that finish before the first poll.
        ready=f'{args.job}:monitor-ready'
        state['notifications'].setdefault(ready,dict(delivery='pending',attempts=0))
        event=ready if state['notifications'][ready]['delivery']!='queued' else (f'{args.job}:{status}' if status in TERMINAL else ready)
        receipt=state['notifications'].setdefault(event,dict(delivery='pending',attempts=0))
        save(path,state)
        if receipt['delivery']!='queued':
            receipt['attempts']+=1
            message=(f'[Automatic Text-JEPA state-probe event] {args.phase} job {args.job}: {status}. '
                     f'Read {args.run}/run.json and {path} first. This study labels existing official TRAIN trajectories '
                     'and fits holding-anything and MULTILABEL co-located-receptacle-type LINEAR sigmoid probes, with 80/20 game-disjoint '
                     'probe train/eval, seed42, only within the existing training corpus. Compare batch64 SIGReg10/25/50 '
                     '1000-update encoders; no new encoder training and no official validation/test episodes. '
                     'Preserve original data and checkpoints. Inspect allocation log and progress. '
                     'After successful preflight, execute production_command in run.json; do not duplicate an active or completed job. '
                     'On mechanical failure/timeout resume via production_command, preserving label journal and feature shards; '
                     'attach and verify a replacement monitor. Discuss conceptual problems. On production completion verify '
                     'publisher_command, compact CSV/README/rendered convergence.png and rescore predictions. '
                     'Continue through publication and report actual scores. No commits. '
                     f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                     'All co-located types are true, and the no-receptacle state has every type false. '
                     'A monitor-ready receipt requires no action; continue current work.')
            if manifest.get('workflow')=='probe_training_dynamics':
                message=(f'[Automatic Text-JEPA probe-dynamics event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first, checking handled/current job IDs before acting. '
                    'User authorized frozen-encoder probes at world-model updates 0,100,300,600,1000 for batch64 '
                    'SIGReg10/25/50. No world-model training. Reuse prior 1000-update results, labels and fixed '
                    '80/20 training-trajectory split; all co-located types true. Step0 is a shared reconstructed '
                    'random observation head over pretrained frozen RoBERTa, validated against original diagnostics. '
                    'On successful preflight execute production_command only if no production job is active/completed. '
                    'Mechanical failures/timeouts: preserve feature shards and completed point readouts, resume via '
                    'production_command and attach persistent monitoring. Discuss conceptual changes or failed '
                    'initialization verification. On completion execute/verify publisher_command through CSV, '
                    'rendered convergence.png, per-candidate reports and aggregate training-dynamics report. '
                    'Epoch axis is processed windows/18042, retaining optimizer steps. Preserve the original '
                    'final-checkpoint experiment; add its link to the new dynamics report. Mark handled only '
                    'after independent prediction/score checks and publication. No commits. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'Monitor-ready receipts require no duplicate action.')
            if manifest.get('workflow')=='next_state_probe_dynamics':
                message=(f'[Automatic Text-JEPA next-state probe event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first, checking handled/current jobs. '
                    'User authorized ONE-STEP predicted-next-state evaluation for original SIGReg10/25/50 and expanded '
                    'SIGReg50 at updates0/100/300/600/1000, using the existing frozen current-state readouts and their '
                    'original fitting normalization. No new probe/world-model training or split changes. Compare '
                    'predicted_next, encoded_next, and latent_persistence on exactly matched t+1 labels; also score '
                    'variable-changing transitions. All four curves use the original common training trajectories '
                    'and fixed80/20 probe split. Use the original frozen scientific source, not unrelated newer '
                    'training changes. Step0 full model is reconstructed and validated. After successful preflight '
                    'execute production_command if no production job is active/completed. On mechanical failure '
                    'or timeout preserve completed point predictions/prefix caches and resume with a replacement '
                    'monitored job. Discuss conceptual problems. On completion execute/verify publisher_command '
                    'through the full20-point grid, independent frozen-readout and residual-MLP checks, CSVs and '
                    'rendered plots. Publish separate linked next-state companion reports; preserve parent studies. '
                    'No commits. Monitor-ready receipts require no duplicate action.')
            if manifest.get('workflow')=='expanded_corpus_linear_probes':
                message=(f'[Automatic expanded-corpus linear-probe event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first, checking handled and current jobs before acting. '
                    'User authorized holding-anything and multilabel co-located-receptacle LINEAR sigmoid probes '
                    'for the expanded-corpus SIGReg50 encoder, frozen at 1000 updates / 64000 windows. '
                    'Reuse the original 28701 labeled states, exact tokenized histories and fixed 80/20 '
                    'game-disjoint probe split (22946 fitting / 5755 eval states); no new labels, split, '
                    'JEPA training or official validation/test games. Reuse verified original SIGReg50 readouts '
                    'and scores; fit only the new encoder readouts with the original float64 L-BFGS/L2=.001 '
                    'recipe, all co-located types true and no-receptacle all zero, threshold0.5. '
                    'This monitor automatically launches production after successful preflight and attempts '
                    'publisher_command through verified CSV/README/rendered convergence.png and a separate '
                    'original-versus-expanded comparison. Do not duplicate its submitted job. For mechanical '
                    'failures/timeouts preserve feature shards and frozen sources, resume production_command '
                    'and verify replacement monitor PID/session/notification delivery. Discuss conceptual '
                    'problems. On completion inspect publication.log and publication_verified.json, '
                    'independently verify saved predictions, scores and curves and view the figures before '
                    'marking handled. Report actual matched holding and location results. Preserve original '
                    'data/checkpoints/results; no commits or additional experiments. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'A monitor-ready receipt requires no duplicate action; continue current work.')
            if manifest.get('workflow')=='expanded_corpus_probe_dynamics':
                message=(f'[Automatic expanded-corpus checkpoint-probe event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first, checking handled/current jobs before acting. '
                    'User authorized adding expanded-corpus SIGReg50 to the original 10/25/50 five-checkpoint '
                    'linear-probe plot. Fit only expanded checkpoints 100,300,600; reuse the original common '
                    'step-zero readouts after tensor equality and expanded initialization-diagnostic checks, '
                    'and reuse expanded step1000 readouts. No new JEPA training, labels, split or official '
                    'validation/test episodes. Same 28701 states, 22946 fitting / 5755 evaluation, 5044 location '
                    'states at receptacles, all co-located types true. Fixed linear sigmoid/L-BFGS/L2=.001 recipe. '
                    'This monitor auto-launches production after preflight and verifies publisher_command through '
                    'CSV/README/rendered convergence.png. Do not duplicate submitted/completed jobs. Mechanical '
                    'failures/timeouts: preserve feature shards and completed point readouts; resume production_command '
                    'and verify replacement monitor PID/session/delivery. Discuss conceptual initialization mismatches. '
                    'Publish a new experiment identity retaining the old figure and all original curves. Use common '
                    'optimizer-update and processed-window axes; own-corpus passes differ, 3.547 versus 1.521 at1000. '
                    'Independently verify scores/predictions/curves and view the new figure before marking handled. '
                    'No additional experiments or commits. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'A monitor-ready receipt requires no duplicate action; continue current work.')
            if manifest.get('workflow')=='horizon_sigreg_probe_comparison':
                message=(f'[Automatic horizon-SIGReg probe comparison event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first; check current jobs and handled status. '
                    f'User authorized current-state and one-step next-state linear probes at updates {manifest.get("probe_steps",[0,100,300,600,1000])} '
                    'for the completed expanded-corpus horizon-averaged SIGReg50 method. Compare ONLY weight50: '
                    'reuse both original-corpus and expanded-corpus initial-state-only SIGReg50 readouts/scores, including '
                    'the expanded_corpus_1000_updates_sigreg_50 method explicitly requested by the user. '
                    'Reuse the existing exact labels, histories and seed42 80/20 game-disjoint split on original official training '
                    'trajectories. No JEPA training, new labels, split changes, official validation/test games or commits. '
                    f'Fit only {len(manifest["new_points"])} new checkpoint-specific current-state readout pairs; step0 and baselines are reused. '
                    'For a 3000-update model, also reuse the completed 1000-update horizon-averaged probes; preserve each reference curve at its actual measured endpoints. '
                    'Apply the same readout and fitting-only normalization to predicted_next, encoded_next and latent_persistence; '
                    'score matched t+1 targets and variable-changing transitions. The monitor automatically launches production '
                    'after interactive preflight and runs publisher_command through verified CSV/README/rendered figures. '
                    'Do not duplicate active/completed submissions. For mechanical failures/timeouts preserve feature shards, '
                    'completed point readouts and predictions, resume production_command with a measured time budget and '
                    'verify replacement monitor PID/session/notification delivery. Discuss conceptual failures. '
                    f'Publish in {manifest["results_dir"]} while preserving the parent training CSV, figure, checkpoint and identity. '
                    'Independently rescore saved predictions and inspect the figure before marking handled. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'A monitor-ready receipt requires no duplicate action; continue current work.')
            if manifest.get('comparison_weights') == [50, 75, 100]:
                message=(f'[Automatic horizon-SIGReg 50/75/100 probe event] {args.phase} job {args.job}: {status}. '
                    f'Read {args.run}/run.json and {path} first; check current jobs and handled status. '
                    'User authorized current-state and one-step next-state linear probes for expanded-corpus '
                    'horizon-mean SIGReg75/100 at updates0/100/300/600/1000/2000/3000, compared ONLY with the '
                    'completed 3000-update horizon-mean SIGReg50 probes. Reuse the exact original-dataset labels, '
                    'histories and seed42 80/20 game-disjoint split; shared step0 and all weight50 readouts/scores '
                    'are reused. Fit only12 new checkpoint-specific readout pairs. No JEPA training, new labels, '
                    'split changes, official validation/test data or commits. Apply each current-state readout '
                    'with its fitting-only normalization to predicted_next, encoded_next and latent_persistence; '
                    'score identical t+1 targets and variable-changing transitions. This monitor automatically '
                    'launches production after preflight and retries publisher_command through verified individual '
                    '75/100 and aggregate50/75/100 CSV/README/rendered figures in their parent probes folders. '
                    'Do not duplicate submissions. Mechanical failures/timeouts: preserve completed shards, '
                    'readouts and predictions, resume production_command with a measured budget and verify '
                    'replacement monitor PID/session/notification delivery. Discuss conceptual failures. '
                    'Independently rescore saved predictions and view all figures before marking handled; '
                    'preserve training CSVs/figures/checkpoints and all prior weight50 probe artifacts. '
                    f'Monitor PID {os.getpid()}, session {os.getsid(0)}, host {socket.gethostname()}. '
                    'A monitor-ready receipt requires no duplicate action; continue current work.')
            try:
                command=['codex','queue','--thread',manifest['thread_id'],'--message',message]
                result=subprocess.run(command,
                                      capture_output=True,text=True,check=True,timeout=30)
                receipt.update(delivery='queued',receipt=result.stdout.strip(),queued_utc=datetime.now(timezone.utc).isoformat())
                receipt.pop('error',None)
            except (OSError,subprocess.SubprocessError) as error:
                receipt['error']=str(error)
            save(path,state)
        downstream_done=(args.phase!='production' or status!='COMPLETED' or (args.run/'publication_verified.json').exists())
        if state.get('production_error'):downstream_done=False
        if status in TERMINAL and receipt['delivery']=='queued' and downstream_done:
            break
        time.sleep(30)


if __name__=='__main__':
    main()
