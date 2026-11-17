"""Publish each new weight and finish the shared comparison under one file lock."""

try:
    from results_paths import result_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path=Path(path)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def verify_checkpoint(run):
    manifest=read(run/'run.json')
    record=read(run/'checkpoint_verification.json')
    assert record['verified'] and record['completed_updates']==manifest['updates']==3000
    assert record['sampler_and_lr_schedule_verified'] and record['training_episode_isolation_verified']
    assert record['final_checkpoint_sha256']==hashlib.sha256((run/'checkpoints/latest.pt').read_bytes()).hexdigest()


def publish(run, study_file):
    run=Path(run).resolve()
    study_file=Path(study_file).resolve()
    lock=(study_file.parent/'.publication.lock').open('a')
    with lock:
        # Serialize candidate exports as well as the aggregate to preserve the shared results index.
        fcntl.flock(lock,fcntl.LOCK_EX)
        study=read(study_file)
        runs=[Path(path) for path in study['run_directories']]
        assert run in [Path(path) for path in study['new_run_directories']]
        manifest=read(run/'run.json')
        assert read(run/'summary.json')['complete']
        verify_checkpoint(run)
        root=Path(study['results_root'])
        renderer=run/'source/scripts/publish_training_run.py'
        command=[study['results_python'],'-B',str(renderer),'--run-dir',str(run),
                 '--results-root',str(root),'--experiment',manifest['experiment'],'--no-run-receipt']
        # A receipt is written below only after all work currently owed by this monitor succeeds.
        subprocess.run(command,check=True)
        candidate_verification=read(root/'archive/alfworld/text-jepa'/manifest['experiment']/'verification.json')
        ready=all((path/'summary.json').exists() and read(path/'summary.json').get('complete')
                  and (path/'checkpoint_verification.json').exists() for path in runs)
        comparison_done=False
        if ready:
            signatures=[]
            for path in runs:
                verify_checkpoint(path)
                m=read(path/'run.json')
                config=read(path/'config.yaml')
                assert m['sigreg_scope']=='initial_and_future_horizon_mean' and not m['sigreg_batch_scaling']
                signatures.append((m['dataset_sha256'],{k:v for k,v in config.items() if k!='sigreg_weight'}))
            assert all(signature==signatures[0] for signature in signatures)
            receipt=study_file.parent/'comparison_verified.json'
            if not receipt.exists():
                aggregate=[study['results_python'],'-B',str(renderer),'--run-dir',*[str(path) for path in runs],
                    '--results-root',str(root),'--experiment',study['comparison_experiment'],'--no-run-receipt']
                subprocess.run(aggregate,check=True)
                comparison=result_path(root, study['comparison_experiment'])
                archive=root/'archive/alfworld/text-jepa'/study['comparison_experiment']
                record=read(archive/'publication.json')
                assert len(record['identity'])==3 and record['plotted_sigreg_weights']==[50.0,75.0,100.0]
                rationale=('\n\n## Comparison and selection scope\n\n'
                    'The completed weight-50 reference is reused. New weights 75 and 100 each use the same expanded '
                    'corpus, seed 42, batch 64, peak LR 1e-3, 300-update warmup/cosine schedule, 3,000 updates '
                    'and 192,000 processed windows. SIGReg averages encoded horizons 0–3, with no batch multiplier. '
                    'Training diagnostics share the same fixed 64 windows.\n\n'
                    'Different SIGReg weights define different total objectives; a lower total is not a common '
                    'model-quality score. Assess prediction/identity together with latent spread, effective rank, '
                    'and action sensitivity. This training-only, single-seed comparison does not select a new weight '
                    'for semantic state readout quality: supervised probes for weights 75 and 100 have not been run. '
                    'Preserve all candidates; no winning weight is declared from total loss alone.\n')
                readme=comparison/'README.md'
                readme.write_text(readme.read_text()+rationale)
                record['published_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in comparison.iterdir() if p.is_file()}
                save(archive/'publication.json',record)
                save(receipt,dict(verified=True,comparison=str(comparison),weights=[50,75,100],
                    run_directories=[str(path) for path in runs],training_only=True,
                    completed_utc=datetime.now(timezone.utc).isoformat()))
            comparison_done=True
        save(run/'publication_verified.json',dict(verified=True,results=str(result_path(root, manifest['experiment'])),
            csv_rows=candidate_verification['csv_rows'],png_decoded=True,all_metrics_match_source_logs=True,
            global_study_file=str(study_file),comparison_published=comparison_done))
        study=read(study_file)
        study['candidate_publication']={str(path): (path/'publication_verified.json').exists() for path in runs}
        study.update(status='published' if comparison_done else 'partial_published',
                     publication_complete=comparison_done,independent_review_complete=False,
                     updated_utc=datetime.now(timezone.utc).isoformat())
        save(study_file,study)
        print(json.dumps(dict(run=str(run),candidate_verified=True,comparison_published=comparison_done)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--study-file',type=Path,required=True)
    args=parser.parse_args()
    publish(args.run_dir,args.study_file)


if __name__=='__main__':
    main()
