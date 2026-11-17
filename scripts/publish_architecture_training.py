"""Publish a larger-state run and its matched, reused 64-dimensional baseline."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import publish_training_run as training


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-file',type=Path,required=True)
    args=parser.parse_args()
    study=json.loads(args.study_file.read_text())
    baseline,run=Path(study['reference_run']),Path(study['new_run'])
    results=Path(study['results_root'])
    configs=[json.loads((p/'config.yaml').read_text()) for p in [baseline,run]]
    assert configs[1]['model']==study['model']==dict(latent_dim=768,action_dim=64,hidden_dim=1024,use_layer_norm=True)
    assert configs[0]['model']==dict(latent_dim=64,action_dim=64,hidden_dim=512,use_layer_norm=True)
    assert {k:v for k,v in configs[0].items() if k!='model'}=={k:v for k,v in configs[1].items() if k!='model'}
    checkpoint=json.loads((run/'checkpoint_verification.json').read_text())
    assert checkpoint['verified'] and checkpoint['completed_updates']==study['updates']
    assert checkpoint['model_dimensions_verified']==study['model']
    architecture=json.loads((run/'architecture.json').read_text())
    assert architecture['total_trainable_parameters']==5123136 and architecture['backbone_frozen']
    loaded=[training.load_run(p) for p in [baseline,run]]
    assert loaded[0][0]['dataset_sha256']==loaded[1][0]['dataset_sha256']
    selections=[json.loads((p/'selection.json').read_text()) for p in [baseline,run]]
    assert selections[0]==selections[1]
    for name in ['train.py','models/predictor.py','losses/prediction_loss.py','losses/sigreg.py',
                 'losses/lewm_sigreg.py','data/dataset.py','data/tokenizer_utils.py']:
        assert loaded[0][0]['source_sha256'][name]==loaded[1][0]['source_sha256'][name]
    step_logs=[training.pilot.read_jsonl(p/'steps.jsonl') for p in [baseline,run]]
    for old,new in zip(*step_logs):
        assert old['step']==new['step']
        assert old['batch_indices_sha256']==new['batch_indices_sha256']
        assert old['applied_learning_rate']==new['applied_learning_rate']
    # The generic publisher validates every exported value. Defer the completion
    # receipt until the separate comparison has also been rendered and checked.
    subprocess.run([sys.executable,str(Path(__file__).with_name('publish_training_run.py')),
        '--run-dir',str(run),'--results-root',str(results),'--experiment',study['new_experiment'],
        '--no-run-receipt'],check=True)
    candidate=result_path(results, study['new_experiment'])
    candidate_archive=results/'archive/alfworld/text-jepa'/study['new_experiment']
    comparison=result_path(results, study['comparison_experiment'])
    archive=results/'archive/alfworld/text-jepa'/study['comparison_experiment']
    identity=[dict(run=str(p),created_utc=m['created_utc'],dataset_sha256=m['dataset_sha256'],
                   source_sha256=m['source_sha256']) for p,(m,_,_) in zip([baseline,run],loaded)]
    if (archive/'publication.json').exists():
        assert json.loads((archive/'publication.json').read_text())['identity']==identity
    else:
        assert not comparison.exists(), 'Choose a new comparison identity'
    comparison.mkdir(parents=True,exist_ok=True)
    archive.mkdir(parents=True,exist_ok=True)
    rows=[]
    labels=['State 64 · predictor 512','State 768 · predictor 1024']
    for label,config,(_,_,items) in zip(labels,configs,loaded):
        for item in items:
            rows.append(dict(item,architecture=label,state_dim=config['model']['latent_dim'],
                action_dim=config['model']['action_dim'],predictor_hidden_dim=config['model']['hidden_dim'],
                sigreg_scope='initial_and_future_horizon_mean',
                latent_diagnostic_scope='encoded_horizon_mean' if item['record_type']=='train_step' else 'initial_state'))
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (comparison/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fig,axes=plt.subplots(2,4,figsize=(21,9))
    specs=[('total_loss','Total objective',False),('prediction_loss','Prediction MSE (dimension mean)',False),
           ('sigreg_discrepancy','SIGReg discrepancy (no B or loss weight)',False),
           ('latent_avg_std','Training mean latent std',False),
           ('prediction_over_identity','Probe prediction / identity',True),
           ('latent_effective_rank','Probe effective rank (ceiling 63)',True),
           ('scramble_error_increase_percent','Probe action scrambling penalty (%)',True),
           ('cumulative_seconds','Cumulative training compute + collation (s)',False)]
    for label,(_,_,items) in zip(labels,loaded):
        elapsed=0.
        plot_rows=[]
        for row in items:
            row=dict(row)
            if row['record_type']=='train_step':
                elapsed+=row['compute_and_collation_seconds']
                row['cumulative_seconds']=elapsed
            plot_rows.append(row)
        for ax,(field,title,probe) in zip(axes.flat,specs):
            chosen=sorted([r for r in plot_rows if field in r and
                (r['record_type'].startswith('probe') if probe else r['record_type']=='train_step')],
                key=lambda r:r['optimizer_step'])
            ax.plot([r['processed_windows'] for r in chosen],[r[field] for r in chosen],
                    label=label,marker='o' if probe else None,markersize=3)
            ax.set(title=title,xlabel='Processed training windows')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    axes[1,0].axhline(1,color='gray',linestyle='--')
    axes[1,0].set_yscale('log')
    axes[1,1].axhline(63,color='gray',linestyle='--',label='64-example centered ceiling')
    axes[1,1].legend(fontsize=8)
    fig.suptitle('State/predictor capacity comparison · actions 64 · batch 64 · SIGReg 50 · seed 42\n'
                 f'{study["updates"]:,} optimizer updates = {study["updates"]*64:,} processed windows per run')
    fig.text(.5,.015,'Unsmoothed measurements. Markers: fixed 64-window training-pool diagnostics; '
             'these cannot establish full 768-dimensional rank or held-out generalization.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.94))
    fig.savefig(comparison/'convergence.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    table=[]
    for label,parameters,(m,t,_) in zip(labels,[2073280,5123136],loaded):
        p=t['probe']
        penalty=100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1)
        table.append(f'| {label} | {parameters:,} | {p["prediction_loss"]:.5f} | '
            f'{p["prediction_over_identity"]:.5f} | {p["latent_avg_std"]:.4f} | '
            f'{p["effective_rank"]:.2f} | {penalty:.2f}% | {t["median_step_seconds"]:.3f} | {t["peak_allocated_gib"]:.3f} |')
    README=f'''# State and predictor capacity comparison

Completed full training on the expanded official ALFWorld training corpus: 5,567 trajectories / 42,078 K=3 windows. Both runs use batch 64, peak LR 1e-3, SIGReg weight 50, seed 42, {study['updates']:,} updates and {study['updates']*64:,} processed windows. The completed 64-dimensional baseline is reused; its artifacts and checkpoints are preserved.

Frozen RoBERTa-base, learned attention pooling, 1,024-wide observation BatchNorm/GELU and action LayerNorm/GELU heads. The new observation output is 768-dimensional; actions remain 64-dimensional. Residual predictor: baseline 128→512→512→64; new 832→1024→1024→768. The new trainable count is 5,123,136 versus 2,073,280 (2.47×); frozen RoBERTa is unchanged.

AdamW, weight decay .01, clipping 1.0, 300-update linear warmup then cosine decay; FP32, history budget 510 (512 including special tokens), action budget 32. Prediction MSE averages over latent dimensions and sums horizons 1–3. Targets are detached, with no EMA. SIGReg averages initial/future-horizon discrepancies, with 1,024 projections and 17 knots, no batch multiplier. Original split, sampling, schedule and data hashes match. No held-out split or supervised probe fitting.

![Capacity comparison](convergence.png)

[All step and checkpoint metrics](metrics.csv). Curves are unsmoothed and use equal processed-window exposure; optimizer-step counts remain in the CSV. SIGReg panels show unweighted discrepancy, and raw/weighted SIGReg and total objectives are retained separately.

| Architecture | Trainable parameters | Probe prediction MSE | Prediction / identity ↓ | Latent std | Effective rank | Scrambling penalty | Median step (s) | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

These are single-seed training diagnostics, not held-out performance. The fixed 64-window centered effective-rank diagnostic has ceiling 63 for both architectures; it cannot establish full 768-dimensional rank. Learned target geometry changes with architecture, so lower latent MSE alone does not establish a better state representation. Changing state size and predictor width together does not isolate their individual effects; no new best architecture is selected from these diagnostics alone. Timing depends on the recorded GPU and includes different allocation/resume segments; cumulative timing excludes startup and diagnostic probes. No missing measurements are inferred.

- [New run, config, raw logs and checkpoints]({run})
- [New candidate report]({candidate}/README.md)
- [Reused baseline run]({baseline})
- [Reused baseline report]({results}/alfworld/text-jepa/{result_relative_path(baseline.name)}/README.md)
- [Verification and provenance]({archive}/verification.json)
'''
    (comparison/'README.md').write_text(README)
    candidate_readme=(candidate/'README.md').read_text()
    note=f'''\n## Architecture and matched reference

State output 768, actions 64, predictor hidden width 1024; **5,123,136 trainable parameters**, versus 2,073,280 in the reused baseline. [Architecture record]({run}/architecture.json). [Matched comparison]({comparison}/README.md).

The fixed 64-window initial-state effective-rank diagnostic has ceiling 63, even for this 768-dimensional state. These training-only diagnostics cannot establish full latent rank or held-out generalization. State size and predictor width change together, and latent target geometry differs from the baseline. No supervised readouts were fitted. [Checkpoint verification]({run}/checkpoint_verification.json); [configuration]({run}/config.yaml); [final checkpoint]({run}/checkpoints/step_{study['updates']:06d}.pt).
'''
    if '## Architecture and matched reference' not in candidate_readme:
        (candidate/'README.md').write_text(candidate_readme+note)
    exported=list(csv.DictReader((comparison/'metrics.csv').open()))
    assert len(exported)==len(rows)==2*(study['updates']+study['updates']//100+1)
    for source,serialized in zip(rows,exported):
        for key,value in source.items():
            assert serialized[key]==str(value)
    for folder in [candidate,comparison]:
        assert {p.name for p in folder.iterdir()}=={'README.md','metrics.csv','convergence.png'}
        with Image.open(folder/'convergence.png') as img:
            img.verify()
    verification=dict(verified=True,csv_rows=len(rows),all_metrics_match_source_logs=True,
        exact_data_and_sampling_match=True,exact_schedule_match=True,model_dimensions_verified=study['model'],
        candidate_and_comparison_png_decoded=True,effective_rank_sample_limit_disclosed=True,
        identity=identity,verified_utc=datetime.now(timezone.utc).isoformat())
    save(archive/'verification.json',verification)
    save(archive/'publication.json',dict(identity=identity,published_sha256={p.name:digest(p) for p in comparison.iterdir()}))
    # Include the architecture annotation in the candidate's provenance hashes.
    provenance=json.loads((candidate_archive/'publication.json').read_text())
    provenance['published_sha256']={str(p.relative_to(results)):digest(p) for p in candidate.iterdir()}
    save(candidate_archive/'publication.json',provenance)
    index=results/'README.md'
    entry=f'- [ALFWorld / Text-JEPA: {study["comparison_experiment"]}](alfworld/text-jepa/{result_relative_path(study["comparison_experiment"])}/README.md) — matched state/predictor capacity comparison.\n'
    if entry not in index.read_text():
        index.write_text(index.read_text()+entry)
    study.update(status='complete',workflow_complete=True,publication_complete=True,
        comparison_results=str(comparison),candidate_results=str(candidate),verification=str(archive/'verification.json'))
    save(args.study_file,study)
    save(run/'publication_verified.json',dict(verification,results=str(candidate),comparison=str(comparison)))
    print(json.dumps(dict(candidate=str(candidate),comparison=str(comparison),verified=True)))


if __name__=='__main__':
    main()
