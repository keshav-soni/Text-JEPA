"""Verify and publish fixed-update training logs, probes, and loss curves."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publish_training_pilot as pilot


def load_run(run):
    manifest = json.loads((run/'run.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    assert summary['complete'] and summary['training_only'] and not summary['held_out']
    assert not manifest['sigreg_batch_scaling'] and not summary['sigreg_batch_scaling']
    assert manifest['sigreg_weight'] >= 1
    trial = pilot.read_jsonl(run/'trials.jsonl')[0]
    steps = pilot.read_jsonl(run/'steps.jsonl')
    assert trial['steps'] == manifest['updates'] == len(steps)
    assert [s['step'] for s in steps] == list(range(manifest['updates']))
    assert trial['windows'] == manifest['updates']*manifest['batch_size']
    assert (run/'checkpoints/latest.pt').is_file()
    for step in steps:
        assert all(math.isfinite(v) for v in step.values() if isinstance(v, (float, int)))
        assert math.isclose(step['train/total_loss'], step['train/pred_loss'] + manifest['sigreg_weight']*step['train/sigreg_loss'], rel_tol=1e-5, abs_tol=1e-6)
    trial['display_scope'] = 'Full training corpus'
    rows = pilot.csv_records(trial, steps, json.loads((run/'baseline.json').read_text()))
    # Reuse the probe schema for intermediate checkpoints without fabricating training steps.
    probes = pilot.read_jsonl(run/'probes.jsonl')
    assert [p['optimizer_step'] for p in probes] == list(range(100, manifest['updates']+1, 100))
    for probe in probes[:-1]:
        temporary = dict(trial, steps=probe['optimizer_step'], windows=probe['processed_windows'], probe=probe['probe'])
        record = pilot.csv_records(temporary, [], json.loads((run/'baseline.json').read_text()))[-1]
        record['record_type'] = 'probe_checkpoint'
        record = {key:value for key,value in record.items() if not key.startswith('trial_') or key == 'trial_id'}
        rows.append(record)
    applied = {s['step']+1:s for s in steps}
    for row in rows:
        if row['record_type'] == 'train_step':
            source = applied[row['optimizer_step']]
            for name in ['applied_learning_rate', 'peak_allocated_gib', 'peak_reserved_gib']:
                row[name] = source[name]
    return manifest, trial, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, nargs='+', required=True)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--no-run-receipt', action='store_true',
                        help='Render to a separate destination without changing the source publication receipt')
    parser.add_argument('--plot-sigreg-weights', type=float, nargs='+',
                        help='Filter plotted candidates only; preserve every supplied run in CSV and report')
    args = parser.parse_args()
    assert args.experiment.replace('_','').replace('-','').isalnum()
    runs = [p.resolve() for p in args.run_dir]
    loaded = [load_run(run) for run in runs]
    scopes={m.get('sigreg_scope','initial_only') for m,_,_ in loaded}
    assert len(scopes)==1, 'Publish different SIGReg scopes as separate experiments'
    scope=next(iter(scopes))
    averaged=scope=='initial_and_future_horizon_mean'
    recipe=[]
    architectures=[]
    warmups=[]
    for run,(manifest,_,_) in zip(runs,loaded):
        selection=json.loads((run/'selection.json').read_text())
        config=json.loads((run/'config.yaml').read_text())
        model=config['model']
        state,action,hidden=model['latent_dim'],model['action_dim'],model['hidden_dim']
        description=(f"observation projection 768→1024→BatchNorm→GELU→{state}; "
                     f"action projection 768→1024→LayerNorm→GELU→{action}; "
                     f"residual next-state MLP {state+action}→{hidden}→{hidden}→{state}")
        if description not in architectures:
            architectures.append(description)
        warmups.append(config.get('warmup_updates',int(manifest['updates']*.1)))
        recipe.append(f"{selection['dataset_windows']:,} windows / {selection['population_trajectories']:,} trajectories")
    update_label='/'.join(f"{u:,}" for u in sorted({m['updates'] for m,_,_ in loaded}))
    warmup_label='/'.join(str(u) for u in sorted(set(warmups)))
    scope_note=('SIGReg independently matches the batch at each of the four encoded observation positions '
                '(initial plus horizons 1–3), then averages the discrepancies. Future encodings receive SIGReg gradients; '
                'prediction targets remain detached. Training latent diagnostics average within-horizon statistics across '
                'those four positions; probe spread/effective rank retain the initial-state diagnostic scope.'
                if averaged else 'SIGReg regularizes only initial observation embeddings.')
    plotted = loaded if args.plot_sigreg_weights is None else [item for item in loaded if item[0]['sigreg_weight'] in args.plot_sigreg_weights]
    assert plotted, 'No candidates selected for the plot'
    if args.plot_sigreg_weights is not None:
        assert {m['sigreg_weight'] for m,_,_ in plotted} == set(args.plot_sigreg_weights)
    batches=sorted({m['batch_size'] for m,_,_ in plotted})
    varying_batches=len(batches)>1
    batch_label='/'.join(map(str,batches))
    exposure_label='; '.join(f"batch {m['batch_size']}: {t['steps']:,} updates / {t['windows']:,} windows" for m,t,_ in plotted)
    folder = result_path(args.results_root, args.experiment)
    archive = args.results_root/'archive/alfworld/text-jepa'/args.experiment
    publication = archive/'publication.json'
    identity = [dict(run=str(run), created_utc=m['created_utc'], source_sha256=m['source_sha256'],
                     dataset_sha256=m['dataset_sha256']) for run,(m,_,_) in zip(runs,loaded)]
    if publication.exists():
        assert json.loads(publication.read_text())['identity'] == identity
    else:
        assert not folder.exists(), 'Choose a new experiment name'
    folder.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.is_file():
            backup=archive/'previous'/pilot.digest(path)/path.name
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():
                shutil.copy2(path,backup)
    rows = [r for _,_,items in loaded for r in items]
    for row in rows:
        row['sigreg_scope']=scope
        row['latent_diagnostic_scope']='encoded_horizon_mean' if averaged and row['record_type']=='train_step' else 'initial_state'
    fields = pilot.FIELDS + ['applied_learning_rate','peak_allocated_gib','peak_reserved_gib','sigreg_scope','latent_diagnostic_scope']
    with (folder/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if len(loaded) == 1 and args.plot_sigreg_weights is None:
        trial=dict(loaded[0][1])
        if averaged:
            trial['display_scope']='Full training corpus · SIGReg mean over encoded horizons 0–3'
        pilot.plot_candidate(folder/'convergence.png', trial, rows)
    else:
        fig, axes = plt.subplots(3 if varying_batches else 2,3,figsize=(16,13 if varying_batches else 9))
        fields_plot = [('total_loss','Total objective'),('prediction_loss','Prediction MSE sum'),
                       ('sigreg_discrepancy','SIGReg discrepancy (no B or loss weight)'),
                       ('latent_avg_std','Mean latent std'),('prediction_over_identity','Probe prediction / identity'),
                       ('latent_effective_rank','Probe effective rank')]
        xfield='optimizer_step' if varying_batches else 'processed_windows'
        specs=[(field,label,xfield) for field,label in fields_plot]
        if varying_batches:
            specs += [(field,label,'processed_windows') for field,label in fields_plot[:3]]
        for m,t,items in plotted:
            for ax,(field,label,xfield) in zip(axes.flat,specs):
                chosen = [r for r in items if field in r and (r['record_type']=='train_step' if field in ['total_loss','prediction_loss','sigreg_discrepancy','latent_avg_std'] else r['record_type'].startswith('probe'))]
                chosen.sort(key=lambda r:r['optimizer_step'])
                is_probe=field in ['prediction_over_identity','latent_effective_rank']
                line_label=f"Batch {m['batch_size']} · SIGReg {m['sigreg_weight']:g}" if varying_batches else f"SIGReg {m['sigreg_weight']:g}"
                ax.plot([r[xfield] for r in chosen],[r[field] for r in chosen],
                        marker='o' if is_probe else None, markersize=3,
                        label=line_label)
                ax.set(xlabel='Optimizer updates' if xfield=='optimizer_step' else 'Training windows processed',ylabel=label)
                if field == 'prediction_over_identity':
                    ax.set_yscale('log')
                    ax.set_ylabel(label+' (log scale)')
                ax.grid(alpha=.2)
                ax.legend()
        axes[1,1].axhline(1,color='gray',linestyle='--',linewidth=1)
        fig.suptitle(f'Full ALFWorld training corpus · batch {batch_label} · LR 1e-3 · unscaled SIGReg · seed 42\n{exposure_label}')
        footer='Equal updates use different window exposures; bottom row also compares by processed windows.' if varying_batches else 'Total objectives use different SIGReg weights.'
        fig.text(.5,.008,'Unsmoothed training measurements; markers identify fixed training-pool probes. '+footer,
                 ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.035,1,.95))
        fig.savefig(folder/'convergence.png',dpi=180,bbox_inches='tight')
        plt.close(fig)
    table=[]
    for run,(m,t,_) in zip(runs,loaded):
        p=t['probe']
        table.append(f"| {m['sigreg_weight']:g} | {m['batch_size']} | {t['steps']:,} | {t['windows']:,} | {p['prediction_over_identity']:.4f} | {p['latent_avg_std']:.4f} | {p['effective_rank']:.2f} | {100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1):.2f}% |")
    sources='\n'.join(f'- [Job {m["job_id"]}: logs and checkpoints]({run})' for run,(m,_,_) in zip(runs,loaded))
    (folder/'README.md').write_text(f'''# Text-JEPA: {update_label}-update SIGReg training

Completed full-corpus training: batches {', '.join(str(b) for b in sorted({m['batch_size'] for m,_,_ in loaded}))}, peak LR 1e-3, SIGReg weights {', '.join(str(w) for w in sorted({m['sigreg_weight'] for m,_,_ in loaded}))}, seed 42. Exposure: {exposure_label}. Corpus per supplied run: {'; '.join(recipe)}. Candidates shuffle all real ALFWorld K=3 windows in each epoch and drop the final incomplete batch. All trajectories belong to official training episodes; real no-op transitions are retained. No validation/test data or held-out split. Equal updates with different batch sizes do not imply equal data exposure.

Frozen RoBERTa-base; learned attention pooling; {'; '.join(architectures)}; detached targets, no EMA. AdamW, weight decay .01, clip norm 1.0, {warmup_label}-update linear warmup followed by cosine decay. FP32. Text budget 510 (512 with special tokens), action budget 32. SIGReg uses 1,024 random projections and 17 knots, with **no batch multiplier**. Raw discrepancy and its weighted contribution are separate CSV columns.

{scope_note}

![Loss curves](convergence.png)

[All per-step and probe metrics](metrics.csv). Curves are unsmoothed. Training-probe rows use the same 64 training windows in evaluation mode at initialization and every 100 updates. Probe losses, latent spread/rank, identity ratios, and action scrambling are training diagnostics, not held-out generalization. Learned target geometry differs across runs; avoid selecting on raw MSE or total objective alone. Checkpoints include trainable heads/predictor, optimizer, scheduler, RNG state and frozen-backbone reference; they are saved every 100 updates, with rolling restart checkpoints every 25 updates.

The figure displays SIGReg weights {', '.join(f"{m['sigreg_weight']:g}" for m,_,_ in plotted)}. The CSV and score table preserve every supplied candidate, including any hidden from the figure.

| SIGReg weight | Batch | Updates | Windows processed | Prediction / identity ↓ | Latent std | Effective rank | Action scrambling penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+ '\n\n'+sources+'\n')
    # Independently reread the serialized CSV and rendered PNG before recording verification.
    exported=list(csv.DictReader((folder/'metrics.csv').open()))
    assert len(exported)==len(rows)
    for row, source in zip(exported,rows):
        for field,value in source.items():
            assert row[field]==str(value)
    with Image.open(folder/'convergence.png') as img:
        img.verify()
    verification=dict(verified_utc=datetime.now(timezone.utc).isoformat(),csv_rows=len(rows),
                      row_counts=dict(Counter(r['record_type'] for r in rows)),
                      numeric_values_match_logs=True,png_decoded=True,sigreg_batch_scaling=False)
    (archive/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    published={str(p.relative_to(args.results_root)):pilot.digest(p) for p in folder.iterdir() if p.is_file()}
    record=dict(identity=identity, published_sha256=published,
                sigreg_scope=scope,
                plotted_sigreg_weights=[m['sigreg_weight'] for m,_,_ in plotted],
                plotted_batch_sizes=batches,
                comparison_axes=['optimizer_step','processed_windows'] if varying_batches else ['processed_windows'],
                source_sha256={str(run):{name:pilot.digest(run/name) for name in ['config.yaml','summary.json','steps.jsonl','probes.jsonl','baseline.json','trials.jsonl','training_ids.json']} for run in runs})
    publication.write_text(json.dumps(record,indent=2)+'\n')
    index=args.results_root/'README.md'
    text=index.read_text()
    entry=f'- [ALFWorld / Text-JEPA: {args.experiment}](alfworld/text-jepa/{result_relative_path(args.experiment)}/README.md) — full-corpus, {update_label} updates per setting.\n'
    if entry not in text:
        index.write_text(text+entry)
    if averaged and len(runs)==1 and not args.no_run_receipt:
        (runs[0]/'publication_verified.json').write_text(json.dumps(dict(
            verified=True,experiment=args.experiment,results=str(folder),sigreg_scope=scope,
            csv_rows=len(rows),png_decoded=True,all_metrics_match_source_logs=True),indent=2)+'\n')
    print(json.dumps(dict(results=str(folder),verification=verification)))


if __name__=='__main__':
    main()
