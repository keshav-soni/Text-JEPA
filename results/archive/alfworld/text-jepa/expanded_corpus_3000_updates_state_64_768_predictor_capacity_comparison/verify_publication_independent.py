"""Audit every CSV value against raw logs; reproduce saved plot pixels from CSV."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT=Path('/projects/bgzj/Text-JEPA')
STUDY=PROJECT/'reports/state_768_predictor_1024/study.json'
study=json.loads(STUDY.read_text())
runs=[Path(study['reference_run']),Path(study['new_run'])]
folders=[Path(study['candidate_results']),Path(study['comparison_results'])]
archive=Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


numeric_checks=0
configurations=[]
expected_by_label={}
labels=['State 64 · predictor 512','State 768 · predictor 1024']
for run,label in zip(runs,labels):
    manifest=json.loads((run/'run.json').read_text())
    config=json.loads((run/'config.yaml').read_text())
    configurations.append(config)
    selection=json.loads((run/'selection.json').read_text())
    steps=read_jsonl(run/'steps.jsonl')
    probes=read_jsonl(run/'probes.jsonl')
    trial=read_jsonl(run/'trials.jsonl')[0]
    summary=json.loads((run/'summary.json').read_text())
    assert summary['complete'] and summary['final']==trial
    assert len(steps)==config['updates']==3000 and [s['step'] for s in steps]==list(range(3000))
    assert [p['optimizer_step'] for p in probes]==list(range(100,3001,100))
    assert trial['probe']==probes[-1]['probe']
    assert trial['median_step_seconds']==statistics.median(s['compute_seconds'] for s in steps[3:])
    assert trial['median_collation_seconds']==statistics.median(s['collation_seconds'] for s in steps[3:])
    assert trial['peak_allocated_gib']==max(s['peak_allocated_gib'] for s in steps)
    assert trial['peak_reserved_gib']==max(s['peak_reserved_gib'] for s in steps)
    assert trial['trial_seconds']==sum(s['compute_seconds']+s['collation_seconds'] for s in steps)
    for filename,sha in manifest['source_sha256'].items():
        assert digest(run/'source'/filename)==sha
    assert digest(Path(manifest['dataset']))==manifest['dataset_sha256']
    orders={}
    expected={}
    common=dict(trial_id=trial['trial_id'],seed=42,configured_learning_rate=.001,
                batch_size=64,sigreg_weight=50.0,sigreg_batch_scaled=False,
                sigreg_scope='initial_and_future_horizon_mean')
    for s in steps:
        step=s['step']
        epoch,offset=divmod(step,selection['dataset_windows']//64)
        if epoch not in orders:
            order=list(range(selection['dataset_windows']))
            random.Random(42+epoch).shuffle(order)
            orders[epoch]=order
        indices=orders[epoch][offset*64:(offset+1)*64]
        assert hashlib.sha256(json.dumps(indices).encode()).hexdigest()==s['batch_indices_sha256']
        lr=.001*step/300 if step<300 else .001*.5*(1+math.cos(math.pi*(step-300)/2700))
        assert math.isclose(s['applied_learning_rate'],lr,abs_tol=1e-12)
        assert math.isclose(s['train/total_loss'],s['train/pred_loss']+50*s['train/sigreg_loss'],rel_tol=1e-5,abs_tol=1e-6)
        assert all(math.isfinite(v) for v in s.values() if isinstance(v,(int,float)))
        row=dict(common,record_type='train_step',scope='training_batch',optimizer_step=step+1,
                 source_step_index=step,processed_windows=(step+1)*64,
                 total_loss=s['train/total_loss'],prediction_loss=s['train/pred_loss'],
                 raw_sigreg_loss=s['train/sigreg_loss'],sigreg_discrepancy=s['train/sigreg_loss'],
                 weighted_sigreg_loss=50*s['train/sigreg_loss'],latent_avg_std=s['train/latent_avg_std'],
                 latent_mean_norm=s['train/latent_mean_norm'],compute_seconds=s['compute_seconds'],
                 collation_seconds=s['collation_seconds'],compute_and_collation_seconds=s['compute_seconds']+s['collation_seconds'],
                 scheduler_next_learning_rate=s['learning_rate'],applied_learning_rate=s['applied_learning_rate'],
                 peak_allocated_gib=s['peak_allocated_gib'],peak_reserved_gib=s['peak_reserved_gib'],
                 latent_diagnostic_scope='encoded_horizon_mean')
        row.update({f'prediction_horizon_{k}':s[f'train/loss_step_{k}'] for k in (1,2,3)})
        expected[('train_step',step+1)]=row
    all_probes=[(0,json.loads((run/'baseline.json').read_text()))]+[(p['optimizer_step'],p['probe']) for p in probes]
    for step,p in all_probes:
        kind='probe_initial' if step==0 else ('probe_final' if step==3000 else 'probe_checkpoint')
        row=dict(common,record_type=kind,scope='training_pool_eval_mode',optimizer_step=step,
                 processed_windows=step*64,prediction_loss=p['prediction_loss'],raw_sigreg_loss=p['sigreg_loss'],
                 sigreg_discrepancy=p['sigreg_loss'],weighted_sigreg_loss=50*p['sigreg_loss'],
                 latent_avg_std=p['latent_avg_std'],latent_min_std=p['latent_min_std'],
                 latent_mean_norm=p['latent_mean_norm'],latent_effective_rank=p['effective_rank'],
                 identity_prediction_loss=p['identity_prediction_loss'],prediction_over_identity=p['prediction_over_identity'],
                 scramble_prediction_loss=sum(p['scramble_mse_per_step']),
                 scramble_error_increase_percent=100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1),
                 latent_diagnostic_scope='initial_state')
        assert math.isclose(p['prediction_loss'],sum(p['model_mse_per_step']),rel_tol=1e-6)
        assert math.isclose(p['identity_prediction_loss'],sum(p['identity_mse_per_step']),rel_tol=1e-12)
        assert math.isclose(p['prediction_over_identity'],p['prediction_loss']/p['identity_prediction_loss'],rel_tol=1e-12)
        assert p['effective_rank']<=63.001
        for prefix,key in [('prediction','model_mse_per_step'),('identity','identity_mse_per_step'),('scramble','scramble_mse_per_step')]:
            row.update({f'{prefix}_horizon_{k+1}':value for k,value in enumerate(p[key])})
        if step==3000:
            row.update(trial_seconds=trial['trial_seconds'],trial_median_compute_seconds=trial['median_step_seconds'],
                trial_median_collation_seconds=trial['median_collation_seconds'],trial_peak_allocated_gib=trial['peak_allocated_gib'],
                trial_peak_reserved_gib=trial['peak_reserved_gib'])
        expected[(kind,step)]=row
    assert len(expected)==3031
    expected_by_label[label]=expected

assert {k:v for k,v in configurations[0].items() if k!='model'}=={k:v for k,v in configurations[1].items() if k!='model'}
assert json.loads((runs[0]/'selection.json').read_text())==json.loads((runs[1]/'selection.json').read_text())
for folder in folders:
    rows=list(csv.DictReader((folder/'metrics.csv').open()))
    assert len(rows)==(3031 if folder==folders[0] else 6062)
    seen=set()
    for serialized in rows:
        label=serialized.get('architecture',labels[1])
        key=(serialized['record_type'],int(serialized['optimizer_step']))
        assert (label,*key) not in seen
        seen.add((label,*key))
        expected=dict(expected_by_label[label][key])
        if 'architecture' in serialized:
            dims=configurations[labels.index(label)]['model']
            expected.update(architecture=label,state_dim=dims['latent_dim'],action_dim=dims['action_dim'],predictor_hidden_dim=dims['hidden_dim'])
        for field,value in serialized.items():
            if value=='':
                assert field not in expected
            elif isinstance(expected[field],(int,float)) and not isinstance(expected[field],bool):
                assert math.isclose(float(value),expected[field],rel_tol=1e-12,abs_tol=1e-12),(field,value,expected[field])
                numeric_checks+=1
            else:
                assert value==str(expected[field]),(field,value,expected[field])
        assert all(str(value)==serialized[field] for field,value in expected.items())

# Reproduce the candidate using the frozen renderer fed ONLY independently
# validated serialized values; reproduce the comparison without its publisher.
spec=importlib.util.spec_from_file_location('frozen_renderer',runs[1]/'source/scripts/publish_training_pilot.py')
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
rendered_matches=[]
with tempfile.TemporaryDirectory(prefix='text-jepa-capacity-audit-') as temporary:
    temporary=Path(temporary)
    rows=list(csv.DictReader((folders[0]/'metrics.csv').open()))
    for row in rows:
        for field,value in list(row.items()):
            if value and field not in ['trial_id','record_type','scope','sigreg_scope','latent_diagnostic_scope','sigreg_batch_scaled']:
                row[field]=float(value)
    trial=read_jsonl(runs[1]/'trials.jsonl')[0]
    trial['display_scope']='Full training corpus · SIGReg mean over encoded horizons 0–3'
    renderer.plot_candidate(temporary/'candidate.png',trial,rows)
    assert np.array_equal(np.asarray(Image.open(temporary/'candidate.png')),np.asarray(Image.open(folders[0]/'convergence.png')))
    rendered_matches.append('candidate')
    rows=list(csv.DictReader((folders[1]/'metrics.csv').open()))
    fig,axes=plt.subplots(2,4,figsize=(21,9))
    specs=[('total_loss','Total objective',False),('prediction_loss','Prediction MSE (dimension mean)',False),
        ('sigreg_discrepancy','SIGReg discrepancy (no B or loss weight)',False),('latent_avg_std','Training mean latent std',False),
        ('prediction_over_identity','Probe prediction / identity',True),('latent_effective_rank','Probe effective rank (ceiling 63)',True),
        ('scramble_error_increase_percent','Probe action scrambling penalty (%)',True),('cumulative_seconds','Cumulative training compute + collation (s)',False)]
    plotted_points=0
    for label in labels:
        subset=[dict(row) for row in rows if row['architecture']==label]
        elapsed=0.
        for row in subset:
            if row['record_type']=='train_step':
                elapsed+=float(row['compute_and_collation_seconds'])
                row['cumulative_seconds']=elapsed
        for ax,(field,title,probe) in zip(axes.flat,specs):
            chosen=sorted([r for r in subset if r.get(field) not in (None,'') and
                (r['record_type'].startswith('probe') if probe else r['record_type']=='train_step')],key=lambda r:int(r['optimizer_step']))
            x=[int(r['processed_windows']) for r in chosen]
            y=[float(r[field]) for r in chosen]
            line=ax.plot(x,y,label=label,marker='o' if probe else None,markersize=3)[0]
            assert np.array_equal(line.get_xdata(),x) and np.array_equal(line.get_ydata(),y)
            plotted_points+=len(x)
            ax.set(title=title,xlabel='Processed training windows')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    axes[1,0].axhline(1,color='gray',linestyle='--')
    axes[1,0].set_yscale('log')
    axes[1,1].axhline(63,color='gray',linestyle='--',label='64-example centered ceiling')
    axes[1,1].legend(fontsize=8)
    fig.suptitle('State/predictor capacity comparison · actions 64 · batch 64 · SIGReg 50 · seed 42\n'
                 '3,000 optimizer updates = 192,000 processed windows per run')
    fig.text(.5,.015,'Unsmoothed measurements. Markers: fixed 64-window training-pool diagnostics; '
             'these cannot establish full 768-dimensional rank or held-out generalization.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,.94))
    fig.savefig(temporary/'comparison.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    assert np.array_equal(np.asarray(Image.open(temporary/'comparison.png')),np.asarray(Image.open(folders[1]/'convergence.png')))
    rendered_matches.append('comparison')

checkpoint=json.loads((runs[1]/'checkpoint_verification.json').read_text())
assert digest(runs[1]/'checkpoints/latest.pt')==checkpoint['final_checkpoint_sha256']
for folder in folders:
    assert {p.name for p in folder.iterdir()}=={'README.md','metrics.csv','convergence.png'}
    publication=PROJECT/'results/archive/alfworld/text-jepa'/folder.name/'publication.json'
    hashes=json.loads(publication.read_text())['published_sha256']
    for name,sha in hashes.items():
        path=PROJECT/'results'/name if '/' in name else folder/name
        assert digest(path)==sha
record=dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),
    candidate_rows=3031,comparison_rows=6062,numeric_field_checks=numeric_checks,
    all_csv_fields_independently_checked_against_raw_logs=True,
    all_sampling_hashes_and_learning_rates_verified=True,source_and_dataset_hashes_verified=True,
    checkpoint_hash_matches_compute_node_verification=True,
    independently_reproduced_pixel_exact=rendered_matches,comparison_plot_points_verified=plotted_points,
    published_hashes_verified=True,compact_results_verified=True)
(archive/'independent_publication_verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
