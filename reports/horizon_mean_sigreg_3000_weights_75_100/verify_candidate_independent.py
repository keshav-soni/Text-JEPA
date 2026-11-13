"""Independently validate saved 3,000-update metrics and reproduce their plot."""
from pathlib import Path
from datetime import datetime,timezone
import collections,csv,hashlib,json,math,random,statistics,sys

from PIL import Image
import numpy as np

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir',type=Path,required=True)
args=parser.parse_args()
run=args.run_dir.resolve()
read=lambda p:json.loads(p.read_text())
lines=lambda p:[json.loads(line) for line in p.read_text().splitlines() if line]
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=read(run/'run.json');config=read(run/'config.yaml');summary=read(run/'summary.json');trial=summary['final']
weight=m['sigreg_weight'];assert weight in (75,100)
project=Path('/projects/bgzj/Text-JEPA');folder=project/'results/alfworld/text-jepa'/m['experiment'];archive=project/'results/archive/alfworld/text-jepa'/m['experiment']
rows=list(csv.DictReader((folder/'metrics.csv').open()));steps=lines(run/'steps.jsonl');probes=lines(run/'probes.jsonl');baseline=read(run/'baseline.json')
counts=collections.Counter(row['record_type'] for row in rows)
assert counts=={'train_step':3000,'probe_initial':1,'probe_final':1,'probe_checkpoint':29}
assert m['updates']==config['updates']==summary['updates']==3000 and config['warmup_updates']==300
assert summary['complete'] and summary['processed_windows']==192000 and trial['steps']==3000 and trial['windows']==192000
assert [row['step'] for row in steps]==list(range(3000))
assert [p['optimizer_step'] for p in probes]==list(range(100,3001,100))
assert all(digest(run/'source'/name)==sha for name,sha in m['source_sha256'].items())
assert digest(m['dataset'])==m['dataset_sha256']
checkpoint=read(run/'checkpoint_verification.json')
assert checkpoint['verified'] and checkpoint['completed_updates']==3000 and checkpoint['scheduler_last_epoch']==3000
assert digest(run/'checkpoints/latest.pt')==checkpoint['final_checkpoint_sha256']
assert (run/'checkpoints/step_003000.pt').is_file()
selection=read(run/'selection.json');population=selection['dataset_windows'];batch=m['batch_size']
assert population==42078 and selection['population_trajectories']==5567 and batch==64
assert selection['training_only'] and not selection['held_out']
allowed=set(read(run/'training_ids.json'));episodes=lines(Path(m['dataset']))
assert all(ep['split']==ep['official_split']=='train' and ep['task_id'] in allowed for ep in episodes)
assert sum(max(0,len(ep['steps'])-3) for ep in episodes)==population
orders={}
for row in steps:
 step=row['step'];epoch,offset=divmod(step,population//batch)
 if epoch not in orders:
  order=list(range(population));random.Random(42+epoch).shuffle(order);orders[epoch]=order
 indices=orders[epoch][offset*batch:(offset+1)*batch]
 assert hashlib.sha256(json.dumps(indices).encode()).hexdigest()==row['batch_indices_sha256']
 lr=.001*(step/300 if step<300 else .5*(1+math.cos(math.pi*(step-300)/2700)))
 assert math.isclose(row['applied_learning_rate'],lr,abs_tol=1e-12)
 assert all(math.isfinite(value) for value in row.values() if isinstance(value,(int,float)))
 assert math.isclose(row['train/total_loss'],row['train/pred_loss']+weight*row['train/sigreg_loss'],rel_tol=1e-5,abs_tol=1e-6)
checks=0

def equal(actual,expected):
 global checks
 assert actual!='' and math.isclose(float(actual),expected,rel_tol=1e-12,abs_tol=1e-12),(actual,expected)
 checks+=1

probe_by_step={p['optimizer_step']:p['probe'] for p in probes}
for row in rows:
 assert row['trial_id']==trial['trial_id'] and row['sigreg_scope']=='initial_and_future_horizon_mean' and row['sigreg_batch_scaled']=='False'
 equal(row['batch_size'],64);equal(row['sigreg_weight'],weight);equal(row['configured_learning_rate'],.001);equal(row['seed'],42)
 step=int(row['optimizer_step']);equal(row['processed_windows'],step*64)
 if row['record_type']=='train_step':
  source=steps[step-1];assert row['latent_diagnostic_scope']=='encoded_horizon_mean' and row['scope']=='training_batch'
  equal(row['source_step_index'],source['step'])
  for out,key in [('total_loss','train/total_loss'),('prediction_loss','train/pred_loss'),('raw_sigreg_loss','train/sigreg_loss'),('sigreg_discrepancy','train/sigreg_loss'),('latent_avg_std','train/latent_avg_std'),('latent_mean_norm','train/latent_mean_norm'),('compute_seconds','compute_seconds'),('collation_seconds','collation_seconds'),('scheduler_next_learning_rate','learning_rate'),('applied_learning_rate','applied_learning_rate'),('peak_allocated_gib','peak_allocated_gib'),('peak_reserved_gib','peak_reserved_gib')]:equal(row[out],source[key])
  equal(row['compute_and_collation_seconds'],source['compute_seconds']+source['collation_seconds'])
  for k in (1,2,3):equal(row[f'prediction_horizon_{k}'],source[f'train/loss_step_{k}'])
 else:
  assert row['latent_diagnostic_scope']=='initial_state' and row['scope']=='training_pool_eval_mode'
  source=baseline if step==0 else probe_by_step[step]
  for out,key in [('prediction_loss','prediction_loss'),('raw_sigreg_loss','sigreg_loss'),('sigreg_discrepancy','sigreg_loss'),('latent_avg_std','latent_avg_std'),('latent_min_std','latent_min_std'),('latent_mean_norm','latent_mean_norm'),('latent_effective_rank','effective_rank'),('identity_prediction_loss','identity_prediction_loss'),('prediction_over_identity','prediction_over_identity')]:equal(row[out],source[key])
  for prefix,key in [('prediction','model_mse_per_step'),('identity','identity_mse_per_step'),('scramble','scramble_mse_per_step')]:
   for k,value in enumerate(source[key],1):equal(row[f'{prefix}_horizon_{k}'],value)
  equal(row['scramble_prediction_loss'],sum(source['scramble_mse_per_step']))
  equal(row['scramble_error_increase_percent'],100*(sum(source['scramble_mse_per_step'])/sum(source['model_mse_per_step'])-1))
 equal(row['weighted_sigreg_loss'],weight*float(row['raw_sigreg_loss']))
 if row['record_type']=='probe_final':
  for out,key in [('trial_seconds','trial_seconds'),('trial_median_compute_seconds','median_step_seconds'),('trial_median_collation_seconds','median_collation_seconds'),('trial_peak_allocated_gib','peak_allocated_gib'),('trial_peak_reserved_gib','peak_reserved_gib')]:equal(row[out],trial[key])
candidate_study=read(Path(m['study_file']));global_study=read(Path(candidate_study['global_study_file']))
reference=Path(global_study['reference_run']);old=read(reference/'run.json');oldconfig=read(reference/'config.yaml')
assert old['dataset_sha256']==m['dataset_sha256']
assert {k:v for k,v in oldconfig.items() if k!='sigreg_weight'}=={k:v for k,v in config.items() if k!='sigreg_weight'}
assert oldconfig['warmup_updates']/oldconfig['updates']==config['warmup_updates']/config['updates']==.1
assert read(reference/'baseline.json')==baseline
oldselection=read(reference/'selection.json')
assert {k:v for k,v in oldselection.items() if k not in ['updates','windows_per_trial']}=={k:v for k,v in selection.items() if k not in ['updates','windows_per_trial']}
for name in ['train.py','evaluate.py','models/encoders.py','models/text_jepa.py','models/predictor.py','losses/lewm_sigreg.py','losses/sigreg.py','losses/prediction_loss.py','data/dataset.py','data/tokenizer_utils.py']:assert m['source_sha256'][name]==old['source_sha256'][name]
sys.path.insert(0,str(run/'source/scripts'))
import publish_training_pilot as renderer
records=[]
for row in rows:
 converted={}
 for key,value in row.items():
  if value=='':continue
  try:converted[key]=float(value)
  except ValueError:converted[key]=value
 records.append(converted)
checkdir=run/'plot_verification';checkdir.mkdir(exist_ok=True)
plot_trial=dict(trial,display_scope='Full training corpus · SIGReg mean over encoded horizons 0–3')
captured=[];close=renderer.plt.close;renderer.plt.close=lambda fig:captured.append(fig)
try:renderer.plot_candidate(checkdir/'convergence.png',plot_trial,records)
finally:renderer.plt.close=close
fig=captured[-1];assert len(fig.axes)==8
rank=next(ax for ax in fig.axes if ax.get_title()=='Training-pool effective rank').lines[0]
expected=sorted((r for r in records if r['record_type'].startswith('probe')),key=lambda r:r['optimizer_step'])
np.testing.assert_array_equal(rank.get_ydata(),[r['latent_effective_rank'] for r in expected]);assert len(rank.get_ydata())==31
np.testing.assert_array_equal(rank.get_xdata(),[r['processed_windows'] for r in expected]);close(fig)
with Image.open(folder/'convergence.png') as actual,Image.open(checkdir/'convergence.png') as rebuilt:np.testing.assert_array_equal(np.array(actual),np.array(rebuilt))
publication=read(archive/'publication.json');assert all(digest(project/'results'/name)==sha for name,sha in publication['published_sha256'].items())
analysis={}
for label,path in [('sigreg_50',reference),(f'sigreg_{weight:g}',run)]:
 s=read(path/'summary.json');logs=lines(path/'steps.jsonl');p=s['final']['probe']
 analysis[label]=dict(run=str(path),updates=s['updates'],processed_windows=s['processed_windows'],exposure_passes=s['processed_windows']/population,
  warmup_updates=read(path/'config.yaml')['warmup_updates'],final_probe=p,
  action_scramble_penalty_percent=100*(sum(p['scramble_mse_per_step'])/sum(p['model_mse_per_step'])-1),
  last100_mean={key:statistics.mean(row['train/'+key] for row in logs[-100:]) for key in ['total_loss','pred_loss','sigreg_loss','latent_avg_std','latent_mean_norm']},
  median_compute_and_collation_seconds=statistics.median(row['compute_seconds']+row['collation_seconds'] for row in logs),
  trial_seconds=s['final']['trial_seconds'],peak_allocated_gib=s['final']['peak_allocated_gib'])
analysis['limitations']=['Training-pool diagnostics on the same fixed 64 windows; no held-out generalization or control-success evaluation.',
 'Same fresh initialization, 300-update warmup/cosine schedule and data order; only the SIGReg weight differs.',
 'Learned target geometry differs; lower MSE/ratio alone does not establish improved semantic state readouts.',
 'This analysis covers training-pool diagnostics only; separate supervised readout results are linked from the experiment README when available.']
(run/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
verification=dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),csv_rows=len(rows),row_counts=dict(counts),
 numeric_field_checks=checks,all_csv_scores_match_source_logs=True,all_3000_step_samplers_and_learning_rates_verified=True,
 complete_exposure_192000_windows=True,checkpoint_digest_matches_verification=True,source_and_data_hashes_verified=True,
 initial_diagnostics_and_probe_windows_match_reference=True,reference_recipe_matches_except_sigreg_weight=True,
 rank_plot_points_match_csv=True,rank_probe_points=31,independent_render_pixels_match_published=True,
 published_artifact_hashes_match=True,rendered_convergence_visually_inspected=False)
(archive/'independent_publication_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification));print(json.dumps({k:v['final_probe']['prediction_over_identity'] for k,v in analysis.items() if k!='limitations'}))
