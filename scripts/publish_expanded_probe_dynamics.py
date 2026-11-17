"""Add expanded-corpus checkpoint probes to the original six-panel comparison."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from state_probe_common import digest,records,save
from probe_dynamics_common import exposure,STEPS
from publish_probe_dynamics import verify_point,baseline,TARGETS,SCALARS

PROJECT=Path('/projects/bgzj/Text-JEPA')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    run=parser.parse_args().run_dir.resolve();m=json.loads((run/'run.json').read_text())
    assert json.loads((run/'summary.json').read_text())['complete']
    for path,sha in m['reused_sha256'].items():assert digest(path)==sha
    prior=Path(m['prior_run']);old=Path(m['prior_dynamics']);final=Path(m['final_probe_run'])
    assert json.loads((old/'publication_verified.json').read_text())['verified']
    assert json.loads((final/'publication_verified.json').read_text())['verified']
    examples=records(prior/'features/examples.jsonl');assert records(run/'features/examples.jsonl')==examples
    assert digest(prior/'split.json')==m['input_sha256']['split.json']
    split=json.loads((prior/'split.json').read_text());assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    train=np.array([r['split']=='probe_train' for r in examples]);canonical={}
    for target in TARGETS:
        stem='sigreg_50__'+target
        with np.load(prior/'probes'/(stem+'.npz')) as values:vocabulary=values['vocabulary'].tolist()
        with np.load(prior/'probes'/(stem+'_predictions.npz')) as values:y=values['y']
        canonical[target]=dict(vocabulary=vocabulary,y=y)
    old_scores=json.loads((old/'dynamics_scores.json').read_text())
    metrics=[dict(row,corpus='original',dataset_windows=18042) for row in old_scores]
    original_folder=PROJECT/'results/alfworld/text-jepa/linear_state_probes_holding_receptacle_training_dynamics_sigreg_10_25_50'
    rows=[dict(row,corpus='original' if row.get('sigreg_weight') else 'shared_reference',dataset_windows=18042)
          for row in csv.DictReader((original_folder/'metrics.csv').open())]
    for step in STEPS:
        key=f'expanded_sigreg_50_step_{step:06d}'
        if step==0:point=old/'points/shared_init_step_000000';cache=old/'features';candidate='shared_init_step_000000'
        elif step==1000:point=final;cache=final/'features';candidate='expanded_sigreg_50'
        else:point=run/'points'/key;cache=run/'features';candidate=key
        verified=verify_point(point,cache,candidate,examples,train,canonical)
        metadata=dict(candidate='expanded_sigreg_50',sigreg_weight=50,corpus='expanded',dataset_windows=42078,
            point_id=key,**exposure(step,42078),encoder_batch_size=64,sigreg_batch_scaling=False,
            fit_run=str(point),source_candidate=candidate,reused_initial=step==0,reused_final=step==1000,
            shared_initialization=step==0,initialization='verified_shared_seed42' if step==0 else 'saved_training_checkpoint')
        for score in verified:
            metrics.append(dict(score,**metadata))
            common={k:score[k] for k in ['probe','split','scope','n']}
            rows.append(dict(metadata,**common,record_type='probe_score',probe_optimizer_step=score['optimizer_step'],
                **{k:score[k] for k in SCALARS},final_total_loss=score['final_total_loss'],
                final_prediction_loss=score['final_prediction_loss'],final_l2_loss=score['final_l2_loss'],max_gradient=score['max_gradient']))
            for i,label in enumerate(score['vocabulary']):
                rows.append(dict(metadata,**common,record_type='probe_type_score',label=label,
                    positive_support=score['per_label_positive_support'][i],negative_support=score['per_label_negative_support'][i],
                    tp=score['per_label_tp'][i],tn=score['per_label_tn'][i],fp=score['per_label_fp'][i],fn=score['per_label_fn'][i],
                    accuracy=score['per_label_accuracy'][i],balanced_accuracy=score['per_label_balanced_accuracy'][i],
                    f1=score['per_label_f1'][i],precision=score['per_label_precision'][i],recall=score['per_label_recall'][i]))
        for target in TARGETS:
            log=json.loads((point/'probes'/(candidate+'__'+target+'_optimization.json')).read_text())
            for observation in log['history']:
                row=dict(observation);row['probe_optimizer_step']=row.pop('optimizer_step')
                rows.append(dict(metadata,**row,probe=target,split='probe_train',scope='training_corpus',record_type='probe_optimizer'))
            for observation in log['closures']:
                rows.append(dict(metadata,**observation,probe=target,split='probe_train',scope='training_corpus',record_type='probe_loss_evaluation'))
    assert len(metrics)==120
    initialization=json.loads((run/'initialization_validation.json').read_text());assert initialization['verified'] and initialization['existing_step_zero_weights_equal']
    diagnostic=initialization['actual']
    row=dict(record_type='expanded_initialization_verification',candidate='expanded_sigreg_50',corpus='expanded',
        dataset_windows=42078,encoder_optimizer_step=0,encoder_processed_windows=0,effective_data_epochs=0.,
        scope='expanded_fixed_training_pool_initialization_validation',
        **{k:diagnostic[k] for k in ['latent_avg_std','latent_min_std','latent_mean_norm','effective_rank']})
    for prefix,key in [('diagnostic_model_mse','model_mse_per_step'),('diagnostic_identity_mse','identity_mse_per_step')]:
        row.update({prefix+f'_horizon_{i+1}':value for i,value in enumerate(diagnostic[key])})
    rows.append(row)
    for name in ['preflight_summary.json','summary.json']:
        feature=json.loads((run/'features'/name).read_text())
        rows.append(dict(record_type='feature_extraction_'+name.removesuffix('.json'),candidate='shared',corpus='expanded',
            scope='three_missing_checkpoint_heads',shared_measurement=True,elapsed_seconds=feature['extraction_seconds'],
            peak_allocated_gib=feature['peak_allocated_gib'],gpu=feature['gpu']))
    baselines=json.loads((run/'constant_random_baselines.json').read_text())
    root=PROJECT/'results';folder=result_path(root, m['experiment']);archive=root/'archive/alfworld/text-jepa'/m['experiment']
    identity=dict(run=str(run),created_utc=m['created_utc'],original_dynamics=str(old),final_probes=str(final),
                  checkpoints={k:v['checkpoint_sha256'] for k,v in m['new_points'].items()},
                  reused_sha256=m['reused_sha256'],split_sha256=m['input_sha256']['split.json'])
    publication=archive/'publication.json'
    if publication.exists():assert json.loads(publication.read_text())['identity']==identity
    else:assert not folder.exists(),'Preserve existing experiment identities'
    folder.mkdir(parents=True,exist_ok=True);archive.mkdir(parents=True,exist_ok=True)
    with (folder/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted({k for row in rows for k in row}));writer.writeheader();writer.writerows(rows)
    specs=[('holding_anything','probe_eval','accuracy','Holding anything: accuracy'),
           ('holding_anything','probe_eval','balanced_accuracy','Holding anything: balanced accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','balanced_accuracy','Location: mean balanced accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','exact_match_accuracy','Location: exact-set accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','macro_f1','Location: macro positive F1'),
           ('current_receptacle_types','probe_eval_at_receptacle','accuracy','Location: per-output accuracy')]
    series=[('original',w,f'SIGReg {w} · original',color) for w,color in zip([10,25,50],['#1f77b4','#ff7f0e','#2ca02c'])]
    series.append(('expanded',50,'SIGReg 50 · expanded','#9467bd'))
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    for ax,(target,scope,field,title) in zip(axes.flat,specs):
        for corpus,weight,label,color in series:
            values=sorted([r for r in metrics if r['corpus']==corpus and r['sigreg_weight']==weight and r['probe']==target and r['split']==scope],key=lambda r:r['encoder_optimizer_step'])
            assert [r['encoder_optimizer_step'] for r in values]==list(STEPS)
            ax.plot(list(STEPS),[100*r[field] for r in values],marker='D' if corpus=='expanded' else 'o',
                    linestyle='--' if corpus=='expanded' else '-',color=color,label=label)
        if field in ['accuracy','balanced_accuracy']:
            ax.axhline(100*baseline(baselines,target,scope,'constant_majority_bits',field),color='black',linestyle='--',linewidth=1,label='Training-majority constant')
            if field=='accuracy':ax.axhline(100*baseline(baselines,target,scope,'training_prior_independent_random',field),color='gray',linestyle=':',label='Training-frequency random (expected)')
        elif field=='exact_match_accuracy':
            ax.axhline(100*baseline(baselines,target,scope,'constant_modal_set',field),color='black',linestyle='--',label='Training-modal constant set')
            ax.axhline(100*baseline(baselines,target,scope,'training_set_random',field),color='gray',linestyle=':',label='Training-set random (expected)')
        else:ax.axhline(100*baseline(baselines,target,scope,'constant_all_yes',field),color='black',linestyle='--',label='Always-Yes constant')
        ax.set(xlabel='World-model optimizer updates',ylabel='Percent',title=title);ax.set_xticks(list(STEPS));ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
        secondary=ax.secondary_xaxis('top',functions=(lambda s:s*64,lambda w:w/64));secondary.set_xlabel('World-model training windows processed')
        secondary.set_xticks([s*64 for s in STEPS])
    fig.suptitle('Linear state-probe performance during world-model training\nOriginal corpus SIGReg 10/25/50 plus expanded corpus SIGReg 50; identical states and probe split',fontsize=14)
    fig.text(.5,.01,'Markers are the five measured checkpoints; lines are visual guides. Location panels: 5,044 evaluation states at receptacles.\nAt 1,000 updates: 64,000 processed windows = 3.55 original-corpus passes or 1.52 expanded-corpus passes. Step 0 and completed step-1,000 readouts reused.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.92));fig.savefig(folder/'convergence.png',dpi=160);plt.close(fig)
    table=[]
    for corpus,weight,label,_ in series:
        for step in STEPS:
            h=next(r for r in metrics if r['corpus']==corpus and r['sigreg_weight']==weight and r['encoder_optimizer_step']==step and r['probe']=='holding_anything' and r['split']=='probe_eval')
            l=next(r for r in metrics if r['corpus']==corpus and r['sigreg_weight']==weight and r['encoder_optimizer_step']==step and r['probe']=='current_receptacle_types' and r['split']=='probe_eval_at_receptacle')
            table.append(f"| {label} | {step} | {step*64:,} | {h['effective_data_epochs']:.3f} | {h['accuracy']:.2%} | {l['balanced_accuracy']:.2%} | {l['exact_match_accuracy']:.2%} | {l['macro_f1']:.2%} |")
    (folder/'README.md').write_text(f'''# Original and expanded corpus: checkpoint linear-probe dynamics

Adds the **expanded-corpus SIGReg-50 encoder** to the existing SIGReg-10/25/50 comparison, at **0, 100, 300, 600 and 1,000 world-model updates**. The [original experiment and figure]({original_folder}/README.md) retain their original identity and values. This is a separate experiment containing all four curves, not a replacement of the original three-run collection.

![Checkpoint probe comparison](convergence.png)

The purple dashed diamond curve is the expanded-corpus run. **Both x axes use common exposure units**: optimizer updates and processed windows, with batch 64 throughout. Effective corpus passes differ: 64,000 windows / 18,042 = 3.547 original-corpus passes versus 64,000 / 42,078 = 1.521 expanded-corpus passes. The CSV retains each curve's own `dataset_windows`, `effective_data_epochs` and drop-last sampler epochs. Placing both on an unqualified epoch axis would misstate equal-update exposure.

| Encoder | Updates | Processed windows | Own-corpus effective passes | Holding accuracy | Location balanced accuracy | Location exact-set accuracy | Location macro positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

All points use the **same 28,701 labeled histories**, original game-disjoint **2,842/711 probe fitting/evaluation split**, **22,946 fitting / 5,755 evaluation states**, seed 42. Location headline panels use the same **5,044 evaluation states at receptacles**. Twenty-seven independent type labels mark every co-located type true, and all types false away from receptacles. No relabeling, split change, official validation/test games or new JEPA training. These games were seen during JEPA training; this measures held-out-readout performance within those games, not world-model generalization to unseen games.

Only updates **100, 300 and 600** needed new readouts: three frozen checkpoint heads and six fitted linear probes. The shared step-zero observation head is reconstructed under seed 42 and compared **tensor-for-tensor** with the original reconstructed initialization; diagnostics also reproduce the expanded run's saved pre-update values on its own diagnostic sample. Thus the existing step-zero readouts on the common histories are reused. The expanded [1,000-update readouts]({final}/run.json) are reused exactly. Preflight reproduces both reused endpoints' features on the first 512 common states; all tokenized input hashes match the original study.

Every checkpoint uses frozen pretrained RoBERTa and its own observation-head BatchNorm evaluation statistics. Fresh linear sigmoid readouts use fitting-only standardization, independent threshold .5, unweighted per-output mean binary cross-entropy summed across outputs plus `0.5 × .001 × sum(W²)`, unpenalized biases, CPU float64 L-BFGS with strong Wolfe and nominal 300 iterations. No evaluation-based hyperparameter selection. The original 510-token history budget / 512 model input limit is retained; action t and oracle labels never enter H_t. All original curves, baselines and final-checkpoint readouts are reused; no encoder weights are updated.

[Metrics CSV](metrics.csv) preserves all recorded readout optimizer summaries, line-search loss evaluations, aggregate/per-type scores and confusion counts, exposure identities and available feature-extraction diagnostics. Step-zero shared measurements and reused final readouts are labeled. The figure shows measured checkpoint scores, not inferred intermediate values; connecting lines are guides. Appropriate fitting-selected constant and exact-random accuracy baselines are retained. High location bit accuracy largely reflects negative-label imbalance; consider positive F1, balanced and exact-set accuracy together. Single seed/split, textual shortcuts and trajectory-mixture changes limit interpretation.

- [New run, frozen source, initialization validation and missing-checkpoint readouts]({run}).
- [Original checkpoint study]({old}); [shared labels, split and baselines]({prior}); [reused expanded final probes]({final}).
- [Initialization equality and diagnostic validation]({run}/initialization_validation.json); [independent verification]({archive}/verification.json); [full scores]({archive}/dynamics_scores.json).

The new checkpoint predictions are reconstructed from saved features and readout weights; fitting normalization, labels, per-type confusion counts and final objectives are independently rescored. Original data, checkpoints and results are preserved. No commits or pushes.
''')
    exported=list(csv.DictReader((folder/'metrics.csv').open()));assert len(exported)==len(rows)
    for actual,expected in zip(exported,rows):assert all(actual[k]==str(v) for k,v in expected.items())
    with Image.open(folder/'convergence.png') as image:image.verify()
    save(run/'dynamics_scores.json',metrics);save(archive/'dynamics_scores.json',metrics)
    verification=dict(verified=True,newly_fitted_points=3,reused_expanded_points=2,displayed_points=20,score_rows=120,
        source_original_points_preserved=True,identical_inputs_and_split=True,game_overlap=0,
        initial_head_tensor_equality_verified=True,expanded_initial_diagnostics_match=True,
        predictions_recomputed=True,fitting_normalization_only=True,readout_objectives_verified=True,
        official_validation_test_used=False,encoder_training_performed=False,csv_rows=len(rows),csv_values_match=True,png_decoded=True)
    save(archive/'verification.json',verification);save(archive/'publication.json',dict(identity=identity,published_sha256={p.name:digest(p) for p in folder.iterdir()},renderer=dict(path=str(Path(__file__).resolve()),sha256=digest(__file__))))
    save(run/'publication_verified.json',dict(verification,results=str(folder),completed_utc=datetime.now(timezone.utc).isoformat()))
    index=root/'README.md';entry=f'- [ALFWorld / Text-JEPA: original and expanded corpus checkpoint probes](alfworld/text-jepa/{result_relative_path(m["experiment"])}/README.md) — adds expanded SIGReg-50 at updates 0/100/300/600/1000.\n'
    if entry not in index.read_text():
        with index.open('a') as stream:stream.write(entry)
    print(json.dumps(dict(verified=True,results=str(folder))))


if __name__=='__main__':main()
