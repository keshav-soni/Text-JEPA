"""Verify checkpoint readouts and publish accuracy against world-model training exposure."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
from collections import defaultdict
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from state_probe_common import digest,records,save
from state_probe_baselines import baseline_csv_rows
from probe_dynamics_common import STEPS,WEIGHTS,point_id,exposure,expected_grid
from publish_state_probes import independently_score

PROJECT=Path('/projects/bgzj/Text-JEPA')
TARGETS=['holding_anything','current_receptacle_types']
SCALARS=['accuracy','exact_match_accuracy','balanced_accuracy','macro_f1','micro_f1']


def verify_point(point,cache,candidate,examples,train,canonical):
    metrics=[row for row in json.loads((point/'probe_metrics.json').read_text()) if row['candidate']==candidate]
    assert len(metrics)==6
    summary=json.loads((cache/'summary.json').read_text())
    assert summary['complete'] and summary['examples_sha256']==digest(cache/'examples.jsonl')
    pieces=[]
    for name,sha in sorted(summary['shards'].items()):
        assert digest(cache/name)==sha
        with np.load(cache/name) as values:pieces.append(values[candidate])
    x=np.concatenate(pieces)
    assert x.shape==(len(examples),64) and np.isfinite(x).all()
    with (point/'predictions.csv').open() as stream:
        rows=[row for row in csv.DictReader(stream) if row['candidate']==candidate]
    assert len(rows)==2*len(examples)
    for target in TARGETS:
        stem=candidate+'__'+target
        with np.load(point/'probes'/(stem+'.npz')) as model:
            vocabulary=model['vocabulary'].tolist();w=model['weight'];b=model['bias']
            assert vocabulary==canonical[target]['vocabulary']
            np.testing.assert_allclose(model['feature_mean'],x[train].astype(np.float64).mean(axis=0),rtol=0,atol=1e-12)
            np.testing.assert_allclose(model['feature_std'],np.maximum(x[train].astype(np.float64).std(axis=0),1e-8),rtol=0,atol=1e-12)
            normalized=(x-model['feature_mean'])/model['feature_std'];logits=normalized@w.T+b
        y=canonical[target]['y'];predicted=logits>=0
        with np.load(point/'probes'/(stem+'_predictions.npz')) as saved:
            np.testing.assert_array_equal(saved['y'],y)
            np.testing.assert_allclose(saved['logits'],logits,rtol=1e-12,atol=1e-12)
        selected=[row for row in rows if row['probe']==target]
        assert len(selected)==len(examples)
        for row,meta,true,guess in zip(selected,examples,y,predicted):
            assert row['trajectory_id']==meta['trajectory_id'] and int(row['timestep'])==meta['timestep'] and row['split']==meta['split']
            assert json.loads(row['true_label'])==[label for label,keep in zip(vocabulary,true) if keep]
            assert json.loads(row['predicted_label'])==[label for label,keep in zip(vocabulary,guess) if keep]
        mean_bce=np.mean(np.logaddexp(0,logits[train])-y[train]*logits[train],axis=0).sum()
        penalty=.0005*np.square(w).sum()
        for metric in [row for row in metrics if row['probe']==target]:
            mask=train if metric['split'].startswith('probe_train') else ~train
            if metric['split'].endswith('_at_receptacle'):mask=mask&y.any(axis=1)
            scores=independently_score(y[mask],predicted[mask])
            assert int(mask.sum())==metric['n']
            for key,value in scores.items():np.testing.assert_allclose(metric[key],value,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose([metric['final_prediction_loss'],metric['final_l2_loss'],metric['final_total_loss']],
                [mean_bce,penalty,mean_bce+penalty],rtol=1e-9,atol=1e-9)
    return metrics


def gather(run,manifest):
    prior=Path(manifest['prior_run']);examples=records(prior/'features/examples.jsonl')
    assert digest(prior/'split.json')==manifest['split_sha256']
    assert digest(prior/'features/examples.jsonl')==manifest['examples_sha256']
    assert records(run/'features/examples.jsonl')==examples
    split=json.loads((prior/'split.json').read_text())
    assert split['counts']=={'probe_train':2842,'probe_eval':711}
    assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    train=np.array([row['split']=='probe_train' for row in examples])
    canonical={}
    for target in TARGETS:
        stem='sigreg_10__'+target
        with np.load(prior/'probes'/(stem+'.npz')) as values:vocabulary=values['vocabulary'].tolist()
        with np.load(prior/'probes'/(stem+'_predictions.npz')) as values:y=values['y']
        for meta,truth in zip(examples,y):
            kinds=(['holding_anything'] if meta[target] else []) if target=='holding_anything' else meta[target]
            assert [label for label,keep in zip(vocabulary,truth) if keep]==kinds
        canonical[target]=dict(vocabulary=vocabulary,y=y)
    known={};metrics=[];rows=[]
    for weight in WEIGHTS:
        for step in STEPS:
            unique=point_id(weight,step)
            point=prior if step==1000 else run/'points'/unique
            raw_candidate=f'sigreg_{weight}' if step==1000 else unique
            cache=prior/'features' if step==1000 else run/'features'
            if unique not in known:known[unique]=verify_point(point,cache,raw_candidate,examples,train,canonical)
            metadata=dict(candidate=f'sigreg_{weight}',sigreg_weight=weight,point_id=unique,
                **exposure(step,manifest['window_population']),encoder_batch_size=64,sigreg_batch_scaling=False,
                fit_run=str(point),source_candidate=raw_candidate,reused_final=step==1000,shared_initialization=step==0,
                initialization='reconstructed_seed42' if step==0 else 'saved_training_checkpoint')
            for original in known[unique]:
                metric=dict(original,**{k:v for k,v in metadata.items() if k!='candidate'})
                metric['candidate']=metadata['candidate'];metrics.append(metric)
                common={key:metric[key] for key in ['probe','split','scope','n']}
                rows.append(dict(metadata,**common,record_type='probe_score',probe_optimizer_step=metric['optimizer_step'],
                    **{key:metric[key] for key in SCALARS},final_total_loss=metric['final_total_loss'],
                    final_prediction_loss=metric['final_prediction_loss'],final_l2_loss=metric['final_l2_loss'],max_gradient=metric['max_gradient']))
                for i,label in enumerate(metric['vocabulary']):
                    rows.append(dict(metadata,**common,record_type='probe_type_score',label=label,
                        positive_support=metric['per_label_positive_support'][i],negative_support=metric['per_label_negative_support'][i],
                        tp=metric['per_label_tp'][i],tn=metric['per_label_tn'][i],fp=metric['per_label_fp'][i],fn=metric['per_label_fn'][i],
                        accuracy=metric['per_label_accuracy'][i],balanced_accuracy=metric['per_label_balanced_accuracy'][i],
                        f1=metric['per_label_f1'][i],precision=metric['per_label_precision'][i],recall=metric['per_label_recall'][i]))
            for target in TARGETS:
                log=json.loads((point/'probes'/(raw_candidate+'__'+target+'_optimization.json')).read_text())
                for observation in log['history']:
                    row=dict(observation);row['probe_optimizer_step']=row.pop('optimizer_step')
                    rows.append(dict(metadata,**row,probe=target,split='probe_train',scope='training_corpus',record_type='probe_optimizer'))
                for observation in log['closures']:
                    rows.append(dict(metadata,**observation,probe=target,split='probe_train',scope='training_corpus',record_type='probe_loss_evaluation'))
    assert {(row['sigreg_weight'],row['encoder_optimizer_step']) for row in metrics}==expected_grid()
    assert len(metrics)==90 and len(known)==13
    init=json.loads((run/'initialization_validation.json').read_text());assert init['verified']
    assert digest(run/'reconstructed_initial.pt')==init['weights_sha256']
    rows.append(dict(record_type='initialization_verification',candidate='shared',shared_initialization=True,
                     encoder_optimizer_step=0,encoder_processed_windows=0,effective_data_epochs=0.,
                     split='original_fixed_64_window_training_diagnostic',scope='initialization_validation',
                     **{key:init['actual'][key] for key in ['latent_avg_std','latent_min_std','latent_mean_norm','effective_rank']}))
    feature=json.loads((run/'features/summary.json').read_text())
    rows.append(dict(record_type='feature_extraction',candidate='shared',scope='all_new_points',shared_measurement=True,
                     elapsed_seconds=feature['extraction_seconds'],peak_allocated_gib=feature['peak_allocated_gib'],gpu=feature['gpu']))
    preflight=json.loads((run/'features/preflight_summary.json').read_text())
    rows.append(dict(record_type='feature_extraction_preflight',candidate='shared',scope='first_512_states_all_new_points',shared_measurement=True,
                     elapsed_seconds=preflight['extraction_seconds'],peak_allocated_gib=preflight['peak_allocated_gib'],gpu=preflight['gpu']))
    assert digest(prior/'constant_random_baselines.json')==manifest['baseline_accuracy_sha256']
    baselines=json.loads((prior/'constant_random_baselines.json').read_text());rows+=baseline_csv_rows(baselines)
    verification=dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),unique_feature_points=13,
        newly_fitted_unique_points=10,displayed_points=15,score_rows=90,predictions_recomputed=True,
        fitting_normalization_only=True,game_overlap=0,fit_trajectories=2842,eval_trajectories=711,
        step_zero_reconstructed_and_validated=True,original_final_results_reused=True,
        encoder_training_unchanged=True,official_validation_test_used=False)
    return metrics,rows,baselines,verification


def baseline(baselines,target,split,name,field):
    return next(row[field] for row in baselines['scores'] if row['probe']==target and row['split']==split and row['baseline']==name)


def publish(run,manifest,metrics,rows,baselines,verification,weights,experiment):
    root=PROJECT/'results';folder=result_path(root, experiment);archive=root/'archive/alfworld/text-jepa'/experiment
    identity=dict(run=str(run),created_utc=manifest['created_utc'],prior_run=manifest['prior_run'],
        dataset_sha256=manifest['dataset_sha256'],split_sha256=manifest['split_sha256'],steps=list(STEPS),weights=list(weights))
    if (archive/'publication.json').exists():assert json.loads((archive/'publication.json').read_text())['identity']==identity
    else:assert not folder.exists(),'Choose a new dynamics experiment identity'
    folder.mkdir(parents=True,exist_ok=True);archive.mkdir(parents=True,exist_ok=True)
    selected=[row for row in rows if row.get('sigreg_weight') in weights or row['candidate'] in ['shared','state_independent']]
    fields=sorted({key for row in selected for key in row})
    with (folder/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(selected)
    specs=[('holding_anything','probe_eval','accuracy','Holding anything: accuracy'),
           ('holding_anything','probe_eval','balanced_accuracy','Holding anything: balanced accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','balanced_accuracy','Location: mean balanced accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','exact_match_accuracy','Location: exact-set accuracy'),
           ('current_receptacle_types','probe_eval_at_receptacle','macro_f1','Location: macro positive F1'),
           ('current_receptacle_types','probe_eval_at_receptacle','accuracy','Location: per-output accuracy')]
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    for ax,(target,split,field,title) in zip(axes.flat,specs):
        for weight in weights:
            series=sorted([r for r in metrics if r['sigreg_weight']==weight and r['probe']==target and r['split']==split],key=lambda r:r['encoder_optimizer_step'])
            assert [r['encoder_optimizer_step'] for r in series]==list(STEPS)
            ax.plot([r['effective_data_epochs'] for r in series],[100*r[field] for r in series],marker='o',label=f'SIGReg {weight}')
        if field in ['accuracy','balanced_accuracy']:
            value=baseline(baselines,target,split,'constant_majority_bits',field)
            ax.axhline(100*value,color='black',linestyle='--',linewidth=1,label='Training-majority constant')
            if field=='accuracy':
                random_value=baseline(baselines,target,split,'training_prior_independent_random',field)
                ax.axhline(100*random_value,color='gray',linestyle=':',label='Training-frequency random (expected)')
        elif field=='exact_match_accuracy':
            ax.axhline(100*baseline(baselines,target,split,'constant_modal_set',field),color='black',linestyle='--',label='Training-modal constant set')
            ax.axhline(100*baseline(baselines,target,split,'training_set_random',field),color='gray',linestyle=':',label='Training-set random (expected)')
        else:
            ax.axhline(100*baseline(baselines,target,split,'constant_all_yes',field),color='black',linestyle='--',label='Always-Yes constant')
        ax.set(xlabel='World-model effective training epochs\n(processed windows / 18,042)',ylabel='Percent',title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
        secondary=ax.secondary_xaxis('top',functions=(lambda e:e*18042/64,lambda s:s*64/18042))
        secondary.set_xticks(list(STEPS));secondary.set_xlabel('World-model optimizer updates')
    fig.suptitle('Linear state-probe performance during world-model training\nFrozen batch-64 encoders; fixed 80/20 training-trajectory split; step zero is a shared reconstructed initialization',fontsize=14)
    fig.text(.5,.012,'Markers are the five measured checkpoints; connecting lines are visual guides. Location panels use the 5,044 evaluation states at receptacles.\nStep 0: random observation head over pretrained frozen RoBERTa. Fresh readouts at each new checkpoint; completed step-1000 readouts reused.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.92));fig.savefig(folder/'convergence.png',dpi=160);plt.close(fig)
    table=[]
    lookup={(r['sigreg_weight'],r['encoder_optimizer_step'],r['probe'],r['split']):r for r in metrics}
    for weight in weights:
        for step in STEPS:
            h=lookup[(weight,step,'holding_anything','probe_eval')]
            l=lookup[(weight,step,'current_receptacle_types','probe_eval_at_receptacle')]
            table.append(f"| {weight} | {step} | {h['encoder_processed_windows']:,} | {h['effective_data_epochs']:.3f} | {h['accuracy']:.2%} | {l['balanced_accuracy']:.2%} | {l['exact_match_accuracy']:.2%} | {l['macro_f1']:.2%} |")
    interpretation=[]
    for weight in weights:
        h0=lookup[(weight,0,'holding_anything','probe_eval')]['accuracy']
        h1=lookup[(weight,1000,'holding_anything','probe_eval')]['accuracy']
        l0=lookup[(weight,0,'current_receptacle_types','probe_eval_at_receptacle')]['macro_f1']
        l1=lookup[(weight,1000,'current_receptacle_types','probe_eval_at_receptacle')]['macro_f1']
        location_points=[lookup[(weight,step,'current_receptacle_types','probe_eval_at_receptacle')] for step in STEPS]
        peak=max(location_points,key=lambda row:row['macro_f1'])
        interpretation.append(f"- SIGReg {weight}: holding accuracy **{h0:.2%} → {h1:.2%}** ({100*(h1-h0):+.2f} percentage points); location macro positive F1 **{l0:.2%} → {l1:.2%}** ({100*(l1-l0):+.2f} points). Highest observed location F1 among the five checkpoints: {peak['macro_f1']:.2%} at update {peak['encoder_optimizer_step']}.")
    prior=Path(manifest['prior_run'])
    links='\n'.join(f"- [SIGReg {weight}: original training source/checkpoints]({json.loads((prior/'run.json').read_text())['candidates'][f'sigreg_{weight}']['training_run']})" for weight in weights)
    (folder/'README.md').write_text(f'''# State-probe performance over world-model training

Frozen batch-64 Text-JEPA encoders at **0, 100, 300, 600 and 1,000 updates**, for SIGReg weights **{', '.join(map(str,weights))}**, LR 1e-3, seed 42, original warmup/cosine schedule and no SIGReg batch multiplier. No new world-model training. This is a new companion experiment to the [completed final-checkpoint comparison](../{manifest['parent_experiment']}/README.md); that experiment retains its identity and scores.

Use the existing labels and fixed game-disjoint **2,842/711 training-trajectory split**, with **22,946 fitting / 5,755 evaluation states**. The 27 independent location labels mark all co-located types true, and all false away from receptacles. Location headline scores use **5,044 evaluation states at receptacles**. No official validation/test episodes; the encoder was trained on this full training corpus. This evaluates readout generalization within that corpus, not world-model generalization to unseen games.

Step 0 was **reconstructed**, not loaded from a saved training checkpoint: seed 42, the original model constructor/source, original CUDA runtime and pretrained RoBERTa. Recorded original initialization diagnostics match within rtol 5e-4 / atol 1e-7. All three training configurations have identical initialization recipes and original diagnostics, so one reconstructed observation head and its two fitted probes are shared across the three curves. RoBERTa is pretrained and frozen; this baseline randomizes the observation projection head. Initial BatchNorm running statistics are the constructor defaults, with no recalibration. See the [reconstruction validation]({run}/initialization_validation.json).

Each new checkpoint gets a **fresh** independent sigmoid linear readout: fitting-only standardization, per-output mean binary cross-entropy summed over outputs plus `0.5 × 0.001 × sum(W²)`, unpenalized biases, CPU float64 L-BFGS with strong-Wolfe search, nominal 300 iterations checked between calls of up to five iterations, threshold 0.5. This is the unchanged prior probe recipe; no evaluation-based fitting or hyperparameter selection. All encoders are in evaluation mode with their saved BatchNorm statistics and are frozen. The original **1,000-update** features, readout weights, predictions and scores are reused exactly. Input formatting/tokenization is checked against every prior token hash; preflight also reproduces the prior final-checkpoint features on the first 512 states.

**Epochs** on the figure are effective corpus passes: `updates × 64 / 18,042` training windows, reaching approximately **3.55** at 1,000 updates. The sampler drops incomplete batches, so its shuffled epochs contain 281 updates; `sampler_epochs` is separately retained in the CSV. This exposure axis is not the readout optimizer iteration count.

| Encoder SIGReg | Updates | Processed windows | Effective epochs | Holding accuracy | Location balanced accuracy | Location exact-set accuracy | Location macro positive F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

**Observed training dynamics**

'''+ '\n'.join(interpretation)+f'''

The zero-update representation already contains pretrained RoBERTa information. Changes relative to it measure linear accessibility under the fixed supervised readout recipe. A lower probe score does not establish that all information about the variable is absent or predict downstream control performance. The observed checkpoint maximum is descriptive; no readout hyperparameter or checkpoint was selected using evaluation scores.

Holding's fitting-selected constant predicts No: **53.15%** evaluation accuracy; fair random expectation **50.00%**, training-frequency random expectation **50.19%**. Location's all-false constant gives **96.10% per-output accuracy** at receptacles, illustrating negative-label imbalance. The best fitting-selected constant full set (fridge alone) gives **9.30% exact-set accuracy**; training-set random gives **5.75%** expected exact-set accuracy. Balanced accuracy for constant/random outputs is **50%**. The figure and CSV include appropriate constant/random references. Random F1 expectations are not approximated by ratios of expected counts.

![Held-out state-probe performance against world-model training](convergence.png)

[Metrics CSV](metrics.csv) retains all recorded readout optimizer/loss evaluations, score and per-type confusion-count rows, checkpoint identities, world-model updates/windows/epochs, readout optimizer iterations, and measured feature-extraction/initialization diagnostics. Step-zero measurements repeated across configurations are explicitly tagged shared. The figure shows held-out probe scores rather than world-model objectives; the [original training logs/checkpoints]({prior}/run.json) and raw readout loss records remain linked below.

The five points describe linear accessibility under a fixed readout recipe. Current textual cues, short successful demonstrations, type co-location and a single encoder seed/split limit interpretation. High per-output accuracy can follow from predicting negatives; use exact-set accuracy, balanced accuracy and positive F1 together. Readout standardization makes initial small-magnitude features comparable; readout accuracy alone does not establish causal use of a state variable or rule out collapse in unmeasured directions.

- [Dynamics run, launch history, monitor PIDs/session IDs and receipts]({run}/run.json)
- [Verified state labels and fixed split]({prior}/run.json)
- [Frozen features and hashes]({run}/features) · [Per-checkpoint readout weights/predictions/loss records]({run}/points)
- [Detailed dynamics scores]({run}/dynamics_scores.json) · [Independent verification]({archive}/verification.json)
{links}

Every saved prediction, fitting normalization, binary confusion count, score and final objective was independently recomputed before publication. The complete 15-point grid, original final-score reuse, zero game overlap, CSV round-trip and decoded PNG are verified. No encoder training, data relabeling or split change was performed.
''')
    with (folder/'metrics.csv').open() as stream:exported=list(csv.DictReader(stream))
    assert len(exported)==len(selected)
    for actual,expected in zip(exported,selected):assert all(actual[k]==str(v) for k,v in expected.items())
    with Image.open(folder/'convergence.png') as im:im.verify()
    save(archive/'verification.json',dict(verification,csv_rows=len(selected),csv_values_match=True,png_decoded=True))
    save(archive/'publication.json',dict(identity=identity,published_sha256={p.name:digest(p) for p in folder.iterdir()}))
    return str(folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();run=args.run_dir.resolve();manifest=json.loads((run/'run.json').read_text())
    assert json.loads((run/'summary.json').read_text())['complete']
    metrics,rows,baselines,verification=gather(run,manifest)
    save(run/'dynamics_scores.json',metrics)
    folders=[]
    for weight in WEIGHTS:
        name=manifest['experiment'].removesuffix('10_25_50')+str(weight)
        folders.append(publish(run,manifest,metrics,rows,baselines,verification,[weight],name))
    folders.append(publish(run,manifest,metrics,rows,baselines,verification,WEIGHTS,manifest['experiment']))
    parent=result_path(PROJECT / 'results', manifest['parent_experiment'])
    link=f"\n\n[Five-checkpoint probe training dynamics: updates 0/100/300/600/1000](../{manifest['experiment']}/README.md). The final-checkpoint results above are preserved.\n"
    text=(parent/'README.md').read_text()
    if link not in text:
        archive=PROJECT/'results/archive/alfworld/text-jepa'/manifest['parent_experiment']
        backup=archive/'before_training_dynamics_link';backup.mkdir(exist_ok=True)
        if not (backup/'README.md').exists():shutil.copy2(parent/'README.md',backup/'README.md')
        (parent/'README.md').write_text(text+link)
        publication=json.loads((archive/'publication.json').read_text())
        publication['published_sha256']['README.md']=digest(parent/'README.md')
        save(archive/'publication.json',publication)
    index=PROJECT/'results/README.md';entry=f"- [ALFWorld / Text-JEPA: probe training dynamics](alfworld/text-jepa/{result_relative_path(manifest['experiment'])}/README.md) — steps 0/100/300/600/1000, SIGReg 10/25/50.\n"
    if entry not in index.read_text():index.write_text(index.read_text()+entry)
    save(run/'publication_verified.json',dict(verification,results=folders[-1],candidate_results=folders[:-1],csv_values_match=True,png_decoded=True))
    print(json.dumps(dict(results=folders,verification=verification)))


if __name__=='__main__':main()
