"""Verify frozen next-state readouts and publish matched encoder/predictor comparisons."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from state_probe_common import digest,records,save
from state_probe_baselines import baseline_suite,baseline_csv_rows
from publish_state_probes import independently_score
from next_state_probe_common import (STEPS,TARGETS,METHODS,align_transitions,load_state_features,
    load_readout,readout_logits,target_matrix,numpy_transition)

PROJECT=Path('/projects/bgzj/Text-JEPA')
SCALARS=['accuracy','exact_match_accuracy','balanced_accuracy','macro_f1','micro_f1']


def verify(run,m):
    for path,sha in m['input_sha256'].items():assert digest(path)==sha
    for path,sha in m['source_artifact_sha256'].items():assert digest(path)==sha
    prior=Path(m['prior_run']);examples=records(prior/'features/examples.jsonl')
    transitions,actions=align_transitions(records(prior/'labelled_trajectories.jsonl'),examples)
    assert records(run/'transitions.jsonl')==transitions
    current=np.array([row['current_index'] for row in transitions]);target=np.array([row['target_index'] for row in transitions])
    action_ids=np.array([row['action_index'] for row in transitions]);train=np.array([row['split']=='probe_train' for row in transitions])
    assert len(transitions)==25148 and int(train.sum())==20104 and int((~train).sum())==5044
    assert {row['task_id'] for row in transitions if row['split']=='probe_train'}.isdisjoint(
        {row['task_id'] for row in transitions if row['split']=='probe_eval'})
    unique={};largest_error=0.
    for key,point in m['points'].items():
        if point['encoder_optimizer_step']>0:assert digest(point['checkpoint'])==point['checkpoint_sha256']
        summary=json.loads((run/'predictions'/(key+'_scores.json')).read_text());assert summary['complete']
        assert digest(run/'predictions'/(key+'.npz'))==summary['predictions_sha256']
        assert digest(run/'predictions'/(key+'_transition_weights.npz'))==summary['weights_sha256']
        z=load_state_features(point)
        with np.load(run/'predictions'/(key+'.npz')) as cache:
            z_hat=cache['z_hat'];assert z_hat.shape==(len(transitions),64) and np.isfinite(z_hat).all()
            logits={name:cache[name+'_logits'] for name in TARGETS}
        checked=np.unique(np.linspace(0,len(transitions)-1,64).astype(int))
        with np.load(run/'predictions'/(key+'_transition_weights.npz')) as weights:
            rebuilt=numpy_transition(z[current[checked]],weights['action_latents'][action_ids[checked]],weights)
        np.testing.assert_allclose(z_hat[checked],rebuilt,rtol=1e-4,atol=1e-4)
        largest_error=max(largest_error,float(np.max(np.abs(z_hat[checked]-rebuilt))))
        assert len(summary['scores'])==24
        for name in TARGETS:
            probe=load_readout(point,name);vocabulary=probe['vocabulary'].tolist()
            path=Path(point['probe_dir'])/(point['probe_candidate']+'__'+name+'.npz')
            assert digest(path)==summary['frozen_probe_sha256'][name]
            y=target_matrix(examples,name,vocabulary)[target]
            if name=='current_receptacle_types':assert y.any(axis=1).all()
            changed=np.array([row['holding_changed' if name=='holding_anything' else 'location_changed'] for row in transitions])
            for method,features in [('predicted_next',z_hat),('encoded_next',z[target]),('latent_persistence',z[current])]:
                raw=readout_logits(features,probe);prediction=raw>=0
                if method=='predicted_next':np.testing.assert_allclose(raw,logits[name],rtol=1e-12,atol=1e-12)
                for split,mask in [('probe_train',train),('probe_eval',~train),('probe_train_changed',train&changed),('probe_eval_changed',~train&changed)]:
                    saved=next(row for row in summary['scores'] if row['probe']==name and row['method']==method and row['split']==split)
                    assert saved['n']==int(mask.sum())
                    rebuilt=independently_score(y[mask],prediction[mask])
                    for field,value in rebuilt.items():np.testing.assert_allclose(saved[field],value,rtol=1e-12,atol=1e-12)
                # Matched next location targets are precisely the prior at-receptacle state subset.
                if name=='current_receptacle_types' and method=='encoded_next':
                    old=json.loads((Path(point['probe_dir']).parent/'probe_metrics.json').read_text())
                    old=next(row for row in old if row['candidate']==point['probe_candidate'] and row['probe']==name and row['split']=='probe_eval_at_receptacle')
                    new=next(row for row in summary['scores'] if row['probe']==name and row['method']==method and row['split']=='probe_eval')
                    for field in SCALARS:np.testing.assert_allclose(old[field],new[field],rtol=0,atol=1e-12)
        unique[key]=summary['scores']
    metrics=[];rows=[]
    for curve,config in m['curves'].items():
        for step in sorted(int(s) for s in config['points']):
            key=config['points'][str(step)];point=m['points'][key]
            metadata=dict(candidate=curve,curve_label=config['label'],corpus=config['corpus'],sigreg_weight=config['sigreg_weight'],
                configured_training_updates=config.get('training_updates',max(int(s) for s in config['points'])),
                configured_warmup_updates=config.get('warmup_updates',max(int(s) for s in config['points'])//10),
                dataset_windows=config['dataset_windows'],encoder_optimizer_step=step,encoder_processed_windows=64*step,
                effective_data_epochs=64*step/config['dataset_windows'],point_id=key,shared_initialization=step==0,
                probe_dir=point['probe_dir'],source_probe_candidate=point['probe_candidate'])
            for saved in unique[key]:
                metric=dict(saved,**metadata);metrics.append(metric)
                row=dict(metadata,record_type='next_state_probe_score',probe=saved['probe'],method=saved['method'],split=saved['split'],
                    scope=saved['scope'],n=saved['n'],outputs=saved['outputs'],**{field:saved[field] for field in SCALARS})
                rows.append(row)
                for i,label in enumerate(saved['vocabulary']):
                    rows.append(dict(metadata,record_type='next_state_probe_type_score',probe=saved['probe'],method=saved['method'],split=saved['split'],
                        scope=saved['scope'],label=label,n=saved['n'],positive_support=saved['per_label_positive_support'][i],
                        negative_support=saved['per_label_negative_support'][i],tp=saved['per_label_tp'][i],tn=saved['per_label_tn'][i],
                        fp=saved['per_label_fp'][i],fn=saved['per_label_fn'][i],accuracy=saved['per_label_accuracy'][i],
                        balanced_accuracy=saved['per_label_balanced_accuracy'][i],f1=saved['per_label_f1'][i],
                        precision=saved['per_label_precision'][i],recall=saved['per_label_recall'][i]))
    displayed_points=sum(len(curve['points']) for curve in m['curves'].values())
    assert len(unique)==len(m['points']) and len(metrics)==displayed_points*24
    # Baseline parameters are fit only to next labels of the original probe-fitting transitions.
    baselines=[]
    first=next(iter(m['points'].values()))
    for name in TARGETS:
        vocabulary=load_readout(first,name)['vocabulary'].tolist();y=target_matrix(examples,name,vocabulary)[target]
        changed=np.array([row['holding_changed' if name=='holding_anything' else 'location_changed'] for row in transitions])
        for suffix,eligible in [('',np.ones(len(train),dtype=bool)),('_changed',changed)]:
            for split,mask in [('probe_train'+suffix,train&eligible),('probe_eval'+suffix,~train&eligible)]:
                for score in baseline_suite(y[train&eligible],y[mask]):
                    baselines.append(dict(candidate='state_independent',probe=name,split=split,scope='matched_next_state_targets',
                        vocabulary=vocabulary,fit_scope='probe_train'+suffix,fit_frames=int((train&eligible).sum()),**score))
    baseline_value=dict(selection='only next-state labels of fitting transitions, matching changed/all scope',scores=baselines)
    save(run/'next_state_baselines.json',baseline_value);rows+=baseline_csv_rows(baseline_value)
    for phase,name in [('preflight','preflight.json'),('production','summary.json')]:
        diagnostics=json.loads((run/name).read_text())
        rows.append(dict(candidate='shared',record_type='inference_diagnostic',scope=phase,
            elapsed_seconds=diagnostics['elapsed_seconds'],peak_allocated_gib=diagnostics['peak_allocated_gib'],gpu=diagnostics['gpu'],
            numpy_transition_max_abs_error=diagnostics['numpy_transition_max_abs_error'],shared_measurement=True))
    verification=dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),unique_checkpoint_points=len(unique),
        displayed_points=displayed_points,score_rows=len(metrics),transitions=25148,eval_transitions=5044,probe_weights_unchanged=True,
        probe_normalization_unchanged=True,probe_training_performed=False,world_model_training_performed=False,
        same_target_pairs_for_all_methods=True,game_overlap=0,independent_numpy_transition_sample_per_point=64,
        numpy_transition_max_abs_error=largest_error,prediction_logits_and_all_scores_recomputed=True,
        encoded_next_location_scores_equal_prior_matched_state_scores=True,official_validation_test_used=False)
    return metrics,rows,baseline_value,verification


def publish(run,m,metrics,rows,baselines,verification,curves,experiment,parents):
    root=PROJECT/'results';folder=result_path(root, experiment);archive=root/'archive/alfworld/text-jepa'/experiment
    identity=dict(run=str(run),created_utc=m['created_utc'],curves=curves,steps=list(STEPS),
        source_readout_sha256={path:sha for path,sha in m['source_artifact_sha256'].items() if '__' in Path(path).name},
        common_transitions_sha256=digest(run/'transitions.jsonl'))
    if (archive/'publication.json').exists():assert json.loads((archive/'publication.json').read_text())['identity']==identity
    else:assert not folder.exists(),'Preserve existing experiment identity'
    folder.mkdir(parents=True,exist_ok=True);archive.mkdir(parents=True,exist_ok=True)
    selected=[row for row in rows if row['candidate'] in curves or row['candidate'] in ['shared','state_independent']]
    with (folder/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted({key for row in selected for key in row}));writer.writeheader();writer.writerows(selected)
    lookup={(row['candidate'],row['encoder_optimizer_step'],row['probe'],row['method'],row['split']):row for row in metrics}
    specs=[('holding_anything','accuracy','Holding anything: accuracy'),
        ('current_receptacle_types','exact_match_accuracy','Location: exact-set accuracy'),
        ('current_receptacle_types','macro_f1','Location: macro positive F1')]
    colors=dict(original_sigreg_10='#1f77b4',original_sigreg_25='#ff7f0e',original_sigreg_50='#2ca02c',expanded_sigreg_50='#9467bd')
    same_population=len({m['curves'][curve]['dataset_windows'] for curve in curves})==1
    population=m['curves'][curves[0]]['dataset_windows']
    xx=[step*64/population if same_population else step for step in STEPS]
    fig,axes=plt.subplots(3,3,figsize=(18,15))
    for col,(probe,field,title) in enumerate(specs):
        for curve in curves:
            def values(method,split):return [100*lookup[(curve,step,probe,method,split)][field] for step in STEPS]
            predicted=np.array(values('predicted_next','probe_eval'));encoded=values('encoded_next','probe_eval')
            persistence=np.array(values('latent_persistence','probe_eval'))
            axes[0,col].plot(xx,predicted,color=colors[curve],marker='o',label=m['curves'][curve]['label'])
            axes[0,col].plot(xx,encoded,color=colors[curve],linestyle='--',alpha=.7,marker='x')
            axes[1,col].plot(xx,predicted-persistence,color=colors[curve],marker='o',label=m['curves'][curve]['label'])
            changed=np.array(values('predicted_next','probe_eval_changed'))-np.array(values('latent_persistence','probe_eval_changed'))
            axes[2,col].plot(xx,changed,color=colors[curve],marker='o',label=m['curves'][curve]['label'])
        name='constant_majority_bits' if field=='accuracy' else 'constant_modal_set' if field=='exact_match_accuracy' else 'constant_all_yes'
        value=next(row[field] for row in baselines['scores'] if row['probe']==probe and row['split']=='probe_eval' and row['baseline']==name)
        axes[0,col].axhline(100*value,color='black',linestyle=':',linewidth=1,label='Fitting-selected constant' if field!='macro_f1' else 'Always-Yes constant')
        axes[0,col].set(title=title,ylabel='Matched next-target score (%)')
        handles,labels=axes[0,col].get_legend_handles_labels()
        handles += [Line2D([0],[0],color='black',linestyle='-',label='Predicted next latent'),Line2D([0],[0],color='black',linestyle='--',label='Encoded next latent')]
        axes[0,col].legend(handles=handles,fontsize=7,loc='best')
        for row,title2 in [(1,'All transitions: gain over latent persistence'),(2,'Variable-changing transitions: gain over persistence')]:
            axes[row,col].axhline(0,color='black',linestyle=':',linewidth=1)
            axes[row,col].set(title=title2,ylabel='Predicted score − copy-current score (percentage points)')
            axes[row,col].legend(fontsize=7,loc='best')
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
            if same_population:
                ax.set_xlabel('World-model effective epochs\n(processed windows / '+f'{population:,}'+')')
                secondary=ax.secondary_xaxis('top',functions=(lambda e:e*population/64,lambda s:s*64/population))
                secondary.set_xticks(list(STEPS));secondary.set_xlabel('World-model optimizer updates')
            else:
                ax.set_xlabel('World-model optimizer updates')
                secondary=ax.secondary_xaxis('top',functions=(lambda s:s*64,lambda w:w/64))
                secondary.set_xticks([step*64 for step in STEPS]);secondary.set_xlabel('Processed training windows')
    fig.suptitle('Frozen linear probes on one-step predicted next states\nSame readout and normalization applied to predicted next, encoded next, and copied current latents',fontsize=15)
    fig.text(.5,.014,'Evaluation: 5,044 matched transitions. Changed-only subsets: 1,679 holding changes; 2,337 location-set changes.\nStep zero is reconstructed, with pretrained RoBERTa and random trainable heads/predictor. No probe or world-model fitting.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.055,1,.94));fig.savefig(folder/'convergence.png',dpi=160);plt.close(fig)
    table=[];changed_table=[]
    for curve in curves:
        label=m['curves'][curve]['label']
        for step in STEPS:
            hh=[lookup[(curve,step,'holding_anything',method,'probe_eval')]['accuracy'] for method in ['encoded_next','predicted_next','latent_persistence']]
            ll=[lookup[(curve,step,'current_receptacle_types',method,'probe_eval')]['exact_match_accuracy'] for method in ['encoded_next','predicted_next','latent_persistence']]
            table.append(f"| {label} | {step} | {step*64:,} | "+' | '.join(f'{v:.2%}' for v in hh+ll)+' |')
        values=[lookup[(curve,1000,probe,method,'probe_eval_changed')][field] for probe,field in [('holding_anything','accuracy'),('current_receptacle_types','exact_match_accuracy')] for method in ['encoded_next','predicted_next','latent_persistence']]
        changed_table.append(f'| {label} | '+' | '.join(f'{v:.2%}' for v in values)+' |')
    baseline_h=next(row for row in baselines['scores'] if row['probe']=='holding_anything' and row['split']=='probe_eval' and row['baseline']=='constant_majority_bits')
    baseline_l=next(row for row in baselines['scores'] if row['probe']=='current_receptacle_types' and row['split']=='probe_eval' and row['baseline']=='constant_modal_set')
    reports='\n'.join(f'- [Parent current-state study]({result_path(root, parent)/"README.md"})' for parent in parents)
    (folder/'README.md').write_text(f'''# One-step next-state probes over world-model training

Evaluate the same published frozen readouts at **0, 100, 300, 600 and 1,000 updates** for **{', '.join(m['curves'][curve]['label'] for curve in curves)}**. Both the observation/action encoders and predictor are frozen. **No probe or world-model training, new normalization, data relabeling or split change.** Existing current-state reports retain their identities and scores.

For every saved transition, use `z_t = encoder(H_t)`, `a_t = action_encoder(action_t)`, `z_hat_next = predictor(z_t, a_t)`. Apply the existing checkpoint-specific affine readout and its original fitting-only mean/std with threshold .5. Three methods share exactly the same target labels at t+1:

- **predicted_next**: read the model's one-step predicted latent `z_hat_next`.
- **encoded_next**: read the actual next history's encoded latent `z_(t+1)`, as a matched representation reference (not a guaranteed upper bound).
- **latent_persistence**: read `z_t` unchanged and score against t+1; this tests whether dynamics help beyond copying the current latent.

There are **25,148 transitions** from the same original 3,553 official-training trajectories, with **20,104 probe-fitting transitions / 5,044 probe-evaluation transitions**, grouped by the unchanged 2,842/711 game-disjoint split. All real no-ops and terminal next states are retained. Labels align after executing action t, never before it; initial observations have no predecessor and are not next-state targets. All next-state location targets are at receptacles, so matched encoded-next location scores equal the prior at-receptacle scores exactly. Holding scores use these 5,044 targets and therefore differ from prior current-state scores over 5,755 states including initial observations.

**Variable-changing subsets** use the same evaluation trajectories: **1,679 holding changes**, **2,337 changes of the complete co-located type set**. The readouts are still the original probes, with no fitting on these subsets. Twenty-seven independent location outputs mark all co-located types true. The encoder saw these games during JEPA training; this evaluates held-out readouts within the training corpus, not unseen-environment generalization.

![Matched next-state comparison](convergence.png)

Top row: predicted-next (solid) and encoded-next (dashed) scores. Middle row: prediction minus latent-persistence score on all transitions. Bottom row: that gain only where the tested state variable changes. Negative gains mean copying the current latent performs better under the frozen readout. Each curve retains optimizer steps, processed windows and its own corpus passes in the CSV. Common corpus comparisons use updates/windows because original and expanded window populations differ (18,042 vs 42,078); no equal-epoch exposure is implied.

| Encoder | Updates | Processed windows | Holding encoded-next | Holding predicted-next | Holding persistence | Location encoded-next exact set | Location predicted-next exact set | Location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

**Changed-variable evaluation at update 1,000**

| Encoder | Holding encoded-next | Holding predicted-next | Holding persistence | Location encoded-next exact set | Location predicted-next exact set | Location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(changed_table)+f'''

Constant/random baselines are selected only from the matching **probe-fitting next-state labels**. Their target distribution differs from all current states because initial observations are excluded. Holding's training-majority next-state constant predicts {'Yes' if baseline_h['constant_prediction'][0] else 'No'} and scores **{baseline_h['accuracy']:.2%}**; the training-modal full location set scores **{baseline_l['exact_match_accuracy']:.2%}**. CSV baseline records include exact random-accuracy expectations and all/changed scopes; expected nonlinear F1 is omitted. The persistence baseline is the same learned readout applied to the current latent, not an oracle copy of true state labels.

Step zero reconstructs the original **full** seed-42 model, with pretrained frozen RoBERTa and random observation/action heads and transition MLP. Its observation head is tensor-equal to the prior reconstructed head; original pre-update prediction diagnostics also match. The same initial state and readout are shared across configurations. For trained points, action encoder, observation head and predictor come from the same saved checkpoint. Frozen model/data code is copied from the original study, so unrelated later training-source changes do not alter this inference protocol.

[Metrics CSV](metrics.csv) contains all aggregate/per-type next-state metrics and binary confusion counts, methods, scopes, changed-state subsets, checkpoint/exposure identities and collected timing/memory diagnostics. This study performs no supervised fitting; original readout fitting records remain at the source probe paths. [Raw predictions, action latents and transition weights]({run}/predictions) are preserved for CPU rescoring. All source inputs/probe files retain their recorded SHA-256 values. The residual MLP is independently checked with NumPy and exact-erf GELU on 64 fixed transitions per checkpoint; every saved readout logit, score and confusion count is independently recomputed from cached latents and frozen readout weights. The complete 20-point four-curve grid is verified before publication.

These diagnostics measure one-step semantic accessibility under fixed linear probes. An imperfect encoded-next reference can limit interpretation of low prediction scores, while prediction may occasionally decode better than the encoded reference. Co-location, short successful demonstrations, the 0.5 threshold, linear decodability and a single seed/split limit conclusions about action understanding or control performance. Changed-transition gains help distinguish actual state updating from dataset persistence, without changing the evaluation protocol.

{reports}
- [Run manifest, frozen source, checkpoint/probe hashes and monitor records]({run}/run.json)
- [Causal transition identities and actions]({run}/transitions.jsonl) · [Counts/change rates]({run}/transition_summary.json)
- [Detailed next-state scores]({run}/next_state_scores.json) · [Fitting-selected baselines]({run}/next_state_baselines.json)
- [Full step-zero reconstruction and validation]({run}/initialization_validation.json)
- [Independent verification]({archive}/verification.json)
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
    run=parser.parse_args().run_dir.resolve();m=json.loads((run/'run.json').read_text());assert json.loads((run/'summary.json').read_text())['complete']
    metrics,rows,baselines,verification=verify(run,m);save(run/'next_state_scores.json',metrics)
    folders=[]
    for curve in m['curves']:
        folders.append(publish(run,m,metrics,rows,baselines,verification,[curve],'linear_state_probes_next_state_dynamics_'+curve,m['parent_experiments']))
    originals=[curve for curve in m['curves'] if curve.startswith('original')]
    original_name='linear_state_probes_holding_receptacle_next_state_training_dynamics_sigreg_10_25_50'
    folders.append(publish(run,m,metrics,rows,baselines,verification,originals,original_name,[m['parent_experiments'][0]]))
    folders.append(publish(run,m,metrics,rows,baselines,verification,list(m['curves']),m['experiment'],m['parent_experiments']))
    for parent,new_name in zip(m['parent_experiments'],[original_name,m['experiment']]):
        root=PROJECT/'results';folder=result_path(root, parent);archive=root/'archive/alfworld/text-jepa'/parent
        link=f'\n\n[Matched one-step predicted-next-state evaluation and persistence comparison](../{new_name}/README.md). The current-state results above are preserved.\n'
        text=(folder/'README.md').read_text()
        if link not in text:
            backup=archive/'before_next_state_companion';backup.mkdir(exist_ok=True)
            if not (backup/'README.md').exists():shutil.copy2(folder/'README.md',backup/'README.md')
            (folder/'README.md').write_text(text+link)
            record=json.loads((archive/'publication.json').read_text());record['published_sha256']['README.md']=digest(folder/'README.md');save(archive/'publication.json',record)
    index=PROJECT/'results/README.md';entry=f"- [ALFWorld: frozen one-step next-state probes](alfworld/text-jepa/{result_relative_path(m['experiment'])}/README.md) — predicted vs encoded next states and latent persistence, original/expanded checkpoints.\n"
    if entry not in index.read_text():index.write_text(index.read_text()+entry)
    save(run/'publication_verified.json',dict(verification,results=folders[-1],original_comparison=folders[-2],candidate_results=folders[:-2],csv_values_match=True,png_decoded=True))
    print(json.dumps(dict(results=folders,verification=verification)))


if __name__=='__main__':main()
