"""Independently verify multilabel readouts and publish compact comparison artifacts."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from state_probe_common import digest, records, save
from state_probe_baselines import build_baselines, baseline_csv_rows, baseline_markdown

PROJECT=Path('/projects/bgzj/Text-JEPA')


def independently_score(y,predicted):
    tp=np.sum((y==1)&(predicted==1),axis=0)
    tn=np.sum((y==0)&(predicted==0),axis=0)
    fp=np.sum((y==0)&(predicted==1),axis=0)
    fn=np.sum((y==1)&(predicted==0),axis=0)
    positive,negative=tp+fn,tn+fp
    recall=np.divide(tp,positive,out=np.zeros(len(tp)),where=positive>0)
    specificity=np.divide(tn,negative,out=np.zeros(len(tp)),where=negative>0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(tp)),where=2*tp+fp+fn>0)
    balanced=(recall+specificity)/((positive>0).astype(int)+(negative>0).astype(int))
    return dict(accuracy=float(np.mean(y==predicted)),exact_match_accuracy=float(np.mean(np.all(y==predicted,axis=1))),
                balanced_accuracy=float(balanced.mean()),macro_f1=float(f1.mean()),
                micro_f1=float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(),1)),
                per_label_tp=tp.tolist(),per_label_tn=tn.tolist(),per_label_fp=fp.tolist(),per_label_fn=fn.tolist())


def verify(run,manifest,summary,metrics):
    assert summary['complete'] and not summary['official_validation_test_used']
    assert manifest['location_label_policy']=='all_colocated_types_true'
    labels=records(run/'labelled_trajectories.jsonl')
    original=records(manifest['dataset'])
    assert len(labels)==len(original)==3553
    for labelled,source in zip(labels,original):
        restored=dict(labelled,steps=[{k:v for k,v in step.items() if k!='state_labels'} for step in labelled['steps']])
        assert restored==source
    split=json.loads((run/'split.json').read_text())
    assert split['counts']=={'probe_train':2842,'probe_eval':711}
    assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    features=run/'features'
    examples=records(features/'examples.jsonl')
    fs=json.loads((features/'summary.json').read_text())
    assert summary['feature_summary_sha256']==digest(features/'summary.json')
    assert fs['examples_sha256']==digest(features/'examples.jsonl')
    assert len(examples)==summary['frames']==sum(len(ep['steps']) for ep in labels)
    by_frame={(ep['trajectory_id'],t):step['state_labels'] for ep in labels for t,step in enumerate(ep['steps'])}
    for row in examples:
        source=by_frame[(row['trajectory_id'],row['timestep'])]
        assert row['holding_anything']==source['holding_anything']
        assert row['current_receptacle_types']==source['current_receptacle_types']
        assert row['split']==split['assignment'][row['trajectory_id']]
        # Independently join the saved predicate evidence, including every co-located type.
        facts=source['source_facts']
        locations=[args[1] for name,args in facts if name.lower()=='atlocation']
        assert locations==[source['location_id']]
        receptacles={args[0] for name,args in facts if name.lower()=='receptacleatlocation' and args[1]==locations[0]}
        kinds={args[1].lower().removesuffix('type') for name,args in facts if name.lower()=='receptacletype' and args[0] in receptacles}
        assert sorted(kinds)==row['current_receptacle_types']
        assert row['holding_anything']==any(name.lower()=='holds' and args[0]==source['agent_id'] for name,args in facts)
    with (run/'predictions.csv').open() as stream:
        predictions=list(csv.DictReader(stream))
    assert len(predictions)==summary['prediction_rows']
    groups=defaultdict(list)
    for row in predictions:
        groups[(row['candidate'],row['probe'])].append(row)
    train=np.array([row['split']=='probe_train' for row in examples])
    checked=0
    for candidate in manifest['candidates']:
        assert digest(manifest['candidates'][candidate]['checkpoint'])==manifest['candidates'][candidate]['checkpoint_sha256']
        pieces=[]
        for shard,sha in sorted(fs['shards'].items()):
            assert digest(features/shard)==sha
            with np.load(features/shard) as values:
                pieces.append(values[candidate])
        x=np.concatenate(pieces)
        for target in summary['probes']:
            stem=candidate+'__'+target
            with np.load(run/'probes'/(stem+'.npz')) as model:
                np.testing.assert_allclose(x[train].astype(np.float64).mean(axis=0),model['feature_mean'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(np.maximum(x[train].astype(np.float64).std(axis=0),1e-8),model['feature_std'],rtol=0,atol=1e-12)
                logits=((x-model['feature_mean'])/model['feature_std'])@model['weight'].T+model['bias']
                vocabulary=model['vocabulary'].tolist()
                penalty=.0005*np.square(model['weight']).sum()
            predicted=logits>=0
            expected_sets=[(['holding_anything'] if row[target] else []) if target=='holding_anything' else row[target] for row in examples]
            y=np.array([[int(kind in kinds) for kind in vocabulary] for kinds in expected_sets])
            with np.load(run/'probes'/(stem+'_predictions.npz')) as saved:
                np.testing.assert_allclose(saved['logits'],logits,rtol=1e-12,atol=1e-12)
                np.testing.assert_array_equal(saved['y'],y)
            rows=groups[(candidate,target)]
            assert len(rows)==len(examples)
            for row,example,kinds,guess in zip(rows,examples,expected_sets,predicted):
                assert row['trajectory_id']==example['trajectory_id'] and int(row['timestep'])==example['timestep']
                assert json.loads(row['true_label'])==kinds
                assert json.loads(row['predicted_label'])==[kind for kind,keep in zip(vocabulary,guess) if keep]
            majority=y[train].mean(axis=0)>=.5
            fitting_bce=np.mean(np.logaddexp(0,logits[train])-y[train]*logits[train],axis=0).sum()
            for result in [m for m in metrics if m['candidate']==candidate and m['probe']==target]:
                mask=train if result['split'].startswith('probe_train') else ~train
                if result['split'].endswith('_at_receptacle'):
                    mask=mask&y.any(axis=1)
                assert int(mask.sum())==result['n']
                for guess,reference in [(predicted,result),(np.broadcast_to(majority,y.shape),result['baseline'])]:
                    recalculated=independently_score(y[mask],guess[mask])
                    for key,value in recalculated.items():
                        np.testing.assert_allclose(reference[key],value,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose([result['final_prediction_loss'],result['final_l2_loss'],result['final_total_loss']],
                                           [fitting_bce,penalty,fitting_bce+penalty],rtol=1e-9,atol=1e-9)
                checked+=1
    return dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),original_data_unchanged=True,
        training_trajectories=len(labels),frames=len(examples),split_counts=split['counts'],game_overlap=0,
        prediction_rows=len(predictions),independent_scores_verified=checked,
        oracle_predicate_joins_verified=True,predictions_recomputed_from_saved_linear_weights=True,
        normalization_uses_probe_train_only=True,final_losses_recomputed=True,official_validation_test_used=False)


def csv_rows(manifest,metrics,learning):
    rows=list(learning)
    feature_summary=json.loads((Path(manifest['run_directory'])/'features/summary.json').read_text())
    for candidate in manifest['candidates']:
        rows.append(dict(candidate=candidate,probe='shared_feature_extraction',record_type='feature_extraction',
            split='probe_train_and_eval',scope='joint_extraction_all_three_candidates',
            elapsed_seconds=feature_summary['extraction_seconds'],peak_allocated_gib=feature_summary['peak_allocated_gib'],
            extraction_batch_size=feature_summary['batch_size'],gpu=feature_summary['gpu'],
            shared_measurement=True))
    scalar=['accuracy','exact_match_accuracy','balanced_accuracy','macro_f1','micro_f1']
    for result in metrics:
        common={key:result[key] for key in ['candidate','probe','split','scope','optimizer_step']}
        rows.append(dict(common,record_type='probe_score',n=result['n'],outputs=result['outputs'],
                         **{key:result[key] for key in scalar},
                         **{'majority_'+key:result['baseline'][key] for key in scalar}))
        for i,label in enumerate(result['vocabulary']):
            rows.append(dict(common,record_type='probe_type_score',label=label,n=result['n'],
                positive_support=result['per_label_positive_support'][i],negative_support=result['per_label_negative_support'][i],
                tp=result['per_label_tp'][i],tn=result['per_label_tn'][i],fp=result['per_label_fp'][i],fn=result['per_label_fn'][i],
                accuracy=result['per_label_accuracy'][i],balanced_accuracy=result['per_label_balanced_accuracy'][i],
                f1=result['per_label_f1'][i],recall=result['per_label_recall'][i],precision=result['per_label_precision'][i]))
    # Preserve every observed line-search loss evaluation, separately from optimizer summaries.
    for candidate in manifest['candidates']:
        for target in ['holding_anything','current_receptacle_types']:
            log=Path(manifest['run_directory'])/'probes'/(candidate+'__'+target+'_optimization.json')
            for closure in json.loads(log.read_text())['closures']:
                rows.append(dict(candidate=candidate,probe=target,record_type='probe_loss_evaluation',
                                 split='probe_train',scope='training_corpus',**closure))
    for row in rows:
        candidate=manifest['candidates'][row['candidate']]
        row.update(encoder_optimizer_step=1000,encoder_processed_windows=64000,sigreg_weight=candidate['sigreg_weight'],
                   encoder_batch_size=64,sigreg_batch_scaling=False)
    return rows


def publish_folder(run,manifest,summary,metrics,learning,rows,verification,selected,experiment,baselines):
    folder=result_path(PROJECT / 'results', experiment)
    archive=PROJECT/'results/archive/alfworld/text-jepa'/experiment
    identity=dict(run=str(run),created_utc=manifest['created_utc'],dataset_sha256=manifest['dataset_sha256'],
                  location_label_policy=manifest['location_label_policy'],split_sha256=digest(run/'split.json'),
                  checkpoint_hashes={k:manifest['candidates'][k]['checkpoint_sha256'] for k in selected})
    if (archive/'publication.json').exists():
        assert json.loads((archive/'publication.json').read_text())['identity']==identity
    else:
        assert not folder.exists(),'Choose a new experiment identity'
    folder.mkdir(parents=True,exist_ok=True)
    archive.mkdir(parents=True,exist_ok=True)
    rows=[row for row in rows if row['candidate'] in selected or row['record_type'].startswith('baseline_')]
    fields=sorted({key for row in rows for key in row})
    with (folder/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for target,panels in zip(summary['probes'],axes):
        for candidate in selected:
            points=[r for r in learning if r['candidate']==candidate and r['probe']==target]
            for ax,field,title in zip(panels,['total_loss','prediction_loss','l2_loss'],['Total probe objective','Sum of mean binary cross-entropies','Weighted L2 penalty']):
                ax.plot([r['optimizer_step'] for r in points],[r[field] for r in points],label=candidate.replace('sigreg_','Encoder SIGReg '))
                ax.set(xlabel='L-BFGS optimizer iterations',ylabel=title,title=target.replace('_',' '))
                ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Frozen batch-64 encoders: linear sigmoid state probes\n80% probe fitting / 20% held-out probe evaluation; seed 42; all co-located types true')
    fig.text(.5,.01,'Unsmoothed probe-training losses. Encoder SIGReg is not part of the supervised probe objective. Fixed L2 = 0.001 per output.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.93));fig.savefig(folder/'convergence.png',dpi=160);plt.close(fig)
    table=[]
    for result in metrics:
        if result['candidate'] not in selected or result['split'] not in ['probe_eval','probe_eval_at_receptacle']:
            continue
        constant=next(row for row in baselines['scores'] if row['probe']==result['probe'] and
                      row['split']==result['split'] and row['baseline']=='constant_modal_set')
        table.append(f"| {result['candidate'].removeprefix('sigreg_')} | {result['probe']} | {result['split']} | {result['n']:,} | {result['exact_match_accuracy']:.2%} | {result['balanced_accuracy']:.2%} | {result['macro_f1']:.2%} | {result['micro_f1']:.2%} | {constant['exact_match_accuracy']:.2%} |")
    checkpoints='\n'.join(f"- [SIGReg {manifest['candidates'][key]['sigreg_weight']}: encoder checkpoint]({manifest['candidates'][key]['checkpoint']}); [training recipe and logs]({manifest['candidates'][key]['training_run']})." for key in selected)
    location=[m for m in metrics if m['candidate'] in selected and m['probe']=='current_receptacle_types' and m['split']=='probe_eval_at_receptacle']
    holding=[m for m in metrics if m['candidate'] in selected and m['probe']=='holding_anything' and m['split']=='probe_eval']
    best_location=max(location,key=lambda m:m['macro_f1'])
    best_holding=max(holding,key=lambda m:m['balanced_accuracy'])
    interpretation=(f"On the held-out probe partition, the highest at-receptacle macro positive F1 is "
        f"{best_location['macro_f1']:.2%} for {best_location['candidate']}; the highest holding balanced accuracy "
        f"is {best_holding['balanced_accuracy']:.2%} for {best_holding['candidate']}. "
        "Candidates use identical fitting/evaluation states, encoder update counts and data exposure. "
        "Positive F1 and balanced accuracy guide this comparison because location bit accuracy is dominated by negative labels. "
        "The comparison uses one fixed split and one encoder seed; small score differences need further evidence.")
    labels=json.loads((run/'labels_summary.json').read_text())
    iteration_counts=sorted({row['optimizer_step'] for row in metrics if row['candidate'] in selected})
    final_gradient=max(row['max_gradient'] for row in metrics if row['candidate'] in selected)
    readme=f'''# Linear state probes: holding anything and co-located receptacle types

Completed linear probing of frozen batch-64 encoders after 1,000 updates / 64,000 processed windows. Encoder training used all 3,553 official training trajectories. Readouts fit on **2,842 trajectories (80%)** and evaluate on **711 trajectories (20%)**, task-type-stratified and grouped by game ID, seed 42. No official validation/test data. These are games unseen by the probe during fitting but seen during JEPA training.

All original actions were replayed without an expert using the original game hashes, seed and names. Every observation, action-validity flag, reward, done and success signal matched. Original trajectories are unchanged. Each label is aligned after observation t and before action t. Initial/terminal observations and real no-ops are included. **{summary['frames']:,} states**: **{summary['train_frames']:,} fitting**, **{summary['eval_frames']:,} evaluation**, equally weighted. **{labels['colocated_multiple_type_frames']:,} states have multiple receptacle types**; **{labels['no_receptacle_frames']:,} have no receptacle**.

`holding_anything` comes from `holds`, checked against `holdsAny`. `current_receptacle_types` joins `atLocation` → `receptacleAtLocation` → `receptacleType`, strips instance IDs, and marks **every co-located type true**, as authorized by the user. There is one independent linear sigmoid yes/no output per type. The starting middle-of-room position has all type outputs false; no artificial receptacle type is added. At-receptacle scores exclude states with no true receptacle type. Raw oracle predicates and instance mappings are retained.

The input uses the original history builder and 510-token budget / 512 with special tokens; action t and oracle labels are excluded. Frozen RoBERTa token features are shared across checkpoint heads; each learned 64-dimensional observation head uses its own saved BatchNorm evaluation statistics. All encoder parameters remain frozen. Each readout is `sigmoid(W z + b)`, with no hidden layers, and independent threshold **0.5** for each output (no forced argmax). A separate readout is fitted for each encoder and target group. Training-only feature standardization; unweighted per-output mean binary cross-entropy plus `0.5 × 0.001 × ||w||²`, summed across outputs; unpenalized biases; CPU float64 L-BFGS/strong Wolfe. The nominal 300-iteration budget is checked between optimizer calls of up to five iterations; actual counts here are **{', '.join(map(str,iteration_counts))}**, retained exactly in the CSV (one readout crossed the nominal budget by one iteration). Maximum final absolute gradient is **{final_gradient:.3g}**. Fixed hyperparameters, no evaluation-based selection. The type vocabulary and per-output majority baseline use only the fitting partition.

| Encoder SIGReg | Probe | Evaluation scope | States | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 | Micro positive F1 | Best fitting-selected constant exact-set accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

{baseline_markdown(baselines)}

{interpretation}

For holding, exact-set accuracy is ordinary binary accuracy. For location, it requires every type decision to be correct for the state. Balanced accuracy averages positive and negative recall per output, then averages outputs; a missing class in a scoring subset contributes only its supported recall. Macro F1 averages **positive-class** F1 over the fixed trained type vocabulary (zero for undefined positive F1); micro F1 pools positive TP/FP/FN. Bit accuracy is preserved in the CSV but is dominated by negatives and should not be used alone. Per-output positive/negative supports, precision, recall, F1 and all binary confusion counts are in the CSV and detailed JSON. The majority baseline predicts each output's most common fitting value independently.

[Metrics CSV](metrics.csv) includes every recorded line-search loss evaluation, optimizer summary, final fitting/evaluation score and per-type score, with separate encoder/probe optimizer counts and processed examples/windows. [Convergence plot](convergence.png) separates total, binary cross-entropy and weighted L2 losses without smoothing; encoder SIGReg is not a component of the probe loss.
Feature-extraction timing and peak GPU memory are joint measurements for the shared backbone and all three heads; repeated candidate rows explicitly mark them as shared measurements.

![Convergence](convergence.png)

These results measure linear accessibility of inventory and coarse simulator location. They do not establish exact-object tracking, causal use of the representation, or generalization to games unseen by JEPA. Short successful demonstrations and direct location statements can provide shortcuts; this study does not isolate memory from current textual cues. Co-location can create correlated type labels, so some type outputs can be predicted through their association with another type. Consider positive F1 and balanced accuracy alongside the majority baseline, class supports and exact-set accuracy.

{checkpoints}

- [Original trajectories]({manifest['dataset']}) · [Labeled copies]({run}/labelled_trajectories.jsonl) · [Replay summary]({run}/labels_summary.json)
- [Fixed split]({run}/split.json) · [Frozen features and token hashes]({run}/features)
- [Readout weights, logits and full optimization records]({run}/probes) · [Per-state predictions]({run}/predictions.csv)
- [Detailed scores and binary confusion counts]({run}/probe_metrics.json)
- [Constant/random baseline definitions, fitting frequencies and exact scores]({run}/constant_random_baselines.json)
- [Launch history, source revisions, monitor PIDs/session IDs and receipt paths]({run}/run.json) · [Independent verification]({archive}/verification.json)

Independent verification rejoined all saved oracle predicates, recomputed every prediction from features and saved weights, checked fitting-only normalization, rescored all binary confusion counts and aggregate metrics, and recomputed final objectives. Zero game overlap. Exported CSV values were reread and matched; the PNG was decoded successfully.
'''
    (folder/'README.md').write_text(readme)
    with (folder/'metrics.csv').open() as stream:
        exported=list(csv.DictReader(stream))
    assert len(exported)==len(rows)
    for actual,expected in zip(exported,rows):
        assert all(actual[key]==str(value) for key,value in expected.items())
    with Image.open(folder/'convergence.png') as picture:
        picture.verify()
    v=dict(verification,csv_rows=len(rows),csv_values_match=True,png_decoded=True)
    save(archive/'verification.json',v)
    save(archive/'publication.json',dict(identity=identity,published_sha256={p.name:digest(p) for p in folder.iterdir()}))
    return str(folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();run=args.run_dir.resolve()
    manifest=json.loads((run/'run.json').read_text());manifest['run_directory']=str(run)
    summary=json.loads((run/'summary.json').read_text())
    metrics=json.loads((run/'probe_metrics.json').read_text());learning=json.loads((run/'probe_learning.json').read_text())
    verification=verify(run,manifest,summary,metrics)
    baselines=build_baselines(run)
    baseline_rows=baseline_csv_rows(baselines)
    verification.update(baselines_training_only=True,baseline_rows=len(baseline_rows),
                        baselines_sha256=digest(run/'constant_random_baselines.json'))
    rows=csv_rows(manifest,metrics,learning)+baseline_rows
    selected=list(manifest['candidates'])
    folders=[]
    for key in selected:
        name=manifest['experiment'].removesuffix('10_25_50')+str(manifest['candidates'][key]['sigreg_weight'])
        folders.append(publish_folder(run,manifest,summary,metrics,learning,rows,verification,[key],name,baselines))
    folders.append(publish_folder(run,manifest,summary,metrics,learning,rows,verification,selected,manifest['experiment'],baselines))
    index=PROJECT/'results/README.md';text=index.read_text()
    entry=f'- [ALFWorld / Text-JEPA: linear state probes, SIGReg 10/25/50](alfworld/text-jepa/{result_relative_path(manifest["experiment"])}/README.md) — holding anything and all co-located receptacle types; 80/20 within training trajectories.\n'
    if entry not in text:index.write_text(text+entry)
    save(run/'publication_verified.json',dict(verification,results=folders[-1],candidate_results=folders[:-1],csv_values_match=True,png_decoded=True))
    print(json.dumps(dict(results=folders,verification=verification)))


if __name__=='__main__':main()
