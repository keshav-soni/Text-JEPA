"""Independently rescore saved readouts/predictions and check every plotted series."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(y, prediction):
    """Compute each score directly from labels and thresholded saved predictions."""
    tp = np.count_nonzero(y & prediction, axis=0)
    tn = np.count_nonzero(~y & ~prediction, axis=0)
    fp = np.count_nonzero(~y & prediction, axis=0)
    fn = np.count_nonzero(y & ~prediction, axis=0)
    def divide(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=np.float64),where=b>0)
    positive,negative = tp+fn,tn+fp
    recall = divide(tp,positive)
    precision = divide(tp,tp+fp)
    balanced = divide(recall+divide(tn,negative),(positive>0).astype(int)+(negative>0))
    f1 = divide(2*tp,2*tp+fp+fn)
    result = dict(n=len(y),outputs=y.shape[1],accuracy=float(np.mean(y==prediction)),
        exact_match_accuracy=float(np.mean(np.all(y==prediction,axis=1))),
        balanced_accuracy=float(balanced.mean()),macro_f1=float(f1.mean()),
        micro_f1=float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(),1)))
    values = dict(tp=tp,tn=tn,fp=fp,fn=fn,positive_support=positive,negative_support=negative,
        accuracy=(tp+tn)/len(y),balanced_accuracy=balanced,f1=f1,precision=precision,recall=recall)
    result.update({'per_label_'+key:value.tolist() for key,value in values.items()})
    return result


report = Path(__file__).resolve().parent
study = read(report/'study.json')
run = Path(study['run_directory'])
m = read(run/'run.json')
source = Path(m['source_directory'])
sys.path.insert(0,str(source/'scripts'))
from next_state_probe_common import numpy_transition
import consolidate_probe_results as renderer

assert read(run/'publication_verified.json')['verified']
assert m['comparison_weights']==[50,75,100]
assert len(m['new_points'])==12 and len(m['points'])==19 and len(m['reused_points'])==7
assert all(sorted(map(int,c['points']))==[0,100,300,600,1000,2000,3000] for c in m['curves'].values())
for name,sha in m['source_sha256'].items():assert digest(source/name)==sha
for name,sha in m['input_sha256'].items():assert digest(run/name)==sha
for name,sha in m['reused_sha256'].items():assert digest(name)==sha
mutable = {str(Path(target['parent'])/'README.md') for target in m['results_targets']}
for name,sha in m['protected_artifact_sha256'].items():
    if name not in mutable:assert digest(name)==sha,name

examples = records(Path(m['prior_run'])/'features/examples.jsonl')
split = read(run/'split.json')
assert len(examples)==28701 and split['counts']==dict(probe_train=2842,probe_eval=711)
assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
fit = np.array([row['split']=='probe_train' for row in examples])
assert fit.sum()==22946 and (~fit).sum()==5755
transitions = records(run/'next_state/transitions.jsonl')
assert transitions==records(Path(m['reused_next_run'])/'transitions.jsonl')
assert len(transitions)==25148
current_index = np.array([row['current_index'] for row in transitions])
target_index = np.array([row['target_index'] for row in transitions])
action_index = np.array([row['action_index'] for row in transitions])
fit_transitions = np.array([row['split']=='probe_train' for row in transitions])
assert fit_transitions.sum()==20104 and (~fit_transitions).sum()==5044
assert {row['task_id'] for row in transitions if row['split']=='probe_train'}.isdisjoint(
    {row['task_id'] for row in transitions if row['split']=='probe_eval'})
for row in transitions:
    a,b=examples[row['current_index']],examples[row['target_index']]
    assert a['trajectory_id']==b['trajectory_id']==row['trajectory_id']
    assert b['timestep']==a['timestep']+1 and a['split']==b['split']==row['split']

current_scores,next_scores = {},{}
numeric_checks=0
largest_residual_error=0.
for key,point in m['points'].items():
    if point['encoder_optimizer_step']:
        assert digest(point['checkpoint'])==point['checkpoint_sha256']
    cache=Path(point['cache_dir']);fs=read(cache/'summary.json')
    assert fs['complete'] and fs['examples_sha256']==m['reference_examples_sha256']
    pieces=[]
    for name,sha in sorted(fs['shards'].items()):
        assert digest(cache/name)==sha
        with np.load(cache/name) as shard:pieces.append(shard[point['cache_candidate']])
    z=np.concatenate(pieces);assert z.shape==(28701,64) and np.isfinite(z).all()
    probe_dir=Path(point['probe_dir']);raw=point['probe_candidate']
    saved_current=read(probe_dir.parent/'probe_metrics.json')
    saved_next=read(run/'next_state/predictions'/f'{key}_scores.json')
    with np.load(run/'next_state/predictions'/f'{key}.npz') as values:
        zhat=values['z_hat']
        predicted_logits={name:values[name+'_logits'] for name in ['holding_anything','current_receptacle_types']}
    assert zhat.shape==(25148,64) and np.isfinite(zhat).all()
    sampled=np.unique(np.linspace(0,len(transitions)-1,64).astype(int))
    with np.load(run/'next_state/predictions'/f'{key}_transition_weights.npz') as weights:
        rebuilt=numpy_transition(z[current_index[sampled]],weights['action_latents'][action_index[sampled]],weights)
    np.testing.assert_allclose(zhat[sampled],rebuilt,rtol=1e-4,atol=1e-4)
    largest_residual_error=max(largest_residual_error,float(np.max(np.abs(zhat[sampled]-rebuilt))))
    for name in ['holding_anything','current_receptacle_types']:
        with np.load(probe_dir/(raw+'__'+name+'.npz')) as model:
            weight,bias,mean,std=[model[k].copy() for k in ['weight','bias','feature_mean','feature_std']]
            vocabulary=model['vocabulary'].tolist()
        np.testing.assert_allclose(mean,z[fit].astype(np.float64).mean(axis=0),rtol=0,atol=1e-12)
        np.testing.assert_allclose(std,np.maximum(z[fit].astype(np.float64).std(axis=0),1e-8),rtol=0,atol=1e-12)
        labels=[(['holding_anything'] if row[name] else []) if name=='holding_anything' else row[name] for row in examples]
        y=np.array([[label in present for label in vocabulary] for present in labels],dtype=bool)
        logits=((z-mean)/std)@weight.T+bias
        with np.load(probe_dir/(raw+'__'+name+'_predictions.npz')) as saved:
            np.testing.assert_array_equal(saved['y'],y)
            np.testing.assert_allclose(saved['logits'],logits,rtol=1e-12,atol=1e-12)
        for original in [r for r in saved_current if r['probe']==name]:
            mask=fit.copy() if original['split'].startswith('probe_train') else ~fit
            if original['split'].endswith('_at_receptacle'):mask &= y.any(axis=1)
            rebuilt=score(y[mask],logits[mask]>=0)
            for field,value in rebuilt.items():
                np.testing.assert_allclose(original[field],value,rtol=1e-12,atol=1e-12)
                numeric_checks+=np.asarray(value).size
            current_scores[key,name,original['split']]=rebuilt
        changed=np.array([row['holding_changed' if name=='holding_anything' else 'location_changed'] for row in transitions])
        assert int((~fit_transitions & changed).sum())==(1679 if name=='holding_anything' else 2337)
        for method,features in [('predicted_next',zhat),('encoded_next',z[target_index]),('latent_persistence',z[current_index])]:
            raw_logits=((features-mean)/std)@weight.T+bias
            if method=='predicted_next':np.testing.assert_allclose(raw_logits,predicted_logits[name],rtol=1e-12,atol=1e-12)
            for split_name,mask in [('probe_train',fit_transitions),('probe_eval',~fit_transitions),
                ('probe_train_changed',fit_transitions & changed),('probe_eval_changed',~fit_transitions & changed)]:
                rebuilt=score(y[target_index][mask],raw_logits[mask]>=0)
                original=next(r for r in saved_next['scores'] if r['probe']==name and r['method']==method and r['split']==split_name)
                for field,value in rebuilt.items():
                    np.testing.assert_allclose(original[field],value,rtol=1e-12,atol=1e-12)
                    numeric_checks+=np.asarray(value).size
                next_scores[key,name,method,split_name]=rebuilt
assert len(current_scores)==114 and len(next_scores)==456
print(json.dumps(dict(stage='independent_rescore_complete',physical_points=19,current_score_rows=114,
    next_score_rows=456,numeric_checks=numeric_checks)),flush=True)

saved_scores=read(run/'probe_scores.json')
nm=read(run/'next_state/run.json')
baselines=read(run/'next_state/next_state_baselines.json')
renderer.COLORS.update({f'horizon_sigreg_{w}_3000':color for w,color in [(50,'#1f77b4'),(75,'#ff7f0e'),(100,'#2ca02c')]})
exports=[]
for target in m['results_targets']:
    parent=Path(target['parent']);folder=parent/'probes';curves=target['curves']
    archive=parent.parents[2]/'archive/alfworld/text-jepa'/parent.name/'probes'
    rows=list(csv.DictReader((folder/'metrics.csv').open()))
    cs,ns={},{}
    scalar_checks=0
    for row in rows:
        if row['record_type'] not in ['probe_score','next_state_probe_score','probe_type_score','next_state_probe_type_score']:continue
        curve=row['candidate'];config=m['curves'][curve];step=int(row['encoder_optimizer_step']);key=config['points'][str(step)]
        assert curve in curves and int(row['sigreg_weight'])==config['sigreg_weight']
        assert int(row['encoder_processed_windows'])==step*64 and int(row['configured_training_updates'])==3000
        assert int(row['configured_warmup_updates'])==300
        is_next=row['record_type'].startswith('next_state')
        rebuilt=next_scores[key,row['probe'],row['method'],row['split']] if is_next else current_scores[key,row['probe'],row['split']]
        assert int(row['n'])==rebuilt['n']
        if row['record_type'].endswith('type_score'):
            with np.load(Path(m['points'][key]['probe_dir'])/(m['points'][key]['probe_candidate']+'__'+row['probe']+'.npz')) as values:
                index=values['vocabulary'].tolist().index(row['label'])
            for field in ['tp','tn','fp','fn','positive_support','negative_support','accuracy','balanced_accuracy','f1','precision','recall']:
                np.testing.assert_allclose(float(row[field]),rebuilt['per_label_'+field][index],rtol=1e-12,atol=1e-12);scalar_checks+=1
        else:
            for field in ['accuracy','exact_match_accuracy','balanced_accuracy','macro_f1','micro_f1']:
                np.testing.assert_allclose(float(row[field]),rebuilt[field],rtol=1e-12,atol=1e-12);scalar_checks+=1
            if is_next:ns[curve,step,row['probe'],row['method'],row['split']]=row
            else:cs[curve,step,row['probe'],row['split']]=row
    assert len(cs)==len(curves)*7*6 and len(ns)==len(curves)*7*24
    checkdir=run/'plot_verification'/parent.name;checkdir.mkdir(parents=True,exist_ok=True)
    closed=[];close=renderer.plt.close;renderer.plt.close=lambda figure:closed.append(figure)
    try:renderer.plot(checkdir,curves,nm,saved_scores['current'],saved_scores['next_state'],baselines)
    finally:renderer.plt.close=close
    fig=closed[-1];assert len(fig.axes)==12
    for col,(probe,field,_) in enumerate(renderer.SPECS):
        for i,curve in enumerate(curves):
            steps=sorted(map(int,m['curves'][curve]['points']));xx=[step*64/42078 for step in steps]
            split_name='probe_eval' if probe=='holding_anything' else 'probe_eval_at_receptacle'
            expected=[100*float(cs[curve,s,probe,split_name][field]) for s in steps]
            np.testing.assert_array_equal(fig.axes[col].lines[i].get_ydata(),expected)
            np.testing.assert_array_equal(fig.axes[col].lines[i].get_xdata(),xx)
            for offset,method in [(0,'predicted_next'),(1,'encoded_next')]:
                expected=[100*float(ns[curve,s,probe,method,'probe_eval'][field]) for s in steps]
                np.testing.assert_array_equal(fig.axes[3+col].lines[2*i+offset].get_ydata(),expected)
                np.testing.assert_array_equal(fig.axes[3+col].lines[2*i+offset].get_xdata(),xx)
            for row,scope in [(2,'probe_eval'),(3,'probe_eval_changed')]:
                expected=[100*(float(ns[curve,s,probe,'predicted_next',scope][field])-float(ns[curve,s,probe,'latent_persistence',scope][field])) for s in steps]
                np.testing.assert_allclose(fig.axes[row*3+col].lines[i].get_ydata(),expected,rtol=0,atol=1e-12)
    close(fig)
    with Image.open(folder/'convergence.png') as actual,Image.open(checkdir/'convergence.png') as rebuilt:
        np.testing.assert_array_equal(np.array(actual),np.array(rebuilt))
    publication=read(archive/'publication.json')
    assert all(digest(folder/name)==sha for name,sha in publication['published_sha256'].items())
    verification=dict(verified=True,verified_utc=datetime.now(timezone.utc).isoformat(),csv_rows=len(rows),
        compared_weights=[m['curves'][key]['sigreg_weight'] for key in curves],physical_points_rescored=19,
        displayed_points=len(curves)*7,current_scores_checked=len(cs),next_scores_checked=len(ns),
        csv_numeric_score_checks=scalar_checks,independent_prediction_rescore_checks=numeric_checks,
        all_saved_predictions_and_scores_recomputed=True,fitting_only_normalization_verified=True,
        current_next_and_per_type_csv_scores_match_saved_predictions=True,
        independent_numpy_transition_max_abs_error=largest_residual_error,
        training_data_game_split_and_labels_unchanged=True,all_prior_weight50_artifacts_preserved=True,
        plot_data_matches_verified_csv=True,independent_render_pixels_match_published=True,
        rendered_convergence_visually_inspected=False)
    (archive/'independent_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    exports.append(verification)
print(json.dumps(dict(verified=True,exports=exports)),flush=True)
