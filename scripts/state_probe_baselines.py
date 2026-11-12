"""Training-selected constant baselines and exact random-accuracy expectations."""
from collections import Counter
import numpy as np

from state_probe_common import digest, records, save
from state_probe_metrics import binary_metrics


def select_constants(training_y):
    """Different accuracy objectives have different optimal constant predictions."""
    y=np.asarray(training_y,dtype=np.uint8)
    counts=Counter(map(tuple,y.tolist()))
    # Lexicographic tie break is deterministic and independent of evaluation labels.
    modal=min(counts,key=lambda value:(-counts[value],value))
    return dict(constant_majority_bits=(y.mean(axis=0)>=.5).astype(int),
                constant_modal_set=np.array(modal,dtype=int),
                constant_all_yes=np.ones(y.shape[1],dtype=int))


def expected_random_scores(y,positive_probabilities,set_probabilities=None):
    """Exact expectations of linear accuracy metrics; do not approximate E[F1]."""
    y=np.asarray(y,dtype=np.uint8)
    p=np.asarray(positive_probabilities,dtype=float)
    correct=np.where(y,p,1-p)
    positive=y.sum(axis=0)>0
    negative=(1-y).sum(axis=0)>0
    balanced=(p*positive+(1-p)*negative)/(positive.astype(int)+negative.astype(int))
    exact=float(np.prod(correct,axis=1).mean()) if set_probabilities is None else float(
        sum(set_probabilities.get(tuple(row),0.) for row in y.tolist())/len(y))
    return dict(n=len(y),outputs=y.shape[1],accuracy=float(correct.mean()),
                exact_match_accuracy=exact,balanced_accuracy=float(balanced.mean()),
                per_label_accuracy=correct.mean(axis=0).tolist(),
                per_label_balanced_accuracy=balanced.tolist())


def baseline_suite(training_y,evaluation_y):
    training_y=np.asarray(training_y,dtype=np.uint8)
    evaluation_y=np.asarray(evaluation_y,dtype=np.uint8)
    constants=select_constants(training_y)
    rows=[]
    for name,vector in constants.items():
        rows.append(dict(baseline=name,estimate_kind='measured_constant',
                         constant_prediction=vector.tolist(),
                         **binary_metrics(evaluation_y,np.broadcast_to(vector,evaluation_y.shape))))
    prior=training_y.mean(axis=0)
    set_counts=Counter(map(tuple,training_y.tolist()))
    sets={key:count/len(training_y) for key,count in set_counts.items()}
    for name,p,joint in [('uniform_independent_random',np.full(training_y.shape[1],.5),None),
                         ('training_prior_independent_random',prior,None),
                         ('training_set_random',prior,sets)]:
        rows.append(dict(baseline=name,estimate_kind='exact_random_expectation',
                         prediction_positive_probabilities=p.tolist(),
                         **expected_random_scores(evaluation_y,p,joint)))
    return rows


def build_baselines(run):
    examples=records(run/'features/examples.jsonl')
    fit=np.array([row['split']=='probe_train' for row in examples])
    rows=[]
    recipe={}
    for probe in ['holding_anything','current_receptacle_types']:
        with np.load(run/'probes'/('sigreg_10__'+probe+'_predictions.npz')) as values:
            y=values['y']
        with np.load(run/'probes'/('sigreg_10__'+probe+'.npz')) as values:
            vocabulary=values['vocabulary'].tolist()
        assert len(y)==len(examples)
        choices=[('',np.ones(len(y),dtype=bool))]
        if probe=='current_receptacle_types':choices.append(('_at_receptacle',y.any(axis=1)))
        for suffix,eligible in choices:
            training_y=y[fit&eligible]
            scope_recipe=dict(fit_scope='probe_train'+suffix,fit_frames=len(training_y),
                positive_counts=training_y.sum(axis=0).tolist(),vocabulary=vocabulary,
                modal_set_counts=[dict(labels=list(key),count=count) for key,count in sorted(Counter(map(tuple,training_y.tolist())).items())])
            recipe[probe+suffix]=scope_recipe
            for split,mask in [('probe_train'+suffix,fit&eligible),('probe_eval'+suffix,~fit&eligible)]:
                for score in baseline_suite(training_y,y[mask]):
                    rows.append(dict(candidate='state_independent',probe=probe,split=split,
                        scope='training_corpus',vocabulary=vocabulary,fit_scope='probe_train'+suffix,
                        fit_frames=len(training_y),**score))
    value=dict(recipe='constant_random_accuracy_baselines_v1',
        selection='only probe-fitting labels; at-receptacle scores use the matching fitting subset',
        random_scoring='analytic expectations, no sampling noise; nonlinear F1 expectations omitted',
        examples_sha256=digest(run/'features/examples.jsonl'),fit_recipe=recipe,scores=rows)
    save(run/'constant_random_baselines.json',value)
    return value


def baseline_csv_rows(value):
    rows=[]
    for result in value['scores']:
        common={key:result[key] for key in ['candidate','probe','split','scope','baseline','estimate_kind','fit_scope','fit_frames']}
        summary=dict(common,record_type='baseline_score',n=result['n'],outputs=result['outputs'])
        for key in ['accuracy','exact_match_accuracy','balanced_accuracy','macro_f1','micro_f1']:
            if key in result:summary[key]=result[key]
        if 'constant_prediction' in result:
            summary['constant_prediction']='|'.join(kind for kind,yes in zip(result['vocabulary'],result['constant_prediction']) if yes) or '(none)'
        rows.append(summary)
        for i,label in enumerate(result['vocabulary']):
            row=dict(common,record_type='baseline_type_score',label=label,n=result['n'],
                accuracy=result['per_label_accuracy'][i],balanced_accuracy=result['per_label_balanced_accuracy'][i])
            if 'constant_prediction' in result:row['predicted_positive']=result['constant_prediction'][i]
            if 'prediction_positive_probabilities' in result:row['prediction_positive_probability']=result['prediction_positive_probabilities'][i]
            for column,field in [('positive_support','positive_support'),('negative_support','negative_support'),
                                 ('tp','tp'),('tn','tn'),('fp','fp'),('fn','fn'),('f1','f1'),('recall','recall'),('precision','precision')]:
                source='per_label_'+field
                if source in result:row[column]=result[source][i]
            rows.append(row)
    return rows


def baseline_markdown(value):
    def percent(number):
        return f'{100*number:.3g}%' if 0<number<1e-6 else f'{100*number:.2f}%'
    labels=dict(constant_majority_bits='Constant: per-output majority',constant_modal_set='Constant: most frequent full set',
        constant_all_yes='Constant: always Yes',uniform_independent_random='Random: independent fair coins',
        training_prior_independent_random='Random: independent training frequencies',training_set_random='Random: sampled training label set')
    parts=['State-independent accuracy baselines use only fitting labels to choose predictions. The best constant for **per-output accuracy** is the per-output majority; the best constant for **exact-set accuracy** is the most frequent complete label set. For at-receptacle evaluation, parameters use only the matching at-receptacle fitting states. These baselines are shared across all three encoders.']
    for probe,split,title in [('holding_anything','probe_eval','Holding anything — all evaluation states'),
            ('current_receptacle_types','probe_eval','Receptacle types — all evaluation states'),
            ('current_receptacle_types','probe_eval_at_receptacle','Receptacle types — evaluation states at a receptacle')]:
        selected=[row for row in value['scores'] if row['probe']==probe and row['split']==split]
        parts.append(f'**{title}**')
        table=['| Baseline | Per-output accuracy | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 |',
               '| --- | ---: | ---: | ---: | ---: |']
        for row in selected:
            label=labels[row['baseline']]
            if 'constant_prediction' in row:
                names=[kind for kind,yes in zip(row['vocabulary'],row['constant_prediction']) if yes]
                if probe=='holding_anything':label+=' (Yes)' if names else ' (No)'
                elif row['baseline']!='constant_all_yes':label+=' ('+(', '.join(names) or 'empty set')+')'
            f1=percent(row['macro_f1']) if 'macro_f1' in row else '—'
            table.append(f"| {label} | {percent(row['accuracy'])} | {percent(row['exact_match_accuracy'])} | {percent(row['balanced_accuracy'])} | {f1} |")
        parts.append('\n'.join(table))
    parts.append('Random rows are **exact expected accuracies**, not scores from one random draw. Independent-frequency sampling uses one Bernoulli draw per output; sampling a complete training label set preserves type co-occurrence. Exact fair-coin set accuracy is `2^-27` for location. Expected F1 is omitted because F1 is nonlinear; plugging expected counts into F1 would not give its exact expectation. Optimizing a state-independent Bernoulli probability for expected per-output accuracy reduces to the majority constant, so randomization cannot improve that optimum. Constant all-Yes scores are included to contextualize positive F1 as well as accuracy.')
    return '\n\n'.join(parts)
