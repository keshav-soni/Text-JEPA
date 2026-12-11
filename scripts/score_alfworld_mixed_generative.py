"""Score the mixed generator and three observation-only SFT controls on paired windows."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from alfworld_mixed_generative_data import DATA, REFERENCE, ROOT, RUN
from decoder_task_io import rows
from evaluate_alfworld_mixed_generative import BASELINE, EVAL
from generative_alfworld import episodes
from score_decoder_rollouts import word_f1
from score_decoder_tasks import normalized
from state_probe_common import digest

OUT=ROOT/'results/alfworld/generative_wm/mixed_task_sft'
PREVIOUS=OUT.parent/'sft_reader_comparison'
METHODS=('mixed_self','sft_self','sft_original','sft_wm')


def key(r):
    return (r['trajectory_id'],r['start'],r['end'],r.get('task','inverse'))


def load_prior():
    info=json.loads((PREVIOUS/'provenance.json').read_text())
    assert digest(PREVIOUS/'predictions.jsonl.gz')==info['files_sha256']['predictions.jsonl.gz']
    baseline={key(r):r for r in rows(PREVIOUS/'predictions.jsonl.gz')}
    assert len(baseline)==158168
    mask=PREVIOUS/'masked_inverse'
    meta=json.loads((mask/'provenance.json').read_text())
    assert digest(mask/'predictions.jsonl.gz')==meta['output_hashes']['predictions.jsonl.gz']
    updated=0
    for r in rows(mask/'predictions.jsonl.gz'):
        b=baseline[key(r)]
        assert r['answers']==b['answers'] and all(b['predictions'][m]==r['predictions'][m] for m in ('sft_qwen','original_qwen'))
        b['predictions']['wm_encoder_decoder']=r['predictions']['wm_encoder_decoder']
        updated+=1
    assert updated==31899
    return baseline


def main(new_projector):
    OUT.mkdir(parents=True,exist_ok=True)
    meta=json.loads((EVAL/'complete.json').read_text())
    source=json.loads((BASELINE/'complete.json').read_text())
    prior=load_prior()
    data=episodes()['dev']
    new_wm=RUN/'sft_latest_wm_reader'
    if new_projector:
        wm_meta=json.loads((new_wm/'complete.json').read_text())
        assert wm_meta['projection_sha256']==json.loads((REFERENCE/'training_summary.json').read_text())['projection_sha256']
    stats=[]
    temp=OUT/'predictions.tmp'
    with gzip.open(temp,'wt',compresslevel=6) as f:
        for h in range(1,11):
            grouped=defaultdict(list)
            qa=EVAL/f'qa_{h:02d}.jsonl.gz'
            forecast=EVAL/f'forecast_{h:02d}.jsonl.gz'
            saved=BASELINE/f'horizon_{h:02d}.jsonl.gz'
            assert all(digest(p)==meta['files'][p.name] for p in (qa,forecast))
            assert digest(saved)==source['files'][saved.name]
            if new_projector:
                path=new_wm/f'qa_{h:02d}.jsonl.gz'
                assert digest(path)==wm_meta['files'][path.name]
                wm={key(r):r for r in rows(path)}
            old={(r['trajectory_id'],r['start'],r['end']):r for r in rows(saved)}
            def add(r,task,answers,predictions):
                tid=r['trajectory_id']
                assert r['horizon']==h==r['end']-r['start']
                ep=data[tid]
                clean=set(map(normalized,answers))
                exact=[float(normalized(v) in clean) for v in predictions]
                if task=='reconstruction':
                    assert len(set(predictions[1:]))==1
                    for name,vals in (('word_f1',[word_f1(v,answers[0]) for v in predictions]),
                                      ('exact',[float(v==answers[0]) for v in predictions])):
                        grouped[task,name,'all'].append((ep.game,vals))
                else:
                    grouped[task,'exact','all'].append((ep.game,exact))
                    if task=='previous_valid':
                        grouped[task,'exact',{'yes':'valid','no':'invalid'}[answers[0]]].append((ep.game,exact))
                    if task=='inverse':
                        verb=normalized(answers[0]).split()[:1]
                        grouped[task,'verb_match','all'].append((ep.game,[float(normalized(v).split()[:1]==verb) for v in predictions]))
                x=dict(trajectory_id=tid,game=ep.game,start=r['start'],end=r['end'],horizon=h,task=task,
                       answers=answers,predictions=dict(zip(METHODS,predictions,strict=True)))
                f.write(json.dumps(x,separators=(',',':'))+'\n')
            for r in rows(forecast):
                original=old.pop((r['trajectory_id'],r['start'],r['end']))
                add(r,'reconstruction',[data[r['trajectory_id']].observations[r['end']]],
                    [r['prediction'],*[original['prediction']]*3])
            assert not old
            for r in rows(qa):
                baseline=prior.pop(key(r))
                assert baseline['answers']==r['answers']
                p=baseline['predictions']
                reader=p['wm_encoder_decoder']
                if new_projector:
                    record=wm.pop(key(r))
                    assert record['answers']==r['answers']
                    reader=record['prediction']
                add(r,r['task'],r['answers'],[r['prediction'],p['sft_qwen'],p['original_qwen'],reader])
            if new_projector: assert not wm
            for (task,metric,subset),points in sorted(grouped.items()):
                values=np.array([v for _,v in points])
                names,ids=np.unique([g for g,_ in points],return_inverse=True)
                n=np.bincount(ids)
                draws=np.random.default_rng(42).integers(len(names),size=(2000,len(names)))
                row=dict(horizon=h,task=task,metric=metric,subset=subset,windows=len(points),games=len(names))
                row.update(zip(METHODS,values.mean(axis=0)))
                for i,method in enumerate(METHODS[1:],1):
                    diff=values[:,0]-values[:,i]
                    totals=np.bincount(ids,weights=diff)
                    lo,hi=np.quantile(totals[draws].sum(1)/n[draws].sum(1),[.025,.975])
                    row.update({f'delta_vs_{method}':float(diff.mean()),f'low95_vs_{method}':lo,f'high95_vs_{method}':hi})
                stats.append(row)
            valid={r['subset']:r for r in stats if r['horizon']==h and r['task']=='previous_valid'}
            row={k:valid['all'][k] for k in ('horizon','task','subset','windows','games')}
            row['metric']='balanced_accuracy'
            for method in METHODS: row[method]=(valid['valid'][method]+valid['invalid'][method])/2
            for method in METHODS[1:]: row[f'delta_vs_{method}']=row['mixed_self']-row[method]
            stats.append(row)
    assert not prior
    temp.replace(OUT/'predictions.jsonl.gz')
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    counts={}
    for step in (40,53):
        counts[step]=json.loads((RUN/f'model/update_{step}/metrics.json').read_text())
        assert counts[step]['updates']==step
    for task in ('reconstruction','inverse'):
        assert sum(period['counts'][task] for period in counts.values())==63655
    assert sum(n for period in counts.values() for task,n in period['counts'].items()
               if task not in ('reconstruction','inverse'))==63655
    training_config=json.loads((RUN/'model/config.json').read_text())
    manifests=dict(dataset_sha256=digest(DATA/'manifest.json'),mixed_eval_sha256=digest(EVAL/'complete.json'),
                   previous_sft_forecasts_sha256=digest(BASELINE/'complete.json'),
                   baseline_reader_mode='latest_fig2_masked_training' if new_projector else 'previous_with_inverse_masked_at_eval',
                   baseline_wm_projection=wm_meta['projection_sha256'] if new_projector else json.loads((BASELINE/'reader_shared/config.json').read_text())['projection'],
                   training_periods_ending_at_update=counts,training_config={k:v for k,v in training_config.items() if k!='ids'},
                   score_file_sha256=digest(OUT/'metrics.csv'),predictions_sha256=digest(OUT/'predictions.jsonl.gz'))
    (OUT/'provenance.json').write_text(json.dumps(manifests,indent=2)+'\n')
    for r in stats:
        if r['horizon']==3 and r['subset']=='all':
            print(r['task'],r['metric'],r['windows'],*[round(float(r[m])*100,2) for m in METHODS],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-projector',action='store_true')
    main(parser.parse_args().new_projector)
