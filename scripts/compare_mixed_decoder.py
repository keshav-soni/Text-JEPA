"""Compare matched decoder predictions and estimate game-clustered intervals for score changes."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np
import torch

from decoder_task_io import task_rows
from prepare_decoder_tasks import ROOT
from score_decoder_tasks import normalized
from state_probe_common import digest, records, save


def compare(args, *, other_mixed=False):
    def load(path):
        return json.loads(path.read_text())

    baseline = args.prior_run if other_mixed else args.baseline
    inputs = [args.prior_results if other_mixed else args.baseline_results,args.out]
    metadata = [load(p/'test_predictions.meta.json') for p in inputs]
    for key in ('dataset_manifest_sha256','state_manifest_sha256','qwen_snapshot','split','tasks',
                'limit_per_task','max_new_tokens','generation','rows'):
        assert metadata[0][key] == metadata[1][key]
    assert metadata[1]['split']=='test' and metadata[1]['limit_per_task'] is None
    assert metadata[1]['dataset_manifest_sha256']==digest(args.data/'manifest.json')
    results = []
    for path, m, run in zip(inputs,metadata,[baseline,args.run],strict=True):
        assert m['predictions_sha256'] == digest(path/'test_predictions.jsonl')
        assert m['projection_sha256'] == digest(run/'projection.pt')
        preds = {r['id']:r for r in records(path/'test_predictions.jsonl')}
        assert len(preds)==m['rows']
        results.append(preds)
    assert results[0].keys()==results[1].keys()
    values = defaultdict(list)
    rows = [r for r in task_rows(args.data,'test') if r['task'] in metadata[0]['tasks']]
    assert len(rows)==len(results[0]) and {r['id'] for r in rows}==results[0].keys()
    for r in rows:
        task = r['task']
        answers = [normalized(a) for a in r['answers']]
        predictions = [normalized(pred[r['id']]['prediction']) for pred in results]
        pair = [int(p in answers) for p in predictions]
        group = (r['game'],*pair)
        values['test',task,'exact_match'].append(group)
        if task=='inverse':
            verb = answers[0].split()[0]
            values['test',task,'verb_match'].append((r['game'],*[int(bool(p) and p.split()[0]==verb) for p in predictions]))
            detail = 'valid_command' if r['admissible'] else 'invalid_command'
        elif task=='previous_valid':
            detail = 'recall_'+answers[0]
        elif task=='holding':
            detail = 'empty' if answers==['none'] else 'named_object'
        elif task=='object_location':
            detail = 'current_evidence' if r['evidence_timestep']==r['timestep'] else 'earlier_evidence'
        else:
            continue
        values['test',task,detail].append(group)

    recipe = load(args.run/'run.json')
    steps = recipe['steps']
    reconstruction_eval = args.run/f'eval_{steps:06d}_0_correct.json'
    reference_steps = load(baseline/'run.json').get('steps',1000)
    rec = [load(baseline/f'eval_{reference_steps:06d}_0_correct.json'),load(reconstruction_eval)]
    for a,b in zip(rec[0]['examples'],rec[1]['examples'],strict=True):
        assert all(a[k]==b[k] for k in ('target','trajectory_id','task_id','timestep'))
        for metric in ('exact_match','word_f1'):
            values['dev','reconstruction',metric].append((a['task_id'],a[metric],b[metric]))
    rng=np.random.default_rng(42)
    stats=[]
    for (split,task,metric),data in values.items():
        games,inv=np.unique([d[0] for d in data],return_inverse=True)
        n=np.bincount(inv)
        scores=np.asarray([d[1:] for d in data],dtype=float)
        differences=np.bincount(inv,weights=scores[:,1]-scores[:,0])
        draws=rng.integers(0,len(games),size=(2000,len(games)))
        intervals=np.quantile(differences[draws].sum(1)/n[draws].sum(1),[.025,.975])*100
        base,mixed=scores.mean(0)
        stats.append(dict(split=split,task=task,metric=metric,n=len(data),games=len(games),
                          **{'short_mixed' if other_mixed else 'reconstruction_only':base},mixed=mixed,delta_pp=100*(mixed-base),
                          delta_lower_pp=intervals[0],delta_upper_pp=intervals[1]))
    filename = 'comparison_to_short_mixed.csv' if other_mixed else 'comparison.csv'
    with (args.out/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    if other_mixed:
        return
    shutil.copyfile(reconstruction_eval,args.out/'reconstruction_dev.json')
    checkpoint=torch.load(args.run/'adapter.pt',map_location='cpu',weights_only=False)
    assert checkpoint['step']==steps and sum(checkpoint['seen'].values())==steps*recipe['batch_size']
    save(args.out/'training_summary.json',dict(recipe=load(args.run/'run.json'),
         samples=checkpoint['seen'],
         dev_loss_by_step={p.stem.split('_')[1]:load(p) for p in sorted(args.run.glob('dev_*.json'))},
         reconstruction_dev_ce={k:r['loss'] for k,r in zip(('reconstruction_only','mixed'),rec)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'results/alfworld/text-jepa/decoder_tasks/original_projector/current_state'
    p.add_argument('--baseline-results',type=Path,default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    p.add_argument('--run',type=Path,default=ROOT/'runs/modernbert_mixed_decoder_3k')
    p.add_argument('--data',type=Path,default=ROOT/'data/decoder_tasks/alfworld')
    p.add_argument('--out',type=Path,default=base)
    p.add_argument('--prior-run',type=Path,help='Optional shorter mixed-training run for a second paired comparison')
    p.add_argument('--prior-results',type=Path,help='Scored test outputs of the shorter run')
    args=p.parse_args()
    if bool(args.prior_run) != bool(args.prior_results):
        p.error('Supply --prior-run and --prior-results together')
    compare(args)
    if args.prior_run:
        compare(args,other_mixed=True)
