"""Summarize matched decoder windows, with paired game-level bootstrap intervals."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_decoder_rollouts import METHODS, RESULTS
from score_decoder_tasks import normalized
from state_probe_common import digest


def word_f1(text, target):
    a, b = Counter(text.split()), Counter(target.split())
    return 2*sum((a & b).values())/max(1,sum(a.values())+sum(b.values()))


def scores(out):
    path = out/'predictions.jsonl.gz'
    manifest = json.loads((out/'provenance.json').read_text())
    assert digest(path) == manifest['predictions_sha256']
    with gzip.open(path,'rt') as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == manifest['task_windows']
    origins = {(r['trajectory_id'],r['end'],r['task']):r['answers'] for r in rows if r['horizon']==0}
    groups = defaultdict(list)
    windows = defaultdict(list)
    for r in rows:
        h, task, preds, refs = r['horizon'], r['task'],r['predictions'],r['answers']
        assert h == r['end']-r['start'] and set(preds)==set(METHODS)
        if h==0:
            assert all(preds[m]==preds['encoded'] for m in METHODS)
        texts = [preds[m]['text'] for m in METHODS]
        outputs = [normalized(p) for p in texts]
        answers = [normalized(a) for a in refs]
        metrics = {'exact_match':[float(x in answers) for x in outputs]}
        if task=='reconstruction':
            metrics['exact_match'] = [float(p==refs[0]) for p in texts]
            metrics['word_f1'] = [word_f1(p,refs[0]) for p in texts]
            metrics['hit_token_cap'] = [float(not preds[m]['terminated']) for m in METHODS]
            windows[h].append(r['game'])
        if task=='inverse':
            metrics['verb_match'] = [float(x.split()[:1]==answers[0].split()[:1]) for x in outputs]
        if task in ('reconstruction','inverse') and r['end'] > 0:
            valid, = origins[r['trajectory_id'],r['end'],'previous_valid']
            metrics['exact_after_valid' if valid=='yes' else 'exact_after_invalid'] = metrics['exact_match']
        if task=='previous_valid':
            metrics['recall_'+answers[0]] = metrics['exact_match']
        if task=='holding':
            metrics['empty' if answers==['none'] else 'named_object'] = metrics['exact_match']
        if task in ('holding','agent_location') and refs!=origins[r['trajectory_id'],r['start'],task]:
            metrics['changed'] = metrics['exact_match']
        for metric, values in metrics.items():
            groups[h,task,metric].append((r['game'],values))
    stats = []
    rng = np.random.default_rng(42)
    for h, games_by_window in sorted(windows.items()):
        games = sorted(set(games_by_window))
        ids = {game:i for i,game in enumerate(games)}
        # The same game draws are used across methods and validity classes.
        draws = rng.integers(0,len(games),size=(2000,len(games)))
        validity = {}
        def append(task,metric,n,ngame,avg,replicates):
            row = dict(horizon=h,task=task,metric=metric,n=n,games=ngame,**dict(zip(METHODS,avg,strict=True)))
            for name,col in [('encoded',0),('persistence',2)]:
                effect = replicates[:,1]-replicates[:,col]
                low, high = np.nanquantile(effect,[.025,.975])
                row.update({f'rollout_minus_{name}_pp':100*(avg[1]-avg[col]),
                            f'vs_{name}_low95_pp':100*low, f'vs_{name}_high95_pp':100*high})
            stats.append(row)
        for (horizon,task,metric),data in sorted(groups.items()):
            if horizon!=h:
                continue
            indices = [ids[g] for g,_ in data]
            values = np.array([v for _,v in data])
            totals = np.zeros((len(games),len(METHODS)))
            np.add.at(totals,indices,values)
            counts = np.bincount(indices,minlength=len(games))
            boot_counts = counts[draws].sum(axis=1)[:,None]
            with np.errstate(invalid='ignore'):
                boot = totals[draws].sum(axis=1)/boot_counts
            avg = values.mean(axis=0)
            append(task,metric,len(data),np.count_nonzero(counts),avg,boot)
            if task=='previous_valid':
                validity[metric] = (avg,boot,len(data),np.count_nonzero(counts))
        if {'recall_no','recall_yes'} <= validity.keys():
            v,y = validity['recall_no'],validity['recall_yes']
            append('previous_valid','balanced_accuracy',*validity['exact_match'][2:],
                   (v[0]+y[0])/2,(v[1]+y[1])/2)
    with (out/'metrics.csv').open('w') as stream:
        w = csv.DictWriter(stream,fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    return stats, windows


def plot(out, stats, windows):
    panels = [('reconstruction','word_f1','Observation word F1'),('agent_location','exact_match','Agent location'),
              ('holding','exact_match','Held object'),('object_location','exact_match','Object location'),
              ('previous_valid','balanced_accuracy','Validity · balanced accuracy'),('inverse','exact_match','Inverse action')]
    fig, axes = plt.subplots(2,3,figsize=(12,6.5),sharex=True,sharey=True)
    for ax,(task,metric,title) in zip(axes.flat,panels,strict=True):
        points = [r for r in stats if (r['task'],r['metric'])==(task,metric)]
        for method,label,color,style in zip(METHODS,['Encoded endpoint','Dynamics rollout','Unchanged start'],
                                            ['#176497','#ba441d','#53665a'],['--','-','-.'],strict=True):
            ax.plot([r['horizon'] for r in points],[100*r[method] for r in points],style,
                    marker='o',ms=3,color=color,label=label)
        ax.set_title(title)
        ax.set_ylim(-3,103)
        ax.set_xticks(range(0,11,2))
        ax.grid(alpha=.18)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    fig.supxlabel('Environment steps ahead',y=.085)
    fig.supylabel('Score (%)')
    counts = '   ·   '.join(f'{h}: {len(ws)}' for h,ws in sorted(windows.items()))
    fig.text(.5,.022,'Eligible windows by horizon   '+counts,ha='center',fontsize=9)
    fig.tight_layout(rect=[.02,.12,1,.92])
    fig.savefig(out/'scores_by_horizon.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=RESULTS/'heldout_rollouts')
    out = p.parse_args().out
    stats, windows = scores(out)
    plot(out,stats,windows)
