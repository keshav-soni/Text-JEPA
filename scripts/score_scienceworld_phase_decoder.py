"""Score held-out decoder generations on the phase-change corpus."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np
from decoder_task_io import rows
from score_decoder_rollouts import word_f1
from state_probe_common import digest, save


def number(text):
    match = re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)', text.strip())
    return float(match[0]) if match else None


def item_set(text):
    words = [s.strip().lower().rstrip('.') for s in text.split(',')]
    if words == ['none']:
        return set()
    if any(not w or w == 'none' for w in words):
        return None
    return set(words)


def score_output(task, text, answer):
    norm = ' '.join(text.lower().strip().rstrip('.').split())
    if task == 'reconstruction':
        return dict(exact=float(text.strip() == answer.strip()), word_f1=word_f1(text, answer))
    if task == 'inventory_set':
        gold, pred = item_set(answer), item_set(text)
        if gold is None:
            raise ValueError(f'Invalid reference inventory {answer!r}')
        f1 = 0 if pred is None else 2*len(pred & gold)/max(1,len(pred)+len(gold))
        return dict(exact=float(pred == gold), item_f1=1. if pred == gold else f1)
    if task == 'temperature':
        pred, target = number(text), float(answer)
        return dict(exact=float(pred == target), numeric=float(pred is not None),
                    mae_celsius=abs(pred-target) if pred is not None else None)
    scores = dict(exact=float(norm == answer.lower()))
    if task == 'inverse':
        scores['verb'] = float(norm.split()[:1] == answer.lower().split()[:1])
    return scores


def metadata(bundle):
    traces = defaultdict(list)
    for fr in rows(bundle/'frames.jsonl.gz'):
        if fr['split'] == 'test':
            traces[fr['trajectory_id']].append(fr)
    facts = defaultdict(dict)
    for row in rows(bundle/'state_test.jsonl.gz'):
        facts[row['trajectory_id'],row['timestep']][row['task']] = row['answers'][0]
    collision = defaultdict(set)
    for tid, trace in traces.items():
        last = None
        for t, fr in enumerate(trace):
            info = facts[tid,t]
            info['previous_temperature'] = last
            if 'temperature' in info:
                last = info['temperature']
                if t >= 3:
                    key = (fr['goal'],tuple(s['action'] for s in trace[t-3:t]))
                    collision[key].add(last)
                    info['command_key'] = key
            info['last_temperature'] = last
    return traces, facts, {key for key,values in collision.items() if len(values)>1}


def score(args):
    provenance = json.loads((args.eval/'provenance.json').read_text())
    path = args.eval/'predictions.jsonl.gz'
    assert digest(path) == provenance['predictions_sha256']
    assert digest(args.bundle/'manifest.json') == provenance['dataset_manifest_sha256']
    train_inverse = args.bundle/'inverse_train.jsonl.gz'
    dataset = json.loads((args.bundle/'manifest.json').read_text())
    assert digest(train_inverse) == dataset['sha256'][train_inverse.name]
    training_commands = {r['answers'][0] for r in rows(train_inverse)}
    traces, facts, collisions = metadata(args.bundle)
    aggregates = defaultdict(lambda: [0.,0])
    # Store one paired primary-score difference per test variation for resampling whole variations.
    paired = defaultdict(lambda: defaultdict(lambda: [0.,0]))
    primary = dict(reconstruction='word_f1',inventory_set='exact',agent_location='exact',
                   inverse='exact',temperature='exact')
    nrows = 0
    for row in rows(path):
        nrows += 1
        h,t,s,task = (row[k] for k in ('horizon','end','start','task'))
        tid = row['trajectory_id']
        assert t-s == h and 0 <= s <= t < len(traces[tid])
        start, end = facts[tid,s], facts[tid,t]
        answer, = row['answers']
        trace = traces[tid]
        if task in end:
            assert answer == end[task]
        elif task == 'inverse':
            assert t>0 and answer == trace[t-1]['action']
        else:
            assert task == 'reconstruction' and answer == trace[t]['obs']
        preds = row['predictions']
        if h==0:
            assert preds['encoded']==preds['rollout']==preds['persistence']
        subsets = ['all']
        if task in ('agent_location','inventory_set') and answer != start[task]:
            subsets.append('changed')
            if task == 'inventory_set' and 'thermometer' in item_set(start[task]):
                subsets.append('changed_after_thermometer_pickup')
        if task == 'agent_location':
            subsets.append('room/'+answer)
        if task == 'inverse':
            subsets.append('verb/'+answer.split()[0])
            subsets.append('command_seen_in_train' if answer in training_commands else 'command_unseen_in_train')
        if task == 'reconstruction':
            subsets.append('long_description' if len(answer.split())>=50 else 'short_feedback')
        if task == 'temperature':
            last = start['last_temperature']
            if h > 0 and last is not None:
                preds['copy_last'] = dict(text=last,terminated=True)
                subsets.append('prior_reading_available')
                if last != answer:
                    subsets.append('changed_since_start_reading')
            if end['previous_temperature'] is not None and end['previous_temperature'] != answer:
                subsets.append('changed_since_previous_measurement')
            if h==3 and end.get('command_key') in collisions:
                subsets.append('same_goal_and_commands_multiple_temperatures')
        values = {}
        for method,out in preds.items():
            scores = score_output(task, out['text'], answer)
            scores['terminated'] = float(out['terminated'])
            values[method] = scores[primary[task]]
            for subset in subsets:
                for metric, value in scores.items():
                    if value is not None:
                        agg = aggregates[h,task,subset,method,metric]
                        agg[0] += value
                        agg[1] += 1
        if h==3:
            for baseline in ['persistence','encoded']:
                stat = paired[task,baseline][row['game']]
                stat[0] += values['rollout']-values[baseline]
                stat[1] += 1
    assert nrows==provenance['task_windows']
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/'metrics.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['horizon','task','subset','method','metric','count','score'])
        for key,(total,count) in sorted(aggregates.items()):
            writer.writerow([*key,count,total/count])
    intervals = []
    for (task,baseline),by_game in sorted(paired.items()):
        mat = np.asarray([by_game[k] for k in sorted(by_game)])
        draws = np.random.default_rng(42).integers(len(mat),size=(2000,len(mat)))
        sums = mat[draws].sum(1)
        low,high = np.quantile(sums[:,0]/sums[:,1], [.025,.975])
        intervals.append(dict(task=task, metric=primary[task], baseline=baseline, games=len(mat),
                              difference=mat[:,0].sum()/mat[:,1].sum(),low95=float(low),high95=float(high)))
    save(args.out/'paired_h3.json',intervals)
    save(args.out/'provenance.json',dict(**provenance,scorer_sha256=digest(Path(__file__))))
    print('Scored',nrows,'test task/window pairs',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--eval',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    score(p.parse_args())
