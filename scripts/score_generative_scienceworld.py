"""Join ScienceWorld text forecasts to the exact WM–LLM test panel and compare paired scores."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np
from decoder_task_io import rows
from generative_alfworld import ROOT, episodes
from score_scienceworld_phase_decoder import score, score_output
from state_probe_common import digest, save


def load(path):
    return json.loads(path.read_text())


def reading(observation):
    match=re.fullmatch(r'the thermometer measures a temperature of (-?\d+(?:\.\d+)?) degrees celsius[.]?',
                       observation.strip(),re.IGNORECASE)
    return match[1] if match else ''


def plot_horizons(out, prompted=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with (out/'metrics.csv').open() as stream:
        values={(int(r['horizon']),r['task'],r['method'],r['metric']):float(r['score'])
                for r in csv.DictReader(stream) if r['subset']=='all'}
    tasks=[('reconstruction','Observation word F1','word_f1'),('temperature','Temperature exact','exact'),
           ('inverse','Full command exact','exact'),('agent_location','Room exact','exact'),
           ('inventory_set','Carried items exact','exact')]
    fig,axes=plt.subplots(2,3,figsize=(11,6.4),sharex=True,sharey=True,layout='constrained')
    methods = [('generative','Generative SFT','o-','#007a75'),
               ('rollout','Latent WM + decoder','^--','#bc531f'),
               ('persistence','Unchanged start','s:','#737373')]
    if prompted:
        methods += [('zero_shot','Zero-shot','v--','#76589c'), ('three_shot','Three-shot','d:','#aa761c')]
    for ax,(task,title,metric) in zip(axes.flat,tasks):
        for method,label,style,color in methods:
            ax.plot(range(1,11),[values[h,task,method,metric] for h in range(1,11)],style,color=color,ms=3,label=label)
        ax.set_title(title)
        ax.set_ylim(-.025,1.03)
        ax.set_xticks([1,3,5,7,10])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y',alpha=.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc='center',frameon=False)
    fig.supxlabel('Recorded actions from the observed start')
    fig.savefig(out/'test_rollouts.png',dpi=160)
    plt.close(fig)


def load_forecast_answers(test, reader):
    obs, qa = {}, {}
    raw_files=load(test/'complete.json')['files']
    read_files=load(reader/'complete.json')
    for filename,sha in raw_files.items():
        path=test/filename
        assert digest(path)==sha and digest(reader/filename)==read_files[filename]
        for r in rows(path):
            key=r['trajectory_id'],r['start'],r['end']
            assert key not in obs
            obs[key]=dict(text=r['prediction'],terminated=r['terminated'])
        for r in rows(reader/filename):
            key=r['trajectory_id'],r['start'],r['end'],r['task']
            assert key not in qa
            qa[key]=r
    return obs, qa


def compare(args):
    run=args.run
    test=run/'test'
    reader=run/'reader_shared'
    reference=args.reference
    prior=load(reference/'provenance.json')
    predictions=reference/'predictions.jsonl.gz'
    assert digest(predictions)==prior['predictions_sha256']
    sft=load(run/'sft/config.json')
    forecast=load(test/'config.json')
    rc=load(reader/'config.json')
    assert forecast['dataset']==sft['dataset']==prior['dataset_manifest_sha256']==digest(args.bundle/'manifest.json')
    assert rc['reference_sha256']==digest(reference/'provenance.json') and rc['forecast_config_sha256']==digest(test/'config.json')
    assert rc['forecasts_sha256']==digest(test/'complete.json') and rc['projection_sha256']==prior['projection_sha256']
    assert forecast['split']=='test' and forecast['horizon']==10 and forecast['demo_ids']==[]
    assert Path(forecast['model']).resolve()==(run/'sft/epoch_5').resolve()
    traces=episodes(args.bundle)
    assert set(sft['train_ids'])==set(traces['train']) and set(forecast['trajectory_ids'])==set(traces['test'])
    assert set(sft['dev_ids'])<=set(traces['dev'])
    assert sft['transitions_per_epoch']==sum(len(ep.actions) for ep in traces['train'].values())
    assert sft['epochs']==5
    obs, qa = load_forecast_answers(test, reader)
    assert len(obs)==sum(max(0,len(ep.observations)-h) for ep in traces['test'].values() for h in range(1,11))
    args.out.mkdir(parents=True,exist_ok=True)
    raw=args.out/'predictions.jsonl.gz'
    tmp=raw.with_suffix('.tmp')
    games=defaultdict(lambda:defaultdict(lambda:[0.,0]))
    primary=dict(reconstruction='word_f1',agent_location='exact',inventory_set='exact',inverse='exact',temperature='exact')
    latent_obs={(r['trajectory_id'],r['start'],r['end']):r['predictions']['rollout']
                for r in rows(predictions) if r['horizon'] and r['task']=='reconstruction'}
    assert latent_obs.keys()==obs.keys()
    n=0
    with gzip.open(tmp,'wt',compresslevel=5) as stream:
        for row in rows(predictions):
            tid,s,t,h,task=(row[k] for k in ('trajectory_id','start','end','horizon','task'))
            key=tid,s,t
            assert t-s==h
            preds=row['predictions']
            if h:
                if task=='reconstruction':
                    output=obs[key]
                else:
                    q=qa.pop((*key,task))
                    output=q['prediction']
                    if task=='inverse':
                        preds['generative_successor_only']=q['successor_only']
                if task=='temperature':
                    preds['generative_reading_from_observation']=dict(text=reading(obs[key]['text']),terminated=obs[key]['terminated'])
                    preds['latent_reading_from_observation']=dict(text=reading(latent_obs[key]['text']),
                                                                terminated=latent_obs[key]['terminated'])
            else:
                # Both models see the real starting prefix. Direct observation at h=0 is an input copy.
                output = (dict(text=traces['test'][tid].observations[s],terminated=True) if task=='reconstruction'
                          else preds['encoded'])
                if task=='inverse':
                    preds['generative_successor_only']=preds['encoded_successor_only']
            preds['generative']=output
            if h==3:
                answer,=row['answers']
                metric=primary[task]
                pair=games[task][row['game']]
                pair[0]+=score_output(task,output['text'],answer)[metric]-score_output(task,preds['rollout']['text'],answer)[metric]
                pair[1]+=1
            stream.write(json.dumps(row)+'\n')
            n+=1
    assert n==prior['task_windows'] and not qa
    tmp.replace(raw)
    prov=dict(dataset_manifest_sha256=sft['dataset'],reference_sha256=digest(predictions),
              projection_sha256=prior['projection_sha256'],predictions_sha256=digest(raw),task_windows=n,
              forecast_windows=len(obs),forecast_config_sha256=digest(test/'config.json'),
              reader_config_sha256=digest(reader/'config.json'),sft_config_sha256=digest(run/'sft/config.json'),
              comparison_source_sha256=digest(__file__),epoch5_weights=forecast['weights'])
    save(args.out/'provenance.json',prov)
    score(argparse.Namespace(bundle=args.bundle,eval=args.out,out=args.out))
    intervals=[]
    for task,variations in sorted(games.items()):
        mat=np.array([variations[g] for g in sorted(variations)])
        picks=np.random.default_rng(42).integers(len(mat),size=(2000,len(mat)))
        totals=mat[picks].sum(1)
        low,high=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
        intervals.append(dict(task=task,metric=primary[task],games=len(mat),windows=int(mat[:,1].sum()),
                              generative_minus_latent=float(mat[:,0].sum()/mat[:,1].sum()),low95=float(low),high95=float(high)))
    save(args.out/'generative_vs_latent_h3.json',intervals)
    save(args.out/'training.json',dict(recipe={k:v for k,v in sft.items() if k not in ('train_ids','dev_ids')},
         train_trajectories=len(sft['train_ids']),dev_diagnostic_trajectories=len(sft['dev_ids']),
         initial=load(run/'sft/preflight.json'),epochs=[load(run/f'sft/epoch_{i}/metrics.json') for i in range(1,6)]))
    plot_horizons(args.out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=ROOT/'data/decoder_tasks/scienceworld_phase')
    p.add_argument('--run',type=Path,default=ROOT/'runs/scienceworld_phase/generative')
    p.add_argument('--reference',type=Path,default=ROOT/'results/scienceworld/text-jepa/phase_change/decoder')
    p.add_argument('--out',type=Path,default=ROOT/'results/scienceworld/generative_wm/phase_change')
    compare(p.parse_args())
