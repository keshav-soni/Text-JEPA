"""Pair verified per-window predictions and render the observation/state paper figures."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from decoder_task_io import rows
from score_decoder_rollouts import word_f1
from score_decoder_tasks import normalized
from score_scienceworld_phase_decoder import score_output
from state_probe_common import digest, save

ALF = [('holding','Held object'),('previous_valid','Previous command validity'),('object_location','Object location')]
SCI = [('inventory_set','Carried items'),('temperature','Temperature (°C)')]
BABYAI = [('front_tile','Tile directly ahead'),('relative_heading','Relative heading'),
          ('last_sighting_recency','Last-sighting recency'),('remembered_landmark_position','Remembered landmark position')]
STYLES = {
    'rollout': ('Action-conditioned rollout','#006F84','-','o'),
    'encoded': ('Encoded endpoint','#B05518','--','s'),
    'persistence': ('Persistent state','#68568B',':',''),
    'bert_wm': ('BERT-WM','#006F84','-','o'),
    'zero': ('Zero-shot','#777777','-',''),
    'icl': ('ICL (3 trajectories)','#929292','--',''),
    'sft': ('SFT','#674586','-','^'),
}


def score(task, pred, answers, science):
    if task=='reconstruction':
        return word_f1(pred,answers[0])
    if science:
        return score_output(task,pred,answers[0])['exact']
    return float(normalized(pred) in {normalized(a) for a in answers})


def render(table, panels, methods, horizons, output):
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':9,'pdf.fonttype':42,
                         'text.color':'#202528','xtick.color':'#202528','ytick.color':'#202528'})
    fig=plt.figure(figsize=(16/2.54,3.72))
    fig.subplots_adjust(left=.095,right=.98,bottom=.14,top=.82,wspace=.18,hspace=.42)
    grid=fig.add_gridspec(2,6)
    positions=[(0,0),(0,3),(1,0),(1,3)] if len(panels)==4 else [(0,0),(0,2),(0,4),(1,1),(1,3)]
    width=3 if len(panels)==4 else 2
    left_column = {0:positions[0][1],1:next(col for row,col in positions if row==1)}
    for (task,title),(row,col) in zip(panels,positions,strict=True):
        ax=fig.add_subplot(grid[row,col:col+width])
        ax.set_title(title,fontsize=9.7,pad=4)
        ax.grid(axis='y',color='#D3D8DA',linewidth=.45)
        ax.spines[:].set_visible(False)
        ax.set(ylim=(-2,105),xlim=(horizons[0]-.16,7.16),xticks=horizons,yticks=range(0,101,25))
        ax.tick_params(length=0,pad=2.5,labelbottom=row==1,labelleft=col==left_column[row])
        for method in methods:
            label,color,ls,marker=STYLES[method]
            vals=[100*table[h,task][method] for h in horizons]
            assert all(0<=v<=100 for v in vals)
            line,=ax.plot(horizons,vals,label=label,color=color,ls=ls,marker=marker,ms=2.5,
                          lw=1.65 if method in ('rollout','bert_wm','sft') else 1.35,
                          zorder=3 if method in ('bert_wm','sft') else 2,
                          mfc='white' if marker=='s' else color,markevery=(1 if marker=='s' else 0,2))
            np.testing.assert_array_equal(line.get_ydata(),vals)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.995),ncol=len(methods),
               frameon=False,handlelength=2.3,handletextpad=.45,columnspacing=1.35)
    fig.text(.018,.48,'Score (%)',rotation=90,ha='center',va='center',size=9.5)
    fig.text(.53,.028,'Rollout horizon (actions)',ha='center',size=9.5)
    fig.savefig(output.with_suffix('.pdf'),metadata={'Title':output.stem})
    fig.savefig(output.with_suffix('.png'),dpi=180)
    plt.close(fig)


def key(r):
    return r['trajectory_id'],r['start'],r['end'],r['task']


def main(args):
    science=args.environment=='scienceworld'
    panels=[('reconstruction','Observation reconstruction (F1)'),('agent_location','Agent room' if science else 'Agent location'),
            *(SCI if science else ALF)]
    if args.environment=='babyai':
        panels=[('reconstruction','Observation reconstruction (F1)'),*BABYAI]
    generative=bool(args.readers)
    methods=('bert_wm','zero','icl','sft') if generative else ('rollout','encoded','persistence')
    horizons=list(range(int(generative),8))
    tasks={t for t,_ in panels}
    args.out.mkdir(parents=True,exist_ok=True)
    projection_file=args.latent/'predictions.jsonl.gz'
    provenance=json.loads((args.latent/'provenance.json').read_text())
    assert digest(projection_file)==provenance['predictions_sha256']
    assert provenance['horizons']==list(range(8))
    data={key(r):r for r in rows(projection_file) if r['horizon'] in horizons}
    assert len(data)==sum(1 for r in rows(projection_file) if r['horizon'] in horizons)
    assert {k[3] for k in data}==tasks
    repo=Path(__file__).resolve().parents[1]
    dataset=repo/'data/decoder_tasks'/('scienceworld_phase' if science else args.environment)
    manifest=json.loads((dataset/'manifest.json').read_text())
    assert digest(dataset/'manifest.json')==(provenance.get('dataset_manifest_sha256') or provenance['dataset_sha256'])
    expected=set()
    for name in ['frames.jsonl.gz','state_test.jsonl.gz']:
        assert digest(dataset/name)==manifest['sha256'][name]
        for record in rows(dataset/name):
            if name=='frames.jsonl.gz':
                if record['split']!='test':
                    continue
                task,answers='reconstruction',[record['obs']]
            else:
                task,answers=record['task'],record['answers']
            t=record['timestep']
            for h in horizons:
                if t<h:
                    break
                k=(record['trajectory_id'],t-h,t,task)
                assert k not in expected and data[k]['answers']==answers
                expected.add(k)
    assert expected==data.keys()
    input_hashes={}
    if generative:
        for method,root in zip(methods[1:],args.readers,strict=True):
            files=json.loads((root/'complete.json').read_text())['files']
            input_hashes[method]={}
            seen=set()
            for h in horizons:
                name=f'horizon_{h:02d}.jsonl.gz'
                assert digest(root/name)==files[name]
                input_hashes[method][name]=files[name]
                for r in rows(root/name):
                    if r['task']=='inverse' and args.environment=='alfworld' and method in ('zero','icl'):
                        continue
                    k=key(r)
                    ref=data[k]
                    assert r['answers']==ref['answers'] and ref['horizon']==h and k not in seen
                    ref[method]=r['prediction']
                    seen.add(k)
            assert seen==data.keys()
    sums=defaultdict(lambda:defaultdict(lambda:np.zeros(len(methods)+1)))
    paired=args.out/'paired_predictions.jsonl.gz'
    writer=gzip.open(paired.with_suffix('.tmp'),'wt') if generative else None
    try:
        for r in data.values():
            task,h=r['task'],r['horizon']
            if generative:
                preds=[r['predictions']['rollout']['text'],*[r[m] for m in methods[1:]]]
                writer.write(json.dumps(dict(trajectory_id=r['trajectory_id'],start=r['start'],end=r['end'],game=r['game'],
                    task=task,horizon=h,answers=r['answers'],predictions=dict(zip(methods,preds))))+'\n')
            else:
                preds=[r['predictions'][m]['text'] for m in methods]
                if h==0:
                    assert len(set(preds))==1
            sums[h,task][r['game']] += [1,*[score(task,p,r['answers'],science) for p in preds]]
    finally:
        if writer:
            writer.close()
    if writer:
        paired.with_suffix('.tmp').replace(paired)
    table={}
    for (h,task),groups in sorted(sums.items()):
        arr=np.stack(list(groups.values()))
        total=arr.sum(0)
        row=dict(horizon=h,task=task,metric='word_f1' if task=='reconstruction' else 'exact_match',
                 n=int(total[0]),games=len(groups),**dict(zip(methods,total[1:]/total[0])))
        draws=np.random.default_rng(42).integers(len(arr),size=(2000,len(arr)))
        sample=arr[draws].sum(1)
        for i,m in enumerate(methods[1:],2):
            diffs=100*(sample[:,i]-sample[:,1])/sample[:,0]
            lo,hi=np.quantile(diffs,[.025,.975])
            row.update({f'{m}_minus_{methods[0]}_pp':100*(row[m]-row[methods[0]]),f'{m}_low95_pp':lo,f'{m}_high95_pp':hi})
        table[h,task]=row
    assert set(table)=={(h,t) for h in horizons for t in tasks}
    if generative:
        with (args.latent/'metrics.csv').open() as f:
            reference={(int(r['horizon']),r['task'],r['metric']):r for r in csv.DictReader(f)}
        for (h,t),row in table.items():
            baseline=reference[h,t,row['metric']]
            assert int(baseline['n'])==row['n']
            np.testing.assert_allclose(float(baseline['rollout']),row['bert_wm'],rtol=0,atol=1e-10)
    with (args.out/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=next(iter(table.values())).keys())
        w.writeheader()
        w.writerows(table.values())
    stem=args.environment+('_generative_wm_comparison' if generative else '_decoder_evaluation')
    render(table,panels,methods,horizons,args.out/stem)
    save(args.out/'figure_provenance.json',dict(source=digest(__file__),latent_predictions=digest(projection_file),
         projection_sha256=provenance['projection_sha256'],generative_files=input_hashes,
         metrics_sha256=digest(args.out/'metrics.csv'),figure_sha256=digest(args.out/(stem+'.pdf')),
         horizons=horizons,tasks=sorted(tasks),paired_windows=len(data)))
    name = {'scienceworld':'ScienceWorld','alfworld':'ALFWorld','babyai':'BabyAI'}[args.environment]
    model_text = (
        'BERT-WM uses the action-conditioned forecast from the observation/state projector. '
        'Zero-shot, three-trajectory ICL and full-weight mixed SFT each answer from their own generated histories. '
        'ICL includes training demonstrations in the forecast prompt. All three use the same direct QA prompt. '
        'Qwen SFT saw 96,000 next observations and 96,000 state answers.'
        if generative else
        'One projector trained on observed-state vectors for 3,000 updates with 96,000 current-observation reconstructions '
        'and 96,000 state answers. Encoded endpoint, action-conditioned rollout and persistent starting state use the same projector.'
    )
    doc = [f'# {name} observation and state evaluation', '', model_text, '',
           f'All methods use the same eligible held-out windows through horizon 7. Figure scores use observation word F1 '
           'and exact state answers. The CSV records window counts, number of games or variations, and paired 95% intervals '
           'from 2,000 resamples of whole games or variations.','',f'[Vector figure]({stem}.pdf) · [Per-horizon scores](metrics.csv) · '
           '[Figure provenance](figure_provenance.json)', '', '## Three-action results', '',
           '| Task | Windows | ' + ' | '.join(STYLES[m][0] for m in methods) + ' |',
           '|---|---:|'+'---:|'*len(methods)]
    for task,title in panels:
        r=table[3,task]
        doc.append('| '+' | '.join([title,str(r['n']),*[f"{100*r[m]:.1f}%" for m in methods]])+' |')
    if args.environment=='babyai':
        from os.path import relpath
        runner=relpath(repo/'scripts/run_babyai_observation_state.sh', args.out)
        labels=relpath(dataset/'README.md', args.out)
        doc.extend(['', 'The four state questions cover the tile ahead, heading relative to episode start, '
                    'and the recency and position of a non-mission landmark within the last 16 observations. '
                    'Greedy decoding uses a 256-token cap for observations and 192 for state answers.',
                    '', f'[Training and evaluation script]({runner}) · [Question definitions]({labels})'])
    (args.out/'README.md').write_text('\n'.join(doc)+'\n')
    print(stem,len(data),'paired task/windows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('environment',choices=['alfworld','scienceworld','babyai'])
    p.add_argument('--latent',type=Path,required=True)
    p.add_argument('--readers',type=Path,nargs=3,metavar=('ZERO','ICL','SFT'))
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
