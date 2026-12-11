"""Paired comparisons of Figure 2's published BERT-WM and three self-read Qwen WMs."""
from collections import defaultdict
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from decoder_task_io import rows
from evaluate_alfworld_fig2_generative import WORK, OUT, MODES, REFERENCE, write_rows
from score_decoder_rollouts import word_f1
from score_decoder_tasks import normalized
from state_probe_common import digest, save

NAMES = ('bert_wm', *MODES)
PANELS = [('reconstruction','word_f1','Observation word F1'), ('inverse','observed_exact','Inverse action*'),
          ('agent_location','exact_match','Agent location'), ('holding','exact_match','Held object'),
          ('previous_valid','exact_match','Previous command validity'), ('object_location','exact_match','Object location')]


def key(r):
    return r['trajectory_id'],r['start'],r['end'],r['task']


def exact(predictions, answers):
    targets = set(map(normalized,answers))
    return [float(normalized(text) in targets) for text in predictions]


def collect():
    meta=json.loads((REFERENCE/'provenance.json').read_text())
    assert digest(REFERENCE/'predictions.jsonl.gz')==meta['predictions_sha256']
    assert meta['projection_sha256']=='71600df08043189c1d44df7805f611c3e0a431e11ad456a48f912128e35286a9'
    reference=defaultdict(dict)
    for r in rows(REFERENCE/'predictions.jsonl.gz'):
        if r['horizon']>0:
            reference[r['horizon']][key(r)]=r
    gold={}
    inputs={}
    for mode in MODES:
        p=WORK/mode
        inputs[mode]=json.loads((p/'complete.json').read_text())
        for name,sha in inputs[mode]['files'].items():
            assert digest(p/name)==sha
        gold[mode]={(r['trajectory_id'],r['end']):r for r in rows(p/'observed_inverse.jsonl.gz')}
    assert gold['zero']==gold['icl']
    grouped=defaultdict(list)
    matched=[]
    for h,ref in sorted(reference.items()):
        files=[list(rows(WORK/mode/f'horizon_{h:02d}.jsonl.gz')) for mode in MODES]
        for gens in zip(*files,strict=True):
            k=key(gens[0])
            b=ref.pop(k)
            assert all(key(r)==k and r['answers']==b['answers'] for r in gens)
            task=b['task']
            target=b['answers']
            preds=[b['predictions']['rollout']['text'],*[r['prediction'] for r in gens]]
            record=dict(trajectory_id=b['trajectory_id'],game=b['game'],start=b['start'],end=b['end'],
                        horizon=h,task=task,answers=target,rollout=dict(zip(NAMES,preds,strict=True)))
            group=grouped[h,task]
            if task=='inverse':
                group.append((b['game'],'rollout_exact',exact(preds,target)))
                observed=[gold[m][k[0],k[2]] for m in MODES]
                assert all(r['answers']==target for r in observed)
                obs_preds=[b['predictions']['encoded']['text'],*[r['prediction'] for r in observed]]
                record['observed']=dict(zip(NAMES,obs_preds,strict=True))
                group.append((b['game'],'observed_exact',exact(obs_preds,target)))
            else:
                values=exact(preds,target)
                if task=='reconstruction':
                    group.append((b['game'],'word_f1',[word_f1(p,target[0]) for p in preds]))
                    values=[float(p==target[0]) for p in preds]
                group.append((b['game'],'exact_match',values))
                if task=='previous_valid':
                    assert target[0] in ('yes','no')
                    group.append((b['game'],'recall_'+target[0],values))
            matched.append(record)
        assert not ref
    assert all(len(matched)==inputs[m]['records'] for m in MODES)
    write_rows(OUT/'paired_predictions.jsonl.gz',matched)
    return grouped,meta,inputs


def score(grouped):
    with (REFERENCE/'metrics.csv').open() as stream:
        previous={(int(r['horizon']),r['task'],r['metric']):r for r in csv.DictReader(stream)}
    stats={}
    for (h,task),points in sorted(grouped.items()):
        games=sorted({g for g,_,_ in points})
        ix={g:i for i,g in enumerate(games)}
        draws=np.random.default_rng(42).integers(len(games),size=(2000,len(games)))
        parts={}
        for metric in sorted({m for _,m,_ in points}):
            subset=[(g,v) for g,m,v in points if m==metric]
            ids=np.array([ix[g] for g,v in subset])
            values=np.array([v for g,v in subset])
            total=np.zeros((len(games),4))
            np.add.at(total,ids,values)
            n=np.bincount(ids,minlength=len(games))
            with np.errstate(invalid='ignore'):
                boot=total[draws].sum(1)/n[draws].sum(1)[:,None]
            parts[metric]=(len(subset),np.count_nonzero(n),values.mean(0),boot)
        if task=='previous_valid' and 'recall_no' in parts and 'recall_yes' in parts:
            yes,no=parts['recall_yes'],parts['recall_no']
            parts['balanced_accuracy']=(*parts['exact_match'][:2],(yes[2]+no[2])/2,(yes[3]+no[3])/2)
        for metric,(n,ng,avg,boot) in parts.items():
            orig=previous[h,task,'exact_match' if task=='inverse' else metric]
            assert n==int(orig['n'])
            assert np.isclose(avg[0],float(orig['encoded' if metric=='observed_exact' else 'rollout']),rtol=0,atol=1e-10)
            row=dict(horizon=h,task=task,metric=metric,windows=n,games=ng,**dict(zip(NAMES,avg)))
            for i,mode in enumerate(MODES,1):
                lo,hi=np.nanquantile(100*(boot[:,i]-boot[:,0]),[.025,.975])
                row.update({f'{mode}_minus_bert_pp':100*(avg[i]-avg[0]),f'{mode}_low95_pp':lo,f'{mode}_high95_pp':hi})
            stats[h,task,metric]=row
    with (OUT/'metrics.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(next(iter(stats.values()))))
        w.writeheader()
        w.writerows(stats.values())
    return stats


def plot(stats):
    plt.rcParams.update({'font.family':'STIXGeneral','pdf.fonttype':42,'font.size':9})
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.15),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.985,top=.84,bottom=.175,hspace=.47,wspace=.16)
    styles=[dict(color='#006F84',lw=1.65,marker='o',ms=2.5,markevery=2),
            dict(color='#777777',lw=1.35),dict(color='#B05518',lw=1.35,ls='--',marker='s',mfc='white',ms=2.5,markevery=(1,2)),
            dict(color='#674586',lw=1.55,marker='^',ms=2.6,markevery=(0,2))]
    labels=['BERT-WM','Zero-shot','ICL (3 trajectories)','SFT (mixed QA)']
    # The two base-model inverse series coincide on identical observed inputs.
    for ax,(task,metric,title) in zip(axes.flat,PANELS,strict=True):
        for model,label,style in zip(NAMES,labels,styles,strict=True):
            ax.plot(range(1,11),[100*stats[h,task,metric][model] for h in range(1,11)],label=label,**style)
        ax.set(title=title,ylim=(-3,105),xlim=(.85,10.15),xticks=[1,3,5,7,10],yticks=range(0,101,25))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D3D8DA',lw=.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,columnspacing=1.35)
    fig.text(.013,.47,'Score (%)',rotation=90,va='center')
    fig.text(.525,.09,'Rollout horizon (actions)',ha='center')
    fig.text(.52,.047,'*Inverse action uses observed feedback for all four models. Zero-shot and ICL coincide.',ha='center',fontsize=8)
    fig.text(.52,.016,'Five games contribute at horizon 10.',ha='center',fontsize=8)
    for ext in ('pdf','png'): fig.savefig(OUT/f'comparison.{ext}',dpi=190)
    plt.close(fig)


def report(stats):
    lines = [
        '# BERT-WM and three generative Qwen world models on ALFWorld', '',
        'The comparison uses the 140 official valid_seen games evaluated in Figure 2. Each model starts from the same recorded prefix '
        'and follows the same recorded actions over horizons 1–10. All scores use the same endpoint references and eligible windows at each horizon.', '',
        '- **BERT-WM** uses the 6,000-update latent dynamics checkpoint and the Figure 2 projection trained for 3,000 updates on observed states, '
        'including command-masked inverse pairs. The rollout generates the latent that is decoded for observation and state questions.',
        '- **Zero-shot** uses original Qwen3-4B to forecast observations and answer questions directly from its generated history.',
        '- **ICL** uses the same Qwen checkpoint and three complete, fixed training trajectories in the environment prompt (seed 42). '
        'It uses the same direct QA prompt as zero-shot.',
        '- **Mixed-QA SFT** uses one Qwen3-4B checkpoint for forecasting and answering. Its 53 full-weight updates used 63,655 examples each '
        'of next-observation prediction, state QA and masked inverse action. The Figure 2 projection saw 64,000 draws per family.', '',
        'The generative models use greedy decoding with thinking disabled and limits of 387 observation tokens and 192 answer tokens. '
        'The three generative systems each read their own forecasts. No held-out trajectory was used as an ICL example.', '',
        '## Three-action results', '',
        '| Measure (%) | Windows | BERT-WM | Zero-shot | ICL | Mixed-QA SFT |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    extra = [('previous_valid','balanced_accuracy','Previous command validity, balanced'),
             ('inverse','rollout_exact','Inverse action, rollout evidence')]
    for task,metric,title in PANELS+extra:
        r=stats[3,task,metric]
        if metric=='observed_exact': title='Inverse action, observed feedback'
        lines.append('| ' + ' | '.join([title,str(r['windows']),*[f'{100*r[k]:.2f}' for k in NAMES]]) + ' |')
    lines += ['', '## Inverse-action evidence', '',
              'The main inverse panel follows Figure 2. All four models receive the observed predecessor history and resulting observed feedback. '
              'The intervening command is withheld. BERT-WM receives projected states, and Qwen receives text. '
              'Horizon determines which endpoints are eligible. Zero-shot and ICL coincide because they use the same QA prompt and base weights on these identical inputs.', '',
              'The auxiliary rollout row uses the previously established rollout protocol for each model. In BERT-WM the last action vector is zeroed before predicting the successor. '
              'In Qwen the recorded command is used to generate feedback and then omitted from the inverse reader prompt. The generated observation can retain clues to that command. '
              'These auxiliary scores depend on different information during successor generation.', '',
              '## All horizons', '',
              '![Six ALFWorld tasks over rollout horizons](comparison.png)', '',
              '[Vector figure](comparison.pdf) · [Scores and paired intervals](metrics.csv) · [Matched predictions](paired_predictions.jsonl.gz) · [Provenance](provenance.json)', '',
              'The CSV reports scores as fractions and each Qwen-minus-BERT difference in percentage points. The 95% intervals resample whole games '
              '2,000 times within each horizon for these checkpoints. Balanced validity averages the recalls of valid and invalid commands and requires both classes. '
              'The eligible set gets smaller with horizon, with just five games at horizon ten.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    grouped,baseline,inputs=collect()
    stats=score(grouped)
    plot(stats)
    report(stats)
    save(OUT/'provenance.json',dict(bert=baseline,qwen=inputs,
         inference_configs={m:json.loads((WORK/m/'config.json').read_text()) for m in MODES},
         metrics_sha256=digest(OUT/'metrics.csv'),predictions_sha256=digest(OUT/'paired_predictions.jsonl.gz'),
         inference_source=digest(__file__.replace('compare_alfworld','evaluate_alfworld')),
         scoring_source=digest(__file__),bootstrap_game_draws=2000))
    for task,metric,label in PANELS+[('previous_valid','balanced_accuracy','Balanced validity'),('inverse','rollout_exact','Rollout inverse')]:
        r=stats[3,task,metric]
        print(label,r['windows'],*[round(100*r[model],2) for model in NAMES])
