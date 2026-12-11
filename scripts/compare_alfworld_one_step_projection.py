"""Compare the two transition-trained projectors to the published ALFWorld Figure 2 projector."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from decoder_task_io import rows
from evaluate_decoder_rollouts import ROOT, load
from score_decoder_rollouts import word_f1
from score_decoder_tasks import normalized
from state_probe_common import digest, save

RUN = ROOT/'runs/alfworld_forecast_projection'
BASE = ROOT/'results/alfworld/text-jepa/decoder_tasks/masked_inverse_training'
OUT = BASE.parent/'one_step_projection'
MODELS = ('figure2', 'encoded_control', 'forecast')
PANELS = [('reconstruction', 'word_f1', 'Observation word F1'), ('inverse', 'exact_match', 'Inverse action*'),
          ('agent_location', 'exact_match', 'Agent location'), ('holding', 'exact_match', 'Held object'),
          ('previous_valid', 'exact_match', 'Previous command validity'), ('object_location', 'exact_match', 'Object location')]


def compare():
    folders = [BASE, OUT/'encoded_control', OUT/'forecast']
    metas = [load(folder/'provenance.json') for folder in folders]
    metrics = []
    for folder, meta in zip(folders, metas, strict=True):
        for field in ('split','games','horizons','dataset_sha256','dynamics_checkpoint_sha256','masked_inverse_views_sha256',
                      'qwen_snapshot','qa_token_cap','reconstruction_token_cap','task_windows','batch_size'):
            assert meta[field] == metas[0][field]
        assert digest(folder/'predictions.jsonl.gz') == meta['predictions_sha256']
        with (folder/'metrics.csv').open() as stream:
            metrics.append({(int(r['horizon']),r['task'],r['metric']):r for r in csv.DictReader(stream)})

    groups = defaultdict(list)
    files = [rows(p/'predictions.jsonl.gz') for p in folders]
    count = 0
    for records in zip(*files, strict=True):
        row = records[0]
        assert all(all(r[k] == row[k] for k in ('game','trajectory_id','start','end','horizon','task','answers','prompt'))
                   for r in records[1:])
        count += 1
        task, h = row['task'], row['horizon']
        # The published Figure 2 inverse panel shows the observed, action-masked pair.
        view = 'encoded' if task == 'inverse' else 'rollout'
        predictions = [r['predictions'][view]['text'] for r in records]
        answers = row['answers']
        if task == 'reconstruction':
            groups[h,task,'word_f1'].append((row['game'],[word_f1(p,answers[0]) for p in predictions]))
            exact = [p == answers[0] for p in predictions]
        else:
            references = set(map(normalized,answers))
            exact = [normalized(p) in references for p in predictions]
        groups[h,task,'exact_match'].append((row['game'],exact))
    assert count == metas[0]['task_windows'] == 29394
    stats={}
    for key, examples in sorted(groups.items()):
        h, task, metric = key
        view = 'encoded' if task=='inverse' else 'rollout'
        vals=np.array([v for _,v in examples],dtype=float)
        games, idx=np.unique([g for g,_ in examples],return_inverse=True)
        draws=np.random.default_rng(42).integers(len(games),size=(2000,len(games)))
        counts=np.bincount(idx)
        row=dict(horizon=h,task=task,metric=metric,input_view=view,windows=len(examples),games=len(games))
        row.update(zip(MODELS,vals.mean(axis=0),strict=True))
        for i, name in enumerate(MODELS):
            assert np.isclose(row[name],float(metrics[i][key][view]),atol=1e-12,rtol=0)
        for i, ref in enumerate(MODELS[:2]):
            diff=vals[:,2]-vals[:,i]
            total=np.bincount(idx,weights=diff)
            lo,hi=np.quantile(total[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            row.update({f'delta_vs_{ref}_pp':100*diff.mean(),f'low95_vs_{ref}_pp':100*lo,f'high95_vs_{ref}_pp':100*hi})
        stats[key]=row
    with (OUT/'paired_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(next(iter(stats.values()))))
        writer.writeheader()
        writer.writerows(stats.values())
    return stats, metas


def plot(stats):
    plt.rcParams.update({'font.family':'STIXGeneral','pdf.fonttype':42,'font.size':9})
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.05),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.16,hspace=.43,wspace=.16)
    styles=[dict(color='#50575A',lw=1.6,ls='--'),dict(color='#B05518',lw=1.25,ls=':',marker='s',ms=2.4,markevery=(1,2)),
            dict(color='#006F84',lw=1.65,marker='o',ms=2.5,markevery=2)]
    labels=['Figure 2 projection','Matched encoded-state control','One-step forecast projection']
    for ax,(task,metric,title) in zip(axes.flat,PANELS,strict=True):
        for method,label,style in zip(MODELS,labels,styles,strict=True):
            ax.plot(range(1,11),[100*stats[h,task,metric][method] for h in range(1,11)],label=label,**style)
        ax.set(title=title,ylim=(-3,103),xlim=(.8,10.2),xticks=[1,3,5,7,10],yticks=range(0,101,25))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D3D8DA',lw=.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False,columnspacing=1.1)
    fig.text(.014,.47,'Score (%)',rotation=90,va='center')
    fig.text(.52,.072,'Rollout horizon (actions)',ha='center')
    fig.text(.52,.018,'*Inverse action uses the encoded endpoint pair. Five games contribute at horizon 10.',ha='center',fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'comparison.{ext}',dpi=190)
    plt.close(fig)


def verify_training(metas):
    original=load(BASE/'training_summary.json')
    baseline_run=ROOT/'runs/alfworld_masked_projector_3k'
    reference=torch.load(baseline_run/'adapter.pt',weights_only=False,map_location='cpu')
    sources={}
    for variant,meta in zip(MODELS[1:],metas[1:],strict=True):
        folder=RUN/variant
        cfg=load(folder/'run.json')
        cp=torch.load(folder/'adapter.pt',weights_only=False,map_location='cpu')
        assert cp['step']==3000 and cp['rng']==reference['rng'] and cp['seen']==original['counts']
        for field in ('dataset_manifest_sha256','split_sha256','state_manifest_sha256','masked_inverse_views_sha256',
                      'qwen_path','backbone','reconstruction_features_sha256','lr','final_lr','warmup','batch_size','seed'):
            assert cfg[field]==original['recipe'][field]
        for field in ('mean','std'):
            assert torch.equal(cp['adapter'][field],reference['adapter'][field])
        coverage=load(folder/'reconstruction_coverage.json')
        assert coverage['unique_frames']==47761 and coverage['draws']==64000
        assert digest(folder/'projection.pt')==meta['projection_sha256']
        sources[variant]=dict(recipe=cfg,counts=cp['seen'],coverage=coverage)
    assert sources['forecast']['recipe']['dynamics_checkpoint_sha256']==metas[0]['dynamics_checkpoint_sha256']
    assert len({m['projection_sha256'] for m in metas})==3
    save(OUT/'comparison_provenance.json',dict(training=sources,verified_evaluations=dict(zip(MODELS,metas,strict=True)),
         score_sha256=digest(OUT/'paired_metrics.csv'),pairing='identical trajectory, start, end, task, prompt and answers',
         bootstrap='2000 paired game resamples within each horizon',source_sha256=digest(__file__)))


def report(stats):
    def interval(row, model):
        return (f"{row[f'delta_vs_{model}_pp']:+.2f} "
                f"({row[f'low95_vs_{model}_pp']:+.2f}, {row[f'high95_vs_{model}_pp']:+.2f})")

    lines = [
        '# Training the ALFWorld projection on one-step observation forecasts', '',
        'Can the frozen Qwen decoder read a predicted latent more accurately if its projection learns from the same kind of latent? '
        'For each training transition, the frozen Figure 2 dynamics model takes the encoded predecessor history and recorded action. '
        'Only its predicted successor latent is projected into Qwen. The recorded successor observation supplies the text target. '
        'Longer evaluation rollouts run open-loop from one observed start.', '',
        'All three projections use the same initialization recipe, normalization, state-question and action-masked inverse examples, '
        'optimizer, and 3,000 updates with 64,000 draws per family. The published Figure 2 projection reconstructs observations '
        'from encoded states and includes reset observations. The two new projections use identical draws from the 47,761 training '
        'transitions. The matched control sees the encoded successor, including its observation. The forecast projection sees the '
        'one-step predicted successor. Only the projection is trainable.', '',
        '## Observation word F1 on dynamics rollouts', '',
        'The evaluation uses the original Figure 2 ALFWorld valid_seen split. Scores are percentages. Differences are percentage '
        'points with 95% intervals from 2,000 paired resamples of games. Each horizon has its own eligible windows.', '',
        '| Actions | Windows | Games | Figure 2 | Matched encoded control | Forecast projection | Change vs Figure 2 (95% CI) | Change vs matched control (95% CI) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for h in (1, 2, 3, 5, 10):
        row = stats[h,'reconstruction','word_f1']
        cells = [h, row['windows'], row['games'], *[f'{100*row[m]:.2f}' for m in MODELS],
                 interval(row,'figure2'), interval(row,'encoded_control')]
        lines.append('| ' + ' | '.join(map(str,cells)) + ' |')
    exact = stats[1,'reconstruction','exact_match']
    lines += ['', 'For exact string match at one action, Figure 2 scores '
              f"{100*exact['figure2']:.2f}%, the matched control {100*exact['encoded_control']:.2f}%, "
              f"and the forecast projection {100*exact['forecast']:.2f}%.", '',
              '## Reading the observed endpoint', '',
              'On the same one-action windows, the encoded endpoint includes the true successor observation. '
              'Its word F1 shows how each projection reads an observed state after training.', '']
    for name, path in zip(('Figure 2', 'Matched encoded control', 'Forecast projection'),
                          (BASE, OUT/'encoded_control', OUT/'forecast'), strict=True):
        with (path/'metrics.csv').open() as stream:
            row, = (r for r in csv.DictReader(stream) if r['horizon']=='1' and r['metric']=='word_f1')
        lines.append(f"- {name} scores {100*float(row['encoded']):.2f}%.")
    lines += ['', '## Other Figure 2 tasks at three actions', '',
              'The inverse-action panel uses the observed masked pair, following the published figure. '
              'The state questions use the three-step rollout.', '',
              '| Task | Figure 2 | Matched encoded control | Forecast projection |',
              '|---|---:|---:|---:|']
    for task, metric, label in PANELS[1:]:
        row = stats[3,task,metric]
        lines.append('| ' + ' | '.join([label.rstrip('*'), *[f'{100*row[m]:.2f}%' for m in MODELS]]) + ' |')
    lines += ['', '![Scores over rollout horizon](comparison.png)', '',
              '[Vector figure](comparison.pdf) · [Paired scores](paired_metrics.csv) · [Training and evaluation provenance](comparison_provenance.json) · '
              '[Forecast projection, all input conditions](forecast/metrics.csv) · [Matched control, all input conditions](encoded_control/metrics.csv)', '',
              'The intervals quantify variation across held-out games for these checkpoints. Each projection was trained with seed 42. '
              'Only five games contribute at horizon ten.', '',
              '[Training commands](../../../../../runs/alfworld_forecast_projection/compare.sh) · '
              '[One-step feature preparation](../../../../../scripts/prepare_alfworld_one_step_projection.py)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    scores, metadata=compare()
    verify_training(metadata)
    plot(scores)
    report(scores)
    for h in (1,3,5,10):
        print(scores[h,'reconstruction','word_f1'])
