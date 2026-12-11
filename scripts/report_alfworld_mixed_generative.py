"""Report verified paired end-to-end ALFWorld results from the final checkpoint."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from score_alfworld_mixed_generative import OUT, METHODS
from state_probe_common import digest


def compare_at_three(data, task, metric, baseline):
    row = data[task, metric, 3, 'all']
    delta = 100 * (float(row['mixed_self']) - float(row[baseline]))
    if abs(delta) < 0.05:
        return 'within 0.1 percentage points of'
    direction = 'above' if delta > 0 else 'below'
    return f'{abs(delta):.1f} percentage points {direction}'


def report():
    info=json.loads((OUT/'provenance.json').read_text())
    assert digest(OUT/'metrics.csv')==info['score_file_sha256']
    assert digest(OUT/'predictions.jsonl.gz')==info['predictions_sha256']
    with (OUT/'metrics.csv').open() as f:
        data={(r['task'],r['metric'],int(r['horizon']),r['subset']):r for r in csv.DictReader(f)}
    always_valid = all(
        float(data['previous_valid','exact',h,'valid']['mixed_self']) == 1
        and float(data['previous_valid','exact',h,'invalid']['mixed_self']) == 0
        for h in range(1,11)
    )
    tasks=[('reconstruction','word_f1','Observation word F1'),('inverse','exact','Inverse action'),
           ('agent_location','exact','Agent location'),('holding','exact','Held object'),
           ('previous_valid','exact','Previous command validity'),('object_location','exact','Object location')]
    plt.rcParams.update({'font.family':'STIXGeneral','pdf.fonttype':42,'font.size':9,
                         'text.color':'#202528','xtick.color':'#202528','ytick.color':'#202528'})
    fig,axes=plt.subplots(2,3,figsize=(16/2.54,3.86),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.986,bottom=.185,top=.79,wspace=.18,hspace=.42)
    labels=('Mixed SFT, self-read','SFT, self-read','SFT + original Qwen','SFT + WM reader')
    styles=[dict(color='#006F84',lw=1.7,marker='o',ms=2.2,markevery=(0,2)),
            dict(color='#B05518',lw=1.3,ls=(0,(4,2)),marker='s',mfc='white',ms=2.4,markevery=(1,2)),
            dict(color='#777777',lw=1.2),dict(color='#684E86',lw=1.5,ls=(0,(1,1.5)))]
    for ax,(task,metric,title) in zip(axes.flat,tasks,strict=True):
        ax.set_title(title,fontsize=9.8,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D3D8DA',lw=.45)
        ax.spines[:].set_visible(False)
        ax.set(xlim=(.84,10.16),ylim=(-2,105),xticks=[1,2,4,6,8,10],yticks=range(0,101,25))
        ax.tick_params(length=0,pad=2.5)
        for i,method in enumerate(METHODS):
            if task=='reconstruction' and i>=2:continue
            series=[100*float(data[task,metric,h,'all'][method]) for h in range(1,11)]
            ax.plot(range(1,11),series,label=labels[i],markeredgewidth=.7,**styles[i])
    fig.legend(*axes[0,1].get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.53,1),
               frameon=False,handlelength=2.6,fontsize=9)
    fig.text(.014,.46,'Score (%)',ha='center',va='center',rotation=90,size=9.5)
    fig.text(.53,.09,'Rollout horizon (actions)',ha='center',size=9.5)
    fig.text(.5,.054,'The three observation-only SFT controls share one observation forecast.',ha='center',size=7.9)
    if always_valid:
        fig.text(.5,.021,'Mixed SFT labels every command valid (50% balanced accuracy).',ha='center',size=7.9)
    fig.savefig(OUT/'comparison.pdf')
    fig.savefig(OUT/'comparison.png',dpi=190)
    figpath='![All six tasks over ten rollout horizons](comparison.png)'
    lines=['# Mixed-task Qwen on ALFWorld','',
           'A single full-weight Qwen3-4B checkpoint generates the rollout and reads its own history. The three comparison systems use the same observation-only SFT generator and differ in how they read the generated history. Each system is evaluated on the same recorded actions and endpoint targets.','',
           'Training starts from the original Qwen checkpoint and stops at update 53, after one full pass over the 5,012 training trajectories and 13 batches of a second pass. The model sees 63,655 next-observation targets, 63,655 masked inverse examples and 63,655 state questions, within 0.6% of the 64,000 examples per family in Figure 2 projection training. State-question subtypes are sampled uniformly within trajectory batches. The comparison matches approximate example counts across task families. Qwen predicts the next observation given the action, while the Figure 2 projection reconstructs an observation from an encoded state. The two objectives use different inputs and compute.','',
           'Full-weight SFT uses fused AdamW, 128 trajectories per update, ten warmup updates to a constant learning rate of 0.00001, full-precision master weights and bfloat16 autocast. Causal cross-entropy averages over answer tokens and EOS. The three controls retain the original five-epoch observation-only SFT generator.','',
           'Inverse prompts retain preceding history and the resulting observation, omitting the explicit final command. The generator takes the recorded command to predict the observation. The state questions retain ordinary action and observation history. The new checkpoint reads its own forecasts directly. The evaluation covers 31,899 development windows from 555 trajectories in 351 games at horizons 1–10.','',
           ('The WM reader uses the latest Figure 2 projector, trained with masked inverse pairs.' if info['baseline_reader_mode'].startswith('latest') else 'The WM reader uses the previously reported projection, with the final command masked at evaluation.'),'',
           '## Three-action forecasts','',
           '| Measure (%) | Windows | Mixed SFT, self-read | SFT, self-read | SFT + original Qwen | SFT + WM reader |',
           '|---|---:|---:|---:|---:|---:|']
    for task,metric,label in tasks+[('previous_valid','balanced_accuracy','Previous command validity, balanced')]:
        row=data[task,metric,3,'all']
        values=['{:.2f}'.format(100*float(row[k])) for k in METHODS]
        lines.append('| '+' | '.join([label,f"{int(row['windows']):,}",*values])+' |')
    obs_change = compare_at_three(data, 'reconstruction', 'word_f1', 'sft_self')
    inverse_self = compare_at_three(data, 'inverse', 'exact', 'sft_self')
    inverse_wm = compare_at_three(data, 'inverse', 'exact', 'sft_wm')
    lines+=['',
            f'At three actions, observation word F1 for mixed-task SFT is {obs_change} observation-only SFT. On full inverse commands, mixed-task SFT scores {inverse_self} the observation-only self-reader and {inverse_wm} the WM reader. These end-to-end differences include any change in the generated observations.','',
            ]
    if always_valid:
        lines+=['Mixed SFT answers “yes” to every command-validity question at all ten horizons. At three actions this yields 97.74% exact match because 4,243 of 4,341 commands are valid. Recall on the 98 invalid commands is zero, bringing balanced accuracy to 50%.','']
    lines+=[figpath,'',
            '[Report-ready vector figure](comparison.pdf) · [All metrics and paired intervals](metrics.csv) · [Raw predictions](predictions.jsonl.gz) · [Training and evaluation provenance](provenance.json)','',
            'The CSV gives fractions and paired differences. The 95% intervals use 2,000 paired bootstrap resamples of whole games at each horizon. The measures are word-overlap F1 for observations and normalized exact match for state answers and full inverse commands. Balanced validity averages the recall for valid and invalid commands.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()
