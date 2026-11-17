"""Publish current-only frozen-backbone reconstruction and descriptive WM comparison."""

try:
    from results_paths import result_path, result_relative_path, result_experiment
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path, result_experiment

from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from state_probe_common import records,save,digest

PROJECT=Path('/projects/bgzj/Text-JEPA/results')
COMPARISON='single_token_qwen3_4b_frozen_roberta_vs_wm_current_reconstruction'

def export_csv(path,rows):
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    saved=list(csv.DictReader(path.open()));assert len(saved)==len(rows)
    for row,back in zip(rows,saved):
        for key,value in row.items():
            if isinstance(value,(int,float)):assert float(back[key])==float(value)
            else:assert back[key]==str(value)

def evaluate_records(run,baseline):
    result=[]
    for step in [0]+list(range(100,1001,100)):
        for mode in (['correct','shuffled','constant'] if step==1000 else ['correct']):
            d=json.loads((run/f'eval_{step:06d}_0_{mode}.json').read_text());examples=d.pop('examples')
            assert d['count']==256 and d['scope']=='training_diagnostic'
            if step==1000 or (not baseline and step in [0,500]):
                assert len(examples)==256
                for e in examples:
                    a=Counter(e['generated'].split());b=Counter(e['target'].split())
                    assert e['target']==e['obs'] and e['exact_match']==float(e['generated']==e['target'])
                    assert abs(e['word_f1']-2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values())))<1e-12
                for key in ['exact_match','word_f1','output_tokens','terminated','limit_hit']:
                    np.testing.assert_allclose(d[key],np.mean([e[key] for e in examples]),rtol=0,atol=1e-12)
            result.append(d)
    return result

def draw(path,studies):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for name,train,evals in studies:
        axes[0,0].plot([r['step'] for r in train],[r['current_loss'] for r in train],alpha=.6,label=name)
        panel=[r for r in evals if r['control']=='correct']
        axes[0,1].plot([r['step'] for r in panel],[r['loss'] for r in panel],marker='o',label=name)
    controls=['correct','shuffled','constant'];positions=np.arange(3);width=.7/len(studies)
    for i,(name,_,evals) in enumerate(studies):
        final={r['control']:r for r in evals if r['step']==1000}
        x=positions-.35+width/2+i*width
        axes[1,0].bar(x,[final[c]['exact_match'] for c in controls],width,label=name)
        axes[1,1].bar(x,[final[c]['word_f1'] for c in controls],width,label=name)
    for ax,title,ylabel in zip(axes.flat,['Current-state training loss (unsmoothed)','Fixed current-state panel loss','Final exact reconstruction','Final word overlap'],['Mean per-example token CE','Mean per-example token CE','Exact-match fraction','Word multiset F1']):
        ax.set(title=title,ylabel=ylabel);ax.legend(fontsize=8);ax.grid(alpha=.2)
    for ax in axes[0]:ax.set_xlabel('Adapter optimizer updates')
    for ax in axes[1]:ax.set_xticks(positions,controls)
    fig.suptitle('Current observation reconstruction — training diagnostics only')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)
    with Image.open(path) as im:im.verify()

def main(run):
    m=json.loads((run/'run.json').read_text());reference=Path(m['reference_run'])
    assert m['current_only'] and json.loads((run/'training_complete.json').read_text())['frozen_verified']
    assert digest(reference/'features.pt')==m['reference_features_sha256']
    train=records(run/'steps.jsonl');oldtrain=records(reference/'steps.jsonl')
    assert [r['step'] for r in train]==list(range(1,1001))
    assert all(r['processed_predicted_windows']==0 and r['processed_encoded_states']==r['step']*64 for r in train)
    evals=evaluate_records(run,True);oldevals=evaluate_records(reference,False)
    identities=lambda examples:[(e['trajectory_id'],e['timestep'],e['target']) for e in examples]
    for mode in ['correct','shuffled','constant']:
        current=json.loads((run/f'eval_001000_0_{mode}.json').read_text())['examples']
        old=json.loads((reference/f'eval_001000_0_{mode}.json').read_text())['examples']
        assert identities(current)==identities(old)
    finals={r['control']:r for r in evals if r['step']==1000};oldfinal={r['control']:r for r in oldevals if r['step']==1000}
    dest=result_path(PROJECT, m['experiment']);compare=result_path(PROJECT, COMPARISON)
    dest.mkdir(parents=True,exist_ok=True);compare.mkdir(parents=True,exist_ok=True)
    export_csv(dest/'metrics.csv',[dict(record_type='optimizer',**r) for r in train]+[dict(record_type='panel',**r) for r in evals])
    rows=[]
    for label,ts,es,dim,exposure in [('frozen_roberta_current_only',train,evals,768,64),('wm_mixed_supervision_reference',oldtrain,oldevals,64,32)]:
        for r in ts:rows.append(dict(method=label,scope='training_diagnostic',record_type='optimizer',optimizer_step=r['step'],processed_current_examples=r['step']*exposure,processed_total_examples=r['step']*64,current_loss=r['current_loss'],latent_dim=dim))
        for r in es:rows.append(dict(method=label,record_type='panel',latent_dim=dim,processed_current_examples=r['step']*exposure,processed_total_examples=r['step']*64,**r))
    export_csv(compare/'metrics.csv',rows)
    draw(dest/'convergence.png',[('Frozen RoBERTa mean, current-only',train,evals)])
    draw(compare/'convergence.png',[('Frozen RoBERTa mean, current-only',train,evals),('Trained WM, mixed supervision',oldtrain,oldevals)])
    table=['| Input | Control | CE | Exact match | Word F1 | Limit hits |','| --- | --- | ---: | ---: | ---: | ---: |']
    for label,final in [('Frozen RoBERTa',finals),('WM mixed reference',oldfinal)]:
        for c in ['correct','shuffled','constant']:
            v=final[c];table.append(f"| {label} | {c} | {v['loss']:.4f} | {v['exact_match']:.2%} | {v['word_f1']:.4f} | {v['limit_hit']:.2%} |")
    difference=(finals['correct']['exact_match']-oldfinal['correct']['exact_match'])*100
    common=f'''## Final current-state diagnostics

{chr(10).join(table)}

Frozen-backbone exact match minus the existing WM reference is {difference:+.2f} percentage points. Interpret this as a descriptive readout comparison, not an isolated effect of WM training: baseline features are 768-dimensional masked-mean RoBERTa outputs versus a trained 64-dimensional WM state with learned attention pooling. The baseline adapter has854,784 parameters versus674,560 for the WM adapter. The baseline sees64,000 current examples, while the reference sees32,000 current plus32,000 predicted examples. Their state sampling streams differ. Equal optimizer updates therefore do not mean equal current-state exposure.

Both inputs contain the same goal/history and latest observation, formatted by the original WM history builder (510-token history budget;512-token RoBERTa input). Mean pooling includes non-padding special tokens and excludes padding. The raw backbone baseline uses no WM head, learned pooling, dimensionality reduction or future predictor. Both systems train a one-hidden-layer adapter to a single frozen Qwen3-4B input embedding, with thinking disabled, fixed fitting-pool feature normalization and raw latest-observation supervision.

All metrics are training-corpus diagnostics: no held-out split or unseen-game claims. The exact same256 current-state example identities and targets are verified across methods. Greedy generation uses the same prompt and387-token cap. Shuffled generation reuses identical prefixes in permuted order and is rescored against target observations. Constant generation is computed once and rescored across targets; teacher-forced loss is independently evaluated for every control.
'''
    recipe=f'''# Frozen RoBERTa current-state reconstruction pilot

Completed1,000-update baseline on the same5,567 official-training trajectories /58,779 states as the WM pilot. Frozen RoBERTa-base → non-padding token mean (768D) → trained768→256→GELU→2560 adapter → one token for frozen Qwen3-4B. Seed42, effective batch64,64,000 current examples, AdamW LR.001,100-update warmup/cosine to1e-5, weight decay.01, clip1. BF16 LLM / FP32 adapter. No future-state training or WM checkpoint use.

[Metrics](metrics.csv) · [Convergence](convergence.png) · [Run, checkpoints and normalization]({run}) · [Model revisions and recipe]({run}/run.json) · [256 generated examples]({run}/eval_001000_0_correct.json) · [Comparison]({compare}/README.md)

![Convergence](convergence.png)

Fixed-panel CE is measured at initialization and every100 updates. Free generation is evaluated only at update1,000. No initialization/intermediate generation measurements are invented.

'''
    (dest/'README.md').write_text(recipe+common)
    (compare/'README.md').write_text(f'''# Frozen backbone versus trained WM: current observation reconstruction

Compare the new current-only frozen-RoBERTa adapter with the preserved mixed-supervision WM pilot. This is intentionally not a matched current-only WM-adapter experiment; the user selected reuse of the existing reference.

[Comparison metrics](metrics.csv) · [Comparison figure](convergence.png) · [Baseline]({dest}/README.md) · [Original WM pilot]({result_path(PROJECT, 'single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot')}/README.md)

![Comparison](convergence.png)

Training curves compare current-state CE, not mixed total objectives. Axes retain optimizer updates; CSV additionally records32,000 versus64,000 current-example exposure at update1,000.

'''+common)
    verification=dict(complete=True,training_rows=1000,panel_rows=len(evals),baseline_examples_rescored=768,matched_target_identities=True,comparison_experiment=COMPARISON)
    for folder in [dest,compare]:
        archive=PROJECT/'archive/alfworld/text-jepa'/result_experiment(folder);archive.mkdir(parents=True,exist_ok=True)
        save(archive/'verification.json',dict(**verification,csv_sha256=digest(folder/'metrics.csv'),figure_sha256=digest(folder/'convergence.png')))
    index=PROJECT/'README.md';text=index.read_text()
    for folder in [dest,compare]:
        entry=f'- [ALFWorld / Text-JEPA: {folder.name}](alfworld/text-jepa/{result_relative_path(result_experiment(folder))}/README.md) — current-state reconstruction; training diagnostics only.\n'
        if entry not in text:text+='\n'+entry
    index.write_text(text)
    save(run/'publication_verified.json',verification)
    m.update(stage='published',published_results=str(dest),comparison_results=str(compare));save(run/'run.json',m)
if __name__=='__main__':main(Path(sys.argv[1]))
