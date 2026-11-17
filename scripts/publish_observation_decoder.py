"""Export the single-token pilot after all scheduled diagnostics exist."""

try:
    from results_paths import result_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path

import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from state_probe_common import records,save,digest

def main(run):
    m=json.loads((run/'run.json').read_text())
    assert json.loads((run/'training_complete.json').read_text())['complete']
    train=records(run/'steps.jsonl');assert [r['step'] for r in train]==list(range(1,1001))
    evaluations=[]
    for step in [0]+list(range(100,1001,100)):
        for h in range(4):
            modes=['correct','shuffled','constant']+(['encoded_target','persistence'] if h else []) if step==1000 else ['correct']
            for control in modes:
                p=run/f'eval_{step:06d}_{h}_{control}.json';r=json.loads(p.read_text());examples=r.pop('examples')
                assert r['count']==256
                if step in [0,500,1000]:
                    assert len(examples)==256
                    for key in ['exact_match','word_f1','output_tokens','terminated','limit_hit']:
                        np.testing.assert_allclose(r[key],np.mean([e[key] for e in examples]),rtol=0,atol=1e-12)
                    assert all(e['exact_match']==float(e['generated']==e['target']) for e in examples)
                evaluations.append(r)
    project=Path('/projects/bgzj/Text-JEPA/results');dest=result_path(project, m['experiment']);dest.mkdir(parents=True,exist_ok=True)
    archive=project/'archive/alfworld/text-jepa'/m['experiment'];archive.mkdir(parents=True,exist_ok=True)
    rows=[dict(record_type='optimizer',**r) for r in train]+[dict(record_type='panel',**r) for r in evaluations]
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (dest/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    reread=list(csv.DictReader((dest/'metrics.csv').open()));assert len(reread)==len(rows)
    for raw,export in zip(rows,reread):
        for k,v in raw.items():
            if isinstance(v,(int,float)):assert float(export[k])==float(v)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    axes[0,0].plot([r['step'] for r in train],[r['loss'] for r in train],alpha=.6,label='Total (unsmoothed)')
    for name in ['current','future_1','future_2','future_3']:
        axes[0,1].plot([r['step'] for r in train],[r[name+'_loss'] for r in train],alpha=.6,label=name)
        panel=[r for r in evaluations if r['state_type']==name and r['control']=='correct']
        axes[1,0].plot([r['step'] for r in panel],[r['loss'] for r in panel],marker='o',label=name)
        gen=[r for r in panel if 'word_f1' in r]
        axes[1,1].plot([r['step'] for r in gen],[r['word_f1'] for r in gen],marker='o',label=name)
    for ax,title,ylabel in zip(axes.flat,['Training objective','Training loss by state type','Fixed-panel teacher-forced loss','Free generation word overlap'],['Mean per-example token CE','Mean per-example token CE','Mean per-example token CE','Word multiset F1']):
        ax.set(title=title,xlabel='Adapter optimizer updates (64 examples/update)',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Single-token Qwen3-4B reconstruction — training diagnostics only');fig.tight_layout();fig.savefig(dest/'convergence.png',dpi=160);plt.close(fig)
    from PIL import Image
    with Image.open(dest/'convergence.png') as im:im.verify()
    lines=['| State type | Control | CE | Exact match | Word F1 |','| --- | --- | ---: | ---: | ---: |']
    for r in evaluations:
        if r['step']==1000:lines.append(f"| {r['state_type']} | {r['control']} | {r['loss']:.4f} | {r['exact_match']:.3%} | {r['word_f1']:.4f} |")
    text=f'''# Single-token observation reconstruction pilot

Frozen expanded-corpus horizon-mean SIGReg50 Text-JEPA at update3000 maps its 64-dimensional encoded/predicted states through a trained 64→256→GELU→2560 MLP into exactly one continuous input token for frozen Qwen3-4B. Thinking is disabled. Only raw latest observations and the assistant terminator are supervised; goal/history/actions are not given to the decoder.

Full official-training corpus: 5567 trajectories, 58779 encoded states, 42078 three-step windows. No held-out split. These are **training-only diagnostics**, not unseen-game generalization or control success. Seed42; 1000 adapter updates; batch64; 64000 examples, half encoded current and half predicted, balanced across horizons1–3. AdamW LR.001, 100-update warmup/cosine to1e-5, weight decay.01, clip1. BF16 frozen LLM and FP32 adapter. Fixed encoded-state normalization; no WM or LLM finetuning. No SIGReg objective is trained in this adapter experiment.

[Metrics](metrics.csv) · [Convergence](convergence.png) · [Original run and adapter checkpoint]({run}) · [WM checkpoint]({m['checkpoint']}) · [Manifest]({run}/run.json) · [Generated observations and control JSON]({run}) · [Verification]({archive}/verification.json)

![Convergence](convergence.png)

## Final fixed-panel diagnostics

Each state type uses256 fixed sampled training examples. Generation is greedy; controls use the same adapter. Shuffled embeddings are a cyclic derangement within each panel. Encoded-target and persistence controls use matching future targets.

{chr(10).join(lines)}

## Interpretation and limitations

Compare correct versus shuffled/constant prefixes to assess state dependence; teacher-forced loss alone benefits from observation templates and preceding ground-truth tokens. Compare predicted states to matched encoded-target and persistence inputs. A single token and a frozen decoder may limit reconstruction; a trained nonlinear adapter may compensate for systematic WM errors. This pilot samples from the full corpus without guaranteeing every pair is visited. Exact match penalizes wording differences; word overlap does not establish semantic correctness. No new question-answer labels or evaluation protocol are introduced.
'''
    (dest/'README.md').write_text(text)
    verification=dict(complete=True,training_rows=len(train),evaluation_rows=len(evaluations),csv_sha256=digest(dest/'metrics.csv'),figure_sha256=digest(dest/'convergence.png'),scores_recomputed=True,figure_rendered=True,source_run=str(run))
    save(archive/'verification.json',verification);save(run/'publication_verified.json',verification)
    m['stage']='published';m['published_results']=str(dest);save(run/'run.json',m)
if __name__=='__main__':main(Path(sys.argv[1]))
