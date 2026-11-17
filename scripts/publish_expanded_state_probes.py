"""Verify and publish matched original/expanded-encoder linear state probes."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

from state_probe_common import digest,save
from state_probe_baselines import baseline_csv_rows,baseline_markdown
from publish_state_probes import verify,csv_rows

PROJECT=Path('/projects/bgzj/Text-JEPA')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    run=parser.parse_args().run_dir.resolve();m=json.loads((run/'run.json').read_text());m['run_directory']=str(run)
    prior=Path(m['prior_run']);summary=json.loads((run/'summary.json').read_text())
    metrics=json.loads((run/'probe_metrics.json').read_text());learning=json.loads((run/'probe_learning.json').read_text())
    for name,sha in m['input_sha256'].items():assert digest(run/name)==sha
    assert digest(run/'features/examples.jsonl')==m['reference_examples_sha256']==digest(prior/'features/examples.jsonl')
    new_verification=verify(run,m,summary,metrics)
    original=json.loads((prior/'run.json').read_text());original['candidates']={'sigreg_50':original['candidates']['sigreg_50']}
    assert original['candidates']['sigreg_50']['checkpoint_sha256']==m['reference_checkpoint_sha256']
    old_summary=json.loads((prior/'summary.json').read_text());old_metrics=json.loads((prior/'probe_metrics.json').read_text())
    old_verification=verify(prior,original,old_summary,old_metrics)
    old_metrics=[row for row in old_metrics if row['candidate']=='sigreg_50']
    old_learning=[row for row in json.loads((prior/'probe_learning.json').read_text()) if row['candidate']=='sigreg_50']
    old_folder=PROJECT/'results/alfworld/text-jepa/sigreg_sweep_original_corpus/runs/weight_50/probes'
    old_rows=[row for row in csv.DictReader((old_folder/'metrics.csv').open()) if row['candidate']=='sigreg_50']
    new_rows=csv_rows(m,metrics,learning)
    for row in new_rows:
        if row['record_type']=='feature_extraction':row['scope']='expanded_encoder_feature_extraction';row['shared_measurement']=False
    baseline=json.loads((run/'constant_random_baselines.json').read_text())
    assert baseline['examples_sha256']==m['reference_examples_sha256']
    baseline_rows=baseline_csv_rows(baseline)
    labels={'sigreg_50':'Original corpus encoder','expanded_sigreg_50':'Expanded corpus encoder'}
    for probe in summary['probes']:
        with np.load(prior/'probes'/('sigreg_50__'+probe+'.npz')) as old, np.load(run/'probes'/('expanded_sigreg_50__'+probe+'.npz')) as new:
            np.testing.assert_array_equal(old['vocabulary'],new['vocabulary'])
    identity=dict(run=str(run),prior_run=str(prior),created_utc=m['created_utc'],
        split_sha256=digest(run/'split.json'),examples_sha256=m['reference_examples_sha256'],
        checkpoint_hashes={**{k:c['checkpoint_sha256'] for k,c in m['candidates'].items()},'sigreg_50':m['reference_checkpoint_sha256']})
    for experiment,selected in [(m['experiment'],['expanded_sigreg_50']),
                                 (m['comparison_experiment'],['sigreg_50','expanded_sigreg_50'])]:
        folder=result_path(PROJECT / 'results', experiment);archive=PROJECT/'results/archive/alfworld/text-jepa'/experiment
        publication=archive/'publication.json'
        if publication.exists():assert json.loads(publication.read_text())['identity']==identity
        else:assert not folder.exists(),'Never replace another experiment identity'
        folder.mkdir(parents=True,exist_ok=True);archive.mkdir(parents=True,exist_ok=True)
        rows=[dict(row,corpus=labels[row['candidate']],source_run=str(prior if row['candidate']=='sigreg_50' else run))
              for row in old_rows+new_rows if row['candidate'] in selected]+baseline_rows
        fields=sorted({key for row in rows for key in row})
        with (folder/'metrics.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for target,panels in zip(summary['probes'],axes):
            for candidate in selected:
                points=[row for row in old_learning+learning if row['candidate']==candidate and row['probe']==target]
                for ax,field,title in zip(panels,['total_loss','prediction_loss','l2_loss'],['Total linear-probe objective','Sum of mean binary cross-entropies','Weighted L2 penalty']):
                    ax.plot([r['optimizer_step'] for r in points],[r[field] for r in points],label=labels[candidate])
                    ax.set(xlabel='L-BFGS optimizer iterations',ylabel=title,title=target.replace('_',' '));ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Matched linear state probes · frozen original/expanded SIGReg-50 encoders\nIdentical labeled histories, game-disjoint 80/20 probe split, readout recipe and thresholds')
        fig.text(.5,.008,'Unsmoothed readout-training losses. Encoder SIGReg is not part of this objective. L2 coefficient = 0.001.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.035,1,.93));fig.savefig(folder/'convergence.png',dpi=160);plt.close(fig)
        results=[r for r in old_metrics+metrics if r['candidate'] in selected and r['split'] in ['probe_eval','probe_eval_at_receptacle']]
        table=[]
        for row in results:
            table.append(f"| {labels[row['candidate']]} | {row['probe']} | {row['split']} | {row['n']:,} | {row['exact_match_accuracy']:.2%} | {row['balanced_accuracy']:.2%} | {row['macro_f1']:.2%} | {row['micro_f1']:.2%} |")
        text=f'''# Matched linear probes of the expanded-corpus encoder

Completed frozen-encoder probing after **1,000 JEPA updates / 64,000 processed windows**, batch 64, peak LR 1e-3, SIGReg 50 with no batch multiplier, seed 42. The expanded encoder trained on 5,567 trajectories / 42,078 windows; the reused original encoder trained on 3,553 trajectories / 18,042 windows. Both use the same 3,553 official training games. No encoder or backbone weights were updated for this probe study.

Readout fitting and evaluation use **exactly the original 28,701 labeled states and tokenized histories**: **22,946 fitting states from 2,842 games**, **5,755 evaluation states from 711 games**. The fixed original game-disjoint 80/20 split and all oracle labels are reused byte-for-byte, not regenerated or reassigned. All these games were seen during JEPA training; this measures probe-fitting generalization within the encoders' training games, not held-out world-model generalization. No official validation/test games or new split. The original model's readouts, predictions and results are reused and independently rescored.

| Encoder | Target | Evaluation scope | States | Exact-set accuracy | Mean balanced accuracy | Macro positive F1 | Micro positive F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
'''+ '\n'.join(table)+f'''

The holding target is binary `holds`, checked against `holdsAny`. Receptacle targets are 27 independent type indicators joined from `atLocation` → `receptacleAtLocation` → `receptacleType`; **all co-located types are true**, all types are false at the initial no-receptacle position, and no artificial no-receptacle class is added. There are 5,044 evaluation states at a receptacle. Evaluate location mainly using positive F1 and balanced accuracy; bit accuracy is dominated by negative labels. Exact-set location accuracy requires every indicator to be correct. Holding exact-set accuracy is ordinary binary accuracy.

The original history builder retains the goal and uses 510 text tokens / 512 including special tokens. Action t and oracle labels are excluded from input H_t. RoBERTa-base and each 64-dimensional observation head are frozen in evaluation mode, with that checkpoint's saved BatchNorm statistics. The new features' per-state IDs, labels, split and token-input hashes exactly match the original feature metadata.

Each target group uses an independent **linear sigmoid** readout, no hidden layer, threshold **0.5** per output, and no argmax. Standardize features using fitting states only. Fit with CPU float64 L-BFGS / strong Wolfe, zero-initialized weights/biases, nominal maximum 300 iterations (actual counts retained), unweighted mean BCE per output summed across outputs plus `0.5 × 0.001 × ||W||²`, with unpenalized bias. No evaluation-based hyperparameter selection. Vocabulary and constant baselines use fitting labels only. This matches the original readout implementation; only checkpoint-training provenance is separated from the common probe dataset.

![Readout convergence](convergence.png)

[Metrics CSV](metrics.csv) retains every recorded line-search objective evaluation, optimizer summary, final fit/evaluation score, per-type confusion count and baseline. Probe optimizer iterations and processed-example counts are separate from encoder updates and processed windows. The plot shows unsmoothed total, BCE and weighted L2 probe losses; no encoder SIGReg term is part of the supervised readout objective. The original feature timing is a shared measurement for the earlier three-head extraction; expanded feature timing measures its single new head. Do not treat the former as a single-head timing benchmark.

{baseline_markdown(baseline).replace('all three encoders','both encoders')}

This is a matched, single-seed, single-split comparison of linear accessibility of holding and coarse location on the original histories. It does not establish exact-object tracking, policy performance, causal use of the representation, or world-model generalization to unseen games. Location text and short successful demonstrations may provide shortcuts. The larger JEPA training corpus changes trajectory mixture as well as size; the comparison does not isolate those factors.

Verification independently rejoins saved oracle facts, reconstructs predictions from frozen features and readout weights, checks fitting-only normalization and vocabularies, recomputes all binary confusion counts and final objectives for both encoders, and matches exported CSV values and decoded PNGs. Original data, checkpoints and experiment identities are preserved. No commits or pushes.

- [Expanded probe run, frozen source, features, readout weights, predictions and monitor receipts]({run}).
- [Reused original probe run]({prior}); [fixed split]({run}/split.json); [labels]({run}/labelled_trajectories.jsonl).
- [Expanded encoder checkpoint]({m['candidates']['expanded_sigreg_50']['checkpoint']}); [original encoder results]({old_folder}/README.md).
- [Independent verification]({archive}/verification.json); [detailed scores]({archive}/probe_metrics.json); [constant/random baselines]({archive}/constant_random_baselines.json).
'''
        (folder/'README.md').write_text(text)
        exported=list(csv.DictReader((folder/'metrics.csv').open()));assert len(exported)==len(rows)
        for actual,expected in zip(exported,rows):assert all(actual[k]==str(v) for k,v in expected.items())
        with Image.open(folder/'convergence.png') as image:image.verify()
        v=dict(verified=True,new_encoder=new_verification,reused_original=old_verification,
            same_labeled_states_split_and_token_inputs=True,csv_rows=len(rows),csv_values_match=True,png_decoded=True)
        save(archive/'verification.json',v)
        save(archive/'probe_metrics.json',old_metrics+metrics)
        shutil.copyfile(run/'constant_random_baselines.json',archive/'constant_random_baselines.json')
        save(archive/'publication.json',dict(identity=identity,published_sha256={p.name:digest(p) for p in folder.iterdir()}))
        index=PROJECT/'results/README.md';entry=f'- [ALFWorld / Text-JEPA: {experiment}](alfworld/text-jepa/{result_relative_path(experiment)}/README.md) — original labeled histories and fixed probe split; SIGReg-50 original versus expanded encoder.\n'
        if entry not in index.read_text():
            with index.open('a') as stream:stream.write(entry)
    save(run/'publication_verified.json',dict(verified=True,completed_utc=datetime.now(timezone.utc).isoformat(),
        experiment=m['experiment'],comparison_experiment=m['comparison_experiment'],same_inputs=True,
        new_encoder_verification=new_verification,original_verification=old_verification))
    print(json.dumps(dict(verified=True,comparison=m['comparison_experiment'])))


if __name__=='__main__':main()
