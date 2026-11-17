"""Publish equal-config loss curves for original and expanded ALFWorld corpora."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path


import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from publish_training_run import load_run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_run(path):
    manifest, trial, rows = load_run(path)
    config = json.loads((path/'config.yaml').read_text())
    population = json.loads((path/'summary.json').read_text())['dataset_windows']
    episodes = [json.loads(line) for line in Path(manifest['dataset']).read_text().splitlines()]
    assert digest(Path(manifest['dataset'])) == manifest['dataset_sha256']
    assert sum(max(0, len(e['steps'])-3) for e in episodes) == population
    allowed = set(json.loads((path/'training_ids.json').read_text()))
    assert all(e['task_id'] in allowed and e['split']==e['official_split']=='train' for e in episodes)
    steps = [json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines()]
    assert len(steps) == 1000 and manifest['batch_size'] == 64 and manifest['sigreg_weight'] == 50
    orders = {}
    batches = population//64
    for row in steps:
        step = row['step']
        epoch, offset = divmod(step, batches)
        if epoch not in orders:
            order = list(range(population))
            random.Random(42+epoch).shuffle(order)
            orders[epoch] = order
        indices = orders[epoch][offset*64:(offset+1)*64]
        assert hashlib.sha256(json.dumps(indices).encode()).hexdigest() == row['batch_indices_sha256']
        expected_lr = .001*(step/100 if step < 100 else .5*(1+math.cos(math.pi*(step-100)/900)))
        assert math.isclose(row['applied_learning_rate'], expected_lr, abs_tol=1e-12)
    for name, sha in manifest['source_sha256'].items():
        assert digest(path/'source'/name) == sha
    return dict(path=path, manifest=manifest, trial=trial, rows=rows, config=config,
                population=population, trajectories=len(episodes))


def plot(path, loaded):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    specs = [('total_loss','Total objective','train_step'),
             ('prediction_loss','Prediction loss (sum over K=3)','train_step'),
             ('sigreg_discrepancy','SIGReg discrepancy (no batch multiplier or weight)','train_step'),
             ('latent_avg_std','Training-batch mean latent std','train_step'),
             ('latent_effective_rank','Training-pool probe effective rank','probe'),
             ('prediction_over_identity','Training-pool probe prediction / identity','probe')]
    for item in loaded:
        for ax, (field, label, scope) in zip(axes.flat, specs):
            rows = [r for r in item['rows'] if field in r and
                    (r['record_type']=='train_step' if scope=='train_step' else r['record_type'].startswith('probe'))]
            rows.sort(key=lambda r:r['optimizer_step'])
            ax.plot([r['optimizer_step'] for r in rows], [r[field] for r in rows],
                    label=item['label'], marker='o' if scope=='probe' else None,
                    markersize=3, linewidth=1)
            ax.set(xlabel='Optimizer updates', ylabel=label)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    axes[1,2].set_yscale('log')
    axes[1,2].set_ylabel('Probe prediction / identity (log scale)')
    for ax in axes[0]:
        ax.secondary_xaxis('top', functions=(lambda x:x*64, lambda x:x/64)).set_xlabel('Training windows processed')
    axes[1,0].axhline(1, color='gray', linestyle='--', linewidth=1)
    axes[1,2].axhline(1, color='gray', linestyle='--', linewidth=1)
    fig.suptitle('ALFWorld corpus comparison · identical batch 64 / LR 1e-3 / SIGReg 50 / seed 42\n'
                 '1,000 updates = 64,000 processed windows; no SIGReg batch multiplier')
    fig.text(.5,.008,'Unsmoothed measurements. Probe markers use each run’s own training pool; no held-out evaluation.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.93))
    fig.savefig(path, dpi=170)
    plt.close(fig)
    with Image.open(path) as image:
        image.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-file', type=Path, required=True)
    args = parser.parse_args()
    study = json.loads(args.study_file.read_text())
    loaded = [verify_run(Path(p)) for p in study['run_directories']]
    assert loaded[0]['config'] == loaded[1]['config']
    for item, label in zip(loaded, ['Original Agent-G2 (18,042 windows)', 'Expanded corpus (42,078 windows)']):
        item['label'] = label
    assert [item['population'] for item in loaded] == [18042, 42078]
    assert [item['trajectories'] for item in loaded] == [3553, 5567]
    code = ['train.py','evaluate.py','scripts/train_updates.py'] + [n for n in loaded[0]['manifest']['source_sha256'] if n.startswith(('models/','losses/','data/'))]
    assert all(loaded[0]['manifest']['source_sha256'][n] == loaded[1]['manifest']['source_sha256'][n] for n in code)
    root = Path(study['results_root'])
    for experiment, selected in [(study['new_experiment'], [loaded[1]]), (study['comparison_experiment'], loaded)]:
        folder = result_path(root, experiment)
        archive = root/'archive/alfworld/text-jepa'/experiment
        identity = [dict(run=str(i['path']), dataset_sha256=i['manifest']['dataset_sha256'],
                         created_utc=i['manifest']['created_utc']) for i in selected]
        record = archive/'publication.json'
        if record.exists():
            assert json.loads(record.read_text())['identity'] == identity
        else:
            assert not folder.exists(), 'Never overwrite another experiment identity'
        folder.mkdir(parents=True, exist_ok=True)
        archive.mkdir(parents=True, exist_ok=True)
        rows = []
        for item in selected:
            for row in item['rows']:
                rows.append(dict(row, corpus=item['label'], source_run=str(item['path']),
                    dataset_sha256=item['manifest']['dataset_sha256'], dataset_trajectories=item['trajectories'],
                    dataset_windows=item['population'], effective_data_passes=row['processed_windows']/item['population']))
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (folder/'metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        plot(folder/'convergence.png', selected)
        table = []
        for item in selected:
            probe = item['trial']['probe']
            steps = [r for r in item['rows'] if r['record_type']=='train_step'][-100:]
            mean_pred = sum(r['prediction_loss'] for r in steps)/100
            mean_sigreg = sum(r['sigreg_discrepancy'] for r in steps)/100
            table.append(f"| {item['label']} | {item['trajectories']:,} | {item['population']:,} | {64000/item['population']:.3f} | {mean_pred:.6f} | {mean_sigreg:.6f} | {probe['prediction_over_identity']:.4f} | {probe['effective_rank']:.2f} |")
        title = 'Expanded-corpus SIGReg-50 training' if len(selected)==1 else 'Original vs expanded corpus: SIGReg-50 loss curves'
        text = f'''# {title}

Completed **1,000 updates at batch 64, peak LR 1e-3, SIGReg weight 50, seed 42**, with **64,000 processed training windows per run**. The expanded dataset contains 5,567 successful trajectories and 42,078 K=3 windows, versus 3,553 trajectories and 18,042 windows in the original Agent-G2 corpus. Same 3,553 official training games; no validation/test games or held-out split. Start a fresh model initialization under seed 42, rather than continuing the old trained checkpoint. The new run's interactive preflight checkpoint is resumed for production without repeating its updates.

![Convergence curves](convergence.png)

[All recorded metrics](metrics.csv). The curves are unsmoothed. Axes retain optimizer updates and processed windows. Both runs process 64,000 windows, representing 3.547 original-corpus data passes versus 1.521 expanded-corpus passes; these are exposure ratios, not literal complete epochs, since the sampler drops incomplete batches. Each epoch shuffles with `Random(42 + epoch)`. The expanded corpus mixes original Agent-G2 trajectories, unchanged AgentTraj-L trajectories and explicitly labeled placement-command translations; see the [dataset recipe](/projects/bgzj/Text-JEPA/results/alfworld/text-jepa/dataset_preparation/placement_translation/README.md).

Frozen RoBERTa-base (pinned `e2da8e2f811d1448a5b465c236feacd80ffbac7b`); separate learned pooling heads; observation projection 768→1024→BatchNorm→GELU→64; action projection 768→1024→LayerNorm→GELU→64; residual 128→512→512→64 predictor. Detached targets; no EMA. AdamW, weight decay .01, gradient clip 1, FP32, 100-update linear warmup followed by cosine decay, three-step prediction summed with discount 1, 510-token history budget, observation/action limits 512/32. SIGReg: 1,024 directions, 17 knots, no batch multiplier. Its figure panel shows the unweighted discrepancy; CSV retains total, prediction, raw/weighted SIGReg, per-horizon losses, health, timing and memory measurements.

| Corpus | Trajectories | Dataset windows | Exposure passes | Last-100 mean prediction ↓ | Last-100 mean SIGReg discrepancy ↓ | Final probe prediction / identity ↓ | Final probe effective rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''+'\n'.join(table)+'''

Training losses use different trajectory distributions. Learned target geometry can differ between runs, so lower prediction MSE or total loss alone does not establish better representations. Probes retain the original recipe: a fixed random 64-window sample from each run's own training pool, evaluated at initialization and every 100 updates. Those probe sets differ across corpora; their ratios and ranks are descriptive training diagnostics, not a common held-out comparison or a task-success evaluation. Longer AgentTraj-L histories may also be truncated more often under the unchanged text budget. This experiment does not isolate dataset size from the changed trajectory mixture.

Verification checks every source/config/data hash, all 1,000 optimizer steps and deterministic batch-index hashes per run, the applied LR schedule, finite metrics, loss decomposition, source-code equality for model/loss/training/data logic, serialized CSV agreement with logs and PNG decoding. Final checkpoint verification and persistent monitor receipts remain in the original work run. No old experiment was replaced, and no commits or pushes were made.

'''
        text += '\n'.join(f"- [{i['label']}: logs, config, probes and checkpoints]({i['path']})" for i in selected)
        text += f"\n\n[Verification]({archive}/verification.json) · [Publication identity]({archive}/publication.json).\n"
        (folder/'README.md').write_text(text)
        saved = list(csv.DictReader((folder/'metrics.csv').open()))
        assert len(saved) == len(rows)
        for actual, expected in zip(saved, rows):
            assert all(actual[k] == str(v) for k, v in expected.items())
        verification = dict(verified=True, csv_rows=len(rows),
            record_counts=dict(Counter(r['record_type'] for r in rows)),
            all_metrics_match_source_logs=True, all_samplers_and_lr_schedules_verified=True,
            identical_configs_and_training_implementation=True, png_decoded=True,
            sigreg_batch_scaling=False, training_only=True)
        (archive/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
        (archive/'study.json').write_bytes(args.study_file.read_bytes())
        record.write_text(json.dumps(dict(identity=identity, published_sha256={p.name:digest(p) for p in folder.iterdir()},
            renderer=dict(path=str(Path(__file__).resolve()),sha256=digest(Path(__file__)))), indent=2)+'\n')
        entry=f'- [ALFWorld / Text-JEPA: {experiment}](alfworld/text-jepa/{result_relative_path(experiment)}/README.md) — identical SIGReg-50 recipe; original versus expanded trajectory corpus.\n'
        index=root/'README.md'
        if entry not in index.read_text():
            with index.open('a') as stream:
                stream.write(entry)
    receipt=dict(verified=True, original_run=str(loaded[0]['path']), new_run=str(loaded[1]['path']),
                 new_experiment=study['new_experiment'], comparison_experiment=study['comparison_experiment'],
                 completed_utc=datetime.now(timezone.utc).isoformat())
    (loaded[1]['path']/'publication_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':
    main()
