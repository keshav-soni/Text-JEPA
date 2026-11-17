"""Verify matched current/next-state readouts and attach a weight-50 probe report."""
try:
    from results_paths import result_archive_path
except ModuleNotFoundError:
    from scripts.results_paths import result_archive_path

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

import consolidate_probe_results as comparison
from publish_probe_dynamics import verify_point, SCALARS, TARGETS
from publish_next_state_probes import verify as verify_next
from state_probe_common import digest, records, save
from state_probe_baselines import baseline_csv_rows


def current_scores(run, m):
    prior = Path(m['prior_run'])
    examples = records(prior/'features/examples.jsonl')
    assert digest(prior/'features/examples.jsonl') == m['reference_examples_sha256']
    split = json.loads((run/'split.json').read_text())
    assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    train = np.array([r['split'] == 'probe_train' for r in examples])
    assert len(examples) == 28701 and int(train.sum()) == 22946
    canonical = {}
    for target in TARGETS:
        stem = 'sigreg_50__'+target
        with np.load(prior/'probes'/(stem+'.npz')) as model:
            vocabulary = model['vocabulary'].tolist()
        with np.load(prior/'probes'/(stem+'_predictions.npz')) as saved:
            canonical[target] = dict(vocabulary=vocabulary, y=saved['y'])
    verified = {}
    metrics, rows = [], []
    for curve, config in m['curves'].items():
        assert config['sigreg_weight'] >= 1
        for step_text, key in config['points'].items():
            step = int(step_text)
            point = m['points'][key]
            directory = Path(point['probe_dir']).parent
            cache = Path(point['cache_dir'])
            raw = point['probe_candidate']
            if key not in verified:
                verified[key] = verify_point(directory, cache, raw, examples, train, canonical)
            metadata = dict(candidate=curve, configuration=curve, curve_label=config['label'],
                sigreg_weight=config['sigreg_weight'], corpus=config['corpus'], dataset_windows=config['dataset_windows'],
                configured_training_updates=config.get('training_updates',max(int(s) for s in config['points'])),
                configured_warmup_updates=config.get('warmup_updates',max(int(s) for s in config['points'])//10),
                encoder_optimizer_step=step, encoder_processed_windows=64*step,
                effective_data_epochs=64*step/config['dataset_windows'], point_id=key,
                analysis='current_state_dynamics', target_alignment='current_state',
                source_probe_candidate=raw, probe_dir=str(directory),
                reused_point=key in m['reused_points'], shared_initialization=step == 0)
            for score in verified[key]:
                metrics.append(dict(score, **metadata))
                common = dict(metadata, probe=score['probe'], split=score['split'], scope=score['scope'], n=score['n'])
                rows.append(dict(common, record_type='probe_score', probe_optimizer_step=score['optimizer_step'],
                    **{k:score[k] for k in SCALARS}, final_total_loss=score['final_total_loss'],
                    final_prediction_loss=score['final_prediction_loss'], final_l2_loss=score['final_l2_loss'],
                    max_gradient=score['max_gradient']))
                for i, label in enumerate(score['vocabulary']):
                    rows.append(dict(common, record_type='probe_type_score', label=label,
                        positive_support=score['per_label_positive_support'][i], negative_support=score['per_label_negative_support'][i],
                        tp=score['per_label_tp'][i], tn=score['per_label_tn'][i], fp=score['per_label_fp'][i], fn=score['per_label_fn'][i],
                        accuracy=score['per_label_accuracy'][i], balanced_accuracy=score['per_label_balanced_accuracy'][i],
                        f1=score['per_label_f1'][i], precision=score['per_label_precision'][i], recall=score['per_label_recall'][i]))
            for target in TARGETS:
                optimization = json.loads((directory/'probes'/(raw+'__'+target+'_optimization.json')).read_text())
                for section, record_type in [('history', 'probe_optimizer'), ('closures', 'probe_loss_evaluation')]:
                    for observation in optimization[section]:
                        row = dict(observation)
                        if 'optimizer_step' in row:
                            row['probe_optimizer_step'] = row.pop('optimizer_step')
                        rows.append(dict(metadata, **row, probe=target, split='probe_train', scope='training_corpus', record_type=record_type))
    assert len(verified) == len(m['points']) and len(metrics) == 6*sum(len(c['points']) for c in m['curves'].values())
    baselines = json.loads((prior/'constant_random_baselines.json').read_text())
    rows += [dict(row, analysis='current_state_baseline', target_alignment='current_state') for row in baseline_csv_rows(baselines)]
    return metrics, rows


def write_report(folder, m, current, nxt):
    cs = {(r['candidate'], r['encoder_optimizer_step'], r['probe'], r['split']):r for r in current}
    ns = {(r['candidate'], r['encoder_optimizer_step'], r['probe'], r['method'], r['split']):r for r in nxt}
    table = []
    for curve, config in m['curves'].items():
        for step in sorted(int(s) for s in config['points']):
            h = cs[(curve, step, 'holding_anything', 'probe_eval')]['accuracy']
            l = cs[(curve, step, 'current_receptacle_types', 'probe_eval_at_receptacle')]
            nh = ns[(curve, step, 'holding_anything', 'predicted_next', 'probe_eval')]['accuracy']
            nl = ns[(curve, step, 'current_receptacle_types', 'predicted_next', 'probe_eval')]
            table.append(f"| {config['label']} | {step} | {step*64:,} | {h:.2%} | {l['exact_match_accuracy']:.2%} | {l['macro_f1']:.2%} | {nh:.2%} | {nl['exact_match_accuracy']:.2%} | {nl['macro_f1']:.2%} |")
    steps_text=', '.join(f'{s:,}' for s in m.get('probe_steps',[0,100,300,600,1000]))
    text = f'''# SIGReg-50 linear probes: initial-state versus horizon-averaged regularization

Probe the completed **{m.get('training_updates',1000):,}-update horizon-averaged SIGReg-50 expanded-corpus run** at updates **{steps_text}**, alongside the existing SIGReg-50 reference runs. Only weight 50 is included. No world models were retrained. The **{len(m['new_points'])} new trained checkpoints** have newly fitted current-state readouts; the shared step-zero readouts and all reference curves are reused from verified artifacts. Reference curves end at their last measured checkpoint; no points are extrapolated beyond their completed training budgets.

![Current-state and next-state probe comparison](convergence.png)

The four plot rows match the requested reference: current-state readout scores; predicted-next versus encoded-next on matched next-state targets; prediction gain over copying the current latent on all transitions; and that gain on variable-changing transitions. The columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints, with unsmoothed connecting guides. Curves retain optimizer updates and processed-window exposure; corpus populations differ, so equal updates are not equal corpus passes.

**Fixed protocol.** Reuse the same exact-replay oracle labels, tokenized histories and seed-42 80/20 split by game on the original 3,553 official-training trajectories: 2,842 fitting / 711 evaluation games; 22,946 fitting / 5,755 evaluation current states. No game overlap, new labeling, official validation/test episodes or evaluation-based hyperparameter selection. All 27 co-located receptacle types can independently be true; no-receptacle states have every type false. Location current-state panels evaluate the 5,044 at-receptacle states.

RoBERTa and all world-model components are frozen in evaluation mode, including saved BatchNorm statistics. At each checkpoint, fit two affine sigmoid readouts on current-state latents, with fitting-only mean/std, independent threshold .5, unweighted mean BCE per output summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias, CPU float64 L-BFGS/strong Wolfe and the unchanged nominal 300-iteration stopping recipe. All optimizer and line-search observations remain in the CSV.

**Matched next states.** Apply the same checkpoint's fitted current-state readout and unchanged normalization to `predictor(z_t, action_encoder(a_t))`, actual encoded `z_(t+1)`, and copied `z_t`. Compare all three against exactly the same t+1 labels, retaining no-ops and terminal targets. There are 20,104 fitting / 5,044 evaluation transitions. Changed-only evaluation subsets contain 1,679 holding changes / 2,337 complete-location-set changes; no readouts are refitted on these subsets. Current holding includes initial states (5,755), so it is not interchangeable with matched next-state holding (5,044). Encoded-next is a reference, not a guaranteed upper bound.

Expanded runs use 42,078 training windows, versus 18,042 for the original baseline. Every 1,000 updates processes 64,000 windows, about 1.521 expanded-corpus versus 3.547 original-corpus passes. The 3,000-update run processes 192,000 windows (4.563 expanded-corpus passes) and stretches the same 10% warmup/cosine rule to a 300-update warmup. Its comparison with a completed 1,000-update run therefore changes both training exposure and the LR schedule; equal updates also need not follow the same LR trace. The original-corpus baseline additionally changes the training mixture. The probe evaluation games were seen during world-model training, so these scores test held-out readouts within the training corpus, not unseen-environment generalization or control success. Single seed, linear decodability, textual shortcuts and a fixed threshold limit interpretation.

| Method | Updates | Windows | Current holding | Current location exact set | Current location macro F1 | Predicted next holding | Predicted next location exact set | Predicted next location macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    text += '\n'.join(table)+'\n\n[All score, per-type, baseline and readout-optimization measurements](metrics.csv). Training-only world-model losses remain in [the parent training report](../README.md). This probe folder has its own run identity and does not replace the parent training CSV or convergence figure.\n\n'
    text += f"[Probe run and caches]({m['probe_run']}) · [Source manifest]({m['probe_run']}/run.json) · [Independent verification]({m['probe_archive']}/verification.json).\n"
    (folder/'README.md').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    run = parser.parse_args().run_dir.resolve()
    m = json.loads((run/'run.json').read_text())
    assert json.loads((run/'workflow_summary.json').read_text())['complete']
    for name, sha in m['source_sha256'].items():
        assert digest(Path(m['source_directory'])/name) == sha
    for name, sha in m['input_sha256'].items():
        assert digest(run/name) == sha
    parent = Path(m['parent_results_dir'])
    for name in ['metrics.csv', 'convergence.png']:
        assert digest(parent/name) == m['parent_artifact_sha256'][name], 'Preserve parent training measurements'
    current, rows = current_scores(run, m)
    nxt_run = run/'next_state'
    nm = json.loads((nxt_run/'run.json').read_text())
    nxt, next_rows, baselines, verification = verify_next(nxt_run, nm)
    rows += [dict(r, analysis='next_state_dynamics', target_alignment='next_state', configuration=r['candidate']) for r in next_rows]
    for filename in ['preflight_summary.json', 'summary.json']:
        f = json.loads((run/'features'/filename).read_text())
        rows.append(dict(candidate='shared', record_type='feature_extraction_'+filename.removesuffix('.json'),
            scope=f"{len(m['new_points'])}_new_horizon_mean_checkpoint_heads", elapsed_seconds=f['extraction_seconds'], peak_allocated_gib=f['peak_allocated_gib'], gpu=f['gpu']))
    folder = Path(m['results_dir'])
    archive = result_archive_path(parent)/'probes'
    identity = dict(run=str(run), created_utc=m['created_utc'], curves=m['curves'],
                    checkpoints={key:point['checkpoint_sha256'] for key, point in m['new_points'].items()},
                    split_sha256=m['input_sha256']['split.json'])
    publication = archive/'publication.json'
    if publication.exists():
        assert json.loads(publication.read_text())['identity'] == identity
    else:
        assert not folder.exists(), 'Preserve probe experiment identity'
    folder.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        backup = archive/'previous'/digest(path)/path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(path, backup)
    with (folder/'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    comparison.COLORS['horizon_sigreg_50'] = '#d62728'
    for key in m['curves']:
        if key.startswith('horizon_sigreg_50_'):
            comparison.COLORS[key] = '#1f77b4'
    comparison.plot(folder, list(m['curves']), nm, current, nxt, baselines)
    write_report(folder, dict(m, probe_run=str(run), probe_archive=str(archive)), current, nxt)
    with Image.open(folder/'convergence.png') as image:
        image.verify()
    exported = list(csv.DictReader((folder/'metrics.csv').open()))
    assert len(exported) == len(rows)
    for actual, expected in zip(exported, rows):
        assert all(actual[key] == str(value) for key, value in expected.items())
    verification.update(current_state_scores_recomputed=True, newly_fitted_checkpoint_pairs=len(m['new_points']),
        reused_checkpoint_pairs=len(m['reused_points']), comparison_weights=[50], current_state_score_rows=len(current),
        current_state_probe_training_performed=True,next_state_readout_refitting_performed=False,
        csv_rows=len(rows), all_serialized_values_match_logs=True, png_decoded=True,
        parent_training_csv_and_figure_unchanged=True, publication_scope='parent_experiment/probes')
    save(archive/'verification.json', verification)
    save(run/'probe_scores.json', dict(current=current, next_state=nxt))
    save(publication, dict(identity=identity, published_sha256={p.name:digest(p) for p in folder.iterdir()}))
    parent_readme = parent/'README.md'
    link = '\n\n## Matched state probes\n\n[Current-state and next-state SIGReg-50 probe comparison](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Compare horizon-averaged SIGReg with both existing weight-50 baselines, preserving these training results.\n'
    if '](probes/README.md)' not in parent_readme.read_text():
        backup = archive/'parent_previous'/digest(parent_readme)/'README.md'
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent_readme, backup)
        parent_text=parent_readme.read_text().replace(
            'No supervised holding/location probes were fitted for this 3,000-update model.',
            'Supervised holding/location readouts are now reported separately in the linked probe comparison; the diagnostics in this training report remain training-pool measurements.')
        parent_readme.write_text(parent_text+link)
    parent_publication = archive.parent/'publication.json'
    parent_record = json.loads(parent_publication.read_text())
    for key in parent_record['published_sha256']:
        if key.endswith('/README.md'):
            parent_record['published_sha256'][key] = digest(parent_readme)
    parent_record['probe_comparison'] = dict(run=str(run), results=str(folder), weights=[50])
    save(parent_publication, parent_record)
    save(run/'publication_verified.json', dict(verified=True, results=str(folder), csv_rows=len(rows),
        checkpoints=sum(len(c['points']) for c in m['curves'].values()), physical_points=len(m['points']),
        compared_weights=[50], parent_training_artifacts_preserved=True))
    print(json.dumps(dict(results=str(folder), verification=verification)))


if __name__ == '__main__':
    main()
