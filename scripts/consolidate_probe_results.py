"""Consolidate verified current/next-state probe exports without changing measurements."""

try:
    from results_paths import result_path, result_relative_path
except ModuleNotFoundError:
    from scripts.results_paths import result_path, result_relative_path

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from state_probe_common import digest, save
from publish_next_state_probes import verify, STEPS

PROJECT = Path('/projects/bgzj/Text-JEPA')
BASE = PROJECT / 'results/alfworld/text-jepa'
ARCHIVE = PROJECT / 'results/archive/alfworld/text-jepa'
FINAL = 'linear_state_probes_holding_receptacle_sigreg_'
CURRENT = 'linear_state_probes_holding_receptacle_training_dynamics_sigreg_'
NEXT = 'linear_state_probes_next_state_dynamics_'
FOUR_CURRENT = 'linear_state_probes_training_dynamics_original_and_expanded_corpus'
FOUR = 'linear_state_probes_original_and_expanded_corpus'
THREE_NEXT = 'linear_state_probes_holding_receptacle_next_state_training_dynamics_sigreg_10_25_50'
EXPANDED = 'linear_state_probes_expanded_corpus_sigreg_50'
TWO = 'linear_state_probes_original_vs_expanded_corpus_sigreg_50'
COLORS = dict(original_sigreg_10='#1f77b4', original_sigreg_25='#ff7f0e',
              original_sigreg_50='#2ca02c', expanded_sigreg_50='#9467bd')
SPECS = [('holding_anything', 'accuracy', 'Holding accuracy'),
         ('current_receptacle_types', 'exact_match_accuracy', 'Location exact-set accuracy'),
         ('current_receptacle_types', 'macro_f1', 'Location macro positive F1')]


def sources_and_reports():
    reports = {}
    for weight in [10, 25, 50]:
        curve = f'original_sigreg_{weight}'
        reports[FINAL + str(weight)] = ([curve], [
            ('current_state_final', FINAL + str(weight)),
            ('current_state_dynamics', CURRENT + str(weight)),
            ('next_state_dynamics', NEXT + curve)])
    reports[EXPANDED] = (['expanded_sigreg_50'], [
        ('current_state_final', EXPANDED), ('current_state_dynamics', FOUR_CURRENT),
        ('next_state_dynamics', NEXT + 'expanded_sigreg_50')])
    originals = [f'original_sigreg_{w}' for w in [10, 25, 50]]
    reports[FINAL + '10_25_50'] = (originals, [
        ('current_state_final', FINAL + '10_25_50'),
        ('current_state_dynamics', CURRENT + '10_25_50'),
        ('next_state_dynamics', THREE_NEXT)])
    reports[TWO] = (['original_sigreg_50', 'expanded_sigreg_50'], [
        ('current_state_final', TWO), ('current_state_dynamics', FOUR_CURRENT),
        ('next_state_dynamics', NEXT + 'original_and_expanded_corpus')])
    reports[FOUR] = (originals + ['expanded_sigreg_50'], [
        ('current_state_final', FINAL + '10_25_50'), ('current_state_final', EXPANDED),
        ('current_state_dynamics', FOUR_CURRENT),
        ('next_state_dynamics', NEXT + 'original_and_expanded_corpus')])
    return reports


def curve_id(candidate):
    return 'original_' + candidate if candidate in ['sigreg_10', 'sigreg_25', 'sigreg_50'] else candidate


def collect(snapshot, components, curves):
    rows = []
    for analysis, name in components:
        with (snapshot / name / 'metrics.csv').open() as stream:
            for index, raw in enumerate(csv.DictReader(stream)):
                config = curve_id(raw['candidate'])
                if config not in curves and raw['candidate'] not in ['shared', 'state_independent']:
                    continue
                row = dict(raw, analysis=analysis, configuration=config,
                           target_alignment='next_state' if analysis == 'next_state_dynamics' else 'current_state',
                           source_experiment=name, source_csv_row=index + 2)
                rows.append(row)
    return rows


def plot(folder, curves, m, current, nxt, baselines):
    current_baselines = json.loads((Path(m['prior_run']) / 'constant_random_baselines.json').read_text())
    cs = {(curve_id(r['candidate']), r['encoder_optimizer_step'], r['probe'], r['split']): r for r in current}
    ns = {(r['candidate'], r['encoder_optimizer_step'], r['probe'], r['method'], r['split']): r for r in nxt}
    population = m['curves'][curves[0]]['dataset_windows']
    same_population = len({m['curves'][c]['dataset_windows'] for c in curves}) == 1
    all_steps = sorted({int(step) for curve in curves for step in m['curves'][curve]['points']})
    tick_steps = all_steps if len(all_steps) <= 5 else sorted({0, *range(1000,max(all_steps)+1,1000),max(all_steps)})
    fig, axes = plt.subplots(4, 3, figsize=(17, 17))
    for col, (probe, field, title) in enumerate(SPECS):
        for curve in curves:
            steps = sorted(int(step) for step in m['curves'][curve]['points'])
            xx = [step * 64 / population if same_population else step for step in steps]
            split = 'probe_eval' if probe == 'holding_anything' else 'probe_eval_at_receptacle'
            actual = [cs[(curve, step, probe, split)][field] * 100 for step in steps]
            axes[0, col].plot(xx, actual, color=COLORS[curve], marker='o', label=m['curves'][curve]['label'])
            def values(method, scope):
                return [ns[(curve, step, probe, method, scope)][field] * 100 for step in steps]
            pred, encoded = values('predicted_next', 'probe_eval'), values('encoded_next', 'probe_eval')
            axes[1, col].plot(xx, pred, color=COLORS[curve], marker='o')
            axes[1, col].plot(xx, encoded, color=COLORS[curve], marker='x', linestyle='--', alpha=.7)
            for row, scope in [(2, 'probe_eval'), (3, 'probe_eval_changed')]:
                gain = [p - c for p, c in zip(values('predicted_next', scope), values('latent_persistence', scope))]
                axes[row, col].plot(xx, gain, color=COLORS[curve], marker='o')
        baseline_name = ('constant_majority_bits' if field == 'accuracy' else
                         'constant_modal_set' if field == 'exact_match_accuracy' else 'constant_all_yes')
        reference = next(r for r in baselines['scores'] if r['probe'] == probe and
                         r['split'] == 'probe_eval' and r['baseline'] == baseline_name)
        axes[1, col].axhline(100 * reference[field], color='black', linestyle=':', label='Fitting-selected constant')
        for row in [0, 1]:
            axes[row, col].set_ylabel('Score (%)')
        for row in [2, 3]:
            axes[row, col].axhline(0, color='black', linestyle=':')
            axes[row, col].set_ylabel('Prediction minus persistence (pp)')
        axes[0, col].set_title(title + '\nCurrent-state readout')
        current_split = 'probe_eval' if probe == 'holding_anything' else 'probe_eval_at_receptacle'
        constant = next(r for r in current_baselines['scores'] if r['probe'] == probe and
                        r['split'] == current_split and r['baseline'] == baseline_name)
        text = ('Always-Yes F1' if field == 'macro_f1' else 'Fitting-selected constant') + f": {constant[field]:.2%}"
        if field != 'macro_f1':
            random = next(r for r in current_baselines['scores'] if r['probe'] == probe and
                          r['split'] == current_split and r['baseline'] == 'training_set_random')
            text += f"; training-set random: {random[field]:.2%}"
        axes[0, col].text(.03, .035, text, transform=axes[0, col].transAxes, fontsize=7,
                         bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
        axes[1, col].set_title('Matched next-state targets')
        axes[2, col].set_title('Next-state gain: all transitions')
        axes[3, col].set_title('Next-state gain: variable-changing transitions')
        axes[0, col].legend(fontsize=7)
        axes[1, col].legend(handles=[Line2D([0], [0], color='black', marker='o', label='Predicted next'),
            Line2D([0], [0], color='black', linestyle='--', marker='x', label='Encoded next'),
            Line2D([0], [0], color='black', linestyle=':', label='Constant (all-Yes for F1)')], fontsize=7)
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
            if same_population:
                ax.set_xlabel(f'World-model effective epochs (windows / {population:,})')
                secondary = ax.secondary_xaxis('top', functions=(lambda e:e*population/64, lambda s:s*64/population))
                secondary.set_xticks(tick_steps)
                secondary.set_xlabel('World-model optimizer updates', fontsize=8)
            else:
                ax.set_xlabel('World-model optimizer updates')
                secondary = ax.secondary_xaxis('top', functions=(lambda s:s*64, lambda w:w/64))
                secondary.set_xticks([s*64 for s in tick_steps])
                secondary.set_xlabel('Processed training windows', fontsize=8)
    fig.suptitle('Linear state probes: current state and one-step predicted next state\n' +
                 ', '.join(m['curves'][c]['label'] for c in curves), fontsize=15)
    fig.text(.5, .012, 'Measured checkpoints; connecting lines are guides, without smoothing. '
             'Current holding: 5,755 states; current location and all next-state scores: 5,044.\n'
             'Changed-only: 1,679 holding / 2,337 location transitions. Same seed-42 game split; training corpus only.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .95))
    fig.savefig(folder / 'convergence.png', dpi=150)
    plt.close(fig)


def readme(folder, curves, m, current, nxt, baselines, snapshot, components, run):
    cs = {(curve_id(r['candidate']), r['encoder_optimizer_step'], r['probe'], r['split']): r for r in current}
    ns = {(r['candidate'], r['encoder_optimizer_step'], r['probe'], r['method'], r['split']): r for r in nxt}
    table = []
    for curve in curves:
        for step in STEPS:
            values = [cs[(curve, step, p, 'probe_eval' if p == 'holding_anything' else 'probe_eval_at_receptacle')][f]
                      for p, f, _ in SPECS[:2]]
            for p, f, _ in SPECS[:2]:
                values += [ns[(curve, step, p, method, 'probe_eval')][f]
                           for method in ['predicted_next', 'encoded_next', 'latent_persistence']]
            table.append(f"| {m['curves'][curve]['label']} | {step} | {step*64:,} | " +
                         ' | '.join(f'{v:.2%}' for v in values) + ' |')
    provenance = '\n'.join(f'- {analysis}: [preserved report]({snapshot/name/"README.md"}) · '
                           f'[original figure]({snapshot/name/"convergence.png"})'
                           for analysis, name in components)
    baseline_table = []
    for row in baselines['scores']:
        if row['split'] == 'probe_eval' and row['probe'] == 'holding_anything':
            baseline_table.append(f"| {row['baseline']} | {row['accuracy']:.2%} |")
    (folder / 'README.md').write_text(f'''# Linear state probes: current state and predicted next state

**{', '.join(m['curves'][c]['label'] for c in curves)}**, frozen at world-model updates **0, 100, 300, 600 and 1,000**. This folder combines the original final-checkpoint study, current-state training dynamics and next-state evaluation for these same runs. Existing run identities, measurements, checkpoints and split are preserved; this is a report consolidation, not a new experiment.

![Current and next-state checkpoint comparison](convergence.png)

Rows show current-state readout scores; predicted-next (solid) versus encoded-next (dashed); prediction gain over copying the current latent on all transitions; and that gain where the relevant label changes. Colors identify configurations in the first row. Lines connect measured points without smoothing. Location panels show exact-set accuracy and positive macro F1; bit accuracy and balanced accuracy remain in the [CSV](metrics.csv). Negative-label imbalance makes bit accuracy alone misleading. Constant baselines in the next-state row use only fitting labels; the F1 line is the always-Yes constant, not a selected F1 optimum.

**Data and labels.** The same 3,553 official-training trajectories are split 80/20 by game, stratified by task type, seed 42: 2,842 fitting / 711 evaluation trajectories, with no overlap. Current-state probes use 22,946 fitting / 5,755 evaluation states. Next-state evaluation uses 20,104 fitting / 5,044 evaluation transitions. These games were seen during JEPA training: this tests held-out readouts within the training corpus, not unseen-environment generalization. No official validation/test episodes are used.

Labels were obtained by exact replay of the saved trajectories, preserving originals. Holding comes from oracle inventory predicates; receptacle types join agent location, co-located receptacles and their types. All **27 co-located type outputs** can independently be true; no-receptacle states have all outputs false. Histories use the original 510-token budget (512 with special tokens), excluding action t and oracle labels. Current-state labels align to H_t before action t. Next-state labels align to H_(t+1) after action t, retaining terminal targets and real no-ops.

**Models and readouts.** Batch 64, peak world-model LR .001, warmup/cosine schedule, 1,000 updates, seed 42; SIGReg has no batch multiplier. Original and expanded corpora contain 18,042 and 42,078 training windows. At update 1,000 each has processed 64,000 windows: 3.547 original-corpus passes versus 1.521 expanded-corpus passes. Common-corpus plots use effective epochs plus optimizer updates; mixed-corpus plots use updates plus processed windows. Each curve's own effective epochs remain in the CSV.

Frozen pretrained RoBERTa feeds a checkpoint-specific 64-dimensional observation head, with saved BatchNorm evaluation statistics. At each checkpoint the existing linear sigmoid readouts use fitting-only mean/std, independent threshold .5, unweighted per-output mean BCE summed over outputs plus `0.5 × .001 × sum(W²)`, unpenalized bias, CPU float64 L-BFGS/strong Wolfe. Nominal maximum 300 iterations is checked between calls of up to five iterations; actual counts and every saved optimizer/line-search measurement are retained. No evaluation-based hyperparameter selection. The shared step-zero trainable heads/predictor are reconstructed under seed 42 and verified against original initial diagnostics; RoBERTa is pretrained, so this is not an entirely random network. Completed step-1,000 readouts are reused.

**Next-state methods.** Use the same checkpoint's observation encoder, action encoder and residual predictor to compute `z_hat_(t+1) = predictor(z_t, action_encoder(a_t))`. Apply the existing current-state readout and its unchanged normalization to (1) predicted next latent, (2) actual encoded next latent, and (3) current latent copied unchanged (latent persistence), scoring all three against the same next-state labels. No probes or world models are fitted for next-state evaluation. Encoded-next is a matched reference, not a guaranteed upper bound. Changed-only subsets contain 1,679 holding changes / 2,337 full location-set changes; readouts are not refitted on these subsets.

Current holding below uses all 5,755 evaluation states. Current location uses the 5,044 at-receptacle states; matched encoded-next location agrees exactly. Next-state holding uses 5,044 transitions, excluding initial states, so compare predicted/encoded/persistence within that matched group rather than subtracting current holding scores directly.

| Encoder | Updates | Windows | Current holding | Current location exact set | Next holding predicted | Next holding encoded | Next holding persistence | Next location predicted exact set | Next location encoded exact set | Next location persistence exact set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
''' + '\n'.join(table) + '''

**Constant/random holding baselines on matched next targets** (selected/parameterized only from fitting transitions; random scores are exact expectations):

| Baseline | Next-state evaluation accuracy |
| --- | ---: |
''' + '\n'.join(baseline_table) + f'''

Current-state holding's fitting-majority constant predicts No (53.15% evaluation accuracy); next-state holding's fitting-majority constant predicts Yes (53.45%), because initial non-holding states are excluded. For location, distinguish per-output-majority bit accuracy from the training-modal complete-set exact accuracy. The CSV retains constant and random baselines separately for current/next targets and all/changed scopes; expected nonlinear random F1 is not invented.

[Metrics CSV](metrics.csv) retains every selected source CSV row and value, including final-checkpoint scores, readout loss/optimizer records, per-type confusion counts, constant/random baselines, representation health and collected timing/memory diagnostics. `analysis`, `target_alignment`, `configuration`, `source_experiment`, and `source_csv_row` distinguish components and reused endpoint measurements. Repeated endpoints reflect reuse, not independent trials. Readout losses are supervised-probe losses, not world-model losses. No missing measurements or intermediate scores are interpolated.

All next-state logits, scores and confusion counts were independently recomputed. NumPy residual-MLP checks cover 64 fixed transitions per physical checkpoint; the 20 displayed points share 17 physical checkpoint/readout pairs. Source feature, checkpoint and readout hashes are verified. Single seed/split, textual shortcuts, imperfect linear decodability, a fixed threshold, one-step prediction and the changed demonstration mixture limit interpretation; these are diagnostics, not control-success scores.

**Provenance and preserved earlier exports**

{provenance}
- [Next-state run, checkpoint/readout paths and persistent monitor receipts]({run}/run.json)
- [Current-state original dynamics]({m['original_dynamics']}/run.json) · [Expanded dynamics]({m['expanded_dynamics']}/run.json)
- [Next-state independent verification]({run}/publication_verified.json)
- [Consolidation verification and source hashes]({run}/report_consolidation/verification.json)

The earlier reports and figures remain in the archive. This folder is the canonical current/next-state report for this configuration collection.
''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(); run = args.run_dir.resolve()
    m = json.loads((run / 'run.json').read_text())
    assert json.loads((run / 'publication_verified.json').read_text())['verified']
    _, _, baselines, prediction_check = verify(run, m)
    current = json.loads((Path(m['expanded_dynamics']) / 'dynamics_scores.json').read_text())
    nxt = json.loads((run / 'next_state_scores.json').read_text())
    reports = sources_and_reports()
    state = run / 'report_consolidation'; state.mkdir(exist_ok=True)
    snapshot = ARCHIVE / 'linear_state_probe_report_consolidation' / 'original_exports'
    snapshot.mkdir(parents=True, exist_ok=True)
    sources = sorted({name for _, components in reports.values() for _, name in components})
    hashes = {}
    for name in sources:
        target = snapshot / name
        if not target.exists():
            shutil.copytree(result_path(PROJECT / 'results', name), target)
        hashes[name] = {p.name:digest(p) for p in target.iterdir() if p.is_file()}
    save(state / 'source_exports.json', hashes)
    counts = {}
    for name, (curves, components) in reports.items():
        folder = result_path(PROJECT / 'results', name); folder.mkdir(parents=True,exist_ok=True)
        rows = collect(snapshot, components, curves)
        with (folder / 'metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
            writer.writeheader(); writer.writerows(rows)
        plot(folder, curves, m, current, nxt, baselines)
        readme(folder, curves, m, current, nxt, baselines, snapshot, components, run)
        with (folder / 'metrics.csv').open() as stream:
            exported = list(csv.DictReader(stream))
        assert len(exported) == len(rows)
        for actual, expected in zip(exported, rows):
            assert all(actual[k] == str(v) for k, v in expected.items())
        # Check the complete saved score grid against independently verified raw scores.
        for curve in curves:
            for step in STEPS:
                for probe, _, _ in SPECS[:2]:
                    for method in ['predicted_next', 'encoded_next', 'latent_persistence']:
                        raw = next(r for r in nxt if r['candidate'] == curve and r['encoder_optimizer_step'] == step
                                   and r['probe'] == probe and r['method'] == method and r['split'] == 'probe_eval')
                        out = [r for r in exported if r['analysis'] == 'next_state_dynamics' and r['configuration'] == curve
                               and r['encoder_optimizer_step'] == str(step) and r['record_type'] == 'next_state_probe_score'
                               and r['probe'] == probe and r['method'] == method and r['split'] == 'probe_eval']
                        assert len(out) == 1
                        for field in ['accuracy', 'balanced_accuracy', 'exact_match_accuracy', 'macro_f1', 'micro_f1']:
                            assert float(out[0][field]) == raw[field]
                for probe, _, _ in SPECS[:2]:
                    for split in ['probe_train', 'probe_eval', 'probe_eval_at_receptacle']:
                        if probe == 'holding_anything' and split.endswith('at_receptacle'): continue
                        raw = next(r for r in current if curve_id(r['candidate']) == curve and r['encoder_optimizer_step'] == step
                                   and r['probe'] == probe and r['split'] == split)
                        out = [r for r in exported if r['analysis'] == 'current_state_dynamics' and r['configuration'] == curve
                               and r['encoder_optimizer_step'] == str(step) and r['record_type'] == 'probe_score'
                               and r['probe'] == probe and r['split'] == split]
                        assert len(out) == 1
                        for field in ['accuracy', 'balanced_accuracy', 'exact_match_accuracy', 'macro_f1', 'micro_f1']:
                            assert float(out[0][field]) == raw[field]
        with Image.open(folder / 'convergence.png') as image: image.verify()
        assert {p.name for p in folder.iterdir()} == {'README.md', 'metrics.csv', 'convergence.png'}
        archive = ARCHIVE / name; archive.mkdir(exist_ok=True)
        publication = archive / 'publication.json'
        if publication.exists() and not (archive / 'publication_before_consolidation.json').exists():
            shutil.copy2(publication, archive / 'publication_before_consolidation.json')
        previous = json.loads(publication.read_text()) if publication.exists() else {
            'identity': dict(run=str(run), curves=curves, experiment=name, source_exports=components)}
        previous.update(layout='consolidated_current_and_next_state',
                        source_exports=[str(snapshot / source) for _, source in components],
                        published_sha256={p.name:digest(p) for p in folder.iterdir()})
        save(publication, previous)
        counts[name] = dict(csv_rows=len(rows), curves=curves, png_decoded=True, values_preserved=True)
    destinations = {}
    for name in sources:
        if name in reports: continue
        if name.startswith(CURRENT): destination = FINAL + name[len(CURRENT):]
        elif name == THREE_NEXT: destination = FINAL + '10_25_50'
        elif name == FOUR_CURRENT or name == NEXT + 'original_and_expanded_corpus': destination = FOUR
        elif name == NEXT + 'expanded_sigreg_50': destination = EXPANDED
        else: destination = FINAL + name.rsplit('_', 1)[-1]
        destinations[name] = destination
        superseded = ARCHIVE / name / 'superseded_export'
        if (result_path(PROJECT / 'results', name)).exists():
            assert not superseded.exists()
            shutil.move(str(result_path(PROJECT / 'results', name)), superseded)
        save(ARCHIVE / name / 'canonical_results.json', dict(canonical=str(result_path(PROJECT / 'results', destination)),
             preserved_export=str(superseded), source_sha256=hashes[name]))
    # Rewrite live documentation only; original archive text is historical evidence.
    for path in [PROJECT / 'README.md', PROJECT / 'results/README.md', *BASE.glob('*/README.md')]:
        content = path.read_text()
        for old, new in sorted(destinations.items(), key=lambda item:-len(item[0])):
            content = content.replace(str(result_path(PROJECT / 'results', old)) + '/', str(result_path(PROJECT / 'results', new)) + '/')
            content = content.replace('results/alfworld/text-jepa/' + old + '/', 'results/alfworld/text-jepa/' + new + '/')
            content = content.replace('(alfworld/text-jepa/' + old + '/', '(alfworld/text-jepa/' + new + '/')
        path.write_text(content)
    index = PROJECT / 'results/README.md'
    lines = [line for line in index.read_text().splitlines() if 'linear_state_probes_' not in line]
    lines += ['', '- Linear state probes: consolidated current-state, next-state, and checkpoint dynamics (training trajectories only):']
    for name, (curves, _) in reports.items():
        lines.append(f"  - [{', '.join(m['curves'][c]['label'] for c in curves)}](alfworld/text-jepa/{result_relative_path(name)}/README.md)")
    index.write_text('\n'.join(lines) + '\n')
    # Source snapshots and predictions remain unchanged; only human-facing export paths move.
    for name, values in hashes.items():
        for filename, sha in values.items(): assert digest(snapshot / name / filename) == sha
    # Every original source row survives in at least one canonical report.
    coverage = {name:set() for name in sources}
    for name in reports:
        with (result_path(PROJECT / 'results', name) / 'metrics.csv').open() as stream:
            for row in csv.DictReader(stream): coverage[row['source_experiment']].add(int(row['source_csv_row']))
    for name in sources:
        with (snapshot / name / 'metrics.csv').open() as stream: count = sum(1 for _ in csv.DictReader(stream))
        assert coverage[name] == set(range(2, count + 2))
    import re
    for name in reports:
        folder = result_path(PROJECT / 'results', name)
        for link in re.findall(r'\]\(([^)]+)\)', (folder / 'README.md').read_text()):
            if link.startswith(('http:', 'https:', '#')): continue
            assert (Path(link) if link.startswith('/') else folder / link).exists(), link
    root_readme = PROJECT / 'README.md'
    content = root_readme.read_text().replace(
        'published in the companion report, preserving the earlier final-only study.',
        'published in the consolidated report; the earlier final-only export is preserved in the archive.')
    marker = '<!-- consolidated-state-probes -->'
    if marker not in content:
        content += f'''\n{marker}
\n## Consolidated current-state and next-state probes
\nFinal-checkpoint scores, current-state dynamics and frozen one-step next-state evaluation now share each configuration's original probe folder, with one CSV, README and comparison plot. The superseded separate exports are archived with source hashes. [Original SIGReg 10/25/50 comparison](results/alfworld/text-jepa/{result_relative_path(FINAL + '10_25_50')}/README.md) · [Original and expanded corpus comparison](results/alfworld/text-jepa/{result_relative_path(FOUR)}/README.md).
\nAt 1,000 updates, predicted-next holding accuracy is **66.73% / 69.47% / 69.53%** for original SIGReg 10/25/50 and **73.43%** for expanded SIGReg 50. Predicted-next location exact-set accuracy is **38.24% / 43.10% / 45.20%** and **42.62%**, respectively. All use the same 5,044 held-out-probe transitions within the original training corpus, unchanged readouts/normalization, and a common fixed split. No new world-model training or probe fitting was performed for next-state evaluation. Independent NumPy predictor checks and rescoring passed at all checkpoints.
'''
    root_readme.write_text(content)
    verification = dict(verified=True, verified_utc=datetime.now(timezone.utc).isoformat(),
        reports=counts, source_exports=hashes, archived_all_original_exports=True,
        csv_all_selected_source_values_preserved=True, all_original_source_rows_covered=True,
        canonical_readme_links_exist=True, current_and_next_score_grids_match=True,
        renderer_sha256=digest(__file__),
        predictions_independently_verified=prediction_check, canonical_mapping=destinations)
    save(state / 'verification.json', verification)
    save(ARCHIVE / 'linear_state_probe_report_consolidation/verification.json', verification)
    for name in reports:
        save(ARCHIVE / name / 'consolidation_verified.json', dict(verified=True, report=counts[name], record=str(state / 'verification.json')))
    manifest = json.loads((run / 'run.json').read_text())
    manifest.setdefault('pre_consolidation_publisher_command', manifest['publisher_command'])
    manifest['publisher_command'] = ['/tmp/text-jepa-results/bin/python', str(run / 'source/scripts/consolidate_probe_results.py'), '--run-dir', str(run)]
    manifest['canonical_results'] = [str(result_path(PROJECT / 'results', name)) for name in reports]
    manifest['source_sha256']['scripts/consolidate_probe_results.py'] = digest(__file__)
    manifest['consolidation_verification'] = str(state / 'verification.json')
    manifest['handled'] = True
    for job in manifest['jobs']:
        if job['job_id'] == '23814833': job.update(handled=True, verified=True, completed=True, last_observed_state='COMPLETED')
    save(run / 'run.json', manifest)
    # Historical launch recipes remain intact; report refresh commands use the canonical renderer.
    source_runs = {
        m['prior_run']:[FINAL+str(w) for w in [10, 25, 50]]+[FINAL+'10_25_50'],
        m['original_dynamics']:[FINAL+str(w) for w in [10, 25, 50]]+[FINAL+'10_25_50'],
        m['expanded_dynamics']:[EXPANDED, TWO, FOUR],
    }
    expanded_manifest = json.loads((Path(m['expanded_dynamics']) / 'run.json').read_text())
    source_runs[expanded_manifest['final_probe_run']] = [EXPANDED, TWO]
    for path, destinations_for_run in source_runs.items():
        path = Path(path) / 'run.json'; old = json.loads(path.read_text())
        old.setdefault('pre_consolidation_publisher_command', old.get('publisher_command'))
        old['publisher_command'] = manifest['publisher_command']
        old['canonical_results'] = [str(result_path(PROJECT / 'results', name)) for name in destinations_for_run]
        old['consolidation_verification'] = str(state / 'verification.json')
        save(path, old)
    published = json.loads((run / 'publication_verified.json').read_text())
    published.setdefault('pre_consolidation_results', {k:published[k] for k in ['results', 'original_comparison', 'candidate_results']})
    published.update(results=str(result_path(PROJECT / 'results', FOUR)), original_comparison=str(result_path(PROJECT / 'results', FINAL + '10_25_50')),
                     candidate_results=[str(result_path(PROJECT / 'results', name)) for name in list(reports)[:4]],
                     consolidated=True, consolidation_verified=str(state / 'verification.json'))
    save(run / 'publication_verified.json', published)
    print(json.dumps(dict(verified=True, reports=counts, archived_exports=len(sources), superseded_folders=len(destinations))))


if __name__ == '__main__':
    main()
