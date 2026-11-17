"""Rescore and publish the matched horizon-mean SIGReg50/75/100 probes."""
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

from PIL import Image

import consolidate_probe_results as comparison
from publish_horizon_state_probes import current_scores
from publish_next_state_probes import verify as verify_next
from state_probe_common import digest, save

PROJECT = Path('/projects/bgzj/Text-JEPA')
COLORS = {50:'#1f77b4',75:'#ff7f0e',100:'#2ca02c'}


def report_text(run, m, curves, current, nxt, archive):
    cs = {(r['candidate'],r['encoder_optimizer_step'],r['probe'],r['split']):r for r in current}
    ns = {(r['candidate'],r['encoder_optimizer_step'],r['probe'],r['method'],r['split']):r for r in nxt}
    table = []
    for curve in curves:
        config = m['curves'][curve]
        for step in sorted(map(int,config['points'])):
            h = cs[curve,step,'holding_anything','probe_eval']['accuracy']
            l = cs[curve,step,'current_receptacle_types','probe_eval_at_receptacle']
            nh = ns[curve,step,'holding_anything','predicted_next','probe_eval']['accuracy']
            nl = ns[curve,step,'current_receptacle_types','predicted_next','probe_eval']
            table.append(f"| {config['sigreg_weight']} | {step:,} | {step*64:,} | {h:.2%} | {l['exact_match_accuracy']:.2%} | {l['macro_f1']:.2%} | {nh:.2%} | {nl['exact_match_accuracy']:.2%} | {nl['macro_f1']:.2%} |")
    text = f'''# Horizon-mean SIGReg linear probes: {', '.join(str(m['curves'][c]['sigreg_weight']) for c in curves)}

Current-state and one-step predicted-next-state probes for completed expanded-corpus models at **0, 100, 300, 600, 1,000, 2,000 and 3,000 updates**. All models use batch 64, peak LR .001, 300-update warmup/cosine decay, seed 42 and 192,000 processed windows. SIGReg averages discrepancies over encoded horizons 0–3, with no batch multiplier and detached prediction targets. The corpus contains 5,567 official-training trajectories / 42,078 windows. Only weights 75 and 100 require new readouts: six checkpoint-specific pairs each. Weight 50's complete seven-checkpoint curve and the shared initial readouts/predictions are reused; no world-model training is performed.

![Current-state and next-state probes](convergence.png)

Rows show current-state scores; predicted-next (solid) and encoded-next (dashed) against matched t+1 labels; prediction gain over copying the current latent on all transitions; and gain on transitions where the relevant state variable changes. Columns show holding accuracy, location exact-set accuracy and location macro positive F1. Markers are measured checkpoints connected without smoothing. The axes show each model's effective corpus passes and optimizer updates; the CSV also retains processed windows. Scores are decoded by the same checkpoint's current-state readout and its unchanged fitting-only normalization, with no next-state refitting. Encoded-next is a matched reference, not a guaranteed upper bound.

**Unchanged evaluation protocol.** All three weights use the original dataset's exact labels and histories, rather than a mixture of original and expansion examples. The seed-42 80/20 game-disjoint split contains 2,842 fitting / 711 evaluation games from the original 3,553 official-training trajectories. Current-state readouts use 22,946 fitting / 5,755 evaluation states. Current location panels use the 5,044 at-receptacle evaluation states. One-step evaluation uses 20,104 fitting / 5,044 evaluation transitions, including real no-ops and terminal targets. Changed-only evaluation contains 1,679 holding changes and 2,337 complete-location-set changes. All 27 co-located receptacle types can be true independently; no-receptacle states have every output false. No new labeling, split changes, official validation/test games or evaluation-selected hyperparameters.

**Readout recipe.** RoBERTa, observation/action heads and predictor remain frozen in evaluation mode, including saved BatchNorm statistics. Fit two affine sigmoid readouts per checkpoint using fitting-only mean/std, independent threshold .5, unweighted per-output mean BCE summed over outputs plus `0.5 * .001 * sum(W**2)`, unpenalized bias and CPU float64 L-BFGS/strong Wolfe with the unchanged nominal 300-iteration stopping recipe. Apply that same readout to predicted_next, encoded_next and latent_persistence and score each against the identical t+1 labels. Optimizer history, line-search measurements, per-type scores and baseline scores remain in the [CSV](metrics.csv).

The evaluation games were seen during world-model training. These are held-out readout scores within the training corpus, rather than unseen-environment generalization or control success. This single-seed comparison measures linear decodability; changed-only subsets are scored without refitting. Current holding and next holding use different matched sets (5,755 versus 5,044), so compare next-state methods within their matched group. Weight 50 is reused from its own 3,000-update run; no 1,000-update reference curves or other SIGReg conventions enter this comparison.

| SIGReg weight | Updates | Windows | Current holding | Current location exact set | Current location macro F1 | Predicted next holding | Predicted next location exact set | Predicted next location macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    text += '\n'.join(table) + '\n\n'
    text += f'[Probe run, readouts and predictions]({run}) · [Frozen source and input manifest]({run}/run.json) · [Prediction/score verification]({archive}/verification.json). '
    text += 'Training losses remain in [the parent training report](../README.md); its CSV, figure and checkpoints are preserved.\n'
    return text


def publish(run):
    m = json.loads((run/'run.json').read_text())
    assert json.loads((run/'workflow_summary.json').read_text())['complete']
    assert m['comparison_weights'] == [50,75,100]
    assert len(m['points']) == 19 and len(m['new_points']) == 12
    for name,sha in m['source_sha256'].items():
        assert digest(Path(m['source_directory'])/name) == sha
    for name,sha in m['input_sha256'].items():
        assert digest(run/name) == sha
    mutable = {str(Path(t['parent'])/'README.md') for t in m['results_targets']}
    for path,sha in m['protected_artifact_sha256'].items():
        if path in mutable and '](probes/README.md)' in Path(path).read_text():
            continue
        assert digest(path) == sha, path
    current, rows = current_scores(run,m)
    nm = json.loads((run/'next_state/run.json').read_text())
    nxt, next_rows, baselines, verification = verify_next(run/'next_state',nm)
    rows += [dict(row,analysis='next_state_dynamics',target_alignment='next_state',configuration=row['candidate']) for row in next_rows]
    for filename in ['preflight_summary.json','summary.json']:
        f = json.loads((run/'features'/filename).read_text())
        rows.append(dict(candidate='shared',record_type='feature_extraction_'+filename.removesuffix('.json'),
            scope='12_new_horizon_mean_checkpoint_heads',shared_measurement=True,
            elapsed_seconds=f['extraction_seconds'],peak_allocated_gib=f['peak_allocated_gib'],gpu=f['gpu']))
    for key,config in m['curves'].items():
        comparison.COLORS[key] = COLORS[config['sigreg_weight']]
    exports = []
    for target in m['results_targets']:
        parent = Path(target['parent']);curves = target['curves'];folder = parent/'probes'
        archive = result_archive_path(parent)/'probes'
        identity = dict(run=str(run),created_utc=m['created_utc'],
            curves={key:m['curves'][key] for key in curves},split_sha256=m['input_sha256']['split.json'],
            checkpoints={key:point.get('checkpoint_sha256','shared_init') for key,point in m['points'].items()
                         if key in {p for c in curves for p in m['curves'][c]['points'].values()}})
        publication = archive/'publication.json'
        if publication.exists():
            assert json.loads(publication.read_text())['identity'] == identity
        else:
            assert not folder.exists(), 'Preserve existing probe identity'
            archive.mkdir(parents=True,exist_ok=True)
            save(publication,dict(identity=identity,state='preparing'))
        folder.mkdir(parents=True,exist_ok=True)
        for path in folder.iterdir():
            if path.is_file():
                backup = archive/'previous'/digest(path)/path.name
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists():shutil.copy2(path,backup)
        selected = [r for r in rows if r['candidate'] in curves or r['candidate'] not in m['curves']]
        with (folder/'metrics.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=sorted({key for row in selected for key in row}))
            writer.writeheader();writer.writerows(selected)
        comparison.plot(folder,curves,nm,current,nxt,baselines)
        (folder/'README.md').write_text(report_text(run,m,curves,current,nxt,archive))
        with Image.open(folder/'convergence.png') as img:img.verify()
        exported = list(csv.DictReader((folder/'metrics.csv').open()))
        assert len(exported) == len(selected)
        assert all(all(actual[key] == str(value) for key,value in expected.items()) for actual,expected in zip(exported,selected))
        record = dict(verification,current_state_scores_recomputed=True,
            comparison_weights=[m['curves'][key]['sigreg_weight'] for key in curves],
            newly_fitted_checkpoint_pairs=12,reused_checkpoint_pairs=7,
            csv_rows=len(selected),all_serialized_values_match_logs=True,png_decoded=True,
            parent_training_csv_and_figure_unchanged=True)
        save(archive/'verification.json',record)
        save(publication,dict(identity=identity,state='published',published_sha256={p.name:digest(p) for p in folder.iterdir()}))
        parent_readme = parent/'README.md'
        if '](probes/README.md)' not in parent_readme.read_text():
            backup = archive/'parent_previous'/digest(parent_readme)/parent_readme.name
            backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(parent_readme,backup)
            text = parent_readme.read_text().replace('Supervised state probes have not been run for this weight.',
                'Supervised state probes are now available separately below.').replace(
                'supervised probes for weights 75 and 100 have not been run.',
                'supervised probes for weights 75 and 100 are now reported separately below.').replace(
                'with no new supervised probes, held-out split or control-success measurement.',
                'with no held-out split or control-success measurement. Supervised probes are reported separately below.')
            text += '\n\n## Matched state probes\n\n[Current-state and one-step next-state probes](probes/README.md) · [Probe figure](probes/convergence.png) · [Probe metrics](probes/metrics.csv). Training measurements above retain their original scope.\n'
            parent_readme.write_text(text)
        parent_publication = archive.parent/'publication.json'
        parent_record = json.loads(parent_publication.read_text())
        for key in parent_record['published_sha256']:
            if key.endswith('/README.md'):parent_record['published_sha256'][key]=digest(parent_readme)
        parent_record['probe_comparison']=dict(run=str(run),results=str(folder),weights=record['comparison_weights'])
        save(parent_publication,parent_record)
        exports.append(dict(results=str(folder),csv_rows=len(selected),weights=record['comparison_weights']))
    for path,sha in m['protected_artifact_sha256'].items():
        if path not in mutable:assert digest(path)==sha,path
    save(run/'probe_scores.json',dict(current=current,next_state=nxt))
    m.update(completed=True,publication_verified=True)
    save(run/'run.json',m)
    save(run/'publication_verified.json',dict(verified=True,results=m['results_dir'],exports=exports,
        compared_weights=[50,75,100],physical_points=19,displayed_points=21,new_checkpoint_pairs=12,
        all_training_measurements_and_weight50_probe_artifacts_preserved=True))
    print(json.dumps(dict(verified=True,exports=exports)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    publish(parser.parse_args().run_dir.resolve())


if __name__=='__main__':
    main()
