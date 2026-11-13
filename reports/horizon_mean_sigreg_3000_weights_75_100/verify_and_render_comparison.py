"""Check the comparison against original logs and render readable axes from CSV."""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def equal(actual, expected):
    assert actual != '' and math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12), (actual, expected)


report = Path(__file__).resolve().parent
study = read(report / 'study.json')
root = Path(study['results_root'])
folder = root / 'alfworld/text-jepa' / study['comparison_experiment']
archive = root / 'archive/alfworld/text-jepa' / study['comparison_experiment']
publication = read(archive / 'publication.json')
assert all(digest(root / name) == sha for name, sha in publication['published_sha256'].items())
rows = list(csv.DictReader((folder / 'metrics.csv').open()))
assert len(rows) == 9093
assert Counter(row['record_type'] for row in rows) == dict(
    train_step=9000, probe_initial=3, probe_final=3, probe_checkpoint=87)
groups = {}
for row in rows:
    groups.setdefault(float(row['sigreg_weight']), []).append(row)
assert set(groups) == {50., 75., 100.}
summaries = {}
for run_name in study['run_directories']:
    run = Path(run_name)
    manifest = read(run / 'run.json')
    weight = manifest['sigreg_weight']
    selected = groups[weight]
    individual = root / 'alfworld/text-jepa' / manifest['experiment']
    assert selected == list(csv.DictReader((individual / 'metrics.csv').open()))
    independent = read(root / 'archive/alfworld/text-jepa' / manifest['experiment'] /
                       'independent_publication_verification.json')
    assert independent['verified'] and independent['all_csv_scores_match_source_logs']
    summary = read(run / 'summary.json')
    assert summary['complete'] and summary['processed_windows'] == 192000
    assert manifest['sigreg_scope'] == 'initial_and_future_horizon_mean' and not manifest['sigreg_batch_scaling']
    assert manifest['dataset_sha256'] == study['reference_dataset_sha256']
    checkpoint = read(run / 'checkpoint_verification.json')
    assert checkpoint['verified'] and checkpoint['completed_updates'] == 3000
    assert digest(run / 'checkpoints/latest.pt') == checkpoint['final_checkpoint_sha256']
    logs = lines(run / 'steps.jsonl')
    probes = {point['optimizer_step']: point['probe'] for point in lines(run / 'probes.jsonl')}
    baseline = read(run / 'baseline.json')
    assert len(logs) == 3000 and sorted(probes) == list(range(100, 3001, 100))
    for row in selected:
        step = int(row['optimizer_step'])
        equal(row['processed_windows'], step * 64)
        equal(row['weighted_sigreg_loss'], weight * float(row['raw_sigreg_loss']))
        equal(row['sigreg_discrepancy'], float(row['raw_sigreg_loss']))
        if row['record_type'] == 'train_step':
            source = logs[step - 1]
            assert source['step'] == step - 1
            for output, key in [('total_loss', 'total_loss'), ('prediction_loss', 'pred_loss'),
                                ('raw_sigreg_loss', 'sigreg_loss'), ('latent_avg_std', 'latent_avg_std'),
                                ('latent_mean_norm', 'latent_mean_norm')]:
                equal(row[output], source['train/' + key])
            for k in (1, 2, 3):
                equal(row[f'prediction_horizon_{k}'], source[f'train/loss_step_{k}'])
        else:
            source = baseline if step == 0 else probes[step]
            for output, key in [('prediction_loss', 'prediction_loss'), ('raw_sigreg_loss', 'sigreg_loss'),
                                ('latent_avg_std', 'latent_avg_std'), ('latent_mean_norm', 'latent_mean_norm'),
                                ('latent_effective_rank', 'effective_rank'),
                                ('prediction_over_identity', 'prediction_over_identity')]:
                equal(row[output], source[key])
    summaries[str(int(weight))] = summary['final']['probe']

# Keep the original render in the archive; metrics and experiment identity do not change.
png = folder / 'convergence.png'
previous = archive / 'previous' / digest(png) / png.name
previous.parent.mkdir(parents=True, exist_ok=True)
if not previous.exists():
    shutil.copy2(png, previous)
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
specs = [('total_loss', 'Total objective', False),
         ('prediction_loss', 'Training prediction MSE sum', False),
         ('sigreg_discrepancy', 'SIGReg discrepancy (no batch multiplier or weight)', False),
         ('latent_avg_std', 'Training latent std (mean over horizons 0–3)', False),
         ('prediction_over_identity', 'Training-pool prediction / identity', True),
         ('latent_effective_rank', 'Training-pool effective rank (initial state)', True)]
for weight, selected in sorted(groups.items()):
    for ax, (field, title, probe) in zip(axes.flat, specs):
        points = sorted((row for row in selected if
            (row['record_type'].startswith('probe') if probe else row['record_type'] == 'train_step')),
            key=lambda row: int(row['optimizer_step']))
        assert len(points) == (31 if probe else 3000)
        x = [float(row['processed_windows']) for row in points]
        y = [float(row[field]) for row in points]
        curve, = ax.plot(x, y, marker='o' if probe else None, markersize=3,
                         label=f'SIGReg {weight:g}')
        np.testing.assert_array_equal(curve.get_xdata(), x)
        np.testing.assert_array_equal(curve.get_ydata(), y)
        ax.set(title=title, xlabel='Training windows processed', ylabel=field.replace('_', ' '))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value / 1000:g}k'))
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
axes[0, 0].set_ylabel('Prediction + weighted SIGReg')
axes[0, 1].set_ylabel('Prediction MSE sum')
axes[0, 2].set_ylabel('Unweighted discrepancy')
axes[1, 0].set_ylabel('Mean per-dimension std')
axes[1, 1].set_yscale('log')
axes[1, 1].set_ylabel('MSE ratio (log scale)')
axes[1, 1].axhline(1, color='gray', linestyle='--', linewidth=1)
axes[1, 2].set_ylabel('Effective rank')
axes[1, 2].set_ylim(0, 64)
fig.suptitle('Expanded ALFWorld training corpus · SIGReg mean over encoded horizons 0–3\n'
             'Batch 64 · peak LR 1e-3 · seed 42 · each run: 3,000 updates / 192,000 windows')
fig.text(.5, .008, 'Unsmoothed batches; markers: the same 64 training windows in eval mode. '
         'Different weights define different total objectives.', ha='center', fontsize=10)
fig.tight_layout(rect=(0, .035, 1, .95))
fig.savefig(png, dpi=180, bbox_inches='tight')
plt.close(fig)
with Image.open(png) as image:
    image.verify()
publication.update(presentation_renderer=str(Path(__file__).resolve()),
                   presentation_renderer_sha256=digest(Path(__file__)),
                   convergence_render_source='verified metrics.csv')
publication['published_sha256'] = {str(path.relative_to(root)): digest(path)
                                   for path in folder.iterdir() if path.is_file()}
(archive / 'publication.json').write_text(json.dumps(publication, indent=2) + '\n')
verification = dict(verified=True, verified_utc=datetime.now(timezone.utc).isoformat(),
    csv_rows=len(rows), weights=[50, 75, 100], all_csv_scores_match_source_logs=True,
    exact_per_run_csv_agreement=True, all_plotted_series_match_verified_csv=True,
    training_points_per_curve=3000, diagnostic_points_per_curve=31,
    rendered_png_decoded=True, rendered_convergence_visually_inspected=False,
    original_render_preserved=str(previous), final_training_pool_diagnostics=summaries)
(archive / 'independent_publication_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps(verification))
