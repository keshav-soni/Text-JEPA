"""Score zero- and three-shot ScienceWorld forecasts against the published SFT panel."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from decoder_task_io import rows
from generative_alfworld import BASE, ROOT, demonstrations, episodes
from run_generative_alfworld import weight_digest
from score_generative_scienceworld import load, load_forecast_answers, plot_horizons, reading
from score_scienceworld_phase_decoder import score, score_output
from state_probe_common import digest, save

PHASE = ROOT / 'results/scienceworld/generative_wm/phase_change'
VARIANTS = ('zero_shot', 'three_shot')
TASKS = {
    'reconstruction': ('Observation word F1', 'word_f1'),
    'agent_location': ('Agent room', 'exact'),
    'inventory_set': ('Carried items besides orange', 'exact'),
    'temperature': ('Temperature in °C', 'exact'),
    'inverse': ('Full preceding command', 'exact'),
}


def summarize(out, backend, demos):
    with (out / 'metrics.csv').open() as stream:
        panel = {(int(r['horizon']),r['task'],r['metric'],r['method']): r
                 for r in csv.DictReader(stream) if r['subset']=='all'}
    lines = ['# Zero- and three-shot ScienceWorld forecasts', '',
             'The unmodified Qwen3-4B predicts the next observation from the public interaction history and the supplied action. '
             'Three-shot includes three complete training episodes selected once with seed 42. '
             'Both variants feed their own observations back after the forecast start. The comparisons use the original '
             '94 held-out phase-change variations and all 41,230 forecast windows across horizons one through ten.', '',
             '## Three-step test results', '',
             'Observation word F1 compares the generated text directly with the recorded observation. '
             'The other tasks use exact match from the same frozen ModernBERT encoder, projection and Qwen QA decoder as the SFT evaluation.',
             '', '| Task | Windows | Zero-shot | Three-shot | Generative SFT | Latent WM |',
             '|---|---:|---:|---:|---:|---:|']
    for task, (name, metric) in TASKS.items():
        keys = [panel[3,task,metric,m] for m in (*VARIANTS,'generative','rollout')]
        assert len({r['count'] for r in keys}) == 1
        values = ' | '.join(f"{float(r['score']):.1%}" for r in keys)
        lines.append(f"| {name} | {int(keys[0]['count']):,} | {values} |")
    comparison = next(r for r in load(out/'prompted_pairs_h3.json')
                      if r['task']=='reconstruction' and r['method']=='three_shot' and r['baseline']=='zero_shot')
    exact = [float(panel[3,'reconstruction','exact',m]['score']) for m in (*VARIANTS,'generative')]
    at_ten = [float(panel[10,'reconstruction','word_f1',m]['score']) for m in (*VARIANTS,'generative')]
    lines += ['', f"Three demonstrations changed three-step observation word F1 by {comparison['difference_pp']:+.1f} "
              f"percentage points versus zero-shot (paired 95% interval {comparison['low95_pp']:+.1f} to "
              f"{comparison['high95_pp']:+.1f}). Full observations matched exactly on {exact[0]:.1%} of zero-shot, "
              f"{exact[1]:.1%} of three-shot, and {exact[2]:.1%} of SFT windows. At ten steps their word F1 scores "
              f"were {at_ten[0]:.1%}, {at_ten[1]:.1%}, and {at_ten[2]:.1%}, respectively.",
              '', '![Matched ScienceWorld scores through ten actions](test_rollouts.png)', '',
              '## Evaluation details', '',
              f'Greedy forecasting used {backend}, BF16 weights, disabled thinking, and the original cap of 387 output tokens. '
              'The shared readout uses the original 32-token QA cap and receives pairs of successive embeddings for inverse action. '
              'Horizon zero copies the observed text and reuses the measured encoded-current QA answers. The figure starts at horizon one.', '',
              f"The three training demonstrations were {', '.join(f'`{d}`' for d in demos)}. The reported uncertainty "
              'in the three-step paired comparisons resamples whole test variations with replacement 2,000 times.', '',
              '[All scores and diagnostic slices](metrics.csv) · [Paired three-step comparisons](prompted_pairs_h3.json) · '
              '[Joined predictions](predictions.jsonl.gz) · [Run provenance](provenance.json) · '
              '[SFT and latent reference](../README.md) · [Reproduction script](../../../../../scripts/run_prompted_scienceworld.sh)', '']
    if backend.startswith('vllm '):
        lines += ['## Reproduce', '', 'Use the project Python environment for the frozen QA readout. '
                  'From the repository root, use a separate environment for the pinned forecasting backend.', '',
                  '```bash', 'python -m venv --system-site-packages .cache/scienceworld-vllm',
                  f".cache/scienceworld-vllm/bin/python -m pip install vllm=={backend.split()[1]} transformers==4.57.6",
                  'export FORECAST_PYTHON=.cache/scienceworld-vllm/bin/python FORECAST_BACKEND=vllm FORECAST_BATCH_SIZE=128',
                  'export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4',
                  'scripts/run_prompted_scienceworld.sh', '```', '']
    (out / 'README.md').write_text('\n'.join(lines))


def compare(args):
    source = args.reference / 'predictions.jsonl.gz'
    prior = load(args.reference / 'provenance.json')
    assert digest(source) == prior['predictions_sha256']
    dataset_sha = digest(args.bundle / 'manifest.json')
    assert prior['dataset_manifest_sha256'] == dataset_sha
    traces = episodes(args.bundle)
    weights = {p.name: weight_digest(p) for p in sorted(BASE.glob('*.safetensors'))}
    assert weights
    forecasts, provenance = {}, {}
    backend = {}
    for variant in VARIANTS:
        folder = args.run / variant
        test, reader = folder/'test', folder/'reader_shared'
        fc, rc = load(test/'config.json'), load(reader/'config.json')
        assert fc['dataset'] == rc['dataset_manifest_sha256'] == dataset_sha
        assert fc['split'] == 'test' and set(fc['trajectory_ids']) == set(traces['test'])
        assert fc['horizon'] == 10 and fc['cap'] == 387 and not fc['lookup']
        assert weights == fc['weights'] and Path(fc['model']).resolve() == BASE.resolve()
        expected = demonstrations(traces['train'], 3 if variant=='three_shot' else 0, 42)
        assert fc['demo_ids'] == [ep.tid for ep in expected]
        assert rc['projection_sha256'] == prior['projection_sha256']
        assert rc['reference_sha256'] == digest(args.latent/'provenance.json')
        assert rc['forecasts_sha256'] == digest(test/'complete.json')
        assert rc['forecast_config_sha256'] == digest(test/'config.json')
        forecasts[variant] = load_forecast_answers(test, reader)
        assert len(forecasts[variant][0]) == prior['forecast_windows']
        backend[variant] = fc.get('backend', {'name':'transformers'})
        provenance[variant] = dict(forecast_config_sha256=digest(test/'config.json'), backend=backend[variant],
                                   forecast_files_sha256=digest(test/'complete.json'), demo_ids=fc['demo_ids'],
                                   demo_games=[e.game for e in expected], readout_config_sha256=digest(reader/'config.json'),
                                   readout_files_sha256=digest(reader/'complete.json'))
    assert backend['three_shot'] == backend['zero_shot']
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / 'predictions.jsonl.gz'
    tmp = raw.with_suffix('.tmp')
    pairs = defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    used_obs = set()
    n = 0
    with gzip.open(tmp, 'wt', compresslevel=5) as stream:
        for row in rows(source):
            h,task = row['horizon'], row['task']
            key = row['trajectory_id'],row['start'],row['end']
            assert key[2]-key[1] == h
            preds = row['predictions']
            for variant in VARIANTS:
                obs,qa = forecasts[variant]
                if h == 0:
                    preds[variant] = preds['generative']
                    if task=='inverse':
                        preds[variant+'_successor_only'] = preds['encoded_successor_only']
                elif task=='reconstruction':
                    preds[variant] = obs[key]
                    used_obs.add(key)
                else:
                    answer = qa.pop((*key,task))
                    preds[variant] = answer['prediction']
                    if task=='inverse':
                        preds[variant+'_successor_only'] = answer['successor_only']
                    if task=='temperature':
                        pred_obs = obs[key]
                        preds[variant+'_reading_from_observation'] = dict(text=reading(pred_obs['text']),
                                                                           terminated=pred_obs['terminated'])
            if h==3:
                y, = row['answers']
                metric = TASKS[task][1]
                values = {m:score_output(task,preds[m]['text'],y)[metric]
                          for m in (*VARIANTS,'rollout','generative')}
                for m,base in [('three_shot','zero_shot'),('zero_shot','generative'),('three_shot','generative'),
                               ('zero_shot','rollout'),('three_shot','rollout')]:
                    stat = pairs[task,m,base][row['game']]
                    stat[0] += values[m]-values[base]
                    stat[1] += 1
            stream.write(json.dumps(row)+'\n')
            n += 1
    assert n == prior['task_windows'] and all(not qa and obs.keys()==used_obs for obs,qa in forecasts.values())
    tmp.replace(raw)
    save(args.out/'provenance.json', dict(variants=provenance, base_weights=weights, projection_sha256=prior['projection_sha256'],
         dataset_manifest_sha256=dataset_sha, sft_reference_sha256=digest(source), predictions_sha256=digest(raw),
         task_windows=n, forecast_windows=len(used_obs), comparison_source_sha256=digest(__file__)))
    score(argparse.Namespace(bundle=args.bundle,eval=args.out,out=args.out))
    intervals = []
    for (task,method,base), by_game in sorted(pairs.items()):
        mat = np.stack([by_game[g] for g in sorted(by_game)])
        draws = np.random.default_rng(42).integers(len(mat),size=(2000,len(mat)))
        sums = mat[draws].sum(1)
        low,high = np.quantile(100*sums[:,0]/sums[:,1],[.025,.975])
        intervals.append(dict(task=task,metric=TASKS[task][1],method=method,baseline=base,variations=len(mat),
                              windows=int(mat[:,1].sum()),difference_pp=100*mat[:,0].sum()/mat[:,1].sum(),
                              low95_pp=float(low),high95_pp=float(high)))
    save(args.out/'prompted_pairs_h3.json',intervals)
    plot_horizons(args.out,prompted=True)
    summarize(args.out, ' '.join(backend['zero_shot'].values()), provenance['three_shot']['demo_games'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=PHASE)
    p.add_argument('--latent',type=Path,default=ROOT/'results/scienceworld/text-jepa/phase_change/decoder')
    p.add_argument('--bundle',type=Path,default=ROOT/'data/decoder_tasks/scienceworld_phase')
    p.add_argument('--run',type=Path,default=ROOT/'runs/scienceworld_phase/generative')
    p.add_argument('--out',type=Path,default=PHASE/'prompted')
    compare(p.parse_args())
