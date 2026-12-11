"""Cache frozen one-step forecasts for the train and dev observation targets."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from decoder_task_io import rows
from evaluate_decoder_rollouts import DATA, DYNAMICS, VIEWS, load, rollout_states
from state_probe_common import digest, save


@torch.inference_mode()
def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    dataset = load(DATA / 'manifest.json')
    views = load(VIEWS / 'manifest.json')
    dynamics = load(DYNAMICS / 'run.json')
    candidate = dynamics['candidates']['step_006000']
    assert views['dataset_manifest_sha256'] == digest(DATA / 'manifest.json')
    assert dynamics['split_sha256'] == dataset['split_sha256']
    assert digest(DATA / 'frames.jsonl.gz') == dataset['sha256']['frames.jsonl.gz']
    assert digest(VIEWS / 'current.npy') == views['sha256']['current.npy']
    assert digest(candidate['checkpoint']) == candidate['checkpoint_sha256']
    backbone = Path(dynamics['backbone'])
    assert digest(backbone / 'model.safetensors') == views['encoder_weights_sha256']
    assert digest(backbone / 'tokenizer.json') == views['tokenizer_sha256']
    traces = defaultdict(list)
    for frame in rows(DATA / 'frames.jsonl.gz'):
        if frame['split'] in ('train', 'dev'):
            trace = traces[frame['trajectory_id']]
            assert frame['timestep'] == len(trace)
            trace.append(frame)
    checkpoint = torch.load(candidate['checkpoint'], map_location='cpu', weights_only=False)
    states = rollout_states(traces, dynamics, checkpoint, max_horizon=1)
    shape = np.load(VIEWS / 'current.npy', mmap_mode='r').shape
    forecasts = np.full(shape, np.nan, dtype=np.float32)
    counts = Counter()
    for trace in traces.values():
        for before, after in zip(trace[:-1], trace[1:], strict=True):
            assert before['split'] == after['split'] and before['action'] is not None
            forecasts[after['current']] = states[before['current'], 1].numpy()
            counts[after['split']] += 1
    assert counts == {'train': 47761, 'dev': 5451}
    assert np.isfinite(forecasts).all(axis=1).sum() == sum(counts.values())
    path = out / 'one_step.npy'
    np.save(path, forecasts)
    save(out / 'manifest.json', dict(counts=counts, dataset_manifest_sha256=digest(DATA / 'manifest.json'),
         state_manifest_sha256=digest(VIEWS / 'manifest.json'), one_step_sha256=digest(path),
         dynamics_checkpoint_sha256=candidate['checkpoint_sha256'], source=digest(__file__),
         rollout_source=digest(Path(__file__).with_name('evaluate_decoder_rollouts.py'))))
    print(f'Prepared one-step observation inputs for {dict(counts)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    prepare(parser.parse_args().out)
