"""Evaluate the mixed projection on matched 0–10 step phase-change test rollouts."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from decoder_task_io import rows
from evaluate_decoder_rollouts import assignments, decode_batch, load, METHODS, rollout_states, test_frames
from observation_decoder import StateToken, seed
from state_probe_common import digest, save


def test_tasks(bundle, traces, families=('state', 'inverse')):
    tasks = defaultdict(list)
    for family in families:
        for row in rows(bundle / f'{family}_test.jsonl.gz'):
            trace = traces[row['trajectory_id']]
            t = row['timestep']
            start = t - len(row['inputs']) + 1
            assert start >= 0 and all(v['view'] == 'current' for v in row['inputs'])
            assert [v['row'] for v in row['inputs']] == [f['current'] for f in trace[start:t+1]]
            tasks[row['trajectory_id'], t].append(row)
    return tasks


def panel(traces, tasks, max_horizon=10):
    for row, keys in assignments(traces, tasks, max_horizon=max_horizon):
        controls = dict(zip(METHODS, keys, strict=True))
        if row['task'] == 'inverse':
            for method, (prompt, states) in zip(METHODS, keys, strict=True):
                controls[f'{method}_successor_only'] = (prompt, (states[-1],))
        yield row, controls


@torch.inference_mode()
def run(args):
    seed()
    bundle, decoder, wm = args.bundle, args.decoder, args.wm
    views = bundle / 'views'
    recipe, ds, vm = load(decoder/'run.json'), load(bundle/'manifest.json'), load(views/'manifest.json')
    dynamics = load(wm/'run.json')
    checkpoint = wm/'checkpoints/step_006000.pt'
    assert recipe['qa_tasks'] == ds['state_qa'] == ['agent_location', 'inventory_set', 'temperature']
    assert recipe['dataset_manifest_sha256'] == vm['dataset_manifest_sha256'] == digest(bundle/'manifest.json')
    assert recipe['state_manifest_sha256'] == digest(views/'manifest.json')
    for name in ('current.npy','forecast.npy'):
        assert vm['sha256'][name] == digest(views/name)
    assert ds['split_sha256'] == recipe['split_sha256'] == dynamics['split_sha256'] == digest(wm/'split.json')
    assert ds['dataset_sha256'] == dynamics['dataset_sha256']
    assert ds['rollout']['split'] == 'test' and ds['rollout']['checkpoint_sha256'] == digest(checkpoint)
    assert vm['encoder_weights_sha256'] == digest(Path(dynamics['backbone'])/'model.safetensors')
    state_only = recipe.get('families') == ['reconstruction', 'state']
    qa_cap = 192 if state_only else 32
    if state_only:
        fitted = torch.load(decoder/'adapter.pt', map_location='cpu', weights_only=False)
        counts = fitted['seen']
        assert fitted['step'] == recipe['steps'] == 3000
        assert set(counts) == {'reconstruction', *ds['state_qa']}
        assert counts['reconstruction'] == sum(counts[k] for k in ds['state_qa']) == 96000
        weights = torch.load(decoder/'projection.pt', map_location='cpu', weights_only=True)
        assert all(torch.equal(v, fitted['adapter'][k]) for k,v in weights.items())
    families = ('state',) if state_only else ('state','inverse')
    for name in ('frames.jsonl.gz', *(f'{family}_test.jsonl.gz' for family in families)):
        assert ds['sha256'][name] == digest(bundle/name)
    traces = test_frames(bundle)
    assert {tr[0]['game'] for tr in traces.values()} == set(load(wm/'split.json')['test_game_ids'])
    tasks = test_tasks(bundle, traces, families)
    z = rollout_states(traces, dynamics, torch.load(checkpoint, map_location='cpu', weights_only=False), views, max_horizon=args.max_horizon)
    # Cross-check the all-horizon implementation against the independently prepared three-step panel.
    horizon = ds['rollout']['horizon']
    prepared = np.load(views/'forecast.npy', mmap_mode='r').reshape(-1,horizon,768)
    starts = [f['current'] for trace in traces.values() for f in trace[:-horizon]]
    assert len(starts) == len(prepared)
    for step in range(1,horizon+1):
        np.testing.assert_allclose(torch.stack([z[s,step] for s in starts]).numpy(), prepared[:,step-1],
                                   atol=1e-4, rtol=1e-3)
    jobs = defaultdict(dict)
    # Group long room descriptions by the command reaching the represented state.
    # This controls padding only; the prompt and latent inputs are identical.
    frames = {f['current']: f for trace in traces.values() for f in trace}
    for row, controls in panel(traces, tasks, args.max_horizon):
        for key in controls.values():
            kind = row['task']
            if kind == 'reconstruction':
                start, h = key[1][-1]
                end = frames[start+h]
                prev = frames[start+h-1]['action'] if end['timestep'] else 'reset'
                kind += '_description' if prev.startswith(('reset','look','inventory')) else '_other'
            jobs[kind][key] = None
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out/'generations'
    cache.mkdir(exist_ok=True)
    provenance = dict(test_trajectories=len(traces), train_steps=recipe['steps'], batch_size=args.batch_size,
                      projection_sha256=digest(decoder/'projection.pt'), checkpoint_sha256=digest(checkpoint),
                      dataset_manifest_sha256=digest(bundle/'manifest.json'), views_sha256=digest(views/'manifest.json'),
                      qwen_snapshot=Path(recipe['qwen_path']).name, decoding='greedy',
                      qa_token_cap=qa_cap, reconstruction_token_cap=387, horizons=list(range(args.max_horizon+1)),
                      source_sha256=digest(Path(__file__)),
                      shared_evaluation_sha256=digest(Path(__file__).with_name('evaluate_decoder_rollouts.py')))
    if (cache/'run.json').exists() and load(cache/'run.json') != provenance:
        raise ValueError('Generation cache belongs to another run')
    save(cache/'run.json', provenance)
    tok = AutoTokenizer.from_pretrained(recipe['qwen_path'], local_files_only=True, padding_side='left')
    llm = AutoModelForCausalLM.from_pretrained(recipe['qwen_path'], dtype=torch.bfloat16,
                                               local_files_only=True).cuda().eval().requires_grad_(False)
    weights = torch.load(decoder/'projection.pt', map_location='cpu', weights_only=True)
    adapter = StateToken(weights['mean'],weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    marker, = tok.encode('<|vision_pad|>', add_special_tokens=False)
    predictions, prompt_ids = {}, {}
    print('Distinct generations', {k:len(v) for k,v in jobs.items()}, flush=True)
    for kind, group in jobs.items():
        pending = list(group)
        reconstruction = kind.startswith('reconstruction')
        cap = 387 if reconstruction else qa_cap
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start+args.batch_size]
            path = cache/f'{kind}_{start:06d}.json'
            signature = hashlib.sha256(json.dumps(batch).encode()).hexdigest()
            if path.exists():
                shard = load(path)
                if shard['inputs_sha256'] != signature:
                    raise ValueError(f'Inputs changed: {path}')
                predictions.update(zip(batch, shard['values'], strict=True))
            else:
                generated = dict(decode_batch(batch, z, tok, llm, adapter, marker, prompt_ids, cap, reconstruction))
                save(path, dict(inputs_sha256=signature, values=[generated[k] for k in batch]))
                predictions.update(generated)
            if start % (10*args.batch_size) == 0 or start+len(batch) == len(pending):
                print(kind, start+len(batch), '/', len(pending), flush=True)
    path = args.out/'predictions.jsonl.gz'
    tmp = path.with_suffix('.tmp')
    count = 0
    with gzip.open(tmp, 'wt', compresslevel=5) as stream:
        for row, controls in panel(traces, tasks, args.max_horizon):
            row['predictions'] = {m:dict(text=predictions[k][0], terminated=predictions[k][1]) for m,k in controls.items()}
            stream.write(json.dumps(row)+'\n')
            count += 1
    tmp.replace(path)
    save(args.out/'provenance.json', dict(**provenance, task_windows=count, unique_generations=len(predictions),
                                          predictions_sha256=digest(path)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--decoder', type=Path, required=True)
    p.add_argument('--wm', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-horizon', type=int, choices=range(3,11), default=10)
    run(p.parse_args())
