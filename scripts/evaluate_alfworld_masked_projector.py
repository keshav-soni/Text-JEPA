"""Re-decode all Figure 2 tasks with a projector trained on command-masked inverse pairs."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from decoder_task_io import rows
from evaluate_decoder_rollouts import (DATA, DYNAMICS, METHODS, RESULTS, VIEWS, assignments,
                                      decode_batch, load, rollout_states, test_frames)
from models.predictor import PredictorMLP
from observation_decoder import StateToken, seed
from score_decoder_rollouts import scores
from state_probe_common import digest, save


def inverse_views(traces, z, examples, masked, predictor):
    """Use observed masked endpoints or rollouts with only their last action vector zeroed."""
    for trace in traces.values():
        for frame in trace[1:]:
            idx = frame['current']
            vector = torch.tensor(masked[idx])
            assert torch.isfinite(vector).all()
            z[idx, 'masked'] = vector
    prefixes = {}
    for row, keys in examples:
        if row['task'] != 'inverse':
            continue
        trace = traces[row['trajectory_id']]
        start = trace[row['start']]['current']
        end = trace[row['end']]['current']
        h = row['horizon']
        prompt, (prev, current) = keys[0]
        assert current == (end, 0)
        keys[0] = (prompt, (prev, (end, 'masked')))
        if h == 0:
            keys[1] = keys[2] = keys[0]
            continue
        before = (start, h - 1)
        assert keys[1][1][0] == before
        after = (start, h, 'zero_action')
        prefixes[after] = before
        keys[1] = (prompt, (before, after))
        assert keys[2][1] == ((start, 0), (start, 0))
    pred_input = torch.stack([z[key] for key in prefixes.values()]).cuda()
    final_states = predictor(pred_input, pred_input.new_zeros((len(prefixes), predictor.action_dim))).cpu()
    z.update(zip(prefixes, final_states, strict=True))


def write_gzip(path, records):
    temp = path.with_suffix('.tmp')
    with gzip.open(temp, 'wt') as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(',', ':')) + '\n')
    temp.replace(path)


@torch.inference_mode()
def evaluate(args):
    seed()
    run = args.run
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    recipe = load(run/'run.json')
    masked_meta = load(args.masked_views/'manifest.json')
    ref = load(RESULTS/'heldout_rollouts/provenance.json')
    assert recipe['dataset_manifest_sha256'] == ref['dataset_sha256'] == digest(DATA/'manifest.json')
    assert recipe['state_manifest_sha256'] == ref['state_manifest_sha256'] == digest(VIEWS/'manifest.json')
    assert recipe['masked_inverse_views_sha256'] == digest(args.masked_views/'manifest.json')
    assert masked_meta['masked_successor_sha256'] == digest(args.masked_views/'masked_successor.npy')
    assert digest(VIEWS/'current.npy') == load(VIEWS/'manifest.json')['sha256']['current.npy']
    for name in ('frames.jsonl.gz','inverse_test.jsonl.gz','state_test.jsonl.gz'):
        assert digest(DATA/name) == load(DATA/'manifest.json')['sha256'][name]
    assert Path(recipe['qwen_path']).name == ref['qwen_snapshot']
    dynamics = load(DYNAMICS/'run.json')
    candidate = dynamics['candidates']['step_006000']
    assert digest(candidate['checkpoint']) == ref['dynamics_checkpoint_sha256']
    cp = torch.load(candidate['checkpoint'], map_location='cpu', weights_only=False)
    cp_train = torch.load(run/'adapter.pt', map_location='cpu', weights_only=False)
    weights = torch.load(run/'projection.pt', map_location='cpu', weights_only=True)
    assert cp_train['step'] == recipe['steps'] == 3000
    assert all(torch.equal(cp_train['adapter'][k], v) for k,v in weights.items())

    traces = test_frames()
    tasks = defaultdict(list)
    for family in ('state','inverse'):
        for row in rows(DATA/f'{family}_test.jsonl.gz'):
            tasks[row['trajectory_id'],row['timestep']].append(row)
    examples = list(assignments(traces, tasks))
    assert len(examples) == ref['task_windows']
    z = rollout_states(traces, dynamics, cp)
    pred = PredictorMLP(**{key:dynamics['model'][key] for key in ('latent_dim','action_dim','hidden_dim')}).cuda().eval()
    pred.load_state_dict(cp['modules']['predictor'])
    masked = np.load(args.masked_views/'masked_successor.npy', mmap_mode='r')
    inverse_views(traces, z, examples, masked, pred)
    tokenizer = AutoTokenizer.from_pretrained(recipe['qwen_path'], local_files_only=True, padding_side='left')
    llm = AutoModelForCausalLM.from_pretrained(recipe['qwen_path'], dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    adapter = StateToken(weights['mean'], weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    marker, = tokenizer.encode('<|vision_pad|>', add_special_tokens=False)
    groups = defaultdict(dict)
    for row, keys in examples:
        groups[row['task']].update(dict.fromkeys(keys))
    # Per-task generation caches are local to this exact checkpoint and evaluation recipe.
    cache = run/'heldout_generation_cache'
    cache.mkdir(exist_ok=True)
    config = dict(projection_sha256=digest(run/'projection.pt'), source_sha256=digest(__file__),
                  batch_size=args.batch_size, masked_inverse_views_sha256=recipe['masked_inverse_views_sha256'],
                  dynamics_checkpoint_sha256=candidate['checkpoint_sha256'])
    if (cache/'config.json').exists():
        assert config == load(cache/'config.json')
    else:
        save(cache/'config.json', config)
    predicted = {}
    prompt_ids = {}
    for task in sorted(groups, key=lambda name:(name=='reconstruction',name)):
        jobs = list(groups[task])
        path = cache/f'{task}.jsonl.gz'
        if path.exists():
            for job, row in zip(jobs,rows(path),strict=True):
                assert json.dumps(job) == json.dumps(row[0])
                predicted[job] = row[1]
            continue
        is_observation = task=='reconstruction'
        cap = ref['reconstruction_token_cap'] if is_observation else ref['qa_token_cap']
        print(f'{task}: decoding {len(jobs)} unique inputs',flush=True)
        for i in range(0,len(jobs),args.batch_size):
            batch = jobs[i:i+args.batch_size]
            predicted.update(decode_batch(batch,z,tokenizer,llm,adapter,marker,prompt_ids,cap,is_observation))
            if i % (args.batch_size*10)==0 or i+len(batch)==len(jobs):
                print(f'{task}: {i+len(batch)}/{len(jobs)}',flush=True)
        write_gzip(path, ((job,predicted[job]) for job in jobs))
    for row, keys in examples:
        row['predictions'] = {method:dict(text=predicted[job][0],terminated=predicted[job][1])
                              for method,job in zip(METHODS,keys,strict=True)}
    predictions_path = out/'predictions.jsonl.gz'
    write_gzip(predictions_path, (row for row,_ in examples))
    save(out/'provenance.json',dict(**config,split='test',games=len(traces),horizons=ref['horizons'],
         task_windows=len(examples),unique_generations=len(predicted),dataset_sha256=ref['dataset_sha256'],
         predictions_sha256=digest(predictions_path),qwen_snapshot=ref['qwen_snapshot'],
         qa_token_cap=ref['qa_token_cap'],reconstruction_token_cap=ref['reconstruction_token_cap']))
    scores(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--masked-views',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=96)
    evaluate(p.parse_args())
