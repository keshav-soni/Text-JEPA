"""Decode matched open-loop forecasts, encoded endpoints and unchanged starts on held-out ALFWorld trajectories."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from decoder_task_io import rows
from infer_decoder_tasks import task_prompt
from observation_decoder import INSTRUCTION, StateToken, seed
from models.text_jepa import TextJEPA
from prepare_decoder_tasks import ROOT
from state_probe_common import digest, save

DATA = ROOT / 'data/decoder_tasks/alfworld'
VIEWS = ROOT / 'runs/decoder_tasks/views'
DECODER = ROOT / 'runs/modernbert_mixed_decoder_3k'
DYNAMICS = ROOT / 'runs/rollout_probes_modernbert_fixed_mean_b64_6k'
RESULTS = ROOT / 'results/alfworld/text-jepa/decoder_tasks'
METHODS = ('encoded', 'rollout', 'persistence')
MAX_HORIZON = 10


def load(path):
    return json.loads(path.read_text())


def split_frames(split):
    traces = defaultdict(list)
    for frame in rows(DATA / 'frames.jsonl.gz'):
        if frame['split'] == split:
            trace = traces[frame['trajectory_id']]
            assert frame['timestep'] == len(trace)
            trace.append(frame)
    return traces


def rollout_states(traces, dynamics, checkpoint):
    """Index each vector by (start frame row, number of actions applied)."""
    model = TextJEPA(model_name=dynamics['backbone'], **dynamics['model']).cuda().eval()
    for name, module in [('action', model.encoders.action_head), ('predictor', model.predictor)]:
        module.load_state_dict(checkpoint['modules'][name])
    tokenizer = AutoTokenizer.from_pretrained(dynamics['backbone'], local_files_only=True)
    frames = [f for trace in traces.values() for f in trace]
    commands = sorted({f['action'] for f in frames if f['action'] is not None})
    vectors = {}
    for i in range(0, len(commands), 128):
        batch = commands[i:i+128]
        tokens = tokenizer(batch, padding=True, truncation=True, max_length=32, return_tensors='pt').to('cuda')
        vectors.update(zip(batch, model.encoders.encode_action(tokens.input_ids, tokens.attention_mask), strict=True))
    table = np.load(VIEWS / 'current.npy', mmap_mode='r')
    z = {(f['current'], 0): torch.tensor(table[f['current']]) for f in frames}
    for h in range(1, MAX_HORIZON + 1):
        pairs = [(start['current'], end['action']) for trace in traces.values()
                 for start, end in zip(trace[:-h], trace[h-1:-1], strict=True)]
        previous = torch.stack([z[i,h-1] for i, _ in pairs]).cuda()
        actions = torch.stack([vectors[action] for _, action in pairs])
        forecast = model.predictor(previous, actions).cpu()
        assert torch.isfinite(forecast).all()
        z.update({(i,h): v for (i,_),v in zip(pairs, forecast, strict=True)})
    return z


def assignments(traces, tasks):
    for tid, trace in traces.items():
        for t, endpoint in enumerate(trace):
            items = [dict(task='reconstruction', prompt=INSTRUCTION, answers=[endpoint['obs']]),
                     *tasks[tid,t]]
            for h in range(min(t, MAX_HORIZON) + 1):
                s = t-h
                start = trace[s]['current']
                direct = (endpoint['current'],0)
                for item in items:
                    states = [(direct,), ((start,h),), ((start,0),)]
                    if item['task'] == 'inverse':
                        previous = (trace[t-1]['current'],0)
                        assert item['answers'] == [trace[t-1]['action']]
                        states = [(previous,direct), ((start,h-1),(start,h)), ((start,0),(start,0))] if h else [(previous,direct)]*3
                    keys = [(item['prompt'], inputs) for inputs in states]
                    yield (dict(trajectory_id=tid, game=endpoint['game'], start=s, end=t, horizon=h,
                                task=item['task'], prompt=item['prompt'], answers=item['answers']), keys)


@torch.inference_mode()
def evaluate(args):
    seed()
    recipe = load(DECODER/'run.json')
    vm = load(VIEWS/'manifest.json')
    dm = load(DATA/'manifest.json')
    prior = load(RESULTS/'test_predictions.meta.json')
    dyn = load(DYNAMICS/'run.json')
    candidate = dyn['candidates']['step_006000']
    assert digest(candidate['checkpoint']) == candidate['checkpoint_sha256']
    assert digest(DECODER/'projection.pt') == prior['projection_sha256']
    assert digest(DATA/'manifest.json') == recipe['dataset_manifest_sha256'] == prior['dataset_manifest_sha256'] == vm['dataset_manifest_sha256']
    assert digest(VIEWS/'manifest.json') == recipe['state_manifest_sha256'] == prior['state_manifest_sha256']
    assert digest(VIEWS/'current.npy') == vm['sha256']['current.npy']
    assert dyn['dataset_sha256'] == dm['dataset_sha256'] and dyn['split_sha256'] == dm['split_sha256']
    assert digest(Path(dyn['backbone'])/'model.safetensors') == vm['encoder_weights_sha256'] == recipe['encoder_weights_sha256']
    assert digest(Path(dyn['backbone'])/'tokenizer.json') == vm['tokenizer_sha256']
    assert Path(recipe['qwen_path']).name == prior['qwen_snapshot']
    split = args.split
    for name in ['frames.jsonl.gz', f'state_{split}.jsonl.gz', f'inverse_{split}.jsonl.gz']:
        assert digest(DATA/name) == dm['sha256'][name]
    traces = split_frames(split)
    games = {trace[0]['game'] for trace in traces.values()}
    assert len(traces) == dm['counts'][split]['trajectories'] and len(games) == dm['games'][split]
    assert sum(map(len, traces.values())) == dm['counts'][split]['frames']
    prior_gen = {}
    if split == 'test':
        prior_path = RESULTS/'test_predictions.jsonl'
        assert digest(prior_path) == prior['predictions_sha256']
        prior_gen = {row['id']: row for row in map(json.loads, prior_path.read_text().splitlines())}

    z = rollout_states(traces, dyn, torch.load(candidate['checkpoint'], map_location='cpu', weights_only=False))
    tasks = defaultdict(list)
    predictions = {}
    for family in ('state', 'inverse'):
        for r in rows(DATA/f'{family}_{split}.jsonl.gz'):
            trace, t = traces[r['trajectory_id']], r['timestep']
            inputs = r['inputs']
            assert all(v['view']=='current' for v in inputs)
            assert [v['row'] for v in inputs] == [f['current'] for f in trace[t+1-len(inputs):t+1]]
            if split == 'test':
                key = (r['prompt'], tuple((v['row'],0) for v in inputs))
                pred = prior_gen[r['id']]
                predictions[key] = (pred['prediction'], pred['terminated'])
            tasks[r['trajectory_id'],t].append(r)
    if split == 'test':
        assert len(prior_gen) == len(predictions) == prior['rows']
    examples = list(assignments(traces,tasks))
    # Preserve input order; contiguous groups of short responses reduce decode padding.
    jobs = {}
    for row, keys in examples:
        for key in keys:
            if key not in predictions:
                jobs.setdefault(key, row['task'])
    tok = AutoTokenizer.from_pretrained(recipe['qwen_path'], local_files_only=True, padding_side='left')
    llm = AutoModelForCausalLM.from_pretrained(recipe['qwen_path'], dtype=torch.bfloat16,
                                              local_files_only=True).cuda().eval()
    weights = torch.load(DECODER/'projection.pt', map_location='cpu', weights_only=True)
    adapter = StateToken(weights['mean'],weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    marker, = tok.encode('<|vision_pad|>',add_special_tokens=False)
    prompt_ids = {}
    print(f'{len(traces)} trajectories, {len(examples)} task/window pairs, {len(jobs)} new generations', flush=True)
    for kind in sorted(set(jobs.values())):
        pending = [key for key, task in jobs.items() if task==kind]
        for i in range(0,len(pending),args.batch_size):
            batch = pending[i:i+args.batch_size]
            ids = []
            vectors = []
            for question, states in batch:
                pk = (question,len(states))
                if pk not in prompt_ids:
                    prompt_ids[pk] = tok.apply_chat_template([dict(role='user',content=task_prompt(*pk))],
                                        tokenize=True,add_generation_prompt=True,enable_thinking=False, return_dict=False)
                ids.append(prompt_ids[pk])
                vectors.extend(z[state] for state in states)
            tokens = tok.pad({'input_ids':ids}, padding=True, return_tensors='pt').to('cuda')
            embeds = llm.get_input_embeddings()(tokens.input_ids).clone()
            embeds[tokens.input_ids==marker] = adapter(torch.stack(vectors).cuda())[:,0].to(embeds.dtype)
            reconstruction = kind=='reconstruction'
            limit = 387 if reconstruction else prior['max_new_tokens']
            generated = llm.generate(inputs_embeds=embeds, attention_mask=tokens.attention_mask, do_sample=False,
                                     use_cache=True, max_new_tokens=limit, pad_token_id=tok.pad_token_id,
                                     eos_token_id=tok.eos_token_id).tolist()
            for key, output in zip(batch,generated,strict=True):
                terminated = tok.eos_token_id in output
                if terminated:
                    output = output[:output.index(tok.eos_token_id)]
                value = tok.decode(output,skip_special_tokens=not reconstruction, clean_up_tokenization_spaces=False)
                predictions[key] = (value if reconstruction else value.strip(), terminated)
            if i % (10*args.batch_size)==0 or i+len(batch)==len(pending):
                print(f'{kind} {i+len(batch)}/{len(pending)}',flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/'predictions.jsonl.gz'
    temp = args.out/'predictions.partial.gz'
    with gzip.open(temp,'wt',compresslevel=6) as stream:
        for row,keys in examples:
            row['predictions'] = {method: dict(text=predictions[k][0],terminated=predictions[k][1])
                                  for method,k in zip(METHODS,keys,strict=True)}
            stream.write(json.dumps(row)+'\n')
    temp.replace(path)
    save(args.out/'provenance.json',dict(split=split,games=len(games),trajectories=len(traces),horizons=list(range(MAX_HORIZON+1)),
        task_windows=len(examples),new_generations=len(jobs),direct_qa_generations=len(prior_gen),batch_size=args.batch_size,
        projection_sha256=prior['projection_sha256'],dynamics_checkpoint_sha256=candidate['checkpoint_sha256'],
        dataset_sha256=recipe['dataset_manifest_sha256'],state_manifest_sha256=recipe['state_manifest_sha256'],
        direct_predictions_sha256=prior['predictions_sha256'] if prior_gen else None,qwen_snapshot=prior['qwen_snapshot'],
        decoding='greedy',reconstruction_token_cap=387,qa_token_cap=prior['max_new_tokens'],
        source_sha256=digest(__file__), predictions_sha256=digest(path)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev','test'), default='test')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--batch-size', type=int, default=96)
    args = parser.parse_args()
    if args.out is None:
        args.out = RESULTS/('validation_rollouts' if args.split == 'dev' else 'heldout_rollouts')
    evaluate(args)
