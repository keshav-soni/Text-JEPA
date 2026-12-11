"""Decode matched open-loop forecasts, encoded endpoints and unchanged starts on ALFWorld test."""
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

DATA = Path('inputs/data')
VIEWS = Path('inputs/views')
RESULTS = Path('.')
METHODS = ('encoded', 'rollout', 'persistence')
MAX_HORIZON = 10


def load(path):
    return json.loads(path.read_text())


def test_frames(data=DATA):
    traces = defaultdict(list)
    for frame in rows(data / 'frames.jsonl.gz'):
        if frame['split'] == 'test':
            trace = traces[frame['trajectory_id']]
            assert frame['timestep'] == len(trace)
            trace.append(frame)
    return traces


def rollout_states(traces, dynamics, checkpoint, views=VIEWS, max_horizon=MAX_HORIZON):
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
    table = np.load(views / 'current.npy', mmap_mode='r')
    z = {(f['current'], 0): torch.tensor(table[f['current']]) for f in frames}
    for h in range(1, max_horizon + 1):
        pairs = [(start['current'], end['action']) for trace in traces.values()
                 for start, end in zip(trace[:-h], trace[h-1:-1], strict=True)]
        previous = torch.stack([z[i,h-1] for i, _ in pairs]).cuda()
        actions = torch.stack([vectors[action] for _, action in pairs])
        forecast = model.predictor(previous, actions).cpu()
        assert torch.isfinite(forecast).all()
        z.update({(i,h): v for (i,_),v in zip(pairs, forecast, strict=True)})
    return z


def assignments(traces, tasks, max_horizon=MAX_HORIZON):
    for tid, trace in traces.items():
        for t, endpoint in enumerate(trace):
            items = [dict(task='reconstruction', prompt=INSTRUCTION, answers=[endpoint['obs']]),
                     *tasks[tid,t]]
            for h in range(min(t, max_horizon) + 1):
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


def decode_batch(batch, z, tok, llm, adapter, marker, prompt_ids, limit, reconstruction):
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
    generated = llm.generate(inputs_embeds=embeds, attention_mask=tokens.attention_mask, do_sample=False,
                             use_cache=True, max_new_tokens=limit, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id).tolist()
    for key, output in zip(batch,generated,strict=True):
        terminated = tok.eos_token_id in output
        if terminated:
            output = output[:output.index(tok.eos_token_id)]
        value = tok.decode(output,skip_special_tokens=not reconstruction, clean_up_tokenization_spaces=False)
        yield key, (value if reconstruction else value.strip(), terminated)


