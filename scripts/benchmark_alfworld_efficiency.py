"""Time matched, batch-one ALFWorld observation forecasts on an idle CUDA GPU.

From Text-JEPA: source env-train.sh && PYTHONPATH=.:scripts python scripts/benchmark_alfworld_efficiency.py
"""
import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from encode_decoder_task_states import current_history
from evaluate_decoder_rollouts import decode_batch
from generative_alfworld import Chat, ROOT, episodes
from models.text_jepa import TextJEPA
from observation_decoder import INSTRUCTION, StateToken

BUNDLE = ROOT / 'results/alfworld/text-jepa/decoder_tasks/observation_state'
SFT = ROOT / 'runs/alfworld_observation_state_sft/model/final'
CAP = 387


def other_processes():
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return [pid for pid in output.split() if int(pid) != os.getpid()]


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def latent_forecast(ep, start, wm, bert_tok, adapter, reader, tok, marker):
    begin = timestamp()
    previous = [dict(obs=ep.observations[t], action=ep.actions[t]) for t in range(start)]
    history = current_history(ep.goal, previous, ep.observations[start], bert_tok, 8190)
    tokens = bert_tok(history, truncation=True, max_length=8192, return_tensors='pt').to('cuda')
    state = wm.encoders.encode_observation(tokens.input_ids, tokens.attention_mask)
    endpoints = []
    for command in ep.actions[start:start+7]:
        tokens = bert_tok(command, truncation=True, max_length=32, return_tensors='pt').to('cuda')
        action = wm.encoders.encode_action(tokens.input_ids, tokens.attention_mask)
        state = wm.predictor(state, action)
        endpoints.append((state, timestamp() - begin))
    results = []
    prompts = {}
    for state, cumulative in endpoints:
        begin = timestamp()
        key = (INSTRUCTION, (0,))
        (_, (observation, ended)), = decode_batch([key], {0: state[0]}, tok, reader,
                                                   adapter, marker, prompts, CAP, True)
        decode_seconds = timestamp() - begin
        results.append(dict(latent_s=cumulative, readout_s=decode_seconds,
                            endpoint_s=cumulative+decode_seconds, bert_eos=ended,
                            bert_text=observation))
    return results


def sft_forecast(ep, start, model, tok):
    begin = timestamp()
    chat = Chat(tok)
    ids = chat.prefix(ep, start)
    cache = None
    stops = model.generation_config.eos_token_id
    results = []
    for h in range(1, 8):
        if h > 1:
            ids.extend(chat.user('Action: '+ep.actions[start+h-1], False))
        prompt = torch.tensor([ids], device='cuda')
        output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                do_sample=False, use_cache=True, past_key_values=cache,
                                return_dict_in_generate=True, max_new_tokens=CAP,
                                pad_token_id=tok.pad_token_id)
        new = output.sequences[0, len(ids):].tolist()
        ended = new[-1] in stops
        observation = tok.decode(new[:-1] if ended else new, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
        elapsed = timestamp() - begin
        results.append(dict(sft_s=elapsed, sft_text=observation, sft_eos=ended,
                            sft_generated_tokens=len(new)))
        if h < 7:
            # Match the evaluator's decode / re-tokenize policy. Reuse only the KV
            # prefix shared by the generation and the next serialized dialog turn.
            answer = chat.answer(observation) + chat.newline
            common = next((i for i, (a, b) in enumerate(zip(new, answer)) if a != b),
                          min(len(new), len(answer)))
            cache = output.past_key_values
            cache.crop(min(cache.get_seq_length(), len(ids) + common))
            ids.extend(answer)
    return results


@torch.inference_mode()
def main(args):
    while other_processes():
        time.sleep(30)
    inputs = BUNDLE / 'inputs'
    manifest = json.loads((inputs/'manifest.json').read_text())
    wm = TextJEPA(model_name=str(inputs/'bert'), **manifest['dynamics_model']).cuda().eval()
    weights = torch.load(inputs/'dynamics.pt', map_location='cpu', weights_only=False)['modules']
    wm.encoders.action_head.load_state_dict(weights['action'])
    wm.predictor.load_state_dict(weights['predictor'])
    weights = torch.load(BUNDLE/'training/projection.pt', map_location='cpu', weights_only=True)
    adapter = StateToken(weights['mean'], weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    bert_tok = AutoTokenizer.from_pretrained(inputs/'bert')
    tok = AutoTokenizer.from_pretrained(inputs/'qwen', padding_side='left')
    marker, = tok.encode('<|vision_pad|>', add_special_tokens=False)
    reader, sft = [AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16,
                   attn_implementation='sdpa', local_files_only=True).cuda().eval()
                   for p in (inputs/'qwen', SFT)]
    counts = dict(bert_wm=parameters(wm), projector=parameters(adapter),
                  frozen_reader=parameters(reader), sft=parameters(sft))
    traces = episodes()['test']
    eligible = sorted(k for k, ep in traces.items() if len(ep.actions) >= 7)
    assert len({traces[k].game for k in eligible}) == len(eligible)
    rng = random.Random(args.seed)
    sample = rng.sample(eligible, args.windows+1)
    output = dict(parameters=counts, eligible_games=len(eligible), seed=args.seed,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  transformers=transformers.__version__, rows=[])
    functions = dict(bert=lambda ep, start: latent_forecast(ep, start, wm, bert_tok,
                     adapter, reader, tok, marker), sft=lambda ep, start: sft_forecast(ep, start, sft, tok))
    for i, tid in enumerate(sample):
        ep = traces[tid]
        start = rng.randrange(len(ep.actions)-6)
        while True:
            while other_processes():
                time.sleep(30)
            order = ('sft','bert') if i % 2 else ('bert','sft')
            forecasts = {}
            for name in order:
                forecasts[name] = functions[name](ep, start)
                if other_processes():
                    break
            else:
                break
        if i:  # The first game's full rollouts warm both models.
            for h, (bert, gen) in enumerate(zip(forecasts['bert'], forecasts['sft'], strict=True), 1):
                output['rows'].append(dict(trajectory_id=tid, start=start, horizon=h, **bert, **gen))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix('.tmp')
            tmp.write_text(json.dumps(output, indent=2)+'\n')
            tmp.replace(args.out)
        print(f'{i}/{args.windows} measured windows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=int, default=24)
    parser.add_argument('--seed', type=int, default=546)
    parser.add_argument('--out', type=Path, default=ROOT/'results/alfworld/efficiency/latency.json')
    main(parser.parse_args())
