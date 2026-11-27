"""Greedy inference with the unchanged reconstruction projection and one or two state tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from decoder_task_io import select_panel
from observation_decoder import StateToken
from prepare_decoder_tasks import ROOT
from state_probe_common import digest, save


def task_prompt(question, num_states):
    marker = '<|vision_pad|>'
    if marker in question:
        raise ValueError('Reserved state marker in question')
    if num_states == 2:
        return f'{question}\nFirst state:\n{marker}\nSecond state:\n{marker}\nEnd states.'
    if num_states == 1:
        return f'{question}\nState:\n{marker}\nEnd state.'
    raise ValueError(f'Unsupported number of states: {num_states}')


@torch.inference_mode()
def run(args):
    from os import replace
    data_sha = digest(args.data/'manifest.json')
    vm = json.loads((args.views/'manifest.json').read_text())
    assert vm['dataset_manifest_sha256'] == data_sha
    model_info = json.loads((args.decoder/'run.json').read_text())
    assert model_info['encoder_weights_sha256'] == vm['encoder_weights_sha256']
    tables = {k:np.load(args.views/(k+'.npy'), mmap_mode='r') for k in vm['views']}
    weights = torch.load(args.decoder/'projection.pt', map_location='cpu', weights_only=True)
    adapter = StateToken(weights['mean'],weights['std'])
    adapter.load_state_dict(weights)
    adapter.cuda().eval()
    tok = AutoTokenizer.from_pretrained(model_info['qwen_path'],local_files_only=True,padding_side='left')
    llm = AutoModelForCausalLM.from_pretrained(model_info['qwen_path'],dtype=torch.bfloat16,
                                              local_files_only=True).cuda().eval().requires_grad_(False)
    marker, = tok.encode('<|vision_pad|>',add_special_tokens=False)
    items = select_panel(args.data,args.split,args.task,args.limit)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    temp = args.out.with_suffix('.partial')
    with temp.open('w') as stream:
        for start in range(0,len(items),args.batch_size):
            chunk = items[start:start+args.batch_size]
            prompts = [task_prompt(r['prompt'],len(r['inputs'])) for r in chunk]
            ids = [tok.apply_chat_template([dict(role='user',content=p)],tokenize=True,
                        add_generation_prompt=True, enable_thinking=False, return_dict=False) for p in prompts]
            batch = tok.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
            embeds = llm.get_input_embeddings()(batch.input_ids).clone()
            for i,r in enumerate(chunk):
                slots = (batch.input_ids[i] == marker).nonzero().flatten()
                assert len(slots) == len(r['inputs'])
                z = np.stack([tables[v['view']][v['row']] for v in r['inputs']])
                embeds[i,slots] = adapter(torch.from_numpy(z).cuda())[:,0].to(embeds.dtype)
            out = llm.generate(inputs_embeds=embeds,attention_mask=batch.attention_mask,do_sample=False,
                        max_new_tokens=args.max_new_tokens,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for r,ids in zip(chunk,out.tolist(),strict=True):
                text = tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
                stream.write(json.dumps(dict(id=r['id'],prediction=text,terminated=tok.eos_token_id in ids))+'\n')
    replace(temp, args.out)
    save(args.out.with_suffix('.meta.json'), dict(
        dataset_manifest_sha256=data_sha, state_manifest_sha256=digest(args.views/'manifest.json'),
        projection_sha256=digest(args.decoder/'projection.pt'), qwen_snapshot=Path(model_info['qwen_path']).name,
        split=args.split, tasks=sorted({r['task'] for r in items}), limit_per_task=args.limit,
        max_new_tokens=args.max_new_tokens, generation='greedy', rows=len(items), predictions_sha256=digest(args.out)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data/decoder_tasks/alfworld')
    p.add_argument('--views', type=Path, default=ROOT/'runs/decoder_tasks/views')
    p.add_argument('--decoder', type=Path, default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    p.add_argument('--split', choices=['dev','test'], default='dev')
    p.add_argument('--task', nargs='*', default=[])
    p.add_argument('--limit', type=int, help='Deterministic maximum examples per task')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=192)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
