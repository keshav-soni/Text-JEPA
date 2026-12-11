"""Encode an observed successor after withholding the preceding command for inverse action."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from data.tokenizer_utils import build_history_string
from decoder_task_io import rows
from evaluate_decoder_rollouts import DATA, DYNAMICS, VIEWS, load
from models.encoders import MaskedMeanPooling
from state_probe_common import digest, save


@torch.inference_mode()
def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = load(DATA / 'manifest.json')
    views = load(VIEWS / 'manifest.json')
    recipe = load(DYNAMICS / 'run.json')
    backbone = Path(recipe['backbone'])
    assert digest(DATA / 'manifest.json') == views['dataset_manifest_sha256']
    assert digest(DATA / 'frames.jsonl.gz') == manifest['sha256']['frames.jsonl.gz']
    assert digest(backbone / 'model.safetensors') == views['encoder_weights_sha256']
    assert digest(backbone / 'tokenizer.json') == views['tokenizer_sha256']
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    model = AutoModel.from_pretrained(backbone, local_files_only=True).cuda().eval()
    pool = MaskedMeanPooling()
    budget = recipe['max_history_tokens']
    locations = defaultdict(list)
    counts = defaultdict(int)
    previous = []
    last_tid = None
    for frame in rows(DATA / 'frames.jsonl.gz'):
        tid = frame['trajectory_id']
        if tid != last_tid:
            previous = []
            last_tid = tid
        assert frame['timestep'] == len(previous)
        if previous:
            # Remove only the action field on the previous frame. Its observation
            # and the new observation both remain, as do all earlier action fields.
            predecessor = dict(previous[-1], action=None)
            current = dict(obs=frame['obs'], action=None)
            steps = [*previous[:-1], predecessor, current]
            text = build_history_string(frame['goal'], steps, budget, tokenizer)
            locations[text].append(frame['current'])
            counts[frame['split']] += 1
        previous.append(dict(obs=frame['obs'], action=frame['action']))
    assert all(n == manifest['counts'][split]['inverse'] for split,n in counts.items())
    total = views['views']['current']
    shape = (total, model.config.hidden_size)
    temp = out / 'masked_successor.partial.npy'
    table = np.lib.format.open_memmap(temp, mode='w+', dtype='float32', shape=shape)
    table[:] = np.nan  # Episode starts do not have an inverse-action example.
    texts = sorted(locations, key=len)
    print(f'Encoding {len(texts)} distinct observed successors; split counts {dict(counts)}', flush=True)
    for i in range(0,len(texts),32):
        chunk = texts[i:i+32]
        tokens = tokenizer(chunk, padding=True, truncation=True, max_length=budget+2, return_tensors='pt').to('cuda')
        z = pool(model(**tokens).last_hidden_state, tokens.attention_mask).cpu().numpy()
        for text, vector in zip(chunk,z,strict=True):
            table[locations[text]] = vector
        if i % 4096 == 0: print(f'Encoded {i+len(chunk)}/{len(texts)}', flush=True)
    assert np.isfinite(table).all(axis=1).sum() == sum(counts.values())
    table.flush()
    del table
    dest = out / 'masked_successor.npy'
    temp.replace(dest)
    save(out / 'manifest.json', dict(dataset_manifest_sha256=digest(DATA/'manifest.json'),
         current_views_sha256=digest(VIEWS/'manifest.json'), counts=dict(counts), shape=list(shape),
         source_sha256=digest(__file__), masked_successor_sha256=digest(dest)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
