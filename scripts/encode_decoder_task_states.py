"""Materialize the standard frozen ModernBERT states referenced by decoder task rows."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import tempfile
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from prepare_decoder_tasks import ROOT
sys.path.insert(0, str(ROOT))
from data.tokenizer_utils import build_history_string
from models.encoders import MaskedMeanPooling
from state_probe_common import digest, save


def current_history(goal, previous, obs, tokenizer, budget):
    return build_history_string(goal, [*previous, dict(obs=obs, action=None)], budget, tokenizer)


@torch.inference_mode()
def encode(data, decoder, out):
    manifest = json.loads((data/'manifest.json').read_text())
    m = json.loads((decoder/'run.json').read_text())
    assert digest(data/'frames.jsonl.gz') == manifest['sha256']['frames.jsonl.gz']
    assert (m['dataset_sha256'],m['split_sha256']) == (manifest['dataset_sha256'],manifest['split_sha256'])
    assert digest(decoder/'features.pt') == m['features_sha256']
    old = torch.load(decoder/'features.pt', weights_only=True)
    lookup = {(v['trajectory_id'],v['timestep']):i for i,v in enumerate(old['states'])}
    source = json.loads((Path(m['feature_source'])/'run.json').read_text())
    path = Path(m['backbone'])
    assert digest(path/'model.safetensors') == m['encoder_weights_sha256']
    assert digest(path/'tokenizer.json') == source['tokenizer_sha256']
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = AutoModel.from_pretrained(path,local_files_only=True).cuda().eval().requires_grad_(False)
    pool = MaskedMeanPooling()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/'views'
        dest.mkdir()
        table = np.lib.format.open_memmap(dest/'current.npy', mode='w+', dtype='float32',
                                           shape=(manifest['views']['current'],768))
        pending = defaultdict(list)
        count = 0
        prev_tid = None
        with gzip.open(data/'frames.jsonl.gz','rt') as stream:
            for line in stream:
                f = json.loads(line)
                tid, t = f['trajectory_id'], f['timestep']
                if tid != prev_tid:
                    previous = []
                    prev_tid = tid
                assert len(previous) == t
                idx = f['current']
                assert idx == count
                count += 1
                if f['split'] == 'test':
                    text = current_history(f['goal'], previous, f['obs'], tokenizer, source['max_history_tokens'])
                    pending[text].append(idx)
                else:
                    i = lookup[tid,t]
                    assert old['states'][i]['obs'] == f['obs'] and old['states'][i]['task_id'] == f['game']
                    table[idx] = old['z'][i].numpy()
                previous.append(dict(obs=f['obs'],action=f['action']))
        assert count == len(table)
        texts = sorted(pending, key=len)
        for start in range(0, len(texts), 32):
            chunk = texts[start:start+32]
            batch = tokenizer(chunk,padding=True,truncation=True,max_length=source['context'],return_tensors='pt').to('cuda')
            means = pool(model(**batch).last_hidden_state,batch.attention_mask).cpu().numpy()
            for text, z in zip(chunk, means, strict=True):
                for idx in pending[text]:
                    table[idx] = z
            if start % 4096 == 0:
                print(f'Encoded {start+len(chunk)}/{len(texts)} new histories', flush=True)
        table.flush()
        assert np.isfinite(table).all()
        save(dest/'manifest.json',dict(dataset_manifest_sha256=digest(data/'manifest.json'),
             backbone_revision=path.name, encoder_weights_sha256=m['encoder_weights_sha256'],
             tokenizer_sha256=source['tokenizer_sha256'], views=manifest['views'],
             sha256={p.name:digest(p) for p in dest.glob('*.npy')}))
        dest.rename(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data/decoder_tasks/alfworld')
    p.add_argument('--decoder', type=Path, default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    p.add_argument('--out', type=Path, default=ROOT/'runs/decoder_tasks/views')
    args = p.parse_args()
    encode(args.data, args.decoder, args.out)
