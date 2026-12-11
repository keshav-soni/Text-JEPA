"""Evaluate the trained observation/state projector using only this bundle's inputs."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from decoder_task_io import rows
from evaluate_decoder_rollouts import METHODS, assignments, decode_batch, rollout_states, test_frames
from observation_decoder import StateToken, seed
from score_decoder_rollouts import scores
from state_probe_common import digest,save
from train_mixed_decoder import QA

@torch.inference_mode()
def evaluate():
    seed()
    inputs=Path('inputs')
    train=Path('training')
    manifest=json.loads((inputs/'manifest.json').read_text())
    ckpt=torch.load(train/'adapter.pt',map_location='cpu',weights_only=False)
    weights=torch.load(train/'projection.pt',map_location='cpu',weights_only=True)
    counts=ckpt['seen']
    assert set(counts)=={'reconstruction',*QA}
    assert ckpt['step']==3000 and counts['reconstruction']==sum(counts[t] for t in QA)==96000
    assert all(torch.equal(v,ckpt['adapter'][k]) for k,v in weights.items())
    assert digest(inputs/'dynamics.pt')==manifest['sha256']['dynamics.pt']
    states=json.loads((inputs/'views/manifest.json').read_text())
    assert digest(inputs/'views/current.npy')==states['sha256']['current.npy']
    data=inputs/'data'
    assert digest(data/'state_test.jsonl.gz')==json.loads((data/'manifest.json').read_text())['sha256']['state_test.jsonl.gz']
    traces=test_frames(data)
    tasks=defaultdict(list)
    for q in rows(data/'state_test.jsonl.gz'):
        assert q['task'] in QA
        tasks[q['trajectory_id'],q['timestep']].append(q)
    examples=list(assignments(traces,tasks,max_horizon=7))
    dynamics=dict(backbone=str(inputs/'bert'),model=manifest['dynamics_model'])
    cp=torch.load(inputs/'dynamics.pt',map_location='cpu',weights_only=False)
    z=rollout_states(traces,dynamics,cp,views=inputs/'views',max_horizon=7)
    assert len(traces)==140 and max(h for i,h in z)==7
    adapter=StateToken(weights['mean'],weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    tok=AutoTokenizer.from_pretrained(inputs/'qwen',local_files_only=True,padding_side='left')
    llm=AutoModelForCausalLM.from_pretrained(inputs/'qwen',dtype=torch.bfloat16,local_files_only=True).cuda().eval()
    marker,=tok.encode('<|vision_pad|>',add_special_tokens=False)
    groups=defaultdict(dict)
    for r,keys in examples:
        groups[r['task']].update(dict.fromkeys(keys))
    predictions={}
    prompt_ids={}
    for task,jobs in groups.items():
        keys=list(jobs)
        obs=task=='reconstruction'
        for i in range(0,len(keys),96):
            predictions.update(decode_batch(keys[i:i+96],z,tok,llm,adapter,marker,prompt_ids,387 if obs else 192,obs))
        print(task,len(keys),'generations',flush=True)
    out=Path('predictions.jsonl.gz')
    temp=out.with_suffix('.tmp')
    with gzip.open(temp,'wt') as stream:
        for r,keys in examples:
            r['predictions']={m:dict(text=predictions[k][0],terminated=predictions[k][1]) for m,k in zip(METHODS,keys,strict=True)}
            stream.write(json.dumps(r,separators=(',',':'))+'\n')
    temp.replace(out)
    save(Path('provenance.json'),dict(dataset_sha256=digest(data/'manifest.json'),projection_sha256=digest(train/'projection.pt'),
         dynamics_checkpoint_sha256=manifest['sha256']['dynamics.pt'],predictions_sha256=digest(out),qwen_snapshot=manifest['qwen_snapshot'],
         split='test',games=len(traces),horizons=list(range(8)),task_windows=len(examples),training_counts=counts,
         training_updates=ckpt['step'],qa_token_cap=192,reconstruction_token_cap=387,evaluation_source=digest(__file__)))
    stats,_=scores(Path('.'))
    focal=[r for r in stats if r['task']=='reconstruction' and r['metric']=='word_f1']
    assert [r['n'] for r in focal]==[1092,952,812,672,532,392,258,164]
    print('Verified',len(examples),'matched tasks/windows',flush=True)

if __name__=='__main__': evaluate()
