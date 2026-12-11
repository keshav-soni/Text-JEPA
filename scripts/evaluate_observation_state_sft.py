"""Self-read state questions from closed-loop Qwen forecasts, optionally reusing saved observations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from decoder_task_io import rows
from evaluate_alfworld_mixed_generative import decode, write_rows
from generative_alfworld import BASE, Chat, demonstrations, environment_name, episodes, run_config
from run_generative_alfworld import prompt_digest, weight_digest
from state_probe_common import digest, save
from train_observation_state_sft import state_prompt


def evaluate(args):
    from vllm import LLM
    split = episodes(args.data)
    traces = split['test']
    manifest = json.loads((args.data/'manifest.json').read_text())
    qa = args.data/'state_test.jsonl.gz'
    assert digest(qa)==manifest['sha256'][qa.name]
    questions = defaultdict(list)
    for row in rows(qa):
        questions[row['trajectory_id'],row['timestep']].append(row)
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    demos = demonstrations(split['train'], 3 if args.mode=='icl' else 0, 42)
    chat = Chat(tok,demos,environment=environment_name(manifest))
    model = args.model or BASE
    assert (args.mode=='sft') == bool(args.model)
    weights = {p.name:weight_digest(p) for p in sorted(model.glob('*.safetensors'))}
    assert weights
    source = {}
    if args.forecasts:
        config = json.loads((args.forecasts/'config.json').read_text())
        assert config['split']=='test' and config['dataset']==digest(args.data/'manifest.json')
        assert config['weights']==weights and config['demo_ids']==[ep.tid for ep in demos] and config['cap']==args.forecast_cap
        source=json.loads((args.forecasts/'complete.json').read_text())['files']
    if args.model:
        counts=json.loads((model/'metrics.json').read_text())['counts']
        assert counts['reconstruction']==96000 and sum(counts.values())==192000 and 'inverse' not in counts
    run_config(args.out,dict(split='test', dataset=digest(args.data/'manifest.json'), weights=weights,
            demo_ids=[ep.tid for ep in demos], self_read=True,greedy=True,thinking=False,
            forecast_cap=args.forecast_cap,answer_cap=192,horizons=list(range(1,8)),mode=args.mode,source=digest(__file__),
            training_or_prompt_source=digest(Path(__file__).with_name('train_observation_state_sft.py')),
            saved_forecasts={k:v for k,v in source.items() if k in {f'horizon_{h:02d}.jsonl.gz' for h in range(1,8)}}))
    if (args.out/'complete.json').exists():
        return
    engine=LLM(model=str(model),tokenizer=str(BASE),dtype='bfloat16',tensor_parallel_size=1,
               enable_prefix_caching=True,max_num_seqs=128,max_num_batched_tokens=8192,
               gpu_memory_utilization=.84,enforce_eager=True,generation_config='vllm',seed=42)
    stops=json.loads((model/'generation_config.json').read_text())['eos_token_id']
    if isinstance(stops,int):
        stops=[stops]
    paths={}
    histories={}
    for h in range(1,8):
        groups=[(tid,s) for tid,ep in sorted(traces.items()) for s in range(len(ep.actions)-h+1)]
        name=f'horizon_{h:02d}.jsonl.gz'
        dest=args.out/name
        obs_by_key={}
        if dest.exists():
            obs_by_key={(r['trajectory_id'],r['start']):r['prediction'] for r in rows(dest) if r['task']=='reconstruction'}
        elif args.forecasts:
            assert digest(args.forecasts/name)==source[name]
            for r in rows(args.forecasts/name):
                assert r['end']==r['start']+h
                obs_by_key[r['trajectory_id'],r['start']]=r['prediction']
        pending={}
        fingerprints={}
        for k in groups:
            tid,s=k
            ep=traces[tid]
            if h==1:
                paths[k]=list(ep.observations[:s+1])
            if not args.forecasts:
                if h==1:
                    histories[k]=chat.prefix(ep,s)
                else:
                    histories[k].extend(chat.user('Action: '+ep.actions[s+h-1],False))
                if not dest.exists():
                    fingerprints[k]=prompt_digest(histories[k])
                    pending[fingerprints[k]]=histories[k]
        if pending:
            predictions=decode(engine,tok,pending,args.forecast_cap,stops)
            obs_by_key={k:predictions[fingerprints[k]][0] for k in groups}
        assert set(obs_by_key)==set(groups)
        records=[]
        requests={}
        question_keys=[]
        for k in groups:
            tid,s=k
            ep,t=traces[tid],s+h
            obs=obs_by_key[k]
            paths[k].append(obs)
            if not args.forecasts:
                histories[k].extend(chat.answer(obs)+chat.newline)
            if dest.exists():
                continue
            records.append(dict(trajectory_id=tid,start=s,end=t,task='reconstruction',answers=[ep.observations[t]],prediction=obs))
            for q in questions[tid,t]:
                text=state_prompt(ep,paths[k],q['prompt'])
                # Hashing here avoids duplicating large prompts across the output rows.
                key=hashlib.sha256(text.encode()).digest()
                if key not in requests:
                    requests[key]=tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,
                                      add_generation_prompt=True,enable_thinking=False,return_dict=False)
                records.append(dict(trajectory_id=tid,start=s,end=t,task=q['task'],answers=q['answers']))
                question_keys.append((len(records)-1,key))
        if not dest.exists():
            predictions=decode(engine,tok,requests,192,stops)
            for index,key in question_keys:
                records[index]['prediction']=predictions[key][0].strip()
            write_rows(dest,records)
        print(args.mode,h,len(groups),'windows',flush=True)
    save(args.out/'complete.json',dict(files={p.name:digest(p) for p in sorted(args.out.glob('horizon_*.gz'))}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['zero','icl','sft'],required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--forecasts',type=Path)
    p.add_argument('--forecast-cap',type=int,default=387)
    evaluate(p.parse_args())
