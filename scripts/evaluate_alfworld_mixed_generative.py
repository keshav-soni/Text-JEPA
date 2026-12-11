"""Generate feedback and answer questions from the same mixed-training Qwen checkpoint."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from alfworld_mixed_generative_data import BASE, DATA, ROOT, RUN, question_text
from decoder_task_io import rows
from generative_alfworld import Chat, action_turn, episodes, run_config
from run_generative_alfworld import prompt_digest, weight_digest
from state_probe_common import digest

BASELINE = ROOT/'runs/generative_alfworld/sft_dev'
EVAL = RUN/'dev'
MODEL = RUN/'model/update_53'


def write_rows(path,records):
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as stream:
        for r in records:
            stream.write(json.dumps(r,separators=(',',':'))+'\n')
    tmp.replace(path)


def decode(engine, tokenizer, requests, cap, stop):
    from vllm import SamplingParams
    settings=SamplingParams(temperature=0,max_tokens=cap,detokenize=False,stop_token_ids=stop)
    order=sorted(requests,key=lambda k:requests[k])
    answers={}
    for start in range(0,len(order),2048):
        keys=order[start:start+2048]
        ids=[{'prompt_token_ids':requests[k]} for k in keys]
        results=engine.generate(ids,settings,use_tqdm=False)
        for k,r in zip(keys,results,strict=True):
            assert list(r.prompt_token_ids)==requests[k]
            ans,=r.outputs
            assert ans.finish_reason in ('stop','length')
            seq=list(ans.token_ids)
            if seq and seq[-1] in stop: seq.pop()
            answers[k]=(tokenizer.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),ans.finish_reason)
    return answers


def main():
    from vllm import LLM
    traces=episodes()['dev']
    baseline=json.loads((BASELINE/'config.json').read_text())
    tids=sorted(traces)
    assert tids==sorted(baseline['trajectory_ids']) and baseline['split']=='dev'
    assert digest(DATA/'manifest.json')==baseline['dataset']
    assert json.loads((MODEL/'metrics.json').read_text())['updates']==53
    cfg=dict(model=str(MODEL),weights={p.name:weight_digest(p) for p in sorted(MODEL.glob('*.safetensors'))},
             split='dev',dataset=baseline['dataset'],baseline_forecasts=digest(BASELINE/'complete.json'),
             checkpoint_training_config=digest(RUN/'model/config.json'),source=digest(__file__),
             prompt_source=digest(Path(__file__).with_name('alfworld_mixed_generative_data.py')),
             forecast_token_cap=387,qa_token_cap=192,decode='greedy, no thinking, bf16',horizon=10)
    assert cfg['weights']
    run_config(EVAL,cfg)
    byframe=defaultdict(list)
    for family in ('state','inverse'):
        for r in rows(DATA/f'{family}_dev.jsonl.gz'):
            byframe[r['trajectory_id'],r['timestep']].append(r)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    chat=Chat(tok)
    stop=json.loads((MODEL/'generation_config.json').read_text())['eos_token_id']
    if not isinstance(stop,list): stop=[stop]
    engine=LLM(model=str(MODEL),tokenizer=str(BASE),dtype='bfloat16',
               tensor_parallel_size=1,enable_prefix_caching=True,max_num_seqs=192,
               max_num_batched_tokens=8192,gpu_memory_utilization=.84,enforce_eager=True,
               generation_config='vllm',seed=42)
    histories={}
    paths=defaultdict(list)
    forecast_memo={}
    qa_memo={}
    totals={}
    for h in range(1,11):
        keys=[(tid,s) for tid in tids for s in range(len(traces[tid].actions)-h+1)]
        fps={}
        pending={}
        for k in keys:
            tid,s=k
            ep=traces[tid]
            if h==1: histories[k]=chat.prefix(ep,s)
            else: histories[k].extend(chat.user(action_turn(ep.goal,ep.observations[0],ep.actions[s+h-1],False),False))
            fp=prompt_digest(histories[k])
            fps[k]=fp
            if fp not in forecast_memo: pending[fp]=histories[k]
        file=EVAL/f'forecast_{h:02d}.jsonl.gz'
        if file.exists():
            for k,r in zip(keys,rows(file),strict=True):
                assert k==(r['trajectory_id'],r['start']) and r['end']==k[1]+h
                forecast_memo[fps[k]]=(r['prediction'],r['finish'])
        else:
            forecast_memo.update(decode(engine,tok,pending,387,stop))
            write_rows(file,(dict(trajectory_id=tid,start=s,end=s+h,horizon=h,
                                  prediction=forecast_memo[fps[tid,s]][0],finish=forecast_memo[fps[tid,s]][1])
                             for tid,s in keys))
        records=[]
        qtext={}
        for k in keys:
            tid,s=k
            t=s+h
            prediction=forecast_memo[fps[k]][0]
            paths[k].append(prediction)
            histories[k].extend(chat.answer(prediction)+chat.newline)
            ep=traces[tid]
            feedback=ep.observations[:s+1]+tuple(paths[k])
            assert len(feedback)==t+1
            steps=[dict(obs=obs,action=ep.actions[i] if i<t else None) for i,obs in enumerate(feedback)]
            for q in byframe[tid,t]:
                inverse=q['task']=='inverse'
                if inverse: assert q['answers']==[ep.actions[t-1]]
                text=question_text(ep.goal,steps,q['prompt'],inverse)
                fp=hashlib.sha256(text.encode()).hexdigest()
                if fp not in qa_memo: qtext[fp]=text
                records.append(dict(trajectory_id=tid,start=s,end=t,horizon=h,task=q['task'],answers=q['answers'],prompt_id=fp))
        file=EVAL/f'qa_{h:02d}.jsonl.gz'
        if file.exists():
            for expected,r in zip(records,rows(file),strict=True):
                assert all(r[k]==v for k,v in expected.items())
                qa_memo[r['prompt_id']]=(r['prediction'],r['finish'])
        else:
            pending={}
            for k in qtext:
                pending[k]=tok.apply_chat_template([dict(role='user',content=qtext[k])],tokenize=True,
                                add_generation_prompt=True,enable_thinking=False,return_dict=False)
            qa_memo.update(decode(engine,tok,pending,192,stop))
            for r in records:
                text,reason=qa_memo[r['prompt_id']]
                r.update(prediction=text.strip(),finish=reason)
            write_rows(file,records)
        totals[h]=[len(keys),len(records)]
        print('Completed horizon',h,'windows/questions:',totals[h],flush=True)
    assert sum(n for n,_ in totals.values())==31899 and sum(n for _,n in totals.values())==158168
    (EVAL/'complete.json').write_text(json.dumps({'counts':totals,'files':{f.name:digest(f) for f in EVAL.glob('*.gz')}},indent=2)+'\n')

if __name__=='__main__':main()
