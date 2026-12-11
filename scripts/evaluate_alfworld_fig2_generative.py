"""Evaluate self-read Qwen rollouts on the Figure 2 games and observed masked inverse pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from transformers import AutoTokenizer

from alfworld_mixed_generative_data import BASE, DATA, ROOT, REFERENCE, RUN, question_text
from decoder_task_io import rows
from evaluate_alfworld_mixed_generative import MODEL, decode, write_rows
from generative_alfworld import Chat, demonstrations, episodes, run_config
from run_generative_alfworld import prompt_digest, weight_digest
from state_probe_common import digest, save

WORK = ROOT/'runs/alfworld_fig2_generative'
OUT = ROOT/'results/alfworld/generative_wm/fig2_comparison'
MODES = ('zero', 'icl', 'sft')


def read_questions(engine, tok, jobs, memo, stops):
    prompts = {q:tok.apply_chat_template([dict(role='user',content=q)], tokenize=True,
               add_generation_prompt=True, enable_thinking=False, return_dict=False)
               for q in dict.fromkeys(jobs) if q not in memo}
    memo.update(decode(engine, tok, prompts, 192, stops))
    return [memo[q][0].strip() for q in jobs]


def evaluate(mode):
    from vllm import LLM
    data = episodes()
    traces = data['test']
    assert len(traces) == len({e.game for e in traces.values()}) == 140
    prior = json.loads((REFERENCE/'provenance.json').read_text())
    assert prior['dataset_sha256'] == digest(DATA/'manifest.json')
    weights = MODEL if mode=='sft' else BASE
    demos = demonstrations(data['train'], 3 if mode=='icl' else 0, 42)
    original = json.loads((ROOT/'runs/generative_alfworld'/('three42_dev' if mode=='icl' else 'zero_dev')/'config.json').read_text())
    assert [ep.tid for ep in demos] == original['demo_ids']
    expected_weights = json.loads((RUN/'dev/config.json').read_text())['weights'] if mode=='sft' else original['weights']
    assert expected_weights == {p.name:weight_digest(p) for p in sorted(weights.glob('*.safetensors'))}
    out = WORK/mode
    run_config(out, dict(split='test',games=140,trajectory_ids=sorted(traces),demo_ids=[ep.tid for ep in demos],
               weights=expected_weights,model=str(weights),source=digest(__file__),greedy=True,thinking=False,
               dataset=prior['dataset_sha256'],forecast_cap=387,answer_cap=192,qa_prompt_source=digest(Path(__file__).with_name('alfworld_mixed_generative_data.py'))))
    if (out/'complete.json').exists():
        return
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    chat = Chat(tok,demos)
    engine = LLM(model=str(weights),tokenizer=str(BASE),dtype='bfloat16',tensor_parallel_size=1,
                 enable_prefix_caching=True,max_num_seqs=192,max_num_batched_tokens=8192,
                 gpu_memory_utilization=.84,enforce_eager=True,generation_config='vllm',seed=42)
    stops = json.loads((weights/'generation_config.json').read_text())['eos_token_id']
    stops = stops if isinstance(stops,list) else [stops]
    questions = defaultdict(list)
    manifest = json.loads((DATA/'manifest.json').read_text())
    for family in ('state','inverse'):
        path=DATA/f'{family}_test.jsonl.gz'
        assert digest(path)==manifest['sha256'][path.name]
        for q in rows(path):
            questions[q['trajectory_id'],q['timestep']].append(q)
    memo = {}
    def qa_prompt(ep, feedback, q):
        t = len(feedback)-1
        steps=[dict(obs=obs,action=ep.actions[i] if i<t else None) for i,obs in enumerate(feedback)]
        if q['task']=='inverse':
            assert q['answers']==[ep.actions[t-1]]
        return question_text(ep.goal,steps,q['prompt'],q['task']=='inverse')

    gold=[]
    jobs=[]
    for tid,ep in sorted(traces.items()):
        for t in range(1,len(ep.observations)):
            q, = [q for q in questions[tid,t] if q['task']=='inverse']
            jobs.append(qa_prompt(ep,ep.observations[:t+1],q))
            gold.append(dict(trajectory_id=tid,end=t,answers=q['answers']))
    assert len(gold)==952
    if mode=='icl':
        # ICL supplies demonstrations to the environment prompt only. The checkpoint
        # and all direct QA inputs on observed evidence are identical to zero-shot.
        saved=list(rows(WORK/'zero/observed_inverse.jsonl.gz'))
        for r,old,prompt in zip(gold,saved,jobs,strict=True):
            assert all(r[k]==old[k] for k in r) and old['prompt']==prompt
            r.update(prediction=old['prediction'],prompt=prompt)
            memo[prompt]=(old['prediction'],'reused')
    else:
        for r,prompt,pred in zip(gold,jobs,read_questions(engine,tok,jobs,memo,stops),strict=True):
            r.update(prompt=prompt,prediction=pred)
    write_rows(out/'observed_inverse.jsonl.gz',gold)
    histories,paths,forecast_cache={},{},{}
    total=0
    for h in range(1,11):
        records=[]; jobs=[]; keys=[]; pending={}; fingerprints={}
        for tid,ep in sorted(traces.items()):
            for s in range(len(ep.actions)-h+1):
                k=tid,s
                if h==1:
                    histories[k]=chat.prefix(ep,s)
                    paths[k]=list(ep.observations[:s+1])
                else:
                    histories[k].extend(chat.user('Action: '+ep.actions[s+h-1],False))
                fp=prompt_digest(histories[k])
                keys.append(k); fingerprints[k]=fp
                if fp not in forecast_cache: pending[fp]=histories[k]
        forecast_cache.update(decode(engine,tok,pending,387,stops))
        for tid,s in keys:
            ep=traces[tid]; k=tid,s; t=s+h
            obs=forecast_cache[fingerprints[k]][0]
            histories[k].extend(chat.answer(obs)+chat.newline)
            paths[k].append(obs)
            assert len(paths[k])==t+1
            records.append(dict(trajectory_id=tid,start=s,end=t,task='reconstruction',prediction=obs,answers=[ep.observations[t]]))
            for q in questions[tid,t]:
                jobs.append(qa_prompt(ep,paths[k],q))
                records.append(dict(trajectory_id=tid,start=s,end=t,task=q['task'],answers=q['answers']))
        qa_records=(r for r in records if r['task']!='reconstruction')
        for r,pred in zip(qa_records,read_questions(engine,tok,jobs,memo,stops),strict=True):
            r['prediction']=pred
        write_rows(out/f'horizon_{h:02d}.jsonl.gz',records)
        total+=len(records)
        print(mode,h,len(keys),len(records),flush=True)
    assert total==sum(r['horizon']>0 for r in rows(REFERENCE/'predictions.jsonl.gz'))
    save(out/'complete.json',dict(records=total,files={p.name:digest(p) for p in sorted(out.glob('*.gz'))}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=MODES)
    evaluate(parser.parse_args().mode)
