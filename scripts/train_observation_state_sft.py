"""Match the projector's observation and state-QA exposure budget using full-weight Qwen."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from alfworld_mixed_generative_data import question_text
from decoder_task_io import rows
from generative_alfworld import BASE, Chat, environment_name, episodes, run_config, sample_games
from state_probe_common import digest, save
from train_alfworld_mixed_generative import backward
from train_generative_alfworld import validate
from train_mixed_decoder import state_qa_tasks


def schedule(traces, target):
    """Use shuffled trajectory passes and trim the final prefix to the remaining budget."""
    count = 0
    epoch = 0
    plan = []
    while count < target:
        epoch += 1
        order = sorted(traces)
        random.Random(42 + epoch).shuffle(order)
        for start in range(0, len(order), 128):
            batch = []
            for tid in order[start:start+128]:
                n = min(len(traces[tid].actions), target-count)
                batch.append((tid, n))
                count += n
                if count == target:
                    break
            plan.append(batch)
            if count == target:
                break
    return plan


def state_prompt(ep, observations, prompt):
    end = len(observations)-1
    history = [dict(obs=obs, action=ep.actions[i] if i<end else None)
               for i, obs in enumerate(observations)]
    return question_text(ep.goal, history, prompt, False)


def train(args):
    torch.manual_seed(42)
    manifest = json.loads((args.data/'manifest.json').read_text())
    tasks = state_qa_tasks(manifest)
    assert 'inverse' not in tasks
    labels = args.data/'state_train.jsonl.gz'
    assert digest(labels) == manifest['sha256'][labels.name]
    split = episodes(args.data)
    traces = split['train']
    schedule_batches = schedule(traces, args.draws)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    chat = Chat(tokenizer, environment=environment_name(manifest))
    pools = defaultdict(lambda: defaultdict(list))
    for q in rows(labels):
        tid, t = q['trajectory_id'], q['timestep']
        assert tid in traces and 0 <= t < len(traces[tid].observations) and q['task'] in tasks
        pools[tid][q['task']].append((tid, t, q['prompt'], q['answers'][0]))

    @lru_cache(maxsize=4096)
    def qa_example(tid, t, question, answer):
        ep = traces[tid]
        prompt = state_prompt(ep, ep.observations[:t+1], question)
        ids = tokenizer.apply_chat_template([dict(role='user',content=prompt)], tokenize=True,
                         add_generation_prompt=True, enable_thinking=False, return_dict=False)
        tail = chat.answer(answer)
        return np.array(ids+tail,dtype=np.int32), np.array([-100]*len(ids)+tail,dtype=np.int32)

    config = dict(dataset=digest(args.data/'manifest.json'), source=digest(__file__), base=str(BASE),
                  state_tasks=tasks, supervised_draws_per_family=args.draws, updates=len(schedule_batches),
                  family_sampling='one state question per transition, uniform subtype within trajectory batch',
                  seed=42, trajectory_batch=128, peak_lr=1e-5, warmup=10, clip_norm=100, weight_decay=0,
                  initialization='base Qwen3-4B', weights='full FP32, BF16 autocast', optimizer='fused AdamW',
                  train_ids=sorted(traces))
    run_config(args.out,json.loads(json.dumps(config)))
    if (args.out/'final/metrics.json').exists():
        return
    checkpoints = sorted(args.out.glob('resume_[0-9]*'))
    latest = checkpoints[-1] if checkpoints else None
    model = AutoModelForCausalLM.from_pretrained(latest or BASE,dtype=torch.float32,local_files_only=True).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0., fused=True)
    counts = Counter()
    completed = 0
    if latest:
        optimizer.load_state_dict(torch.load(latest/'optimizer.pt',mmap=True,map_location='cpu',weights_only=True))
        meta = json.loads((latest/'metrics.json').read_text())
        counts.update(meta['counts'])
        completed = meta['updates']
    budget = args.micro_tokens
    model.train()
    for step, batch in enumerate(schedule_batches,1):
        if step <= completed:
            continue
        started = time.monotonic()
        examples, local = [], defaultdict(list)
        for tid, n in batch:
            ep = traces[tid]
            examples.append(chat.training(replace(ep,actions=ep.actions[:n],observations=ep.observations[:n+1])))
            for task in tasks:
                local[task].extend(q for q in pools[tid][task] if q[1]<=n)
        rng = random.Random(42000+step)
        draws = sum(n for _, n in batch)
        counts['reconstruction'] += draws
        for _ in range(draws):
            task = rng.choice(tasks)
            examples.append(qa_example(*rng.choice(local[task])))
            counts[task] += 1
        optimizer.param_groups[0]['lr'] = 1e-5*min(1.,step/10)
        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                ce, supervised = backward(model,examples,budget)
            except torch.OutOfMemoryError:
                if budget<=1024:
                    raise
            else:
                break
            budget = max(1024,budget//2)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True))
        optimizer.step()
        meta = dict(updates=step,total_updates=len(schedule_batches),counts=dict(counts),loss=ce,
                    grad=grad,supervised_tokens=supervised,seconds=time.monotonic()-started,micro_tokens=budget)
        print(json.dumps(meta),flush=True)
        final = step == len(schedule_batches)
        if final or step%10==0:
            if final:
                assert counts['reconstruction']==sum(counts[t] for t in tasks)==args.draws
                dev = [chat.training(split['dev'][tid]) for tid in sample_games(split['dev'],2,123)]
                meta['dev_observation_ce'] = validate(model,dev,1)
            dest = args.out/('final' if final else f'resume_{step:04d}')
            with tempfile.TemporaryDirectory(dir=args.out) as tmp:
                stage = Path(tmp)/'weights'
                model.save_pretrained(stage,max_shard_size='4GB')
                if not final:
                    torch.save(optimizer.state_dict(),stage/'optimizer.pt')
                save(stage/'metrics.json',meta)
                stage.rename(dest)
            if latest:
                shutil.rmtree(latest)
            latest = dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=96000)
    parser.add_argument('--micro-tokens',type=int,default=8192)
    train(parser.parse_args())
