"""Full-weight ALFWorld SFT on forecast, state QA, and masked inverse-action turns."""
import argparse
from collections import Counter, defaultdict
import json
import math
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from alfworld_mixed_generative_data import BASE, DATA, PREP, RUN, TASKS
from decoder_task_io import rows
from generative_alfworld import Chat, episodes, run_config, sample_games
from state_probe_common import digest
from train_generative_alfworld import loss_sum, validate
from train_mixed_decoder import QA


class TrainingSet:
    def __init__(self):
        meta=json.loads((PREP/'manifest.json').read_text())
        assert meta['data_manifest_sha256']==digest(DATA/'manifest.json')
        self.tokens=np.memmap(PREP/'tokens.bin',mode='r',dtype='<i4')
        self.offsets=np.load(PREP/'offsets.npy')
        self.tails=np.load(PREP/'answer_lengths.npy')
        assert self.offsets[-1]==len(self.tokens) and len(self.offsets)==len(self.tails)+1
        ids_by_task=defaultdict(list)
        self.pools=defaultdict(lambda:defaultdict(list))
        for family in ['state','inverse']:
            for record in rows(DATA/f'{family}_train.jsonl.gz'):
                ids_by_task[record['task']].append(record['trajectory_id'])
        start=meta['counts']['reconstruction']
        for task in TASKS[1:]:
            tids=ids_by_task[task]
            assert len(tids)==meta['counts'][task]
            for i,tid in enumerate(tids,start):
                self.pools[tid][task].append(i)
            start+=len(tids)
        assert start==len(self.tails)
        split=episodes()
        chat=Chat(AutoTokenizer.from_pretrained(BASE,local_files_only=True))
        self.ids=sorted(split['train'])
        self.trajectory={tid:chat.training(split['train'][tid]) for tid in self.ids}
        self.dev=[chat.training(split['dev'][tid]) for tid in sample_games(split['dev'],2,123)]
        assert all(len(self.pools[tid]['inverse'])==len(split['train'][tid].actions) for tid in self.ids)

    def qa_example(self,i):
        ids=self.tokens[self.offsets[i]:self.offsets[i+1]]
        labels=np.full_like(ids,-100)
        n=self.tails[i]
        labels[-n:]=ids[-n:]
        return ids,labels

    def update_batch(self,tids,rng):
        # Pack all forecast answers in their original causal chat. QA chats are independent.
        examples=[self.trajectory[tid] for tid in tids]
        counts=Counter()
        local={task:[i for tid in tids for i in self.pools[tid][task]] for task in (*QA,'inverse')}
        inverse=local['inverse']
        n=len(inverse)
        counts.update(reconstruction=n,inverse=n)
        examples.extend(self.qa_example(i) for i in inverse)
        assert all(local[k] for k in QA)
        for _ in range(n):
            task=rng.choice(QA)
            examples.append(self.qa_example(rng.choice(local[task])))
            counts[task]+=1
        return examples,counts


def token_batches(examples,budget):
    examples=sorted(examples,key=lambda e:len(e[0]))
    pos=0
    while pos<len(examples):
        end=pos+1
        while end<len(examples) and (end-pos+1)*len(examples[end][0])<=budget:
            end+=1
        group=examples[pos:end]
        width=len(group[-1][0])
        ids=np.zeros((len(group),width),dtype=np.int64)
        labels=np.full_like(ids,-100)
        mask=np.zeros_like(ids)
        for i,(x,y) in enumerate(group):
            ids[i,:len(x)],labels[i,:len(x)],mask[i,:len(x)]=x,y,1
        yield tuple(torch.from_numpy(a).cuda() for a in (ids,labels,mask))
        pos=end


def backward(model,examples,budget):
    denom=sum(int(np.count_nonzero(np.asarray(labels)!=-100)) for _,labels in examples)
    value=torch.zeros((),device='cuda')
    for batch in token_batches(examples,budget):
        loss=loss_sum(model,*batch)/denom
        loss.backward()
        value+=loss.detach()
    return float(value),denom


def train(args):
    torch.manual_seed(42)
    data=TrainingSet()
    model_dir=RUN/'model'
    config=dict(base=str(BASE),dataset=digest(DATA/'manifest.json'),training_data=digest(PREP/'manifest.json'),
                seed=42,updates=53,examples_per_family=63655,trajectory_batch=128,peak_lr=1e-5,warmup_updates=10,
                weights='full FP32 with bf16 autocast',optimizer='fused AdamW',weight_decay=0.,clip_norm=100.,
                loss='mean CE over supervised answer and EOS tokens',
                task_mix='one observation, one state QA, and one masked inverse per transition; state subtype uniform',
                ids=data.ids,source=digest(__file__))
    run_config(model_dir,config)
    steps=math.ceil(len(data.ids)/128)
    assert steps==40
    if (model_dir/'update_53/metrics.json').exists(): return
    checkpoint=model_dir/'update_40'
    last=int((checkpoint/'metrics.json').exists())
    model=AutoModelForCausalLM.from_pretrained(checkpoint if last else BASE,dtype=torch.float32,local_files_only=True).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.,fused=True)
    if last:
        opt.load_state_dict(torch.load(checkpoint/'optimizer.pt',mmap=True,map_location='cpu',weights_only=True))
    model.train()
    budget=args.micro_tokens
    for epoch in range(last+1,3):
        order=data.ids.copy()
        random.Random(42+epoch).shuffle(order)
        rng=random.Random(42000+epoch)
        epoch_counts=Counter()
        started=time.monotonic()
        total_tokens=total_nll=0
        for k,pos in enumerate(range(0,len(order),128),1):
            step=(epoch-1)*steps+k
            batch,counts=data.update_batch(order[pos:pos+128],rng)
            epoch_counts.update(counts)
            opt.param_groups[0]['lr']=1e-5*min(1.,step/10.)
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    ce,n=backward(model,batch,budget)
                except torch.OutOfMemoryError:
                    if budget<=1024: raise
                else:
                    break
                budget=max(1024,budget//2)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f'Retrying update {step} with {budget} tokens per microbatch',flush=True)
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True))
            opt.step()
            total_nll+=ce*n
            total_tokens+=n
            print(f'epoch={epoch} update={step} loss={ce:.4f} grad={grad:.3f} lr={opt.param_groups[0]["lr"]:.2g} seconds={time.monotonic()-started:.1f}',flush=True)
            if step==config['updates']:
                break
        expected=47761 if epoch==1 else config['examples_per_family']-47761
        assert epoch_counts['inverse']==epoch_counts['reconstruction']==sum(epoch_counts[t] for t in QA)==expected
        meta=dict(epoch=epoch,updates=step,train_ce=total_nll/total_tokens,supervised_tokens=total_tokens,
                  counts=dict(epoch_counts),dev_observation_ce=validate(model,data.dev,1),seconds=time.monotonic()-started,
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,micro_tokens=budget)
        with tempfile.TemporaryDirectory(dir=model_dir) as tmp:
            staged=Path(tmp)/'checkpoint'
            model.save_pretrained(staged,max_shard_size='4GB')
            if step < config['updates']:
                torch.save(opt.state_dict(),staged/'optimizer.pt')
            (staged/'metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
            staged.rename(model_dir/f'update_{step}')
        print(json.dumps(meta),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--micro-tokens',type=int,default=8192)
    train(parser.parse_args())
