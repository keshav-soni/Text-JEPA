"""Full-parameter observation-only SFT on game-disjoint ALFWorld training histories."""
import argparse
import json
import math
from pathlib import Path
import random
import tempfile
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from generative_alfworld import BASE, DATA, RUN, Chat, environment_name, episodes, run_config, sample_games
from state_probe_common import digest, save


def batches(examples, indices, micro):
    indices = sorted(indices, key=lambda i:len(examples[i][0]))
    for pos in range(0,len(indices),micro):
        group=[examples[i] for i in indices[pos:pos+micro]]
        width=max(len(ids) for ids,_ in group)
        tokens=torch.zeros(len(group),width,dtype=torch.long)
        labels=torch.full_like(tokens,-100)
        mask=torch.zeros_like(tokens)
        for i,(ids,targets) in enumerate(group):
            n=len(ids)
            tokens[i,:n]=torch.tensor(ids)
            labels[i,:n]=torch.tensor(targets)
            mask[i,:n]=1
        yield tokens.cuda(),labels.cuda(),mask.cuda()


def loss_sum(model, ids, labels, mask):
    # Right-padding and causal attention keep every real token independent of padding.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        targets=labels[:,1:]
        keep=targets!=-100
        logits=model.lm_head(hidden[:,:-1][keep])
        return F.cross_entropy(logits.float(),targets[keep],reduction='sum')


@torch.no_grad()
def validate(model, examples, micro):
    model.eval()
    total=0.
    for batch in batches(examples,range(len(examples)),micro):
        total+=loss_sum(model,*batch).item()
    model.train()
    return total/sum(sum(v!=-100 for v in targets) for _,targets in examples)


def save_epoch(out, epoch, model, optimizer, metrics):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged=Path(tmp)/'checkpoint'
        model.save_pretrained(staged, max_shard_size='4GB')
        torch.save(optimizer.state_dict(),staged/'optimizer.pt')
        save(staged/'metrics.json',metrics)
        staged.rename(out/f'epoch_{epoch}')
    if epoch>1:
        (out/f'epoch_{epoch-1}'/'optimizer.pt').unlink(missing_ok=True)


def train(args):
    torch.manual_seed(42)
    data=episodes(args.data)
    train_ids=sorted(data['train'])
    if args.train_per_type:
        train_ids=sample_games(data['train'],args.train_per_type,42)
    dev_ids=sample_games(data['dev'],2,123)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    manifest=json.loads((args.data/'manifest.json').read_text())
    environment=environment_name(manifest)
    chat=Chat(tok,environment=environment)
    examples=[chat.training(data['train'][tid]) for tid in train_ids]
    dev=[chat.training(data['dev'][tid]) for tid in dev_ids]
    counts=[sum(v!=-100 for v in y) for _,y in examples]
    n=len(examples)
    run_config(args.out, dict(base=str(BASE),dataset=digest(args.data/'manifest.json'),train_ids=train_ids,
               environment=environment, micro=args.micro, transitions_per_epoch=sum(len(data['train'][t].actions) for t in train_ids),
               dev_ids=dev_ids, epochs=args.epochs,batch=args.batch,seed=42,lr=args.lr,
               warmup=args.warmup,weight_decay=0.,clip=100.,optimizer='fused AdamW, fp32 parameters and moments, bf16 autocast',
               tokens_per_epoch=sum(len(x) for x,_ in examples),targets_per_epoch=sum(counts),
               source=[digest(__file__),digest(Path(__file__).with_name('generative_alfworld.py'))]))
    last=max((e for e in range(1,args.epochs+1) if (args.out/f'epoch_{e}'/'metrics.json').exists()),default=0)
    if last==args.epochs:
        return
    model=AutoModelForCausalLM.from_pretrained(args.out/f'epoch_{last}' if last else BASE,
                                               dtype=torch.float32,local_files_only=True).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.,fused=True)
    if last:
        opt.load_state_dict(torch.load(args.out/f'epoch_{last}'/'optimizer.pt',map_location='cpu',mmap=True,weights_only=True))
    model.train()
    state_path=args.out/'preflight.json'
    if not state_path.exists():
        longest=max(range(n),key=lambda i:len(examples[i][0]))
        batch=next(batches(examples,[longest]*args.micro,args.micro))
        loss=loss_sum(model,*batch)/(counts[longest]*args.micro)
        loss.backward()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        del batch,loss
        preflight=dict(max_length=len(examples[longest][0]),micro=args.micro,parameters=model.num_parameters(),
                       dev_ce=validate(model,dev,args.micro),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        save(state_path,preflight)
        print('preflight',preflight,flush=True)
    for epoch in range(last+1,args.epochs+1):
        order=list(range(n))
        random.Random(42+epoch).shuffle(order)
        started=time.monotonic()
        total=0.
        for k,pos in enumerate(range(0,n,args.batch),1):
            step=(epoch-1)*math.ceil(n/args.batch)+k
            lr=args.lr*min(1.,step/max(1,args.warmup))
            opt.param_groups[0]['lr']=lr
            group=order[pos:pos+args.batch]
            denom=sum(counts[i] for i in group)
            value=torch.zeros((),device='cuda')
            for batch in batches(examples,group,args.micro):
                loss=loss_sum(model,*batch)/denom
                loss.backward()
                value+=loss.detach()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            ce=value.item()
            total+=ce*denom
            print(f'epoch={epoch} update={step} ce={ce:.4f} lr={lr:.3g} grad={grad.item():.3f} seconds={time.monotonic()-started:.1f}',flush=True)
        metrics=dict(epoch=epoch,updates=step,train_ce=total/sum(counts),dev_ce=validate(model,dev,args.micro),
                     peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-started)
        save_epoch(args.out,epoch,model,opt,metrics)
        print(metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path,default=RUN/'sft')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--micro',type=int,default=4)
    p.add_argument('--lr',type=float,default=1.e-5)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--train-per-type',type=int,default=0)
    train(p.parse_args())
