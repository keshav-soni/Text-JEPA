"""Single-state-token reconstruction from current or predicted states."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from state_probe_common import digest, save, records

INSTRUCTION = 'Reconstruct the environment observation represented by this state. Output only the observation text.'
TYPES = ['current', 'future_1', 'future_2', 'future_3']

class StateToken(nn.Module):
    def __init__(self, mean, std, width=2560):
        super().__init__()
        self.register_buffer('mean', mean.float())
        self.register_buffer('std', std.float().clamp_min(1e-6))
        self.net = nn.Sequential(nn.Linear(mean.numel(),256), nn.GELU(), nn.Linear(256,width))
    def forward(self, z):
        return self.net((z.float()-self.mean)/self.std).unsqueeze(1)

def mixture(step, rng, sizes):
    small = step % 3
    counts = [32] + [10 if h == small else 11 for h in range(3)]
    return [(h, rng.randrange(sizes[h])) for h,n in enumerate(counts) for _ in range(n)]

def metadata(episodes):
    states, windows, histories, actions = [], [], [], []
    for ep in episodes:
        assert ep['official_split'] == ep['split'] == 'train'
        base = len(states)
        for t,s in enumerate(ep['steps']):
            states.append(dict(trajectory_id=ep['trajectory_id'],task_id=ep['task_id'],timestep=t,obs=s['obs']))
            histories.append((ep,t))
        for t in range(len(ep['steps'])-3):
            assert all(ep['steps'][t+h]['action'] is not None for h in range(3))
            windows.append([base+t,base+t+1,base+t+2,base+t+3])
            actions.append([ep['steps'][t+h]['action'] for h in range(3)])
    return states, windows, histories, actions

def atomic_torch(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp);tmp.replace(path)

def masked_mean(hidden, mask):
    weights=mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden*weights).sum(1)/weights.sum(1).clamp_min(1)

def extract_backbone(run,tiny=False):
    m=json.loads((run/'run.json').read_text())
    cache=run/('tiny_features.pt' if tiny else 'features.pt')
    if cache.exists():return
    assert digest(m['dataset'])==m['dataset_sha256']
    eps=records(m['dataset']);eps=eps[:8] if tiny else eps
    states,_,histories,_=metadata(eps)
    reference=torch.load(Path(m['reference_run'])/'features.pt',map_location='cpu',weights_only=False)
    assert states==reference['states'][:len(states)]
    del reference
    tok=AutoTokenizer.from_pretrained(m['roberta_path'],local_files_only=True)
    backbone=AutoModel.from_pretrained(m['roberta_path'],local_files_only=True).cuda().eval().requires_grad_(False)
    versions={k:p._version for k,p in backbone.named_parameters()}
    sharddir=run/('tiny_shards' if tiny else 'feature_shards');sharddir.mkdir(exist_ok=True);zs=[]
    with torch.inference_mode():
        for start in range(0,len(states),256):
            path=sharddir/f'{start:06d}.pt'
            if path.exists():z=torch.load(path,weights_only=True)
            else:
                chunks=[]
                for off in range(start,min(start+256,len(states)),32):
                    texts=[build_history_string(ep['task_desc'],ep['steps'][:t]+[dict(obs=ep['steps'][t]['obs'],action=None)],510,tok) for ep,t in histories[off:min(off+32,start+256)]]
                    batch=tok(texts,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                    hidden=backbone(**batch).last_hidden_state
                    pooled=masked_mean(hidden,batch['attention_mask'])
                    if tiny and start==off==0:
                        single={k:v[:1] for k,v in batch.items()}
                        alone=masked_mean(backbone(**single).last_hidden_state,single['attention_mask'])
                        torch.testing.assert_close(pooled[:1],alone,rtol=1e-4,atol=1e-4)
                    chunks.append(pooled.cpu())
                z=torch.cat(chunks);atomic_torch(path,z)
            assert z.shape==(min(256,len(states)-start),768) and torch.isfinite(z).all()
            zs.append(z);save(run/'progress.json',dict(stage='frozen_roberta_features',completed_states=min(start+256,len(states)),total_states=len(states)))
    assert all(p._version==versions[k] and not p.requires_grad for k,p in backbone.named_parameters())
    z=torch.cat(zs)
    atomic_torch(cache,dict(z=z,pred=torch.empty(0,3,768),windows=torch.empty(0,4,dtype=torch.long),states=states,mean=z.mean(0),std=z.std(0,unbiased=False),backbone_frozen_verified=True,representation='frozen_roberta_masked_mean'))
    del backbone;torch.cuda.empty_cache()

def extract(run, tiny=False):
    m=json.loads((run/'run.json').read_text())
    if m.get('representation') == 'frozen_modernbert_masked_mean':
        if tiny:
            raise ValueError('Prepared mean features use the game-disjoint production split')
        assert digest(run/'features.pt') == m['features_sha256']
        return
    if m.get('representation')=='frozen_roberta_masked_mean':return extract_backbone(run,tiny)
    cache=run/('tiny_features.pt' if tiny else 'features.pt')
    if cache.exists(): return
    assert digest(m['dataset'])==m['dataset_sha256']
    assert digest(m['checkpoint'])==m['checkpoint_sha256']
    eps=records(m['dataset'])
    if tiny: eps=eps[:8]
    states,windows,histories,actions=metadata(eps)
    tok=AutoTokenizer.from_pretrained(m['roberta_path'],local_files_only=True)
    wm=TextJEPA(model_name=m['roberta_path']).cuda().eval().requires_grad_(False)
    ck=torch.load(m['checkpoint'],map_location='cpu',weights_only=False)
    assert ck['completed_updates']==3000 and ck['dataset_sha256']==m['dataset_sha256']
    for key,module in [('observation',wm.encoders.obs_head),('action',wm.encoders.action_head),('predictor',wm.predictor)]:
        module.load_state_dict(ck['modules'][key],strict=True)
    frozen={k:v.detach().clone() for k,v in wm.state_dict().items() if 'backbone' not in k}
    sharddir=run/('tiny_shards' if tiny else 'feature_shards');sharddir.mkdir(exist_ok=True)
    zs=[]
    with torch.inference_mode():
        for start in range(0,len(states),256):
            p=sharddir/f'{start:06d}.pt'
            if p.exists(): z=torch.load(p,weights_only=True)
            else:
                chunks=[]
                for off in range(start,min(start+256,len(states)),32):
                    text=[build_history_string(ep['task_desc'],ep['steps'][:t]+[dict(obs=ep['steps'][t]['obs'],action=None)],510,tok) for ep,t in histories[off:min(off+32,start+256)]]
                    batch=tok(text,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                    chunks.append(wm.encoders.encode_observation(**batch).cpu())
                z=torch.cat(chunks);atomic_torch(p,z)
            assert z.shape==(min(256,len(states)-start),64) and torch.isfinite(z).all()
            zs.append(z)
            save(run/'progress.json',dict(stage='features',completed_states=min(start+256,len(states)),total_states=len(states)))
        z=torch.cat(zs); w=torch.tensor(windows)
        pred=[]
        for off in range(0,len(w),256):
            p=sharddir/f'pred_{off:06d}.pt'
            if p.exists(): y=torch.load(p,weights_only=True)
            else:
                texts=[a for triple in actions[off:off+256] for a in triple]
                b=tok(texts,padding=True,truncation=True,max_length=32,return_tensors='pt').to('cuda')
                a=wm.encoders.encode_action(**b).reshape(-1,3,64)
                y=wm.rollout(z[w[off:off+256,0]].cuda(),a).cpu();atomic_torch(p,y)
            assert y.shape==(min(256,len(w)-off),3,64) and torch.isfinite(y).all()
            pred.append(y)
        assert all(torch.equal(v,wm.state_dict()[k]) for k,v in frozen.items())
    atomic_torch(cache,dict(z=z,pred=torch.cat(pred),windows=w,states=states,mean=z.mean(0),std=z.std(0,unbiased=False),wm_frozen_verified=True))
    del wm;torch.cuda.empty_cache()

def prompt(tok):
    # Existing single-ID sentinel is fully replaced by the projected embedding.
    sentinel='<|vision_pad|>'
    marker=tok.encode(sentinel,add_special_tokens=False)
    assert len(marker)==1
    text=INSTRUCTION+'\nState:\n'+sentinel+'\nEnd state.'
    ids=tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True,enable_thinking=False, return_dict=False)
    hits=[i for i,value in enumerate(ids) if value==marker[0]]
    assert len(hits)==1
    return ids,hits[0]

class Decoder:
    def __init__(self,run,data):
        self.run=run;self.data=data;m=json.loads((run/'run.json').read_text())
        self.tok=AutoTokenizer.from_pretrained(m['qwen_path'],local_files_only=True)
        self.llm=AutoModelForCausalLM.from_pretrained(m['qwen_path'],torch_dtype=torch.bfloat16,local_files_only=True).cuda().eval().requires_grad_(False)
        self.llm.config.use_cache=False
        self.ids,self.slot=prompt(self.tok)
        assert self.llm.config.hidden_size==2560
        self.adapter=StateToken(data['mean'],data['std']).cuda()
        self.tokens=[self.tok.encode(s['obs'],add_special_tokens=False)+[self.tok.eos_token_id] for s in data['states']]
        fit = data.get('train_indices', range(len(self.tokens)))
        self.limit=max(len(self.tokens[i]) for i in fit)+32
        assert self.limit+len(self.ids)<self.llm.config.max_position_embeddings
    def pair(self,h,i,control='correct'):
        d=self.data
        if h==0: z=d['z'][i];target=i
        else:
            target=int(d['windows'][i,h]);z=d['pred'][i,h-1]
            if control=='encoded_target':z=d['z'][target]
            if control=='persistence':z=d['z'][int(d['windows'][i,0])]
        if control=='constant':z=d['mean']
        return z,target
    def batch(self,pairs,control='correct',shuffled=None):
        zs=[];targets=[]
        for n,(h,i) in enumerate(pairs):
            z,t=self.pair(h,i,control)
            if shuffled is not None:z=self.pair(*shuffled[n])[0]
            zs.append(z);targets.append(self.tokens[t])
        length=len(self.ids)+max(map(len,targets));b=len(pairs)
        ids=torch.full((b,length),self.tok.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(ids);labels=torch.full_like(ids,-100)
        for j,t in enumerate(targets):
            seq=self.ids+t;ids[j,:len(seq)]=torch.tensor(seq,device='cuda');mask[j,:len(seq)]=1
            labels[j,len(self.ids):len(seq)]=torch.tensor(t,device='cuda')
        embeds=self.llm.get_input_embeddings()(ids)
        soft=self.adapter(torch.stack(zs).cuda()).to(embeds.dtype)
        embeds=embeds.clone();embeds[:,self.slot:self.slot+1]=soft
        return embeds,mask,labels,soft
    def loss(self,pairs,control='correct',shuffled=None):
        e,m,l,s=self.batch(pairs,control,shuffled)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=self.llm(inputs_embeds=e,attention_mask=m,use_cache=False).logits[:,:-1]
            losses=F.cross_entropy(logits.float().transpose(1,2),l[:,1:],ignore_index=-100,reduction='none')
        valid=l[:,1:]!=-100
        return losses.sum(1)/valid.sum(1), int(valid.sum()), float(s.detach().float().norm(dim=-1).mean())
    @torch.no_grad()
    def generate_many(self,pairs,control='correct',sources=None):
        zs=[];targets=[]
        for j,pair in enumerate(pairs):
            z,target=self.pair(*pair,control)
            if sources is not None:z=self.pair(*sources[j])[0]
            zs.append(z);targets.append(target)
        ids=torch.tensor([self.ids]*len(pairs),device='cuda')
        e=self.llm.get_input_embeddings()(ids).clone()
        e[:,self.slot:self.slot+1]=self.adapter(torch.stack(zs).cuda()).to(e.dtype)
        outputs=self.llm.generate(inputs_embeds=e,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=self.limit,use_cache=True,pad_token_id=self.tok.pad_token_id,eos_token_id=self.tok.eos_token_id).tolist()
        result=[]
        for out,target in zip(outputs,targets):
            terminated=self.tok.eos_token_id in out
            if terminated:out=out[:out.index(self.tok.eos_token_id)]
            text=self.tok.decode(out,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            truth=self.data['states'][target]['obs'];a=Counter(text.split());b=Counter(truth.split());overlap=sum((a&b).values())
            result.append(dict(generated=text,target=truth,exact_match=float(text==truth),word_f1=2*overlap/max(1,sum(a.values())+sum(b.values())),output_tokens=len(out),terminated=terminated,limit_hit=not terminated,**self.data['states'][target]))
        return result

def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def panel(data):
    rng=random.Random(42)
    if 'eval_indices' in data:
        eligible = data['eval_indices']
        return [[(0, i) for i in rng.sample(eligible, min(256, len(eligible)))]]
    sizes=[len(data['z'])]+[len(data['pred'])]*3
    return [[(h,i) for i in rng.sample(range(sizes[h]),min(256,sizes[h]))] for h in range(4)]

def rescore_generation(source, state):
    """Reuse deterministic output for an identical prefix; score against this target."""
    text=source['generated'];truth=state['obs']
    a=Counter(text.split());b=Counter(truth.split());overlap=sum((a&b).values())
    return dict(generated=text,target=truth,exact_match=float(text==truth),word_f1=2*overlap/max(1,sum(a.values())+sum(b.values())),output_tokens=source['output_tokens'],terminated=source['terminated'],limit_hit=source['limit_hit'],**state)

def evaluate(dec,step,generate=False,controls=False):
    run=dec.run;panels=panel(dec.data);rows=[]
    if json.loads((run/'run.json').read_text()).get('current_only'):panels=panels[:1]
    dec.adapter.eval()
    for h,pairs in enumerate(panels):
        modes=['correct','shuffled','constant']+(['encoded_target','persistence'] if h else []) if controls else ['correct']
        for mode in modes:
            path=run/f'eval_{step:06d}_{h}_{mode}.json'
            if path.exists():continue
            # A cyclic rotation is a deterministic derangement of panel identities.
            shuffled=pairs[1:]+pairs[:1];loss=[]
            with torch.no_grad():
                for off in range(0,len(pairs),4):
                    vals,_,_=dec.loss(pairs[off:off+4],mode,shuffled[off:off+4] if mode=='shuffled' else None);loss+=vals.cpu().tolist()
            examples=[];generation_reuse=None
            if generate:
                sources=None
                if mode=='shuffled':
                    source_path=run/f'eval_{step:06d}_{h}_correct.json'
                    saved=json.loads(source_path.read_text())['examples']
                    assert len(saved)==len(pairs)
                    sources=saved[1:]+saved[:1];generation_reuse=str(source_path)
                if mode=='constant':
                    saved_paths=sorted(run.glob(f'eval_{step:06d}_*_constant.json'))
                    if saved_paths:
                        source_path=saved_paths[0];saved=json.loads(source_path.read_text())['examples']
                        assert len({(e['generated'],e['terminated'],e['output_tokens']) for e in saved})==1
                        sources=[saved[0]]*len(pairs);generation_reuse=str(source_path)
                if mode=='constant' and sources is None:
                    saved=dec.generate_many([pairs[0]]*8,mode)
                    assert len({(e['generated'],e['terminated'],e['output_tokens']) for e in saved})==1
                    sources=[saved[0]]*len(pairs);generation_reuse='identical_constant_prefix_batch'
                if sources is not None:
                    examples=[rescore_generation(source,dec.data['states'][dec.pair(*pair)[1]]) for pair,source in zip(pairs,sources)]
                else:
                    for off in range(0,len(pairs),8):
                        examples.extend(dec.generate_many(pairs[off:off+8],mode,shuffled[off:off+8] if mode=='shuffled' else None))
            row=dict(step=step,scope='heldout_games' if 'eval_indices' in dec.data else 'training_diagnostic',state_type=TYPES[h],control=mode,loss=float(np.mean(loss)),examples=examples,count=len(pairs))
            for key in ['exact_match','word_f1','output_tokens','terminated','limit_hit']:
                if examples:row[key]=float(np.mean([x[key] for x in examples]))
            if generation_reuse:row['generation_reuse_source']=generation_reuse
            save(path,row);rows.append(row)
    dec.adapter.train()

def train(run,preflight=False):
    seed();extract(run,tiny=preflight)
    current_only=json.loads((run/'run.json').read_text()).get('current_only',False)
    data=torch.load(run/('tiny_features.pt' if preflight else 'features.pt'),weights_only=False)
    dec=Decoder(run,data)
    if preflight:
        e,mask,labels,soft=dec.batch([(0,0),(0,1)])
        assert soft.shape==(2,1,2560)
        assert (labels[:,:len(dec.ids)]==-100).all()
        assert (labels[mask==0]==-100).all()
        expected=dec.llm.get_input_embeddings()(torch.tensor([dec.ids]*2,device='cuda'))
        positions=[i for i in range(len(dec.ids)) if i!=dec.slot]
        assert torch.equal(e[:,positions],expected[:,positions])
        assert labels[0,len(dec.ids)].item()==dec.tokens[0][0]
        del e,mask,labels,soft,expected
    opt=torch.optim.AdamW(dec.adapter.parameters(),lr=.001,weight_decay=.01)
    frozen={k:v.detach().clone() for k,v in dec.llm.named_buffers()}
    # Parameter version counters catch in-place modifications without duplicating 8GB of weights.
    versions={k:p._version for k,p in dec.llm.named_parameters()}
    rng=random.Random(42);start=0;micro=8;processed_tokens=0
    cp=run/('preflight_adapter.pt' if preflight else 'adapter.pt')
    if cp.exists():
        c=torch.load(cp,weights_only=False,map_location='cpu');dec.adapter.load_state_dict(c['adapter']);opt.load_state_dict(c['optimizer'])
        start=c['step'];rng.setstate(c['rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state_all(c['cuda_rng']);micro=c['micro'];processed_tokens=c['processed_tokens']
    steps=8 if preflight else 1000
    log=run/('preflight_steps.jsonl' if preflight else 'steps.jsonl')
    if log.exists():
        kept=[r for r in records(log) if r['step']<=start]
        log.write_text(''.join(json.dumps(r)+'\n' for r in kept))
    if not preflight and start%100==0:evaluate(dec,start,generate=(start==1000 if current_only else start in [0,500,1000]),controls=start==1000)
    prior=records(log) if log.exists() else []
    first=prior[0]['loss'] if prior else None;last=prior[-1]['loss'] if prior else None;times=[r['seconds'] for r in prior]
    current_pool = data.get('train_indices', range(len(data['z'])))
    for step in range(start,steps):
        pairs=[(0,i%min(8,len(data['z']))) for i in range(64)] if preflight else ([(0,rng.choice(current_pool)) for _ in range(64)] if current_only else mixture(step,rng,[len(data['z'])]+[len(data['pred'])]*3))
        if 'train_indices' in data:
            # Keep the sampled batch, group similar target lengths to reduce Qwen padding.
            pairs.sort(key=lambda pair: len(dec.tokens[pair[1]]))
        lr=.001*min(1,(step+1)/100) if step<100 else 1e-5+(.001-1e-5)*.5*(1+math.cos(math.pi*(step-99)/900))
        if preflight:lr=.001
        for g in opt.param_groups:g['lr']=lr
        tick=time.monotonic()
        while True:
            try:
                opt.zero_grad(set_to_none=True);losses=[];ntokens=0;norms=[]
                for off in range(0,64,micro):
                    vals,n,norm=dec.loss(pairs[off:off+micro]);(vals.sum()/64).backward();losses+=vals.detach().cpu().tolist();ntokens+=n;norms.append(norm)
                grad=float(nn.utils.clip_grad_norm_(dec.adapter.parameters(),1.0))
                assert math.isfinite(grad) and grad>0 and all(p.grad is None for p in dec.llm.parameters())
                opt.step();break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                if micro==1:raise
                micro//=2
        elapsed=time.monotonic()-tick;times.append(elapsed);processed_tokens+=ntokens
        row=dict(step=step+1,scope='preflight_tiny_fit' if preflight else 'training_diagnostic',loss=float(np.mean(losses)),lr=lr,processed_examples=(step+1)*64,processed_predicted_windows=0 if preflight or current_only else (step+1)*32,processed_encoded_states=(step+1)*(64 if preflight or current_only else 32),processed_target_tokens=processed_tokens,seconds=elapsed,peak_memory_bytes=torch.cuda.max_memory_allocated(),gradient_norm=grad,projected_token_norm=float(np.mean(norms)),microbatch=micro)
        for h in range(4):
            values=[v for v,p in zip(losses,pairs) if p[0]==h]
            if values:row[TYPES[h]+'_loss']=float(np.mean(values))
        log=run/('preflight_steps.jsonl' if preflight else 'steps.jsonl')
        with log.open('a') as f:f.write(json.dumps(row)+'\n')
        save(run/'progress.json',row);print(json.dumps(row),flush=True)
        first=first if first is not None else row['loss'];last=row['loss']
        if (step+1)%25==0 or step+1==steps:
            atomic_torch(cp,dict(step=step+1,adapter=dec.adapter.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),micro=micro,processed_tokens=processed_tokens))
        if not preflight and (step+1)%100==0:evaluate(dec,step+1,generate=(step+1==1000 if current_only else step+1 in [500,1000]),controls=step+1==1000)
    assert all(p._version==versions[k] for k,p in dec.llm.named_parameters())
    assert all(torch.equal(v,dict(dec.llm.named_buffers())[k]) for k,v in frozen.items())
    if preflight:
        assert last<first,'Tiny-batch reconstruction did not improve; investigate before production'
        # Saved optimizer/RNG reload must reproduce the next update in an independent check in preflight tests.
        tick=time.monotonic()
        generated=dec.generate_many([(0,i%len(data['z'])) for i in range(8)])
        generation_seconds=time.monotonic()-tick
        save(run/'preflight_generations.json',dict(examples=generated))
        save(run/'preflight.json',dict(complete=True,first_loss=first,last_loss=last,seconds_per_update=float(np.median(times)),generation_batch_seconds=generation_seconds,generation_max_tokens=dec.limit,microbatch=micro,peak_memory_bytes=torch.cuda.max_memory_allocated(),frozen_verified=True))
    else:save(run/'training_complete.json',dict(complete=True,steps=1000,frozen_verified=True))

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    manifest=json.loads((a.run/'run.json').read_text())
    source=Path(__file__).resolve().parents[1]
    for name,expected in manifest['source_sha256'].items():assert digest(source/name)==expected
    train(a.run,a.preflight)
if __name__=='__main__':main()
