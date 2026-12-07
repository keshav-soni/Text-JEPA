"""Read generated histories with frozen Qwen or the exact Text-JEPA ModernBERT/Qwen readout."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from data.tokenizer_utils import build_history_string
from decoder_task_io import rows
from evaluate_decoder_rollouts import DECODER, DYNAMICS, RESULTS
from generative_alfworld import BASE, DATA, episodes, run_config
from infer_decoder_tasks import task_prompt
from models.encoders import MaskedMeanPooling
from observation_decoder import StateToken
from run_generative_alfworld import generate
from state_probe_common import digest, save


def transcript(ep, start, predicted):
    """History up to the end of the forecast; only the prefix has real observations."""
    observations = ep.observations[:start+1] + tuple(predicted)
    return [dict(obs=obs, action=ep.actions[i] if i+1<len(observations) else None)
            for i,obs in enumerate(observations)]


def native_prompt(ep, history, question, inverse):
    if inverse:
        previous = [*history[:-2], dict(obs=history[-2]['obs'],action=None)]
        text = build_history_string(ep.goal, previous)
        return (text + '\nSuccessor observation: ' + history[-1]['obs'] +
                '\nWhich single ALFWorld command produced this observation? Output only the command.')
    return build_history_string(ep.goal,history) + '\n' + question + '\nOutput only the short answer.'


class Readers:
    def __init__(self, shared):
        self.tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True,padding_side='left')
        self.qwen=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True).cuda().eval()
        prior=json.loads((RESULTS/'test_predictions.meta.json').read_text())
        self.cap=prior['max_new_tokens']
        assert BASE.name==prior['qwen_snapshot']
        if shared:
            recipe=json.loads((DYNAMICS/'run.json').read_text())
            self.history_budget=recipe['max_history_tokens']
            path=recipe['backbone']
            assert digest(DECODER/'projection.pt')==prior['projection_sha256']
            self.bert=AutoModel.from_pretrained(path,local_files_only=True).cuda().eval()
            self.bert_tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
            self.pool=MaskedMeanPooling()
            weights=torch.load(DECODER/'projection.pt',weights_only=True,map_location='cpu')
            self.adapter=StateToken(weights['mean'],weights['std']).cuda().eval()
            self.adapter.load_state_dict(weights)
            self.marker,=self.tokenizer.encode('<|vision_pad|>',add_special_tokens=False)

    def ids(self, text):
        return self.tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=True,
                 add_generation_prompt=True,enable_thinking=False,return_dict=False)

    def project(self, texts, batch_size):
        projected={}
        ordered=sorted(set(texts),key=len)
        for i in range(0,len(ordered),batch_size):
            group=ordered[i:i+batch_size]
            batch=self.bert_tok(group,padding=True,truncation=True,max_length=self.history_budget+2,return_tensors='pt').to('cuda')
            states=self.pool(self.bert(**batch).last_hidden_state,batch.attention_mask)
            tokens=self.adapter(states)[:,0].to(torch.bfloat16).cpu()
            projected.update(zip(group,tokens,strict=True))
        return projected

    def shared(self, jobs, batch_size):
        # Each unique generated transcript is projected once per horizon.
        keys=list(dict.fromkeys(jobs))
        table=self.project((text for _,states in keys for text in states),min(batch_size,8))
        result={}
        for start in range(0,len(keys),batch_size):
            group=keys[start:start+batch_size]
            ids=[self.ids(task_prompt(q,len(states))) for q,states in group]
            batch=self.tokenizer.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
            embeds=self.qwen.get_input_embeddings()(batch.input_ids).clone()
            embeds[batch.input_ids==self.marker]=torch.stack([table[s] for _,states in group for s in states]).cuda()
            tokens=self.qwen.generate(inputs_embeds=embeds,attention_mask=batch.attention_mask,max_new_tokens=self.cap,
                                      do_sample=False,pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id)
            texts=self.tokenizer.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            result.update((k,v.strip()) for k,v in zip(group,texts,strict=True))
        return result


@torch.inference_mode()
def evaluate(args):
    cfg=json.loads((args.run/'config.json').read_text())
    completed=json.loads((args.run/'complete.json').read_text())
    traces=episodes()[cfg['split']]
    tids=set(cfg['trajectory_ids'])
    tasks=defaultdict(list)
    for family in ['state','inverse']:
        for r in rows(DATA/f"{family}_{cfg['split']}.jsonl.gz"):
            if r['trajectory_id'] in tids:
                tasks[r['trajectory_id'],r['timestep']].append(r)
    reader=Readers(shared=args.reader=='shared')
    out=args.run/('reader_'+args.reader)
    run_config(out,dict(forecasts=digest(args.run/'complete.json'),source=digest(__file__),
                        projection=digest(DECODER/'projection.pt') if args.reader=='shared' else None,
                        base=str(BASE), reader=args.reader,batch_size=args.batch_size))
    paths=defaultdict(list)
    if args.reader=='native_gold':
        horizons=[0]
    else:
        horizons=range(1,cfg['horizon']+1)
    for h in horizons:
        if h:
            path=args.run/f'horizon_{h:02d}.jsonl.gz'
            assert digest(path)==completed['files'][path.name]
            for r in rows(path):
                paths[r['trajectory_id'],r['start']].append(r['prediction'])
        keys=([(t,s) for t in sorted(tids) for s in range(len(traces[t].actions)-h+1)]
              if h else [(t,i) for t in sorted(tids) for i in range(len(traces[t].observations))])
        target=out/f'horizon_{h:02d}.jsonl.gz'
        if target.exists():
            continue
        records,jobs=[],[]
        for tid,s in keys:
            ep=traces[tid]
            steps=transcript(ep,s,paths[tid,s] if h else [])
            assert len(steps)==s+h+1
            if args.reader=='shared':
                current=build_history_string(ep.goal,steps,reader.history_budget,reader.bert_tok)
                previous=build_history_string(ep.goal,[*steps[:-2],dict(obs=steps[-2]['obs'],action=None)],
                                              reader.history_budget,reader.bert_tok)
            for item in tasks[tid,s+h]:
                inverse=item['task']=='inverse'
                job=((item['prompt'],(previous,current) if inverse else (current,)) if args.reader=='shared'
                     else native_prompt(ep,steps,item['prompt'],inverse))
                jobs.append(job)
                records.append(dict(trajectory_id=tid,start=s,end=s+h,horizon=h,task=item['task'],answers=item['answers']))
        if args.reader=='shared':
            results=reader.shared(jobs,args.batch_size)
        else:
            unique=list(dict.fromkeys(jobs))
            results={k:value.strip() for k,(value,_) in zip(unique,generate(reader.qwen,reader.tokenizer,
                     [reader.ids(k) for k in unique],reader.cap,args.batch_size),strict=True)}
        tmp=target.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f:
            for r,k in zip(records,jobs,strict=True):
                f.write(json.dumps(dict(r,prediction=results[k]))+'\n')
        tmp.replace(target)
        print(args.reader,h,len(records),flush=True)
    save(out/'complete.json',{p.name:digest(p) for p in sorted(out.glob('horizon*.gz'))})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--reader',choices=('shared','native','native_gold'),default='shared')
    p.add_argument('--batch-size',type=int,default=24)
    evaluate(p.parse_args())
