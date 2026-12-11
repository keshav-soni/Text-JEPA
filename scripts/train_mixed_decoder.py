"""Fit a fresh frozen-Qwen state-token projection on reconstruction, state QA and inverse actions."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from decoder_task_io import rows
from infer_decoder_tasks import task_prompt
from observation_decoder import Decoder, INSTRUCTION, atomic_torch, evaluate, seed
from prepare_decoder_tasks import ROOT
from state_probe_common import digest, save

QA = ('agent_location', 'holding', 'previous_valid', 'object_location')
FAMILIES = ('reconstruction', 'state', 'inverse')


def state_qa_tasks(manifest):
    if manifest.get('environment') == 'babyai':
        from babyai_decoder_labels import PROMPTS
        assert set(PROMPTS) == set(manifest['tasks']) - {'reconstruction', 'inverse'}
        return tuple(PROMPTS)
    return tuple(manifest.get('state_qa', QA))


def reconstruction_indices(size, count, seed):
    """Draw complete shuffled epochs, followed by a partial epoch if necessary."""
    rng = random.Random(seed)
    for start in range(0, count, size):
        order = list(range(size))
        rng.shuffle(order)
        yield from order[:count-start]


def sample_batch(pools, rng, step, reconstruction_order=None, qa=QA, families=FAMILIES):
    batch = []
    base_count, extra = divmod(64, len(families))
    for i, family in enumerate(families):
        for _ in range(base_count + ((i - step) % len(families) < extra)):
            task = rng.choice(qa) if family == 'state' else family
            if task == 'reconstruction' and reconstruction_order is not None:
                example = pools[task][next(reconstruction_order)]
            else:
                example = rng.choice(pools[task])
            batch.append((task,example))
    return batch


def load_pools(data, split, frames, masked_successor_offset=0, label_families=('inverse','state')):
    pools = defaultdict(list)
    for idx, frame in frames.items():
        if frame['split'] == split:
            pools['reconstruction'].append((INSTRUCTION, (idx,), frame['obs']))
    for family in label_families:
        for row in rows(data/f'{family}_{split}.jsonl.gz'):
            indices = tuple(v['row'] for v in row['inputs'])
            assert all(v['view']=='current' for v in row['inputs'])
            assert all(frames[i]['split']==split and frames[i]['trajectory_id']==row['trajectory_id'] for i in indices)
            assert frames[indices[-1]]['timestep']==row['timestep']
            if family == 'inverse':
                assert indices[0]+1 == indices[1] and row['answers']==[frames[indices[0]]['action']]
                indices = (indices[0], indices[1] + masked_successor_offset)
            pools[row['task']].append((row['prompt'], indices, row['answers'][0]))
    return pools


class MixedLoss:
    def __init__(self, decoder, states):
        self.dec = decoder
        self.states = states
        self.marker, = decoder.tok.encode('<|vision_pad|>',add_special_tokens=False)
        assert self.prompt_ids(INSTRUCTION,1) == decoder.ids

    @lru_cache(maxsize=8192)
    def prompt_ids(self, question, count):
        return self.dec.tok.apply_chat_template([dict(role='user',content=task_prompt(question,count))],
                    tokenize=True,add_generation_prompt=True,enable_thinking=False, return_dict=False)

    @lru_cache(maxsize=65536)
    def answer_ids(self, answer):
        return self.dec.tok.encode(answer,add_special_tokens=False)+[self.dec.tok.eos_token_id]

    def microbatches(self, batch):
        prepared = []
        for task,(prompt, indices, answer) in batch:
            ids = self.prompt_ids(prompt,len(indices))
            target = self.answer_ids(answer)
            prepared.append((task, indices, ids, target))
        prepared.sort(key=lambda x:len(x[2])+len(x[3]))
        group = []
        for example in prepared:
            width = len(example[2])+len(example[3])
            if group and (len(group)+1)*width > 1600:
                yield group
                group = []
            group.append(example)
        if group:
            yield group

    def losses(self, group):
        width = max(len(p)+len(t) for _,_,p,t in group)
        ids = torch.full((len(group),width),self.dec.tok.pad_token_id,dtype=torch.long)
        mask = torch.zeros_like(ids)
        target = torch.full_like(ids,-100)
        owners, columns, states = [], [], []
        for i,(_,indices,p,t) in enumerate(group):
            n = len(p)+len(t)
            ids[i,:n] = torch.tensor(p+t)
            mask[i,:n] = 1
            target[i,len(p):n] = torch.tensor(t)
            slots = [j for j,v in enumerate(p) if v==self.marker]
            assert len(slots)==len(indices)
            owners.extend([i]*len(slots))
            columns.extend(slots)
            states.extend(indices)
        device = self.states.device
        embeds = self.dec.llm.get_input_embeddings()(ids.to(device))
        embeds[owners,columns] = self.dec.adapter(self.states[states])[:,0].to(embeds.dtype)
        # Only answer positions contribute CE. Avoid materializing vocabulary logits for prompt/pad tokens.
        hidden = self.dec.llm.model(inputs_embeds=embeds,attention_mask=mask.to(device),use_cache=False).last_hidden_state
        labels = target[:,1:].to(device)
        valid = labels != -100
        logits = self.dec.llm.lm_head(hidden[:,:-1][valid])
        terms = F.cross_entropy(logits.float(),labels[valid],reduction='none')
        counts = valid.sum(1)
        return torch.segment_reduce(terms,'mean',lengths=counts)


@torch.no_grad()
def development(loss, panel):
    sums = defaultdict(list)
    for group in loss.microbatches(panel):
        for e,v in zip(group,loss.losses(group).tolist(),strict=True):
            sums[e[0]].append(v)
    return {k:float(np.mean(v)) for k,v in sums.items()}


def current_reconstruction(frames, states):
    indices = sorted(frames)
    z = states[indices]
    train = [i for i, key in enumerate(indices) if frames[key]['split'] == 'train']
    dev = [i for i, key in enumerate(indices) if frames[key]['split'] == 'dev']
    if not train or not dev:
        raise ValueError('Reconstruction requires both train and dev states')
    fit = z[train]
    return dict(z=z, states=[frames[i] for i in indices], mean=fit.mean(0),
                std=fit.std(0, unbiased=False), train_indices=train, eval_indices=dev)


def train(args):
    if args.steps <= 100:
        raise ValueError('Training must extend beyond the 100-update warmup')
    seed()
    state_only = getattr(args, 'observation_state', False)
    families = ('reconstruction','state') if state_only else FAMILIES
    label_families = ('state',) if state_only else ('inverse','state')
    manifest = json.loads((args.data/'manifest.json').read_text())
    views = json.loads((args.views/'manifest.json').read_text())
    assert views['dataset_manifest_sha256']==digest(args.data/'manifest.json')
    for name in ['frames.jsonl.gz',*(f'{f}_{s}.jsonl.gz' for f in label_families for s in ['train','dev'])]:
        assert digest(args.data/name)==manifest['sha256'][name]
    assert digest(args.views/'current.npy')==views['sha256']['current.npy']
    frames = {f['current']:f for f in rows(args.data/'frames.jsonl.gz') if f['split'] in ('train','dev')}
    train_games = {f['game'] for f in frames.values() if f['split']=='train'}
    assert train_games.isdisjoint(f['game'] for f in frames.values() if f['split']=='dev')
    states = torch.from_numpy(np.load(args.views/'current.npy'))
    qa = QA
    if state_only:
        qa = state_qa_tasks(manifest)
        if not args.qwen or not args.backbone or not args.full_reconstruction:
            raise ValueError('Observation/state training needs both pinned models and full reconstruction coverage')
        base = dict(qwen_path=str(args.qwen), backbone=str(args.backbone),
                    encoder_weights_sha256=views['encoder_weights_sha256'],
                    split_sha256=manifest['split_sha256'], features_sha256=views['sha256']['current.npy'])
        reconstruction = current_reconstruction(frames, states)
    elif getattr(args, 'qwen', None) is not None:
        if manifest.get('environment') != 'scienceworld':
            raise ValueError('--qwen without a reconstruction run requires a ScienceWorld bundle')
        qwen_config = json.loads((args.qwen/'config.json').read_text())
        if qwen_config.get('model_type') != 'qwen3' or qwen_config.get('hidden_size') != 2560:
            raise ValueError('Use the Qwen3-4B snapshot')
        base = dict(qwen_path=str(args.qwen.resolve()), backbone=views['backbone'],
                    encoder_weights_sha256=views['encoder_weights_sha256'],
                    split_sha256=manifest['split_sha256'], features_sha256=views['sha256']['current.npy'])
        reconstruction = current_reconstruction(frames, states)
        if args.family_qa:
            qa = tuple(manifest.get('family_qa') or (
                'conduct_evidence', 'thermal_reading', 'find_progress'))
            available = set(manifest.get('counts', {}).get('state_train', {}))
            missing = [task for task in qa if task not in available]
            if missing:
                raise ValueError(f'Family QA tasks missing from state bundle: {missing}')
        else:
            qa = tuple(manifest.get('state_qa', ('agent_location', 'holding')))
    else:
        base = json.loads((args.baseline/'run.json').read_text())
        assert views['encoder_weights_sha256']==base['encoder_weights_sha256']
        assert manifest['split_sha256']==base['split_sha256']
        assert digest(args.baseline/'features.pt')==base['features_sha256']
        reconstruction = torch.load(args.baseline/'features.pt',map_location='cpu',weights_only=True)
    args.run.mkdir(parents=True,exist_ok=True)
    config = dict(qwen_path=base['qwen_path'],backbone=base['backbone'],encoder_weights_sha256=base['encoder_weights_sha256'],
                  split_sha256=base['split_sha256'],state_manifest_sha256=digest(args.views/'manifest.json'),
                  dataset_manifest_sha256=views['dataset_manifest_sha256'],reconstruction_features_sha256=base['features_sha256'],
                  seed=42,steps=args.steps,batch_size=64,lr=.001,warmup=100,final_lr=.00001,
                  family_sampling='21 per family plus 1 rotating; state QA sampled uniformly by subtype',
                  initialization='fresh',source_sha256=digest(__file__),current_only=True)
    if state_only:
        config.update(families=list(families),qa_tasks=list(qa),family_sampling='32 observation and 32 state QA; uniform state subtype')
    masked_successor_offset = 0
    if getattr(args, 'masked_inverse_views', None) is not None:
        masked_meta = json.loads((args.masked_inverse_views/'manifest.json').read_text())
        path = args.masked_inverse_views/'masked_successor.npy'
        assert masked_meta['current_views_sha256'] == config['state_manifest_sha256']
        assert masked_meta['dataset_manifest_sha256'] == config['dataset_manifest_sha256']
        assert digest(path) == masked_meta['masked_successor_sha256']
        masked = torch.from_numpy(np.load(path))
        assert masked.shape == states.shape
        masked_successor_offset = len(states)
        states = torch.cat((states, masked))
        config['masked_inverse_views_sha256'] = digest(args.masked_inverse_views/'manifest.json')
    if args.full_reconstruction:
        config['reconstruction_sampling'] = 'shuffled complete epochs before repeats'
    transition_targets = getattr(args, 'transition_targets', False)
    forecast_views = getattr(args, 'one_step_views', None)
    observation_offset = 0
    if forecast_views is not None:
        meta = json.loads((forecast_views/'manifest.json').read_text())
        assert meta['state_manifest_sha256'] == config['state_manifest_sha256']
        assert meta['dataset_manifest_sha256'] == config['dataset_manifest_sha256']
        assert digest(forecast_views/'one_step.npy') == meta['one_step_sha256']
        forecasts = torch.from_numpy(np.load(forecast_views/'one_step.npy'))
        eligible = [i for i, frame in frames.items() if frame['timestep'] > 0]
        assert forecasts.shape == (views['views']['current'], states.shape[1])
        assert torch.isfinite(forecasts[eligible]).all()
        observation_offset = len(states)
        states = torch.cat((states, forecasts))
        config['one_step_manifest_sha256'] = digest(forecast_views/'manifest.json')
        config['dynamics_checkpoint_sha256'] = meta['dynamics_checkpoint_sha256']
    if transition_targets or forecast_views is not None:
        config['observation_training_input'] = 'one_step_forecast' if observation_offset else 'encoded_successor'
        config['observation_targets'] = 'successor observations of recorded transitions'
    if qa != QA:
        config.update(qa_tasks=list(qa))
        if 'context' in views:
            config['context'] = views['context']
    # current_only selects the current-state reconstruction panel in the shared evaluator.
    manifest_path = args.run/'run.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==config
    else:
        save(manifest_path,config)
    dec = Decoder(args.run,reconstruction)
    pools = load_pools(args.data,'train',frames,masked_successor_offset,label_families)
    dev = load_pools(args.data,'dev',frames,masked_successor_offset,label_families)
    if transition_targets or forecast_views is not None:
        for split_pool in (pools, dev):
            split_pool['reconstruction'] = [
                (prompt, (idx + observation_offset,), answer)
                for prompt, (idx,), answer in split_pool['reconstruction']
                if frames[idx]['timestep'] > 0
            ]
    panel_rng = random.Random(123)
    panel = [(k,x) for k,items in dev.items() for x in panel_rng.sample(items,64)]
    states = states.cuda()
    loss = MixedLoss(dec,states)
    opt = torch.optim.AdamW(dec.adapter.parameters(),lr=.001,weight_decay=.01)
    rng = random.Random(42)
    seen = Counter()
    start = 0
    checkpoint = args.run/'adapter.pt'
    if checkpoint.exists():
        cp = torch.load(checkpoint,weights_only=False,map_location='cpu')
        dec.adapter.load_state_dict(cp['adapter'])
        opt.load_state_dict(cp['optimizer'])
        seen.update(cp['seen'])
        rng.setstate(cp['rng'])
        start = cp['step']
    else:
        save(args.run/'dev_0000.json',development(loss,panel))
    versions = [p._version for p in dec.llm.parameters()]
    reconstruction_order = None
    if args.full_reconstruction:
        total = 32*args.steps if state_only else 21*args.steps+(args.steps+2)//3
        order = list(reconstruction_indices(len(pools['reconstruction']), total, 42))
        if len(set(order)) != len(pools['reconstruction']):
            raise ValueError('Increase --steps to cover every reconstruction frame')
        reconstruction_order = iter(order[seen['reconstruction']:])
        save(args.run/'reconstruction_coverage.json',dict(train_frames=len(pools['reconstruction']),
             draws=total,unique_frames=len(set(order)),repeated_draws=total-len(set(order))))
    for step in range(start,args.steps):
        batch = sample_batch(pools,rng,step,reconstruction_order,qa,families)
        lr = .001*(step+1)/100 if step<100 else 1e-5+(.001-1e-5)*.5*(1+math.cos(math.pi*(step-99)/(args.steps-100)))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.
        for group in loss.microbatches(batch):
            value = loss.losses(group).sum()/64
            value.backward()
            total += value.item()
        grad = torch.nn.utils.clip_grad_norm_(dec.adapter.parameters(),1.,error_if_nonfinite=True)
        assert grad>0
        opt.step()
        seen.update(task for task,_ in batch)
        if (step+1)%25==0 or step+1==args.steps:
            atomic_torch(checkpoint,dict(step=step+1,adapter=dec.adapter.state_dict(),optimizer=opt.state_dict(),
                                         rng=rng.getstate(),seen=dict(seen)))
            print(json.dumps(dict(step=step+1,loss=total,lr=lr,seen=dict(seen))),flush=True)
        if (step+1)%250==0 or step+1==args.steps:
            save(args.run/f'dev_{step+1:04}.json',development(loss,panel))
    assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in zip(dec.llm.parameters(),versions))
    assert sum(seen.values())==64*args.steps
    atomic_torch(args.run/'projection.pt',{k:v.cpu() for k,v in dec.adapter.state_dict().items()})
    evaluate(dec,args.steps,generate=True,controls=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observation-state',action='store_true',help='Train on equally weighted observation and state-QA families only.')
    p.add_argument('--backbone',type=Path,help='Pinned encoder snapshot for the ALFWorld observation/state bundle.')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    p.add_argument('--qwen',type=Path,help='Qwen3-4B snapshot for a prepared ScienceWorld bundle')
    p.add_argument('--family-qa',action='store_true',
                   help='Use ScienceWorld Conduct/Thermal/Find yes-no QA instead of room/holding')
    p.add_argument('--data',type=Path,default=ROOT/'data/decoder_tasks/alfworld')
    p.add_argument('--views',type=Path,default=ROOT/'runs/decoder_tasks/views')
    p.add_argument('--masked-inverse-views',type=Path,help='Use observed successors with the preceding command omitted for inverse-action examples.')
    observation = p.add_mutually_exclusive_group()
    observation.add_argument('--one-step-views',type=Path,help='Decode successor observations from frozen one-step dynamics forecasts.')
    observation.add_argument('--transition-targets',action='store_true',help='Use the same successor targets with observed encoded states as a control.')
    p.add_argument('--run',type=Path,default=ROOT/'runs/modernbert_mixed_decoder')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--full-reconstruction',action='store_true',help='Cover every reconstruction frame before repeating any')
    train(p.parse_args())
