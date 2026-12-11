"""Read open-loop transcripts with the frozen projection and LLM for that environment."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from decoder_task_io import rows
from evaluate_decoder_rollouts import decode_batch, load, test_frames
from evaluate_scienceworld_phase_decoder import test_tasks
from generative_alfworld import BASE, ROOT, run_config
from observation_decoder import StateToken, seed
from probe_scienceworld import encode
from data.tokenizer_utils import build_history_string
from models.text_jepa import TextJEPA
from state_probe_common import digest, save


def generated_history(trace, start, observations):
    """Real prefix through start, followed by generated feedback and the supplied actions."""
    end = start + len(observations)
    assert 0 <= start <= end < len(trace)
    feedback = [f['obs'] for f in trace[:start+1]] + observations
    return [dict(obs=o, action=trace[i]['action'] if i < end else None) for i,o in enumerate(feedback)]


def write_rows(path, records):
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt', compresslevel=5) as stream:
        for record in records:
            stream.write(json.dumps(record)+'\n')
    tmp.replace(path)


@torch.inference_mode()
def read(args):
    seed()
    bundle, run, out = args.bundle, args.forecasts, args.out
    model_recipe = load(args.wm/'run.json')
    decoder_recipe = load(args.decoder/'run.json')
    prior = load(args.reference/'provenance.json')
    forecast = load(run/'config.json')
    complete = load(run/'complete.json')
    dataset_hash = digest(bundle/'manifest.json')
    assert forecast['split']=='test' and forecast['horizon']==complete['horizons']==10
    data = load(bundle/'manifest.json')
    babyai = data.get('environment') == 'babyai'
    views_dir = args.views or bundle/'views'
    views = load(views_dir/'manifest.json')
    backbone = model_recipe['backbone']
    if babyai:
        from prepare_portable_training_babyai import frozen_backbone
        backbone = frozen_backbone(model_recipe)
        assert dataset_hash == prior['dataset_sha256'] == views['dataset_manifest_sha256']
        assert decoder_recipe['split_sha256'] == data['split_sha256'] == digest(bundle/'split.json')
        assert digest(views_dir/'manifest.json') == prior['state_manifest_sha256']
        context = int(load(args.wm/'config.yaml')['max_history_tokens']) + 2
    else:
        assert dataset_hash == prior['dataset_manifest_sha256']
        assert decoder_recipe['split_sha256']==model_recipe['split_sha256']==digest(args.wm/'split.json')
        assert digest(views_dir/'manifest.json')==prior['views_sha256']
        context = views['context']
    assert dataset_hash==forecast['dataset']==decoder_recipe['dataset_manifest_sha256']
    assert digest(args.decoder/'projection.pt')==prior['projection_sha256']
    assert digest(views_dir/'current.npy')==views['sha256']['current.npy']
    assert digest(Path(backbone)/'model.safetensors')==views['encoder_weights_sha256']
    assert BASE.name==prior['qwen_snapshot']
    assert digest(Path(backbone)/'tokenizer.json')==views['tokenizer_sha256']
    for filename in ('frames.jsonl.gz','state_test.jsonl.gz','inverse_test.jsonl.gz'):
        assert digest(bundle/filename)==data['sha256'][filename]
    traces = test_frames(bundle)
    questions = test_tasks(bundle,traces)
    assert set(traces)==set(forecast['trajectory_ids']) and len(traces)==prior['games' if babyai else 'test_trajectories']
    run_config(out, dict(reference_sha256=digest(args.reference/'provenance.json'),forecasts_sha256=digest(run/'complete.json'),
                         forecast_config_sha256=digest(run/'config.json'),projection_sha256=prior['projection_sha256'],
                         dataset_manifest_sha256=dataset_hash, source=digest(__file__), batch_size=args.batch_size,
                         encoder_batch_size=args.encoder_batch, shared_decode_sha256=digest(Path(__file__).with_name('evaluate_decoder_rollouts.py'))))
    encoder = TextJEPA(model_name=backbone, **model_recipe['model']).cuda().eval().encoders
    tokenizer = AutoTokenizer.from_pretrained(backbone,local_files_only=True)
    budget = context-tokenizer.num_special_tokens_to_add(pair=False)
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True,padding_side='left')
    qwen = AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True).cuda().eval()
    weights = torch.load(args.decoder/'projection.pt',map_location='cpu',weights_only=True)
    adapter = StateToken(weights['mean'],weights['std']).cuda().eval()
    adapter.load_state_dict(weights)
    marker, = tok.encode('<|vision_pad|>',add_special_tokens=False)
    current = np.load(views_dir/'current.npy',mmap_mode='r')
    states = {f['current']: torch.tensor(current[f['current']]) for trace in traces.values() for f in trace}
    paths = defaultdict(list)
    previous = {(tid,s):f['current'] for tid,trace in traces.items() for s,f in enumerate(trace)}
    decoded, prompt_ids = {}, {}
    for h in range(1,11):
        source = run/f'horizon_{h:02d}.jsonl.gz'
        assert digest(source)==complete['files'][source.name]
        endpoints, new, jobs = {}, {}, defaultdict(dict)
        records=[]
        for row in rows(source):
            tid,s,t = (row[k] for k in ('trajectory_id','start','end'))
            key = tid,s
            assert key not in endpoints and t-s==row['horizon']==h and len(paths[key])==h-1
            trace = traces[tid]
            paths[key].append(row['prediction'])
            steps = generated_history(trace,s,paths[key])
            history = build_history_string(trace[0]['goal'],steps,budget,tokenizer)
            state_id = hashlib.sha256(history.encode()).hexdigest()
            if state_id not in states:
                new[state_id]=history
            endpoints[key]=state_id
            for q in questions[tid,t]:
                inverse=q['task']=='inverse'
                pair=(previous[key],state_id) if inverse else (state_id,)
                job=q['prompt'],pair
                jobs[q['task']][job]=None
                record=dict(trajectory_id=tid,start=s,end=t,task=q['task'],job=job)
                if inverse and not babyai:
                    single=q['prompt'],(state_id,)
                    jobs[q['task']][single]=None
                    record['single']=single
                records.append(record)
        assert len(endpoints)==sum(max(0,len(trace)-h) for trace in traces.values())
        previous=endpoints
        if new:
            vector=encode(list(new.values()),tokenizer,encoder.encode_observation,context,args.encoder_batch,'cuda')
            states.update(zip(new,torch.from_numpy(vector),strict=True))
        target=out/source.name
        if target.exists():
            # Recover the same deterministic answer cache on restart.
            for ref,saved in zip(records,rows(target),strict=True):
                assert all(ref[k]==saved[k] for k in ('trajectory_id','start','end','task'))
                decoded[ref['job']]=saved['prediction']
                if 'single' in ref:
                    decoded[ref['single']]=saved['successor_only']
        else:
            for group in jobs.values():
                pending = [k for k in group if k not in decoded]
                for i in range(0,len(pending),args.batch_size):
                    batch=pending[i:i+args.batch_size]
                    for k,(text,terminated) in decode_batch(batch,states,tok,qwen,adapter,marker,prompt_ids,prior['qa_token_cap'],False):
                        decoded[k]=dict(text=text,terminated=terminated)
            for r in records:
                r['prediction']=decoded[r.pop('job')]
                if 'single' in r:
                    r['successor_only']=decoded[r.pop('single')]
            write_rows(target,records)
        print(f'Horizon {h}: {len(endpoints)} windows, {len(records)} questions, {len(new)} new histories',flush=True)
    save(out/'complete.json', {p.name:digest(p) for p in sorted(out.glob('horizon_*.jsonl.gz'))})


if __name__=='__main__':
    phase=ROOT/'runs/scienceworld_phase'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=phase/'decoder_bundle')
    p.add_argument('--views',type=Path,help='Directory containing the frozen current-state table')
    p.add_argument('--forecasts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--wm',type=Path,default=phase/'wm')
    p.add_argument('--decoder',type=Path,default=phase/'mixed_decoder_3k')
    p.add_argument('--reference',type=Path,default=ROOT/'results/scienceworld/text-jepa/phase_change/decoder')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--encoder-batch',type=int,default=8)
    read(p.parse_args())
