"""Fit only expanded-encoder checkpoint readouts, reusing validated initial/final points."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data.dataset import TextJEPACollator
from models.text_jepa import TextJEPA
import train as training
import evaluate as evaluation
from state_probe_common import digest,records,save
from train_state_probes import make_examples,fit_and_score


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args();run=args.run_dir.resolve()
    m=json.loads((run/'run.json').read_text());prior=Path(m['prior_run']);old=Path(m['prior_dynamics']);trained=Path(m['training_run'])
    assert torch.cuda.is_available();torch.set_num_threads(4)
    for path,sha in m['reused_sha256'].items():assert digest(path)==sha
    tokenizer=AutoTokenizer.from_pretrained(m['backbone'],local_files_only=True)
    config=json.loads((trained/'config.yaml').read_text());selection=json.loads((trained/'selection.json').read_text())
    pool=torch.load(trained/'dataset_cache.pt',map_location='cpu',weights_only=False)
    collator=TextJEPACollator(tokenizer,max_obs_length=512,max_action_length=32)
    indices=selection['probe_indices_in_training_pool']
    batches=[collator([pool[i] for i in indices[start:start+32]]) for start in [0,32]]
    training.set_seed(42)
    model=TextJEPA(model_name=m['backbone'],**config['model']).to('cuda').eval()
    saved_initial=torch.load(old/'reconstructed_initial.pt',map_location='cpu',weights_only=False)
    assert all(torch.equal(v.cpu(),saved_initial['observation'][k]) for k,v in model.encoders.obs_head.state_dict().items())
    evaluation.tqdm=lambda iterator,**kwargs:iterator
    diagnostic=evaluation.run_diagnostics(model,batches,3,torch.device('cuda'))
    reference=json.loads((trained/'baseline.json').read_text())
    actual=dict(latent_avg_std=diagnostic['latent_avg_std'],latent_min_std=diagnostic['latent_min_std'],
        latent_mean_norm=diagnostic['latent_mean_norm'],effective_rank=diagnostic['latent_effective_rank'],
        model_mse_per_step=[v/64 for v in diagnostic['model_mse_per_step']],
        identity_mse_per_step=[v/64 for v in diagnostic['identity_mse_per_step']])
    for key,value in actual.items():np.testing.assert_allclose(value,reference[key],rtol=5e-4,atol=1e-7)
    save(run/'initialization_validation.json',dict(verified=True,existing_step_zero_weights_equal=True,
        expanded_original_diagnostics_match=True,actual=actual,reference=reference,
        reused_initial_weights_sha256=digest(old/'reconstructed_initial.pt'),rtol=5e-4,atol=1e-7))
    del pool,batches
    heads={}
    for key,point in m['new_points'].items():
        assert digest(point['checkpoint'])==point['checkpoint_sha256']
        state=torch.load(point['checkpoint'],map_location='cpu',weights_only=False)
        assert state['completed_updates']==point['encoder_updates'] and state['dataset_sha256']==m['training_dataset_sha256']
        head=copy.deepcopy(model.encoders.obs_head);head.load_state_dict(state['modules']['observation']);heads[key]=head.eval()
    anchors={}
    if args.preflight:
        # Validate the reused step-zero and expanded step-1000 features on identical inputs.
        anchors['shared_init_step_000000']=model.encoders.obs_head
        final=torch.load(m['candidates']['expanded_sigreg_50']['checkpoint'],map_location='cpu',weights_only=False)
        head=copy.deepcopy(model.encoders.obs_head);head.load_state_dict(final['modules']['observation']);anchors['expanded_sigreg_50']=head.eval()
    for component in [model,*heads.values(),*anchors.values()]:
        for parameter in component.parameters():parameter.requires_grad_(False)
    examples,histories=make_examples(records(run/'labelled_trajectories.jsonl'),json.loads((run/'split.json').read_text())['assignment'],tokenizer)
    assert examples==records(prior/'features/examples.jsonl')
    cache=run/'features';cache.mkdir(exist_ok=True);metadata=cache/'examples.jsonl'
    text=''.join(json.dumps(row)+'\n' for row in examples)
    if metadata.exists():assert metadata.read_text()==text
    else:metadata.write_text(text)
    assert digest(metadata)==m['reference_examples_sha256']
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    starts=[0] if args.preflight else range(0,len(examples),512)
    for start in starts:
        end=min(start+512,len(examples));path=cache/f'{start:06d}_{end:06d}.npz'
        if path.exists() and not args.preflight:
            with np.load(path) as values:assert set(values.files)==set(heads) and all(values[k].shape==(end-start,64) for k in heads)
            continue
        arrays={key:[] for key in heads};checks={key:[] for key in anchors}
        with torch.inference_mode():
            for offset in range(start,end,32):
                batch=tokenizer(histories[offset:min(offset+32,end)],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                tokens=model.encoders.extract_features(batch['input_ids'],batch['attention_mask'])
                for key,head in heads.items():
                    z=head(tokens,batch['attention_mask']);assert torch.isfinite(z).all();arrays[key].append(z.cpu().numpy())
                for key,head in anchors.items():checks[key].append(head(tokens,batch['attention_mask']).cpu().numpy())
        for key,values in checks.items():
            source=old if key.startswith('shared') else Path(m['final_probe_run'])
            with np.load(source/'features'/path.name) as expected:np.testing.assert_allclose(np.concatenate(values),expected[key],rtol=1e-4,atol=1e-5)
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez(stream,**{key:np.concatenate(values) for key,values in arrays.items()})
        temporary.replace(path)
        progress=dict(stage='features',completed_frames=end,total_frames=len(examples),elapsed_seconds=time.monotonic()-started)
        save(run/'progress.json',progress);print(json.dumps(progress),flush=True)
    feature=dict(complete=not args.preflight,examples=len(examples),candidates=list(heads),examples_sha256=digest(metadata),
        shards={p.name:digest(p) for p in sorted(cache.glob('*.npz'))},extraction_seconds=time.monotonic()-started,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,gpu=torch.cuda.get_device_name(),batch_size=32,
        encoder_eval_mode=True,backbone_reused_across_candidates=True)
    save(cache/('preflight_summary.json' if args.preflight else 'summary.json'),feature)
    if args.preflight:
        save(run/'preflight.json',dict(complete=True,initialization_verified=True,initial_and_final_features_reproduced=True,
            new_checkpoint_heads=len(heads),common_first_512_inputs_verified=True,first_shard_reused=True));return
    for key,point in m['new_points'].items():
        out=run/'points'/key;out.mkdir(parents=True,exist_ok=True)
        if (out/'summary.json').exists():assert json.loads((out/'summary.json').read_text())['complete'];continue
        save(out/'run.json',dict(seed=42,candidates={key:point},dataset_sha256=m['dataset_sha256']))
        fit_and_score(out,cache)
        print(json.dumps(dict(stage='point_complete',point=key)),flush=True)
    save(run/'summary.json',dict(complete=True,newly_fitted_points=len(m['new_points']),reused_initial_points=1,
        reused_final_points=int(not any(p['encoder_updates']==m.get('training_updates',1000) for p in m['new_points'].values())),
        steps=sorted({0,*[p['encoder_updates'] for p in m['new_points'].values()]}),
        official_validation_test_used=False,world_model_training_performed=False))


if __name__=='__main__':main()
