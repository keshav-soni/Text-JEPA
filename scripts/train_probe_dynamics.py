"""Reconstruct/verify step zero, cache shared-backbone features, fit frozen readouts."""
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
from train_state_probes import make_examples,fit_and_score,fit_linear


def event(run,stage,**values):
    row=dict(stage=stage,**values)
    save(run/'progress.json',row)
    print(json.dumps(row),flush=True)


def reconstruct_initial(run,manifest,tokenizer):
    """Repeat the original model construction and compare recorded pre-update diagnostics."""
    prior=json.loads((Path(manifest['prior_run'])/'run.json').read_text())
    paths=[Path(c['training_run']) for c in prior['candidates'].values()]
    for reference in manifest['initialization_references'].values():
        path=Path(reference['training_run'])
        for name,field in [('config.yaml','config_sha256'),('baseline.json','baseline_sha256'),('selection.json','selection_sha256')]:
            assert digest(path/name)==reference[field]
    configurations=[json.loads((path/'config.yaml').read_text()) for path in paths]
    assert all(config['model']==configurations[0]['model'] and config['seed']==42 for config in configurations)
    references=[json.loads((path/'baseline.json').read_text()) for path in paths]
    assert all(reference==references[0] for reference in references)
    original=paths[0]
    pool=torch.load(original/'dataset_cache.pt',map_location='cpu',weights_only=False)
    selections=[json.loads((path/'selection.json').read_text()) for path in paths]
    assert all(selection['probe_indices_in_training_pool']==selections[0]['probe_indices_in_training_pool'] for selection in selections)
    indices=selections[0]['probe_indices_in_training_pool']
    collator=TextJEPACollator(tokenizer,max_obs_length=512,max_action_length=32)
    batches=[collator([pool[i] for i in indices[offset:offset+32]]) for offset in (0,32)]
    # The frozen training script seeds before data construction; that construction uses no torch RNG.
    training.set_seed(42)
    model=TextJEPA(model_name=manifest['backbone'],**configurations[0]['model']).to('cuda').eval()
    evaluation.tqdm=lambda iterator,**kwargs:iterator
    diagnostics=evaluation.run_diagnostics(model,batches,3,torch.device('cuda'))
    actual=dict(latent_avg_std=diagnostics['latent_avg_std'],latent_min_std=diagnostics['latent_min_std'],
                latent_mean_norm=diagnostics['latent_mean_norm'],effective_rank=diagnostics['latent_effective_rank'],
                model_mse_per_step=[v/64 for v in diagnostics['model_mse_per_step']],
                identity_mse_per_step=[v/64 for v in diagnostics['identity_mse_per_step']])
    for key,value in actual.items():
        np.testing.assert_allclose(value,references[0][key],rtol=5e-4,atol=1e-7,
                                   err_msg=f'Seed-zero reconstruction differs from original initialization: {key}')
    path=run/'reconstructed_initial.pt'
    weights={name:value.detach().cpu() for name,value in model.encoders.obs_head.state_dict().items()}
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=False)
        assert all(torch.equal(value,old['observation'][name]) for name,value in weights.items())
    else:
        temporary=path.with_suffix('.tmp')
        torch.save(dict(observation=weights,completed_updates=0,seed=42,reconstructed=True),temporary)
        temporary.replace(path)
    save(run/'initialization_validation.json',dict(verified=True,reconstructed=True,seed=42,
        description='random observation head on frozen pretrained RoBERTa, default saved BatchNorm statistics',
        actual=actual,original_reference=references[0],rtol=5e-4,atol=1e-7,
        identical_initialization_for_sigreg_weights=[10,25,50],weights_sha256=digest(path),
        reference_paths=[str(path/'baseline.json') for path in paths]))
    del pool,batches
    return model


def extract_features(run,manifest,preflight):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('Use a monitored GPU allocation')
    prior=Path(manifest['prior_run'])
    assert digest(prior/'split.json')==manifest['split_sha256']
    assert digest(prior/'labelled_trajectories.jsonl')==manifest['labelled_sha256']
    tokenizer=AutoTokenizer.from_pretrained(manifest['backbone'],local_files_only=True)
    model=reconstruct_initial(run,manifest,tokenizer)
    heads={'shared_init_step_000000':model.encoders.obs_head}
    for key,candidate in manifest['new_points'].items():
        if candidate['encoder_updates']==0:continue
        assert digest(candidate['checkpoint'])==candidate['checkpoint_sha256']
        checkpoint=torch.load(candidate['checkpoint'],map_location='cpu',weights_only=False)
        assert checkpoint['completed_updates']==candidate['encoder_updates']
        assert checkpoint['dataset_sha256']==manifest['dataset_sha256']
        head=copy.deepcopy(model.encoders.obs_head)
        head.load_state_dict(checkpoint['modules']['observation'],strict=True)
        heads[key]=head.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    for head in heads.values():
        for parameter in head.parameters():parameter.requires_grad_(False)
        assert not head.training and not head.bn.training
    episodes=records(prior/'labelled_trajectories.jsonl')
    split=json.loads((prior/'split.json').read_text())
    examples,histories=make_examples(episodes,split['assignment'],tokenizer)
    expected=records(prior/'features/examples.jsonl')
    assert examples==expected,'History inputs or row identities changed'
    cache=run/'features';cache.mkdir(exist_ok=True)
    metadata=cache/'examples.jsonl'
    if not metadata.exists():metadata.write_text(''.join(json.dumps(row)+'\n' for row in examples))
    assert digest(metadata)==manifest['examples_sha256']
    anchors={}
    if preflight:
        old_manifest=json.loads((prior/'run.json').read_text())
        for key,candidate in old_manifest['candidates'].items():
            checkpoint=torch.load(candidate['checkpoint'],map_location='cpu',weights_only=False)
            head=copy.deepcopy(model.encoders.obs_head)
            head.load_state_dict(checkpoint['modules']['observation']);anchors[key]=head.eval()
    torch.cuda.reset_peak_memory_stats()
    start_time=time.monotonic();shard_size=512
    starts=list(range(0,len(examples),shard_size))[:1] if preflight else range(0,len(examples),shard_size)
    for start in starts:
        stop=min(start+shard_size,len(examples));path=cache/f'{start:06d}_{stop:06d}.npz'
        if path.exists() and not preflight:
            with np.load(path) as values:
                assert set(values.files)==set(heads)
                assert all(values[key].shape==(stop-start,64) and np.isfinite(values[key]).all() for key in heads)
            continue
        arrays={key:[] for key in heads};checks={key:[] for key in anchors}
        with torch.inference_mode():
            for offset in range(start,stop,32):
                batch=tokenizer(histories[offset:min(offset+32,stop)],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                features=model.encoders.extract_features(batch['input_ids'],batch['attention_mask'])
                for key,head in heads.items():
                    z=head(features,batch['attention_mask']);assert torch.isfinite(z).all()
                    arrays[key].append(z.cpu().numpy())
                for key,head in anchors.items():checks[key].append(head(features,batch['attention_mask']).cpu().numpy())
        if anchors:
            with np.load(prior/'features'/path.name) as old:
                for key,pieces in checks.items():np.testing.assert_allclose(np.concatenate(pieces),old[key],rtol=1e-4,atol=1e-5)
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez(stream,**{key:np.concatenate(pieces) for key,pieces in arrays.items()})
        temporary.replace(path)
        event(run,'features',completed_frames=stop,total_frames=len(examples),unique_heads=len(heads),elapsed_seconds=time.monotonic()-start_time)
    complete=not preflight
    summary=dict(complete=complete,examples=len(examples),candidates=list(heads),
        examples_sha256=digest(metadata),shards={p.name:digest(p) for p in sorted(cache.glob('*.npz'))},
        extraction_seconds=time.monotonic()-start_time,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        gpu=torch.cuda.get_device_name(),batch_size=32,encoder_eval_mode=True,backbone_reused_across_candidates=True,
        preflight_shard_reused_in_production=not preflight)
    save(cache/('preflight_summary.json' if preflight else 'summary.json'),summary)
    return examples,cache


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args();run=args.run_dir.resolve();manifest=json.loads((run/'run.json').read_text())
    examples,cache=extract_features(run,manifest,args.preflight)
    if args.preflight:
        x=np.array([[a,b] for a in [-2.,-1.,1.,2.] for b in [-2.,-1.,1.,2.]])
        w,b,_,_=fit_linear(x,x>0,2,max_iterations=80)
        np.testing.assert_array_equal(x@w.T+b>=0,x>0)
        save(run/'preflight.json',dict(complete=True,step_zero_verified=True,shared_initialization=True,
            frozen_checkpoint_heads=10,first_512_features_cached=True,original_final_features_match=True,
            multilabel_readout_smoke_passed=True))
        return
    for key,candidate in manifest['new_points'].items():
        point=run/'points'/key;point.mkdir(parents=True,exist_ok=True)
        if (point/'summary.json').exists():
            assert json.loads((point/'summary.json').read_text())['complete'];continue
        save(point/'run.json',dict(seed=42,candidates={key:candidate},dataset_sha256=manifest['dataset_sha256']))
        fit_and_score(point,cache)
        event(run,'point_complete',point=key,encoder_updates=candidate['encoder_updates'])
    save(run/'summary.json',dict(complete=True,new_unique_points=10,reused_final_points=3,
        shared_step_zero_configs=3,displayed_points=15,encoder_updates=[0,100,300,600,1000],
        sigreg_weights=[10,25,50],fit_frames=sum(row['split']=='probe_train' for row in examples),
        eval_frames=sum(row['split']=='probe_eval' for row in examples),official_validation_test_used=False))
    event(run,'training_dynamics_complete',displayed_points=15)


if __name__=='__main__':main()
