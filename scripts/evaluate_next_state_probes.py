"""Frozen one-step world-model prediction, reusing every existing state-readout probe."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data.tokenizer_utils import build_history_string
from state_probe_common import digest,records,save
from state_probe_metrics import binary_metrics
from train_probe_dynamics import reconstruct_initial
from next_state_probe_common import (TARGETS,METHODS,align_transitions,load_state_features,
    load_readout,readout_logits,target_matrix,numpy_transition)


def event(run,stage,**values):
    row=dict(stage=stage,**values);save(run/'progress.json',row);print(json.dumps(row),flush=True)


def score_point(transitions,examples,z,z_hat,point):
    current=np.array([row['current_index'] for row in transitions]);target=np.array([row['target_index'] for row in transitions])
    fitting=np.array([row['split']=='probe_train' for row in transitions]);scores=[];logits={}
    for name in TARGETS:
        probe=load_readout(point,name);vocabulary=probe['vocabulary'].tolist()
        y=target_matrix(examples,name,vocabulary)[target]
        changed=np.array([row['holding_changed' if name=='holding_anything' else 'location_changed'] for row in transitions])
        features=dict(predicted_next=z_hat,encoded_next=z[target],latent_persistence=z[current])
        for method,features in features.items():
            raw=readout_logits(features,probe);predicted=raw>=0
            if method=='predicted_next':logits[name]=raw
            for split,mask in [('probe_train',fitting),('probe_eval',~fitting),
                               ('probe_train_changed',fitting&changed),('probe_eval_changed',~fitting&changed)]:
                scores.append(dict(probe=name,method=method,split=split,scope='original_training_trajectory_transitions',
                    vocabulary=vocabulary,**binary_metrics(y[mask],predicted[mask])))
    return scores,logits


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args();run=args.run_dir.resolve()
    m=json.loads((run/'run.json').read_text());prior=Path(m['prior_run'])
    assert torch.cuda.is_available();torch.set_num_threads(4)
    for path,sha in m['input_sha256'].items():assert digest(path)==sha
    episodes=records(prior/'labelled_trajectories.jsonl');examples=records(prior/'features/examples.jsonl')
    transitions,actions=align_transitions(episodes,examples)
    payload=''.join(json.dumps(row)+'\n' for row in transitions)
    if (run/'transitions.jsonl').exists():assert (run/'transitions.jsonl').read_text()==payload
    else:(run/'transitions.jsonl').write_text(payload)
    save(run/'transition_summary.json',dict(transitions=len(transitions),states=len(examples),unique_actions=len(actions),
        split_counts=dict(Counter(row['split'] for row in transitions)),
        changed_counts={split:{kind:sum(row[kind] for row in transitions if row['split']==split)
            for kind in ['holding_changed','location_changed']} for split in ['probe_train','probe_eval']},
        label_time='state t+1, after executing saved action t',terminal_targets_included=True,real_noops_included=True))
    tokenizer=AutoTokenizer.from_pretrained(m['backbone'],local_files_only=True)
    # This helper and its training/model imports are copied from the original frozen study.
    model=reconstruct_initial(run,m,tokenizer)
    old_initial=torch.load(Path(m['original_dynamics'])/'reconstructed_initial.pt',map_location='cpu',weights_only=False)
    assert all(torch.equal(value.cpu(),old_initial['observation'][key]) for key,value in model.encoders.obs_head.state_dict().items())
    initial={name:{key:value.detach().cpu().clone() for key,value in module.state_dict().items()}
             for name,module in [('observation',model.encoders.obs_head),('action',model.encoders.action_head),('predictor',model.predictor)]}
    if not (run/'reconstructed_initial_full.pt').exists():torch.save(dict(modules=initial,seed=42,reconstructed=True),run/'reconstructed_initial_full.pt')
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.eval()
    action_path=run/'action_backbone_features.npz'
    if action_path.exists():
        with np.load(action_path) as saved:
            assert saved['actions'].tolist()==actions
            action_features=torch.from_numpy(saved['features']).to('cuda');action_mask=torch.from_numpy(saved['mask']).to('cuda')
    else:
        pieces=[];masks=[]
        with torch.inference_mode():
            for start in range(0,len(actions),64):
                batch=tokenizer(actions[start:start+64],padding='max_length',truncation=True,max_length=32,return_tensors='pt').to('cuda')
                pieces.append(model.encoders.extract_features(batch['input_ids'],batch['attention_mask']).cpu().numpy())
                masks.append(batch['attention_mask'].cpu().numpy())
        features=np.concatenate(pieces);mask=np.concatenate(masks)
        temporary=action_path.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez(stream,features=features,mask=mask,actions=np.array(actions))
        temporary.replace(action_path)
        action_features=torch.from_numpy(features).to('cuda');action_mask=torch.from_numpy(mask).to('cuda')
    # Validate all frozen feature/probe sources once before evaluating any checkpoint.
    for path,sha in m['source_artifact_sha256'].items():assert digest(path)==sha
    current=np.array([row['current_index'] for row in transitions]);action_indices=np.array([row['action_index'] for row in transitions])
    predictions=run/'predictions';predictions.mkdir(exist_ok=True)
    start_time=time.monotonic();torch.cuda.reset_peak_memory_stats();max_neural_error=0.
    for key,point in m['points'].items():
        final=predictions/(key+'.npz');score_path=predictions/(key+'_scores.json')
        if key in m.get('reused_points', []):
            # Reused predictions/weights may be read-only links to another run.
            # Never rewrite their exported weights, including during preflight.
            assert final.is_file() and score_path.is_file()
            assert json.loads(score_path.read_text())['complete']
            continue
        if final.exists() and score_path.exists() and not args.preflight:
            assert json.loads(score_path.read_text())['complete'];continue
        if point['encoder_optimizer_step']==0:state=initial
        else:
            assert digest(point['checkpoint'])==point['checkpoint_sha256']
            checkpoint=torch.load(point['checkpoint'],map_location='cpu',weights_only=False)
            assert checkpoint['completed_updates']==point['encoder_optimizer_step'] and checkpoint['dataset_sha256']==point['training_dataset_sha256']
            state=checkpoint['modules']
        for name,module in [('observation',model.encoders.obs_head),('action',model.encoders.action_head),('predictor',model.predictor)]:
            module.load_state_dict(state[name],strict=True)
        model.eval();z=load_state_features(point)
        with torch.inference_mode():
            encoded_actions=model.encoders.action_head(action_features,action_mask)
        weights={f'{kind}{layer}':getattr(model.predictor.net[layer],'weight' if kind=='w' else 'bias').detach().cpu().numpy()
                 for layer in [0,2,4] for kind in ['w','b']}
        np.savez(predictions/(key+'_transition_weights.npz'),**weights,action_latents=encoded_actions.cpu().numpy())
        count=min(512,len(transitions)) if args.preflight else len(transitions)
        output=np.empty((count,64),dtype=np.float32);offset=0
        prefix=predictions/(key+'_preflight.npz')
        if not args.preflight and prefix.exists():
            with np.load(prefix) as saved:offset=len(saved['z_hat']);output[:offset]=saved['z_hat']
        with torch.inference_mode():
            for start in range(offset,count,1024):
                stop=min(start+1024,count)
                z_t=torch.from_numpy(z[current[start:stop]]).to('cuda')
                a_t=encoded_actions[torch.from_numpy(action_indices[start:stop]).to('cuda')]
                output[start:stop]=model.predictor(z_t,a_t).cpu().numpy()
        assert np.isfinite(output).all()
        # Independently recompute a fixed sample with NumPy/erf, using exported frozen weights.
        checked=np.unique(np.linspace(0,count-1,min(64,count)).astype(int))
        numpy_output=numpy_transition(z[current[checked]],encoded_actions.cpu().numpy()[action_indices[checked]],weights)
        error=float(np.max(np.abs(numpy_output-output[checked])));max_neural_error=max(max_neural_error,error)
        np.testing.assert_allclose(output[checked],numpy_output,rtol=1e-4,atol=1e-4)
        if args.preflight:
            # Check action pooling and source observation encoding through the full model API.
            selected=[0,1,2]
            direct=tokenizer([actions[i] for i in selected],padding=True,truncation=True,max_length=32,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                a=model.encoders.encode_action(direct['input_ids'],direct['attention_mask']).cpu().numpy()
            np.testing.assert_allclose(a,encoded_actions[selected].cpu().numpy(),rtol=1e-4,atol=1e-5)
            ep=episodes[0];hist=build_history_string(ep['task_desc'],[dict(obs=ep['steps'][0]['obs'],action=None)],510,tokenizer)
            batch=tokenizer([hist],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            with torch.inference_mode():direct_z=model.encoders.encode_observation(batch['input_ids'],batch['attention_mask']).cpu().numpy()[0]
            np.testing.assert_allclose(direct_z,z[current[0]],rtol=1e-4,atol=1e-5)
            with prefix.open('wb') as stream:np.savez(stream,z_hat=output)
        else:
            scores,logits=score_point(transitions,examples,z,output,point)
            temporary=final.with_suffix('.tmp')
            with temporary.open('wb') as stream:np.savez(stream,z_hat=output,**{key+'_logits':value for key,value in logits.items()})
            temporary.replace(final)
            save(score_path,dict(complete=True,point_id=key,scores=scores,predictions_sha256=digest(final),
                weights_sha256=digest(predictions/(key+'_transition_weights.npz')),numpy_transition_max_abs_error=error,
                frozen_probe_sha256={target:digest(Path(point['probe_dir'])/(point['probe_candidate']+'__'+target+'.npz')) for target in TARGETS}))
        event(run,'checkpoint_evaluated',point=key,transitions=count,numpy_transition_max_abs_error=error)
    save(run/('preflight.json' if args.preflight else 'summary.json'),dict(complete=True,unique_points=len(m['points']),
        displayed_points=sum(len(curve['points']) for curve in m['curves'].values()),
        transitions=len(transitions),methods=list(METHODS),
        encoder_updates=sorted({int(step) for curve in m['curves'].values() for step in curve['points']}),
        probe_training_performed=False,encoder_training_performed=False,numpy_transition_max_abs_error=max_neural_error,
        action_backbone_features_sha256=digest(action_path),elapsed_seconds=time.monotonic()-start_time,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,gpu=torch.cuda.get_device_name(),
        preflight_prefix_reused=not args.preflight))


if __name__=='__main__':main()
