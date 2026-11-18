"""Cache frozen encoder features, fit linear probes, and score a fixed episode split."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.tokenizer_utils import build_history_string
from models.encoders import TextJEPAEncoders
from state_probe_common import digest, records, save
from state_probe_metrics import binary_metrics


def make_examples(episodes, assignment, tokenizer, max_history_tokens=510, context=512):
    examples, histories = [], []
    for ep in episodes:
        for t, step in enumerate(ep['steps']):
            # Exactly the training history builder; action t never enters H_t.
            history = ep['steps'][:t] + [dict(obs=step['obs'], action=None)]
            text = build_history_string(ep['task_desc'], history, max_tokens=max_history_tokens, tokenizer=tokenizer)
            encoded = tokenizer(text, truncation=True, max_length=context)
            examples.append(dict(trajectory_id=ep['trajectory_id'], task_id=ep['task_id'],
                task_type=ep['task_type'], timestep=t, terminal=step['action'] is None,
                split=assignment[ep['trajectory_id']],
                holding_anything=int(step['state_labels']['holding_anything']),
                current_receptacle_types=step['state_labels']['current_receptacle_types'],
                input_sha256=__import__('hashlib').sha256(json.dumps(encoded['input_ids']).encode()).hexdigest(),
                input_tokens=len(encoded['input_ids'])))
            histories.append(text)
    return examples, histories


def extract(run, preflight=False, batch_size=32):
    if not torch.cuda.is_available():
        raise RuntimeError('Feature extraction requires the interactive-preflighted GPU allocation')
    manifest = json.loads((run/'run.json').read_text())
    prefix = 'preflight_' if preflight else ''
    labelled = run/(prefix+'labelled_trajectories.jsonl')
    labels_summary = json.loads((run/(prefix+'labels_summary.json')).read_text())
    assert labels_summary['labelled_sha256'] == digest(labelled)
    assert digest(Path(manifest['dataset'])) == manifest['dataset_sha256']
    for name, candidate in manifest['candidates'].items():
        assert digest(candidate['checkpoint']) == candidate['checkpoint_sha256']
    split = json.loads((run/'split.json').read_text())
    assert labels_summary['split_sha256'] == digest(run/'split.json')
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(manifest['backbone'], local_files_only=True)
    episodes = records(labelled)
    budget = manifest.get('max_history_tokens', 510)
    context = budget + tokenizer.num_special_tokens_to_add(pair=False)
    examples, histories = make_examples(episodes, split['assignment'], tokenizer, budget, context)
    cache = run/(prefix+'features')
    cache.mkdir(exist_ok=True)
    metadata = cache/'examples.jsonl'
    text = ''.join(json.dumps(row)+'\n' for row in examples)
    if metadata.exists():
        assert metadata.read_text() == text
    else:
        metadata.write_text(text)
    reference_key=prefix+'reference_examples_sha256'
    if reference_key in manifest:
        assert digest(metadata)==manifest[reference_key], 'Probe states, split or tokenized inputs differ from reference'
    model_config = manifest.get('model', {})
    latent_dim = model_config.get('latent_dim', 64)
    encoders = TextJEPAEncoders(model_name=manifest['backbone'], latent_dim=latent_dim,
        observation_pooling=model_config.get('observation_pooling', 'learned'),
        action_dim=model_config.get('action_dim', latent_dim),
        use_layer_norm=model_config.get('use_layer_norm', True)).to('cuda').eval()
    heads = {}
    for name, candidate in manifest['candidates'].items():
        checkpoint = torch.load(candidate['checkpoint'], map_location='cpu', weights_only=False)
        assert checkpoint['completed_updates'] == candidate.get('encoder_updates', 1000)
        assert checkpoint['dataset_sha256'] == candidate.get('training_dataset_sha256', manifest['dataset_sha256'])
        head = copy.deepcopy(encoders.obs_head)
        head.load_state_dict(checkpoint['modules']['observation'], strict=True)
        heads[name] = head.eval()
        assert all(not module.training for module in head.modules())
    for parameter in encoders.parameters():
        parameter.requires_grad_(False)
    for head in heads.values():
        for parameter in head.parameters():
            parameter.requires_grad_(False)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    shard_size = 512
    for start in range(0, len(examples), shard_size):
        stop = min(start+shard_size, len(examples))
        path = cache/f'{start:06d}_{stop:06d}.npz'
        if path.exists():
            with np.load(path) as values:
                assert set(values.files) == set(heads)
                assert all(values[key].shape == (stop-start, latent_dim) and np.isfinite(values[key]).all() for key in heads)
            continue
        result = {name: [] for name in heads}
        with torch.inference_mode():
            for offset in range(start, stop, batch_size):
                batch = tokenizer(histories[offset:min(offset+batch_size, stop)], padding=True,
                                  truncation=True, max_length=context, return_tensors='pt').to('cuda')
                tokens = encoders.extract_features(batch['input_ids'], batch['attention_mask'])
                for name, head in heads.items():
                    z = head(tokens, batch['attention_mask'])
                    if not torch.isfinite(z).all():
                        raise FloatingPointError('Nonfinite encoder feature')
                    result[name].append(z.cpu().numpy())
                if preflight and offset == start == 0:
                    single = {key:value[:1] for key,value in batch.items()}
                    alone = encoders.extract_features(single['input_ids'], single['attention_mask'])
                    for name, head in heads.items():
                        a = head(alone, single['attention_mask']).cpu().numpy()[0]
                        b = result[name][-1][0]
                        np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-4)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream, **{name:np.concatenate(rows) for name,rows in result.items()})
        temporary.replace(path)
        event = dict(stage=prefix+'features', completed_frames=stop, total_frames=len(examples),
                     elapsed_seconds=time.monotonic()-started)
        save(run/'progress.json',event)
        print(json.dumps(event), flush=True)
    summary = dict(complete=True, examples=len(examples), candidates=list(heads),
                   labelled_sha256=digest(labelled), examples_sha256=digest(metadata),
                   shards={p.name:digest(p) for p in sorted(cache.glob('*.npz'))},
                   extraction_seconds=time.monotonic()-started,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   gpu=torch.cuda.get_device_name(), batch_size=batch_size,
                   encoder_eval_mode=True, backbone_reused_across_candidates=True,
                   checkpoint_hashes={name:c['checkpoint_sha256'] for name,c in manifest['candidates'].items()})
    save(cache/'summary.json', summary)
    return examples, cache


def fit_linear(x, y, outputs, l2=.001, max_iterations=300):
    """Independent sigmoid outputs; sum of per-output mean BCE plus fixed L2."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64).reshape(len(y),outputs)
    weight = torch.zeros((outputs,x.shape[1]), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(outputs,dtype=torch.float64,requires_grad=True)
    optimizer = torch.optim.LBFGS([weight,bias],lr=1.,max_iter=5,
                                tolerance_grad=1e-8,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    history, closures = [], []
    def losses():
        prediction = F.binary_cross_entropy_with_logits(xt@weight.T+bias,yt,reduction='none').mean(dim=0).sum()
        penalty = .5*l2*weight.square().sum()
        return prediction+penalty, prediction, penalty
    def closure():
        optimizer.zero_grad()
        total,prediction,penalty = losses()
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite linear probe objective')
        total.backward()
        closures.append(dict(function_evaluation=len(closures)+1, total_loss=float(total.detach()),
                             prediction_loss=float(prediction.detach()), l2_loss=float(penalty.detach())))
        return total
    previous = -1
    while optimizer.state[weight].get('n_iter',0) < max_iterations:
        optimizer.step(closure)
        iterations = optimizer.state[weight]['n_iter']
        total,prediction,penalty = losses()
        gradient = torch.autograd.grad(total,[weight,bias])
        maximum_gradient = max(float(value.abs().max()) for value in gradient)
        history.append(dict(optimizer_step=iterations, function_evaluations=len(closures),
            processed_examples=len(closures)*len(y), total_loss=float(total.detach()),
            prediction_loss=float(prediction.detach()), l2_loss=float(penalty.detach()),
            max_gradient=maximum_gradient))
        if maximum_gradient < 1e-7 or iterations == previous:
            break
        previous = iterations
    return weight.detach().numpy(),bias.detach().numpy(),history,closures


def fit_and_score(run, cache):
    torch.set_num_threads(4)
    manifest = json.loads((run/'run.json').read_text())
    examples = records(cache/'examples.jsonl')
    feature_summary = json.loads((cache/'summary.json').read_text())
    assert feature_summary['examples_sha256'] == digest(cache/'examples.jsonl')
    for name,sha in feature_summary['shards'].items():
        assert digest(cache/name) == sha
    train = np.array([row['split']=='probe_train' for row in examples])
    evaluation = ~train
    assert {row['task_id'] for row in examples if row['split']=='probe_train'}.isdisjoint(
           {row['task_id'] for row in examples if row['split']=='probe_eval'})
    probes = run/'probes'
    probes.mkdir(exist_ok=True)
    all_metrics, learning = [], []
    predictions_path = run/'predictions.csv'
    with predictions_path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['candidate','probe','trajectory_id','task_id','timestep','split','true_label','predicted_label'])
        writer.writeheader()
        for candidate in manifest['candidates']:
            pieces = []
            for name in sorted(feature_summary['shards']):
                with np.load(cache/name) as values:
                    pieces.append(values[candidate])
            x = np.concatenate(pieces)
            assert x.shape == (len(examples), manifest.get('model', {}).get('latent_dim', 64))
            mean = x[train].astype(np.float64).mean(axis=0)
            std = x[train].astype(np.float64).std(axis=0)
            std = np.maximum(std,1e-8)
            normalized = (x-mean)/std
            for target in ['holding_anything','current_receptacle_types']:
                vocabulary = ['holding_anything'] if target=='holding_anything' else sorted({kind for row,keep in zip(examples,train) if keep for kind in row[target]})
                mapping = {name:index for index,name in enumerate(vocabulary)}
                sets = [(['holding_anything'] if row[target] else []) if target=='holding_anything' else row[target] for row in examples]
                unseen = sorted({kind for kinds in sets for kind in kinds}-set(vocabulary))
                if unseen:
                    raise ValueError(f'Labels absent from probe fitting partition: {unseen}')
                y = np.zeros((len(examples),len(vocabulary)),dtype=np.uint8)
                for i,kinds in enumerate(sets):
                    for kind in kinds:
                        y[i,mapping[kind]] = 1
                w,b,history,closures = fit_linear(normalized[train],y[train],len(vocabulary))
                logits = normalized@w.T+b
                predicted = logits>=0
                majority_vector = y[train].mean(axis=0)>=.5
                majority = np.broadcast_to(majority_vector,y.shape)
                stem = candidate+'__'+target
                np.savez(probes/(stem+'.npz'), weight=w,bias=b,feature_mean=mean,feature_std=std,
                         vocabulary=np.array(vocabulary))
                np.savez(probes/(stem+'_predictions.npz'),logits=logits,y=y)
                save(probes/(stem+'_optimization.json'),dict(history=history,closures=closures))
                for row in history:
                    learning.append(dict(candidate=candidate,probe=target,record_type='probe_optimizer',
                                         split='probe_train',scope='training_corpus',**row))
                masks = {'probe_train':train,'probe_eval':evaluation}
                if target == 'current_receptacle_types':
                    located = y.any(axis=1)
                    masks.update(probe_train_at_receptacle=train&located,probe_eval_at_receptacle=evaluation&located)
                for split, mask in masks.items():
                    scores = binary_metrics(y[mask],predicted[mask])
                    baseline = binary_metrics(y[mask],majority[mask])
                    all_metrics.append(dict(candidate=candidate,probe=target,split=split,scope='training_corpus',
                        vocabulary=vocabulary,majority_vector=majority_vector.astype(int).tolist(),
                        baseline=baseline,optimizer_step=history[-1]['optimizer_step'],
                        final_total_loss=history[-1]['total_loss'],final_prediction_loss=history[-1]['prediction_loss'],
                        final_l2_loss=history[-1]['l2_loss'],max_gradient=history[-1]['max_gradient'],**scores))
                for row,true,pred in zip(examples,sets,predicted):
                    writer.writerow(dict(candidate=candidate,probe=target,
                        **{key:row[key] for key in ['trajectory_id','task_id','timestep','split']},
                        true_label=json.dumps(true),predicted_label=json.dumps([kind for kind,keep in zip(vocabulary,pred) if keep])))
                print(json.dumps(dict(stage='probe_fitted',candidate=candidate,probe=target,
                                     final_objective=history[-1]['total_loss'],iterations=history[-1]['optimizer_step'])),flush=True)
    save(run/'probe_metrics.json', all_metrics)
    save(run/'probe_learning.json', learning)
    summary = dict(complete=True, candidates=list(manifest['candidates']),
        probes=['holding_anything','current_receptacle_types'],frames=len(examples),
        train_frames=int(train.sum()),eval_frames=int(evaluation.sum()),
        encoder_training_scope=manifest.get('encoder_training_scope',
            'training games' if manifest.get('split_sha256') else 'all official training trajectories'),
        probe_evaluation_scope=('held-out validation games' if manifest.get('split_sha256') else '20% of official training trajectories'),
        official_validation_test_used=False,feature_summary_sha256=digest(cache/'summary.json'),
        prediction_rows=len(examples)*len(manifest['candidates'])*2,
        fit_recipe=dict(optimizer='CPU float64 L-BFGS, strong Wolfe',max_iterations=300,l2=.001,
                        class_weights=None,standardization='probe-training frames only',threshold=.5,
                        objective='sum over outputs of mean BCE + 0.5 * 0.001 * sum(W**2)',
                        location_label_policy='all_colocated_types_true; all zero at no receptacle',
                        test_used_for_selection=False,seed=manifest['seed']))
    save(run/'summary.json',summary)
    save(run/'progress.json',dict(stage='probes_complete',**summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--fit-only',action='store_true')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.fit_only:
        cache = run/'features'
    else:
        _,cache = extract(run,args.preflight)
    if args.preflight:
        assert json.loads((run/'preflight_labels_summary.json').read_text())['colocated_multiple_type_frames']>0
        # Exercise the fitting code without reporting tiny-sample scientific scores.
        x = np.arange(128,dtype=np.float64).reshape(16,8)/128
        y = np.stack([np.arange(16)%2,(np.arange(16)//2)%2],axis=1)
        w,b,history,_ = fit_linear(x,y,2,max_iterations=20)
        assert np.isfinite(w).all() and np.isfinite(b).all() and history
        save(run/'preflight.json',dict(complete=True,feature_summary=json.loads((cache/'summary.json').read_text()),
                                      linear_optimizer_smoke_passed=True))
    else:
        fit_and_score(run,cache)


if __name__=='__main__':
    main()
