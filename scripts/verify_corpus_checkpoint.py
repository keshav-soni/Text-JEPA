"""CPU-side verification of a completed fixed-update training checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import torch


def expected_learning_rate(step, peak_lr, warmup, updates):
    """LR applied at zero-based optimizer step, independently of Transformers."""
    if step < warmup:
        return peak_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, updates - warmup)
    return peak_lr * max(0., .5 * (1. + math.cos(math.pi * progress)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    run=args.run_dir
    manifest=json.loads((run/'run.json').read_text())
    config=json.loads((run/'config.yaml').read_text())
    updates=config['updates']
    warmup=config.get('warmup_updates',int(updates*.1))
    assert updates==manifest['updates']
    saved=torch.load(run/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
    assert saved['completed_updates']==updates and saved['config']==config
    assert saved['dataset_sha256']==manifest['dataset_sha256']
    assert saved['scheduler']['last_epoch']==updates
    if manifest.get('sigreg_scope')=='initial_and_future_horizon_mean':
        assert config['sigreg_scope']==manifest['sigreg_scope']
        for name,digest in manifest['source_sha256'].items():
            assert hashlib.sha256((run/'source'/name).read_bytes()).hexdigest()==digest
        dataset=Path(manifest['dataset'])
        assert hashlib.sha256(dataset.read_bytes()).hexdigest()==manifest['dataset_sha256']
        episodes=[json.loads(line) for line in dataset.read_text().splitlines() if line]
        allowed=set(json.loads((run/'training_ids.json').read_text()))
        assert all(ep['split']==ep['official_split']=='train' and ep['task_id'] in allowed for ep in episodes)
        population=sum(max(0,len(ep['steps'])-config['horizon_k']) for ep in episodes)
        assert population==json.loads((run/'selection.json').read_text())['dataset_windows']
        logs=[json.loads(line) for line in (run/'steps.jsonl').read_text().splitlines() if line]
        assert [row['step'] for row in logs]==list(range(config['updates']))
        orders={}
        for row in logs:
            step=row['step']
            epoch,offset=divmod(step,population//config['batch_size'])
            if epoch not in orders:
                order=list(range(population))
                random.Random(config['seed']+epoch).shuffle(order)
                orders[epoch]=order
            indices=orders[epoch][offset*config['batch_size']:(offset+1)*config['batch_size']]
            assert hashlib.sha256(json.dumps(indices).encode()).hexdigest()==row['batch_indices_sha256']
            expected_lr=expected_learning_rate(step,config['learning_rate'],warmup,updates)
            assert math.isclose(row['applied_learning_rate'],expected_lr,abs_tol=1e-12)
            assert math.isclose(row['train/total_loss'],row['train/pred_loss']+config['sigreg_weight']*row['train/sigreg_loss'],rel_tol=1e-5,abs_tol=1e-6)
    assert set(saved['modules'])=={'observation','action','predictor'}
    state,action,hidden=(config['model'][key] for key in ['latent_dim','action_dim','hidden_dim'])
    assert saved['modules']['observation']['output_proj.weight'].shape==(state,1024)
    assert saved['modules']['action']['output_proj.weight'].shape==(action,1024)
    assert saved['modules']['predictor']['net.0.weight'].shape==(hidden,state+action)
    assert saved['modules']['predictor']['net.2.weight'].shape==(hidden,hidden)
    assert saved['modules']['predictor']['net.4.weight'].shape==(state,hidden)
    tensors=0
    for state in saved['modules'].values():
        for value in state.values():
            if torch.is_floating_point(value):
                assert torch.isfinite(value).all()
                tensors+=1
    assert saved['optimizer']['state'] and all(group['lr']==0 for group in saved['optimizer']['param_groups'])
    final=torch.load(run/'checkpoints'/f'step_{updates:06d}.pt',map_location='cpu',weights_only=False)
    assert final['completed_updates']==saved['completed_updates'] and final['config']==config
    for name,state in saved['modules'].items():
        assert all(torch.equal(value,final['modules'][name][key]) for key,value in state.items())
    result=dict(verified=True,completed_updates=updates,config_matches=True,dataset_matches=True,
                scheduler_last_epoch=updates,finite_module_tensors=tensors,model_dimensions_verified=config['model'],
                final_checkpoint_sha256=hashlib.sha256((run/'checkpoints/latest.pt').read_bytes()).hexdigest())
    if manifest.get('sigreg_scope')=='initial_and_future_horizon_mean':
        result.update(sigreg_scope=manifest['sigreg_scope'],source_and_dataset_hashes_verified=True,
                      training_episode_isolation_verified=True,sampler_and_lr_schedule_verified=True)
    (run/'checkpoint_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
