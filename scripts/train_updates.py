"""Resumable, fixed-update training on the allowed training partition."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import TrajectoryDataset, TextJEPACollator
from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss
from models.text_jepa import TextJEPA
import train as training
import evaluate as evaluation
from pilot_training import append, records, save


def batch_indices(population, batch_size, step, seed=42, group_size=None):
    """Deterministic shuffled epochs; a different remainder is dropped each epoch."""
    # Partition the same shuffled reference groups for matched-exposure comparisons.
    group_size = batch_size if group_size is None else group_size
    if group_size < batch_size or group_size % batch_size:
        raise ValueError('Sampler group size must be a positive multiple of batch size')
    batches = (population // group_size) * (group_size // batch_size)
    if not batches:
        raise ValueError("Dataset must contain at least one complete batch")
    epoch, offset = divmod(step, batches)
    order = list(range(population))
    random.Random(seed + epoch).shuffle(order)
    return order[offset * batch_size:(offset + 1) * batch_size]


def make_scheduler(optimizer, config):
    """Keep the configured warmup/cosine schedule intact across restart jobs."""
    updates = config['updates']
    warmup = config.get('warmup_updates', int(updates * .1))
    assert 0 <= warmup < updates
    return get_cosine_schedule_with_warmup(optimizer, warmup, updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=2280)
    parser.add_argument('--stop-after', type=int, help='Debug only: stop with a resumable checkpoint')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run / 'run.json').read_text())
    assert not manifest['sigreg_batch_scaling']
    started = time.monotonic()
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    def event(kind, **values):
        row = dict(event=kind, utc=datetime.now(timezone.utc).isoformat(), **values)
        append(run / 'events.jsonl', row)
        save(run / 'progress.json', row)
        print(json.dumps(row), flush=True)
    use_cuda = args.device == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError('Run inside a GPU allocation')
    training.tqdm = evaluation.tqdm = lambda iterable, **kwargs: iterable
    torch.set_num_threads(4)
    training.set_seed(42)
    device = torch.device(args.device)
    hardware = dict(host=socket.gethostname(), torch=torch.__version__, dtype='float32')
    if use_cuda:
        properties = torch.cuda.get_device_properties(0)
        hardware.update(gpu=properties.name, gpu_total_gib=properties.total_memory / 2**30,
                        cuda=torch.version.cuda, tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
    else:
        hardware['device'] = args.device
    save(run / 'hardware.json', hardware)
    config = yaml.safe_load((run / 'config.yaml').read_text())
    assert config['updates'] == manifest['updates']
    model_name = manifest.get('backbone') or os.environ.get('TEXT_JEPA_BACKBONE')
    if not model_name:
        raise ValueError('Set TEXT_JEPA_BACKBONE or include a local backbone path in run.json')
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    history_budget = config.get('max_history_tokens', 510)
    context = history_budget + tokenizer.num_special_tokens_to_add(pair=False)
    dataset_path = Path(manifest['dataset'])
    assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == manifest['dataset_sha256']
    episodes = [json.loads(line) for line in dataset_path.read_text().splitlines() if line]
    assert episodes and all(ep['split'] == ep['official_split'] == 'train' for ep in episodes)
    # The importer verified official training IDs; also recheck the frozen allowlist here.
    allowed = set(json.loads((run / 'training_ids.json').read_text()))
    split_hash = manifest.get('split_sha256')
    if split_hash:
        assert hashlib.sha256((run / 'split.json').read_bytes()).hexdigest() == split_hash
        split = json.loads((run / 'split.json').read_text())
        assert allowed == set(split['train_game_ids']) and allowed.isdisjoint(split['eval_game_ids'])
        episodes = [ep for ep in episodes if ep['task_id'] in allowed]
    assert {ep['task_id'] for ep in episodes} <= allowed
    cache = run / 'dataset_cache.pt'
    if cache.exists():
        pool = torch.load(cache, map_location='cpu', weights_only=False)
    else:
        event('building_full_dataset', episodes=len(episodes))
        dataset = TrajectoryDataset(episodes, horizon_k=3, max_tokens=history_budget, tokenizer=tokenizer)
        pool = dataset.samples
        torch.save(pool, cache.with_suffix('.tmp'))
        cache.with_suffix('.tmp').replace(cache)
    assert all(row['task_id'] in allowed for row in pool)
    population = len(pool)
    batch_size, lr, weight = manifest['batch_size'], manifest['learning_rate'], manifest['sigreg_weight']
    updates = manifest['updates']
    trial_id = f'lr{lr:g}_b{batch_size}_sig{weight:g}'
    diagnostic_windows = config.get('diagnostic_windows', 64)
    probe_indices = random.Random(123).sample(range(population), diagnostic_windows)
    selection = dict(training_only=True, held_out=bool(split_hash), population_trajectories=len(episodes),
                     dataset_windows=population, probe_indices_in_training_pool=probe_indices,
                     probe_windows=diagnostic_windows, updates=updates, windows_per_trial=updates * batch_size,
                     trajectory_ids=[ep['trajectory_id'] for ep in episodes],
                     sampler='shuffle each epoch with Python Random(42 + epoch); drop incomplete batch')
    if 'sampler_group_size' in config:
        selection['sampler_group_size'] = config['sampler_group_size']
        selection['sampler'] = 'shuffle each epoch; drop incomplete reference group, then split into batches'
    if (run / 'selection.json').exists():
        assert json.loads((run / 'selection.json').read_text()) == selection
    else:
        save(run / 'selection.json', selection)
    collator = TextJEPACollator(tokenizer, max_obs_length=context, max_action_length=32)
    probe_batches = [collator([pool[i] for i in probe_indices[start:start+32]])
                     for start in range(0, diagnostic_windows, 32)]
    event('data_ready', windows=population, episodes=len(episodes), **hardware)
    model = TextJEPA(model_name=model_name, **config['model']).to(device)
    modules = dict(observation=model.encoders.obs_head, action=model.encoders.action_head, predictor=model.predictor)
    architecture = dict(model=config['model'],
        trainable_parameters={name:sum(p.numel() for p in module.parameters() if p.requires_grad)
                              for name,module in modules.items()},
        frozen_backbone_parameters=sum(p.numel() for p in model.encoders.backbone.parameters()),
        backbone_frozen=all(not p.requires_grad for p in model.encoders.backbone.parameters()))
    assert architecture['backbone_frozen']
    fixed_mean = config['model'].get('observation_pooling') == 'masked_mean'
    if fixed_mean:
        assert architecture['trainable_parameters']['observation'] == 0 and weight == 0
    else:
        assert model.encoders.obs_head.output_proj.out_features == model.latent_dim
    assert model.encoders.action_head.output_proj.out_features == config['model']['action_dim']
    architecture['total_trainable_parameters']=sum(architecture['trainable_parameters'].values())
    save(run/'architecture.json',architecture)
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    scheduler = make_scheduler(opt, config)
    pred = MultiStepPredictionLoss(gamma=1.)
    sigreg = None if fixed_mean else SIGRegLoss(num_projections=1024, knots=17, pool_over_time=config.get('sigreg_scope') == 'pooled_encoded_states').to(device)
    def probe():
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if use_cuda else []):
            torch.manual_seed(123)
            metrics = training.evaluate_epoch(model, probe_batches, pred, sigreg, weight, device)
            diag = evaluation.run_diagnostics(model, probe_batches, 3, device)
        identity = sum(diag['identity_mse_per_step']) / model.latent_dim
        return dict(prediction_loss=metrics['val/pred_loss'], sigreg_loss=metrics['val/sigreg_loss'],
                    identity_prediction_loss=identity,
                    prediction_over_identity=metrics['val/pred_loss'] / max(identity, 1e-12),
                    model_mse_per_step=[v/model.latent_dim for v in diag['model_mse_per_step']],
                    scramble_mse_per_step=[v/model.latent_dim for v in diag['scramble_mse_per_step']],
                    identity_mse_per_step=[v/model.latent_dim for v in diag['identity_mse_per_step']],
                    latent_avg_std=diag['latent_avg_std'], latent_min_std=diag['latent_min_std'],
                    latent_mean_norm=diag['latent_mean_norm'], effective_rank=diag['latent_effective_rank'])
    step = 0
    checkpoint = run / 'checkpoints/latest.pt'
    checkpoint.parent.mkdir(exist_ok=True)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved.get('split_sha256') == split_hash
        assert saved['dataset_sha256'] == manifest['dataset_sha256'] and saved['config'] == config
        for name, module in modules.items():
            module.load_state_dict(saved['modules'][name])
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        step = saved['completed_updates']
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if use_cuda:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        # An interrupted step log may be ahead of the last atomic checkpoint.
        for filename, key in [('steps.jsonl', 'step'), ('probes.jsonl', 'optimizer_step')]:
            kept = [r for r in records(run / filename) if r[key] < step] if key == 'step' else [r for r in records(run / filename) if r[key] <= step]
            (run / filename).write_text(''.join(json.dumps(r) + '\n' for r in kept))
        event('resumed', completed_updates=step)
    def save_checkpoint():
        value = dict(completed_updates=step, modules={name: module.state_dict() for name, module in modules.items()},
                     optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), config=config,
                     split_sha256=split_hash, dataset_sha256=manifest['dataset_sha256'], backbone=model_name,
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if use_cuda else [])
        temporary = checkpoint.with_suffix('.tmp')
        torch.save(value, temporary)
        temporary.replace(checkpoint)
    if step == 0 and 'initial_checkpoint' in manifest:
        source = Path(manifest['initial_checkpoint'])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['initial_checkpoint_sha256']
        initial = torch.load(source, map_location='cpu', weights_only=False)
        assert initial['completed_updates'] == 0 and initial['split_sha256'] == split_hash
        assert initial['dataset_sha256'] == manifest['dataset_sha256']
        init_modules = modules
        if fixed_mean and initial['config']['model'].get('observation_pooling', 'learned') == 'learned':
            init_modules = {'action': modules['action']}
        for name, module in init_modules.items():
            module.load_state_dict(initial['modules'][name])
        random.setstate(initial['python_rng'])
        np.random.set_state(initial['numpy_rng'])
        torch.set_rng_state(initial['torch_rng'])
        if use_cuda:
            torch.cuda.set_rng_state_all(initial['cuda_rng'])
    if step == 0 and split_hash:
        import shutil
        save_checkpoint()
        shutil.copyfile(checkpoint, checkpoint.with_name('step_000000.pt'))
    if not (run / 'baseline.json').exists():
        save(run / 'baseline.json', probe())
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    event('training', completed_updates=step, planned_updates=updates)
    frozen_cache = None
    unique_histories = {text for row in pool for text in [row['h_0_text'], *row['target_histories']]}
    estimated_bytes = len(unique_histories) * context * model.encoders.backbone.config.hidden_size * 4
    if use_cuda and split_hash and (context > 512 or estimated_bytes + 8 * 2**30 < torch.cuda.mem_get_info()[0]):
        from frozen_token_cache import FrozenTokenCache
        event('caching_frozen_training_features', histories=len(unique_histories),
              pool_observations=bool(fixed_mean))
        frozen_cache = FrozenTokenCache(pool, tokenizer, model.encoders, device, context,
                                        pool_observations=fixed_mean)
        if frozen_cache.states is None:
            frozen_cache = None
    while step < updates:
        if stop or time.monotonic() - started > args.max_seconds - 30 or (args.stop_after is not None and step >= args.stop_after):
            save_checkpoint()
            event('checkpointed_partial', completed_updates=step, planned_updates=updates)
            return 75
        begin = time.perf_counter()
        indices = batch_indices(population, batch_size, step, group_size=config.get('sampler_group_size'))
        sample = frozen_cache.batch(indices) if frozen_cache else collator([pool[index] for index in indices])
        collation = time.perf_counter() - begin
        if use_cuda:
            torch.cuda.synchronize()
        begin = time.perf_counter()
        applied_lr = opt.param_groups[0]['lr']
        metrics = training.train_epoch(model, [sample], opt, scheduler, pred, sigreg, weight, 1., device)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        if not all(math.isfinite(v) for v in metrics.values()):
            event('nonfinite', optimizer_step=step + 1)
            raise FloatingPointError('Nonfinite training metric; conceptual review required')
        append(run / 'steps.jsonl', dict(trial_id=trial_id, step=step, compute_seconds=elapsed,
               collation_seconds=collation, applied_learning_rate=applied_lr,
               learning_rate=scheduler.get_last_lr()[0],
               batch_indices_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if use_cuda else 0,
               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if use_cuda else 0, **metrics))
        step += 1
        if step in config.get('probe_updates', range(100, updates+1, 100)) or step == updates:
            result = probe()
            append(run / 'probes.jsonl', dict(optimizer_step=step, processed_windows=step*batch_size, probe=result))
            event('diagnostic_probe', completed_updates=step, **result)
            # Keep diagnostic checkpoints as well as the rolling restart checkpoint.
            save_checkpoint()
            import shutil
            shutil.copy2(checkpoint, checkpoint.with_name(f'step_{step:06d}.pt'))
        elif step % 25 == 0:
            save_checkpoint()
            event('training', completed_updates=step, planned_updates=updates,
                  prediction_loss=metrics['train/pred_loss'], raw_sigreg_loss=metrics['train/sigreg_loss'])
    logs = records(run / 'steps.jsonl')
    assert len(logs) == updates and [r['step'] for r in logs] == list(range(updates))
    result = records(run / 'probes.jsonl')[-1]['probe']
    timed_steps = logs[3:] or logs
    row = dict(trial_id=trial_id, learning_rate=lr, batch_size=batch_size, sigreg_weight=weight,
               sigreg_batch_scaling=False, windows=updates*batch_size, steps=updates, status='ok', probe=result,
               median_step_seconds=statistics.median(r['compute_seconds'] for r in timed_steps),
               median_collation_seconds=statistics.median(r['collation_seconds'] for r in timed_steps),
               peak_allocated_gib=max(r['peak_allocated_gib'] for r in logs),
               peak_reserved_gib=max(r['peak_reserved_gib'] for r in logs),
               trial_seconds=sum(r['compute_seconds'] + r['collation_seconds'] for r in logs),
               final_training_prediction_loss=logs[-1]['train/pred_loss'],
               final_training_sigreg_loss=logs[-1]['train/sigreg_loss'])
    (run / 'trials.jsonl').write_text(json.dumps(row) + '\n')
    save(run / 'summary.json', dict(complete=True, planned_trials=1, successful_trials=1,
         hardware=hardware, training_only=True, held_out=bool(split_hash), sigreg_batch_scaling=False,
         updates=updates, dataset_windows=population, processed_windows=updates*batch_size, final=row))
    save_checkpoint()
    event('training_complete', completed_updates=step, summary=str(run / 'summary.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
