"""Verify bundled data and prepare fresh training runs without Delta or Slurm."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path, compressed=False):
    value = hashlib.sha256()
    opener = gzip.open if compressed else open
    with opener(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def verify_inputs(root=ROOT):
    bundle = load(root / 'data/training_inputs.json')
    for record in bundle['files']:
        path = root / record['path']
        if path.is_symlink() or digest(path) != record['sha256']:
            raise ValueError(f'Bundled input differs: {path}')
        if record['gzip'] and digest(path, compressed=True) != record['uncompressed_sha256']:
            raise ValueError(f'Uncompressed input differs: {path}')
    return bundle


def freeze_source(run, root):
    files = [root / name for name in ['train.py', 'evaluate.py',
             'requirements-training.lock.txt', 'requirements-results.txt']]
    for folder in ['scripts', 'models', 'data', 'losses']:
        files.extend(sorted((root / folder).glob('*.py')))
    hashes = {}
    for path in files:
        target = run / 'source' / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(path.relative_to(root))] = digest(target)
    return hashes


def check_dataset(dataset, root=ROOT):
    manifest_path = root / 'data/manifests/alfworld/train.json'
    allowed = {row['game_id'] for row in load(manifest_path)['games']}
    manifest_hash = digest(manifest_path)
    count = 0
    with Path(dataset).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            episode = json.loads(line)
            if (episode['split'] != 'train' or episode['official_split'] != 'train'
                    or episode['task_id'] not in allowed
                    or episode['source']['manifest_sha256']['train'] != manifest_hash):
                raise ValueError('Dataset contains a nontraining episode or different manifest')
            count += 1
    if not count:
        raise ValueError('Empty dataset')
    return sorted(allowed), manifest_hash


def prepare_world_model(run, config_path, dataset, backbone, root=ROOT, *, horizon_mean=False,
                        matched_batch_64=False, matched_batch_32=False, batch_128_6k=False,
                        batch_64_12k=False, batch_128_3k=False, fixed_mean_state=False, initial_checkpoint=None):
    config = load(config_path)
    from state_probe_common import records, rollout_split
    if config != load(ROOT / 'configs/rollout_probes.json') or config['sigreg_batch_scaling']:
        raise ValueError('Use the locked pooled, unscaled SIGReg recipe')
    if horizon_mean or batch_128_6k or batch_128_3k:
        config.update(batch_size=128, updates=3000, warmup_updates=300,
                      probe_updates=[0, 1000, 2000, 3000])
        config.pop('sampler_group_size')
    if horizon_mean:
        config['sigreg_scope'] = 'initial_and_future_horizon_mean'
    if batch_128_6k:
        config.update(updates=6000, probe_updates=[0, 2000, 3000, 6000])
    if matched_batch_32:
        config.update(batch_size=32, updates=12000, warmup_updates=1200,
                      probe_updates=[0, 4000, 8000, 12000])
    if batch_64_12k:
        config.update(updates=12000, probe_updates=[0, 4000, 6000, 12000])
    backbone_config = backbone / 'config.json'
    if fixed_mean_state:
        config['model'].update(observation_pooling='masked_mean', latent_dim=load(backbone_config)['hidden_size'])
        config.update(sigreg_scope='none', sigreg_weight=0.0)
    if backbone_config.is_file() and load(backbone_config).get('model_type') == 'modernbert':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
        context = min(tokenizer.model_max_length, load(backbone_config)['max_position_embeddings'])
        config['max_history_tokens'] = context - tokenizer.num_special_tokens_to_add(pair=False)
    _, manifest_hash = check_dataset(dataset, root)
    split = rollout_split(records(dataset), config['seed'])
    allowed = split['train_game_ids']
    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run, root)
    save(run / 'config.yaml', config)  # JSON is valid YAML.
    save(run / 'training_ids.json', allowed)
    save(run / 'split.json', split)
    manifest = dict(workflow='fixed_update_training', experiment=run.name,
        dataset=str(dataset.resolve()), dataset_sha256=digest(dataset),
        backbone=str(backbone.resolve()), training_manifest_sha256=manifest_hash,
        held_out=True, split_sha256=digest(run / 'split.json'),
        source_sha256=sources, portable_training_inputs_sha256=digest(root / 'data/training_inputs.json'))
    for key in ['batch_size', 'learning_rate', 'sigreg_weight', 'updates', 'model',
                'warmup_updates', 'sigreg_scope', 'sigreg_batch_scaling']:
        manifest[key] = config[key]
    if initial_checkpoint is not None:
        manifest['initial_checkpoint'] = str(initial_checkpoint.resolve())
        manifest['initial_checkpoint_sha256'] = digest(initial_checkpoint)
    save(run / 'run.json', manifest)
    return [sys.executable, '-u', str(run / 'source/scripts/train_updates.py'),
            '--run-dir', str(run), '--max-seconds', '2147483647']


def prepare_probes(run, training_run, data_root, root=ROOT):
    import torch
    training = load(training_run / 'run.json')
    split = training_run / 'split.json'
    dataset = root / 'data/trajectories/alfworld_train.jsonl'
    if (not training.get('held_out') or digest(split) != training['split_sha256']
            or digest(dataset) != training['dataset_sha256']):
        raise ValueError('Training run does not match the corpus and held-out split')
    candidates = {}
    for step in load(training_run / 'config.yaml')['probe_updates']:
        path = training_run / 'checkpoints' / f'step_{step:06d}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if (checkpoint['completed_updates'] != step or checkpoint['split_sha256'] != digest(split)
                or checkpoint['dataset_sha256'] != digest(dataset)):
            raise ValueError(f'Checkpoint identity mismatch at update {step}')
        candidates[f'step_{step:06d}'] = dict(checkpoint=str(path.resolve()),
            checkpoint_sha256=digest(path), encoder_updates=step)
    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run, root)
    shutil.copyfile(split, run / 'split.json')
    save(run / 'run.json', dict(workflow='rollout_probes', seed=42, dataset=str(dataset),
        dataset_sha256=digest(dataset), split_sha256=digest(split), data_root=str(data_root.resolve()),
        max_history_tokens=load(training_run / 'config.yaml')['max_history_tokens'],
        backbone=training['backbone'], model=training['model'], candidates=candidates, source_sha256=sources))
    return [sys.executable, '-u', str(run / 'source/scripts/run_rollout_probes.py'), '--run-dir', str(run)]


def prepare_scienceworld(run, backbone, smoke, root=ROOT, data_root=None):
    from transformers import AutoTokenizer

    reference = load(root / 'results/alfworld/text-jepa/frozen_modernbert/models.json')
    backbone_config = load(backbone / 'config.json')
    if (backbone_config.get('model_type') != 'modernbert'
            or digest(backbone / 'model.safetensors') != reference['weight_sha256']
            or digest(backbone / 'tokenizer.json') != reference['tokenizer_sha256']):
        raise ValueError('Use the ModernBERT snapshot from the frozen-mean ALFWorld baseline')

    config = load(root / 'configs/rollout_probes.json')
    config['model'].update(observation_pooling='masked_mean', latent_dim=backbone_config['hidden_size'])
    config.update(sigreg_scope='none', sigreg_weight=0.0)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    context = min(tokenizer.model_max_length, backbone_config['max_position_embeddings'])
    if smoke:
        context = min(context, 512)
        config.update(batch_size=2, updates=4, warmup_updates=1, probe_updates=[0, 4],
                      diagnostic_windows=4)
        config.pop('sampler_group_size')
    config['max_history_tokens'] = context - tokenizer.num_special_tokens_to_add(pair=False)

    data_root = Path(data_root or root / 'data/scienceworld').resolve()
    paths = {split: data_root / f'{split}.jsonl' for split in ('train', 'dev', 'test')}
    split_ids = {}
    seen_trajectories = set()
    for split, path in paths.items():
        episodes = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ids = {ep['task_id'] for ep in episodes}
        trajectories = {ep['trajectory_id'] for ep in episodes}
        if (not ids or len(trajectories) != len(episodes) or trajectories & seen_trajectories
                or any(ep['split'] != split or ep['official_split'] != split for ep in episodes)):
            raise ValueError(f'Invalid ScienceWorld {split} trajectories')
        seen_trajectories.update(trajectories)
        split_ids[split] = ids
    if len(set.union(*split_ids.values())) != sum(map(len, split_ids.values())):
        raise ValueError('ScienceWorld splits overlap')

    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run, root)
    save(run / 'config.yaml', config)
    save(run / 'training_ids.json', sorted(split_ids['train']))
    save(run / 'split.json', dict(train_game_ids=sorted(split_ids['train']),
        eval_game_ids=sorted(split_ids['dev'] | split_ids['test']),
        dev_game_ids=sorted(split_ids['dev']), test_game_ids=sorted(split_ids['test'])))
    manifest = dict(workflow='fixed_update_training', experiment=run.name,
        environment='scienceworld', smoke=smoke, dataset=str(paths['train'].resolve()),
        dataset_sha256=digest(paths['train']), backbone=str(backbone.resolve()),
        backbone_revision=reference['backbone_revision'], held_out=True,
        split_sha256=digest(run / 'split.json'), source_sha256=sources,
        split_dataset_sha256={split: digest(path) for split, path in paths.items()},
        split_labels_sha256={split: digest(data_root / f'{split}_labels.jsonl') for split in paths})
    for key in ('batch_size', 'learning_rate', 'sigreg_weight', 'updates', 'model',
                'warmup_updates', 'sigreg_scope', 'sigreg_batch_scaling'):
        manifest[key] = config[key]
    save(run / 'run.json', manifest)
    command = [sys.executable, '-u', str(run / 'source/scripts/train_updates.py'),
               '--run-dir', str(run), '--max-seconds', '2147483647']
    return command + ['--device', 'cpu'] if smoke else command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='kind', required=True)
    commands.add_parser('verify-data', help='Check all bundled inputs without a GPU or dependencies')
    world = commands.add_parser('world-model', help='Prepare training on the game-grouped 90% partition')
    variants = world.add_mutually_exclusive_group()
    variants.add_argument('--fixed-mean-state', action='store_true',
                          help='Predict the frozen backbone token mean with no observation projection or SIGReg')
    variants.add_argument('--batch-128-3k', action='store_true', help='Reproduce the former batch-128 default')
    world.add_argument('--initial-checkpoint', type=Path,
                       help='Use the trainable modules and RNG of a matched step-zero checkpoint (action head only for a learned-to-fixed state change)')
    variants.add_argument('--batch-64-12k', action='store_true',
                          help='Train batch 64 for 12,000 updates with a 600-update warmup')
    variants.add_argument('--batch-128-6k', action='store_true',
                          help='Train batch 128 for 6,000 updates with a 300-update warmup')
    variants.add_argument('--matched-batch-32', action='store_true',
                          help='Split each reference batch into quarters and train for 12,000 updates')
    variants.add_argument('--matched-batch-64', action='store_true',
                          help='Use the default batch-64, 6,000-update recipe (compatibility alias)')
    variants.add_argument('--horizon-mean', action='store_true',
                       help='Compute SIGReg per encoded horizon and average the four losses')
    world.add_argument('--backbone', type=Path, default=os.environ.get('TEXT_JEPA_BACKBONE'))
    scienceworld = commands.add_parser('scienceworld', help='Prepare frozen-mean ScienceWorld training')
    scienceworld.add_argument('--data-root', type=Path, default=ROOT / 'data/scienceworld')
    scienceworld.add_argument('--backbone', type=Path, default=os.environ.get('TEXT_JEPA_BACKBONE'))
    scienceworld.add_argument('--smoke', action='store_true', help='Prepare a four-update CPU check')
    probes = commands.add_parser('probes', help='Prepare probes for a newly trained world model')
    probes.add_argument('--training-run', type=Path, required=True)
    probes.add_argument('--data-root', type=Path, default=os.environ.get('ALFWORLD_DATA', ROOT / '.cache/runtime/alfworld'))
    for command in [world, scienceworld, probes]:
        command.add_argument('--run-dir', type=Path, required=True)

    args = parser.parse_args()
    if args.kind != 'scienceworld':
        bundle = verify_inputs()
    if args.kind == 'verify-data':
        print(f"Verified {len(bundle['files'])} bundled files, including decompressed probe labels.")
        return
    if args.kind in ('world-model', 'scienceworld') and (args.backbone is None or not args.backbone.is_dir()):
        parser.error('Set TEXT_JEPA_BACKBONE or --backbone to a pinned local encoder snapshot')
    run = args.run_dir.resolve()
    if (run / 'run.json').exists() or run.exists():
        parser.error('Choose a new run directory; existing experiments are never overwritten')
    if args.kind == 'world-model':
        command = prepare_world_model(run, ROOT / 'configs/rollout_probes.json', ROOT / 'data/trajectories/alfworld_train.jsonl', args.backbone,
                                      horizon_mean=args.horizon_mean, matched_batch_64=args.matched_batch_64,
                                      matched_batch_32=args.matched_batch_32, batch_128_6k=args.batch_128_6k,
                                      batch_64_12k=args.batch_64_12k, batch_128_3k=args.batch_128_3k,
                                      fixed_mean_state=args.fixed_mean_state, initial_checkpoint=args.initial_checkpoint)
    elif args.kind == 'scienceworld':
        command = prepare_scienceworld(run, args.backbone, args.smoke, data_root=args.data_root)
    else:
        command = prepare_probes(run, args.training_run.resolve(), args.data_root)
    import shlex
    print('Prepared a fresh run. Start training with:')
    print(shlex.join(command))


if __name__ == '__main__':
    main()
