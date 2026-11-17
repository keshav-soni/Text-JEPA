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
                        batch_64_12k=False):
    config = load(config_path)
    from state_probe_common import records, rollout_split
    if config != load(ROOT / 'configs/rollout_probes.json') or config['sigreg_batch_scaling']:
        raise ValueError('Use the locked pooled, unscaled SIGReg recipe')
    if horizon_mean:
        config['sigreg_scope'] = 'initial_and_future_horizon_mean'
    if batch_128_6k:
        config.update(updates=6000, probe_updates=[0, 2000, 3000, 6000])
    if matched_batch_64 or matched_batch_32 or batch_64_12k:
        batch = 32 if matched_batch_32 else 64
        factor = config['batch_size'] // batch
        config.update(batch_size=batch, updates=config['updates'] * factor,
                      warmup_updates=config['warmup_updates'] * factor, sampler_group_size=128,
                      probe_updates=[step * factor for step in config['probe_updates']])
        if batch_64_12k:
            config.update(updates=12000, probe_updates=[0, 4000, 6000, 12000])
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
        backbone=training['backbone'], model=training['model'], candidates=candidates, source_sha256=sources))
    return [sys.executable, '-u', str(run / 'source/scripts/run_rollout_probes.py'), '--run-dir', str(run)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='kind', required=True)
    commands.add_parser('verify-data', help='Check all bundled inputs without a GPU or dependencies')
    world = commands.add_parser('world-model', help='Prepare training on the game-grouped 90% partition')
    variants = world.add_mutually_exclusive_group()
    variants.add_argument('--batch-64-12k', action='store_true',
                          help='Train batch 64 for 12,000 updates with a 600-update warmup')
    variants.add_argument('--batch-128-6k', action='store_true',
                          help='Train batch 128 for 6,000 updates with a 300-update warmup')
    variants.add_argument('--matched-batch-32', action='store_true',
                          help='Split each reference batch into quarters and train for 12,000 updates')
    variants.add_argument('--matched-batch-64', action='store_true',
                          help='Split each reference batch in half and train for 6,000 updates')
    variants.add_argument('--horizon-mean', action='store_true',
                       help='Compute SIGReg per encoded horizon and average the four losses')
    world.add_argument('--backbone', type=Path, default=os.environ.get('TEXT_JEPA_BACKBONE'))
    probes = commands.add_parser('probes', help='Prepare probes for a newly trained world model')
    probes.add_argument('--training-run', type=Path, required=True)
    probes.add_argument('--data-root', type=Path, default=os.environ.get('ALFWORLD_DATA', ROOT / '.cache/runtime/alfworld'))
    for command in [world, probes]:
        command.add_argument('--run-dir', type=Path, required=True)

    args = parser.parse_args()
    bundle = verify_inputs()
    if args.kind == 'verify-data':
        print(f"Verified {len(bundle['files'])} bundled files, including decompressed probe labels.")
        return
    if args.kind == 'world-model' and (args.backbone is None or not args.backbone.is_dir()):
        parser.error('Set TEXT_JEPA_BACKBONE or --backbone to the pinned local RoBERTa snapshot')
    run = args.run_dir.resolve()
    if (run / 'run.json').exists() or run.exists():
        parser.error('Choose a new run directory; existing experiments are never overwritten')
    if args.kind == 'world-model':
        command = prepare_world_model(run, ROOT / 'configs/rollout_probes.json', ROOT / 'data/trajectories/alfworld_train.jsonl', args.backbone,
                                      horizon_mean=args.horizon_mean, matched_batch_64=args.matched_batch_64,
                                      matched_batch_32=args.matched_batch_32, batch_128_6k=args.batch_128_6k,
                                      batch_64_12k=args.batch_64_12k)
    else:
        command = prepare_probes(run, args.training_run.resolve(), args.data_root)
    import shlex
    print('Prepared a fresh run; no training was started. Run on a GPU:')
    print(shlex.join(command))


if __name__ == '__main__':
    main()
