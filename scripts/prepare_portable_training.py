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


def prepare_world_model(run, config_path, dataset, backbone, root=ROOT):
    config = load(config_path)
    if (config['seed'] != 42 or config['horizon_k'] != 3
            or config['max_history_tokens'] != 510
            or config['sigreg_batch_scaling']
            or config['sigreg_scope'] != 'initial_and_future_horizon_mean'
            or not config['full_training_corpus']
            or config['batch_size'] not in (32, 64)
            or config['sigreg_weight'] < 1
            or config['updates'] < 100 or config['updates'] % 100):
        raise ValueError('Config must retain the supported full-corpus, unscaled SIGReg recipe')
    allowed, manifest_hash = check_dataset(dataset, root)
    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run, root)
    save(run / 'config.yaml', config)  # JSON is valid YAML.
    save(run / 'training_ids.json', allowed)
    manifest = dict(workflow='fixed_update_training', experiment=run.name,
        dataset=str(dataset.resolve()), dataset_sha256=digest(dataset),
        backbone=str(backbone.resolve()), training_manifest_sha256=manifest_hash,
        training_only=True, held_out=False, full_training_authorized=True,
        source_sha256=sources, portable_training_inputs_sha256=digest(root / 'data/training_inputs.json'))
    for key in ['batch_size', 'learning_rate', 'sigreg_weight', 'updates', 'model',
                'warmup_updates', 'sigreg_scope', 'sigreg_batch_scaling']:
        manifest[key] = config[key]
    save(run / 'run.json', manifest)
    return [sys.executable, '-u', str(run / 'source/scripts/train_updates.py'),
            '--run-dir', str(run), '--max-seconds', '2147483647']


def prepare_probes(run, checkpoint_path, backbone, root=ROOT):
    import torch
    # This is a checkpoint produced by this project's own training code.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'observation' not in checkpoint.get('modules', {}):
        raise ValueError('Use a train_updates.py checkpoint with an observation module')
    model = checkpoint['config']['model']
    dataset = root / 'data/trajectories/alfworld_agentg2_train.jsonl'
    source = root / 'data/probes/holding_receptacle'
    summary = load(source / 'labels_summary.json')
    if digest(dataset) != summary['dataset_sha256']:
        raise ValueError('Probe dataset differs from the original labelled corpus')
    known_corpora = {digest(root / 'data/trajectories' / name) for name in
                    ['alfworld_agentg2_train.jsonl', 'alfworld_train.jsonl']}
    if checkpoint['dataset_sha256'] not in known_corpora:
        raise ValueError('Checkpoint was trained on a different corpus')
    run.mkdir(parents=True, exist_ok=False)
    sources = freeze_source(run, root)
    for name in ['labels_summary.json', 'split.json']:
        shutil.copyfile(source / name, run / name)
    labelled = run / 'labelled_trajectories.jsonl'
    with gzip.open(source / (labelled.name + '.gz'), 'rb') as inp, labelled.open('wb') as out:
        shutil.copyfileobj(inp, out)
    if (digest(labelled) != summary['labelled_sha256']
            or digest(run / 'split.json') != summary['split_sha256']):
        raise ValueError('Probe labels or episode split differ')
    save(run / 'run.json', dict(workflow='portable_linear_state_probes',
        experiment=run.name, seed=42, dataset=str(dataset.resolve()),
        dataset_sha256=digest(dataset), backbone=str(backbone.resolve()), model=model,
        source_sha256=sources, location_label_policy='all_colocated_types_true',
        reference_examples_sha256=digest(source / 'examples.jsonl.gz', compressed=True),
        candidates={'world_model': dict(checkpoint=str(checkpoint_path.resolve()),
            checkpoint_sha256=digest(checkpoint_path),
            encoder_updates=checkpoint['completed_updates'],
            training_dataset_sha256=checkpoint['dataset_sha256'])}))
    return [sys.executable, '-u', str(run / 'source/scripts/train_state_probes.py'),
            '--run-dir', str(run)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='kind', required=True)
    commands.add_parser('verify-data', help='Check all bundled inputs without a GPU or dependencies')
    world = commands.add_parser('world-model', help='Prepare a new full-corpus training run')
    world.add_argument('--config', type=Path,
                       default=ROOT / 'configs/full_corpus_horizon_mean_sigreg_50.json')
    world.add_argument('--dataset', type=Path, default=ROOT / 'data/trajectories/alfworld_train.jsonl')
    probes = commands.add_parser('probes', help='Prepare probes for a newly trained world model')
    probes.add_argument('--checkpoint', type=Path, required=True)
    for command in [world, probes]:
        command.add_argument('--run-dir', type=Path, required=True)
        command.add_argument('--backbone', type=Path, default=os.environ.get('TEXT_JEPA_BACKBONE'))
    args = parser.parse_args()
    bundle = verify_inputs()
    if args.kind == 'verify-data':
        print(f"Verified {len(bundle['files'])} bundled files, including decompressed probe labels.")
        return
    if args.backbone is None or not args.backbone.is_dir():
        parser.error('Set TEXT_JEPA_BACKBONE or --backbone to the pinned local RoBERTa snapshot')
    run = args.run_dir.resolve()
    if (run / 'run.json').exists() or run.exists():
        parser.error('Choose a new run directory; existing experiments are never overwritten')
    if args.kind == 'world-model':
        command = prepare_world_model(run, args.config, args.dataset, args.backbone)
    else:
        command = prepare_probes(run, args.checkpoint, args.backbone)
    import shlex
    print('Prepared a fresh run; no training was started. Run on a GPU:')
    print(shlex.join(command))


if __name__ == '__main__':
    main()
