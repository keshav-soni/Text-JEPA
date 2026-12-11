"""Collect fresh ScienceWorld expert replays on official, variation-disjoint splits."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from scienceworld import ScienceWorldEnv
from prepare_scienceworld import variation_splits, write_episode
from replay_scienceworld import replay

TASKS = ('boil', 'melt', 'freeze', 'change-the-state-of-matter-of',
         'measure-melting-point-known-substance', 'measure-melting-point-unknown-substance')
SPLITS = ('train', 'dev', 'test')


class ExpertEnvironment(ScienceWorldEnv):
    def get_valid_action_object_combinations(self):
        # env.step includes this expensive, unused affordance list in its info dict.
        # Commands come from get_gold_action_sequence; keep all simulator state updates.
        return []


def initialize_worker():
    global simulator
    simulator = ExpertEnvironment()


def collect_one(job):
    split, task, variation, attempt, cache = job
    key = f'{task}/{variation}/replay-{attempt}'
    path = cache / split / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text())
    trace = replay(simulator, task, variation)
    row = dict(split=split, task=task, variation=variation, attempt=attempt,
               trajectory_id=key, score=trace.get('score'), done=trace.get('done'))
    if trace.get('done') and trace.get('score') == 100 and len(trace['transitions']) >= 3:
        trajectories, labels = io.StringIO(), io.StringIO()
        write_episode(trace, split, trajectories, labels, key)
        row['episode'] = json.loads(trajectories.getvalue())
        row['labels'] = json.loads(labels.getvalue())
    else:
        row['reason'] = trace.get('error') or 'incomplete, unsuccessful, or shorter than K=3'
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    return row


def audit_dataset(out, official):
    """Verify episode alignment, expert outcomes, and split isolation before training."""
    all_games, all_ids, all_paths = set(), set(), set()
    train_prefixes = set()
    audit = {}
    for split in SPLITS:
        games, ids, paths, prefixes = set(), set(), set(), set()
        rooms, holding = Counter(), Counter()
        windows = 0
        overlapping_windows = 0
        trajectory_path = out / f'{split}.jsonl'
        label_path = out / f'{split}_labels.jsonl'
        with trajectory_path.open() as traces, label_path.open() as labels:
            for raw, raw_labels in zip(traces, labels, strict=True):
                ep, aligned = json.loads(raw), json.loads(raw_labels)
                steps, states = ep['steps'], aligned['states']
                tid, gid = ep['trajectory_id'], ep['task_id']
                fingerprint = hashlib.sha256(json.dumps(steps, sort_keys=True).encode()).digest()
                if (ep['official_split'] != split or ep['split'] != split or gid not in official[split]
                        or ep['task_type'] not in TASKS or not ep['done'] or ep['score'] != 100
                        or tid != aligned['trajectory_id'] or tid in ids or tid in all_ids
                        or fingerprint in paths or fingerprint in all_paths or gid in all_games
                        or len(steps) != len(states) or len(steps) < 4 or steps[-1]['action'] is not None
                        or any(not step['action'] for step in steps[:-1])):
                    raise ValueError(f'Invalid or overlapping {split} episode: {tid}')
                games.add(gid)
                ids.add(tid)
                paths.add(fingerprint)
                prefix = hashlib.sha256(json.dumps(ep['task_desc'].strip()).encode())
                for t, (step, state) in enumerate(zip(steps, states)):
                    prefix.update(json.dumps(step['obs'].strip()).encode())
                    if t >= 3:
                        key = prefix.digest()
                        prefixes.add(key)
                        overlapping_windows += key in train_prefixes
                        windows += 1
                    prefix.update(json.dumps(step['action']).encode())
                    rooms[state['room']] += 1
                    items = [line.strip() for line in state['inventory'].splitlines()[1:]]
                    holding[any(item not in ('', 'nothing', 'an orange') for item in items)] += 1
        all_games.update(games)
        all_ids.update(ids)
        all_paths.update(paths)
        if split == 'train':
            train_prefixes = prefixes
        audit[split] = dict(episodes=len(ids), variations=len(games), three_step_windows=windows,
                            distinct_full_prefix_windows=len(prefixes), windows_seen_in_train=overlapping_windows,
                            frames=sum(rooms.values()), rooms=dict(rooms), holding_other_item=dict(holding),
                            sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (trajectory_path, label_path)})
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path, help='Resumable per-replay records')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--windows', nargs=3, type=int, default=[37737, 4200, 4341])
    args = parser.parse_args()
    if args.out.exists() or min(args.windows) < 1 or args.workers < 1:
        parser.error('Choose a fresh output directory and positive budgets')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = ExpertEnvironment()
    try:
        official = {task: variation_splits(env, task) for task in TASKS}
    finally:
        env.close()
    # Shuffle only inside an official partition.
    populations = {s: [(t, v) for t in TASKS for v in sorted(official[t][s])] for s in SPLITS}
    report = dict(tasks=TASKS, scienceworld=version('scienceworld'), seed=42,
                  policy='Simulator gold path, no simplifications, score 100 and done, >=3 actions',
                  split_rule='Official task/variation. Reject duplicate observation/action episodes globally.',
                  official={s: sorted(f'{t}/{v}' for t,v in populations[s]) for s in SPLITS}, splits={})
    seen = set()
    with TemporaryDirectory(dir=args.out.parent) as temp, ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize_worker) as pool:
        out = Path(temp) / 'data'
        out.mkdir()
        for split, target in zip(SPLITS, args.windows):
            stats = Counter()
            games = set()
            by_task = Counter()
            with (out/f'{split}.jsonl').open('w') as episodes, (out/f'{split}_labels.jsonl').open('w') as labels:
                attempt = 0
                while stats['windows'] < target or len(by_task) < len(TASKS):
                    order = populations[split].copy()
                    random.Random(f'42/{split}/{attempt}').shuffle(order)
                    jobs = [(split, t, v, attempt, args.cache) for t,v in order]
                    before = stats['windows']
                    for offset in range(0, len(jobs), args.workers * 4):
                        for row in pool.map(collect_one, jobs[offset:offset + args.workers * 4]):
                            if stats['windows'] >= target and row['task'] in by_task:
                                continue
                            stats['attempted'] += 1
                            if 'episode' not in row:
                                stats['failed'] += 1
                                continue
                            ep = row['episode']
                            signature = hashlib.sha256(json.dumps(ep['steps'], sort_keys=True).encode()).hexdigest()
                            if signature in seen:
                                stats['duplicate'] += 1
                                continue
                            seen.add(signature)
                            games.add(ep['task_id'])
                            by_task[ep['task_type']] += 1
                            episodes.write(json.dumps(ep)+'\n')
                            labels.write(json.dumps(row['labels'])+'\n')
                            stats.update(episodes=1, windows=len(ep['steps'])-3)
                        print(split, 'pass', attempt+1, dict(stats), flush=True)
                        if stats['windows'] >= target and len(by_task) == len(TASKS):
                            break
                    if before == stats['windows']:
                        raise RuntimeError(f'No additional unique successful {split} episodes in this pass')
                    attempt += 1
            if set(by_task) != set(TASKS):
                raise RuntimeError(f'Missing tasks in {split}: {set(TASKS)-set(by_task)}')
            report['splits'][split] = dict(**stats, variations=len(games), by_task=by_task,
                                          target_windows=target, passes=attempt)
        report['audit'] = audit_dataset(out, report['official'])
        (out/'collection.json').write_text(json.dumps(report, indent=2)+'\n')
        out.rename(args.out)


if __name__ == '__main__':
    main()
