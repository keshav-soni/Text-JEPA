"""Read released task files and select deterministic per-task panels."""
from collections import defaultdict
import gzip
import json
import random


def rows(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def task_rows(data, split, rollout=False):
    families = ('rollout',) if rollout else ('state', 'inverse', 'planning', 'reconstruction')
    for family in families:
        path = data / f'{family}_{split}.jsonl.gz'
        if path.exists():
            yield from rows(path)


def select_panel(data, split, tasks, limit, rollout=False):
    groups = defaultdict(list)
    for row in task_rows(data, split, rollout):
        if not tasks or row['task'] in tasks:
            groups[row['task']].append(row)
    missing = set(tasks) - groups.keys()
    if missing:
        raise ValueError(f'No rows for {sorted(missing)} in {split}')
    if limit is not None and limit < 1:
        raise ValueError('Panel size must be positive')
    selected = []
    for task, items in sorted(groups.items()):
        if limit and limit < len(items):
            items = random.Random(f'decoder-tasks-v1/{split}/{task}').sample(items, limit)
        selected.extend(items)
    return selected
