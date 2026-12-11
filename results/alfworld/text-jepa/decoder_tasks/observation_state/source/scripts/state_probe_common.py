"""Auditable ALFWorld state labels and episode-disjoint probe partitions."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

NO_RECEPTACLE = '__no_receptacle__'
PREDICATES = {'atlocation', 'receptacleatlocation', 'receptacletype', 'holds', 'holdsany'}


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def decode_state(facts, entity_names=None):
    """Join raw predicates by stable entity ID; never infer state from commands."""
    entity_names = entity_names or {}
    relevant = sorted([fact.name, [arg.name for arg in fact.arguments]]
                      for fact in facts if fact.name.lower() in PREDICATES)
    by_name = defaultdict(list)
    for name, args in relevant:
        by_name[name.lower()].append(args)
    positions = by_name['atlocation']
    if len(positions) != 1:
        raise ValueError(f'Expected exactly one agent position: {positions}')
    agent, location = positions[0]
    held = sorted(args[1] for args in by_name['holds'] if args[0] == agent)
    holds_any = [agent] in by_name['holdsany']
    if bool(held) != holds_any:
        raise ValueError('holds and holdsAny disagree')
    receptacles = sorted(args[0] for args in by_name['receptacleatlocation'] if args[1] == location)
    types = {}
    for receptacle, kind in by_name['receptacletype']:
        kind = kind.lower().removesuffix('type')
        if receptacle in types and types[receptacle] != kind:
            raise ValueError('Receptacle has multiple types')
        types[receptacle] = kind
    if any(rec not in types for rec in receptacles):
        raise ValueError('Missing receptacle type')
    current_types = {types[rec] for rec in receptacles}
    return dict(holding_anything=holds_any,
                current_receptacle_types=sorted(current_types),
                at_any_receptacle=bool(current_types),
                agent_id=agent, location_id=location, held_object_ids=held,
                current_receptacle_ids=receptacles,
                current_receptacle_names=[entity_names.get(rec, rec) for rec in receptacles],
                source_facts=relevant)


def make_split(episodes, seed=42, fraction=.2):
    """Stratify game groups by task type, using largest-remainder allocation."""
    groups = defaultdict(list)
    for episode in episodes:
        if episode['split'] != 'train' or episode['official_split'] != 'train':
            raise ValueError('Only official training trajectories are allowed')
        groups[episode['task_id']].append(episode)
    strata = defaultdict(list)
    for game, rows in groups.items():
        task_types = {row['task_type'] for row in rows}
        if len(task_types) != 1:
            raise ValueError('Task type differs within one game')
        strata[next(iter(task_types))].append(game)
    target = math.ceil(len(groups) * fraction)
    quota = {kind: int(len(games) * fraction) for kind, games in strata.items()}
    remainder = sorted(strata, key=lambda kind: (-(len(strata[kind])*fraction-quota[kind]), kind))
    for kind in remainder[:target - sum(quota.values())]:
        quota[kind] += 1
    heldout = set()
    rng = random.Random(seed)
    for kind, games in sorted(strata.items()):
        games = sorted(games)
        rng.shuffle(games)
        heldout.update(games[:quota[kind]])
    assignment = {ep['trajectory_id']: 'probe_eval' if ep['task_id'] in heldout else 'probe_train'
                  for ep in episodes}
    if len(assignment) != len(episodes):
        raise ValueError('Duplicate trajectory IDs')
    return dict(seed=seed, requested_eval_fraction=fraction, grouping='task_id', stratification='task_type',
                assignment=assignment, counts=dict(Counter(assignment.values())),
                eval_game_ids=sorted(heldout), train_game_ids=sorted(groups.keys()-heldout),
                task_type_counts={kind: dict(Counter(assignment[ep['trajectory_id']]
                     for game in games for ep in groups[game])) for kind, games in strata.items()})


def rollout_split(episodes, seed=42):
    """Sample games within task types, targeting 10% of episodes in each type."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode['task_id']].append(episode)
    strata = defaultdict(list)
    for game, rows in groups.items():
        if len({row['task_type'] for row in rows}) != 1:
            raise ValueError(f'Inconsistent task type for {game}')
        strata[rows[0]['task_type']].append(game)
    rng = random.Random(seed)
    validation = set()
    for games in strata.values():
        games.sort()
        rng.shuffle(games)
        target = round(sum(len(groups[g]) for g in games) * .1)
        selected = 0
        for game in games:
            size = len(groups[game])
            if selected + size <= target:
                validation.add(game)
                selected += size
            if selected == target:
                break
    assignment = {ep['trajectory_id']: 'probe_eval' if ep['task_id'] in validation else 'probe_train'
                  for ep in episodes}
    if len(assignment) != len(episodes) or not validation or len(validation) == len(groups):
        raise ValueError('Expected unique episodes and two nonempty game partitions')
    return dict(seed=seed, grouping='task_id', stratification='task_type', requested_eval_fraction=.1,
                train_game_ids=sorted(groups.keys()-validation), eval_game_ids=sorted(validation),
                assignment=assignment, counts=dict(Counter(assignment.values())))
