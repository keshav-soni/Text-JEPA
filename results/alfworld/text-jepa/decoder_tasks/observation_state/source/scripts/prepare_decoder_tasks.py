"""Build grounded decoder tasks by replaying ALFWorld from the exact prefix of each example."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import tempfile

from import_agentg2 import load_manifests
from state_probe_common import decode_state, digest, records, save

ROOT = Path(__file__).resolve().parents[1]
ENTITY = r'[a-z][a-z0-9]* \d+'
PROMPTS = {
    'agent_location': 'Name one numbered receptacle at your current position. Answer none if there is none.',
    'holding': 'Which numbered object are you holding? Answer none if empty-handed.',
    'previous_valid': 'Was your immediately preceding command admissible? Answer yes or no.',
    'inverse': 'Which single ALFWorld command took you from the first state to the second? Output only the command.',
    'next_action': 'Goal: {goal}\nWhat is one next action towards this goal? Output one ALFWorld command.',
    'plan': 'Goal: {goal}\nGive a sequence of ALFWorld commands to finish this goal, one command per line.',
}


def writeline(stream, value):
    stream.write(json.dumps(value, separators=(',', ':')) + '\n')


def invalid_probe(state, names, rng):
    # Try one syntactically ordinary command using an actual entity of this game.
    candidates = sorted('open ' + names[f.arguments[0].name] for f in state['_facts']
                        if f.name == 'openable')
    candidates = [cmd for cmd in candidates if cmd not in state.admissible_commands]
    if not candidates:
        candidates = sorted('go to ' + names[f.arguments[0].name] for f in state['_facts']
                            if f.name == 'objecttype' and
                            'go to ' + names[f.arguments[0].name] not in state.admissible_commands)
    return rng.choice(candidates)


def ground(state, names, knowledge, t):
    oracle = decode_state(state['_facts'], names)
    holding = [names[k] for k in oracle['held_object_ids']]
    assert len(holding) <= 1
    parent = defaultdict(set)
    for fact in state['_facts']:
        if fact.name in ('inreceptacle', 'inreceptacleobject'):
            obj, rec = [names[arg.name] for arg in fact.arguments]
            parent[obj].add(rec)
    for obj in holding:
        parent[obj] = {'inventory'}

    obs = state.feedback.lower()
    # Record only relations directly stated in feedback. Unseen contents of closed
    # containers are present in the oracle but cannot establish a question.
    listing = re.search(r'(?:on the (' + ENTITY + r')|in it), you see ([^.]+)\.', obs)
    if listing:
        match = re.search(r'(?:you open the |you arrive at |the )(' + ENTITY + r')\.', obs)
        rec = listing[1] or (match[1] if match else None)
        if rec:
            for obj in re.findall(ENTITY, listing[2]):
                if rec in parent[obj]:
                    knowledge[obj] = (rec, t)
    move = re.search(r'you move the (' + ENTITY + r') to the (' + ENTITY + r')\.', obs)
    if move and move[2] in parent[move[1]]:
        knowledge[move[1]] = (move[2], t)
    for obj in holding:
        if re.search(r'\b' + re.escape(obj) + r'\b', obs):
            knowledge[obj] = ('inventory', t)
    for obj, (rec, _) in list(knowledge.items()):
        if rec not in parent[obj]:
            del knowledge[obj]
    return dict(location=sorted(oracle['current_receptacle_names']), holding=holding,
                known=dict(knowledge))


def replay_game(job):
    split, episodes, path, cache = job
    if cache.exists():
        return
    import numpy as np
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
    output = []
    game_hash = digest(path)
    for ep in episodes:
        seed = ep['seed']
        random.seed(seed)
        np.random.seed(seed)
        if split != 'test':
            assert game_hash == ep['game_sha256']
        env = textworld.start(str(path), request_infos=textworld.EnvInfos(
            won=True, facts=True, admissible_commands=True), wrappers=[AlfredDemangler, AlfredInfos])
        try:
            env.seed(seed)
            state = env.reset()
            goal = re.search(r'Your task is to:\s*([^\n]+)', state.feedback)[1].strip()
            names = {key:info.name for key,info in state['_entity_infos'].items()}
            if split == 'test':
                commands = list(json.loads(path.read_text())['walkthrough'])
                rng = random.Random(ep['trajectory_id'])
                probe_at = rng.randrange(len(commands))
            else:
                assert goal == ep['goal']
                commands = [s['action'] for s in ep['steps'][:-1]]
            frames, knowledge = [], {}
            t = 0
            while True:
                frame = ground(state, names, knowledge, t)
                if split != 'test':
                    assert state.feedback == ep['steps'][t]['obs']
                if split == 'test' and t == probe_at:
                    commands.insert(t, invalid_probe(state, names, rng))
                cmd = commands[t] if t < len(commands) else None
                frame.update(obs=state.feedback, action=cmd)
                frames.append(frame)
                if cmd is None:
                    assert state.won
                    break
                valid = cmd in state.admissible_commands
                if split == 'test':
                    assert valid == (t != probe_at), (path, t, cmd)
                else:
                    assert valid == ep['steps'][t]['valid_action']
                frame['valid'] = valid
                previous = set(state['_facts']) if not valid else None
                state, _, done = env.step(cmd)
                assert bool(done) == (t == len(commands)-1)
                if not valid:
                    assert previous == set(state['_facts'])
                t += 1
            output.append(dict(trajectory_id=ep['trajectory_id'], game=ep['game'], seed=seed, goal=goal,
                               task_type=ep['task_type'], game_sha256=game_hash, steps=frames))
        finally:
            env.close()
    save(cache, output)


def emit(episodes, split, files, counters, offset):
    for ep in episodes:
        steps = ep['steps']
        tid = ep['trajectory_id']
        valid_suffix = [s['action'] for s in steps[:-1] if s['valid']]
        valid_seen = 0
        for t, s in enumerate(steps):
            row = offset['current']
            offset['current'] += 1
            current = dict(view='current', row=row)
            frame = dict(trajectory_id=tid, timestep=t, game=ep['game'], task_type=ep['task_type'],
                         split=split, obs=s['obs'], action=s['action'], goal=ep['goal'], current=row)
            writeline(files['frames'], frame)

            def add(task, answers, family='state', prompt=None, inputs=None, **meta):
                example = dict(id=f'{tid}/{t}/{task}', trajectory_id=tid, timestep=t, game=ep['game'],
                               task_type=ep['task_type'], task=task, inputs=inputs or [current],
                               prompt=prompt or PROMPTS[task], answers=answers, **meta)
                writeline(files[split, family], example)
                counters[split][task] += 1

            add('agent_location', s['location'] or ['none'])
            add('holding', s['holding'] or ['none'])
            if t:
                prev = steps[t-1]
                add('previous_valid', ['yes' if prev['valid'] else 'no'])
                if not prev['valid']:
                    counters[split]['previous_invalid'] += 1
                # Both are ordinary Text-JEPA history encodings. The successor includes this command.
                add('inverse', [prev['action']], family='inverse', admissible=prev['valid'],
                    inputs=[dict(view='current', row=row-1), current])
            if s['known']:
                obj = random.Random(f'{tid}/{t}/object').choice(sorted(s['known']))
                rec, evidence = s['known'][obj]
                add('object_location', [rec], prompt=f'Where is {obj}? Give its numbered container or support, or inventory if held.',
                    object=obj, evidence_timestep=evidence)
                if evidence < t:
                    counters[split]['object_location_from_memory'] += 1
            if split != 'train' and s['action'] is not None:
                suffix = valid_suffix[valid_seen:]
                assert suffix
                add('next_action', [suffix[0]], family='planning', prompt=PROMPTS['next_action'].format(goal=ep['goal']))
                add('plan', ['\n'.join(suffix)], family='planning', prompt=PROMPTS['plan'].format(goal=ep['goal']))
            valid_seen += int(s.get('valid', False))
        assert valid_seen == len(valid_suffix)
        counters[split]['trajectories'] += 1
        counters[split]['frames'] += len(steps)


def build(args):
    m = json.loads((args.decoder/'run.json').read_text())
    assert digest(args.corpus) == m['dataset_sha256'] and digest(args.split) == m['split_sha256']
    split = json.loads(args.split.read_text())
    manifests, hashes = load_manifests(args.assets)
    assert digest(ROOT/'data/manifests/alfworld/valid_seen.json') == hashes['valid_seen']
    groups = defaultdict(list)
    for ep in records(args.corpus):
        game = ep['task_id']
        use = {'probe_train':'train', 'probe_eval':'dev'}[split['assignment'][ep['trajectory_id']]]
        assert game in manifests['train'] and ep['success']
        groups[use, game].append(dict(game=game, seed=ep['source']['seed'], game_sha256=ep['source']['game_sha256'],
                                 task_type=ep['task_type'], trajectory_id=ep['trajectory_id'], steps=ep['steps'], goal=ep['task_desc']))
    for game, info in manifests['valid_seen'].items():
        tid = hashlib.sha256(('decoder-valid-seen-v1/'+game).encode()).hexdigest()
        groups['test', game].append(dict(game=game, seed=42, task_type=info['task_type'], trajectory_id=tid))
    subsets = {part:{game for subset,game in groups if subset==part} for part in ('train','dev','test')}
    assert set.isdisjoint(subsets['train'], subsets['dev'])
    assert subsets['test'].isdisjoint(subsets['train'] | subsets['dev'])
    replay_code = ''.join(inspect.getsource(f) for f in [replay_game, ground, invalid_probe]) + ENTITY
    version = hashlib.sha256((replay_code+m['dataset_sha256']+m['split_sha256']+hashes['valid_seen']).encode()).hexdigest()
    cache = args.cache/version
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for (part, game), eps in groups.items():
        official = 'valid_seen' if part == 'test' else 'train'
        path = args.assets/manifests[official][game]['game_file']
        jobs.append((part, eps, path.resolve(), cache/(hashlib.sha256(game.encode()).hexdigest()+'.json')))
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(replay_game,jobs,chunksize=3),1):
            if i % 250 == 0:
                print(f'Replayed {i}/{len(jobs)} games', flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp)/'data'
        out.mkdir()
        counts = {part:Counter() for part in subsets}
        offset = Counter()
        with ExitStack() as stack:
            files = {}
            def writer(name):
                return stack.enter_context(gzip.open(out/name, 'wt', compresslevel=6))
            files['frames'] = writer('frames.jsonl.gz')
            for part in counts:
                for family in ['state','inverse'] + ([] if part=='train' else ['planning']):
                    files[part, family] = writer(f'{family}_{part}.jsonl.gz')
            for part, _, _, path in jobs:
                emit(json.loads(path.read_text()), part, files, counts, offset)
        save(out/'manifest.json', dict(counts=counts, games={k:len(v) for k,v in subsets.items()},
             views=offset, dataset_sha256=m['dataset_sha256'], split_sha256=m['split_sha256'],
             test_manifest_sha256=hashes['valid_seen'], generator_sha256=digest(__file__),
             sha256={p.name:digest(p) for p in sorted(out.glob('*.gz'))}))
        os.rename(out, args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=ROOT/'data/trajectories/alfworld_train.jsonl')
    parser.add_argument('--split', type=Path, default=ROOT/'runs/modernbert_fixed_mean_b64_6k/split.json')
    parser.add_argument('--decoder', type=Path, default=ROOT/'runs/modernbert_mean_observation_reconstruction')
    parser.add_argument('--assets', type=Path, default=ROOT/'.cache/runtime/alfworld')
    parser.add_argument('--cache', type=Path, default=ROOT/'runs/decoder_tasks/replay')
    parser.add_argument('--out', type=Path, default=ROOT/'data/decoder_tasks/alfworld')
    parser.add_argument('--workers', type=int, default=7)
    build(parser.parse_args())
