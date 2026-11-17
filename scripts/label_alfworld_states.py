"""Replay existing training trajectories, verifying text and attaching oracle labels."""
import argparse
from collections import Counter
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

from import_agentg2 import load_manifests, staged_games
from state_probe_common import decode_state, digest, make_split, rollout_split, records, save


def replay_one(arguments):
    episode, game_file = arguments
    import numpy as np
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
    random.seed(episode['source']['seed'])
    np.random.seed(episode['source']['seed'])
    if digest(game_file) != episode['source']['game_sha256']:
        raise ValueError('Game hash differs from original replay')
    env = textworld.start(str(game_file), request_infos=textworld.EnvInfos(
        facts=True, won=True, admissible_commands=True, extras=['gamefile']),
        wrappers=[AlfredDemangler(shuffle=False), AlfredInfos])
    try:
        env.seed(episode['source']['seed'])
        state = env.reset()
        if Path(state['extra.gamefile']).resolve() != game_file.resolve():
            raise ValueError('Reset returned wrong game')
        labelled_steps = []
        for index, step in enumerate(episode['steps']):
            if state.feedback != step['obs']:
                raise ValueError(f"Observation mismatch {episode['task_id']}:{index}")
            if 'extra.expert_plan' in state:
                raise ValueError('Unexpected expert wrapper')
            names = {key: info.name for key, info in state['_entity_infos'].items()}
            labels = decode_state(state['_facts'], names)
            labelled_steps.append(dict(step, state_labels=labels))
            if step['action'] is not None:
                valid = step['action'] in state['admissible_commands']
                if valid != step['valid_action']:
                    raise ValueError('Validity changed')
                state, reward, done = env.step(step['action'])
                if (float(reward), bool(done), bool(state['won'])) != (
                        step['reward'], step['done'], step['success']):
                    raise ValueError('Transition outcome changed')
                if step['no_op'] and decode_state(state['_facts'], names) != labels:
                    raise ValueError('Invalid command changed state')
            elif index != len(episode['steps'])-1:
                raise ValueError('Nonterminal null action')
        if not state['won']:
            raise ValueError('Replay did not succeed')
        return dict(episode, steps=labelled_steps)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run/'run.json').read_text())
    source = Path(manifest['dataset'])
    if digest(source) != manifest['dataset_sha256']:
        raise ValueError('Dataset hash changed')
    episodes = records(source)
    manifests, hashes = load_manifests(Path(manifest['data_root']))
    for ep in episodes:
        if ep['task_id'] not in manifests['train'] or ep['split'] != ep['official_split'] or ep['split'] != 'train':
            raise ValueError('Nontraining episode')
    split = (rollout_split if manifest.get('workflow') == 'rollout_probes' else make_split)(episodes, seed=manifest['seed'])
    if (run/'split.json').exists():
        assert json.loads((run/'split.json').read_text()) == split
    else:
        save(run/'split.json', split)
    selected = episodes
    if args.preflight:
        by_type = {}
        for ep in episodes:
            by_type.setdefault(ep['task_type'], ep)
        selected = list(by_type.values())
        noop = next(ep for ep in episodes if ep['no_op_transitions'])
        if noop['trajectory_id'] not in {ep['trajectory_id'] for ep in selected}:
            selected.append(noop)
        audit = run/'location_ambiguity_audit.json'
        if audit.exists():
            shared_games = {row['task_id'] for row in json.loads(audit.read_text())['games'][:5]}
            selected += [ep for ep in episodes if ep['task_id'] in shared_games and
                         ep['trajectory_id'] not in {row['trajectory_id'] for row in selected}]
    prefix = 'preflight_' if args.preflight else ''
    journal = run/(prefix+'label_journal.jsonl')
    # Each line is appended and fsynced before being considered complete.
    if journal.exists():
        payload = journal.read_bytes()
        if payload and not payload.endswith(b'\n'):
            with journal.open('r+b') as stream:
                stream.truncate(payload.rfind(b'\n')+1)
    completed = {ep['trajectory_id']: ep for ep in records(journal)} if journal.exists() else {}
    if len(completed) != (len(records(journal)) if journal.exists() else 0):
        raise ValueError('Duplicate journal records')
    for ep in selected:
        if ep['trajectory_id'] in completed:
            old = completed[ep['trajectory_id']]
            assert dict(old, steps=[{k:v for k,v in step.items() if k!='state_labels'} for step in old['steps']]) == ep
    pending = [ep for ep in selected if ep['trajectory_id'] not in completed]
    games = [manifests['train'][ep['task_id']] for ep in pending]
    start = time.monotonic()
    with staged_games(Path(manifest['data_root']), games) as local:
        work = [(ep, local/manifests['train'][ep['task_id']]['game_file']) for ep in pending]
        with mp.get_context('spawn').Pool(args.workers, maxtasksperchild=25) as pool, journal.open('a') as stream:
            for ep in pool.imap_unordered(replay_one, work, chunksize=1):
                stream.write(json.dumps(ep)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
                completed[ep['trajectory_id']] = ep
                if len(completed)%100 == 0 or len(completed)==len(selected):
                    progress = dict(stage=prefix+'relabel', completed=len(completed), total=len(selected),
                                    elapsed_seconds=time.monotonic()-start)
                    save(run/'progress.json', progress)
                    print(json.dumps(progress), flush=True)
    labelled = [completed[ep['trajectory_id']] for ep in selected]
    path = run/(prefix+'labelled_trajectories.jsonl')
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        for ep in labelled:
            stream.write(json.dumps(ep)+'\n')
    temporary.replace(path)
    frames = [step for ep in labelled for step in ep['steps']]
    summary = dict(complete=True, trajectories=len(labelled), frames=len(frames),
                   transitions=sum(len(ep['steps'])-1 for ep in labelled),
                   holding_counts=dict(Counter(str(step['state_labels']['holding_anything']) for step in frames)),
                   receptacle_positive_counts=dict(Counter(kind for step in frames
                       for kind in step['state_labels']['current_receptacle_types'])),
                   no_receptacle_frames=sum(not step['state_labels']['at_any_receptacle'] for step in frames),
                   colocated_multiple_type_frames=sum(len(step['state_labels']['current_receptacle_types'])>1 for step in frames),
                   location_label_policy='all_colocated_types_true',
                   dataset_sha256=digest(source), labelled_sha256=digest(path),
                   split_sha256=digest(run/'split.json'), training_manifest_sha256=hashes['train'],
                   observation_and_transition_matches=True, label_time='after observation t; before action t',
                   packages={name:importlib.metadata.version(name) for name in ['alfworld','textworld']})
    save(run/(prefix+'labels_summary.json'), summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
