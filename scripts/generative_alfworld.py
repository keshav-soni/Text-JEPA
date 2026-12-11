"""Public ALFWorld episodes and the Qwen history-only transition interface."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import random

from decoder_task_io import rows
from state_probe_common import digest, save

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/decoder_tasks/alfworld'
RUN = ROOT/'runs/generative_alfworld'
RESULT = ROOT/'results/alfworld/generative_wm'
HF_CACHE = Path(os.environ.get('HF_HOME', ROOT/'.cache/runtime/hf-home'))
BASE = HF_CACHE/'hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
SYSTEM = ('You are the ALFWorld environment. Given the interaction so far and the attempted '
          'command, return only the next environment observation.')


def environment_name(manifest):
    return {"alfworld": "ALFWorld", "scienceworld": "ScienceWorld", "babyai": "BabyAI-Text"}[
        manifest.get("environment", "alfworld")
    ]


@dataclass(frozen=True)
class Episode:
    """Identifiers are used for sampling and scoring only."""
    tid: str
    game: str
    kind: str
    goal: str
    observations: tuple
    actions: tuple


def episodes(data=DATA):
    manifest = json.loads((data/'manifest.json').read_text())
    science = manifest.get('environment') == 'scienceworld'
    file = data/'frames.jsonl.gz'
    assert digest(file) == manifest['sha256'][file.name]
    groups = defaultdict(list)
    for f in rows(file):
        groups[f['split'], f['trajectory_id']].append(f)
    result = defaultdict(dict)
    for (split, tid), steps in groups.items():
        f = steps[0]
        assert [s['timestep'] for s in steps] == list(range(len(steps)))
        actions = tuple(s['action'] for s in steps[:-1])
        assert all(actions) and steps[-1]['action'] is None
        kind = f['game'].split('/')[0] if science else f['task_type']
        result[split][tid] = Episode(tid, f['game'], kind, f['goal'],
                                     tuple(s['obs'] for s in steps), actions)
    ids = {}
    for split, traces in result.items():
        ids[split] = {e.game for e in traces.values()}
        if not science:
            assert len(ids[split]) == manifest['games'][split]
        counts = manifest['counts'][f'inverse_{split}' if science else split]
        assert sum(len(e.actions) for e in traces.values()) == counts['inverse']
    assert sum(map(len,ids.values())) == len(set.union(*ids.values()))
    return result


def sample_games(traces, per_type, seed):
    """Sample independent games, then one trajectory per game, without outcome selection."""
    if per_type == 0:
        return sorted(traces)
    strata = defaultdict(lambda: defaultdict(list))
    for ep in traces.values():
        strata[ep.kind][ep.game].append(ep.tid)
    rng = random.Random(seed)
    return [rng.choice(sorted(games[g])) for _, games in sorted(strata.items())
            for g in rng.sample(sorted(games), min(per_type, len(games)))]


def demonstrations(train, shots, seed):
    if not shots:
        return []
    rng = random.Random(seed)
    by_game = defaultdict(list)
    for ep in train.values():
        by_game[ep.game].append(ep.tid)
    return [train[rng.choice(sorted(by_game[g]))] for g in rng.sample(sorted(by_game), shots)]


def action_turn(goal, initial, action, first):
    if first:
        return f'Goal: {goal}\nInitial observation: {initial}\nAction: {action}'
    return f'Action: {action}'


class Chat:
    """Use Qwen's non-thinking generation prefix at *every* supervised action."""
    def __init__(self, tok, demos=(), environment='ALFWorld'):
        self.tok = tok
        system = SYSTEM.replace('ALFWorld', environment)
        for i, ep in enumerate(demos,1):
            turns = [f'Example episode {i}', f'Goal: {ep.goal}', f'Initial observation: {ep.observations[0]}']
            for action, obs in zip(ep.actions, ep.observations[1:], strict=True):
                turns.extend([f'Action: {action}', f'Observation: {obs}'])
            system += '\n\n' + '\n'.join(turns)
        if demos:
            system += '\n\nEnd examples. The user will now begin a separate episode.'
        self.system = system
        self.newline = tok.encode('\n', add_special_tokens=False)

    @lru_cache(maxsize=16384)
    def user(self, content, first):
        messages = [dict(role='system',content=self.system)] if first else []
        messages.append(dict(role='user',content=content))
        return self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=False)

    @lru_cache(maxsize=32768)
    def answer(self, observation):
        return self.tok.encode(observation, add_special_tokens=False) + [self.tok.eos_token_id]

    def training(self, ep):
        ids, labels = [], []
        for t, (act, obs) in enumerate(zip(ep.actions, ep.observations[1:], strict=True)):
            user = self.user(action_turn(ep.goal, ep.observations[0], act, t==0), t==0)
            target = self.answer(obs)
            ids.extend(user + target + self.newline)
            labels.extend([-100]*len(user) + target + [-100]*len(self.newline))
        return ids, labels

    def prefix(self, ep, start):
        ids = []
        for t in range(start+1):
            ids.extend(self.user(action_turn(ep.goal, ep.observations[0], ep.actions[t], t==0), t==0))
            if t < start:
                ids.extend(self.answer(ep.observations[t+1]) + self.newline)
        return ids


def run_config(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f'Configuration differs from {path}')
    save(path,config)
