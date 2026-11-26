"""Score short answers and replay proposed ALFWorld plans from the original simulator state."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from decoder_task_io import rows, task_rows
from import_agentg2 import open_environment
from prepare_decoder_tasks import ROOT
from state_probe_common import save


def normalized(text):
    return ' '.join(text.strip().lower().rstrip('.').split())


def execute(env, state, commands):
    """Stop at the first invalid action or at success."""
    for cmd in commands:
        if cmd not in state.admissible_commands:
            return False, False
        state, _, done = env.step(cmd)
        if done:
            return True, bool(state.won)
    return bool(commands), bool(state.won)


def score(data, assets, split, predictions):
    examples = {}
    groups = defaultdict(list)
    for r in task_rows(data, split):
        examples[r['id']] = r
        groups[r['task']].append(r)
    if not predictions or not predictions.keys() <= examples.keys():
        raise ValueError('Predictions must contain IDs from the selected split')
    measurements = defaultdict(lambda: defaultdict(list))
    planning = defaultdict(lambda: defaultdict(list))
    for key, pred in predictions.items():
        r = examples[key]
        task = r['task']
        answers = [normalized(a) for a in r['answers']]
        guess = normalized(pred)
        metrics = measurements[task]
        exact = guess in answers
        if task == 'plan':
            # Preserve command boundaries when scoring sequence agreement.
            exact = ([normalized(x) for x in pred.splitlines() if x.strip()] ==
                     [normalized(x) for x in r['answers'][0].splitlines()])
        metrics['reference_match'].append(exact)
        if task == 'previous_valid':
            metrics['recall_'+answers[0]].append(exact)
        elif task == 'holding':
            metrics['match_empty' if answers == ['none'] else 'match_held_object'].append(exact)
        elif task == 'object_location':
            metrics['match_current_evidence' if r['evidence_timestep']==r['timestep'] else 'match_earlier_evidence'].append(exact)
        elif task == 'inverse':
            verb = answers[0].split()[0]
            metrics['verb_match'].append(bool(guess) and guess.split()[0] == verb)
            metrics['command_match_verb_'+verb].append(exact)
            metrics['match_admissible' if r['admissible'] else 'match_invalid'].append(exact)
        elif task in ('next_action','plan'):
            planning[r['trajectory_id']][r['timestep']].append((task,pred))
    if planning:
        frames = defaultdict(list)
        for r in rows(data/'frames.jsonl.gz'):
            if r['trajectory_id'] in planning:
                frames[r['trajectory_id']].append(r)
        for tid, starts in planning.items():
            trace = frames[tid]
            part = 'valid_seen' if split == 'test' else 'train'
            path = assets/'json_2.1.1'/part/trace[0]['game']/'game.tw-pddl'
            env = open_environment(path.resolve())
            try:
                for t, items in starts.items():
                    env.seed(42)
                    state = env.reset()
                    for f in trace[:t]:
                        state, _, _ = env.step(f['action'])
                    assert state.feedback == trace[t]['obs']
                    # Check the single action before the plan mutates this simulator.
                    for task, pred in sorted(items):
                        if task == 'next_action':
                            measurements[task]['admissible'].append(normalized(pred) in state.admissible_commands)
                        else:
                            cmds = [normalized(x) for x in pred.splitlines() if x.strip()]
                            valid, won = execute(env,state,cmds)
                            measurements[task]['executable'].append(valid)
                            measurements[task]['goal_success'].append(won)
            finally:
                env.close()
    result = {}
    for task, metrics in sorted(measurements.items()):
        scores = {k:dict(n=len(v),score=mean(v)) for k,v in metrics.items()}
        if task == 'previous_valid' and 'recall_no' in metrics and 'recall_yes' in metrics:
            scores['balanced_accuracy'] = mean(scores[k]['score'] for k in ('recall_yes','recall_no'))
        if task == 'inverse':
            scores['macro_command_match_by_verb'] = mean(mean(v) for k,v in metrics.items()
                                                        if k.startswith('command_match_verb_'))
        result[task] = dict(scored=len(metrics['reference_match']), available=len(groups[task]), metrics=scores)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data/decoder_tasks/alfworld')
    p.add_argument('--assets', type=Path, default=ROOT/'.cache/runtime/alfworld')
    p.add_argument('--split', choices=['dev','test'], default='dev')
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    preds = {}
    for line in args.predictions.read_text().splitlines():
        row = json.loads(line)
        if row['id'] in preds:
            raise ValueError(f"Duplicate prediction {row['id']}")
        preds[row['id']] = row['prediction']
    save(args.out, score(args.data,args.assets,args.split,preds))
