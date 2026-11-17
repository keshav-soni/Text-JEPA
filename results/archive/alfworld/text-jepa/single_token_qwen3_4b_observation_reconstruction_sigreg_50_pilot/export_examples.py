"""Export saved final-panel generations without running inference or changing scores."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random

NAME = 'single_token_qwen3_4b_observation_reconstruction_sigreg_50_pilot'
ROOT = Path('/projects/bgzj/Text-JEPA/results')
DEST = ROOT / 'alfworld/text-jepa' / NAME
ARCHIVE = ROOT / 'archive/alfworld/text-jepa' / NAME
RUN = Path('/work/hdd/bgzj/skumar4/text-jepa/decoder-runs') / NAME
LABELS = {
    'correct': 'World-model encoded current state / predicted future state',
    'encoded_target': 'World-model encoded actual future state (reference)',
    'persistence': 'World-model encoded starting state (persistence)',
    'shuffled': 'Shuffled state from the next example in the fixed panel',
    'constant': 'Constant corpus mean state',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block(text):
    return '```text\n' + text + '\n```\n'


def main():
    manifest = json.loads((RUN / 'run.json').read_text())
    dataset = Path(manifest['dataset'])
    assert digest(dataset) == manifest['dataset_sha256']
    # Recreate the original metadata and sampling order using only the saved corpus.
    states, windows, actions = [], [], []
    with dataset.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            ep = json.loads(line)
            assert ep['split'] == ep['official_split'] == 'train'
            base = len(states)
            states.extend(dict(trajectory_id=ep['trajectory_id'], task_id=ep['task_id'],
                               timestep=t, obs=s['obs']) for t, s in enumerate(ep['steps']))
            for t in range(len(ep['steps']) - 3):
                windows.append([base + t + h for h in range(4)])
                actions.append([ep['steps'][t + h]['action'] for h in range(3)])
    rng = random.Random(42)
    panels = [rng.sample(range(n), min(256, n))
              for n in [len(states)] + [len(windows)] * 3]
    rows, selection, sources, files = [], {}, {}, {}
    constant = None
    text = [
        '# Saved observation reconstruction examples\n',
        'Final adapter update 1,000; frozen SIGReg-50 world model at update 3,000. '
        'All examples are **training-corpus diagnostics**. These are existing greedy '
        'generations copied verbatim; no new inference or random-vector control was run.\n',
        '[Example CSV](examples.csv) · [Experiment](README.md) · '
        f'[Original generations]({RUN}) · [Export verification]({ARCHIVE}/examples_verification.json)\n',
        'Each panel shows its first four saved examples, followed by the first additional '
        'exact reconstruction and the highest-word-F1 additional non-exact reconstruction '
        '(ties use panel order). This deliberate coverage of successes and failures is '
        'illustrative; use the full 256-example panel scores in README.md for performance.\n',
        'Current uses the encoded world-model state; future 1–3 use action-conditioned '
        'world-model rollouts from the stated starting timestep. Encoded-target decodes '
        'the actual future observation through the same encoder and adapter. Persistence '
        'decodes the starting state against that future target. Shuffled uses the next '
        'panel entry, cyclically, while retaining the original target. The constant control '
        'uses the corpus mean 64D encoded state (zero after adapter normalization), '
        '**not a random vector**. Observation/action context below is for readers; '
        'the decoder receives only its instruction and one continuous state token.\n',
        'Generations are unedited, including repetitions and unfinished sentences. '
        '`limit_hit=true` means generation did not terminate before the saved 387-token cap. '
        'The constant output is identical across all targets and is printed once here; '
        'the CSV repeats the full output for every selected target/control.\n',
    ]
    for h, panel in enumerate(panels):
        modes = ['correct', 'shuffled', 'constant'] + (['encoded_target', 'persistence'] if h else [])
        saved = {}
        for mode in modes:
            path = RUN / f'eval_001000_{h}_{mode}.json'
            d = json.loads(path.read_text())
            assert d['step'] == 1000 and d['scope'] == 'training_diagnostic'
            assert d['count'] == len(d['examples']) == len(panel) == 256
            saved[mode] = d['examples']
            sources[str(path)] = digest(path)
        correct = saved['correct']
        for j, index in enumerate(panel):
            target = states[index if h == 0 else windows[index][h]]
            for mode in modes:
                e = saved[mode][j]
                assert all(e[k] == v for k, v in target.items())
                assert e['target'] == target['obs']
                assert e['exact_match'] == float(e['generated'] == e['target'])
                a, b = Counter(e['generated'].split()), Counter(e['target'].split())
                assert abs(e['word_f1'] - 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))) < 1e-12
            assert saved['shuffled'][j]['generated'] == correct[(j + 1) % len(panel)]['generated']
            value = saved['constant'][j]['generated']
            if constant is None:
                constant = value
                text += ['## Shared constant mean-state output\n', block(value)]
            assert value == constant
        selected = {j: 'first four in saved panel order' for j in range(4)}
        exact = next(j for j, e in enumerate(correct) if e['exact_match'] and j not in selected)
        selected[exact] = 'first additional exact reconstruction'
        partial = max((j for j, e in enumerate(correct) if not e['exact_match'] and j not in selected),
                      key=lambda j: correct[j]['word_f1'])
        selected[partial] = 'highest-word-F1 additional non-exact reconstruction'
        selection[str(h)] = selected
        text.append(f'## {"Current encoded state" if h == 0 else f"Predicted future: horizon {h}"}\n')
        for j, reason in selected.items():
            index = panel[j]
            target = states[index if h == 0 else windows[index][h]]
            start = states[index if h == 0 else windows[index][0]]
            sequence = [] if h == 0 else actions[index][:h]
            text += [f'### Panel example {j + 1} — {reason}\n',
                     f'Task: `{target["task_id"]}`; trajectory: `{target["trajectory_id"]}`; '
                     f'start timestep {start["timestep"]}, target timestep {target["timestep"]}.\n']
            if h:
                text += ['Starting observation:\n', block(start['obs']),
                         'Action sequence:\n', block('\n'.join(sequence))]
            text += ['Ground-truth observation:\n', block(target['obs'])]
            for mode in modes:
                e = saved[mode][j]
                source_j = (j + 1) % len(panel) if mode == 'shuffled' else j
                source = correct[source_j]
                input_id = '' if mode == 'constant' else source['trajectory_id']
                input_time = '' if mode == 'constant' else source['timestep']
                if mode == 'persistence':
                    input_time = start['timestep']
                row = dict(panel_index=j, selection_reason=reason, step=1000,
                           scope='training_diagnostic', state_type='current' if not h else f'future_{h}',
                           horizon=h, control=mode, source_file=str(RUN / f'eval_001000_{h}_{mode}.json'),
                           input_trajectory_id=input_id, input_state_timestep=input_time,
                           start_timestep=start['timestep'], starting_observation=start['obs'],
                           actions_json=json.dumps(sequence), **e)
                rows.append(row)
                label = ('World-model encoded current state' if not h else 'World-model predicted state') if mode == 'correct' else LABELS[mode]
                score = f'exact={bool(e["exact_match"])}, word F1={e["word_f1"]:.4f}, limit_hit={str(e["limit_hit"]).lower()}'
                text.append(f'**{label}** — {score}.\n')
                if mode == 'shuffled':
                    text.append(f'Input comes from panel example {source_j + 1}: '
                                f'`{input_id}`, target timestep {input_time}.\n')
                text.append('Uses the shared constant output above.\n' if mode == 'constant' else block(e['generated']))
    (DEST / 'examples.md').write_text('\n'.join(text))
    with (DEST / 'examples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    loaded = list(csv.DictReader(io.StringIO((DEST / 'examples.csv').read_text())))
    assert len(loaded) == len(rows) == 108
    for raw, back in zip(rows, loaded):
        assert all(back[k] == str(v) for k, v in raw.items())
        assert raw['generated'] in (DEST / 'examples.md').read_text()
    for name in ['examples.csv', 'examples.md']:
        files[name] = dict(sha256=digest(DEST / name), bytes=(DEST / name).stat().st_size)
    receipt = dict(source_run=str(RUN), adapter_step=1000, wm_step=3000,
                   scope='training_diagnostic', selected_targets=24, exported_generations=108,
                   checked_source_generations=4608, panel_indices_zero_based=selection,
                   source_sha256=sources, dataset_sha256=digest(dataset), outputs=files,
                   source_scores_and_target_identities_verified=True,
                   full_generated_text_preserved=True, csv_roundtrip_verified=True,
                   constant_mean_not_random=True)
    (ARCHIVE / 'examples_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(selected_targets=24, exported_generations=len(rows), outputs=files), indent=2))


if __name__ == '__main__':
    main()
