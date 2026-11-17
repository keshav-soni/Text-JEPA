"""Shared plotting routine for historical state-probe reports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = dict(original_sigreg_10='#1f77b4', original_sigreg_25='#ff7f0e',
              original_sigreg_50='#2ca02c', expanded_sigreg_50='#9467bd')
SPECS = [('holding_anything', 'accuracy', 'Holding accuracy'),
         ('current_receptacle_types', 'exact_match_accuracy', 'Location exact-set accuracy'),
         ('current_receptacle_types', 'macro_f1', 'Location macro positive F1')]


def curve_id(candidate):
    return 'original_' + candidate if candidate in ['sigreg_10', 'sigreg_25', 'sigreg_50'] else candidate


def plot(folder, curves, m, current, nxt, baselines):
    current_baselines = json.loads((Path(m['prior_run']) / 'constant_random_baselines.json').read_text())
    cs = {(curve_id(r['candidate']), r['encoder_optimizer_step'], r['probe'], r['split']): r for r in current}
    ns = {(r['candidate'], r['encoder_optimizer_step'], r['probe'], r['method'], r['split']): r for r in nxt}
    population = m['curves'][curves[0]]['dataset_windows']
    same_population = len({m['curves'][c]['dataset_windows'] for c in curves}) == 1
    all_steps = sorted({int(step) for curve in curves for step in m['curves'][curve]['points']})
    tick_steps = all_steps if len(all_steps) <= 5 else sorted({0, *range(1000,max(all_steps)+1,1000),max(all_steps)})
    fig, axes = plt.subplots(4, 3, figsize=(17, 17))
    for col, (probe, field, title) in enumerate(SPECS):
        for curve in curves:
            steps = sorted(int(step) for step in m['curves'][curve]['points'])
            xx = [step * 64 / population if same_population else step for step in steps]
            split = 'probe_eval' if probe == 'holding_anything' else 'probe_eval_at_receptacle'
            actual = [cs[(curve, step, probe, split)][field] * 100 for step in steps]
            axes[0, col].plot(xx, actual, color=COLORS[curve], marker='o', label=m['curves'][curve]['label'])
            def values(method, scope):
                return [ns[(curve, step, probe, method, scope)][field] * 100 for step in steps]
            pred, encoded = values('predicted_next', 'probe_eval'), values('encoded_next', 'probe_eval')
            axes[1, col].plot(xx, pred, color=COLORS[curve], marker='o')
            axes[1, col].plot(xx, encoded, color=COLORS[curve], marker='x', linestyle='--', alpha=.7)
            for row, scope in [(2, 'probe_eval'), (3, 'probe_eval_changed')]:
                gain = [p - c for p, c in zip(values('predicted_next', scope), values('latent_persistence', scope))]
                axes[row, col].plot(xx, gain, color=COLORS[curve], marker='o')
        baseline_name = ('constant_majority_bits' if field == 'accuracy' else
                         'constant_modal_set' if field == 'exact_match_accuracy' else 'constant_all_yes')
        reference = next(r for r in baselines['scores'] if r['probe'] == probe and
                         r['split'] == 'probe_eval' and r['baseline'] == baseline_name)
        axes[1, col].axhline(100 * reference[field], color='black', linestyle=':', label='Fitting-selected constant')
        for row in [0, 1]:
            axes[row, col].set_ylabel('Score (%)')
        for row in [2, 3]:
            axes[row, col].axhline(0, color='black', linestyle=':')
            axes[row, col].set_ylabel('Prediction minus persistence (pp)')
        axes[0, col].set_title(title + '\nCurrent-state readout')
        current_split = 'probe_eval' if probe == 'holding_anything' else 'probe_eval_at_receptacle'
        constant = next(r for r in current_baselines['scores'] if r['probe'] == probe and
                        r['split'] == current_split and r['baseline'] == baseline_name)
        text = ('Always-Yes F1' if field == 'macro_f1' else 'Fitting-selected constant') + f": {constant[field]:.2%}"
        if field != 'macro_f1':
            random = next(r for r in current_baselines['scores'] if r['probe'] == probe and
                          r['split'] == current_split and r['baseline'] == 'training_set_random')
            text += f"; training-set random: {random[field]:.2%}"
        axes[0, col].text(.03, .035, text, transform=axes[0, col].transAxes, fontsize=7,
                         bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
        axes[1, col].set_title('Matched next-state targets')
        axes[2, col].set_title('Next-state gain: all transitions')
        axes[3, col].set_title('Next-state gain: variable-changing transitions')
        axes[0, col].legend(fontsize=7)
        axes[1, col].legend(handles=[Line2D([0], [0], color='black', marker='o', label='Predicted next'),
            Line2D([0], [0], color='black', linestyle='--', marker='x', label='Encoded next'),
            Line2D([0], [0], color='black', linestyle=':', label='Constant (all-Yes for F1)')], fontsize=7)
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
            if same_population:
                ax.set_xlabel(f'World-model effective epochs (windows / {population:,})')
                secondary = ax.secondary_xaxis('top', functions=(lambda e:e*population/64, lambda s:s*64/population))
                secondary.set_xticks(tick_steps)
                secondary.set_xlabel('World-model optimizer updates', fontsize=8)
            else:
                ax.set_xlabel('World-model optimizer updates')
                secondary = ax.secondary_xaxis('top', functions=(lambda s:s*64, lambda w:w/64))
                secondary.set_xticks([s*64 for s in tick_steps])
                secondary.set_xlabel('Processed training windows', fontsize=8)
    fig.suptitle('Linear state probes: current state and one-step predicted next state\n' +
                 ', '.join(m['curves'][c]['label'] for c in curves), fontsize=15)
    fig.text(.5, .012, 'Measured checkpoints; connecting lines are guides, without smoothing. '
             'Current holding: 5,755 states; current location and all next-state scores: 5,044.\n'
             'Changed-only: 1,679 holding / 2,337 location transitions. Same seed-42 game split; training corpus only.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .95))
    fig.savefig(folder / 'convergence.png', dpi=150)
    plt.close(fig)
