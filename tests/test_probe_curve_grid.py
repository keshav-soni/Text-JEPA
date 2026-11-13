"""Short reference runs must retain their measured endpoints beside longer runs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import consolidate_probe_results as renderer


class ProbeCurveGridTest(unittest.TestCase):
    def test_mixed_training_budgets_use_each_curves_recorded_points(self):
        short = [0, 100, 300, 600, 1000]
        long = [*short, 2000, 3000]
        curves = {
            'original_sigreg_50': dict(label='reference', dataset_windows=18042, points={str(s):str(s) for s in short}),
            'horizon_sigreg_50_3000': dict(label='longer', dataset_windows=42078, points={str(s):str(s) for s in long}),
        }
        current, nxt, baseline = [], [], []
        fields = ['accuracy', 'exact_match_accuracy', 'macro_f1']
        for key, curve in curves.items():
            for step in map(int, curve['points']):
                for probe in ['holding_anything', 'current_receptacle_types']:
                    split = 'probe_eval' if probe == 'holding_anything' else 'probe_eval_at_receptacle'
                    current.append(dict(candidate=key, encoder_optimizer_step=step, probe=probe, split=split,
                                        **{field:.6+step/100000 for field in fields}))
                    for method in ['predicted_next', 'encoded_next', 'latent_persistence']:
                        for scope in ['probe_eval', 'probe_eval_changed']:
                            nxt.append(dict(candidate=key, encoder_optimizer_step=step, probe=probe, method=method,
                                            split=scope, **{field:.5+step/100000 for field in fields}))
        for probe in ['holding_anything', 'current_receptacle_types']:
            for split in ['probe_eval', 'probe_eval_at_receptacle']:
                for name in ['constant_majority_bits', 'constant_modal_set', 'constant_all_yes', 'training_set_random']:
                    baseline.append(dict(probe=probe, split=split, baseline=name, **{field:.1 for field in fields}))
        with tempfile.TemporaryDirectory(prefix='probe-curve-grid-test-') as directory:
            path = Path(directory)
            (path/'constant_random_baselines.json').write_text(json.dumps(dict(scores=baseline)))
            figures = []
            close = renderer.plt.close
            with patch.dict(renderer.COLORS, {'horizon_sigreg_50_3000':'#1f77b4'}), \
                 patch.object(renderer.plt, 'close', side_effect=figures.append):
                renderer.plot(path, list(curves), dict(prior_run=str(path), curves=curves), current, nxt,
                              dict(scores=baseline))
            fig = figures[-1]
            try:
                self.assertEqual(len(fig.axes), 12)
                np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), short)
                np.testing.assert_array_equal(fig.axes[0].lines[1].get_xdata(), long)
                np.testing.assert_array_equal(fig.axes[3].lines[0].get_xdata(), short)
                np.testing.assert_array_equal(fig.axes[3].lines[2].get_xdata(), long)
                self.assertEqual(fig.axes[0].lines[0].get_xdata()[-1], 1000)
                self.assertEqual(fig.axes[0].lines[1].get_xdata()[-1], 3000)
            finally:
                close(fig)


if __name__ == '__main__':
    unittest.main()
