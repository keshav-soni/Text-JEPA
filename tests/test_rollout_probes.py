from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_rollout_probes import validation_steps, score_horizon
from losses.sigreg import SIGRegLoss


def test_pooled_sigreg_matches_one_distribution_in_loss_and_gradient():
    states = torch.randn(4, 6, 8, requires_grad=True)
    torch.manual_seed(73)
    pooled, _ = SIGRegLoss(16, pool_over_time=True)(states)
    torch.manual_seed(73)
    reference, _ = SIGRegLoss(16)(states.reshape(-1, 8))
    torch.testing.assert_close(pooled, reference)
    torch.testing.assert_close(torch.autograd.grad(pooled, states)[0],
                               torch.autograd.grad(reference, states)[0])


def test_horizons_stop_at_terminal_and_changed_means_endpoint_differs():
    episodes, examples = [], []
    for game, length, split in [('a', 2, 'probe_eval'), ('b', 1, 'probe_eval'), ('c', 3, 'probe_train')]:
        episodes.append(dict(task_id=game, trajectory_id=game,
                             steps=[{'action': str(t)} for t in range(length)]+[{'action': None}]))
        examples.extend(dict(trajectory_id=game, timestep=t, split=split) for t in range(length+1))
    starts, games, remaining, successor, _, _ = validation_steps(episodes, examples)
    np.testing.assert_array_equal(starts, [0,1,2,3,4])
    np.testing.assert_array_equal(successor[starts[remaining>0]], [1,2,4])
    origin = starts[remaining>=2]
    end = successor[successor[origin]]
    assert end.tolist() == [2]
    truth = np.array([[False],[True],[False],[False],[True]])
    probe = dict(feature_mean=0, feature_std=1, weight=np.ones((1,1)), bias=0,
                 vocabulary=np.array(['holding_anything']))
    rows = []
    score_horizon(rows, 0, 2, games[remaining>=2], origin, end, {'encoded': truth[end]-.5},
                  {'holding_anything': (probe,truth)})
    assert rows[0]['accuracy'] == 1 and rows[0]['games'] == 1
    assert rows[1]['starts'] == 0 and 'accuracy' not in rows[1]
