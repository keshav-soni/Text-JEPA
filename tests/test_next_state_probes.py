"""Next labels must be causal and episode-local; NumPy dynamics must match the model."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from next_state_probe_common import align_transitions,readout_logits,numpy_transition


def test_alignment_stays_in_episode_and_targets_the_next_observation():
    episodes=[];examples=[]
    for game,split in [('a','probe_train'),('b','probe_eval')]:
        episodes.append(dict(trajectory_id=game,task_id=game,official_split='train',split='train',steps=[
            dict(action='take mug 1 from desk 1',valid_action=True,no_op=False),dict(action=None)]))
        examples += [dict(trajectory_id=game,task_id=game,timestep=t,split=split,holding_anything=t,
                          current_receptacle_types=['desk']) for t in [0,1]]
    rows,actions=align_transitions(episodes,examples)
    assert [(r['current_index'],r['target_index']) for r in rows]==[(0,1),(2,3)]
    assert all(row['holding_changed'] and not row['location_changed'] for row in rows)
    assert all(row['target_terminal'] for row in rows)
    examples[-1]['split']='probe_train'
    with pytest.raises(ValueError,match='crosses'):align_transitions(episodes,examples)


def test_frozen_probe_uses_its_original_normalization_for_predictions():
    probe=dict(feature_mean=np.array([2.]),feature_std=np.array([2.]),weight=np.array([[3.]]),bias=np.array([-1.]))
    np.testing.assert_allclose(readout_logits(np.array([[2.],[4.]]),probe),[[-1.],[2.]])


def test_independent_residual_mlp_matches_torch():
    torch=pytest.importorskip('torch')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from models.predictor import PredictorMLP
    torch.manual_seed(42);model=PredictorMLP().eval()
    z=torch.randn(9,64);a=torch.randn(9,64)
    weights={f'{kind}{layer}':getattr(model.net[layer],'weight' if kind=='w' else 'bias').detach().numpy()
             for layer in [0,2,4] for kind in ['w','b']}
    with torch.no_grad():expected=model(z,a).numpy()
    np.testing.assert_allclose(numpy_transition(z.numpy(),a.numpy(),weights),expected,rtol=1e-4,atol=1e-5)
