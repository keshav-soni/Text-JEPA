"""Exact random expectations and fitting-only selection under distribution shift."""
import itertools
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from state_probe_baselines import baseline_suite, expected_random_scores


def test_random_accuracy_matches_exhaustive_prediction_distribution():
    y=np.array([[0,1],[1,1],[0,0]])
    p=np.array([.2,.7])
    bit=exact=0.
    for draw in itertools.product([0,1],repeat=2):
        likelihood=np.prod(np.where(draw,p,1-p))
        bit+=likelihood*np.mean(y==draw)
        exact+=likelihood*np.mean(np.all(y==draw,axis=1))
    scores=expected_random_scores(y,p)
    np.testing.assert_allclose([scores['accuracy'],scores['exact_match_accuracy']],[bit,exact],rtol=1e-14)


def test_constants_are_chosen_from_fitting_labels_not_evaluation_labels():
    train=np.array([[0],[0],[0],[1]])
    evaluation=np.array([[1],[1],[1],[0]])
    rows={row['baseline']:row for row in baseline_suite(train,evaluation)}
    assert rows['constant_majority_bits']['constant_prediction']==[0]
    assert rows['constant_modal_set']['constant_prediction']==[0]
    assert rows['constant_majority_bits']['accuracy']==.25
    assert rows['uniform_independent_random']['accuracy']==.5
    assert rows['training_prior_independent_random']['accuracy']==.375


def test_full_set_sampling_preserves_correlations():
    train=np.array([[0,0],[0,0],[1,1],[1,1]])
    y=np.array([[0,0],[1,1]])
    rows={row['baseline']:row for row in baseline_suite(train,y)}
    assert rows['training_set_random']['exact_match_accuracy']==.5
    assert rows['training_prior_independent_random']['exact_match_accuracy']==.25
    assert 'macro_f1' not in rows['training_set_random']
