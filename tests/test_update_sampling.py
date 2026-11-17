"""Full-corpus ordering remains reproducible when resuming at an arbitrary update."""
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from train_updates import batch_indices
import pytest


@pytest.mark.parametrize('batch,expected',[(64,17984),(128,17920)])
def test_full_epoch_visits_each_selected_window_once(batch,expected):
    population = 18042
    selected = [index for step in range(population // batch)
                for index in batch_indices(population, batch, step)]
    assert len(selected) == expected
    assert len(set(selected)) == len(selected)
    assert all(0 <= index < population for index in selected)


@pytest.mark.parametrize('batch',[64,128])
def test_restart_reproduces_batch_order_across_epoch_boundary(batch):
    boundary=18042//batch
    continuous = [batch_indices(18042, batch, step) for step in range(boundary-3, boundary+5)]
    resumed = [batch_indices(18042, batch, step) for step in range(boundary, boundary+5)]
    assert continuous[3:] == resumed
    assert batch_indices(18042, batch, 0) != batch_indices(18042, batch, boundary)


def test_matched_half_batches_preserve_reference_order_after_epoch_boundary():
    # There would be one extra 64-window batch per epoch with the usual size-64 sampler.
    for step in range(6):
        ref = batch_indices(330, 128, step)
        halves = [batch_indices(330, 64, step*2 + k, group_size=128) for k in [0, 1]]
        assert halves[0] + halves[1] == ref
