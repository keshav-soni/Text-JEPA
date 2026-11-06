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
