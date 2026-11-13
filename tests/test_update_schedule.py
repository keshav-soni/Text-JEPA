"""Longer training must decay at its own endpoint and resume the same LR trace."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from train_updates import make_scheduler
from verify_corpus_checkpoint import expected_learning_rate


@pytest.mark.parametrize('updates', [1000, 3000])
def test_schedule_matches_independent_formula_and_reaches_zero_only_at_end(updates):
    warmup = updates//10
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=.001)
    scheduler = make_scheduler(optimizer, dict(updates=updates, warmup_updates=warmup))
    for step in range(updates):
        lr = optimizer.param_groups[0]['lr']
        assert lr == pytest.approx(expected_learning_rate(step, .001, warmup, updates), abs=1e-15)
        if step:
            assert lr > 0
        if step == warmup:
            assert lr == pytest.approx(.001)
        if updates == 3000 and step == 1000:
            assert lr > .0008  # The old 1,000-update schedule must not end this run early.
        optimizer.step()
        scheduler.step()
    assert scheduler.last_epoch == updates
    assert optimizer.param_groups[0]['lr'] == 0


@pytest.mark.parametrize('restart', [10, 1479])
def test_restart_retains_the_3000_update_schedule(restart):
    config = dict(updates=3000, warmup_updates=300)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=.001)
    scheduler = make_scheduler(optimizer, config)
    for _ in range(restart):
        optimizer.step()
        scheduler.step()
    resumed_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=.001)
    resumed_scheduler = make_scheduler(resumed_optimizer, config)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed_scheduler.load_state_dict(scheduler.state_dict())
    for step in range(restart, 3001):
        actual = resumed_optimizer.param_groups[0]['lr']
        assert actual == optimizer.param_groups[0]['lr']
        assert actual == pytest.approx(expected_learning_rate(step, .001, 300, 3000), abs=1e-15)
        optimizer.step()
        scheduler.step()
        resumed_optimizer.step()
        resumed_scheduler.step()
