"""World-model progress and the shared zero-update baseline keep stable identities."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_dynamics_common import STEPS,WEIGHTS,point_id,expected_grid,exposure


def test_fifteen_display_points_have_one_shared_initialization():
    assert len(expected_grid())==15
    new={point_id(weight,step) for weight,step in expected_grid() if step!=1000}
    assert len(new)==10
    assert len({point_id(weight,0) for weight in WEIGHTS})==1
    assert len({point_id(weight,300) for weight in WEIGHTS})==3
    with pytest.raises(ValueError):point_id(1,100)


def test_epochs_use_window_exposure_without_hiding_optimizer_counts():
    assert exposure(0)['effective_data_epochs']==0
    assert exposure(1000)['encoder_processed_windows']==64000
    assert exposure(1000)['effective_data_epochs']==pytest.approx(64000/18042)
    assert exposure(1000)['sampler_epochs']==pytest.approx(1000/281)
