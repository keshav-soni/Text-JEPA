"""Only new weight75/100 checkpoints may cause new readout fits."""
import copy
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from launch_horizon_weight_probes import build_grid, STEPS


def test_grid_reuses_seven_reference_points_and_shared_initialization():
    reference = dict(curves={'horizon_sigreg_50_3000':dict(
        label='reference',sigreg_weight=50,dataset_windows=42078,
        points={str(s):('shared_init_step_000000' if s==0 else f'ref_{s}') for s in STEPS})},
        points={('shared_init_step_000000' if s==0 else f'ref_{s}'):dict(encoder_optimizer_step=s) for s in STEPS})
    original = copy.deepcopy(reference)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        training = {w:root/str(w) for w in [75,100]}
        for w,path in training.items():
            (path/'checkpoints').mkdir(parents=True)
            for step in STEPS[1:]:
                (path/'checkpoints'/f'step_{step:06d}.pt').write_bytes(f'{w}:{step}'.encode())
        curves,points,new,reused = build_grid(root/'probes',training,
            {w:dict(dataset_sha256='same expanded corpus') for w in training},reference)
    assert reference == original
    assert len(curves)==3 and len(points)==19 and len(new)==12 and len(reused)==7
    assert sum(len(c['points']) for c in curves.values())==21
    assert {p['sigreg_weight'] for p in new.values()}=={75,100}
    assert all(p['encoder_updates']>0 for p in new.values())
    assert all(c['points']['0']=='shared_init_step_000000' for c in curves.values())
    assert all(sorted(map(int,c['points']))==STEPS for c in curves.values())
    for weight in [75,100]:
        selected=[p for p in new.values() if p['sigreg_weight']==weight]
        assert [p['encoder_updates'] for p in selected]==STEPS[1:]
        assert [p['encoder_processed_windows'] for p in selected]==[s*64 for s in STEPS[1:]]
