import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_decoder_tasks import emit
from encode_decoder_task_states import current_history
from infer_decoder_tasks import task_prompt


def test_inverse_uses_two_unmodified_histories_and_planning_keeps_valid_suffix():
    actions = ['open drawer 3', 'go to drawer 3', None]
    steps = [dict(obs=obs, action=cmd, valid=(t==1), known={}, holding=[], location=[])
             for t,(obs,cmd) in enumerate(zip(['Start', 'Nothing happens.', 'Arrived'],actions))]
    ep = dict(game='g',trajectory_id='e',goal='goal',task_type='task',steps=steps)
    files = defaultdict(io.StringIO)
    emit([ep], 'test', files, {'test':Counter()}, Counter())
    tasks = lambda family: [json.loads(line) for line in files['test',family].getvalue().splitlines()]
    inverse = tasks('inverse')
    assert [r['answers'][0] for r in inverse] == actions[:2]
    assert [r['admissible'] for r in inverse] == [False, True]
    assert inverse[0]['inputs'] == [{'view':'current','row':0}, {'view':'current','row':1}]
    assert inverse[1]['inputs'][0] == inverse[0]['inputs'][1]
    next_z = current_history('goal', steps[:1], steps[1]['obs'], None, 8190)
    assert 'Action: open drawer 3' in next_z and 'go to drawer 3' not in next_z
    assert all(r['answers']==['go to drawer 3'] and r['timestep']<2 for r in tasks('planning'))
    assert [r['answers'] for r in tasks('state') if r['task']=='previous_valid'] == [['no'],['yes']]
    assert task_prompt(inverse[0]['prompt'], 2).count('<|vision_pad|>') == 2


def test_full_reconstruction_sampler_covers_the_pool_before_repeating():
    import random
    from train_mixed_decoder import QA, reconstruction_indices, sample_batch

    pool = dict(reconstruction=list(range(50)), inverse=['action'], **{q:[q] for q in QA})
    order = reconstruction_indices(50, 64, 42)
    rng = random.Random(42)
    drawn = [ex for step in range(3) for task,ex in sample_batch(pool,rng,step,order)
             if task=='reconstruction']
    assert len(drawn)==64 and set(drawn[:50])==set(range(50))
    assert len(set(drawn[50:]))==14
    assert drawn==list(reconstruction_indices(50,64,42))
