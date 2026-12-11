import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_scienceworld_phase_decoder import panel
from prepare_scienceworld_decoder import phase_answers, rollout_panel, task_row
from score_scienceworld_phase_decoder import score_output


def test_phase_questions_use_direct_measurements_and_top_level_items():
    state = dict(room='kitchen', inventory='Inventory:\n an orange\n a thermometer, currently reading a temperature of 10 degrees celsius\n a metal pot (containing ice)')
    obs = 'The thermometer measures a temperature of -2.5 degrees celsius.'
    answers = phase_answers(dict(obs=obs), state)
    assert answers == dict(agent_location='kitchen', inventory_set='metal pot, thermometer',
                           reconstruction=obs, temperature='-2.5')
    assert 'temperature' not in phase_answers(dict(obs=state['inventory']), state)
    assert phase_answers(dict(obs='start'), dict(room='kitchen', inventory='Inventory:\n an orange'))['inventory_set'] == 'none'


def test_inverse_controls_keep_endpoints_actions_and_question_aligned():
    trace = [dict(game='g', trajectory_id='x', timestep=t, current=20+t, action=action,
                  obs=f'obs {t}', split='test') for t, action in enumerate(('a', 'b', 'c', None))]
    facts = defaultdict(list)
    inverse = task_row(trace[3], 'inverse', 'c', [dict(view='current',row=i) for i in (22,23)])
    facts['x',3].append(inverse)
    by_horizon = {r['horizon']: controls for r, controls in panel({'x': trace}, facts) if r['task']=='inverse'}
    assert by_horizon[0]['encoded'] == by_horizon[0]['rollout'] == by_horizon[0]['persistence']
    assert by_horizon[3]['encoded'][1] == ((22,0),(23,0))
    assert by_horizon[3]['rollout'][1] == ((20,2),(20,3))
    assert by_horizon[3]['persistence'][1] == ((20,0),(20,0))
    for method in ('encoded','rollout','persistence'):
        prompt, states = by_horizon[3][method]
        assert by_horizon[3][method+'_successor_only'] == (prompt, (states[-1],))


def test_single_step_portable_inverse_starts_at_the_observed_state():
    frames = [dict(trajectory_id='t', game='g', split='test', timestep=t, current=t, action=a)
              for t, a in enumerate(('wait', None))]
    tasks = defaultdict(list)
    tasks['inverse','test'].append(task_row(frames[1], 'inverse', 'wait',
                                  [dict(view='current',row=i) for i in (0,1)]))
    _, _, [example] = rollout_panel(frames,tasks,'test',1)
    assert example['rollout_inputs']['forecast'] == [dict(view='current',row=0),dict(view='forecast',row=0)]


def test_task_metrics_cover_empty_inventories_numeric_failures_and_object_errors():
    assert score_output('inventory_set','none','none') == dict(exact=1., item_f1=1.)
    assert score_output('inventory_set','', 'none') == dict(exact=0., item_f1=0.)
    assert score_output('inventory_set','thermometer', 'metal pot, thermometer')['item_f1'] == 2/3
    assert score_output('temperature','-1.5','-2') == dict(exact=0., numeric=1., mae_celsius=.5)
    assert score_output('temperature','unknown','-2') == dict(exact=0., numeric=0., mae_celsius=None)
    assert score_output('inverse','open freezer','open door') == dict(exact=0., verb=1.)
