"""Check oracle joins, unknown-location semantics, and episode isolation."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from state_probe_common import NO_RECEPTACLE, decode_state, make_split


def fact(name,*args):
    return SimpleNamespace(name=name,arguments=[SimpleNamespace(name=a) for a in args])


def test_labels_join_predicates_instead_of_object_spelling():
    facts=[fact('atlocation','agent','loc2'),fact('receptacleatlocation','id72','loc2'),
           fact('receptacletype','id72','CabinetType'),fact('holds','agent','item9'),fact('holdsany','agent')]
    result=decode_state(facts,{'id72':'cabinet 3'})
    assert result['holding_anything']
    assert result['current_receptacle_types']==['cabinet']
    assert result['current_receptacle_names']==['cabinet 3']
    assert result['held_object_ids']==['item9']
    facts[2]=fact('receptacletype','id72','cabinettype')
    assert decode_state(facts)['current_receptacle_types']==['cabinet']


def test_starting_position_is_a_real_no_receptacle_label():
    result=decode_state([fact('atLocation','agent','middle')])
    assert result['current_receptacle_types']==[]
    assert not result['at_any_receptacle']
    assert not result['holding_anything']


def test_conflicting_holding_predicates_are_rejected():
    with pytest.raises(ValueError,match='disagree'):
        decode_state([fact('atLocation','a','l'),fact('holdsAny','a')])


def test_all_colocated_types_are_true_without_duplicates():
    facts=[fact('atLocation','a','l'),fact('receptacleAtLocation','r1','l'),
           fact('receptacleAtLocation','r2','l'),fact('receptacleType','r1','FridgeType'),
           fact('receptacleType','r2','CabinetType')]
    assert decode_state(facts)['current_receptacle_types']==['cabinet','fridge']
    facts += [fact('receptacleAtLocation','r3','l'),fact('receptacleType','r3','CabinetType')]
    result=decode_state(facts)
    assert result['current_receptacle_types']==['cabinet','fridge']
    assert len(result['current_receptacle_ids'])==3


def episode(game,trace=None,kind='simple'):
    return dict(task_id=game,trajectory_id=trace or game,task_type=kind,split='train',official_split='train')


def test_split_exact_count_deterministic_and_groups_duplicate_games():
    episodes=[episode(f'game{i}',kind='simple' if i%2 else 'clean') for i in range(3553)]
    split=make_split(episodes)
    assert split['counts']=={'probe_train':2842,'probe_eval':711}
    assert split==make_split(list(reversed(episodes)))
    assert set(split['train_game_ids']).isdisjoint(split['eval_game_ids'])
    duplicated=episodes+[episode('game0','another_trajectory',kind='clean')]
    mapping=make_split(duplicated)['assignment']
    assert mapping['game0']==mapping['another_trajectory']


def test_split_rejects_official_evaluation_data():
    ep=episode('game')
    ep['official_split']='valid_seen'
    with pytest.raises(ValueError,match='official training'):
        make_split([ep])
