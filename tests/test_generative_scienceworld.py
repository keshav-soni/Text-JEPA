import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from generative_alfworld import BASE, Chat, Episode
from read_generative_scienceworld import generated_history
from score_generative_scienceworld import reading


def test_scienceworld_training_mask_and_open_loop_prefix():
    from transformers import AutoTokenizer
    if not BASE.is_dir():
        pytest.skip('pinned Qwen tokenizer unavailable')
    tokenizer = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    chat = Chat(tokenizer,environment='ScienceWorld')
    ep = Episode('private-id','private-game','private-type','freeze a substance',
                 ('initial room','first feedback','second feedback'),('go to kitchen','open freezer'))
    ids, labels = chat.training(ep)
    assert [v for v in labels if v!=-100]==chat.answer('first feedback')+chat.answer('second feedback')
    for t in range(2):
        prompt=chat.prefix(ep,t)
        assert prompt==ids[:len(prompt)]
        future_changed=replace(ep,observations=ep.observations[:t+1]+('secret',)*(2-t))
        assert chat.prefix(future_changed,t)==prompt
    text=tokenizer.decode(chat.prefix(ep,0))
    assert 'ScienceWorld' in text and 'private-' not in text and 'second feedback' not in text


def test_generated_transcript_has_only_start_prefix_and_generated_feedback():
    trace=[dict(obs=obs,action=act) for obs,act in zip(('real0','real1','real2','real3'),
                                                       ('a','b','c',None),strict=True)]
    path=generated_history(trace,1,['forecast2','forecast3'])
    assert [s['obs'] for s in path]==['real0','real1','forecast2','forecast3']
    assert [s['action'] for s in path]==['a','b','c',None]
    assert generated_history(trace,1,['forecast2'])[-1]==dict(obs='forecast2',action=None)


def test_temperature_from_generated_observation_requires_a_measurement():
    assert reading('The thermometer measures a temperature of -3.5 degrees Celsius.')=='-3.5'
    assert reading('thermometer, currently reading a temperature of 10 degrees celsius')==''
