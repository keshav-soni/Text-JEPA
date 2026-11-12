"""Causal input construction and the actual regularized affine readout."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_state_probes import fit_linear, make_examples
from state_probe_metrics import binary_metrics


class Tokenizer:
    def encode(self,text,add_special_tokens=False):
        return list(text.encode())

    def __call__(self,text,**kwargs):
        return {'input_ids':self.encode(text)[:kwargs['max_length']]}


def test_features_exclude_current_action_future_and_oracle_labels():
    labels=dict(holding_anything=False,current_receptacle_types=['ORACLE_SECRET'])
    ep=dict(trajectory_id='trace',task_id='game',task_type='simple',task_desc='GOAL',steps=[
        dict(obs='INITIAL',action='FIRST_ACTION',state_labels=labels),
        dict(obs='SECOND_OBSERVATION',action='FUTURE_ACTION',state_labels=labels),
        dict(obs='FUTURE_OBSERVATION',action=None,state_labels=labels)])
    examples,histories=make_examples([ep],{'trace':'probe_train'},Tokenizer())
    assert 'FIRST_ACTION' not in histories[0]
    assert 'FIRST_ACTION' in histories[1]
    assert 'FUTURE_ACTION' not in histories[1]
    assert 'FUTURE_OBSERVATION' not in histories[1]
    assert all('ORACLE_SECRET' not in text for text in histories)
    assert examples[1]['current_receptacle_types']==['ORACLE_SECRET']
    assert examples[2]['terminal']


def test_readout_learns_a_known_linear_signal():
    values=np.linspace(-2,2,80)
    x=np.stack([values,np.cos(values)],axis=1)
    y=(values>0).astype(int)
    w,b,history,closures=fit_linear(x,y,1,max_iterations=60)
    predicted=(x@w.T+b)>=0
    assert np.mean(predicted[:,0]==y)==1.
    assert history[-1]['total_loss']<closures[0]['total_loss']
    assert np.isfinite(w).all()
    assert history[-1]['max_gradient']<1e-5


def test_metrics_do_not_reward_all_negative_predictions_with_positive_f1():
    y=np.array([[1,1],[0,1],[0,0]])
    result=binary_metrics(y,np.zeros_like(y))
    assert result['n']==3 and result['outputs']==2
    assert np.isclose(result['balanced_accuracy'],.5)
    assert result['macro_f1']==0.
    assert np.isclose(result['exact_match_accuracy'],1/3)
    assert result['per_label_positive_support']==[1,2]


def test_sigmoid_outputs_can_both_be_true():
    x=np.array([[a,b] for a in [-2.,-1.,1.,2.] for b in [-2.,-1.,1.,2.]])
    y=x>0
    w,b,history,_=fit_linear(x,y,2,max_iterations=80)
    prediction=x@w.T+b>=0
    np.testing.assert_array_equal(y,prediction)
    assert prediction[-1].tolist()==[True,True]
