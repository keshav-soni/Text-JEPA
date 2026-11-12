"""Causal transition alignment and independent frozen-readout inference."""
import math
import numpy as np

from state_probe_common import records

TARGETS=('holding_anything','current_receptacle_types')
METHODS=('predicted_next','encoded_next','latent_persistence')
STEPS=(0,100,300,600,1000)


def align_transitions(episodes,examples):
    index={(row['trajectory_id'],row['timestep']):i for i,row in enumerate(examples)}
    if len(index)!=len(examples):raise ValueError('Duplicate state identity')
    actions=sorted({step['action'] for ep in episodes for step in ep['steps'][:-1]})
    if any(not isinstance(action,str) or not action for action in actions):raise ValueError('Missing transition action')
    action_ids={action:i for i,action in enumerate(actions)}
    rows=[]
    for ep in episodes:
        if ep['official_split']!='train' or ep['split']!='train':raise ValueError('Nontraining game')
        if ep['steps'][-1]['action'] is not None:raise ValueError('Missing terminal observation')
        for t,step in enumerate(ep['steps'][:-1]):
            a=index[(ep['trajectory_id'],t)];b=index[(ep['trajectory_id'],t+1)]
            current,next_state=examples[a],examples[b]
            if current['split']!=next_state['split'] or current['task_id']!=next_state['task_id']:
                raise ValueError('Transition crosses an episode/split')
            rows.append(dict(transition_index=len(rows),trajectory_id=ep['trajectory_id'],task_id=ep['task_id'],
                timestep=t,target_timestep=t+1,current_index=a,target_index=b,action=step['action'],
                action_index=action_ids[step['action']],split=current['split'],valid_action=step['valid_action'],
                no_op=step['no_op'],target_terminal=ep['steps'][t+1]['action'] is None,
                holding_changed=current['holding_anything']!=next_state['holding_anything'],
                location_changed=current['current_receptacle_types']!=next_state['current_receptacle_types']))
    if len({row['target_index'] for row in rows})!=len(rows):raise ValueError('Repeated next-state target')
    return rows,actions


def load_state_features(point):
    from pathlib import Path
    import json
    from state_probe_common import digest
    cache=Path(point['cache_dir']);summary=json.loads((cache/'summary.json').read_text())
    assert summary['complete']
    pieces=[]
    for name in sorted(summary['shards']):
        with np.load(cache/name) as values:pieces.append(values[point['cache_candidate']])
    x=np.concatenate(pieces);assert x.shape==(28701,64) and np.isfinite(x).all()
    return x


def load_readout(point,target):
    from pathlib import Path
    path=Path(point['probe_dir'])/(point['probe_candidate']+'__'+target+'.npz')
    with np.load(path) as values:return {key:values[key].copy() for key in values.files}


def readout_logits(z,probe):
    return ((z-probe['feature_mean'])/probe['feature_std'])@probe['weight'].T+probe['bias']


def target_matrix(examples,target,vocabulary):
    labels=[(['holding_anything'] if row[target] else []) if target=='holding_anything' else row[target] for row in examples]
    return np.array([[kind in present for kind in vocabulary] for present in labels],dtype=np.uint8)


def numpy_transition(z,actions,weights):
    """Independent CPU residual MLP; GELU uses its exact erf definition."""
    x=np.concatenate([z,actions],axis=1).astype(np.float64)
    erf=np.vectorize(math.erf,otypes=[float])
    for i in [0,2]:
        x=x@weights[f'w{i}'].T+weights[f'b{i}']
        x=.5*x*(1+erf(x/math.sqrt(2)))
    return z+x@weights['w4'].T+weights['b4']
