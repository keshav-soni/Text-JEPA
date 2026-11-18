"""Causal alignment, exact mixture, and optimizer-resume tests for the adapter."""
import copy
from pathlib import Path
import random
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from observation_decoder import StateToken,metadata,mixture

def test_causal_alignment_and_terminal():
    ep=dict(trajectory_id='a',task_id='a',split='train',official_split='train',steps=[dict(obs=str(t),action='act' if t<4 else None) for t in range(5)])
    states,windows,_,actions=metadata([ep])
    assert windows==[[0,1,2,3],[1,2,3,4]]
    assert states[windows[-1][-1]]['obs']=='4' and len(actions)==2

def test_mixture_is_balanced_across_horizons():
    rng=random.Random(42);counts=[0]*4
    for step in range(3):
        batch=mixture(step,rng,[10]*4)
        assert len(batch)==64 and sum(h==0 for h,_ in batch)==32
        for h,i in batch:counts[h]+=1;assert 0<=i<10
    assert counts==[96,32,32,32]

def test_single_token_and_exact_optimizer_resume():
    torch.manual_seed(42)
    a=StateToken(torch.zeros(64),torch.ones(64),width=16)
    opt=torch.optim.AdamW(a.parameters(),lr=.001)
    x=torch.randn(4,64);target=torch.randn(4,1,16)
    def update(model,optimizer):
        optimizer.zero_grad();((model(x)-target)**2).mean().backward();optimizer.step()
    update(a,opt)
    saved=copy.deepcopy(dict(adapter=a.state_dict(),optimizer=opt.state_dict()))
    b=StateToken(torch.zeros(64),torch.ones(64),width=16);other=torch.optim.AdamW(b.parameters(),lr=.001)
    b.load_state_dict(saved['adapter']);other.load_state_dict(saved['optimizer'])
    update(a,opt);update(b,other)
    assert a(x).shape==(4,1,16)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())

def test_restored_sampling_rng_reproduces_next_batch():
    rng=random.Random(42)
    mixture(0,rng,[30,40,40,40])
    saved=rng.getstate()
    expected=mixture(1,rng,[30,40,40,40])
    resumed=random.Random();resumed.setstate(saved)
    assert mixture(1,resumed,[30,40,40,40])==expected

def test_reused_generation_rescores_new_target_and_identity():
    from observation_decoder import rescore_generation
    source=dict(generated='a b',output_tokens=2,terminated=True,limit_hit=False,target='old target',exact_match=0)
    state=dict(obs='a b',trajectory_id='new',timestep=3)
    result=rescore_generation(source,state)
    assert result['exact_match']==result['word_f1']==1
    assert result['trajectory_id']=='new' and result['target']=='a b'
    assert source['target']=='old target'

def test_masked_mean_excludes_padding_and_preserves_singleton():
    from observation_decoder import masked_mean
    hidden=torch.tensor([[[2.,4.],[4.,8.],[999.,999.]]])
    mask=torch.tensor([[1,1,0]])
    torch.testing.assert_close(masked_mean(hidden,mask),torch.tensor([[3.,6.]]))
    torch.testing.assert_close(masked_mean(hidden,mask),masked_mean(hidden[:,:2],mask[:,:2]))

def test_backbone_width_produces_one_token():
    adapter=StateToken(torch.zeros(768),torch.ones(768),width=2560)
    assert adapter(torch.randn(2,768)).shape==(2,1,2560)
    assert sum(p.numel() for p in adapter.parameters())==854784


def test_heldout_reconstruction_panel_uses_only_validation_frames():
    from observation_decoder import panel
    data = {'train_indices': list(range(500)), 'eval_indices': list(range(500, 800))}
    current, = panel(data)
    assert current == panel(data)[0]
    assert len(set(current)) == len(current) == 256
    assert all(h == 0 and i in data['eval_indices'] for h, i in current)
