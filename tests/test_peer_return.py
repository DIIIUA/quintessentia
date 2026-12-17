"""Independent controls for return from siblings, seals and CUDA execution."""
from types import SimpleNamespace
from itertools import product

import pytest
import torch

from src.peer_return import review
from src.shared_centre import successor_return
from src.develop_history import DevelopHistory
from test_transition_return import read
from test_successor_return import sequence
from test_pause_resume import engine, OPTIONS
from test_witness_read import setup_runtime, EVENT, Q


def test_each_outside_message_excludes_its_own_proposal():
    src = torch.tensor([[2.**62, 2.**62], [3.,8.], [1.,4.], [0.,0.]], dtype=torch.double)
    row = src.new_tensor(1.)
    ref = review(row,src)
    assert ref.messages[0,:2].tolist() == [4.,12.]
    assert src[:,1].sum() - src[0,1] == 0
    for i in range(4):
        changed = src.clone()
        changed[i] = src.new_tensor([-7.,64.])
        other = review(row,changed).messages[i,:2]
        assert torch.equal(other,ref.messages[i,:2])
    with pytest.raises(ValueError):
        review(row,src[:3])


def test_no_self_confirmation_absent_opposite_and_withdrawal():
    x = torch.tensor([[[3.,4.],[1.,4.],[0.,0.],[0.,0.]]], dtype=torch.double)
    old = successor_return(x.new_tensor([.5]),x)
    assert old.item() == .5
    r = review(old,x)
    assert r.value.item() == .25
    assert r.messages[0,:,2].tolist() == [1.,1.,0.,0.]
    assert r.counts.tolist() == [1,2,1,1]
    assert review(-old,-x*x.new_tensor([1.,-1.])).value.item() == -.25
    assert review(old/4,x).value.item() == .125
    x[0,1,0] = 0.
    assert not review(old,x).value.item()
    x[0,1,0] = -1.
    assert not review(old,x).value.item()
    x[0,1] = 0.
    assert torch.equal(review(old,x).value,old)
    x[0,0,0] = float('nan')
    assert not review(old,x).value.item()


def test_reference_against_all_subsets_and_directed_bounds():
    choices = ((0,0),(0,1),(-2,4),(1,4),(-1,7),(2,1))
    x = torch.tensor(list(product(choices, repeat=4)),dtype=torch.double)
    prior = torch.linspace(-1.,1.,len(x),dtype=x.dtype)
    old = successor_return(prior,x)
    r = review(old,x)
    c,p = x.unbind(-1)
    assert (r.value.abs() <= old.abs()).all() and (r.value*old>=0.).all()
    assert (r.value[:,None]*(p*r.value[:,None]-2*c)<=0.).all()
    assert torch.equal(r.value,review(old,x.flip(1)).value)
    for i in range(4):
        rest = torch.cat((x[:,:i],x[:,i+1:]),dim=1).sum(1)
        assert torch.equal(r.messages[:,i,:2],rest)
        u,v = rest.unbind(-1)
        expected = torch.where(v>0,(u/v.clamp_min(1))*p[:,i],c[:,i])
        expected = torch.where(c[:,i]*expected>0,c[:,i].sign()*torch.minimum(c[:,i].abs(),expected.abs()),0.)
        assert torch.equal(r.messages[:,i,2],expected)


def test_same_user_scope_held_out_exit_revises_only_its_predecessor():
    span=SimpleNamespace(start=0,end=4,inherited=())
    def prepare(active):
        h=DevelopHistory(2,4,'cpu',shared=True,coupled=True,rooted=True,linked=True,
                         scoped=True,user_span=span,strategy_start=0)
        h.enable_transitions(successors=True,reciprocal=active)
        return h
    a,b,c = prepare(False),prepare(True),prepare(True)
    obs=sequence(.75,.25)
    read(a,obs)
    read(b,obs)
    read(c,obs[:1])
    assert c.peer_digest is None
    read(c,obs[1:])
    assert torch.equal(a.root,b.root) and torch.equal(a.successor_moments,b.successor_moments)
    assert (a.transition_reference!=b.transition_reference).nonzero().tolist()==[[0,0,4]]
    assert b.transition_reference[0,0,4]==.25 and torch.equal(b.transition_reference,c.transition_reference)
    old=b.transition_reference.clone()
    read(b,sequence(-.75,-.75)[:2])
    assert torch.equal(old,b.transition_reference)
    assert b.stats()['peer_return']['revised_addresses']==1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('size',[1,31,32,33,601])
def test_cuda_matches_every_message_and_cap(size,monkeypatch):
    monkeypatch.setenv('QUINTESSENTIA_SHARED_CUDA','1')
    gen=torch.Generator().manual_seed(127+size)
    x=torch.randn(size,4,4,2,dtype=torch.double,generator=gen)
    x[...,1].abs_()
    x[0,:,1:,:]=0.
    x[-1,:,0,0]=0.
    old=successor_return(torch.rand(size,4,dtype=x.dtype,generator=gen),x)
    cpu=review(old,x)
    cuda=review(old.cuda(),x.cuda(),cuda=True)
    assert cuda.backend=='cuda'
    for lhs,rhs in zip(cpu[:3],cuda[:3]):
        assert torch.equal(lhs,rhs.cpu())


def test_never_reuse_feedback_between_queries(engine,monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer=engine._contact_develop_transfer=True
    engine._common_develop_transfer=engine._directed_develop_transfer=True
    engine._grounded_develop_transfer=engine._roles_develop_transfer=True
    engine._retain_develop_transfer=engine._reciprocal_develop_transfer=True
    observed=[]
    def run(text,mode='develop',session=False):
        kwargs=dict(OPTIONS,relation_mode=mode,use_session_cache=session,temperature=0.)
        return list(engine.stream_chat([dict(role='user',content=text)],**kwargs))[-1]['metrics']['relations']
    fn=DevelopHistory._seal_root
    def record(history):
        fn(history)
        if history.reciprocal:observed.append(history.transition_reference)
    monkeypatch.setattr(DevelopHistory,'_seal_root',record)
    run(EVENT+Q,'original')
    assert not observed
    first=run(EVENT+Q)['history']
    assert first['operator']=='reciprocal_centre_v26'
    assert first['peer_return']['base']=='role_centre_v25'
    assert 'peer_return' in first['source_return']['conditional']
    assert len(observed)==2 and observed[0].data_ptr()!=observed[1].data_ptr()
    sealed=[v.clone() for v in observed]
    run('An unrelated question.')
    assert len(observed)==3 and all(torch.equal(x,y) for x,y in zip(sealed,observed[:2]))
    run(EVENT+Q)
    assert len(observed)==5 and all(torch.equal(x,y) for x,y in zip(sealed,observed[-2:]))
    run(EVENT+Q,session=True)
    assert len(observed)==5
    assert not engine.engine._develop_source_history
