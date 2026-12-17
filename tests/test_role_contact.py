from dataclasses import replace

import pytest
import torch

from quintessentia_cli import grounded_read, role_contact
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_adjacent_read import run
from test_grounded_read import prepare, ASK, FACTS
from test_pause_resume import engine
from test_witness_read import EVENT, Q, setup_runtime


def source(question=ASK, facts=FACTS, ru=False):
    args = prepare(question, facts, ru)
    ids, contact = grounded_read.bind(*args)
    return args[0], args[1].query, ids, contact, *args[6:]


def test_same_premise_different_role():
    question = "Can A be before B in round X? Answer in one word."
    left = source(question)
    right = source("Must B be before A in round X? Answer in one word.")
    a, x = role_contact.bind(*left)
    b, y = role_contact.bind(*right)
    assert x.grounds == y.grounds and x.focus == y.focus == (0,)
    assert x.roles.active == 0 and y.roles.active == 1
    assert x.roles.groups[0] == y.roles.groups[1] == x.focus
    assert x.rows == y.rows and x.slots == y.slots
    assert a[:x.previous.check[0]-left[4]] == b[:y.previous.check[0]-right[4]]
    assert x.returns(0, x.end) != y.returns(0, y.end)


def test_roles_cannot_encode_the_outcome_or_a_foreign_fact():
    opening = "In round X, B before A. In round Y, D before B. "
    views = []
    for facts in (FACTS, opening, "In round X, B before A. In round X, B before C. In round X, B before D. "):
        t, q, ids, c, start, room, ru = source(ASK, facts)
        new, cc = role_contact.bind(t,q,ids,c,start,room,ru)
        views.append((cc.roles, [new[a-start:b-start] for a,b in cc.slots]))
        assert cc.grounds == c.grounds and cc.rows == c.rows
        assert cc.roles.support == (1,) and cc.roles.counter == (0,2,3)
    assert views[0] == views[1] == views[2]


def test_no_partial_binding_and_no_claim_about_which():
    args = source()
    t,q,ids,c,start,room,ru = args
    whole, linked = role_contact.bind(*args)
    assert role_contact.bind(t,q,ids,c,start,len(whole),ru) == (whole,linked)
    assert role_contact.bind(t,q,ids,c,start,len(whole)-1,ru) is None
    assert role_contact.bind(t,q,ids,c,start+1,room,ru) is None
    assert role_contact.bind(t,q,ids,replace(c,focus=(2,)),start,room,ru) is None
    assert role_contact.bind(t,q,ids,linked,start,room,ru) is None
    assert role_contact.bind(*source("Who must be first in round X? Answer in one word.")) is None
    with pytest.raises(ValueError):
        role_contact.Roles((0,1),(1,2),"must")
    with pytest.raises(ValueError):
        replace(linked,slots=linked.slots[::-1])


@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("dtype",[torch.bool,torch.float32])
@pytest.mark.parametrize("ru",[True,False])
@pytest.mark.parametrize("question",[ASK,ASK.replace("Can","Must"),Q])
def test_roles_and_chunk_invariance(device,dtype,ru,question):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    _, c = role_contact.bind(*source(question,ru=ru))
    n = c.end
    x = torch.zeros((1,n,1),device=device)
    base = torch.ones((1,1,n,n),dtype=torch.bool,device=device).tril()
    base[...,0] = False
    initial = base if dtype==torch.bool else torch.zeros_like(base,dtype=dtype).masked_fill(~base,torch.finfo(dtype).min)
    full = restrict_rows(initial,x,0,c.edits(0,n))
    chunk = initial.clone()
    for start in range(0,n,19):
        stop = min(n,start+19)
        edits = c.edits(start,stop-start)
        if edits:
            chunk[...,start:stop,:stop] = restrict_rows(initial[...,start:stop,:stop],x[:,start:stop],start,edits)
    assert torch.equal(full,chunk)
    ok = full if dtype==torch.bool else full==0
    assert not (ok & ~base).any()
    visible = ok[0,0].cpu()
    lo,hi = c.previous.check
    for i,(a,b) in enumerate(c.slots):
        assert (visible[lo:hi,a:b] == (i==c.roles.active)).all()
        assert (a,b) in c.other
        for j,(r,s) in enumerate(c.rows):
            assert (visible[a:b,r:s] == (j in c.roles.groups[i])).all()
            assert not visible[lo:hi,r:s].any()
        for r,s in c.previous.other+c.facts+c.slots[:i]:
            assert not visible[a:b,r:s].any()


def test_activated_for_one_request_only(engine,monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer = engine._contact_develop_transfer = True
    engine._common_develop_transfer = engine._directed_develop_transfer = True
    engine._grounded_develop_transfer = engine._roles_develop_transfer = True
    result = run(engine, EVENT+Q)
    assert result["operator"]=="role_centre_v25"
    assert result["source_return"]["conditional"]["role_contact"]==dict(used=True,mode="must")
    assert run(engine,EVENT+"Who must be last in round X? Answer in one word.")["operator"]=="grounded_centre_v24"
    with monkeypatch.context() as m:
        m.setattr(role_contact,"bind",lambda *a: None)
        assert run(engine,EVENT+Q)["operator"]=="grounded_centre_v24"
    def fail(*args):
        raise GenerationCancelled("stop")
    with monkeypatch.context() as m:
        m.setattr(role_contact.RoleContact,"relay",fail)
        with pytest.raises(GenerationCancelled):
            run(engine,EVENT+Q)
    assert not engine.engine._develop_source_history
    check=run(engine,EVENT+Q.replace("Must","Can"))
    assert check["source_return"]["conditional"]["role_contact"]==dict(used=True,mode="can")
    engine._roles_develop_transfer=False
    assert run(engine,EVENT+Q)["operator"]=="grounded_centre_v24"
