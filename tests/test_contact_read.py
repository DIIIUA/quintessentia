from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from quintessentia_cli import contact_read
from quintessentia_cli.event_contact import inspect
from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_read import parse, PathRead
from quintessentia_cli.event_relation import evaluate, Fact, Query
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_adjacent_read import run
from test_pause_resume import engine
from test_witness_read import EVENT, Q, setup_runtime


def revisit(people, facts, q, removed=()):
    support = evaluate(people, facts, q, revoked=removed).support
    return inspect(people,support,cover(people,support),q)


def test_change_requires_the_same_event_and_an_actual_difference():
    people = tuple("ABCD")
    facts = (Fact(0,"X","A","D"),Fact(1,"X","A","D"),
             Fact(2,"Y","B","A"),Fact(3,"X","A","C"))
    first = Query("X","first")
    probe = revisit(people,facts,first)
    assert probe.images == ("A","B")
    assert [c.participants for c in probe.changes] == [("A","B")]
    assert revisit(people,facts,first,(0,)).changes == probe.changes
    assert revisit(people,facts,first,(0,1)).images == ("A","B","D")
    assert not revisit(people,facts,replace(first,subject="C",modality="must")).changes
    assert not revisit(people, facts+(Fact(4,"X","B","A"),),first).changes
    assert revisit(people,facts,replace(first,position="last")).images == ("B","C","D")


def test_pair_uses_all_ancestors_and_preserves_the_suffix():
    p = tuple("ABCDEF")
    f = tuple(Fact(i,"e",a,b) for i,(a,b) in enumerate(["CA","DB","EC","BF"]))
    q = Query("e","before","A","B","can")
    obs = revisit(p,f,q)
    left,right = (obs.projection.paths[k] for k in obs.changes[0].rows)
    assert left[-3:]==tuple("ABF") and right[-3:]==tuple("BAF")
    assert left[:3]==right[:3] and set(left[:3])==set("CDE")
    assert revisit(p,f,replace(q,modality="must"))==obs
    assert not revisit(p,f+(Fact(4,"e","A","D"),),q).changes
    assert inspect(p,obs.projection.support,(left,),q) is None


class Letters:
    all_special_ids = ()
    def __call__(self,text,**kw):
        return SimpleNamespace(input_ids=list(map(ord,text)),offset_mapping=[(j,j+1) for j in range(len(text))])
    def decode(self,ids,**kw):
        return "".join(map(chr,ids))


def make(tok=None,room=2000):
    task = parse(EVENT+Q)
    s = evaluate(task.people,task.facts,task.query).support
    return contact_read.assemble(tok or Letters(),task.people,s,cover(task.people,s),task.query,3,room,False)


def test_no_partial_observer_and_no_alias():
    ids,_,contact = make()
    assert make(room=len(ids)-1) is None
    assert make(room=len(ids))[2]==contact
    with pytest.raises(ValueError):
        replace(contact,parents=((0,0),))
    with pytest.raises(ValueError):
        replace(contact,check=contact.comparisons[0])
    class Wrong(Letters):
        def __call__(self,text,**kw):
            v=super().__call__(text,**kw)
            v.offset_mapping[-2]=(0,len(text))
            return v
    assert make(Wrong()) is None


@pytest.mark.parametrize("device",["cpu","cuda"])
def test_comparison_reads_its_own_two_rows_across_chunks(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    p = tuple("ABCD")
    q = Query("x","first")
    support = (("A","D",(0,)),)
    _,view,link=contact_read.assemble(Letters(),p,support,cover(p,support),q,3,5000,False)
    assert len(link.parents)==3
    n=link.end
    allow=torch.ones((1,1,n,n),device=device,dtype=torch.bool).tril()
    expected=allow.clone()
    for j,(a,b) in enumerate(link.lower.targets):
        for i,(lo,hi) in enumerate(link.lower.sources):
            if i!=j:
                expected[...,a:b,lo:hi]=False
    for j,((a,b),parents) in enumerate(zip(link.comparisons,link.parents)):
        for lo,hi in link.lower.sources+link.comparisons[:j]:
            expected[...,a:b,lo:hi]=False
        for k,(lo,hi) in enumerate(link.lower.targets):
            if k not in parents:
                expected[...,a:b,lo:hi]=False
        left,right=[view.paths[i] for i in parents]
        assert left[2:]==right[2:] and left[:2]==right[:2][::-1]
    a,b=link.check
    for lo,hi in link.lower.sources+tuple(link.lower.targets[j] for j in set(sum(link.parents,()))):
        expected[...,a:b,lo:hi]=False
    for size in [13,n]:
        got=allow.clone()
        for start in range(0,n,size):
            stop=min(start+size,n)
            edits=link.edits(start,stop-start)
            if edits:
                pos=(...,slice(start,stop),slice(stop))
                got[pos]=restrict_rows(allow[pos],torch.empty((1,stop-start,2),device=device),start,edits)
        assert got.equal(expected)
    assert link.other==link.lower.sources+link.lower.targets+link.comparisons


def test_read_releases_and_falls_back(engine,monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer=engine._contact_develop_transfer=True
    h=run(engine)
    assert h["operator"]=="contact_centre_v21"
    c=h["source_return"]["conditional"]
    assert c["contact_review"]==dict(used=True,pairs=1)
    assert c["adjacent"]["row_calls"]>0
    with monkeypatch.context() as m:
        m.setattr(contact_read,"assemble",lambda *a:None)
        assert run(engine)["operator"]=="adjacent_centre_v20"
    def cancel(view,start,x):
        if view.row_edits:
            seen.append(view)
            raise GenerationCancelled("in review")
        return x
    seen=[]
    with monkeypatch.context() as m:
        m.setattr(PathRead,"project",cancel)
        with pytest.raises(GenerationCancelled):
            run(engine)
    assert seen[0].local is seen[0].cache is seen[0].contact is None
    assert not engine.engine._develop_source_history
    h=run(engine,EVENT+"Who must be last in round X? Answer in one word.")
    assert h["source_return"]["conditional"]["contact_review"]==dict(used=True,pairs=0)
