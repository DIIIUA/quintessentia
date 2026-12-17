from dataclasses import replace

import pytest
import torch

from quintessentia_cli import common_read, directed_read
from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_relation import Query
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_adjacent_read import run
from test_contact_read import Letters
from test_pause_resume import engine
from test_witness_read import EVENT, setup_runtime


def sample(pos="last", mode="can", ru=False, subject="Bo"):
    people = ("Bo", "Bob", "Jo", "Max")
    support = (("Jo","Max",(0,1)),)
    q = Query("X", pos, None if mode=="which" else subject,
              "Bob" if pos=="before" else None, mode)
    verified = common_read.assemble(Letters(), people, support, cover(people,support),
                                    q, 11, 4096, ru)
    return verified, q, directed_read.bind(Letters(), verified, q, 11, ru)


@pytest.mark.parametrize("pos,mode", [(p,m) for p in ("first","last","before")
                         for m in ("can","must","which") if (p,m)!=("before","which")])
@pytest.mark.parametrize("ru", [True,False])
def test_each_clause_keeps_its_own_direction(pos, mode, ru):
    (ids,view,link),q,active = sample(pos,mode,ru)
    assert active and active.parents == link.parents
    for fork,parents in zip(active.forks,link.parents):
        assert fork.owners == (parents[::-1] if pos=="last" else parents)
        assert (fork.focus is None) == (mode=="which")
        for k,((lo,hi),owner) in enumerate(zip(fork.clauses,fork.owners)):
            text=Letters().decode(ids[lo-11:hi-11]).strip()
            a,b=text.split(" раньше " if ru else " before ")
            row=view.paths[owner]
            assert row.index(a)<row.index(b)
            if mode!="which":
                person = row[0] if pos=="first" else (row[-1] if pos=="last" else a)
                assert (k==fork.focus) == ((person==q.subject)==(mode=="can"))


def test_missing_or_indivisible_edge_is_not_guessed():
    verified,q,d = sample()
    assert sample(subject="Jo")[2] is None
    assert directed_read.bind(Letters(),verified,replace(q,event="Y"),11,False) is None
    assert directed_read.bind(Letters(),verified,q,12,False) is None
    assert directed_read.bind(Letters(),verified,q,11,True) is None
    class Merged:
        def decode(self, ids, **kw):
            return "".join(("A"," before"," B ↔ B"," before A")[j] for j in ids)
    assert directed_read._split(Merged(),range(4),(0,4),0,"A before B","B before A") is None
    with pytest.raises(ValueError):
        replace(d,forks=())
    with pytest.raises(ValueError):
        replace(d,forks=(replace(d.forks[0],owners=(0,0)),)+d.forks[1:])


@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("dtype",[torch.bool,torch.float32])
@pytest.mark.parametrize("mode",["can","must","which"])
def test_local_addresses_across_chunks(device,dtype,mode):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    _,_,d = sample(mode=mode)
    n = d.end
    allowed = torch.ones((1,1,n,n),device=device,dtype=torch.bool).tril()
    allowed[...,0] = False
    mask = allowed if dtype==torch.bool else torch.zeros_like(allowed,dtype=dtype).masked_fill(~allowed,torch.finfo(dtype).min)
    orig=mask.clone()
    h=torch.empty((1,n,1),device=device)
    full=restrict_rows(mask,h,0,d.edits(0,n))
    cuts={0,n,d.check[0]+1}
    for f in d.forks:
        for a,b in f.clauses:
            cuts.update((a,a+1,b))
    chunks=mask.clone()
    for x,y in zip(sorted(cuts),sorted(cuts)[1:]):
        edits=d.edits(x,y-x)
        if edits:
            chunks[...,x:y,:y]=restrict_rows(mask[...,x:y,:y],h[:,x:y],x,edits)
    assert torch.equal(full,chunks) and torch.equal(mask,orig)
    visible=(full if dtype==torch.bool else full==0).cpu()[0,0]
    assert not (visible & ~allowed.cpu()[0,0]).any()
    for f in d.forks:
        for k,(lo,hi) in enumerate(f.clauses):
            for j,(x,y) in enumerate(d.lower.targets):
                assert bool(visible[lo:hi,x:y].all())==(j==f.owners[k])
                assert bool(visible[lo:hi,x:y].any())==(j==f.owners[k])
            a,b=d.check
            if d.identification:
                x,y=d.evidence[0]
                assert visible[x:y,lo:hi].all()
            assert bool(visible[a:b,lo:hi].all())==(k==f.focus)
            assert bool(visible[a:b,lo:hi].any())==(k==f.focus)
        (a,_),(b,c)=f.clauses
        assert not visible[b:c,a:b].any()


def test_disposable_binding_revoked_on_cancel_and_next_query(engine,monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer=engine._contact_develop_transfer=True
    engine._common_develop_transfer=engine._directed_develop_transfer=True
    out=run(engine)
    assert out["operator"]=="directed_centre_v23"
    assert out["source_return"]["conditional"]["directed"]==dict(pairs=1,used=True)
    with monkeypatch.context() as m:
        m.setattr(directed_read,"bind",lambda *args:None)
        assert run(engine)["operator"]=="common_centre_v22"
    def stop(*args):
        raise GenerationCancelled("withdraw")
    with monkeypatch.context() as m:
        m.setattr(directed_read.DirectedReturn,"edits",stop)
        with pytest.raises(GenerationCancelled):
            run(engine)
    assert not engine.engine._develop_source_history
    assert run(engine,EVENT+"Who must be last in round X? Answer in one word.")["operator"]=="common_centre_v22"
    engine._directed_develop_transfer=False
    assert run(engine)["operator"]=="common_centre_v22"
