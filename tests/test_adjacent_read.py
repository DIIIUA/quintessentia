from dataclasses import replace

import pytest
import torch

from quintessentia_cli.adjacent_read import Binding, assemble
from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_read import PathRead, parse
from quintessentia_cli.event_relation import evaluate
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_pause_resume import engine, OPTIONS
from test_witness_read import EVENT, Q, setup_runtime


def plan():
    return Binding(19, ((1,3),(4,6),(7,10)), ((11,14),(15,18)), ((0,2),(1,)), (1,))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
def test_causal_join_survives_every_cut(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    b = plan()
    assert b.other == b.sources + b.targets[:1]
    allowed = torch.ones((1,1,19,19), dtype=torch.bool, device=device).tril()
    allowed[...,12,1] = False
    deny = False if dtype == torch.bool else torch.finfo(dtype).min
    m = allowed if dtype == torch.bool else torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed,deny)
    before, desired = m.clone(), m.clone()
    desired[...,11:14,4:6] = deny
    desired[...,15:18,1:3] = deny
    desired[...,15:18,7:10] = deny
    for k in range(1,20):
        actual = m.clone()
        for a in range(0,19,k):
            stop = min(19,a+k)
            changes = b.edits(a,stop-a)
            if not changes:
                continue
            x = torch.empty((1,stop-a,4),device=device)
            inp = m[...,a:stop,:stop]
            out = restrict_rows(inp,x,a,changes)
            actual[...,a:stop,:stop] = out
            assert restrict_rows(inp[...,1:],x,a,changes) is None
            assert restrict_rows(inp,x,a,((a,stop,((a,stop),)),)) is None
        assert actual.equal(desired)
    assert m.equal(before)


def test_refuse_partial_or_overlapping_maps():
    b = plan()
    for bad in [dict(groups=((0,1),(1,))),dict(groups=((0,),(1,))),
                dict(targets=((9,13),(14,17))),dict(focus=(2,)),dict(focus=())]:
        with pytest.raises(ValueError):
            replace(b, **bad)


def test_same_words_different_roles(engine):
    task = parse(EVENT + Q)
    tokenizer = engine.tokenizer
    def make(name, mode, limit=2000):
        question = replace(task.query, modality=mode, subject=name, other="A" if name=="C" else "C")
        support = evaluate(task.people, task.facts, question).support
        return assemble(tokenizer, task.people, support, cover(task.people,support),
                        question, 80, limit, False)
    rows, proj, a = make("A","must")
    other, proj2, b = make("A","can")
    assert rows == other and proj == proj2
    assert a.groups == b.groups and a.focus != b.focus
    assert make("C","can")[2] == a
    for span, name in zip(a.targets,proj.occupants):
        lo,hi=span
        assert tokenizer.decode(list(rows[lo-80:hi-80])) == name
    assert make("A","can",len(rows)-1) is None


def run(engine, text=EVENT+Q):
    return list(engine.stream_chat([dict(role="user", content=text)],
             **dict(OPTIONS,relation_mode="develop",use_session_cache=False,
                    temperature=0.)))[-1]["metrics"]["relations"]["history"]


def test_binding_affects_logits_with_same_private_ids_and_returns(engine, monkeypatch):
    import quintessentia_cli.adjacent_read as ar
    setup_runtime(engine)
    engine._adjacent_develop_transfer = True
    forced = engine.tokenizer("ok.abc",add_special_tokens=False).input_ids
    observed = []
    def fixed(row,gen_history):
        observed.append(row.detach().clone())
        return forced[len(gen_history)]
    monkeypatch.setattr(engine,"_sample_next_token",fixed)
    def sample():
        observed.clear()
        h = run(engine)
        assert h['operator']=="adjacent_centre_v20"
        z = h['source_return']['conditional']
        assert z['phase']=='returned'
        assert z['adjacent']['used'] and not z['adjacent']['skipped']
        return tuple(observed),z['adjacent']
    base,stats=sample()
    assert stats['row_calls']==stats['blocks']*stats['row_chunks']>0
    with monkeypatch.context() as c:
        c.setattr(ar.Binding, 'edits', lambda *args: ())
        free,_=sample()
    assert not base[0].equal(free[0]) and base[-1].equal(free[-1])
    rerun,_=sample()
    assert all(a.equal(b) for a,b in zip(base,rerun))
    observed.clear()
    h=run(engine,EVENT+"Who must be first in round X? Answer in one word.")
    assert h['operator']=="adjacent_centre_v20"


def test_failed_or_cancelled_binding_never_survives(engine,monkeypatch):
    from src import source_attention
    setup_runtime(engine)
    engine._adjacent_develop_transfer = True
    with monkeypatch.context() as c:
        c.setattr(source_attention,"restrict_rows",lambda *args:None)
        h=run(engine)
        view=h['source_return']['conditional']
        assert not view['adjacent']['used'] and view['adjacent']['skipped']
        assert not view['path_used']
    seen=[]
    native=PathRead.project
    def stop(v, start, x):
        if v.row_edits:
            seen.append(v)
            raise GenerationCancelled("during projection")
        return native(v,start,x)
    with monkeypatch.context() as c:
        c.setattr(PathRead,'project',stop)
        with pytest.raises(GenerationCancelled):
            run(engine)
    v=seen[0]
    assert v.phase=='disposed' and not v.row_edits
    assert v.contact is v.endpoint is v.cache is v.local is None
    assert not engine.engine._develop_source_history
    assert run(engine)['operator']=='adjacent_centre_v20'
