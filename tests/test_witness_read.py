from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli import witness_read
from quintessentia_cli.event_read import parse
from quintessentia_cli.event_paths import render, encode
from quintessentia_cli.event_relation import Query
from test_conditional_read import configure
from test_pause_resume import engine, OPTIONS

EVENT = ("Participants: A, B, C. No ties. In round X, A finished before B. "
         "In round X, C finished before B. ")
Q = "Must A be before C in round X? Answer in one word."


def test_groups_are_complementary_not_a_vote():
    rows = (1, 1, 0, 1)
    assert witness_read.partition(rows, bool, "can") == ((0,1,3),(2,))
    assert witness_read.partition(rows, bool, "must") == ((2,),(0,1,3))
    for cases in ((),(0,0),(1,1)):
        assert witness_read.partition(cases, bool, "must") is None
    assert witness_read.partition(rows, bool, "which") is None


def test_no_offsets_no_restriction():
    rows = (("a","b"),("b","a"))
    text = render("K", rows, False)
    # Correct number of tokens but all offsets simply point to the header.
    fake = lambda *a, **k: SimpleNamespace(input_ids=[1,2],offset_mapping=[(0,1),(0,1)])
    assert witness_read.locate(fake,(1,2),text,rows,Query("K","first","a",modality="can"),90) is None


def test_two_directions_same_tokens(engine):
    t = engine.tokenizer
    rows = (("Anton","Ana","Борис"),("Ana","Anton","Борис"))
    text = render("X", rows, True)
    ids = encode(t, text, 1000)
    assert ids
    def locate(paths, q):
        return witness_read.locate(t,ids,text,paths,Query("X","before","Ana","Anton",q),15)
    a,b = locate(rows,"must"),locate(rows,"can")
    assert a.relevant == b.other and a.other == b.relevant and a.end == 15+len(ids)
    assert locate(rows[::-1],"can") is None
    assert a.relevant[0][1] < a.other[0][0]


def setup_runtime(eng):
    configure(eng)
    eng.speculator=None
    eng._review_develop_transfer=eng._event_develop_transfer=True
    eng._transition_develop_transfer=eng._successor_develop_transfer=True
    eng._path_develop_transfer=eng._witness_develop_transfer=True


def test_counterexample_only_until_word_ends(engine,monkeypatch):
    setup_runtime(engine)
    forced=engine.tokenizer("ok.abc",add_special_tokens=False).input_ids
    opts=dict(OPTIONS,relation_mode="develop",use_session_cache=False,temperature=0.)
    def run(on, question=Q):
        engine._witness_develop_transfer=on
        seen=[]
        def fixed(row,gen_history):
            seen.append(row.detach().clone())
            return forced[len(gen_history)]
        monkeypatch.setattr(engine,"_sample_next_token",fixed)
        answer=list(engine.stream_chat([dict(role="user",content=EVENT+question)],**opts))[-1]
        return seen,answer["metrics"]["relations"]["history"]
    normal,h=run(False)
    assert h["operator"]=="path_centre_v15"
    live,stats=run(True)
    report=stats["source_return"]["conditional"]
    assert stats["operator"]=="witness_centre_v16", report
    w=report["witness"]
    assert w["blocks"]>0 and w["calls"]==w["blocks"]*3 and w["skipped"]==0
    assert report["phase"]=="returned"
    assert [i for i,(a,b) in enumerate(zip(normal,live)) if not torch.equal(a,b)]==[0,1,2]
    for text in (Q.replace("before C","before B"),Q.replace("Must A be before C","Who must be first")):
        plain,_=run(False,text)
        still,m=run(True,text)
        assert m["operator"]=="path_centre_v15" and all(torch.equal(a,b) for a,b in zip(plain,still))
    check,_=run(True)
    assert all(torch.equal(x,y) for x,y in zip(live,check))


def test_partial_contact_is_not_used(engine,monkeypatch):
    from src import source_attention
    setup_runtime(engine)
    monkeypatch.setattr(source_attention,"restrict",lambda *args,**kwargs:None)
    out=list(engine.stream_chat([dict(role="user",content=EVENT+Q)],
        **dict(OPTIONS,relation_mode="develop",use_session_cache=False,temperature=0.)))[-1]
    h=out['metrics']['relations']['history']
    w=h["source_return"]["conditional"]["witness"]
    assert w["skipped"] and not w["used"] and h["operator"]=="successor_centre_v14"
