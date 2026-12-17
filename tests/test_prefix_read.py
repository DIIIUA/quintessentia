from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli.event_read import Task
from quintessentia_cli.event_relation import Fact, Query
from quintessentia_cli.prefix_read import Frontier, PrefixRead
from quintessentia_cli.review_evidence import declared_task
from test_provisional_read import configure_review, LABELS
from test_review_evidence import message
from test_revisit_read import Literal
from test_pause_resume import OPTIONS, engine


def test_all_visible_prefixes_and_same_event_predecessors():
    people=tuple("ABC")
    pairs=tuple(permutations(people,2))
    orders=tuple(permutations(people))
    for m in range(1,64):
        facts=tuple(Fact(i,'X',a,b) for i,(a,b) in enumerate(pairs) if m>>i&1)
        front=Frontier(Task(people,facts,Query('X','last'),()))
        valid=[p for p in orders if all(p.index(f.before)<p.index(f.after) for f in facts)]
        for p in orders:
            for n in range(1,4):
                state=front.read(', '.join(p[:n]))
                if not valid:
                    assert state.state=='unverified'
                else:
                    assert (state.state=='open')==any(q[:n]==p[:n] for q in valid)
                    assert bool(state.exclusions)==(state.state=='blocked')


def test_coincident_names_and_recall_only_unfulfilled_clauses():
    people=("Ann","Anna","Joe","Bob")
    t=Task(people,(Fact(0,'X','Joe','Ann'),Fact(1,'X','Bob','Joe'),
                   Fact(2,'Y','Joe','Anna'),Fact(3,'X','Joe','Ann')),Query('X','first'),())
    f=Frontier(t)
    assert f.read(' Ann').state=='open'  # Anna still possible
    assert f.read(' Ann,').exclusions==((0,1,3),)
    assert f.read('Bob,Ann ').exclusions==((0,3),)
    assert f.read('Bob, Joe, Ann').state=='open'
    assert f.read('Bob, Bob').state=='unverified'
    assert f.read(' A\ufffd').state=='unverified'
    assert f.read(' Bob, Anna\n').state=='unverified'
    changed=replace(t,facts=t.facts[:1]+(replace(t.facts[1],event="Y"),)+t.facts[2:])
    assert Frontier(changed).read('Joe').state=='open'
    assert f.read('Joe').state=='blocked'


def test_no_retroactive_repair_or_assumption_from_malformed_input():
    f=Frontier(declared_task(message(),LABELS))
    r=SimpleNamespace(tokenizer=Literal(),text="Basis: ",ids=list(map(ord,"Basis: ")),labels=LABELS)
    assert f.forecast(r,ord('C')).state=='blocked'
    assert f.forecast(r,ord('A')) is None
    assert f.forecast(r,ord('Q')) is None
    r.ids.append(ord('C'))
    r.text+='C'
    assert f.forecast(r,ord(',')) is None
    r.text='Basis: A'
    assert f.forecast(r,ord('B')) is None


@pytest.mark.parametrize("abort",[False,True])
def test_proposed_token_is_not_committed_and_private_branch_is_disposed(engine,monkeypatch,abort):
    configure_review(engine)
    engine._prefix_develop_transfer=True
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    sentence='Idea: Yes\nBasis: B,A,C\nReturn: a\nDone'
    ids=engine.tokenizer.encode(sentence,add_special_tokens=False)
    assert len(ids)==len(sentence)
    at=sentence.index('B,A,C')
    # This is the first B in the body, after the space was accepted.
    blocked=engine.tokenizer.encode('C',add_special_tokens=False)[0]
    original=engine.engine._forward_step
    sampled=[]
    calls=[]
    views=[]
    branch=[]
    def observe(tokens,*args,**kwargs):
        private=getattr(engine.engine,"_auxiliary_depth",0)>0
        if private:
            views.append(engine._develop_history.conditional)
            if abort:
                raise RuntimeError("cancel prefix pass")
            calls.append((len(sampled),tokens[0].tolist()))
        logits,past=original(tokens,*args,**kwargs)
        if private and len(sampled)==at:
            branch.append(logits[0].detach().clone())
        # A deliberate local conflict at one open position, nowhere else.
        if not private:
            logits=logits.clone()
            target=blocked if len(sampled)==at else ids[len(sampled)]
            logits[0,target]=logits.max()+100
        return logits,past
    def take(row,history):
        sampled.append(row.detach().clone())
        return ids[len(sampled)-1]
    def run():
        return list(engine.stream_chat(message(),**dict(OPTIONS,relation_mode='develop',
          review_sections=LABELS,max_new_tokens=len(ids),use_session_cache=False,temperature=0.0)))[-1]
    monkeypatch.setattr(engine.engine,"_forward_step",observe)
    monkeypatch.setattr(engine,"_sample_next_token",take)
    if abort:
        with pytest.raises(RuntimeError,match="cancel prefix pass"):run()
        assert len(sampled)==at
    else:
        h=run()['metrics']['relations']['history']
        v=h['source_return']['conditional']
        stats=v['prefix_review']
        assert h['operator']=='prefix_centre_v30'
        assert stats['decisions']==1 and stats['conclusion_decisions']==3
        assert v['decisions']==4
        assert calls[0][0]==at
        assert branch and torch.equal(sampled[at],branch[-1])
        assert v['evidence']['state']=='opposing_example'
        early=[x for j,piece in calls if j==at for x in piece]
        assert len(early)==stats['positions']
        tail=engine.tokenizer.decode(early[views[0].stop:],skip_special_tokens=False)
        assert tail=='In round X, A finished before C.\nIn round X, B finished before C.\nBasis: '
        assert v['positions']>len(early)
    assert views and all(isinstance(v,PrefixRead) for v in views)
    assert all(v.cache is v.local is v.frontier is v.request.task is None for v in views)
    assert not engine.engine._auxiliary_depth and engine._develop_history is None
    assert not engine.engine._develop_source_history


def test_nongreedy_never_predicts_leader_as_action(engine,monkeypatch):
    configure_review(engine)
    engine._prefix_develop_transfer=True
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    def bad(*a):raise AssertionError('must not inspect a nongreedy candidate')
    monkeypatch.setattr(PrefixRead,'start',bad)
    out=list(engine.stream_chat(message(),**dict(OPTIONS,relation_mode='develop',temperature=.7,
                       review_sections=LABELS,max_new_tokens=2,use_session_cache=False)))[-1]
    assert 'prefix_review' not in out['metrics']['relations']['history']['source_return']['conditional']
