from dataclasses import replace

import pytest
import torch

from quintessentia_cli.event_read import Task
from quintessentia_cli.event_relation import Fact, Query
from quintessentia_cli.question_probe import QuestionFrontier, ProbeRead
from quintessentia_cli.review_evidence import declared_task
from test_pause_resume import engine, OPTIONS
from test_provisional_read import configure_review, LABELS
from test_review_evidence import message


def test_same_evidence_opposite_observation_without_changing_the_premises():
    t = declared_task(message(), LABELS)
    must = QuestionFrontier(t)
    can = QuestionFrontier(replace(t, query=replace(t.query, modality="can")))
    for f in (must, can):
        assert f.possible('') == {False, True}
        assert f.transition('', 'C').state == 'blocked'
        assert f.transition('', 'X') is None
        assert f.possible('A,A') == set()
        assert f.transition('A', 'A,B') is None
    assert can.transition('', 'B').state == must.transition('', 'A').state == 'lost_probe'
    assert can.transition('', 'A') is must.transition('', 'B') is None
    # Add a genuine constraint and retain it via either occurrence.
    fact = Fact(2, 'X', 'A', 'B')
    for extra in ((fact,), (fact, replace(fact, origin=3))):
        f = QuestionFrontier(replace(t, facts=t.facts+extra))
        assert f.possible('') == {True}
        assert f.transition('', 'A') is None
    assert QuestionFrontier(replace(t,facts=t.facts+(replace(fact,event='Y'),))).possible('') == {False,True}
    assert not QuestionFrontier(replace(t,facts=t.facts+(Fact(2,'X','C','A'),))).possible('')


def test_ambiguous_name_last_and_before_across_token_boundaries():
    people = ('Ann','Anna','Jo','Bo')
    facts = (Fact(0,'X','Bo','Jo'),)
    t = Task(people,facts,Query('X','before','Ann','Anna','must'),())
    f = QuestionFrontier(t)
    assert f.possible('Ann') == f.possible('Bo, Ann') == {True, False}
    assert f.transition('Bo, Ann', 'Bo, Ann,').state == 'lost_probe'
    assert f.transition('Bo, Ann', 'Bo, Anna') is None
    f = QuestionFrontier(replace(t, query=Query('X','last','Jo',None,'can')))
    assert f.possible('Bo, Ann, Anna') == {True}
    assert f.possible('Bo, Jo') == {False}
    assert f.transition('Bo, ', 'Bo, Jo').state == 'lost_probe'
    assert not f.possible('Bo, Jo\n')
    assert not f.possible('Bo, \ufffd')
    assert not f.possible('Bo, A\r')


@pytest.mark.parametrize('abort', [False,True])
def test_private_return_of_literal_question_before_sample(engine,monkeypatch,abort):
    configure_review(engine)
    engine._prefix_develop_transfer=engine._probe_develop_transfer=True
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    text='Idea: Yes\nBasis: A,B,C\nReturn: a\nDone'
    tokens=engine.tokenizer.encode(text,add_special_tokens=False)
    assert len(tokens)==len(text)
    boundary=text.index('A,B,C')
    orig=engine.engine._forward_step
    got=[]; pieces=[]; views=[]; returned=[]
    def step(ids,*args,**kwargs):
        private=getattr(engine.engine,"_auxiliary_depth",0)>0
        if private:
            assert len(got)==boundary
            views.append(engine._develop_history.conditional)
            if abort:
                raise RuntimeError('probe cancelled')
            pieces.extend(ids[0].tolist())
        logits,past=orig(ids,*args,**kwargs)
        if private:
            returned.append(logits[0].clone())
        else:
            logits=logits.clone()
            logits[0,tokens[len(got)]]=logits.max()+100
        return logits,past
    def take(row,history):
        got.append(row.clone())
        return tokens[len(got)-1]
    monkeypatch.setattr(engine.engine,'_forward_step',step)
    monkeypatch.setattr(engine,'_sample_next_token',take)
    def run():
        return list(engine.stream_chat(message(), **dict(OPTIONS,relation_mode='develop',
            review_sections=LABELS,max_new_tokens=len(tokens),use_session_cache=False,temperature=0.0)))[-1]
    if abort:
        with pytest.raises(RuntimeError,match='probe cancelled'):
            run()
        assert len(got)==boundary
    else:
        h=run()['metrics']['relations']['history']
        assert h['operator']=='probe_centre_v31'
        b=h['source_return']['conditional']
        assert b['question_probe']==dict(attempts=1,decisions=1,positions=len(pieces))
        assert b['decisions']==b['prefix_review']['decisions']==1
        assert torch.equal(got[boundary],returned[-1])
        tail=engine.tokenizer.decode(pieces[views[0].stop:],skip_special_tokens=False)
        assert tail=='Must A be first in round X?\nBasis: '
    assert views and all(isinstance(v,ProbeRead) for v in views)
    assert all(v.cache is v.local is v.frontier is v.request.task is None and not v.pending_probe for v in views)
    assert engine._develop_history is None and not engine.engine._auxiliary_depth
    assert not engine.engine._develop_source_history
