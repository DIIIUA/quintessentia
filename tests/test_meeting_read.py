from dataclasses import replace

import pytest
import torch

from quintessentia_cli.meeting_read import MeetingFrontier, MeetingRead, purpose
from quintessentia_cli.question_probe import ProbeRead
from quintessentia_cli.revisit_read import operands
from quintessentia_cli.review_evidence import declared_task, Assessment
from test_pause_resume import engine, OPTIONS
from test_provisional_read import configure_review, LABELS
from test_review_evidence import message, INPUT
from test_revisit_read import Literal


def test_competing_needs_and_authority_over_an_open_step():
    t = declared_task(message(), LABELS)
    must = MeetingFrontier(t)
    can = MeetingFrontier(replace(t, query=replace(t.query, modality='can')))
    for f in (must, can):
        clash = f.transition('', 'C')
        assert clash == Assessment('blocked_with_probe', ((0,1),))
        assert f.transition('A, ', 'A, C') == Assessment('blocked', ((1,),))
        assert f.transition('', 'Q') is None
        assert f.transition('C, ', 'C, A') is None
    assert must.transition('', 'A') == can.transition('', 'B') == Assessment('lost_probe')
    assert must.transition('', 'B') is can.transition('', 'A') is None
    # One declared fact can make the entire projection inconsistent.
    cycle=replace(t, facts=t.facts+(replace(t.facts[0],origin=2,before='C',after='A'),))
    assert MeetingFrontier(cycle).transition('', 'C') is None


def test_role_depends_only_on_question_and_fits_budget_before_activation():
    task=declared_task(message(),LABELS)
    parts=operands(Literal(),INPUT,task,512)
    q,links=parts
    cap=len(q)+sum(len(ids) for _,ids in links)
    role=purpose("must",False)
    assert role!=purpose("can",False)
    with pytest.raises(ValueError):
        purpose("which",False)
    def make(room):
        return MeetingRead.build(Literal(), LABELS, [1,2], task, parts, room)
    assert type(make(cap+len(role)-1)) is ProbeRead
    reader=make(cap+len(role))
    assert reader.extra_tokens==cap+len(role)
    assert reader.reminder(Assessment('blocked_with_probe',((777,),))) is None
    assert not reader.pending_probe and reader.contact is None
    assert reader.reminder(Assessment('lost_probe'))==q+tuple(map(ord,role))
    reader.release('cancelled')
    assert not reader.role and not reader.question and reader.request.task is None


@pytest.mark.parametrize('abort', [False,True])
def test_combined_return_once_before_sample(engine,monkeypatch,abort):
    configure_review(engine)
    engine._prefix_develop_transfer=engine._probe_develop_transfer=engine._meeting_develop_transfer=True
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    text='Idea: Yes\nBasis: A,B,C\nReturn: a\nDone'
    tokens=engine.tokenizer.encode(text,add_special_tokens=False)
    assert len(tokens)==len(text)
    boundary=text.index('A,B,C')
    invalid=engine.tokenizer.encode('C',add_special_tokens=False)[0]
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
            logits[0,invalid if len(got)==boundary else tokens[len(got)]]=logits.max()+100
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
        assert h['operator']=='meeting_centre_v32'
        b=h['source_return']['conditional']
        assert b['question_probe']==dict(attempts=1,decisions=1,positions=len(pieces))
        assert b['meeting']['combined_decisions']==1
        assert b['meeting']['combined_positions']==len(pieces)
        assert b['decisions']==b['prefix_review']['decisions']==1
        assert torch.equal(got[boundary],returned[-1])
        tail=engine.tokenizer.decode(pieces[views[0].stop:],skip_special_tokens=False)
        assert tail==('In round X, A finished before C.\nIn round X, B finished before C.\n'
                      'Must A be first in round X?\n'+purpose('must',False)+'Basis: ')
    assert views and all(isinstance(v,MeetingRead) for v in views)
    assert all(v.cache is v.local is v.frontier is v.request.task is None and not v.pending_probe for v in views)
    assert engine._develop_history is None and not engine.engine._auxiliary_depth
    assert not engine.engine._develop_source_history
