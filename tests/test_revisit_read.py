from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli.revisit_read import RevisitRead, operands, cited_clauses
from quintessentia_cli.review_evidence import Assessment, assess, declared_task
from test_provisional_read import configure_review, LABELS
from test_review_evidence import message, INPUT
from test_source_scope import Letters
from test_pause_resume import engine, OPTIONS


class Literal(Letters):
    all_special_ids = []

    def __call__(self, text, **_):
        return SimpleNamespace(input_ids=list(map(ord,text)))


def text(ids):
    return Literal().decode(ids)


def test_source_origins_define_the_obstruction_and_spare_limit():
    question = ("Participants: A, B, C. No ties. In round X, A finished before B. "
                "In round Y, C finished before B. In round X, A finished before B. "
                "In round X, B finished before C. Can C be before A in round X?")
    task = declared_task(message(question),LABELS)
    check = assess(task,True,'ABC')
    assert check.exclusions == ((0,2,3),)
    ask, links = operands(Literal(), question, task, 256)
    assert text(ask) == "Can C be before A in round X?\n"
    lines = cited_clauses(links,check)
    assert text(lines) == "In round X, A finished before B.\nIn round X, B finished before C.\n"
    assert cited_clauses(links,Assessment("closed_alternatives",((1,),))) is None
    assert cited_clauses(links,Assessment("opposing_example")) == ()
    assert not operands(Literal(),question,task,len(ask)+len(lines)-1)
    assert operands(Literal(),question,task,len(ask)+len(lines)) == (ask,links)
    bad = Literal()
    bad.all_special_ids = [ord("B")]
    assert not operands(bad,question,task,256)


def test_unavailable_memory_declines_before_allocation():
    task=declared_task(message(),LABELS)
    view=RevisitRead(Literal(), LABELS, [0], task, operands(Literal(),INPUT,task,512))
    runtime=SimpleNamespace(_develop_history=None,engine=SimpleNamespace(
        device=torch.device("cpu"),model=SimpleNamespace()))
    view.prepare(runtime,True)
    assert view.phase=="managed_cache" and not view.prompt and not view.links
    assert view.local is view.cache is None and not view.calls


@pytest.mark.parametrize("choice,order,should",[("Yes","B,A,C",True),("No","A,B,C",False),
                                                ("Yes","A,C,B",False),("Yes","A,B,C",False)])
def test_only_verified_check_reopens_at_conclusion(engine,monkeypatch,choice,order,should):
    configure_review(engine)
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    sentence=f"Idea: {choice}\nBasis: {order}\nReturn: a\nDone"
    ids=engine.tokenizer.encode(sentence,add_special_tokens=False)
    assert len(ids)==len(sentence)
    views=[]
    native=RevisitRead.start
    def track(view,*args):
        views.append(view)
        native(view,*args)
    monkeypatch.setattr(RevisitRead,"start",track)
    original=engine.engine._forward_step
    temporary=[]
    def observe(tokens,*args,**kwargs):
        if getattr(engine.engine,"_auxiliary_depth",0):
            temporary.extend(tokens[0].tolist())
        return original(tokens,*args,**kwargs)
    monkeypatch.setattr(engine.engine,"_forward_step",observe)
    def run(enabled):
        outputs=[]
        def force(logits, history):
            outputs.append(logits.clone())
            return ids[len(outputs)-1]
        monkeypatch.setattr(engine,"_sample_next_token",force)
        opts=dict(OPTIONS,relation_mode="develop",use_session_cache=False,
                  review_sections=LABELS if enabled else None,max_new_tokens=len(ids))
        result=list(engine.stream_chat(message(),**opts))[-1]
        assert getattr(engine.engine,"_develop_source_history",None) is None
        return outputs,result["metrics"]["relations"]["history"]
    reference,_=run(False)
    result,history=run(True)
    view,=views
    assert not view.check and not view.header and not view.links and not view.prompt
    assert view.cache is view.local is None
    stats=history["source_return"]["conditional"]
    start=sentence.index("Return:")+len("Return:")
    diff=[j for j,(a,b) in enumerate(zip(reference,result)) if not torch.equal(a,b)]
    if should:
        assert history["operator"]=="revisit_centre_v29"
        assert stats["decisions"]==3 and stats["stop_reason"]=="completed"
        assert stats["positions"]==len(temporary)
        private=engine.tokenizer.decode(temporary[view.stop:],skip_special_tokens=False)
        assert private==f"Basis: {order}\nMust A be first in round X?\nReturn: a"
        assert diff and all(start<=j<start+3 for j in diff)
    else:
        assert history["operator"]=="reciprocal_centre_v26"
        assert stats["calls"]==0 and not temporary and not diff


def test_interrupted_before_proof_never_starts_replay(engine,monkeypatch):
    configure_review(engine)
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    views=[]
    original=RevisitRead.start
    def track(view,*args):
        views.append(view)
        original(view,*args)
    monkeypatch.setattr(RevisitRead,"start",track)
    ids=engine.tokenizer.encode("Idea: Yes\nBasis: B,A,C\nReturn: a",add_special_tokens=False)
    monkeypatch.setattr(engine,"_sample_next_token",lambda logits,h:ids[len(h)])
    it=engine.stream_chat(message(),**dict(OPTIONS,max_new_tokens=len(ids),use_session_cache=False,
                                         review_sections=LABELS,relation_mode="develop"))
    try:
        for item in it:
            if item.get("tokens",0)>12:break
    finally:
        it.close()
    view,=views
    assert view.local is view.cache is None and not view.calls
    assert not view.request.ids and not view.check and not view.prompt and not view.links
    assert view.request.task is view.request.proposal is None


def test_cancel_inside_auxiliary_pass_cannot_leak_state(engine,monkeypatch):
    configure_review(engine)
    engine._evidence_develop_transfer=engine._revisit_develop_transfer=True
    ids=engine.tokenizer.encode("Idea: Yes\nBasis: B,A,C\nReturn: a",add_special_tokens=False)
    views=[]
    original=engine.engine._forward_step
    def abort(*args,**kwargs):
        if getattr(engine.engine,"_auxiliary_depth",0):
            views.append(engine._develop_history.conditional)
            raise RuntimeError("cancel private read")
        return original(*args,**kwargs)
    with monkeypatch.context() as context:
        context.setattr(engine.engine,"_forward_step",abort)
        context.setattr(engine,"_sample_next_token",lambda logits,h:ids[len(h)])
        with pytest.raises(RuntimeError,match="cancel private read"):
            list(engine.stream_chat(message(),**dict(OPTIONS,max_new_tokens=len(ids),use_session_cache=False,
                                                    review_sections=LABELS,relation_mode="develop")))
    view,=views
    assert view.cache is view.local is view.request.task is None
    assert not view.prompt and not view.header and not view.check
    assert engine._develop_history is None and not engine.engine._develop_source_history
    assert not engine.engine._auxiliary_depth
    after=list(engine.stream_chat(message("Unrelated"),**dict(OPTIONS,use_session_cache=False,
                                                            review_sections=LABELS,relation_mode="develop")))[-1]
    assert "conditional" not in after["metrics"]["relations"]["history"]["source_return"]
