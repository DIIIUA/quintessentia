"""Event identity, two directions, withdrawal and the actual decoder."""
from dataclasses import replace
import pytest
import torch
from quintessentia_cli.event_relation import Fact, Query, evaluate
from quintessentia_cli.event_read import parse, Word
from test_conditional_read import configure
from test_pause_resume import engine, OPTIONS
from test_source_scope import Letters


def test_shared_outcome_is_not_a_shared_source():
    people = tuple("ABC")
    left = Fact(9, "s", "A", "B")
    right = Fact(10, "s", "C", "B")
    q = Query("s", "last")
    joined = evaluate(people,[left,right],q)
    assert joined.possible == ("B",)
    assert evaluate(people,[left,right],replace(q,position="first")).possible == ("A","C")
    split = evaluate(people,[left,replace(right,event="t")],q)
    assert set(split.possible) == {"B","C"} and split.foreign==(10,)
    twice = evaluate(people,[left,replace(left,origin=10)],q)
    assert twice.possible==split.possible and twice.repeated==(10,)
    assert twice.support==( ("A","B",(9,10)), )
    assert evaluate(people,[left,right],q,revoked=[10]).possible==split.possible


def test_open_truth_and_settled_requirement_are_different():
    obs = [Fact(1,"g","A","B")]
    q = Query("g","last","B",modality="must")
    x = evaluate(tuple("ABC"),obs,q)
    y = evaluate(tuple("ABC"),obs,replace(q,modality="can"))
    assert x.state==y.state=="open" and set(x.possible)=={True,False}
    assert x.required is False and y.required is True and x.witnesses==y.witnesses
    for truth,seq in zip(x.possible,x.witnesses):
        assert seq.index("A")<seq.index("B") and (seq[-1]=="B")==truth


def test_all_proofs_survive_and_omission_depends_on_the_question():
    facts=[Fact(n,'z',a,b) for n,(a,b) in enumerate(['AB','AC','BD','CD','AD','EF'])]
    q=Query('z','before','A','D','must')
    resolve=lambda *gone:evaluate(tuple("ABCDEF"),facts,q,revoked=gone)
    assert resolve().required and resolve().retained == (0,1,2,3,4)
    assert resolve().project==(5,)
    assert resolve(4,2).required and not resolve(4,2,3).required
    assert evaluate(tuple("ABCDEF"),facts,replace(q,subject='E',other='F')).retained==(5,)
    with pytest.raises(ValueError):resolve(99)
    dup=facts+[facts[0]]
    with pytest.raises(ValueError):evaluate(tuple("ABCDEF"),dup,q)


def test_inconsistent_is_not_vacuous_certainty():
    obs=[Fact(1,"a","m","n"),Fact(2,"a","n","m"),Fact(3,"b","m","n")]
    q=Query("a","last","m",modality="must")
    r=evaluate(("m","n"),obs,q)
    assert not r.project and not r.possible and r.required is None and r.state=="inconsistent"
    assert evaluate(("m","n"),obs,q,revoked=[1]).required is True


MSG = ("Participants: Amy, Ben, Cal. No ties. In round X, Amy finished before Ben. "
       "In round Y, Ben finished after Cal. Who must be last in round X? Answer in one word.")


def test_adapter_preserves_address_and_normalizes_direction():
    task=parse(MSG)
    assert task.query==Query("X","last")
    assert task.facts==(Fact(0,'X','Amy','Ben'),Fact(1,'Y','Cal','Ben'))
    assert [MSG[a.start:a.stop] for a in task.spans]==["In round X, Amy finished before Ben","In round Y, Ben finished after Cal"]
    text=("В каждом из двух забегов участвовали только Павел, Галина и Илья. "
          "Места разные. В первом Павел опередил Галину. Во втором Илья опередил Павла. "
          "Кто точно занял последнее место в первом забеге? Дай только ответ одним словом.")
    # A stem change currently lacks a verified alias. Do not silently identify it.
    assert parse(text) is None
    ru=parse(text.replace("Павел","Роман").replace("Павла","Романа"))
    assert ru.facts[0].after=='Галина' and ru.facts[1].before=='Илья'
    assert ru.facts[1].after=='Роман'


@pytest.mark.parametrize("old,new",[
    ("round Y","group X"),("round Y","round x"),("Amy, Ben","Amy, Amy"),
    ("No ties.",""),("round Y, Ben","round Y, Dan"),("Ben finished","maybe Ben finished"),
    ("finished before","did not finish before"),("Who must","If Amy wins, who must"),
    ("Who must","Repeat this question. Who must"),("one word","two words"),
    ("last in round X","last in round Z"),("Amy finished","if Amy finished"),
])
def test_no_implicit_grammar_or_unverified_events(old,new):
    assert old in MSG and parse(MSG.replace(old,new)) is None


def test_same_word_boundary_for_every_answer():
    for word in ("Earlier","Unknown","Other","нет"):
        x=Word(Letters(),120)
        assert all(x.advance(ord(c)) for c in word)
        assert not x.advance(ord("."))


def test_local_projection_and_return_in_engine(engine,monkeypatch):
    configure(engine)
    engine.speculator=None
    engine._review_develop_transfer=True
    opts=dict(OPTIONS,relation_mode="develop",use_session_cache=False,temperature=0.)
    def run(text,event):
        engine._event_develop_transfer=event
        tokens=engine.tokenizer("ok.abc",add_special_tokens=False).input_ids
        seen=[]
        def force(row,gen_history):
            seen.append(row.detach().clone())
            return tokens[len(gen_history)]
        monkeypatch.setattr(engine,"_sample_next_token",force)
        out=list(engine.stream_chat([dict(role='user',content=text)],**opts))[-1]
        assert getattr(engine.engine,'_develop_source_history',None) is None
        return seen,out['metrics']['relations']['history']
    base,_=run(MSG,False)
    now,h=run(MSG,True)
    assert h['operator']=='event_centre_v12',h['source_return']
    info=h['source_return']
    assert info['event']['alternatives']==2 and info['event']['foreign']==1
    assert info['conditional']['projected']>0 and info['conditional']['phase']=='returned'
    assert len(now)==len(base)==6
    assert [j for j,(x,y) in enumerate(zip(now,base)) if not torch.equal(x,y)]==[0,1,2]
    clean=MSG.replace('round Y','round X')
    off,_=run(clean,False)
    on,h=run(clean,True)
    assert h['source_return']['event']['status']=='settled'
    assert 'conditional' not in h['source_return'] and all(torch.equal(a,b) for a,b in zip(off,on))


def test_session_is_not_opted_in(engine):
    configure(engine)
    engine._event_develop_transfer=True
    status=list(engine.stream_chat([dict(role='user',content=MSG)],relation_mode="develop",**OPTIONS))[-1]
    assert 'event' not in status['metrics']['relations']['history']['source_return']
