from dataclasses import replace
from itertools import permutations, product
import pytest
import torch

from quintessentia_cli.event_read import Task, parse
from quintessentia_cli.event_relation import Fact,Query
from quintessentia_cli.review_evidence import assess, declared_task, instructions, EvidenceSections
from test_provisional_read import configure_review,LABELS
from test_source_scope import Letters
from test_pause_resume import engine,OPTIONS

INPUT="Participants: A, B, C. No ties. In round X, A finished before C. In round X, B finished before C. Must A be first in round X?"


def message(text=INPUT):
    return [dict(role='system',content=instructions(LABELS)),dict(role='user',content=text)]


def test_scope_exact_user_and_one_declared_format():
    assert parse(INPUT) is None
    assert declared_task(message(),LABELS).query.subject=='A'
    assert declared_task(message()[1:],LABELS)
    assert not declared_task(message(INPUT+" Assume also that B was last."),LABELS)
    assert not declared_task(message(INPUT+" Answer in one word."),LABELS)
    assert not declared_task(message()+message(),LABELS)
    assert not declared_task([dict(role='system',content='B first.')]+message()[1:],LABELS)
    assert not declared_task([dict(role='user',content=INPUT,data='other')],LABELS)


@pytest.mark.parametrize("mode,word,order,state",[
    ('Must','Yes','B, A, C','opposing_example'),
    ('Must','No','A, B, C','open_alternative'),
    ('Must','No','B, A, C','supported_example'),
    ('Must','Yes','A, B, C','compatible'),
    ('Can','Yes','B, A, C','open_alternative'),
    ('Can','No','A, B, C','opposing_example'),
    ('Can','Yes','A, B, C','supported_example'),
    ('Can','No','B, A, C','compatible'),
    ('Can','No','A, C, B','inadmissible'),
    ('Can','No','A, A, B','incomplete'),
    ('Can','No','A, B','incomplete'),
    ('Can','Maybe','A, B, C','unreadable'),
])
def test_generated_example_anchors_only_a_claim_in_scope(mode,word,order,state):
    h=EvidenceSections(Letters(),LABELS,declared_task(message(INPUT.replace("Must",mode)),LABELS))
    s=f'Idea: {word}\nBasis: {order}\nReturn:'
    for t in map(ord,s):
        assert not h.deciding
        if not h.advance(t):break
    assert h.assessment.state==state
    assert h.deciding==(state=='opposing_example')
    assert repr(word) not in repr(h.stats()) and repr(order) not in repr(h.stats())


@pytest.mark.parametrize("ru", [False, True])
def test_inline_format_is_exact_and_cannot_conceal_other_conditions(ru):
    suffix = "\n" + instructions(LABELS, russian=ru, inline=True)
    request = message(INPUT+suffix)[1:]
    assert declared_task(request,LABELS) == declared_task(message(),LABELS)
    assert request[0]["content"] == INPUT+suffix
    for text in [INPUT+suffix+" B first.", INPUT+" B first."+suffix, INPUT+suffix*2,
                 INPUT+suffix.replace('Idea:', 'Trial:')]:
        assert declared_task(message(text)[1:],LABELS) is None
    assert declared_task(message(INPUT+suffix),LABELS) is None


def test_same_record_is_an_example_not_a_fact_in_both_directions():
    a=declared_task(message(),LABELS)
    b=replace(a,query=replace(a.query,modality='can'))
    assert not assess(a,False,'ABC').reopen
    assert assess(b,False,'ABC').reopen
    facts=a.facts+(Fact(2,'Y','A','B'),Fact(3,'X','A','B'),Fact(4,'X','A','B'))
    confirmed=assess(replace(a,facts=facts),False,'ABC')
    assert confirmed.state=='closed_alternatives' and confirmed.exclusions==((3,4),(0,1))
    assert assess(replace(a,facts=facts[:-1]),False,'ABC').reopen
    assert not assess(replace(a,facts=facts[:-2]),False,'ABC').reopen
    assert assess(replace(a,facts=facts+(Fact(5,'X','C','A'),)),False,'ABC').state=='inconsistent'
    assert not assess(replace(a,facts=facts+(facts[-1],)),False,'ABC').reopen


def test_all_two_way_questions_on_three_participants():
    people=tuple('ABC')
    arcs=tuple(permutations(people,2))
    for bits in range(1,1<<len(arcs)):
        facts=tuple(Fact(i,'Z',*e) for i,e in enumerate(arcs) if bits>>i&1)
        ways=[p for p in permutations(people) if all(p.index(x.before)<p.index(x.after) for x in facts)]
        for pos,name,mode in product(('first','last','before'),people,('must','can')):
            for other in ([p for p in people if p!=name] if pos=='before' else [None]):
                q=Query('Z',pos,name,other,mode)
                task=Task(people,facts,q,())
                def prop(p):
                    if other:return p.index(name)<p.index(other)
                    return name==p[0 if pos=='first' else -1]
                for proposal,example in product([True,False],ways):
                    s=assess(task,proposal,example)
                    # A compatible example is not proof of a universal.
                    if mode=='can' and not proposal:expected=prop(example)
                    elif mode=='must' and proposal:expected=not prop(example)
                    else:expected=not any(prop(x)==proposal for x in ways)
                    assert s.reopen==expected
                    if s.exclusions:
                        assert all(s.exclusions)
                        assert all(set(group)<={f.origin for f in facts} for group in s.exclusions)


def test_actual_permission_releases_only_after_proof(engine,monkeypatch):
    configure_review(engine)
    engine._evidence_develop_transfer=True
    def run(w,order,enabled,text=INPUT):
        body=f"Idea: {w}\nBasis: {order}\nReturn: X\nMore"
        ids=engine.tokenizer.encode(body,add_special_tokens=False)
        saved=[]
        def forced(row,history):
            saved.append(row.detach().clone())
            return ids[len(saved)-1]
        monkeypatch.setattr(engine,'_sample_next_token',forced)
        opts=dict(OPTIONS,max_new_tokens=len(ids),relation_mode='develop',use_session_cache=False,
                  review_sections=LABELS if enabled else None)
        result=list(engine.stream_chat(message(text),**opts))[-1]
        assert getattr(engine.engine,'_develop_source_history',None) is None
        return saved,result['metrics']['relations']['history'],body.index('Return:')+len('Return:')
    for w,order,state in [('Yes','B,A,C','opposing_example'),('No','A,B,C','open_alternative'),
                          ('No','B,A,C','supported_example'),('Yes','C,A,B','inadmissible')]:
        a,_,_=run(w,order,False)
        b,h,at=run(w,order,True)
        report=h['source_return']['conditional']
        assert report['evidence']['state']==state
        delta=[i for i,(x,y) in enumerate(zip(a,b)) if not torch.equal(x,y)]
        if state=='opposing_example':
            assert h['operator']=='evidence_centre_v28' and report['decisions']==3
            assert delta and all(at<=k<at+3 for k in delta)
        else:
            assert not delta and report['decisions']==0
            assert h['operator']=='reciprocal_centre_v26'
    _,h,_=run('Yes','B,A,C',True,'An unrelated request')
    assert 'conditional' not in h['source_return']
