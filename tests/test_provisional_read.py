import pytest
import torch
from quintessentia_cli.provisional_read import Sections, ProvisionalRead, validate
from test_source_scope import Letters
from test_pause_resume import engine, OPTIONS, MESSAGES
from test_witness_read import setup_runtime, EVENT, Q

LABELS = ('Idea:', 'Basis:', 'Return:')


@pytest.mark.parametrize("labels",[
    ('a','b'), ('a','a','b'), ('a','ab','b'), ('a',' ','c'), ('a','b\nc','d'),
    ('a',None,'b'), ('a','\ufffd','c'), 'abc', ['a','b','c']])
def test_bad_labels(labels):
    with pytest.raises(ValueError):
        validate(labels)


@pytest.mark.parametrize('text,reason',[
    ('Unstructured', 'unverified_header'), ('Idea: \n','empty_section'),
    ('Idea:a\nBasis:\n','empty_section'), ('Idea:a\nReturn:b\n','unverified_header'),
    ('Idea:a\nBasis:b\nElse:', 'unverified_header'), ('Idea:a\r\n','unsupported_break')])
def test_no_authority_from_malformed_structure(text,reason):
    r=Sections(Letters(),LABELS)
    for t in map(ord,text):
        assert not r.deciding
        if not r.advance(t):break
    assert r.reason==reason and not r.ids and not r.advance(100) and not r.deciding


def test_only_project_body_tokens_and_require_actual_projection():
    s='Idea: X\nBasis: X\nReturn: Y\nX'
    v=ProvisionalRead(Letters(),LABELS,5)
    hidden=[]; used=[]
    v2=ProvisionalRead(Letters(),LABELS,5)
    for i,t in enumerate(map(ord,s)):
        v2.request.advance(t)
        assert not v2.selected()
        live=v.request.advance(t)
        x=torch.ones(1,1,3)
        y=v.project(i+5,x)
        if not y.any():hidden.append(i)
        assert x.all()
        if live and v.selected():used.append(i)
    assert hidden==[5,6] and used==list(range(s.index('Return:')+6,s.index('\nX')))
    assert v.stats()['decisions']==3 and v.stats()['projected']==2


def test_byte_splits_and_boundary_merges():
    class Bytes:
        def decode(self,ids,**kw):return bytes(ids).decode('utf8','replace')
    r=Sections(Bytes(),('Мысль:', 'Данные:', 'Итог:'))
    assert all(r.advance(i) for i in 'Мысль: Кот\nДанные: Дом\nИтог:'.encode())
    assert r.deciding and r.expected==len(' Кот'.encode())
    class Pieces:
        def decode(self,ids,**kw):
            return ''.join(['Idea:', ' X\n', 'Idea: X', ' X','\n','Basis:', 'X.\n','Return:'][i] for i in ids)
    for value in ([0,1],[2]):
        p=Sections(Pieces(),LABELS)
        assert not all(p.advance(i) for i in value) and not p.deciding
    p=Sections(Pieces(),LABELS)
    assert all(p.advance(i) for i in [0,3,4,5,6,7]) and p.deciding


def configure_review(eng):
    setup_runtime(eng)
    eng._retain_develop_transfer=eng._reciprocal_develop_transfer=True
    eng._precise_develop_transfer=True


def test_actual_output_reopens_primary_at_line_break(engine,monkeypatch):
    configure_review(engine)
    text='Idea: X\nBasis: fact\nReturn: a\nMore'
    ids=engine.tokenizer.encode(text,add_special_tokens=False)
    assert len(ids)==len(text)
    def trial(labels,mode='develop',cache=False):
        saved=[]
        def force(row,history):
            saved.append(row.detach().clone())
            return ids[len(saved)-1]
        monkeypatch.setattr(engine,'_sample_next_token',force)
        opts=dict(OPTIONS,max_new_tokens=len(ids),relation_mode=mode,
                  use_session_cache=cache,review_sections=labels)
        engine.reset_session()
        done=list(engine.stream_chat(MESSAGES,**opts))[-1]
        assert getattr(engine.engine, "_develop_source_history", None) is None
        return saved,done['metrics']['relations'].get('history',{})
    ref,_=trial(None)
    run,report=trial(LABELS)
    assert report['operator']=='provisional_centre_v27'
    s=report['source_return']['conditional']
    assert s['projected']==2 and s['decisions']==3 and s['stop_reason']=='completed'
    start=text.index('Return:')+7
    stop=text.index('\nMore')+1
    assert len(ref)==len(run)==len(ids)
    changes=[i for i,(x,y) in enumerate(zip(run,ref)) if not torch.equal(x,y)]
    assert changes and all(start<=i<stop for i in changes)
    assert any(not torch.equal(run[i],ref[i]) for i in range(start,stop))
    second,_=trial(LABELS)
    assert all(torch.equal(x,y) for x,y in zip(run,second))
    untouched,h=trial(('Else:','Basis:','Return:'))
    assert h['operator']=='reciprocal_centre_v26'
    assert all(torch.equal(x,y) for x,y in zip(ref,untouched))
    for mode,cache in [('original',False),('develop',True)]:
        x,_=trial(None,mode,cache)
        y,h=trial(LABELS,mode,cache)
        assert 'conditional' not in h.get('source_return',{})
        assert all(torch.equal(a,b) for a,b in zip(x,y))


def test_do_not_replace_an_existing_view(engine):
    configure_review(engine)
    opts=dict(OPTIONS,relation_mode='develop',review_sections=LABELS,use_session_cache=False)
    r=list(engine.stream_chat([dict(role='user',content=EVENT+Q)],**opts))[-1]
    s=r['metrics']['relations']['history']['source_return']['conditional']
    assert s.get('kind')!='provisional_sections'


def test_interruption_disposes_secondary(engine,monkeypatch):
    configure_review(engine)
    views=[]
    old=ProvisionalRead.start
    def record(self,*a):
        views.append(self)
        old(self,*a)
    monkeypatch.setattr(ProvisionalRead,'start',record)
    ids=engine.tokenizer.encode('Idea: provisional',add_special_tokens=False)
    monkeypatch.setattr(engine,'_sample_next_token',lambda r,h:ids[len(h)])
    it=engine.stream_chat(MESSAGES,**dict(OPTIONS,relation_mode='develop',review_sections=LABELS,
                                         max_new_tokens=len(ids),use_session_cache=False))
    try:
        for item in it:
            if item.get('tokens',0)>7:break
    finally:it.close()
    v,=views
    assert v.cache is v.local is None and not v.request.ids and not v.request.text
    assert not engine.engine._develop_source_history and engine._develop_history is None
