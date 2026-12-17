import pytest
import torch

from quintessentia_cli.source_scope import SourceScope, make_scope
from quintessentia_cli.source_relation import scope_relation
from src.source_attention import restrict
from test_linked_sources import records
from test_pause_resume import engine, OPTIONS


class Letters:
    def decode(self, ids, **kw):
        return "".join(map(chr, ids))


def ids(text):
    return torch.tensor([list(map(ord,text))], dtype=torch.long)


def fresh(values=("a", "ax", "by")):
    return SourceScope(Letters(), 10, "key", values)


def test_overlap_both_untrusted_and_eligible_values_can_end_the_read():
    for spelling in ("Ax","BY","key=by","KEY: Ax"):
        s = fresh()
        s.stage(10,ids(spelling))
        assert s.prefix(10,len(spelling)) == len(spelling)-1
        s.commit(10,len(spelling))
        assert s.status == "observed"
        assert not s.pending and not s.values and not s.key
        s.stage(10+len(spelling),ids("key=ax"))
        assert s.prefix(10+len(spelling),6) == 0
    assert fresh().classify("a") == "open"
    assert fresh().classify("a new requirement") == "outside"


def test_rejected_proposal_cannot_revoke_and_restage_cannot_reopen():
    s = fresh()
    s.stage(10,ids("ax other"))
    assert s.prefix(10,8)==1
    s.commit(10,1)
    assert s.status=="open"
    s.stage(11,ids("x"))
    s.stage(11,ids(" new"))
    s.commit(11,4)
    assert s.status=="outside" and s.closed_at==2
    s.stage(12,ids("ax"))
    assert s.prefix(12,2)==0


def test_non_progress_cannot_keep_an_unbounded_reader():
    s=fresh()
    s.stage(10,ids(" "*(s.limit+3)))
    s.commit(10,s.limit+3)
    assert s.status=="unverified"
    assert s.closed_at==s.limit+1 and not s.pending


@pytest.mark.parametrize("text", ["key=ax","KEY: BY","a!","ax new key=by","by","b!","k","by x"])
def test_rechunking_and_draft_tail_can_never_change_an_earlier_action(text):
    def run(chunks):
        s = fresh()
        cursor = 10
        output = []
        for chunk in chunks:
            s.stage(cursor,ids(chunk))
            take=s.prefix(cursor,len(chunk))
            output.extend(i<take for i in range(len(chunk)))
            s.commit(cursor,len(chunk))
            cursor+=len(chunk)
        return s.stats(), output
    serial = run(list(text))
    for n in range(1,len(text)):
        assert run([text[:n],text[n:]])==serial
    assert run([text])==serial


def test_only_open_part_of_a_verification_is_masked():
    before=torch.ones(1,1,4,14,dtype=torch.bool).tril_(10)
    result=restrict(before,torch.zeros(1,4,8),10,[(1,4)],rows=2)
    assert not result[:,:,:2,1:4].any()
    assert torch.equal(result[:,:,2:],before[:,:,2:])
    assert before[...,1:4].all()


def test_no_graph_capture_while_the_condition_can_change():
    from types import SimpleNamespace
    from src.dense_cudagraph_runner import RollingDenseGraphs
    runtime=SimpleNamespace(_develop_history=SimpleNamespace(scope=fresh()))
    assert RollingDenseGraphs(runtime,{}).ensure(None,10,2,20,True)==(None,None)


def test_scoped_real_engine_cleanup_and_unrelated_next_request(engine):
    engine._shared_develop_transfer=engine._coupled_develop_transfer=True
    engine._linked_develop_transfer=engine._rooted_develop_transfer=engine._scoped_develop_transfer=True
    def run(msg):
        return list(engine.stream_chat(msg, relation_mode="develop", **OPTIONS))[-1]["metrics"]
    a=run(records())
    h=a["relations"]["history"]
    assert h["operator"]=="scoped_centre_v9"
    assert h["source_return"]["applied"]>0
    assert h["source_return"]["lifetime"]["state"] in ("outside","observed","open")
    assert engine.engine._develop_source_history is None
    b=run(records("Use only the user record."))
    assert b["cached_prefix_tokens"]==0
    assert b["relations"]["history"]["source_return"]["state"]=="ambiguous"
    assert "lifetime" not in b["relations"]["history"]["source_return"]


def test_pause_during_answer_reads_only_the_already_committed_part():
    from types import SimpleNamespace
    msg=records(later="east")
    span=SimpleNamespace(source=SimpleNamespace(blocked=((1,3),),stop=10,state="resolved",records=3))
    text="west"
    tokens=[0]*10 + list(map(ord,text))
    s=make_scope(Letters(),msg,span,tokens,12)
    assert s.status=="open" and s.active==2
    s.stage(12,ids("st"))
    assert s.prefix(12,2)==1
    s.commit(12,2)
    assert s.stats()==make_scope(Letters(),msg,span,tokens,14).stats()


def test_old_reply_remains_a_consequence_not_an_assignment():
    prior=records("Read only the assistant record.",later="north")
    ask=dict(role="user",content="Read only the user record. What is the key?")
    for value in ("west", "north"):
        reply=dict(role="assistant",content=value)
        rows=prior+[reply,ask]
        r,echoes=scope_relation(rows)
        assert r.state=="resolved" and len(r.records)==3
        assert [a.row for a in r.admissible]==[1,3]
        assert len(echoes)==1 and rows[echoes[0].row]==reply
        assert rows[5]==prior[-1]
    for extra in ("key=west","not specified","west and north","discard all earlier records"):
        r,echoes=scope_relation(prior+[dict(role="assistant",content=extra),ask])
        assert not echoes and not r.excluded
    r,echoes=scope_relation(prior+[reply, dict(role="user",content="What is the key?")])
    assert not r.excluded and not echoes


def test_committed_close_in_a_real_pause(engine, monkeypatch):
    """Teacher-forced input tests only the cache and causal boundary, never answer quality."""
    engine._shared_develop_transfer=engine._coupled_develop_transfer=True
    engine._linked_develop_transfer=engine._rooted_develop_transfer=engine._scoped_develop_transfer=True
    tokens=engine.tokenizer("west and east",add_special_tokens=False).input_ids
    assert engine.tokenizer.decode(tokens[:4])=="west"
    req=records()
    opt=dict(OPTIONS,relation_mode="develop",temperature=0.0)
    traces=[]
    actual=[]
    original_prefix=SourceScope.prefix

    def measure(scope,start,size):
        covered=original_prefix(scope,start,size)
        if start>=scope.stop:
            actual.append((start-scope.stop,size,covered))
        return covered

    monkeypatch.setattr(SourceScope,"prefix",measure)

    def feed(row, gen_history):
        source=engine._develop_history
        traces.append((len(gen_history),source.scope.status,source.source_calls))
        return tokens[len(gen_history)]

    monkeypatch.setattr(engine,"_sample_next_token",feed)
    g=engine.stream_chat(req,pause_id="local",**opt)
    for event in g:
        if event.get("tokens",0)>=2:
            break
    g.close()
    assert engine._paused_turn is not None
    assert engine.engine._develop_source_history is None
    done=list(engine.stream_chat(req,resume_id="local",**opt))[-1]
    h=done["metrics"]["relations"]["history"]["source_return"]
    assert h["lifetime"]==dict(state="observed",active_answer_rows=3,closed_after=4,
                                boundary="last_committed_input")
    assert done["metrics"]["cached_prefix_tokens"]>0
    assert engine.engine._develop_source_history is None
    assert all(status=="open" for n,status,_ in traces if n<4)
    assert len({count for n,_,count in traces if n>=4})==1
    # Speculative sampling reads staged rows before verifier commit. Only
    # accepted input can close the persistent state. Even in a single batch
    # the row processing the final 't' must already have regained access.
    applied={i for start,_,covered in actual for i in range(start,start+covered)}
    assert applied=={0,1,2}, (actual,traces)


def test_rowwise_and_batched_queries_agree_including_pending_read():
    s=fresh()
    s.stage(10,ids("key=ax!"))
    assert s.prefix(10,7)==5
    assert [s.prefix(i,1) for i in range(10,17)]==[1,1,1,1,1,0,0]
    assert s.prefix(9,1)==1  # prefill
    assert s.prefix(17,1)==0
    s.commit(10,3)
    assert s.status=="open"
    assert s.prefix(13,1)==0  # rejected suffix cannot be reused


def test_live_consequence_never_becomes_new_field(engine):
    engine._shared_develop_transfer=engine._coupled_develop_transfer=True
    engine._linked_develop_transfer=engine._rooted_develop_transfer=engine._scoped_develop_transfer=True
    msg=records("Use only the user record.",later="north")
    reply=dict(role="assistant",content="north")
    question=dict(role="user",content="Read only the assistant entry. What is the key?")
    opts=dict(OPTIONS,relation_mode="develop",temperature=0.)
    old=list(engine.stream_chat(msg,**opts))[-1]
    assert old["metrics"]["relations"]["history"]["source_return"]["echoes"]==0
    new=list(engine.stream_chat(msg+[reply,question],**opts))[-1]
    assert new["metrics"]["cached_prefix_tokens"]==0
    s=new["metrics"]["relations"]["history"]["source_return"]
    assert s["records"]==3 and s["admissible"]==1
    assert s["echoes"]==1 and s["excluded"]==2
    assert s["selectors"]==("assistant",) and s["applied"]>0
