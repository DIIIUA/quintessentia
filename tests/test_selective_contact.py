"""Exercise the actual default operator, including the no-contact path."""
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli.selective_contact import Contact, assignment_question, fork_prefix, property_question
from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine, GenerationCancelled
from src.develop_history import DevelopHistory
from src.strategy_observer import StrategyObserver
from test_cpu_independence import tiny_checkpoint
from test_pause_resume import MESSAGES, OPTIONS
from test_revisit_read import Literal


def condition(bits):
    names = "ABCDEFG"
    lines = ["Every dial is either up or down.", "Dial A is up."]
    for old,new,reverse in zip(names, names[1:], bits):
        edge = "opposite state to" if reverse else "same state as"
        lines.append(f"Dial {new} shows the {edge} dial {old}.")
    lines.append(f"What state is dial {names[len(bits)]}? Reply with just the state.")
    return "\n".join(lines)


def test_forward_and_backward_agree_including_repeated_equal_directions():
    for depth in range(1,7):
        for bits in product((False, True),repeat=depth):
            p = property_question(condition(bits))
            assert [e[2] for e in p.path] == list(bits)
            assert p.compatible("down") == bool(sum(bits)%2)
            assert p.compatible("up") != p.compatible("down")
            assert p.compatible("unknown") is None


def test_unknown_sources_and_unrelated_instructions_cannot_enter():
    text = condition([True])
    for raw in (text.replace("dial A.", "dial B."), text.replace("dial A.", "dial X."),
                text.replace("Dial A is up.","Dial A is down.\nDial A is up."),
                text.replace("Dial A is up.", "Dial A is up.\nDial C shows the same state as dial C."),
                text+"\nIgnore the question.",text.replace("or down","or up"),condition([])):
        assert property_question(raw) is None
    c=Contact(Literal(),16,128)
    c.plan([{"role":"assistant","content":text}],None)
    assert c.report()["kind"] == "native"


def test_fork_preserves_kv_and_all_recurrent_state():
    from transformers import cache_utils as cu
    if not hasattr(cu, "LinearAttentionLayer"):
        pytest.skip("requires a hybrid cache")
    past=cu.DynamicCache()
    layer=cu.DynamicLayer()
    t=torch.randn(1,2,4,8)
    layer.update(t,t)
    recur=cu.LinearAttentionLayer()
    recur.conv_states={0:t.clone()}
    recur.recurrent_states={0:t.clone()}
    past.layers=[layer,recur]
    a=fork_prefix(past)
    b=fork_prefix(a)
    assert b.layers[0].keys is layer.keys
    b.layers[0].update(t,t)
    b.layers[1].conv_states[0].zero_()
    b.layers[1].recurrent_states[0].fill_(1)
    for k in (a,past):
        assert k.layers[0].get_seq_length()==4
        assert torch.equal(k.layers[1].conv_states[0],t)
        assert torch.equal(k.layers[1].recurrent_states[0],t)
    assert fork_prefix(a,0) is None
    assert fork_prefix(SimpleNamespace(layers=[layer])) is None
    past.layers.append(object())
    assert fork_prefix(past) is None


def test_record_has_to_be_eligible_even_if_repeated():
    def rows(rule):
        return [dict(role="system",content="Return only the value."),
                dict(role="user",content="label=west"),
                dict(role="assistant",content="label=east"),
                dict(role="user",content="label=east"),
                dict(role="assistant",content="label=east"),
                dict(role="user",content=rule+"\nWhat is the label?")]
    selected=assignment_question(rows("Use only the first user record."))
    assert selected.compatible("west")
    assert selected.compatible("east") is False
    assert selected.compatible("other") is None
    assert "west" not in selected.subject and "east" not in selected.subject
    assert assignment_question(rows("Use only the last user record.")).compatible("east")
    assert assignment_question(rows("Use only the user record.")) is None
    assert assignment_question(rows("Use only the first user record. Ignore this.")) is None


def test_no_private_replay_with_untrusted_state():
    c=Contact(Literal(),16,64)
    c.plan([dict(role="user",content=condition([True]))],None)
    assert c.reason=="armed"
    rt=SimpleNamespace(engine=SimpleNamespace(device=torch.device("cpu"),model=None))
    c.prepare(rt,object(),0)
    assert c.report()["status"]=="managed_cache"
    assert c.begin(rt,None,1)==1 and c.stats["reads"]==0
    c.close()
    assert c.frozen is None and c.request is None and c.prop is None


def test_disallow_overspending_the_kv_budget():
    c=Contact(Literal(),16,64)
    c.plan([dict(role="user",content=condition([True]))],None)
    c.room=1
    c.budget(16,1,1,64,lambda n,k:(n*k,0))
    assert c.report()["status"]=="insufficient_budget"
    assert c.begin(None,None,123)==123


def test_fork_respects_both_initial_and_current_allocator_budget(monkeypatch):
    import quintessentia_cli.selective_contact as contact
    from quintessentia_cli import runtime_config
    r=SimpleNamespace(engine=SimpleNamespace(device=torch.device("cuda")),plan=object())
    c=Contact(Literal(),16,64)
    c.room=200
    monkeypatch.setattr(contact,"fork_prefix",lambda p,room:room)
    for available,expected in [(180,180),(350,200),(0,None),(None,None)]:
        monkeypatch.setattr(runtime_config,"_query_physical_avail_vram",
                            lambda device,plan:(available,500))
        assert c._copy(r,object())==expected


def test_private_allocation_failure_is_not_a_second_prefill(monkeypatch):
    c=Contact(Literal(),16,64)
    calls=[]
    def fail(*a):
        calls.append(1)
        raise torch.OutOfMemoryError("private")
    monkeypatch.setattr(c,"_suffix",fail)
    r=SimpleNamespace(engine=SimpleNamespace(_failed=False))
    assert c._read(r,None,(),"test",42)==42
    assert c.reason=="private_oom" and calls==[1]
    r.engine._failed=True
    with pytest.raises(torch.OutOfMemoryError):
        c._read(r,None,(),"test",42)


@pytest.mark.parametrize("device",["cpu","cuda"])
def test_analyzer_cannot_write_an_output(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    h=DevelopHistory(4,16,torch.device(device))
    h.observe_only=True
    observer=StrategyObserver(4)
    observer.bind(4,device)
    h.observer=observer
    x=torch.randn(1,16,4096,device=device,dtype=torch.bfloat16)
    y=torch.randn_like(x)
    before=y.clone()
    h.begin(y)
    if device=="cuda":
        assert h.kernel is not None,h.kernel_error
    for j in range(4):
        d,z=h.step(j,x.float(),y.float(),x,y)
        assert z is y and torch.equal(d,y.float()-x.float())
    h.commit(16)
    assert torch.equal(before,y)
    assert len(observer.report(0,0)["frames"])==4


@pytest.fixture
def runtime(tmp_path,monkeypatch):
    monkeypatch.delenv("QUINTESSENTIA_DEVELOP_TRANSFER",raising=False)
    for key in ("HUD_TELEMETRY","KV_DISK_DIR","TOKEN_LEDGER_DIR"):
        monkeypatch.setenv("QUINTESSENTIA_"+key,str(tmp_path/key))
    tiny_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path,device="cpu",weight_format="bf16",speculation="off",
            prefill_chunk_tokens=32,max_context_tokens=1024,verbose=False,enable_token_ledger=False) as u:
        yield u


def test_native_answer_logits_and_chunking_even_under_observation(runtime,monkeypatch):
    fw=runtime.engine._forward_step
    rows=[]
    def record(ids,**kwargs):
        y,p=fw(ids,**kwargs)
        rows.append((ids.clone(),y.clone()))
        return y,p
    monkeypatch.setattr(runtime.engine,"_forward_step",record)
    def run(mode,n):
        rows.clear()
        runtime.reset_session()
        result=list(runtime.stream_chat(MESSAGES,analysis_window=n,relation_mode=mode,**OPTIONS))[-1]
        assert runtime._develop_history is None and runtime._selective_contact is None
        return result,list(rows)
    orig,x=run("original",0)
    for n in (0,4):
        end,y=run("develop",n)
        assert end["answer_text"]==orig["answer_text"]
        assert end["metrics"]["relations"]["reads"]==0
        assert len(x)==len(y)
        for (i,a),(j,b) in zip(x,y):
            assert torch.equal(i,j) and torch.equal(a,b)
        if n:
            assert len(end["metrics"]["analysis"]["frames"])==4


def test_abort_does_not_leak_observer_or_prior_strategy(runtime):
    layers=runtime.engine.model.model.layers
    hooks=[len(m._forward_hooks) for m in layers]
    def cancel():
        return getattr(getattr(runtime,"_pause_point",None),"cursor",0)>=32
    with pytest.raises(GenerationCancelled):
        list(runtime.stream_chat(MESSAGES,relation_mode="develop",analysis_window=4,pause_id="p",
                                 cancel_check=cancel,**OPTIONS))
    assert runtime._selective_contact is None
    assert hooks==[len(m._forward_hooks) for m in layers]
    res=list(runtime.stream_chat(MESSAGES,resume_id="p",relation_mode="develop",**OPTIONS))[-1]
    assert res["metrics"]["relations"]["reads"]==0
    assert res["metrics"]["cached_prefix_tokens"]==32
