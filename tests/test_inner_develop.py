"""Exercise the live engine, including a mid-prefill pause and the cache boundary."""
import pytest
import torch
from pathlib import Path
import hashlib
from test_pause_resume import engine, MESSAGES, OPTIONS
from src.relational_state import TurnRelations
from quintessentia_cli.unified_runtime import GenerationCancelled


def test_inner_operator_does_not_edit_sampling_or_share_a_prefix_with_original(engine,monkeypatch):
    def reject(*args,**kwargs):
        pytest.fail("legacy distribution vote in internal execution")
    monkeypatch.setattr(TurnRelations,"greedy",reject)
    monkeypatch.setattr(TurnRelations,"distribution",reject)
    model=engine.engine.model
    def hooks():
        return [len(m._forward_hooks) for m in model.model.layers]
    initial=hooks()
    def source():
        return {p.name:hashlib.sha256(p.read_bytes()).digest()
                for p in Path(engine.model_dir).glob('*.safetensors')}
    saved=source()
    assert saved
    before={n:p.detach().clone() for n,p in model.named_parameters() if not p.is_meta}
    assert before
    values=[]
    def witness(mod,args):
        values.append(args[0].detach().clone())
    h=model.model.norm.register_forward_pre_hook(witness)
    try:
        def run(mode,messages):
            values.clear()
            end=list(engine.stream_chat(messages,relation_mode=mode,**OPTIONS))[-1]
            assert hooks()==initial
            return end,values[0].clone()
        a,x=run('original',MESSAGES)
        longer=MESSAGES+[dict(role='assistant',content=a["answer_text"]),dict(role='user',content='next')]
        b,y=run('develop',MESSAGES)
        assert b['metrics']['cached_prefix_tokens']==0
        assert b['metrics']['relations']['path']=='residual_stream_v1'
        assert b['metrics']['relations']['sampler_override'] is False
        assert not torch.equal(x,y)
        c,z=run('original',MESSAGES)
        assert c['metrics']['cached_prefix_tokens']==0
        assert torch.equal(x,z)
        assert a["answer_text"]==c["answer_text"]
        switched,_=run('develop',longer)
        assert switched['metrics']['cached_prefix_tokens']==0
        after=dict(model.named_parameters())
        assert all(not after[n].is_meta and torch.equal(p,after[n]) for n,p in before.items())
        assert saved==source()
    finally:
        h.remove()


def test_develop_pause_requires_same_operator_and_cleans_hooks(engine):
    layers=engine.engine.model.model.layers
    baseline=[len(m._forward_hooks) for m in layers]
    def stop():
        return getattr(getattr(engine,"_pause_point",None),"cursor",0)>=32
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES,pause_id='trial',cancel_check=stop,relation_mode='develop',**OPTIONS))
    assert [len(m._forward_hooks) for m in layers]==baseline
    with pytest.raises(ValueError,match="relation_mode"):
        list(engine.stream_chat(MESSAGES,resume_id='trial',relation_mode='original',**OPTIONS))
    assert engine._paused_turn is not None
    cache=engine._paused_turn.cache
    # The reset at the first user token can split a 32-token prefill.
    # Validate the actual first chunk that reaches the cancellation point.
    start=cache.develop_user_span.start
    expected=32 if start==0 or start>=32 else start+32
    assert len(cache.fed)==expected
    end=list(engine.stream_chat(MESSAGES,resume_id='trial',relation_mode='develop',**OPTIONS))[-1]
    assert end['metrics']['cached_prefix_tokens']==expected
    assert [len(m._forward_hooks) for m in layers]==baseline


@pytest.mark.parametrize("setting,expected", [
    (None, "selective_contact_v33"), ("rooted", "root_return_v5"),
    ("weighted", "weighted_transfer_v3"), ("bounded", "bounded_transfer_v4")])
def test_develop_transfer_bound_for_engine_lifetime(tmp_path, monkeypatch, setting, expected):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    name = "QUINTESSENTIA_DEVELOP_TRANSFER"
    monkeypatch.setenv("QUINTESSENTIA_HUD_TELEMETRY", str(tmp_path / "hud.json"))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmp_path / "kv"))
    monkeypatch.setenv("QUINTESSENTIA_TOKEN_LEDGER_DIR", str(tmp_path / "sessions"))
    tiny_checkpoint(tmp_path)
    if setting:
        monkeypatch.setenv(name, setting)
    else:
        monkeypatch.delenv(name, raising=False)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16",
            speculation="off", prefill_chunk_tokens=32, max_context_tokens=1024,
            verbose=False, enable_token_ledger=False) as eng:
        assert eng.relation_mode == "original"
        monkeypatch.setenv(name, "weighted" if setting == "bounded" else "bounded")
        end = list(eng.stream_chat(MESSAGES, relation_mode="develop", **OPTIONS))[-1]
        history = end["metrics"]["relations"]["history"]
        assert history["operator"] == expected
        if setting is None:
            assert end["metrics"]["relations"]["reads"] == 0
            assert end["metrics"]["relations"]["mode"] == "develop"
            return
        assert 0 <= history["contested_rows"] <= history["informed_rows"]
        assert 0 < history["mean_authority"] <= 1
