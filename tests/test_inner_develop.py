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
    end=list(engine.stream_chat(MESSAGES,resume_id='trial',relation_mode='develop',**OPTIONS))[-1]
    assert end['metrics']['cached_prefix_tokens']==32
    assert [len(m._forward_hooks) for m in layers]==baseline
