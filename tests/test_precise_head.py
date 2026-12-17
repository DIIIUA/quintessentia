"""Selection can lose information even if the preceding centres preserved it."""
from contextvars import copy_context
from types import SimpleNamespace

import pytest
import torch

from src import binary_halving_q1 as q
from test_pause_resume import engine, OPTIONS
from test_witness_read import setup_runtime, EVENT, Q


def head():
    layer = q.BinaryHalvingQ1Linear.__new__(q.BinaryHalvingQ1Linear)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.proj_name = -1, "lm_head"
    layer.micro_agent_tol = layer.mirror_diff_tol = layer.bias = None
    layer.packed_pkt = layer.row_scale = layer.col_scale = torch.ones(1)
    layer.in_features, layer.out_features, layer._stored_planes = 64, 2, 7
    return layer


def test_return_is_single_call_local_and_ends_even_on_error(monkeypatch):
    from src import quintessentia_q1_cube_nvrtc as k
    calls = []
    def emit(flat, packed, rs, cs, out, **kwargs):
        calls.append(out.dtype)
        out.copy_(torch.tensor([19.125, 19.15625]))
    monkeypatch.setattr(k, "launch_ideal_q1_pkt_gemv", emit)
    a, b = head(), head()
    stats = SimpleNamespace(precise_outputs=0)
    def step(layer=a, n=1):
        return layer._forward_cuda_fast(torch.zeros(n, 64), 5)
    run = q.precise_head_forward(step, a, stats)
    assert step().argmax().item() == 0
    assert run().argmax().item() == 1
    assert run(b).dtype == run(n=2).dtype == torch.bfloat16
    assert calls == [torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16]
    assert stats.precise_outputs == 1
    contexts = []
    def cancel():
        contexts.append(copy_context())
        raise RuntimeError("cancel")
    with pytest.raises(RuntimeError, match="cancel"):
        q.precise_head_forward(cancel, a, stats)()
    assert q._PRECISE_HEAD.get() is None
    assert contexts[0].run(step).dtype == torch.bfloat16
    assert step().argmax().item() == 0 and stats.precise_outputs == 1


@pytest.mark.parametrize("field,value", [
    ("proj_name", "q_proj"), ("layer_idx", 0), ("mirror_diff_tol", 0.),
    ("micro_agent_tol", 0.01), ("packed_pkt", None)])
def test_no_scope_for_other_operators(field, value):
    a = head()
    setattr(a, field, value)
    assert q.precise_head_forward(head, a, None) is head
    assert q.precise_head_forward(head, torch.nn.Identity(), None) is head


def test_scope_requires_eligible_request_and_reports_actual_calls(engine, monkeypatch):
    setup_runtime(engine)
    engine._retain_develop_transfer = engine._precise_develop_transfer = True
    eligible = []
    def check(forward, candidate, h):
        eligible.append(candidate)
        return forward
    monkeypatch.setattr(q, "precise_head_forward", check)
    def run(mode, session=False):
        opts = dict(OPTIONS, relation_mode=mode, use_session_cache=session, temperature=0.)
        return list(engine.stream_chat([dict(role="user", content=EVENT+Q)], **opts))[-1]
    standard = run("original")
    assert not eligible
    history = run("develop")["metrics"]["relations"]["history"]
    assert eligible == [engine.engine.model.lm_head]
    assert "precise_outputs" not in history and history["operator"] == "retained_centre_v17"
    eligible.clear()
    assert run("original")["answer_text"] == standard["answer_text"]
    run("develop", True)
    assert not eligible


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_one_row_preserves_unrounded_projection():
    from src.quintessentia_q1_cube_nvrtc import pack_q1_unified_packet
    from test_packet_projection_contract import _example, _reference
    data = _example(4096)
    a = head()
    x, lo, sc, z, a.row_scale, a.col_scale = [t.cuda() for t in data]
    a.in_features, a.out_features = x.size(1), len(a.row_scale)
    a.packed_pkt = pack_q1_unified_packet(lo, sc, z)
    stats = SimpleNamespace(precise_outputs=0)
    call = a._forward_cuda_fast
    baseline = call(x[:1], 5)
    actual = q.precise_head_forward(call, a, stats)(x[:1], 5)
    assert actual.dtype == torch.float32 and baseline.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().double(), _reference(data, 5)[1][:1], atol=2e-5, rtol=5e-6)
    assert torch.equal(actual.bfloat16(), baseline) and not torch.equal(actual, baseline.float())
    assert stats.precise_outputs == 1 and torch.equal(call(x[:1], 5), baseline)
