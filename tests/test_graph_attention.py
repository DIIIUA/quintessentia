"""Static, masked GQA stays local to an opt-in graph. Replays must use fresh masks."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from src import graph_attention as ga


def inputs(m=2, n=31, device="cpu"):
    def tensor(heads, count):
        return torch.randn(1, count, heads, 256, device=device, dtype=torch.bfloat16).transpose(1, 2)
    return tensor(16, m), tensor(4, n), tensor(4, n), torch.zeros(1, 1, m, n, device=device)


def test_supported_attention_contract():
    options = dict(grouped=True, dropout=0.0, causal=False, scale=None)
    q, k, v, mask = inputs()
    assert ga._supported(q, k, v, mask, **options)
    for bad in (dict(grouped=False), dict(causal=True), dict(scale=1.0), dict(dropout=.1)):
        assert not ga._supported(q, k, v, mask, **(options | bad))
    for bad in (None, mask.bool(), mask[..., :1], mask.expand(1, 16, 2, 31)):
        assert not ga._supported(q, k, v, bad, **options)
    assert not ga._supported(*inputs(m=5), **options)
    assert not ga._supported(q.requires_grad_(), k, v, mask, **options)
    assert ga._load(torch.device("cpu")) == (None, "unsupported_device")


def test_default_has_no_interception(monkeypatch):
    monkeypatch.setattr(ga, "_load", lambda dev: pytest.fail("unexpected Triton import"))

    @ga.graph_attention_body
    def run(obj):
        return torch.tensor(2) * 3

    assert run(SimpleNamespace()).item() == 6
    assert run(SimpleNamespace(_requested_attention="sdpa")).item() == 6


def test_thread_local_and_status(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    policy = ga._GraphAttention(lambda q, k, v, mask: q)
    monkeypatch.setattr(ga, "_load", lambda dev: (policy, None))
    q, k, v, mask = inputs()
    obj = SimpleNamespace(dev=q.device, _requested_attention="tiled", _attention_counts=[])
    sdpa = F.scaled_dot_product_attention

    @ga.graph_attention_body
    def run(obj):
        assert sdpa(q, k, v, mask, 0.0, False, enable_gqa=True) is q
        return sdpa(q, k, v, mask.bool(), enable_gqa=True)

    assert torch.equal(run(obj), sdpa(q, k, v, mask.bool(), enable_gqa=True))
    assert sdpa is F.scaled_dot_product_attention
    assert sdpa(q, k, v, mask, enable_gqa=True) is not q
    status = ga.attention_status(obj)
    assert status["used"] == "mixed"
    assert status["tiled_nodes"] == status["sdpa_nodes"] == 1


@pytest.mark.parametrize("capture,exc", [(False, ValueError), (True, ValueError),
                                         (False, torch.cuda.OutOfMemoryError)])
def test_warmup_fallback_and_capture_failure(monkeypatch, capture, exc):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    def fail(*args):
        raise exc("test")
    mode = ga._GraphAttention(fail)
    args = inputs()
    def invoke():
        return F.scaled_dot_product_attention(*args, enable_gqa=True)
    if capture or exc is torch.cuda.OutOfMemoryError:
        with pytest.raises(exc), mode:
            invoke()
    else:
        ordinary = invoke()
        with mode:
            result = invoke()
        assert torch.equal(ordinary, result)
        assert mode.fn is None and mode.reason == "ValueError"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_live_mask_tail_and_fully_masked_row():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8 or torch.version.hip:
        pytest.skip("requires NVIDIA SM80+")
    from src.tiled_gqa import online
    q, k, v, mask = inputs(m=3, n=513, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        online(q, k, v, mask)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = online(q, k, v, mask)
    for last in (1, 256, 512, 513):
        mask.zero_()
        mask[..., 0, :] = -torch.inf
        mask[..., 1:, last:] = -torch.inf
        graph.replay()
        ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), mask.double(), enable_gqa=True)
        assert not out[:, :, 0].count_nonzero()
        torch.testing.assert_close(out.float(), ref.float(), rtol=.005, atol=2e-5)
