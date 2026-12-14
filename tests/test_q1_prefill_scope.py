"""One shared budget, with disjoint tiles on concurrent streams."""
import pytest
import torch

from src import binary_halving_q1 as q1


def test_slice_lifetime_and_nesting(monkeypatch):
    monkeypatch.setattr(q1, "_Q1_PREFILL_SCRATCH_ELEMS", 4096)
    monkeypatch.setattr(q1, "_Q1_PREFILL_SCRATCH", {})
    device = torch.device("cpu")
    buf = q1._get_q1_prefill_scratch(device)
    buf.zero_()
    parts = []
    for i in range(3):
        with q1.q1_prefill_scope(3, i):
            tile = q1._get_q1_prefill_scratch(device)
            tile.fill_(i + 1)
            parts.append(tile)
            with pytest.raises(RuntimeError), q1.q1_prefill_scope(4, 2):
                raise RuntimeError()
            assert q1._PREFILL_SCOPE.get() == (3, i)
    assert q1._PREFILL_SCOPE.get() == (0, None)
    assert q1._get_q1_prefill_scratch(device) is buf
    assert all(torch.all(part == i+1) for i, part in enumerate(parts))
    assert sum(part.numel() for part in parts) <= buf.numel()
    assert len({t.untyped_storage().data_ptr() for t in parts}) == 1
    with pytest.raises(ValueError), q1.q1_prefill_scope(4, 3):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_short_tail_keeps_gemm_decode_unchanged(monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires BF16")
    monkeypatch.setattr(q1, "_Q1_PREFILL_SCRATCH", {})
    gen = torch.Generator().manual_seed(185)
    w = (torch.randn((512, 4096), generator=gen)/64).bfloat16().cuda()
    x = torch.randn((8, 4096), generator=gen).bfloat16().cuda()
    packed, meta = q1.carve_q1_cubes_incremental(w, 5, root_bits=8)
    layer = q1.BinaryHalvingQ1Linear(4096, 512, packed, meta, layer_idx=0, proj_name="q_proj")
    with torch.inference_mode():
        plain = layer(x[:1])
        with q1.q1_prefill_scope(1):
            assert torch.equal(layer(x[:1]), plain)  # no new 32 MiB allocation
        assert not q1._Q1_PREFILL_SCRATCH
        full = layer(x)
        assert not torch.equal(plain, full[:1])
        for n in (1, 2, 3, 7):
            with q1.q1_prefill_scope(n):
                assert torch.equal(layer(x[:n]), full[:n])
        assert torch.equal(layer(x[:1]), plain)
        layer.proj_name = "lm_head"
        with q1.q1_prefill_scope(1):
            assert torch.equal(layer(x[:1]), plain)
