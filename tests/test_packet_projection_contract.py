"""Independent DP4A arithmetic check. Weight precision and activation rounding are separate."""
import pytest
import torch


def _example(width):
    gen = torch.Generator().manual_seed(384)
    def ints(lo, hi, *dims):
        return torch.randint(lo, hi, dims, generator=gen)
    # x and r have disjoint support. Exact projection of x+r onto x has alpha=1.
    # Each Hadamard block has odd peak (r has twice an odd peak), avoiding ties.
    x = torch.zeros(width, dtype=torch.bfloat16)
    r = x.clone()
    x[::2] = 2*ints(-3, 4, width//2)
    r[1::2] = 4*ints(-2, 3, width//2)
    x[::64] = 1
    r[1::64] = 2
    rows, groups = 41, width//64
    lo = ints(0, 256, 7, rows, width//8).byte()
    scales = (ints(1, 6, rows, groups)/256).bfloat16()
    zeros = (ints(-4, 5, rows, groups)/256).bfloat16()
    rs = (ints(1, 9, rows)/4).bfloat16()
    cs = (ints(0, 2, width)*2-1).bfloat16()
    return torch.stack((x, r, x+r, -x, x-r, -r, x*0)), lo, scales, zeros, rs, cs


def _reference(data, depth):
    x, lo, scales, zeros, rs, cs = data
    h = torch.ones((1, 1), dtype=torch.float64)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]], dtype=h.dtype))
    transformed = ((x.double()*cs.double()).view(len(x), -1, 64) @ h) / 8
    peak = transformed.abs().amax(-1, keepdim=True)
    step = peak/127
    approx = (transformed / torch.where(peak>0, step, 1.)).round()*step
    # Decode raw binary digits in CPU double, independently of the packet layout.
    planes = ((lo[:depth].long().unsqueeze(-1) >> torch.arange(8)) & 1).flatten(-2)
    value = sum(d.double()*2**(1-i) for i, d in enumerate(planes))
    base = zeros.double()-scales.double()*sum(2**-i for i in range(depth))
    pos = value.view(len(rs), -1, 64)*scales.double().unsqueeze(-1)
    # The constant part is always evaluated with the original group sum.
    common = transformed.sum(-1) @ base.T
    def result(y):
        return (common + y.flatten(1) @ pos.flatten(1).T)*rs.double()
    return result(transformed), result(approx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [192, 4096])
def test_packet_cuda_against_independent_quantized_projection(width):
    from src.quintessentia_q1_cube_nvrtc import pack_q1_unified_packet, launch_ideal_q1_pkt_gemv
    data = _example(width)
    x, lo, scales, zeros, rs, cs = [t.cuda() for t in data]
    packet = pack_q1_unified_packet(lo, scales, zeros)
    for depth in (1, 3, 4, 5, 6, 7):
        linear, expected = _reference(data, depth)
        torch.testing.assert_close(linear[0]+linear[1], linear[2], atol=1e-12, rtol=1e-12)
        for m in (1, 2, 3, 4, 7):
            out = torch.empty((m, len(rs)), dtype=torch.float32, device=x.device)
            launch_ideal_q1_pkt_gemv(x[:m], packet, rs, cs, out, stored_planes=7, plane_count=depth)
            torch.testing.assert_close(out.cpu().double(), expected[:m], atol=2e-5, rtol=5e-6)
        assert torch.equal(out[-1], torch.zeros_like(out[-1]))
        # Fixed packet + constant depth still do not make a linear operator.
        assert not torch.allclose(expected[0]+expected[1], expected[2], atol=1e-5, rtol=1e-5)


def test_streamed_layer_bound_includes_packet_padding_and_buffers():
    from src.binary_halving_q1 import _streamed_layer_bound
    layer = torch.nn.Module()
    layer.register_buffer("freq", torch.zeros(5, dtype=torch.float64))
    layer.register_parameter("norm", torch.nn.Parameter(torch.zeros(7)))
    spec = dict(linear_map={"q": (192, 41, True, 5)}, other_buffers=[("freq", torch.float64)],
                other_params=[("norm", torch.float32)])
    # 3 groups: 12 B of shared scale+zero padded to 16 per row.
    chunks = [41*(5*24+16), 192*2, 41*2, 41*2, 5*8, 7*4]
    assert _streamed_layer_bound(layer, spec, 64, True) == sum((n+15)//16*16 for n in chunks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m,tolerance", [(3, 0.), (3, .015), (8, 0.)])
def test_k6_first_row_does_not_inherit_an_incompatible_batch(m, tolerance):
    from src.binary_halving_q1 import BinaryHalvingQ1Linear, carve_q1_cubes_incremental
    gen = torch.Generator().manual_seed(290)
    w = torch.randn((256, 512), generator=gen).bfloat16().cuda()
    x = torch.randn((m, 512), generator=gen).bfloat16().cuda()
    packed, meta = carve_q1_cubes_incremental(w, 5, root_bits=8)
    layer = BinaryHalvingQ1Linear(512, 256, packed, meta)
    assert layer.packed_pkt is not None
    layer.mirror_diff_tol = tolerance
    with torch.inference_mode():
        # The exact same input after a batch must match a fresh K6 call.
        ref = layer(x[-1:]).clone()
        layer(x)
        actual = layer(x[-1:])
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
        assert layer._mirror_x_last is not None
