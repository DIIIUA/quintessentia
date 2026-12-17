"""Compare the CUDA implementation directly to the v6 and v7 tensor equations."""
import pytest
import torch

from src.shared_centre import Fit, SharedCentres

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("rows", [1, 5])
def test_coupled_distinguishes_turn_absence_and_both_on_device(monkeypatch, rows):
    """Hand-derived values, independent of the tensor implementation."""
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    centre = SharedCentres(1, rows, "cuda", coupled=True)
    past = Fit.zeros((1,), "cuda")
    past.total.fill_(0.75)
    past.energy.fill_(1.)
    root = torch.ones_like(past.total)
    # In row 0 the prior allows .75. The same open block restricts
    # the optimum to .25. Rows 1..4 have no transverse correction.
    def vec(items):
        t = torch.zeros((1, rows, 4096), device="cuda")
        t[0, :, :2] = t.new_tensor(items[:rows])
        return t
    a = vec([(1,1),(1,0),(1,0),(1,0),(1,0)])
    b = vec([(1,0),(0,1),(0,0),(-1,0),(1,0)])
    y = vec([(.5,.25),(1,1),(1,0),(1,0),(1,0)]).bfloat16()
    stage = torch.zeros((rows,4), device="cuda", dtype=torch.int8)
    trace = stage[:, :1].clone()
    force = root.new_zeros(rows)
    centre.step(0,a,b,torch.zeros_like(y),y,past,root,trace,stage,force)
    torch.cuda.synchronize()
    assert centre.cuda_dispatches == 1
    assert centre.scores[0,:,0,2].tolist() == [3,1,0,3,4][:rows]
    assert force.tolist() == [.25,0.,0.,0.,0.][:rows]
    assert stage[:,3].tolist() == [1,0,0,0,0][:rows]


@pytest.mark.parametrize("rows", [1, 2, 3, 7, 8, 16, 31, 128])
@pytest.mark.parametrize("coupled", [False, True])
def test_shared_cuda_exact(monkeypatch, rows, coupled):
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    cuda = SharedCentres(7, rows, "cuda", coupled=coupled)
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "0")
    ref = SharedCentres(7, rows, "cuda", coupled=coupled)
    rng = torch.Generator(device="cuda").manual_seed(714)
    def rand():
        return torch.randn(1, rows, 4096, generator=rng, device="cuda")
    history = Fit.zeros((7, cuda.width), "cuda")
    history.total.fill_(0.4)
    history.energy.fill_(1.)
    history.previous.fill_(3)
    history.conditional[..., 2, 0] = 1.
    history.conditional[..., 2, 1] = 2.
    history.previous[0].zero_()
    root = torch.ones_like(history.total)
    root[2].zero_()
    root[4].neg_()
    stage = torch.full((rows, 17), 9, dtype=torch.int8, device="cuda")
    trace = stage.new_zeros((rows, cuda.width))
    transfer = root.new_zeros(rows)
    a = rand()
    b = a * .7 + rand() * .6
    for i in range(7):
        x = rand().bfloat16()
        y = (x + .5*b + .3*a + .1*rand()).bfloat16()
        if rows > 1 and not i:
            b[:, 0].zero_()
            b[:, 1].copy_(a[:, 1])
        outputs = []
        for op in (ref, cuda):
            stride_test = stage.clone()
            tr, tf = trace.clone(), transfer.clone()
            delta, out = op.step(i, a, b, x, y, history.select(i), root[i], tr,
                                 stride_test[:, 7:], tf)
            outputs.append((op.scores[i], out, stride_test, tr, tf))
        for first, second in zip(*outputs):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        a, b = b, delta
    assert cuda.cuda_dispatches == 7 and not ref.cuda_dispatches
    assert cuda.scores[..., 2].count_nonzero() > 0
    assert (cuda.scores[..., 2] == 4).any()
    assert (outputs[1][2][:, 10:] == 1).any() or rows <= 2


@pytest.mark.parametrize("coupled", [False, True])
def test_shared_graph_replay(monkeypatch, coupled):
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    op = SharedCentres(1, 1, "cuda", coupled=coupled)
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "0")
    ref = SharedCentres(1, 1, "cuda", coupled=coupled)
    history = Fit.zeros((1,), "cuda")
    history.energy.fill_(1.)
    a = torch.randn((1, 1, 4096), device="cuda")
    b = a + torch.randn_like(a)
    y = (.5*a + .5*b).bfloat16()
    x = torch.zeros_like(y)
    stage = torch.zeros((1, 4), dtype=torch.int8, device="cuda")
    transfer = torch.zeros_like(history.total)
    def call(impl):
        return impl.step(0, a, b, x, y, history, None, None, stage, transfer)[1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(op)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call(op)
    changes = []
    for w in (0., .5, -.5, 0.):
        history.total.fill_(w)
        graph.replay()
        actual = stage.clone()
        expected = call(ref)
        assert torch.equal(result, expected) and torch.equal(actual, stage)
        changes.append(not torch.equal(result, y))
    assert changes[1] and not changes[0] and not changes[-1]


@pytest.mark.parametrize("coupled", [False, True])
def test_shared_partial_commit_matches_reference(monkeypatch, coupled):
    from src.develop_history import DevelopHistory

    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    fast = DevelopHistory(6, 12, "cuda", rooted=True, shared=True, coupled=coupled)
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "0")
    ref = DevelopHistory(6, 12, "cuda", rooted=True, shared=True, coupled=coupled)
    generator = torch.Generator(device="cuda").manual_seed(91)
    for n, accept in ((12, 9), (2, 1), (1, 1)):
        moves = torch.randn((8, 1, n, 4096), generator=generator, device="cuda")
        moves[1:] += moves[:1]
        results = []
        for h in (ref, fast):
            h.begin(moves[0])
            for k in range(6):
                y = moves[k+2].bfloat16()
                delta, z = h.step(k, moves[k], moves[k+1], torch.zeros_like(y), y)
                results.append(z)
            h.commit(accept)
        for actual, expected in zip(results[6:], results[:6]):
            assert torch.equal(actual, expected)
        for a, b in zip(fast.order.tensors(), ref.order.tensors()):
            assert torch.equal(a, b)
        assert torch.equal(fast.trace, ref.trace)
    assert fast.shared.cuda_dispatches == 18 and fast.cursor == 11


def test_shared_unavailable_compiler(monkeypatch):
    from src import shared_centre_nvrtc

    def missing(*args):
        raise OSError("missing compiler")
    monkeypatch.setattr(shared_centre_nvrtc, "_load_module", missing)
    monkeypatch.delenv("QUINTESSENTIA_SHARED_CUDA", raising=False)
    op = SharedCentres(3, 1, "cuda")
    assert op.cuda is None and op.cuda_error == "missing compiler"
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    with pytest.raises(OSError, match="missing compiler"):
        SharedCentres(3, 1, "cuda")
