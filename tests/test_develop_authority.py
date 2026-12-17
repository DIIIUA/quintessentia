"""Cross-scale authority must reach the movement without rewriting the evidence."""
import itertools

import pytest
import torch

from src.develop_history import DevelopHistory, OrderedVotes, choose_rule, compare_moves


def observed(rows):
    votes = torch.tensor(rows, dtype=torch.float64)
    state = OrderedVotes.zeros(votes.shape[1:], "cpu")
    state.commit_(votes)
    return state


def probe(state, peers, bounded=True):
    a = torch.tensor([[[1., 0.]]])
    y = torch.tensor([[[.5, .375]]])
    weight = torch.empty(1, dtype=torch.float64)
    _, result, evidence, which = compare_moves(
        a, torch.ones_like(a), a*0, y, state, peers,
        transfer_out=weight, bounded_transfer=bounded)
    return result - y, evidence, which, weight.item()


def test_opposition_at_every_depth_limits_force_without_changing_choice():
    for depth in range(1, 31):
        p = torch.ones((1, depth))
        p[0, -1] = 0
        def run(before, after, enabled=True):
            state = observed([[-1.]*(depth-1)+[before], [-1.]*(depth-1)+[after]])
            return probe(state, p, enabled)
        full = run(0, 1)
        close = run(-1000, 1001)
        old = run(-1000, 1001, False)
        assert full[3] == 1 and close[3] == pytest.approx(1/2001)
        assert torch.equal(close[1], full[1]) and torch.equal(close[2], full[2])
        assert torch.equal(old[0], full[0]) and full[0].abs().sum() > 0
        torch.testing.assert_close(close[0], full[0]/2001, rtol=0, atol=4e-8)


def test_every_order_tie_and_abstention_has_a_measured_denominator():
    paths = list(itertools.product((-2, -1, 0, 1, 2), repeat=5))
    def expected(path):
        v = [s for s in path if s]
        if not v:
            return 0.
        ordered = [i*x for i,x in enumerate(v, 1)]
        if sum(v):
            return abs(sum(v))/sum(map(abs, v))
        if sum(ordered):
            return abs(sum(ordered))/sum(map(abs, ordered))
        return abs(v[-1])/sum(map(abs, v))
    t = torch.tensor(paths, dtype=torch.float64).T
    target = torch.tensor([expected(p) for p in paths], dtype=torch.float64)
    for cut in range(1, 5):
        h = OrderedVotes.zeros((len(paths),), "cpu")
        h.commit_(t[:cut])
        q = OrderedVotes.zeros((len(paths),), "cpu")
        q.commit_(t[cut:])
        h.append_(q)
        assert torch.equal(h.authority(), target)


def test_neither_amplify_a_repeated_source_nor_count_an_unused_opinion():
    # A chain of identical disputes cannot turn 1/3 into 1/3**depth.
    local = observed([[-2, -2, -2], [1, 1, 1]])
    peers = observed([[[2, 2, 2]], [[-1, -1, -1]]])
    def read(h, p, vote):
        return choose_rule(torch.tensor([vote]), h, p, return_force=True)[3].item()
    assert read(local, peers, 1.) == read(local, peers, -1.) == 1/3
    # An agreement on the first comparison leaves nothing to reopen.
    a = observed([[1, 100, -200], [0, -101, 201]])
    assert read(a, peers, 1.) == 1.
    # Empty local history: exterior contributes its own mass, not just its sign.
    assert read(OrderedVotes.zeros((3,), "cpu"), peers, -1.) == 1/3
    assert read(local, OrderedVotes.zeros((1,3), "cpu"), 0.) == 1/3


def test_only_verified_rows_change_summary_and_paused_denominators():
    h = DevelopHistory(1, 6, "cpu", park=True, strategy_start=2)
    def run(h, moves, keep):
        y = torch.tensor([moves])
        a = torch.tensor([1.,0.]).expand_as(y)
        h.begin(y)
        out = h.step(0, a, torch.ones_like(y), a*0, y)[1]
        h.commit(keep)
        return out
    run(h, [[1.,1.], [.5,0.]], 2)
    assert h.stats()["informed_rows"] == 0
    assert not any(t.any() for t in h.order.tensors())
    run(h, [[1.,1.], [.5,0.], [.5,.375], [1.,1.]], 2)
    assert h.stats()["informed_rows"] == 1 and not h.stats()["contested_rows"]
    packed = h.snapshot(4)
    assert packed.shape == (4, 1, 9)
    fresh = DevelopHistory(1, 6, "cpu", prefix=packed, strategy_start=2)
    for x, y in zip(h.order.tensors(), fresh.order.tensors()):
        assert torch.equal(x, y)
    assert torch.equal(run(h, [[.5,.375]], 1), run(fresh, [[.5,.375]], 1))
    assert fresh.stats()["mean_authority"] == pytest.approx(1/3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bounded", [True, False])
def test_full_cuda_depth_replays_the_selected_force(bounded):
    n = 30
    h = DevelopHistory(n, 1, "cuda", bounded_transfer=bounded)
    assert h.kernel is not None, h.kernel_error
    a = torch.tensor([[[1.,0.]]], device="cuda")
    y = torch.tensor([[[.5,.375]]], device="cuda", dtype=torch.bfloat16)
    x, b = torch.zeros_like(y), torch.ones_like(a)
    stream = torch.cuda.Stream()
    def step():
        h.begin(y)
        h.lower.fill_(1)
        h.lower[0,-1].zero_()
        return h.step(n-1,a,b,x,y)[1]
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = step()
    for k in (0., 2., 1000.):
        for field in h.order.tensors():
            field.zero_()
        values = torch.full((2,n,n), -1., device="cuda")
        values[:, -1, -1] = torch.tensor([-k, k+1], device="cuda")
        h.order.commit_(values)
        graph.replay()
        peers = torch.ones((1,n), device="cuda")
        peers[0,-1] = 0
        reference = compare_moves(a,b,x,y,h.order[-1],peers,bounded_transfer=bounded)
        assert torch.equal(result, reference[1])
        assert h.transfer[-1,0].item() == pytest.approx(1/(2*k+1))
        assert torch.equal(h.stage[-1,0,:n], reference[2][0].sign())
