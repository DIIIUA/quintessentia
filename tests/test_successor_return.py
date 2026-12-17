"""Agreement of admissible moves across measured exits of the same contact."""
from types import SimpleNamespace
from itertools import product

import pytest
import torch

from src.develop_history import DevelopHistory
from src.shared_centre import collect_successors_, successor_return
from test_transition_return import read
from test_conditional_read import configure
from test_pause_resume import OPTIONS, engine


def history(size, device="cpu"):
    span = SimpleNamespace(start=0, end=size, inherited=())
    h = DevelopHistory(2, size, device, shared=True, coupled=True, rooted=True, linked=True,
                       scoped=True, user_span=span, strategy_start=0)
    h.enable_transitions(successors=True)
    return h


def sequence(c1, c2, end=1):
    return [(0, 1, 4), (c1, 1, 2), (0, 1, 4), (c2, 1, end)]


def test_same_predecessor_frequency_and_strength_different_exits():
    a, b, c = (history(4) for _ in range(3))
    read(a, sequence(.25, .25))
    read(b, sequence(.75, -.25))
    read(c, sequence(.4375, .0625))
    for h in (b, c):
        assert torch.equal(a.root_order.conditional, h.root_order.conditional)
        assert torch.equal(a.root_order.transitions, h.root_order.transitions)
        assert torch.equal(a.reference, h.reference)
    # Outcome 1 means both failed. It must still bind.
    assert [h.transition_reference[0, 0, 4].item() for h in (a, b, c)] == [.25, 0., .125]
    assert b.stats()["successors"]["opposed"] == 1
    # Only the affected row. A single pooled reset continues to behave like v13.
    assert torch.equal(a.transition_reference[..., :4], b.transition_reference[..., :4])


def test_retract_only_dependency_and_do_not_count_rejected_tail():
    x = history(3)
    read(x, sequence(.75, -.25)[:3])
    assert x.transition_reference[0, 0, 4] == .75
    before = x.successor_moments.clone()
    x.shared.scores[0, :2, 0] = x.state.new_tensor([[1, 1, 2], [-1, 1, 3]])
    x.commit(1)
    assert torch.equal(x.successor_moments, before)
    assert x.order.previous[0, 0] == 2
    # A missing contact breaks the pair. It does not count as both failing.
    y = history(5)
    read(y, sequence(.75, -.25)[:3] + [(0, 0, 0), (-.25, 1, 1)])
    assert y.transition_reference[0, 0, 4] == .75
    assert y.successor_moments[0, 0, 3, 0, 1] == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_round_outward_only_when_necessary(device):
    # 6 / 187 rounds outward. A power of two stays exact.
    v = torch.tensor([1., -1., 1.], device=device, dtype=torch.double)
    grid = v.new_tensor([[[3, 187]], [[-3, 187]], [[1, 4]]])
    w = successor_return(v, grid)
    cov, power = grid[:, 0].unbind(-1)
    assert torch.all(w * (power*w - 2*cov) <= 0)
    assert w[0] > 0 and w[1] == -w[0] and w[2] == .5
    assert torch.nextafter(w[0], v[0]) == 6/187


def test_intersection_all_signs_including_unknown_and_measured_zero():
    items = ((0, 0), (0, 2), (1, 8), (-1, 8), (2, 1), (-2, 1))
    data = torch.tensor(list(product(items, repeat=4)), dtype=torch.double)
    for v in (-1., -.125, 0., .125, 1.):
        bound = successor_return(data.new_full(data.shape[:1], v), data)
        for row, result in zip(data.tolist(), bound.tolist()):
            assert all(e*result**2 <= 2*c*result for c,e in row)
            choices = [v, 0.] + [2*c/e for c,e in row if e]
            legal = [w for w in choices if all(e*w*w <= 2*c*w for c,e in row)]
            assert result == min(legal, key=lambda x: abs(v-x))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_pairs_preserve_adjacent_addresses_and_chunk_boundaries(device):
    rng = torch.Generator().manual_seed(23)
    rows = torch.randint(0, 5, (531, 3, 2, 3), generator=rng).double()
    rows[..., 0] -= 2
    rows[rows[..., 2] == 0] = 0
    rows[rows[..., 1] == 0] = 0
    expected = torch.zeros((3, 2, 4, 4, 2), dtype=torch.double)
    for k, j in product(range(3), range(2)):
        prev = 0
        for c,e,next_id in rows[:, k, j].tolist():
            if prev and next_id:
                expected[k, j, prev-1, int(next_id)-1] += expected.new_tensor([c, e])
            prev = int(next_id)
    got = torch.zeros_like(expected, device=device)
    prev = torch.zeros((3, 2), dtype=torch.int32, device=device)
    for piece in rows.to(device).split([2, 1, 515, 13]):
        collect_successors_(got, prev, piece)
        prev = piece[-1, ..., 2].int()
    assert torch.equal(got.cpu(), expected)
    base = torch.ones_like(expected[..., 0, 0])
    assert torch.equal(successor_return(base.to(device), got).cpu(),
                       successor_return(base, expected))


def test_request_isolation_and_local_read(engine, monkeypatch):
    configure(engine)
    engine.speculator = None
    engine._transition_develop_transfer = engine._successor_develop_transfer = True
    engine._event_develop_transfer = engine._review_develop_transfer = True
    captured = []
    original = DevelopHistory._seal_root

    def record(h):
        original(h)
        if h.successor_moments is not None:
            captured.append((h.successor_moments, h.transition_reference))

    def ask(text, session=False, mode="develop"):
        opts = dict(OPTIONS, relation_mode=mode, use_session_cache=session, temperature=0.)
        out = list(engine.stream_chat([dict(role="user", content=text)], **opts))[-1]
        return out["metrics"]["relations"].get("history", {})

    monkeypatch.setattr(DevelopHistory, "_seal_root", record)
    text = "How does a seed grow?"
    assert ask(text)["operator"] == "successor_centre_v14"
    event = ("Participants: Amy, Ben, Cal. No ties. In round X, Amy finished before Ben. "
             "In round Y, Ben finished before Cal. In round X, Cal finished before Ben. "
             "Who must be last in round X? Answer in one word.")
    assert ask(event)["source_return"]["conditional"]["projected"] > 0
    ask(text)
    assert len(captured) == 4
    assert len({x.data_ptr() for x,y in captured}) == 4
    assert all(torch.equal(x,y) for x,y in zip(captured[0], captured[-1]))
    ask(text, mode="original")
    assert ask(text, session=True)["operator"] == "scoped_centre_v9"
    assert len(captured) == 4
