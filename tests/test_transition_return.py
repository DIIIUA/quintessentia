"""Test the branch used by a user constraint separately from the immediate prior."""
from types import SimpleNamespace

import pytest
import torch

from src.shared_centre import Fit, SharedCentres
from src.develop_history import DevelopHistory
from test_pause_resume import OPTIONS, engine
from test_conditional_read import configure


def request(inherited=()):
    span = SimpleNamespace(start=1 if inherited else 0, end=5 if inherited else 4,
                           inherited=inherited)
    h = DevelopHistory(2, 8, "cpu", shared=True, coupled=True, rooted=True, linked=True,
                       scoped=True, user_span=span, strategy_start=span.start)
    h.enable_transitions()
    return h


def read(h, observations):
    h.shared.scores.zero_()
    h.shared.scores[0, :len(observations), 0] = h.state.new_tensor(observations)
    h.stage.zero_()
    h.commit(len(observations))


def test_same_pool_different_chains_and_rejected_candidate():
    a, b = request(), request()
    for h, k in ((a, 1), (b, -1)):
        rows = [(0, 1, 4), (.75*k, 1, 2), (-.75*k, 1, 3), (0, 1, 1)]
        read(h, rows[:2])
        read(h, rows[2:])
        assert h.root[0, 0] == 0
        assert h.transition_reference[0, 0].tolist() == [0, 0, -.75*k, 0, .75*k]
        saved = h.transition_reference.clone()
        h.shared.scores[0, :2, 0] = h.state.new_tensor([[1, 1, 2], [-1, 1, 3]])
        h.commit(1)
        assert h.order.previous[0, 0] == 2
        assert torch.equal(saved, h.transition_reference)
        assert h.stats()['transition_root']['exposed'] == 2
        with pytest.raises(ValueError):
            h.enable_transitions()
    assert torch.equal(a.reference, b.reference)
    assert not torch.equal(a.transition_reference, b.transition_reference)


def test_absent_uses_pooled_measured_zero_does_not():
    h = request()
    read(h, [(1, 1, 1), (0, 1, 3), (1, 1, 2), (1, 1, 4)])
    assert h.transition_reference[0, 0].tolist() == [.75, 0., 1., 1., .75]


def test_inherited_limits_only_matching_direction():
    h = request(((0, 1),))
    read(h, [(.25, 1, 4)])
    read(h, [(0, 1, 4), (.75, 1, 2), (-.75, 1, 3), (0, 1, 1)])
    assert h.transition_reference[0, 0].tolist() == [0., 0., -.75, 0., .25]


def test_default_and_invalid_state():
    h = DevelopHistory(2, 4, "cpu", rooted=True, shared=True)
    assert h.transition_reference is None
    with pytest.raises(ValueError):
        h.enable_transitions()


def run_join(device, rows, predecessor, fused, monkeypatch):
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", str(int(fused)))
    centre = SharedCentres(1, rows, device, coupled=True)
    fit = Fit.zeros((1,), device)
    fit.total.fill_(.75)
    fit.energy.fill_(1.)
    fit.previous.fill_(predecessor)
    root = fit.total.new_tensor([[.125, -.25, .25, .0625, 0.]])
    def vec(x):
        z = torch.zeros((1, rows, 4096), device=device)
        z[0, :, :2] = z.new_tensor(x)
        return z
    y = vec([.5, .25]).bfloat16()
    stage = torch.zeros((rows, 4), device=device, dtype=torch.int8)
    trace = stage.new_zeros((rows, 1))
    strength = root.new_zeros(rows)
    out = centre.step(0, vec([1, 1]), vec([1, 0]), torch.zeros_like(y), y,
                      fit, root, trace, stage, strength)
    assert centre.cuda_dispatches == int(fused)
    assert centre.scores[0, :, 0, 2].tolist() == [3] * rows
    # A causal shift: first row uses pre-batch history. Every other row
    # follows outcome 3 even when committed history says something else.
    assert strength.tolist() == [[.125, 0., .25, .0625, 0.][predecessor]] + [.0625]*(rows-1)
    assert trace.flatten().tolist() == [[1, -1, 1, 1, 2][predecessor]] + [1]*(rows-1)
    return out[1], trace, strength, stage


@pytest.mark.parametrize("predecessor", range(5))
@pytest.mark.parametrize("rows", [1, 7])
def test_reference(predecessor, rows, monkeypatch):
    run_join("cpu", rows, predecessor, False, monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("predecessor", range(5))
@pytest.mark.parametrize("rows", [1, 7])
def test_device(predecessor, rows, monkeypatch):
    ref = run_join("cuda", rows, predecessor, False, monkeypatch)
    got = run_join("cuda", rows, predecessor, True, monkeypatch)
    assert all(torch.equal(x, y) for x, y in zip(ref, got))


def test_direct_boundary_and_no_transition_carry(engine, monkeypatch):
    configure(engine)
    engine.speculator = None
    engine._transition_develop_transfer = True
    engine._event_develop_transfer = True
    engine._review_develop_transfer = True
    sealed = []
    seal = DevelopHistory._seal_root

    def record(h):
        seal(h)
        if h.transition_reference is not None:
            sealed.append(h.transition_reference.clone())
    monkeypatch.setattr(DevelopHistory, "_seal_root", record)

    def ask(text, *, session=False, original=False):
        opts = dict(OPTIONS, relation_mode="original" if original else "develop",
                    use_session_cache=session, temperature=0.)
        out = list(engine.stream_chat([dict(role="user", content=text)], **opts))[-1]
        return out["metrics"]["relations"].get("history", {})
    text = "A river flows east. Which way does the river flow?"
    first = ask(text)
    assert first["operator"] == "transition_centre_v13" and len(sealed) == 1
    assert first["transition_root"]["table_bytes"] == sealed[0].numel()*8
    event = ("Participants: Amy, Ben, Cal. No ties. In round X, Amy finished before Ben. "
             "In round Y, Ben finished before Cal. In round X, Cal finished before Ben. "
             "Who must be last in round X? Answer in one word.")
    other = ask(event)
    assert other["operator"] == "transition_centre_v13"
    assert other["source_return"]["conditional"]["projected"] > 0
    assert len(sealed) == 3
    ask(text)
    assert len(sealed) == 4 and torch.equal(sealed[0], sealed[-1])
    ask(text, original=True)
    status = ask(text, session=True)
    assert status["operator"] == "scoped_centre_v9" and len(sealed) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 5, 31])
def test_conditioned_multilevel_cuda(rows, monkeypatch):
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "1")
    gpu = SharedCentres(7, rows, "cuda", coupled=True)
    monkeypatch.setenv("QUINTESSENTIA_SHARED_CUDA", "0")
    ref = SharedCentres(7, rows, "cuda", coupled=True)
    rng = torch.Generator(device="cuda").manual_seed(1342)
    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=rng)
    history = Fit.zeros((7, gpu.width), "cuda")
    history.total.fill_(.25)
    history.energy.fill_(1.)
    history.previous.copy_(torch.arange(7, device="cuda")[:, None] % 5)
    table = draw(7, gpu.width, 5).double().clamp(-1., 1.)
    a = draw(1, rows, 4096)
    b = a*.5 + draw(1, rows, 4096)*.5
    for i in range(7):
        x = draw(1, rows, 4096).bfloat16()
        y = (x + .7*b + .25*a + .3*draw(1, rows, 4096)).bfloat16()
        if i == 0 and rows > 1:
            b[:, 1].zero_()
        outputs = []
        for op in (ref, gpu):
            stage = torch.zeros((rows, 17), device="cuda", dtype=torch.int8)
            trace = stage.new_zeros((rows, gpu.width))
            transfer = table.new_zeros(rows)
            _, out = op.step(i, a, b, x, y, history.select(i), table[i],
                             trace, stage[:, 7:], transfer)
            outputs.append((op.scores[i], out, stage, trace, transfer))
        for expected, actual in zip(*outputs):
            torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        a, b = b, (y.float()-x.float())
    assert gpu.cuda_dispatches == 7 and ref.cuda_dispatches == 0
