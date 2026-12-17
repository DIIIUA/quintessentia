"""An inadmissible parent must not erase a nearer admissible return."""
import pytest
import torch

from src.shared_centre import Centre, Fit, apply_forecast, meet
from test_pause_resume import engine, OPTIONS
from test_witness_read import setup_runtime, EVENT, Q


def operands(rows, device):
    def vector(x, y):
        a = torch.zeros((1, rows, 4096), device=device)
        a[..., 0] = x
        a[..., 1] = y
        return a
    one = torch.ones(rows, device=device, dtype=torch.float64)
    fit = Fit.zeros((), device)
    fit.total.fill_(1.)
    fit.energy.fill_(1.)
    fit.previous.fill_(1)
    fit.conditional[:, 0].fill_(1.)
    fit.conditional[:, 1].fill_(1.)
    right = Centre(vector(1, 0), one, vector(.25, 0))
    left = Centre(vector(.25, .25), 0*one, vector(0, 0))
    d = vector(.9375, .25)
    d[:, 1::3, 0] = 1.5
    d[:, 2::3, 0] = .25
    root = one.new_ones(5)
    return left, right, d, fit, root


def test_joint_can_erase_only_useful_action():
    a, b, d, fit, root = operands(3, "cpu")
    tr = torch.zeros(3, dtype=torch.int8)
    def run(keep, bound):
        return meet(a, b, d, fit, bound, tr, coupled=True, retain=keep)
    first, seen, used = run(False, root)
    kept, same, used_now = run(True, root)
    # Candidate is (2, 1/16) in all three. At (.9375, .25) it
    # loses against zero. (1, 0) improves on both zero and (.75, 0).
    assert used.tolist() == [True, True, True]
    assert used_now.tolist() == [False, True, True]
    assert torch.equal(seen, same)
    assert tr.tolist() == [1, 1, 1]
    for actual, near, parent in zip(kept, b, first):
        assert torch.equal(actual.reshape(3, -1)[0], near.reshape(3, -1)[0])
        assert torch.equal(actual.reshape(3, -1)[1:], parent.reshape(3, -1)[1:])
    out = torch.zeros_like(d).bfloat16()
    assert not apply_forecast(first, d, out)[0, 0].any()
    assert apply_forecast(kept, d, out)[0, 0].any()
    assert not apply_forecast(kept, d, out)[0, 2].any()
    # No sealed root means the pre-existing proposal law, even if opted in.
    assert torch.equal(run(True, None)[2], used)
    for bound in (-root, 0*root):
        assert not run(True, bound)[2].any()
    empty = Centre(b.forecast, b.force*0, b.contribution*0)
    assert meet(a, empty, d, fit, root, tr, coupled=True, retain=True)[2].all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [1, 2, 7, 32, 129])
def test_cuda_keeps_whole_child_and_records_observations(rows):
    from src.shared_centre_nvrtc import Kernels
    args = operands(rows, "cuda")
    d = args[2]
    k = Kernels(d.device)
    for retain in (False, True):
        trace = torch.full((rows, 4), 8, device=d.device, dtype=torch.int8)
        staged = torch.full((rows, 7), 8, device=d.device, dtype=torch.int8)
        scores = torch.full((rows, 4, 3), 8., device=d.device, dtype=torch.float64)
        expected_trace = trace.clone()
        ref, obs, take = meet(*args, expected_trace[:, 1], coupled=True, retain=retain)
        got = k.join(*args, trace[:, 1], scores[:, 1], staged[:, 3], coupled=True, retain=retain)
        assert torch.equal(staged[:, 3], take.to(torch.int8))
        assert torch.equal(trace, expected_trace)
        assert torch.equal(scores[:, 1], obs)
        assert (staged[:, :3] == 8).all() and (staged[:, 4:] == 8).all()
        assert all(torch.equal(x, y) for x, y in zip(got, ref))


def test_retained_belongs_only_to_fresh_selected_develop(engine, monkeypatch):
    setup_runtime(engine)
    engine._retain_develop_transfer = True
    from src.shared_centre import SharedCentres
    seen = []
    original = SharedCentres.step
    def record(self, *args, **kwargs):
        seen.append((self.retain, self))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SharedCentres, "step", record)
    def run(mode, session=False):
        seen.clear()
        opts = dict(OPTIONS, relation_mode=mode, use_session_cache=session, temperature=0.)
        return list(engine.stream_chat([dict(role="user", content=EVENT+Q)], **opts))[-1]
    standard = run("original")
    assert not seen
    result = run("develop")
    assert result["metrics"]["relations"]["history"]["operator"] == "retained_centre_v17"
    assert all(flag for flag, _ in seen) and len({id(h) for _, h in seen}) == 2
    assert run("original")["answer_text"] == standard["answer_text"] and not seen
    run("develop", True)
    assert seen and not any(flag for flag, _ in seen)
