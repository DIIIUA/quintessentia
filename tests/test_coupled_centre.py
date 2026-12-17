"""Directional support, open contacts, and replay under a single transfer law."""
import pytest
import torch

from src.shared_centre import Centre, Fit, admissible_force, meet, observe, proposals
from src.develop_history import DevelopHistory
from quintessentia_cli.develop_root import UserSpan


def row(*values):
    return torch.tensor([[values]], dtype=torch.float32)


def leaf(x, bound=0.):
    return Centre(x, torch.tensor([bound], dtype=torch.double), torch.zeros_like(x))


def fit(sign=1):
    state = Fit.zeros((), "cpu")
    state.total.fill_(sign)
    state.energy.fill_(1)
    return state


def test_missing_turn_and_reversal_remain_distinct():
    x, y = row(1., 0.), row(0., 1.)
    def state(a, b, d, coupled=True):
        return observe(d, proposals(a, b, coupled=coupled))[0].tolist()
    assert state(x, 0*y, x) == [0., 0., 0.]
    assert state(x, y, x) == [0., 0., 1.]
    assert state(x, y, x, False) == [0., 0., 0.]
    assert state(x, -x, x) == [0., 0., 3.]
    assert state(x, x, x) == [0., 0., 4.]
    assert state(x, y*float("nan"), x) == [0., 0., 0.]


@pytest.mark.parametrize("sign", [1., -1.])
def test_closed_form_matches_independent_minimizer(sign):
    gen = torch.Generator().manual_seed(9153)
    n = 120
    p, e, d = torch.randn((3, n, 7), dtype=torch.double, generator=gen)
    lim = torch.rand(n, generator=gen, dtype=torch.double)
    cov = ((d-p)*e).sum(-1)
    power = e.square().sum(-1)
    observed = torch.stack((cov, power, torch.ones_like(power)), dim=-1)
    w = admissible_force(torch.full_like(lim, sign), lim, observed)
    assert ((w >= 0) & (w <= lim)).all()
    error = (d-p-sign*w[:, None]*e).square().sum(-1)
    # Evaluate the original objective independently over the admissible segment.
    grid = torch.linspace(0., 1., 101, dtype=torch.double)
    alternative = (d[:, None]-p[:, None]-sign*grid[None,:,None]*lim[:,None,None]*e[:,None])
    assert (error[:,None] <= alternative.square().sum(-1)+1e-12).all()


def test_current_requirement_and_lower_support_limit_each_other_without_future():
    older, newer = leaf(row(.5,.5,0),.75), leaf(row(1,0,0))
    history = fit()
    trace = torch.zeros(1,dtype=torch.int8)
    def joint(y, root, mode=True):
        return meet(older, newer, row(1,y,1), history, torch.tensor(root,dtype=torch.double),
                    trace, coupled=mode)
    # The two unmodified directional predictions are scored in every branch.
    plain, old_obs, _ = joint(.0625, 1., False)
    value, obs, active = joint(.0625, 1.)
    assert active.item() and value.force.item() == .25
    assert torch.equal(obs, old_obs) and plain.force.item() == .75
    assert value.forecast.tolist() == [[[1., .0625, 0.]]]
    assert joint(.625, 1.)[0].force.item() == .75
    assert joint(.625, .5)[0].force.item() == .5
    # A present conflict suppresses an action without deleting its observation.
    for y, root in [(-.625,1.), (.625,-1.), (.625,0.)]:
        res, obs, active = joint(y, root)
        assert not active.item() and torch.equal(res.forecast,newer.forecast)
        assert obs[0,-1] != 0
    assert history.support.item() == 0 and history.total.item() == 1.


def make(prefix=None, coupled=True):
    return DevelopHistory(4,12,'cpu',rooted=True,shared=True,park=True,
                          user_span=UserSpan(0,3,b"root"),prefix=prefix,coupled=coupled)


def run(h, moves, n):
    h.begin(moves[0])
    result = torch.stack([h.step(i,moves[i],moves[i+1],torch.zeros_like(d),d)[1]
                          for i,d in enumerate(moves[2:])])
    h.commit(n)
    return result[:, :, :n].clone()


@pytest.mark.parametrize("boundary", [5, 7])
def test_unvoted_kv_must_use_same_operator_even_on_resume(boundary):
    h = make()
    r = torch.randn((6,1,7,16),generator=torch.Generator().manual_seed(17))
    run(h,r[:,:,:3],3)
    run(h,r[:,:,3:],4)
    prefix = h.snapshot(7).clone()
    # Neither the current evidence nor the resumed votes read this row.
    prefix[2, -1, 0] = 6
    with pytest.raises(ValueError, match="Invalid shared Develop operator"):
        DevelopHistory(4, 12, "cpu", rooted=True, shared=True, coupled=True,
                       prefix=prefix, strategy_start=boundary,
                       user_span=UserSpan(boundary,boundary+1,b"new"))


def test_coupled_causal_prefix_branch_rejection_resume_and_operator_identity():
    r = torch.randn((6,1,12,16),generator=torch.Generator().manual_seed(84))
    a,b = make(),make()
    run(a,r[:,:,:3],3)
    run(b,r[:,:,:3],3)
    before = a.root.clone()
    changed = r.clone()
    changed[:,:,7:] *= -3.
    expected=run(a,r[:,:,3:],4)
    assert torch.equal(run(b,changed[:,:,3:],4),expected)
    assert torch.equal(a.snapshot(7),b.snapshot(7))
    resumed=make(prefix=a.snapshot(7))
    assert torch.equal(run(resumed,r[:,:,7:],5),run(a,r[:,:,7:],5))
    assert torch.equal(before, a.root) and torch.equal(resumed.root,before)
    for x,y in zip(a.order.tensors(),resumed.order.tensors()):
        assert torch.equal(x,y)
    with pytest.raises(ValueError,match="Invalid shared"):
        make(prefix=a.snapshot(12),coupled=False)
    v6=make(coupled=False)
    run(v6,r[:,:,:3],3)
    with pytest.raises(ValueError,match="Invalid shared"):
        make(prefix=v6.snapshot(3))
