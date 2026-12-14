"""Direct independent reference for signed temporal contacts on CUDA."""
import torch
import pytest


@pytest.mark.parametrize("scale", [1., 1.e-23, 1.e21])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_typed_contacts_and_seams_across_scales(scale):
    from src.mirror_center_shadow import centered_mirror_shadow
    # Four role seams: doubling, reversal, rotation, zero target.
    e = torch.eye(2, 513, dtype=torch.float32) * scale
    u, w = e
    s = u[None]
    p = torch.stack((2*u, -u, w, 0*u))[None]
    before = u.repeat(1,4,1)
    prior = -s
    args = [x.contiguous().cuda() for x in (s,p,before,prior)]
    out = centered_mirror_shadow(*args[:2], expected_roles=args[2], expected_center=args[3])
    stats = out["statistics"][0].cpu().double()
    assert stats[:,4].tolist() == [1.]*9
    # Direct scalar products in FP64, independent of the engine's CPU path.
    for i,(a,b) in enumerate(((p[0,0],u),(p[0,1],u),(u,p[0,2]),(u,p[0,3]),
                              *((u,v) for v in p[0]),(-u,u))):
        a,b = a.double(),b.double()
        alpha = a.dot(b)/a.dot(a)
        scar = b-alpha*a
        na,nb = a.norm(), b.norm()
        cos = a.dot(b)/(na*nb) if nb else float("nan")
        signed = cos  # Only collinear or orthogonal pairs in this fixture.
        want = torch.tensor([alpha,cos,signed,scar.norm()/nb if nb else 0.,1.,na,nb],dtype=torch.float64)
        torch.testing.assert_close(stats[i],want,rtol=3e-6,atol=0.,equal_nan=True)
        torch.testing.assert_close(out['residuals'][0,i].cpu().double()/scale,scar/scale,rtol=3e-6,atol=3e-7)
    torch.testing.assert_close(out['candidate_center'].cpu(),s,rtol=2e-6,atol=0.)
    torch.testing.assert_close(out['candidate_roles'].cpu(),p,rtol=2e-6,atol=0.)
    for x,original in zip(args,(s,p,before,prior)):
        assert torch.equal(x.cpu(),original)
    missing = centered_mirror_shadow(*args[:2])["statistics"]
    assert not missing[:,4:,4].count_nonzero()
    assert torch.isnan(missing[:,4:,:4]).all()
