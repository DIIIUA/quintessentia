"""Directed q -> p contact at a verified MTP position. No mutation of either law."""
import math
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _partial_contact(Q, P, Part, n, B: tl.constexpr):
        block = tl.program_id(0)
        offsets = block * B + tl.arange(0, B)
        q = tl.load(Q + offsets, offsets < n, 0.).to(tl.float32)
        p = tl.load(P + offsets, offsets < n, 0.).to(tl.float32)
        tl.store(Part + 4*block, tl.sum(q*q, 0))
        tl.store(Part + 4*block+1, tl.sum(p*p, 0))
        tl.store(Part + 4*block+2, tl.sum(q*p, 0))
        tl.store(Part + 4*block+3, tl.sum(tl.minimum(q,p), 0))

    @triton.jit
    def _close_contact(Q, P, Part, Out, n, slot, B: tl.constexpr):
        i = tl.arange(0, B)
        qq = tl.sum(tl.load(Part+4*i, i<n, 0.), 0)
        pp = tl.sum(tl.load(Part+4*i+1, i<n, 0.), 0)
        qp = tl.sum(tl.load(Part+4*i+2, i<n, 0.), 0)
        overlap = tl.sum(tl.load(Part+4*i+3, i<n, 0.), 0)
        alpha = tl.where(qq > 0., qp / qq, 0.)
        q, p = tl.load(Q+slot), tl.load(P+slot)
        tl.store(Out, q)
        tl.store(Out+1, p)
        tl.store(Out+2, overlap)
        tl.store(Out+3, alpha)
        tl.store(Out+4, p - alpha*q)
        tl.store(Out+5, qq)
        tl.store(Out+6, pp)
        tl.store(Out+7, qp)


_unavailable = set()


def probability_contact(q, p, slot):
    """Read sampled coordinates without deriving them from reduced values.

    For normalized q and p, sum(min(q,p)) is expected acceptance before
    seeing the draw. This differs from both q[slot] and p[slot]/q[slot].
    """
    if q.shape != p.shape or q.ndim != 1 or not 0 <= slot < q.numel() or q.device != p.device:
        raise ValueError("two distributions in the same vocabulary required")
    backend = "torch"
    key = (q.device, q.dtype, p.dtype)
    if (triton is not None and q.is_cuda and q.is_contiguous() and p.is_contiguous()
            and q.dtype == p.dtype == torch.float32 and key not in _unavailable):
        tiles = triton.cdiv(q.numel(), 1024)
        try:
            parts = q.new_empty((tiles, 4))
            out = q.new_empty(8)
            _partial_contact[(tiles,)](q, p, parts, q.numel(), B=1024)
            _close_contact[(1,)](q, p, parts, out, tiles, slot, B=triton.next_power_of_2(tiles))
            backend = "triton"
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, RuntimeError, OSError, AssertionError) as exc:
            # Never mask a failed device execution.
            if "CUDA error" in str(exc):
                raise
            _unavailable.add(key)
    if backend == "torch":
        qq, pp, qp = q.dot(q), p.dot(p), q.dot(p)
        alpha = torch.where(qq > 0, qp/qq, 0.)
        out = torch.stack((q[slot], p[slot], q.minimum(p).sum(), alpha,
                           p[slot] - alpha*q[slot], qq, pp, qp))
    qd, pd, overlap, a, scar, qq, pp, qp = out.tolist()
    return dict(q=qd, p=pd, overlap=overlap, alpha=a if qq else None,
                residual=scar, cosine=qp/math.sqrt(qq*pp) if qq*pp else None,
                growth=math.sqrt(pp/qq) if qq else None, backend=backend)
