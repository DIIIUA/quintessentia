"""Causal comparison of transport rules in the decoder's residual coordinates.

The three columns describe (1) two forecasts, (2) local vs cross-layer
selection and (3) local vs cross-layer evaluation of that selection. Only
the verifier commits evidence. A proposal from the current row may travel
up in depth, never back in time. No latency, token, logit or weight is saved.
"""
from __future__ import annotations

import ctypes

import torch


def _prior(count, votes):
    """Exclusive prefix. Integral comparisons are invariant to chunk cuts."""
    if votes.shape[0] == 1:
        return count.expand_as(votes)
    return count + torch.cumsum(votes, dim=0, dtype=torch.int32) - votes


def choose_rule(vote, past, lower):
    """Return the selected forecast and evidence for each level.

    Positive vote means reverse contact beat forward AND no movement.
    Negative means forward won. Ties and uninformative samples abstain.
    A higher level only learns on disagreements. The current outcome is
    absent from every decision about this row, including the rule of rules.
    """
    local = _prior(past[0], vote) > 0
    shared = torch.where(lower[:, 0] != 0, lower[:, 0] > 0, local)
    transfer = torch.where(local == shared, 0, torch.where(shared, vote, -vote))
    trust = _prior(past[1], transfer) > 0
    peer_trust = torch.where(lower[:, 1] != 0, lower[:, 1] > 0, trust)
    review = torch.where(trust == peer_trust, 0, torch.where(peer_trust, transfer, -transfer))
    borrow = _prior(past[2], review) > 0
    use_shared = torch.where(borrow, peer_trust, trust)
    selected = torch.where(use_shared, shared, local)
    evidence = torch.stack((vote, transfer, review), -1)
    # Only count choices where changing the respective input matters.
    effects = torch.stack((selected, selected != local,
                           (selected != torch.where(trust, shared, local))), -1)
    return selected, evidence, effects


def compare_moves(old, last, x, y, past, lower):
    """Compare the two directed contacts of the same pair of movements.

    The two alternatives are sealed from a,b alone. Evaluate both on the
    native d of this block, *before* adding a transverse component to y.
    No agreement can override the current no-movement baseline.
    """
    def dot(a, b):
        # The sign of a comparison survives in the KV prefix. Avoid
        # subtracting nearly equal FP32 norms of high-dimensional rows.
        return (a.double() * b).sum(-1, keepdim=True)

    def ratio(a, b):
        return a / torch.where(b > 0, b, 1.)

    d = y.float() - x.float()
    norm = dot(old, old)
    last_norm = dot(last, last)
    overlap = dot(old, last)
    alpha = ratio(overlap, norm)
    beta = ratio(overlap, last_norm)
    base = dot(d, d)
    db, da = dot(d, last), dot(d, old)
    # improvement(f) = ||d||² - ||d-f||² = 2<d,f> - ||f||²
    ip = alpha * (2 * db - alpha * last_norm)
    iq = beta * (2 * da - beta * norm)
    valid = ((norm > 0) & (last_norm > 0) & torch.isfinite(norm) & torch.isfinite(last_norm)
             & torch.isfinite(ip) & torch.isfinite(iq) & torch.isfinite(base))
    vote = torch.where(valid & (torch.maximum(ip, iq) > 0),
                       torch.sign(iq - ip), 0.).reshape(-1).to(torch.int32)
    use_q, evidence, effects = choose_rule(vote, past, lower)
    use_q = use_q.reshape(base.shape)
    forecast = torch.where(use_q, beta, alpha).float() * torch.where(use_q, old, last)
    improvement = torch.where(use_q, iq, ip)
    gain = ratio(improvement, 2 * base - improvement).float()
    scale = ratio(torch.where(use_q, beta * da, alpha * db), base)
    seam = forecast - d * scale.float()
    candidate = (y.float() + gain * seam).to(y.dtype)
    ok = valid & (gain > 0) & torch.isfinite(candidate).all(-1, keepdim=True)
    return d, torch.where(ok, candidate, y), evidence, effects


def fused_step(kernel, old, last, x, y, state, lower, stage):
    """Fused short-window BF16 execution on the caller's CUDA stream."""
    driver, function = kernel
    delta = torch.empty_like(y, dtype=torch.float32)
    result = torch.empty_like(y)
    args = [ctypes.c_void_p(t.data_ptr()) for t in
            (old, last, x, y, state, lower, stage, delta, result)]
    args.extend((ctypes.c_int(y.shape[1]), ctypes.c_int(y.shape[2])))
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    with torch.cuda.device(y.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(y.device).cuda_stream)
        error = driver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
    if error:
        raise RuntimeError(f"Develop contact kernel failed, CUresult={error}")
    return delta, result


class DevelopHistory:
    """One sequence. Scratch is graph-stable, committed state is external.

    Only the accepted prefix is copied from scratch. Warmups, graph capture,
    retries and rejected speculative rows can never promote their own votes.
    Parked evidence uses three signed bytes per position per eligible block.
    """
    def __init__(self, layers, capacity, device, *, prefix=None, park=False):
        self.layers = layers
        self.capacity = max(1, capacity)
        self.park = park
        self.prefix = prefix
        self.restored = 0 if prefix is None else len(prefix)
        self.cursor = self.restored
        self.state = torch.zeros((layers, 3), dtype=torch.int32, device=device)
        self.counts = torch.zeros_like(self.state)
        self.kernel = None
        self.kernel_error = None
        if self.state.is_cuda:
            # Resolve before capture. An unavailable compiler leaves the
            # identical tensor implementation available. Never retry a launch.
            try:
                from .mirror_equality_nvrtc import get_mirror_kernels
                driver, functions = get_mirror_kernels(self.state.device)
                self.kernel = driver, functions[b"develop_contact_bf16"]
            except (OSError, ImportError, RuntimeError) as exc:
                self.kernel_error = type(exc).__name__
        if prefix is not None:
            if prefix.dtype != torch.int8 or prefix.shape[1:] != (layers, 3):
                raise ValueError("Incompatible Develop prefix")
            self.state.copy_(prefix.sum(0, dtype=torch.int32))
        self.stage = torch.empty((layers, self.capacity, 6), device=device, dtype=torch.int8)
        self.pages = []
        self.written = 0

    def begin(self, y):
        if y.ndim != 3 or y.shape[0] != 1 or y.device != self.state.device:
            raise ValueError("Develop history requires one sequence on a single device")
        n = y.shape[1]
        if not 0 < n <= self.capacity:
            raise ValueError("Develop forward exceeds its verification window")
        self.lower = self.state.new_zeros((n, 3))

    def step(self, index, old, last, x, y):
        n = y.shape[1]
        if (self.kernel is not None and n <= 8 and x.dtype == y.dtype == torch.bfloat16
                and old.dtype == last.dtype == torch.float32
                and all(t.is_contiguous() for t in (old,last,x,y))):
            return fused_step(self.kernel, old, last, x, y, self.state[index],
                              self.lower, self.stage[index])
        d, result, evidence, effects = compare_moves(old, last, x, y, self.state[index], self.lower)
        self.lower = self.lower + evidence
        self.stage[index, :n, :3].copy_(evidence)
        self.stage[index, :n, 3:].copy_(effects)
        return d, result

    def commit(self, n):
        if not 0 < n <= self.capacity:
            raise ValueError("Invalid verified Develop prefix")
        accepted = self.stage[:, :n]
        delta = accepted.sum(1, dtype=torch.int32)
        self.state.add_(delta[:, :3])
        self.counts.add_(delta[:, 3:])
        if self.park:
            if not self.pages or self.written + n > len(self.pages[-1]):
                if self.pages:
                    self.pages[-1] = self.pages[-1][:self.written]
                self.pages.append(self.stage.new_empty((self.capacity, self.layers, 3)))
                self.written = 0
            self.pages[-1][self.written:self.written+n].copy_(accepted[:, :, :3].transpose(0, 1))
            self.written += n
        self.cursor += n

    def snapshot(self, length):
        if not self.park or length != self.cursor:
            raise ValueError("Develop history must match committed KV positions")
        chunks = [self.prefix] if self.prefix is not None else []
        for index, page in enumerate(self.pages):
            rows = page[:self.written] if index == len(self.pages)-1 else page
            chunks.append(rows.cpu())
        if not chunks:
            return torch.empty((0, self.layers, 3), dtype=torch.int8)
        return torch.cat(chunks, dim=0)

    def stats(self):
        reverse, transfer, review = self.counts.sum(0).tolist()
        return dict(operator="causal_transfer_v1", restored_positions=self.restored,
                    fused_bf16_available=self.kernel is not None, compiler_error=self.kernel_error,
                    committed_positions=self.cursor-self.restored,
                    reverse_choices=reverse, cross_layer_choices=transfer,
                    review_changed_choices=review)
