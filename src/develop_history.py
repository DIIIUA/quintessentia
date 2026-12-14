"""Causal comparison of transport rules in the decoder's residual coordinates.

Each successive column evaluates how the previous choice was made. Only
the verifier commits evidence. A proposal from the current row may travel
up in depth, never back in time. No latency, token, logit or weight is saved.
"""
from __future__ import annotations

import ctypes

import torch

from .scale_decision import compare_scales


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
    selected, readings, pairs = compare_scales(
        vote, past, lower.unbind(-1), prior=_prior, select=torch.where)
    evidence = torch.stack(readings, -1)
    decisions = torch.stack([p[2] for p in pairs], -1)
    changed = torch.cat(((decisions[:, :1] != pairs[0][0][:, None]),
                         decisions[:, 1:] != decisions[:, :-1]), dim=1)
    effects = torch.cat((selected[:, None], (selected != pairs[0][0])[:, None],
                         (selected != decisions[:, min(1, len(pairs)-1)])[:, None],
                         changed), dim=1)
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
    args.extend(map(ctypes.c_int, (y.shape[1], y.shape[2], lower.shape[1], state.numel())))
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    with torch.cuda.device(y.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(y.device).cuda_stream)
        error = driver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1,
                                      4 * state.numel(), stream, ptrs, None)
    if error:
        raise RuntimeError(f"Develop contact kernel failed, CUresult={error}")
    return delta, result


def restore_votes(prefix, layers):
    """Bound temporary memory while reconstructing signed totals and support."""
    totals = torch.zeros((layers, layers), dtype=torch.int32)
    support = torch.zeros_like(totals)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    for chunk in prefix.split(max(1, (1 << 20)//(layers*layers))):
        bits = ((chunk.cpu().unsqueeze(-1) >> shifts) & 3).flatten(-2)[..., :layers]
        if (bits == 2).any():
            raise ValueError("Invalid Develop vote")
        signed = (bits & 1).to(torch.int8) - (bits & 2).to(torch.int8)
        totals.add_(signed.sum(0, dtype=torch.int32))
        support.add_(signed.abs().sum(0, dtype=torch.int32))
    return totals, support


class DevelopHistory:
    """One sequence. Scratch is graph-stable, committed state is external.

    Only the accepted prefix is copied from scratch. Warmups, graph capture,
    retries and rejected speculative rows can never promote their own votes.
    Each new comparison requires a distinct earlier participant at the
    previous depth. Thus block i can witness at most i+1 levels. Reserve
    space for the whole causal cone and park four ternary votes per byte.
    """
    def __init__(self, layers, capacity, device, *, prefix=None, park=False):
        self.layers = layers
        self.capacity = max(1, capacity)
        self.park = park
        self.prefix = prefix
        self.restored = 0 if prefix is None else len(prefix)
        self.cursor = self.restored
        self.state = torch.zeros((layers, layers), dtype=torch.int32, device=device)
        self.counts = self.state.new_zeros((layers, 3+layers))
        self.support = torch.zeros_like(self.state)
        self.packed = (layers+3)//4
        self.shifts = torch.tensor([0,2,4,6], dtype=torch.uint8, device=device)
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
            if prefix.dtype != torch.uint8 or prefix.shape[1:] != (layers, self.packed):
                raise ValueError("Incompatible Develop prefix")
            counts, support = restore_votes(prefix, layers)
            self.state.copy_(counts)
            self.support.copy_(support)
        self.stage = torch.zeros((layers, self.capacity, 2*layers+3), device=device, dtype=torch.int8)
        self.pages = []
        self.written = 0

    def begin(self, y):
        if y.ndim != 3 or y.shape[0] != 1 or y.device != self.state.device:
            raise ValueError("Develop history requires one sequence on a single device")
        n = y.shape[1]
        if not 0 < n <= self.capacity:
            raise ValueError("Develop forward exceeds its verification window")
        self.lower = self.state.new_zeros((n, self.layers))

    def step(self, index, old, last, x, y):
        n = y.shape[1]
        depth = index+1
        state = self.state[index, :depth]
        if (self.kernel is not None and n <= 8 and x.dtype == y.dtype == torch.bfloat16
                and old.dtype == last.dtype == torch.float32
                and all(t.is_contiguous() for t in (old,last,x,y))):
            return fused_step(self.kernel, old, last, x, y, state,
                              self.lower, self.stage[index])
        lower = self.lower[:, :depth]
        d, result, evidence, effects = compare_moves(old, last, x, y, state, lower)
        # The outside review sees the strategy across earlier blocks AND
        # their prefix through this position. No later row or self vote.
        # Prior committed contributions are carried once per earlier block.
        lower.add_(state + evidence.cumsum(0, dtype=torch.int32))
        self.stage[index, :n, :depth].copy_(evidence)
        self.stage[index, :n, self.layers:self.layers+3+depth].copy_(effects)
        return d, result

    def commit(self, n):
        if not 0 < n <= self.capacity:
            raise ValueError("Invalid verified Develop prefix")
        accepted = self.stage[:, :n]
        delta = accepted.sum(1, dtype=torch.int32)
        self.state.add_(delta[:, :self.layers])
        self.counts.add_(delta[:, self.layers:])
        votes = accepted[:, :, :self.layers]
        self.support.add_(votes.abs().sum(1, dtype=torch.int32))
        if self.park:
            if not self.pages or self.written + n > len(self.pages[-1]):
                if self.pages:
                    self.pages[-1] = self.pages[-1][:self.written]
                self.pages.append(self.stage.new_empty((self.capacity, self.layers, self.packed),
                                                       dtype=torch.uint8))
                self.written = 0
            codes = torch.nn.functional.pad(votes.to(torch.uint8) & 3,
                                            (0, 4*self.packed-self.layers))
            packed = (codes.view(self.layers, n, self.packed, 4) << self.shifts).sum(-1, dtype=torch.uint8)
            self.pages[-1][self.written:self.written+n].copy_(packed.transpose(0, 1))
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
            return torch.empty((0, self.layers, self.packed), dtype=torch.uint8)
        return torch.cat(chunks, dim=0)

    def stats(self):
        reverse, transfer, review = self.counts[:, :3].sum(0).tolist()
        def active(row):
            return {str(k+1):v for k,v in enumerate(row) if v}
        levels = {str(i+2):dict(evidence=active(row), changes=active(actions))
                  for i,(row,actions) in enumerate(zip(self.support.tolist(),self.counts[:,3:].tolist()))}
        return dict(operator="causal_transfer_v1", restored_positions=self.restored,
                    fused_bf16_available=self.kernel is not None, compiler_error=self.kernel_error,
                    committed_positions=self.cursor-self.restored,
                    reverse_choices=reverse, cross_layer_choices=transfer,
                    review_changed_choices=review, by_block=levels,
                    bytes_per_position=self.layers*self.packed)
