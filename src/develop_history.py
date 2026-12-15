"""Causal comparison of transport rules in the decoder's residual coordinates.

Each successive column evaluates how the previous choice was made. Only
the verifier commits evidence. A proposal from the current row may travel
up in depth, never back in time. No latency, token, logit or weight is saved.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch

from .scale_decision import compare_scales

_FORCE_BYTES = 8  # one FP64 magnitude per (position, block), shared across its levels


@dataclass
class OrderedVotes:
    """Ordered reduction of signed improvements. Zero is an abstention.

    For the nonzero sequence v_1 ... v_n keep S=sum(v), n, M=sum(i*v_i)
    and the last nonzero value. Concatenating A then B adds n_A*S_B to
    M_A+M_B. At equal total strength M compares the weighted positions.
    Only a second tie needs last. The prefix retains the individual values.
    """
    total: torch.Tensor
    support: torch.Tensor
    moment: torch.Tensor
    last: torch.Tensor

    @classmethod
    def zeros(cls, shape, device):
        t = torch.zeros(shape, dtype=torch.float64, device=device)
        return cls(t, torch.zeros_like(t, dtype=torch.int32), torch.zeros_like(t), torch.zeros_like(t))

    @classmethod
    def from_scores(cls, scores):
        # A supplied scalar is one observation, not |score| repetitions.
        value = scores.double()
        return cls(value, (value != 0).int(), value.clone(), value.clone())

    def __len__(self):
        return len(self.total)

    def __getitem__(self, key):
        return OrderedVotes(*(a[key] for a in self.tensors()))

    def tensors(self):
        return self.total, self.support, self.moment, self.last

    def read(self):
        return torch.where(self.total != 0, self.total,
                           torch.where(self.moment != 0, self.moment, self.last))

    def append_(self, other):
        # Concatenate summaries in block order, without sorting by sign.
        self.moment.add_(other.moment + self.support * other.total)
        self.last.copy_(torch.where(other.support != 0, other.last, self.last))
        self.total.add_(other.total)
        self.support.add_(other.support)

    def through(self, votes):
        """Inclusive prefixes along time. All paths use integer ranks."""
        v = votes.double()
        n = self.support + (v != 0).cumsum(0, dtype=torch.int32)
        # Seed the scan with the previously committed prefix. Adding it
        # after the scan changes rounding when the same input is split.
        m = torch.cat((self.moment.unsqueeze(0), n*v)).cumsum(0)[1:]
        s = torch.cat((self.total.unsqueeze(0), v)).cumsum(0)[1:]
        rank = torch.arange(1, len(v)+1, device=v.device).view(-1, *([1]*(v.ndim-1)))
        pos = torch.where(v != 0, rank, 0).cummax(0).values
        last = torch.where(pos != 0, v.gather(0, (pos-1).clamp_min_(0)), self.last)
        return OrderedVotes(s, n, m, last)

    def commit_(self, votes):
        """Only the verified part. Reduce all blocks and depths together."""
        if len(votes) == 1:
            v = votes[0].double()
            self.support.add_(v != 0)
            self.moment.add_(self.support*v)
            self.total.add_(v)
            self.last.copy_(torch.where(v != 0, v, self.last))
        elif len(votes):
            end = self.through(votes)[-1]
            for dst, src in zip(self.tensors(), end.tensors()):
                dst.copy_(src)


def _prior(history, votes):
    """Read the start of this chunk, then only earlier rows of it."""
    first = history.read().reshape(1)
    if len(votes) == 1:
        return first
    return torch.cat((first, history.through(votes[:-1]).read()))


def choose_rule(vote, past, lower):
    """Return the selected forecast and evidence for each level.

    The signed margin is the improvement of reverse over forward.
    Ties and uninformative samples abstain. A disagreement transfers
    the entire margin or its negative, never just the sign.
    A higher level only learns on disagreements. The current outcome is
    absent from every decision about this row, including the rule of rules.
    """
    if not isinstance(past, OrderedVotes):
        past = OrderedVotes.from_scores(past)
    selected, readings, pairs = compare_scales(
        vote, past, lower.unbind(-1), prior=_prior, select=torch.where, abstain=True)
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
        # The full improvement margin survives in the KV prefix. Avoid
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
    margin = iq - ip
    vote = torch.where(valid & torch.isfinite(margin) & (torch.maximum(ip, iq) > 0),
                       margin, 0.).reshape(-1)
    if not isinstance(past, OrderedVotes):
        past = OrderedVotes.from_scores(past)
    use_q, evidence, effects = choose_rule(vote, past, lower)
    # No implicit forward prediction at a cold start. Still learn from
    # this row for subsequent positions and deeper blocks.
    present = (vote != 0).int()
    earlier = present.cumsum(0, dtype=torch.int32) - present
    informed = (past.read()[0] != 0) | (lower[:, 0] != 0) | (earlier != 0)
    use_q = use_q.reshape(base.shape)
    forecast = torch.where(use_q, beta, alpha).float() * torch.where(use_q, old, last)
    improvement = torch.where(use_q, iq, ip)
    gain = ratio(improvement, 2 * base - improvement).float()
    scale = ratio(torch.where(use_q, beta * da, alpha * db), base)
    seam = forecast - d * scale.float()
    candidate = (y.float() + gain * seam).to(y.dtype)
    ok = informed.reshape(base.shape) & valid & (gain > 0) & torch.isfinite(candidate).all(-1, keepdim=True)
    return d, torch.where(ok, candidate, y), evidence, effects


def fused_step(kernel, old, last, x, y, state, lower, stage, strength):
    """Fused short-window BF16 execution on the caller's CUDA stream."""
    driver, function = kernel
    delta = torch.empty_like(y, dtype=torch.float32)
    result = torch.empty_like(y)
    args = [ctypes.c_void_p(t.data_ptr()) for t in
            (old, last, x, y, *state.tensors(), *lower.tensors(), stage, strength, delta, result)]
    args.extend(map(ctypes.c_int, (y.shape[1], y.shape[2], lower.total.shape[1], len(state))))
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    with torch.cuda.device(y.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(y.device).cuda_stream)
        error = driver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1,
                                      4 * 8 * len(state), stream, ptrs, None)
    if error:
        raise RuntimeError(f"Develop contact kernel failed, CUresult={error}")
    return delta, result


def restore_order(prefix, layers):
    """Bound temporary memory and preserve position across unpacking cuts."""
    packed = (layers+3)//4
    if prefix.dtype != torch.uint8 or prefix.ndim != 3 or prefix.shape[1:] != (layers, packed+_FORCE_BYTES):
        raise ValueError("Incompatible weighted Develop prefix; recompute this KV prefix")
    history = OrderedVotes.zeros((layers, layers), "cpu")
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    for chunk in prefix.split(max(1, (1 << 18)//(layers*layers))):
        chunk = chunk.cpu()
        bits = ((chunk[..., :packed].unsqueeze(-1) >> shifts) & 3).flatten(-2)[..., :layers]
        if ((bits == 2).any() or (bits.triu(1) != 0).any()
                or ((bits[..., 1:] != 0) & (bits[..., :-1] == 0)).any()):
            raise ValueError("Invalid Develop vote")
        # Clone even for a singleton: an offset into a byte row may be unaligned.
        strength = chunk[..., packed:].clone(memory_format=torch.contiguous_format).view(torch.float64)
        if (not torch.isfinite(strength).all() or (strength < 0).any()
                or ((bits[..., :1] != 0) != (strength > 0)).any()):
            raise ValueError("Invalid Develop strength")
        signed = (bits & 1).to(torch.int8) - (bits & 2).to(torch.int8)
        history.commit_(signed * strength)
    return history


def restore_votes(prefix, layers):
    history = restore_order(prefix, layers)
    return history.total, history.support


class DevelopHistory:
    """One sequence. Scratch is graph-stable, committed state is external.

    Only the accepted prefix is copied from scratch. Warmups, graph capture,
    retries and rejected speculative rows can never promote their own votes.
    Each new comparison requires a distinct earlier participant at the
    previous depth. Thus block i can witness at most i+1 levels. Reserve
    space for the whole causal cone. Every higher reading is the same
    margin, its negative, or zero. One magnitude plus two bits per level
    therefore preserves every observation, including fractional evidence.
    """
    def __init__(self, layers, capacity, device, *, prefix=None, park=False,
                 strategy_start=0, replay_from=None):
        self.layers = layers
        self.capacity = max(1, capacity)
        self.park = park
        self.prefix = prefix
        self.cached = 0 if prefix is None else len(prefix)
        self.cursor = self.cached
        self.strategy_start = int(strategy_start)
        if self.strategy_start < 0:
            raise ValueError("Negative Develop request boundary")
        # KV coordinates are absolute. The decision state belongs to this
        # request alone. A pause during historical prefill resumes that
        # temporary calculation only until the current message starts.
        self.replay_from = self.cached if replay_from is None else int(replay_from)
        if not 0 <= self.replay_from <= self.cached:
            raise ValueError("Invalid Develop replay boundary")
        first = self.replay_from if self.cached < self.strategy_start else self.strategy_start
        self.restored = max(0, self.cached - first)
        self.order = OrderedVotes.zeros((layers, layers), device)
        self.state = self.order.total
        self.counts = self.state.new_zeros((layers, 3+layers), dtype=torch.int32)
        self.support = self.order.support
        self.sign_bytes = (layers+3)//4
        self.packed = self.sign_bytes + _FORCE_BYTES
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
        if self.restored:
            restored = restore_order(prefix[first:], layers)
            for dst, src in zip(self.order.tensors(), restored.tensors()):
                dst.copy_(src)
        self.stage = torch.zeros((layers, self.capacity, 2*layers+3), device=device, dtype=torch.int8)
        self.strength = self.state.new_zeros((layers, self.capacity))
        self.pages = []
        self.written = 0

    def begin(self, y):
        if y.ndim != 3 or y.shape[0] != 1 or y.device != self.state.device:
            raise ValueError("Develop history requires one sequence on a single device")
        n = y.shape[1]
        if not 0 < n <= self.capacity:
            raise ValueError("Develop forward exceeds its verification window")
        self.peers = OrderedVotes.zeros((n, self.layers), self.state.device)
        self.lower = self.peers.total

    def step(self, index, old, last, x, y):
        n = y.shape[1]
        depth = index+1
        state = self.order[index, :depth]
        if (self.kernel is not None and n <= 8 and x.dtype == y.dtype == torch.bfloat16
                and old.dtype == last.dtype == torch.float32
                and all(t.is_contiguous() for t in (old,last,x,y))):
            return fused_step(self.kernel, old, last, x, y, state,
                              self.peers, self.stage[index], self.strength[index])
        lower = self.peers[:, :depth]
        d, result, evidence, effects = compare_moves(old, last, x, y, state, lower.read())
        # The outside review sees the strategy across earlier blocks AND
        # their prefix through this position. No later row or self vote.
        # Prior committed contributions are carried once per earlier block.
        lower.append_(state.through(evidence))
        self.strength[index, :n].copy_(evidence[:, 0].abs())
        self.stage[index, :n, :depth].copy_(evidence.sign())
        self.stage[index, :n, self.layers:self.layers+3+depth].copy_(effects)
        return d, result

    def commit(self, n):
        if not 0 < n <= self.capacity:
            raise ValueError("Invalid verified Develop prefix")
        if self.cursor < self.strategy_start < self.cursor+n:
            raise ValueError("Prefill crossed a Develop request boundary")
        accepted = self.stage[:, :n]
        self.counts.add_(accepted[:, :, self.layers:].sum(1, dtype=torch.int32))
        votes = accepted[:, :, :self.layers]
        strength = self.strength[:, :n]
        self.order.commit_((votes * strength.unsqueeze(-1)).transpose(0, 1))
        if self.park:
            if not self.pages or self.written + n > len(self.pages[-1]):
                if self.pages:
                    self.pages[-1] = self.pages[-1][:self.written]
                self.pages.append(self.stage.new_empty((self.capacity, self.layers, self.packed),
                                                       dtype=torch.uint8))
                self.written = 0
            codes = torch.nn.functional.pad(votes.to(torch.uint8) & 3,
                                            (0, 4*self.sign_bytes-self.layers))
            packed = (codes.view(self.layers, n, self.sign_bytes, 4) << self.shifts).sum(-1, dtype=torch.uint8)
            target = self.pages[-1][self.written:self.written+n].transpose(0, 1)
            target[..., :self.sign_bytes].copy_(packed)
            target[..., self.sign_bytes:].copy_(strength.unsqueeze(-1).view(torch.uint8))
            self.written += n
        self.cursor += n
        if self.cursor == self.strategy_start:
            # Leave the archived observations paired with KV, but never
            # let replay of an old question vote in the new one. In-place
            # clearing also preserves the arrays bound by the CUDA path.
            for value in self.order.tensors():
                value.zero_()
            self.counts.zero_()
            self.stage.zero_()
            self.strength.zero_()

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
        # A snapshot of resolutions at the sealed boundary, not a count
        # of how often a token or hidden row was changed.
        balanced = torch.where(self.state == 0, self.order.read().sign().int(), 0).tolist()
        def active(row):
            return {str(k+1):v for k,v in enumerate(row) if v}
        levels = {str(i+2):dict(evidence=active(row), changes=active(actions),
                               ordered_ties=active(balanced[i]))
                  for i,(row,actions) in enumerate(zip(self.support.tolist(),self.counts[:,3:].tolist()))}
        return dict(operator="weighted_transfer_v3", restored_positions=self.restored,
                    fused_bf16_available=self.kernel is not None, compiler_error=self.kernel_error,
                    committed_positions=self.cursor-self.cached,
                    cached_positions=self.cached, strategy_start=self.strategy_start,
                    active_positions=max(0,self.cursor-self.strategy_start),
                    reverse_choices=reverse, cross_layer_choices=transfer,
                    review_changed_choices=review, by_block=levels,
                    bytes_per_position=self.layers*self.packed)
