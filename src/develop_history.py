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
    mass: torch.Tensor
    mass_moment: torch.Tensor

    @classmethod
    def zeros(cls, shape, device):
        t = torch.zeros(shape, dtype=torch.float64, device=device)
        return cls(t, torch.zeros_like(t, dtype=torch.int32), torch.zeros_like(t), torch.zeros_like(t),
                   torch.zeros_like(t), torch.zeros_like(t))

    @classmethod
    def from_scores(cls, scores):
        # A supplied scalar is one observation, not |score| repetitions.
        value = scores.double()
        return cls(value, (value != 0).int(), value.clone(), value.clone(), value.abs(), value.abs())

    def __len__(self):
        return len(self.total)

    def __getitem__(self, key):
        return OrderedVotes(*(a[key] for a in self.tensors()))

    def tensors(self):
        return self.total, self.support, self.moment, self.last, self.mass, self.mass_moment

    def read(self):
        return torch.where(self.total != 0, self.total,
                           torch.where(self.moment != 0, self.moment, self.last))

    def authority(self):
        """Fraction left after opposition, in the units of the deciding comparison.

        Order only breaks an exact tie. The last witness, when needed, is
        one contribution to the entire mass. This is not a probability.
        """
        scale = torch.where((self.total == 0) & (self.moment != 0), self.mass_moment, self.mass)
        value = self.read().abs()
        valid = (value > 0) & torch.isfinite(value) & torch.isfinite(scale)
        denominator = torch.where(valid, torch.maximum(value, scale), 1.)
        return torch.where(valid, value / denominator, 0.)

    def append_(self, other):
        # Concatenate summaries in block order, without sorting by sign.
        self.moment.add_(other.moment + self.support * other.total)
        self.mass_moment.add_(other.mass_moment + self.support * other.mass)
        self.mass.add_(other.mass)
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
        mass = torch.cat((self.mass.unsqueeze(0), v.abs())).cumsum(0)[1:]
        mass_moment = torch.cat((self.mass_moment.unsqueeze(0), n*v.abs())).cumsum(0)[1:]
        return OrderedVotes(s, n, m, last, mass, mass_moment)

    def commit_(self, votes):
        """Only the verified part. Reduce all blocks and depths together."""
        if len(votes) == 1:
            v = votes[0].double()
            self.support.add_(v != 0)
            self.moment.add_(self.support*v)
            self.total.add_(v)
            self.mass.add_(v.abs())
            self.mass_moment.add_(self.support*v.abs())
            self.last.copy_(torch.where(v != 0, v, self.last))
        elif len(votes):
            end = self.through(votes)[-1]
            for dst, src in zip(self.tensors(), end.tensors()):
                dst.copy_(src)


def _prior(history, votes):
    """Read the start of this chunk, then only earlier rows of it."""
    if len(votes) == 1:
        return history.read().reshape(1), history.authority().reshape(1)
    earlier = history.through(votes[:-1])
    return (torch.cat((history.read().reshape(1), earlier.read())),
            torch.cat((history.authority().reshape(1), earlier.authority())))


def _transfer(pairs, priors, peers, peer_force):
    """Trace two possible actions through the same adjacent comparisons.

    A review cannot make its chosen source stronger. Use the limiting
    fraction on the selected path. Neither add correlated observations
    nor multiply them as if each level made an independent measurement.
    Once both routes lead to one action, further reviews have no standing.
    """
    live = torch.ones_like(pairs[0][0], dtype=torch.bool)
    force = left = right = torch.ones_like(priors[0][1])
    for i, ((own, other, _), (count, local)) in enumerate(zip(pairs, priors)):
        peer = peers[i] if i < len(peers) else torch.zeros_like(count)
        outside = peer_force[i] if i < len(peers) else torch.zeros_like(local)
        here = torch.where(count != 0, local, outside)
        there = torch.where(peer != 0, outside, local)
        a = torch.minimum(here, torch.where(own, right, left))
        b = torch.minimum(there, torch.where(other, right, left))
        if i:
            live = live & ((count != 0) | (peer != 0))
        left, right = torch.where(live, a, force), torch.where(live, b, force)
        force = torch.where(count != 0, left, right)
        live = live & (own != other)
    return force


def return_to_centres(selected, pairs, priors, peers, root, trace):
    """Read the winning path in the native coordinates of each local centre.

    At depth zero the alternatives are two directions. At the next depth
    they are two sources of that choice. Passing the final sign unchanged
    to every ancestor would silently reverse a swapped pair. A parent
    may restrict the correction but cannot reopen an already closed fork.
    """
    live = torch.ones_like(selected)
    orientation = selected
    bound = torch.ones_like(priors[0][0])
    for k, ((own, other, _), (past, _)) in enumerate(zip(pairs, priors)):
        known = past != 0
        if k < len(peers):
            known = known | (peers[k] != 0)
        live = live & known
        ref = root[k]
        agree = (ref > 0) == orientation
        # Missing base evidence cannot authorize a move. An unobserved
        # higher comparison has no independent veto or extra vote.
        cap = torch.where(ref == 0, float(k > 0), torch.where(agree, ref.abs(), 0.))
        bound = torch.where(live, torch.minimum(bound, cap), bound)
        trace[:, k].copy_(torch.where(live, torch.where(ref == 0, 2, torch.where(agree, 1, -1)), 0))
        orientation = orientation == other
        live = live & (own != other)
    return bound


def choose_rule(vote, past, lower, *, return_force=False, root=None, trace=None):
    """Return the selected forecast and evidence for each level.

    The signed margin is the improvement of reverse over forward.
    Ties and uninformative samples abstain. A disagreement transfers
    the entire margin or its negative, never just the sign.
    A higher level only learns on disagreements. The current outcome is
    absent from every decision about this row, including the rule of rules.
    """
    if not isinstance(past, OrderedVotes):
        past = OrderedVotes.from_scores(past)
    if not isinstance(lower, OrderedVotes):
        lower = OrderedVotes.from_scores(lower)
    priors = []

    def prior(history, votes):
        reading = _prior(history, votes)
        priors.append(reading)
        return reading[0]

    peers = lower.read().unbind(-1)
    selected, readings, pairs = compare_scales(
        vote, past, peers, prior=prior, select=torch.where, abstain=True)
    evidence = torch.stack(readings, -1)
    decisions = torch.stack([p[2] for p in pairs], -1)
    changed = torch.cat(((decisions[:, :1] != pairs[0][0][:, None]),
                         decisions[:, 1:] != decisions[:, :-1]), dim=1)
    effects = torch.cat((selected[:, None], (selected != pairs[0][0])[:, None],
                         (selected != decisions[:, min(1, len(pairs)-1)])[:, None],
                         changed), dim=1)
    if return_force:
        force = (_transfer(pairs, priors, peers, lower.authority().unbind(-1))
                 if root is None else return_to_centres(selected, pairs, priors, peers, root, trace))
        return selected, evidence, effects, force
    return selected, evidence, effects


def compare_moves(old, last, x, y, past, lower, *, bounded_transfer=False, transfer_out=None,
                  root=None, trace=None, observe_only=False):
    """Compare the two directed contacts of the same pair of movements.

    The two alternatives are sealed from a,b alone. Evaluate both on the
    native d of this block, *before* adding a transverse component to y.
    No agreement can override the current no-movement baseline.
    """
    def dot(a, b):
        # The full improvement margin survives in the KV prefix. Avoid
        # subtracting nearly equal FP32 norms of high-dimensional rows.
        product = a.double() * b
        if not product.is_cuda:
            return product.sum(-1, keepdim=True)
        # Mirror develop_sum: 256 lanes in stride order, eight warp
        # reductions and one final 8-way reduction. A generic torch.sum
        # can change the archived FP64 margin even for identical BF16 rows.
        pad = -product.size(-1) % 256
        if pad:
            product = torch.nn.functional.pad(product, (0, pad))
        rows = product.unflatten(-1, (-1, 256)).unbind(-2)
        lanes = rows[0]
        for part in rows[1:]:
            lanes = lanes + part
        lanes = lanes.unflatten(-1, (8, 32))
        for _ in range(5):
            left, right = lanes.chunk(2, -1)
            lanes = left + right
        lanes = lanes.squeeze(-1)
        for _ in range(3):
            left, right = lanes.chunk(2, -1)
            lanes = left + right
        return lanes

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
    if not isinstance(lower, OrderedVotes):
        lower = OrderedVotes.from_scores(lower)
    use_q, evidence, effects, force = choose_rule(vote, past, lower, return_force=True,
                                                 root=root, trace=trace)
    if observe_only:
        if transfer_out is not None:
            transfer_out.copy_(force)
        return d, y, evidence, effects
    # No implicit forward prediction at a cold start. Still learn from
    # this row for subsequent positions and deeper blocks.
    present = (vote != 0).int()
    earlier = present.cumsum(0, dtype=torch.int32) - present
    informed = (past.read()[0] != 0) | (lower.read()[:, 0] != 0) | (earlier != 0)
    use_q = use_q.reshape(base.shape)
    forecast = torch.where(use_q, beta, alpha).float() * torch.where(use_q, old, last)
    improvement = torch.where(use_q, iq, ip)
    gain = ratio(improvement, 2 * base - improvement)
    if bounded_transfer or root is not None:
        gain = gain * force.reshape(base.shape)
    gain = gain.float()
    if transfer_out is not None:
        transfer_out.copy_(force)
    scale = ratio(torch.where(use_q, beta * da, alpha * db), base)
    seam = forecast - d * scale.float()
    candidate = (y.float() + gain * seam).to(y.dtype)
    ok = informed.reshape(base.shape) & valid & (gain > 0) & torch.isfinite(candidate).all(-1, keepdim=True)
    return d, torch.where(ok, candidate, y), evidence, effects


def fused_step(kernel, old, last, x, y, state, lower, stage, strength, transfer, bounded_transfer,
               root=None, trace=None, observe_only=False):
    """Fused short-window BF16 execution on the caller's CUDA stream."""
    driver, function = kernel
    delta = torch.empty_like(y, dtype=torch.float32)
    result = None if observe_only else torch.empty_like(y)
    args = [ctypes.c_void_p(t.data_ptr()) for t in
            (old, last, x, y, *state.tensors(), *lower.tensors(), stage, strength, transfer, delta)]
    args.extend(ctypes.c_void_p(t.data_ptr() if t is not None else 0) for t in (result, root, trace))
    args.extend(map(ctypes.c_int, (y.shape[1], y.shape[2], lower.total.shape[1], len(state), int(bounded_transfer))))
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    with torch.cuda.device(y.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(y.device).cuda_stream)
        error = driver.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1,
                                      6 * 8 * len(state), stream, ptrs, None)
    if error:
        raise RuntimeError(f"Develop contact kernel failed, CUresult={error}")
    return delta, y if observe_only else result


def restore_order(prefix, layers, *, history=None):
    """Bound temporary memory and preserve position across unpacking cuts."""
    packed = (layers+3)//4
    if prefix.dtype != torch.uint8 or prefix.ndim != 3 or prefix.shape[1:] != (layers, packed+_FORCE_BYTES):
        raise ValueError("Incompatible weighted Develop prefix; recompute this KV prefix")
    if history is None:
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
    therefore preserves every observation, including fractional evidence,
    in v3-v5. Shared centres instead retain each distinct measured advantage.
    """
    def __init__(self, layers, capacity, device, *, prefix=None, park=False,
                 strategy_start=0, replay_from=None, bounded_transfer=False,
                 rooted=False, user_span=None, shared=False, coupled=False, linked=False, scoped=False):
        if linked and not coupled:
            raise ValueError("Linked sources require coupled centres")
        if scoped and not linked:
            raise ValueError("Scoped contacts require linked sources")
        self.observe_only = False
        self.scoped = scoped
        self.scope = None
        self.linked = linked
        self.source_calls = self.source_skips = 0
        self.precise_outputs = 0
        if coupled and not shared:
            raise ValueError("Coupled contacts require shared centres")
        self.layers = layers
        self.bounded_transfer = bounded_transfer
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
        summary = OrderedVotes
        if shared:
            from .shared_centre import Fit, SharedCentres
            summary = Fit
        self.shared = SharedCentres(layers, self.capacity, device, coupled=coupled, linked=linked, scoped=scoped) if shared else None
        shape = (layers, self.shared.width if shared else layers)
        self.order = summary.zeros(shape, device)
        self.state = self.order.total
        self.counts = self.state.new_zeros((layers, 3+layers), dtype=torch.int32)
        self.support = self.order.support
        self.sign_bytes = (layers+3)//4
        self.packed = self.sign_bytes + _FORCE_BYTES
        self.shifts = torch.tensor([0,2,4,6], dtype=torch.uint8, device=device)
        self.kernel = None
        self.kernel_error = None
        restore = restore_order
        if shared:
            if not rooted or bounded_transfer:
                raise ValueError("Shared Develop requires the rooted operator")
            self.packed = 1 + 17 * self.shared.width
            restore = self.shared.restore
            if prefix is not None:
                # restore() validates the active suffix. The other KV rows
                # remain in attention even if their votes are out of scope.
                self.shared.check_operator(prefix[:first], layers)
        elif self.state.is_cuda:
            # Resolve before capture. An unavailable compiler leaves the
            # identical tensor implementation available. Never retry a launch.
            try:
                from .mirror_equality_nvrtc import get_mirror_kernels
                driver, functions = get_mirror_kernels(self.state.device)
                self.kernel = driver, functions[b"develop_contact_bf16"]
            except (OSError, ImportError, RuntimeError) as exc:
                self.kernel_error = type(exc).__name__
        if self.restored:
            restored = restore(prefix[first:], layers)
            for dst, src in zip(self.order.tensors(), restored.tensors()):
                dst.copy_(src)
        self.stage = torch.zeros((layers, self.capacity, 2*layers+3), device=device, dtype=torch.int8)
        self.strength = self.state.new_zeros((layers, self.capacity))
        self.transfer = torch.zeros_like(self.strength)
        self.transfer_totals = self.state.new_zeros(3)
        self.rooted = rooted
        self.user_span = user_span if rooted else None
        self.root = self.trace = None
        self.reference = self.prior = None
        self.transition_reference = None
        self.successor_moments = None
        self.reciprocal = False
        self.peer_digest = None
        self.premises = getattr(self.user_span, "inherited", ())
        if coupled and getattr(self.user_span, "dialogue", None) is not None:
            self.premises = self.user_span.addressed_ranges()
        self.prior_positions = self.next_premise = 0
        if rooted:
            # One immutable address per (block, review), independent of
            # decode length. The mutable order never writes this table.
            self.root = torch.zeros_like(self.state)
            self.reference = self.root
            self.trace = torch.zeros((layers, self.capacity, shape[1]), device=device, dtype=torch.int8)
            self.contacts = torch.zeros((3, *shape), device=device, dtype=torch.int64)
            self.root_positions = 0
            self.root_order = summary.zeros(shape, device)
            if user_span is not None:
                a, b = user_span.start, user_span.end
                if not 0 <= a < b:
                    raise ValueError("Invalid user evidence interval")
                if self.premises:
                    end = 0
                    for lo, hi in self.premises:
                        if not end <= lo < hi <= a:
                            raise ValueError("Invalid inherited evidence interval")
                        end = hi
                    self.prior = summary.zeros(shape, device)
                    self.reference = torch.zeros_like(self.state)
                    if self.cached:
                        restored = summary.zeros(shape, "cpu")
                        for lo, hi in self._parts(0, self.cached):
                            restore(prefix[lo:hi], layers, history=restored)
                        for dst, src in zip(self.prior.tensors(), restored.tensors()):
                            dst.copy_(src)
                if self.cached > a:
                    part = prefix[a:min(self.cached, b)]
                    saved = restore(part, layers)
                    for dst, src in zip(self.root_order.tensors(), saved.tensors()):
                        dst.copy_(src)
                    self.root_positions = len(part)
                if self.cached >= b:
                    self._seal_root()
        self.pages = []
        self.written = 0
        self.observer = None

    def _parts(self, start, stop):
        """Intersect ordered source intervals with a *committed* KV slice."""
        while self.next_premise < len(self.premises):
            a, b = self.premises[self.next_premise]
            if a >= stop:
                return
            lo, hi = max(a, start), min(b, stop)
            self.prior_positions += hi-lo
            yield lo-start, hi-start
            if b > stop:
                return
            self.next_premise += 1

    def enable_transitions(self, *, successors=False, retain=False, reciprocal=False):
        """Preserve conditional continuations at the user boundary of a fresh direct read."""
        if (not self.scoped or self.shared is None or self.user_span is None
                or self.cursor or self.park or self.prefix is not None
                or self.transition_reference is not None):
            raise ValueError("Transition return requires a fresh scoped request")
        if retain and not successors:
            raise ValueError("Retaining a supported return requires successor constraints")
        if reciprocal and not successors:
            raise ValueError("Peer return requires disjoint successor groups")
        self.reciprocal = reciprocal
        self.shared.retain = retain
        self.transition_reference = self.root.new_zeros((*self.root.shape, 5))
        if successors:
            self.successor_moments = self.root.new_zeros((*self.root.shape, 4, 4, 2))

    def _seal_root(self):
        if self.root_positions != self.user_span.end-self.user_span.start:
            raise ValueError("Incomplete user evidence")
        self.root.copy_(self.root_order.read().sign() * self.root_order.authority())
        if self.prior is not None:
            if self.prior_positions != sum(b-a for a, b in self.premises):
                raise ValueError("Incomplete inherited evidence")
            # The older reading can only limit an already supported move.
            # No new direction, no boosted authority, no historic veto over
            # the new user. Neither add nor multiply correlated observations.
            past = self.prior.read().sign() * self.prior.authority()
            limit = (past * self.root > 0) & (past.abs() < self.root.abs())
            self.reference.copy_(torch.where(limit, past, self.root))
        table = self.transition_reference
        if table is not None:
            # Row 0 is the pooled fallback from v12. Rows 1..4 are
            # continuations actually measured in THIS user span at the
            # same ordered pair. A measured zero is a real constraint.
            cov, power = self.root_order.conditional.unbind(-1)
            observed = power > 0
            branch = (cov / torch.where(observed, power, 1.)).clamp(-1., 1.)
            if self.prior is not None:
                # No fabricated transition between disjoint source spans.
                inherited = past.unsqueeze(-1)
                limit = (branch * inherited > 0) & (inherited.abs() < branch.abs())
                branch = torch.where(limit, inherited, branch)
            pooled = self.reference.unsqueeze(-1)
            table[..., 0].copy_(self.reference)
            table[..., 1:].copy_(torch.where(observed, branch, pooled))
            if self.successor_moments is not None:
                from .shared_centre import successor_return
                # Seal once. A later token can select a predecessor but
                # cannot retroactively edit the evidence in this table.
                rows = table[..., 1:]
                rows.copy_(successor_return(rows, self.successor_moments))
                if self.reciprocal:
                    from .peer_return import review
                    result = review(rows, self.successor_moments, cuda=self.shared.cuda is not None)
                    rows.copy_(result.value)
                    self.peer_digest = (result.backend, result.counts)

    def limit_prefill(self, limit):
        if self.cursor < self.strategy_start:
            limit = min(limit, self.strategy_start-self.cursor)
        if self.user_span is not None and self.cursor < self.user_span.end:
            limit = min(limit, self.user_span.end-self.cursor)
        if self.scope is not None and self.cursor < self.scope.stop:
            limit = min(limit, self.scope.stop-self.cursor)
        return limit

    def returning(self):
        return self.rooted and (self.user_span is None or self.cursor >= self.user_span.end)

    def begin(self, y):
        if y.ndim != 3 or y.shape[0] != 1 or y.device != self.state.device:
            raise ValueError("Develop history requires one sequence on a single device")
        n = y.shape[1]
        if not 0 < n <= self.capacity:
            raise ValueError("Develop forward exceeds its verification window")
        if self.shared is not None:
            self.shared.begin()
            return
        self.peers = OrderedVotes.zeros((n, self.layers), self.state.device)
        self.lower = self.peers.total

    def step(self, index, old, last, x, y):
        n = y.shape[1]
        depth = index+1
        state = self.order.select(index) if self.shared is not None else self.order[index, :depth]
        root = self.reference[index, :depth] if self.returning() else None
        if root is not None and self.transition_reference is not None:
            root = self.transition_reference[index]
        trace = self.trace[index, :n] if root is not None else None
        if self.shared is not None:
            # The legacy fused comparison cancels identical choices and
            # cannot represent several distinct magnitudes. The shared
            # operator has its own CUDA path and tensor fallback.
            return self.shared.step(index, old, last, x, y, state, root, trace,
                                    self.stage[index, :, self.layers:], self.transfer[index])
        # Splitting at the end of user content otherwise dispatches a full
        # tensor comparison tree for even a short template tail. The fused
        # scan uses O(depth) shared memory independent of the row count.
        if (self.kernel is not None and n <= (128 if self.rooted or self.observe_only else 8)
                and x.dtype == y.dtype == torch.bfloat16
                and old.dtype == last.dtype == torch.float32
                and all(t.is_contiguous() for t in (old,last,x,y))):
            return fused_step(self.kernel, old, last, x, y, state,
                              self.peers, self.stage[index], self.strength[index],
                              self.transfer[index], self.bounded_transfer, root, trace, self.observe_only)
        lower = self.peers[:, :depth]
        d, result, evidence, effects = compare_moves(
            old, last, x, y, state, lower, bounded_transfer=self.bounded_transfer,
            transfer_out=self.transfer[index, :n], root=root, trace=trace, observe_only=self.observe_only)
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
        if self.user_span is not None and self.cursor < self.user_span.end < self.cursor+n:
            raise ValueError("Prefill crossed the user evidence boundary")
        accepted = self.stage[:, :n]
        if self.observe_only:
            signed = (accepted[:, :, :self.layers] * self.strength[:, :n, None]).transpose(0, 1)
            self.observer.accepted(self.cursor, signed)
            self.order.commit_(signed)
            self.cursor += n
            return
        self.counts.add_(accepted[:, :, self.layers:].sum(1, dtype=torch.int32))
        fractions = self.transfer[:, :n]
        informed = fractions > 0
        self.transfer_totals.add_(torch.stack((informed.sum(), (informed & (fractions < 1)).sum(),
                                               fractions.sum())))
        votes = accepted[:, :, :self.layers]
        strength = self.strength[:, :n]
        signed = (self.shared.signed(n) if self.shared is not None else
                  (votes * strength.unsqueeze(-1)).transpose(0, 1))
        if self.observer is not None:
            self.observer.accepted(self.cursor, signed)
        self.order.commit_(signed)
        if self.returning():
            # Commit the same verifier prefix as KV, never graph warmups,
            # speculative rejects, or scratch rows from an interrupted pass.
            walked = self.trace[:, :n]
            for dst, code in zip(self.contacts, (1, -1, 2)):
                dst.add_((walked == code).sum(1))
        elif self.user_span is not None:
            if self.prior is not None:
                for lo, hi in self._parts(self.cursor, self.cursor+n):
                    self.prior.commit_(signed[lo:hi])
            start = max(0, self.user_span.start-self.cursor)
            if start < n:
                if self.successor_moments is not None:
                    from .shared_centre import collect_successors_
                    collect_successors_(self.successor_moments, self.root_order.previous,
                                        signed[start:])
                self.root_order.commit_(signed[start:])
                self.root_positions += n-start
            if self.cursor+n == self.user_span.end:
                self._seal_root()
        if self.park:
            if not self.pages or self.written + n > len(self.pages[-1]):
                if self.pages:
                    self.pages[-1] = self.pages[-1][:self.written]
                self.pages.append(self.stage.new_empty((self.capacity, self.layers, self.packed),
                                                       dtype=torch.uint8))
                self.written = 0
            target = self.pages[-1][self.written:self.written+n].transpose(0, 1)
            if self.shared is not None:
                self.shared.encode(target, n)
            else:
                codes = torch.nn.functional.pad(votes.to(torch.uint8) & 3,
                                                (0, 4*self.sign_bytes-self.layers))
                packed = (codes.view(self.layers, n, self.sign_bytes, 4) << self.shifts).sum(-1, dtype=torch.uint8)
                target[..., :self.sign_bytes].copy_(packed)
                target[..., self.sign_bytes:].copy_(strength.unsqueeze(-1).view(torch.uint8))
            self.written += n
        if self.scope is not None:
            self.scope.commit(self.cursor, n)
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
            self.transfer.zero_()
            self.transfer_totals.zero_()
            if self.shared is not None:
                self.shared.scores.zero_()
                self.shared.begin()
            if self.rooted:
                self.contacts.zero_()
                self.trace.zero_()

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
        informed, partial, total = self.transfer_totals.tolist()
        root_stats = {}
        if self.rooted:
            per_level = self.contacts.sum(1).tolist()
            per_block = self.contacts.sum(2).tolist()
            scope = getattr(self.user_span, "dialogue", None)
            if scope is not None:
                root_stats["dialogue"] = dict(
                    **scope.counts(), inherited_positions=self.prior_positions,
                    mapping="verified" if self.premises else
                            "unresolved" if scope.inherited else "none",
                    limited_contacts=int((self.reference != self.root).sum().item())
                                     if self.prior is not None else 0)
                if self.shared is not None and self.shared.coupled:
                    root_stats["dialogue"].update(
                        addressed=scope.addressed is not None,
                        constraint_sources=len(self.premises))
            root_stats["user_return"] = dict(
                status="unresolved" if self.user_span is None else
                       "sealed" if self.returning() else "collecting",
                user_positions=self.root_positions, fixed_contacts=int(self.root.count_nonzero().item()),
                by_level={key: active(row) for key,row in zip(("agree","oppose","unknown"), per_level)},
                by_block={key: {str(i+2):v for i,v in enumerate(row) if v}
                          for key,row in zip(("agree","oppose","unknown"), per_block)})
        if self.shared is not None:
            from .shared_centre import OUTCOMES
            for row in levels.values():
                row["joint_actions"] = row.pop("changes")
                row.pop("ordered_ties")
            counts, probabilities = self.order.continuation()
            # No aggregate across different blocks. A probability concerns
            # the next local outcome only, never the probability of a token.
            for row, states, samples, probs in zip(levels.values(), self.order.previous.tolist(),
                                                    counts.tolist(), probabilities.tolist()):
                row["continuations"] = {
                    str(k+1): dict(after=OUTCOMES[state-1], samples=sum(samples[k]),
                                   frequencies=dict(zip(OUTCOMES, probs[k])) if sum(samples[k]) else None)
                    for k,state in enumerate(states) if state}
            actions = dict(changed_rows=reverse, max_contact_depth=self.shared.width,
                           shared_cuda=self.shared.cuda is not None,
                           shared_cuda_dispatches=self.shared.cuda_dispatches,
                           shared_cuda_error=self.shared.cuda_error)
        else:
            actions = dict(reverse_choices=reverse, cross_layer_choices=transfer,
                           review_changed_choices=review)
        if self.linked:
            plan = getattr(self.user_span, "source", None)
            root_stats["source_return"] = dict(
                state=plan.state if plan else "inactive", records=plan.records if plan else 0,
                admissible=plan.admissible if plan else 0, selectors=plan.selectors if plan else (),
                excluded=len(plan.blocked) if plan else 0, applied=self.source_calls, skipped=self.source_skips)
        if self.scope is not None:
            root_stats["source_return"]["lifetime"] = self.scope.stats()
            root_stats["source_return"]["echoes"] = plan.echoes
            # EOS may be emitted without a further read of that token.
            root_stats["source_return"]["lifetime"]["boundary"] = "last_committed_input"
        view = getattr(self, "conditional", None)
        event = getattr(self, "event_reading", None)
        if event is not None:
            root_stats["source_return"]["event"] = event
        if view is not None:
            root_stats["source_return"]["conditional"] = view.stats()
        if self.transition_reference is not None:
            table = self.transition_reference
            pooled, branch = table[..., :1], table[..., 1:]
            root_stats["transition_root"] = dict(
                measured=int((self.root_order.conditional[..., 1] > 0).sum().item()),
                changed=int((pooled != branch).sum().item()),
                reversed=int((pooled * branch < 0).sum().item()),
                exposed=int(((pooled == 0) & (branch != 0)).sum().item()),
                table_bytes=table.numel()*table.element_size())
        if self.successor_moments is not None:
            cov, power = self.successor_moments.unbind(-1)
            count = (power > 0).sum(-1)
            root_stats["successors"] = dict(
                supported=int(count.sum().item()), multiple=int((count > 1).sum().item()),
                opposed=int((((cov > 0) & (power > 0)).any(-1)
                              & ((cov < 0) & (power > 0)).any(-1)).sum().item()),
                bytes=self.successor_moments.numel()*self.successor_moments.element_size())
        if self.precise_outputs:
            root_stats["precise_outputs"] = self.precise_outputs
        report = dict(operator="role_centre_v25" if (getattr(view, "role_mode", None)
                                                   and view.path_used and view.contact_used) else
                    "grounded_centre_v24" if (getattr(view, "hypotheses", 0)
                                                       and view.path_used and view.contact_used) else
                    "directed_centre_v23" if (getattr(view, "directed_pairs", 0)
                                                       and view.path_used and view.contact_used) else
                    "common_centre_v22" if (getattr(view, "common_review", False)
                                                       and view.path_used and view.contact_used) else
                    "contact_centre_v21" if (getattr(view, "review_pairs", None) is not None
                                                       and view.path_used and view.contact_used) else
                    "adjacent_centre_v20" if (getattr(view, "adjacent", False)
                                                       and view.path_used and view.contact_used) else
                    "endpoint_centre_v19" if (getattr(view, "endpoint_count", 0)
                                                       and view.path_used) else
                    "precise_centre_v18" if self.precise_outputs else
                    "retained_centre_v17" if self.shared is not None and self.shared.retain else
                    "witness_centre_v16" if getattr(view, "contact_used", False) else
                    "path_centre_v15" if getattr(view, "path_used", False) else
                    "successor_centre_v14" if self.successor_moments is not None else
                    "transition_centre_v13" if self.transition_reference is not None else
                    "event_centre_v12" if event is not None and view is not None and view.calls else
                    "review_centre_v11" if view is not None and view.calls and view.review is not None else
                    "conditional_centre_v10" if view is not None and view.calls else
                    "scoped_centre_v9" if self.scoped else
                    "linked_centre_v8" if self.linked else
                    "coupled_centre_v7" if self.shared is not None and self.shared.coupled else
                    "shared_centre_v6" if self.shared is not None else
                    "root_return_v5" if self.rooted else
                    "bounded_transfer_v4" if self.bounded_transfer else "weighted_transfer_v3",
                    **root_stats,
                    restored_positions=self.restored,
                    informed_rows=int(informed), contested_rows=int(partial),
                    mean_authority=total / informed if informed else None,
                    fused_bf16_available=self.kernel is not None, compiler_error=self.kernel_error,
                    committed_positions=self.cursor-self.cached,
                    cached_positions=self.cached, strategy_start=self.strategy_start,
                    active_positions=max(0,self.cursor-self.strategy_start),
                    **actions, by_block=levels,
                    bytes_per_position=self.layers*self.packed)
        if self.peer_digest is not None:
            from .peer_return import summary
            report["peer_return"] = dict(summary(self.peer_digest), base=report["operator"])
            report["operator"] = "reciprocal_centre_v26"
            if getattr(view, "decisions", 0):
                report["operator"] = getattr(view, "operator", None) or (
                    "evidence_centre_v28" if hasattr(view.request, "assessment")
                    else "provisional_centre_v27")
        return report
