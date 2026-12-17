"""Experimental ordered relations between disjoint spans of decoder movements.

A joint forecast is a hypothesis in residual coordinates. Two directional
predictions are evaluated on the SAME held-out movement. Their common outcome
becomes a condition of the next position. No classifier of text here.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import torch


# One joint observation per event, not two independent votes. 0 is missing.
OUTCOMES = ("neither", "older_only", "newer_only", "both")


class Fit(NamedTuple):
    """Statistics of one conditional regression per ordered span pair."""
    total: torch.Tensor
    energy: torch.Tensor
    support: torch.Tensor
    previous: torch.Tensor
    conditional: torch.Tensor
    transitions: torch.Tensor

    @classmethod
    def zeros(cls, shape, device):
        num = torch.zeros(shape, dtype=torch.float64, device=device)
        count = torch.zeros_like(num, dtype=torch.int32)
        return cls(num, torch.zeros_like(num), count, torch.zeros_like(count),
                   num.new_zeros((*shape, 4, 2)), count.new_zeros((*shape, 16)))

    def tensors(self):
        return tuple(self)

    def select(self, key):
        return Fit(*(t[key] for t in self))

    def read(self):
        return self.total

    def authority(self):
        return _ratio(self.total.abs(), self.energy).clamp_max(1.)

    def scan(self, observations):
        num, energy, outcome = observations.unbind(-1)
        def prefix(seed, increment):
            return torch.cat((seed.unsqueeze(0), increment)).cumsum(0)
        states = torch.cat((self.previous.unsqueeze(0), outcome.int()))
        labels = torch.arange(1, 5, device=num.device)
        match = states[:-1].unsqueeze(-1) == labels
        conditional = prefix(self.conditional, torch.where(
            match.unsqueeze(-1), observations[..., None, :2], 0.))
        return prefix(self.total, num), prefix(self.energy, energy), states, conditional

    def before(self, observations):
        # Exclude this row. Both scans include the already committed prefix.
        num, energy, states, conditional = self.scan(observations[:-1])
        # Given the last *observed* joint outcome, fit the next step to
        # earlier continuations of that outcome. Use the pooled estimate
        # when there is no measured transverse energy for this condition.
        index = (states.long() - 1).clamp_min(0).view(-1, 1, 1).expand(-1, 1, 2)
        cov, power = conditional.gather(1, index).squeeze(1).unbind(-1)
        specific = (states != 0) & (power > 0)
        return torch.where(specific, _ratio(cov, power), _ratio(num, energy)).clamp(-1., 1.)

    def commit_(self, observations):
        num, energy, states, conditional = self.scan(observations)
        before, after = states[:-1], states[1:]
        valid = (before > 0) & (after > 0)
        key = torch.where(valid, (before - 1)*4 + after - 1, 0)
        self.transitions.scatter_add_(-1, key.movedim(0, -1).long(), valid.movedim(0, -1).int())
        self.previous.copy_(states[-1])
        self.conditional.copy_(conditional[-1])
        self.total.copy_(num[-1])
        self.energy.copy_(energy[-1])
        self.support.add_((observations[..., 1] > 0).sum(0, dtype=torch.int32))

    def continuation(self):
        """One distribution for each pair of spans, given its most recent outcome."""
        table = self.transitions.unflatten(-1, (4, 4))
        index = (self.previous.long() - 1).clamp_min(0)[..., None, None]
        row = table.gather(-2, index.expand(*self.previous.shape, 1, 4)).squeeze(-2)
        row = torch.where(self.previous.unsqueeze(-1) > 0, row, 0)
        return row, _ratio(row.double(), row.sum(-1, keepdim=True))


def collect_successors_(target, previous, observations):
    """Append accepted user pairs, separately for each ordered span address.

    target[..., i, j, :] stores covariance and energy for i -> j. Missing
    observations break adjacency. No wrap from the last row to the first.
    """
    labels = torch.arange(1, 5, device=target.device)
    state = previous
    # Bound temporary masks independently of prompt length. Matrix product
    # sums over positions, not across layers, subtrees, or outcomes.
    for rows in observations.split(256):
        n = len(rows)
        if not n:
            continue
        values = rows.reshape(n, -1, 3).transpose(0, 1)
        after = values[..., 2]
        before = torch.cat((state.reshape(-1, 1), after[:, :-1]), dim=1)
        left = (before.unsqueeze(-1) == labels).to(target.dtype)
        right = torch.where(after[..., None, None] == labels[:, None],
                            values[..., None, :2], 0.)
        pairs = torch.bmm(left.transpose(1, 2), right.flatten(2))
        target.add_(pairs.reshape_as(target))
        state = after[:, -1]


def successor_return(candidate, moments):
    """Closest measured constraint with no loss increase for any seen exit.

    For one group the excess squared error is power*w*w - 2*cov*w.
    A zero cov with positive power binds. No transverse energy gives no
    constraint. An observed failure is still a possible exit. This bound
    describes the measured groups only, never an unseen token.
    """
    cov, power = moments.unbind(-1)
    measured = power > 0
    edge = 2. * (cov / torch.where(measured, power, 1.))
    # Division can round the closed endpoint outwards. Move one
    # representable value towards zero only when the evaluated loss
    # would increase. No fixed tolerance, including at measured zero.
    outside = measured & ((edge * power).abs() > 2. * cov.abs())
    edge = torch.where(outside, torch.nextafter(edge, torch.zeros_like(edge)), edge)
    pos = torch.where(measured, edge.clamp_min(0.), torch.inf).amin(-1)
    neg = torch.where(measured, edge.clamp_max(0.), -torch.inf).amax(-1)
    return torch.maximum(neg, torch.minimum(candidate, pos))


class Centre(NamedTuple):
    # Forecast and the authority carried by its active path. A native leaf
    # can be read as evidence but does not itself authorize a correction.
    forecast: torch.Tensor
    force: torch.Tensor
    contribution: torch.Tensor


def depth(index):
    """Merges to append the newest leaf and fold the remaining disjoint spans."""
    n = index + 2
    return (n & -n).bit_length() - 1 + n.bit_count() - 1


def _dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def _ratio(a, b):
    return a / torch.where(b > 0, b, 1.)


def proposals(older, newer, *, coupled=False):
    """Two original directed forecasts, plus a joint one, before seeing d.

    Anchor on the newer direction. Keep from the other prediction only
    what is transverse to that direction. These are displacements in the
    same coordinates, not a sum of Outcome and ObservedBehavior.
    """
    a, b = older.double(), newer.double()
    aa, bb, ab = _dot(a, a), _dot(b, b), _dot(a, b)
    alpha, beta = _ratio(ab, aa), _ratio(ab, bb)
    first, second = alpha * b, beta * a
    extra = beta * (a - beta * b)
    valid = (aa > 0) & (bb > 0) & torch.isfinite(aa + bb + ab.abs())
    # An observed turn has two zero projected gains, not a missing row.
    # Preserve the exact v6 semantics for existing snapshots.
    if not coupled:
        valid = valid & (ab != 0)
    # Collinear predictions may still have a joint outcome. Only their
    # transverse innovation vanishes.
    return first, second, extra, valid


def improvement(d, f):
    return _dot(2 * d - f, f)


def observe(d, candidates):
    """Sufficient statistics for min_w sum ||d - (p + w*extra)||².

    The anchor is defined by order, not chosen after seeing the answer.
    An absent direction and an observed zero covariance are distinct.
    """
    p, q, extra, valid = candidates
    cov = _dot(d.double() - p, extra)
    energy = _dot(extra, extra)
    # P projects onto the newer direction, Q onto the older. A shared
    # success remains a state with its own transitions, even for P == Q.
    gain_p, gain_q = improvement(d.double(), p), improvement(d.double(), q)
    outcome = 1 + (gain_q > 0).int() + 2 * (gain_p > 0).int()
    valid = valid & torch.isfinite(gain_p) & torch.isfinite(gain_q)
    values = torch.cat((cov, energy, outcome), dim=-1)
    ok = valid & torch.isfinite(values).all(-1, keepdim=True)
    return torch.where(ok, values, 0.).reshape(-1, 3)


def admissible_force(prior, bound, observed):
    """Constrained fit at the *open* contact, without committing a row.

    For f = p + sign(prior)*w*extra minimize ||d-f||^2 on [0, bound].
    The history, input root and adjacent children restrict what can move.
    The present native displacement restricts how far it can move. No
    future token, rejected draft, or already modified output is an input.
    The original two gains still enter history, including failures.
    """
    cov, energy, outcome = observed.unbind(-1)
    demand = prior.sign() * _ratio(cov, energy)
    usable = (outcome > 0) & (energy > 0) & torch.isfinite(demand)
    return torch.where(usable, torch.minimum(bound, demand.clamp_min(0.)), 0.)


def _supported(d, forecast, extra):
    """The two incremental tests in apply_forecast, on one open displacement."""
    gain = improvement(d, forecast)
    return ((gain > 0) & (gain > improvement(d, forecast - extra))).reshape(-1)


def meet(older, newer, d, history, root, trace, *, coupled=False, retain=False):
    """A centre's past is specific to this block and ordered span pair."""
    candidates = proposals(older.forecast, newer.forecast, coupled=coupled)
    observed = observe(d, candidates)
    prior = history.before(observed)
    force = prior.abs()
    # Only earlier observations set the prior. The two proposed forecasts
    # are assessed unchanged, independently of any correction at this row.
    known = (prior != 0) & candidates[3].reshape(-1)
    if root is not None:
        if root.ndim:
            # Same conditioning event as Fit.before. Row r never selects
            # its own user constraint, even during batched prefill.
            predecessor = torch.cat((history.previous.reshape(1), observed[:-1, 2].int()))
            root = root.gather(0, predecessor.long())
        agree = (root > 0) == (prior > 0)
        trace.copy_(torch.where(known, torch.where(root == 0, 2, torch.where(agree, 1, -1)), 0))
        force = torch.where(agree, torch.minimum(force, root.abs()), 0.)
    # The parent receives both neighbouring results. A joint action cannot
    # claim more support than the participating, already active sub-actions.
    for child in (older, newer):
        force = torch.where(child.force > 0, torch.minimum(force, child.force), force)
    if coupled:
        force = admissible_force(prior, force, observed)
    take = known & (force > 0) & (_dot(candidates[2], candidates[2]).reshape(-1) > 0)
    contribution = (prior.sign() * force).view(1, -1, 1) * candidates[2]
    joint = (candidates[0] + contribution).float()
    finite = torch.isfinite(joint) & torch.isfinite(contribution.float())
    take = take & finite.all(-1).reshape(-1)
    if retain and root is not None:
        # A wider span may propose an action that the last gate would
        # already refuse. Keep an eligible nearer action intact then.
        # Never revive the older action from a different displacement.
        target = d.double()
        nearer = (newer.force > 0) & _supported(
            target, newer.forecast.double(), newer.contribution.double())
        # Check the actual rounded vectors passed to the next centre.
        combined = _supported(target, joint.double(), contribution.float().double())
        take = take & (~nearer | combined)
    # Without authority retain the nearer child's state, including its
    # provenance. Do not present an absent parent as an additional witness.
    return (Centre(torch.where(take.view(1, -1, 1), joint, newer.forecast),
                   torch.where(take, force, newer.force),
                   torch.where(take.view(1, -1, 1), contribution.float(), newer.contribution)),
            observed, take)


def apply_forecast(centre, d, y):
    """Keep the existing native-motion guard and transverse return to y."""
    target, f = d.double(), centre.forecast.double()
    base = _dot(target, target)
    gain = improvement(target, f)
    strength = _ratio(gain, 2 * base - gain)
    extra = centre.contribution.double()
    seam = extra - _ratio(_dot(target, extra), base) * target
    proposed = (y.float() + (strength * seam).float()).to(y.dtype)
    ok = ((base > 0) & (strength > 0) & (gain > improvement(target, f - extra))
          & torch.isfinite(proposed).all(-1, keepdim=True))
    return torch.where(ok, proposed, y)


_REFERENCE_BEFORE = Fit.before


class SharedCentres:
    """Binary forest of contiguous spans, reset at each forward.

    Only completed spans go into the forest. Temporary folds (e.g. 4+2+1)
    never reenter it. This keeps the operands disjoint, avoids a quadratic
    collection of hidden vectors and also covers non-power-of-two depths.
    """
    def __init__(self, layers, capacity, device, *, coupled=False, linked=False, scoped=False):
        self.coupled = coupled
        self.retain = False
        self.version = 9 if scoped else 8 if linked else 7 if coupled else 6
        self.width = max(depth(i) for i in range(layers))
        self.scores = torch.zeros((layers, capacity, self.width, 3), device=device, dtype=torch.float64)
        self.forest = []
        self.cuda = None
        self.cuda_error = None
        self.cuda_dispatches = 0
        flag = os.environ.get("QUINTESSENTIA_SHARED_CUDA", "auto")
        if self.scores.is_cuda and flag != "0":
            try:
                from .shared_centre_nvrtc import Kernels
                self.cuda = Kernels(self.scores.device)
            except (ImportError, OSError, RuntimeError) as exc:
                if flag == "1":
                    raise
                self.cuda_error = str(exc)[:240]

    def begin(self):
        self.forest.clear()

    def step(self, index, old, last, x, y, history, root, trace, stage, transfer):
        d = y.float() - x.float()
        n = y.shape[1]
        # Only engine-owned layouts are supported. A modified regression
        # (e.g. the pooled ablation) must also run for singleton decode.
        fast = (self.cuda is not None and Fit.before is _REFERENCE_BEFORE
                and 0 < n <= self.scores.size(1) and y.shape == (1, n, 4096)
                and y.dtype == torch.bfloat16 and y.is_contiguous()
                and all(t.device == self.scores.device and t.is_contiguous()
                        and t.dtype == torch.float32 and t.shape == y.shape for t in (old, last, d)))
        if fast:
            self.cuda_dispatches += 1
        none = transfer.new_zeros(n)
        zero = torch.zeros_like(last)
        if index == 0:
            self.forest.append((1, Centre(old, none, zero)))
        right = Centre(last, none, zero)
        level = 0

        def join(left, right):
            nonlocal level
            args = (left, right, d, history.select(level), None if root is None else root[level],
                    None if trace is None else trace[:n, level])
            scores = self.scores[index, :n, level]
            actions = stage[:n, 3 + level]
            if fast:
                centre = self.cuda.join(*args, scores, actions, coupled=self.coupled, retain=self.retain)
            else:
                centre, score, enabled = meet(*args, coupled=self.coupled, retain=self.retain)
                scores.copy_(score)
                actions.copy_(enabled)
            level += 1
            return centre

        size = 1
        while self.forest and self.forest[-1][0] == size:
            _, older = self.forest.pop()
            right = join(older, right)
            size *= 2
        self.forest.append((size, right))
        for _, older in reversed(self.forest[:-1]):
            right = join(older, right)
        assert level == depth(index)
        transfer[:n].copy_(right.force)
        if fast:
            result = self.cuda.finish(right, d, y, stage)
        else:
            result = apply_forecast(right, d, y)
            stage[:n, 0].copy_((result != y).any(-1).reshape(-1))
        if index + 1 == self.scores.shape[0]:
            self.forest.clear()
        return d, result

    def signed(self, n):
        return self.scores[:, :n].transpose(0, 1)

    def encode(self, target, n):
        # Format is deliberately distinct from the two-bit v3-v5 ledger.
        target[..., 0].fill_(self.version)
        target[..., 1:1+self.width].copy_(self.scores[:, :n, :, 2])
        target[..., 1+self.width:].copy_(self.scores[:, :n, :, :2].contiguous().flatten(-2).view(torch.uint8))

    def _check_shape(self, prefix, layers):
        if (prefix.dtype != torch.uint8 or prefix.ndim != 3
                or prefix.shape[1:] != (layers, 1 + 17 * self.width)):
            raise ValueError("Incompatible shared Develop prefix")

    def check_operator(self, prefix, layers):
        """Check tags on unvoted rows without decoding or replaying scores."""
        self._check_shape(prefix, layers)
        if (prefix[..., 0] != self.version).any():
            raise ValueError("Invalid shared Develop operator in cached prefix")

    def restore(self, prefix, layers, history=None):
        self._check_shape(prefix, layers)
        if history is None:
            history = Fit.zeros((layers, self.width), "cpu")
        active = torch.arange(self.width)[None, :] < torch.tensor([depth(i) for i in range(layers)])[:, None]
        for chunk in prefix.split(max(1, (1 << 18) // (layers * layers))):
            raw = chunk.cpu()
            states = raw[..., 1:1+self.width]
            scores = raw[..., 1+self.width:].clone(memory_format=torch.contiguous_format).view(torch.float64)
            scores = scores.unflatten(-1, (self.width, 2))
            cov, energy = scores.unbind(-1)
            if ((raw[..., 0] != self.version).any() or (states > 4).any() or (states[:, ~active] != 0).any()
                    or ((states == 0) & (energy != 0)).any() or not torch.isfinite(scores).all()
                    or (energy < 0).any() or ((energy == 0) & (cov != 0)).any()
                    or (scores[:, ~active] != 0).any()):
                raise ValueError("Invalid shared Develop evidence")
            history.commit_(torch.cat((scores,states.unsqueeze(-1)),dim=-1))
        return history
