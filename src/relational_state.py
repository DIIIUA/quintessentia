"""Turn-local structural hypotheses for the opt-in answer sampler.

The model supplies evidence at each step. A hypothesis can change selection,
never the checkpoint, verifier logits, cache or draft distribution.
"""
from __future__ import annotations

import math
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field

from src.mirror_contacts import directed_contact

MODES = ("original", "develop")


def check_mode(mode):
    if mode not in MODES:
        raise ValueError("relation_mode must be original or develop")
    return mode


@dataclass
class Evidence:
    # Give each binding one vote. Repeating a phrase cannot increase confidence.
    examples: OrderedDict = field(default_factory=OrderedDict)
    end: int = -1

    def observe(self, binding, role, end, width):
        if end - width <= self.end:
            return  # overlapping input/output windows are not independent
        self.end = end
        self.examples[binding] = role
        self.examples.move_to_end(binding)
        if len(self.examples) > 16:
            self.examples.popitem(last=False)

    def read(self, binding):
        # Leave this instantiation out. The output must transfer across names.
        counts = Counter(r for b, r in self.examples.items() if b != binding)
        if not counts:
            return None
        role, yes = counts.most_common(1)[0]
        no = sum(counts.values()) - yes
        if role < 0 or yes < 2 or yes <= no:
            return None
        return binding[role], (yes + 1) / (no + 1)

    def resolve(self, binding):
        # Project held-out outcomes on the actual disagreement axis. The
        # residual retains common support and all "neither" observations.
        counts = Counter(r for b, r in self.examples.items() if b != binding)
        if sum(counts.values()) < 2:
            return None
        seam = directed_contact((1, -1, 0), (counts[0], counts[1], counts[-1]))
        margin = 2 * abs(seam.alpha)
        if margin <= seam.residual[2] or math.isclose(margin, seam.residual[2]):
            return None
        winner = 0 if seam.alpha > 0 else 1
        if counts[winner] < 2:
            return None
        return winner, (1 + counts[winner]) / (1 + counts[1-winner] + counts[-1])


def contacts(history):
    """Join adjacent spans at their shared endpoint, reusing the right binding.

    The key captures equalities both inside and across children. The binding
    retains actual participants. (a,b,a) and (x,y,x) share a key, not an answer.
    """
    index = {}
    pattern = bytearray()
    span = 2
    for offset, token in enumerate(reversed(history)):
        pattern.append(index.setdefault(token, len(index)))
        if offset == span:
            if 1 < len(index) < len(pattern):
                yield bytes(pattern), tuple(index)
            span *= 2


class TurnRelations:
    """One decision per verified token. No global dictionary or persisted text."""

    def __init__(self, special=(), *, limit=512, network=None):
        from src.scale_network import ScaleNetwork
        self.execution = network
        # Clock/allocator evidence can schedule work, never vote for tokens.
        self.scales = ScaleNetwork(network.mode if network else "off")
        self.pending_vote = None
        self.abstentions = 0
        if limit < 1:
            raise ValueError("limit must be positive")
        self.special = frozenset(int(t) for t in special)
        self.history = deque(maxlen=33)
        self.rules = OrderedDict()
        self.pairs = OrderedDict()
        self.limit = limit
        self.position = self.steps = self.proposals = self.changed = self.reweighted = 0
        self.by_span = Counter()

    def _rule(self, table, key):
        if key not in table:
            table[key] = Evidence()
            if len(table) > self.limit:
                table.popitem(last=False)
        else:
            table.move_to_end(key)
        return table[key]

    def _votes(self, spans):
        votes = []
        for key, binding in spans:
            rule = self.rules.get(key)
            vote = rule.read(binding) if rule is not None else None
            if vote is not None:
                votes.append((key, binding, *vote))
        return votes

    @staticmethod
    def _conflicts(votes):
        for i, (key, binding, token, _) in enumerate(votes):
            for smaller, _, local, _ in votes[:i]:
                if local != token:
                    # Compare precisely these two roles under the larger key.
                    yield (len(smaller), key, binding.index(local), binding.index(token)), binding, (local, token)

    def _observe(self, actual, witness):
        self.position += 1
        if actual in self.special:
            self.history.clear()
            return
        if witness is not None and witness not in self.special:
            spans = list(contacts(self.history))
            # Score both sides as they stood BEFORE the observation. Only
            # disagreements can establish which scale is informative here.
            for pair, binding, tokens in self._conflicts(self._votes(spans)):
                role = tokens.index(witness) if witness in tokens else -1
                self._rule(self.pairs, pair).observe(binding, role, self.position, len(pair[1]))
            for key, binding in spans:
                rule = self._rule(self.rules, key)
                role = binding.index(witness) if witness in binding else -1
                rule.observe(binding, role, self.position, len(key))
        self.history.append(actual)

    def seed(self, prompt, restored=()):
        # Bounded work even on a large KV hit. A resumed output is context only.
        for token in prompt[-2048:]:
            self._observe(token, token)
        for token in restored[-self.history.maxlen:]:
            self._observe(token, None)

    def proposal(self):
        votes = self._votes(contacts(self.history))
        if not votes:
            return None
        # Neither the longest span nor the most frequent one wins by default.
        # Unresolved conflicts and cycles defer to the model.
        candidates = {token for _, _, token, _ in votes}
        limits = {}
        for pair, binding, tokens in self._conflicts(votes):
            rule = self.pairs.get(pair)
            result = rule.resolve(binding) if rule is not None else None
            if result is None:
                candidates.difference_update(tokens)
            else:
                winner, support = result
                candidates.discard(tokens[1-winner])
                token = tokens[winner]
                limits[token] = min(limits.get(token, support), support)
        if len(candidates) != 1:
            return None
        token = candidates.pop()
        # Nested spans share observations. Never multiply their likelihoods.
        odds, width = max((odds, len(key)) for key, _, t, odds in votes if t == token)
        return token, min(odds, limits.get(token, odds)), width

    def commit(self, actual, witness):
        self.steps += 1
        if self.pending_vote is not None:
            token, width = self.pending_vote
            self.pending_vote = None
            if witness is not None and witness not in self.special:
                agreed = float(token == witness)
                self.scales.observe(f"span/{width}", agreed)
                if self.execution is not None:
                    self.execution.observe("relation_agreement", agreed)
        # The actual token drives the next state. Only the unmodified model
        # preference can confirm the hypothesis, even if we changed the answer.
        self._observe(actual, witness)
        return actual

    def _checked_vote(self, base):
        vote = None if base in self.special else self.proposal()
        self.pending_vote = None
        if vote is not None:
            token, odds, width = vote
            self.pending_vote = token, width
            node = self.scales.nodes.get(f"span/{width}")
            # Compare the two alternatives on the next unmodified model
            # preference, including after abstention. A tie gives no mandate.
            if node and node.comparisons and self.scales.mode == "active":
                agree = node.pending[node.choice]
                if agree <= 1. - agree:
                    self.abstentions += 1
                    return None
        return vote

    def greedy(self, scores):
        base = int(scores.argmax().item())
        choice = base
        vote = self._checked_vote(base)
        if vote is not None:
            token, odds, width = vote
            if token != base and 0 <= token < scores.numel():
                self.proposals += 1
                gap = float(scores[base].item()) - float(scores[token].item())
                if math.isfinite(gap) and gap < math.log(odds):
                    choice = token
                    self.changed += 1
                    self.by_span[width] += 1
        return self.commit(choice, base)

    def distribution(self, probs, ids=None):
        """Adjust the *target* after filtering, before MTP acceptance/drawing."""
        best = int(probs.argmax().item())
        base = best if ids is None else int(ids[best].item())
        vote = self._checked_vote(base)
        if vote is None:
            return probs, base
        token, odds, width = vote
        if ids is None:
            if not 0 <= token < probs.numel():
                return probs, base
            idx = token
        else:
            found = (ids == token).nonzero()
            if not found.numel():
                return probs, base
            idx = int(found[0, 0].item())
        self.proposals += 1
        weight = float(probs[idx].item())
        if not 0 < weight < 1 or weight * odds <= float(probs[best].item()):
            return probs, base
        # No resurrection outside top-k/p. Keep the exact mass of control IDs.
        out = probs.clone()
        fixed = None
        if self.special:
            import torch
            special = probs.new_tensor(tuple(self.special), dtype=torch.long)
            if ids is None:
                fixed = special[(special >= 0) & (special < probs.numel())]
            else:
                fixed = torch.isin(ids, special)
            out[fixed] = 0
        mass = out.sum()
        out[idx] *= odds
        out *= mass / out.sum()
        if fixed is not None:
            out[fixed] = probs[fixed]
        self.reweighted += 1
        self.by_span[width] += 1
        return out, base

    def stats(self):
        return dict(mode="develop", scales=self.scales.stats(), abstentions=self.abstentions, steps=self.steps, rules=len(self.rules), pairs=len(self.pairs),
                    proposals=self.proposals, greedy_changed=self.changed,
                    distributions_changed=self.reweighted, by_span=dict(self.by_span))
