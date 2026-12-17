"""Keep a useful observation reachable while a tentative action is still open.

Only the literal user question is repeated. The operator supplies no example,
candidate, truth value, preference score or synthetic user instruction.
"""
from __future__ import annotations

from .prefix_read import Frontier, PrefixRead
from .review_evidence import Assessment


class QuestionFrontier(Frontier):
    """Project legal continuations onto the property asked about.

    A legal prefix of a DAG is an order ideal. Every minimal remaining node
    can be next, every maximal one can finish last, and incomparable pairs
    can occur in either order. No complete permutations are needed.
    """

    def __init__(self, task):
        super().__init__(task)
        self.query = task.query
        self.predecessors = {p: set() for p in self.names}
        self.successors = {p: set() for p in self.names}
        for f in self.facts:
            self.predecessors[f.after].add(f.before)
            self.successors[f.before].add(f.after)

    def _outcomes(self, ordered):
        q = self.query
        if q.position == "first":
            return {ordered[0] == q.subject}
        remaining = set(self.names).difference(ordered)
        if q.position == "last":
            if not remaining:
                return {ordered[-1] == q.subject}
            return {p == q.subject for p in remaining if not self.successors[p] & remaining}
        a, b = q.subject, q.other
        for p in ordered:
            if p in (a, b):
                return {p == a}
        reach = self.order.reaches
        return {truth for truth, pair in ((True, (b, a)), (False, (a, b))) if pair not in reach}

    def possible(self, text):
        """Return both distinguishable outcomes, or no claim for unknown input."""
        if self.read(text).state != "open":
            return frozenset()
        fields = text.removesuffix("\n").split(",")
        prior = tuple(f.strip() for f in fields[:-1])
        used = set(prior)
        last = fields[-1].strip()
        closed = text.endswith("\n") or (last and fields[-1][-1].isspace())
        outcomes = set()
        for p in self.names:
            if p in used or not self.predecessors[p] <= used:
                continue
            if (p == last if closed else p.startswith(last)):
                outcomes.update(self._outcomes(prior + (p,)))
        return frozenset(outcomes)

    def transition(self, current, proposed):
        blocked = super().transition(current, proposed)
        if blocked is not None:
            return blocked
        # Only a real split that the next action would close can trigger
        # this review. Neither a missing observation nor an inevitable
        # outcome gives authority to repeat the question.
        if self.query.modality not in ("must", "can") or len(self.possible(current)) != 2:
            return None
        after = self.possible(proposed)
        # Existence asks for a witness. Necessity asks for a challenge.
        sought = self.query.modality == "can"
        if after and sought not in after:
            return Assessment("lost_probe")
        return None


class ProbeRead(PrefixRead):
    operator = "probe_centre_v31"

    def __init__(self, tokenizer, labels, prompt, task, parts):
        super().__init__(tokenizer, labels, prompt, task, parts)
        self.frontier = QuestionFrontier(task)
        self.probe_attempts = self.probe_decisions = self.probe_positions = 0
        self.pending_probe = False

    def reminder(self, state):
        if state.state != "lost_probe":
            return super().reminder(state)
        self.pending_probe = True
        self.probe_attempts += 1
        return self.question

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        self.pending_probe = False
        positions, decisions = self.review_positions, self.rechecks
        try:
            return super().forward(runtime, tokens, past_key_values=past_key_values, **kwargs)
        finally:
            if self.pending_probe:
                self.probe_positions += self.review_positions - positions
                self.probe_decisions += self.rechecks - decisions
            self.pending_probe = False

    def stats(self):
        return dict(super().stats(), question_probe=dict(
            attempts=self.probe_attempts, decisions=self.probe_decisions,
            positions=self.probe_positions))
