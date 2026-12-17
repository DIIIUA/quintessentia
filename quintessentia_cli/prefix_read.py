"""An order prefix is an intermediate claim, not an independent premise.

The greedy leader is a forecast before sampling. If every matching continuation
breaks a required predecessor, return the actual source clauses to this open
step. Never write a token, mask a logit, or retry until a preferred answer.
"""
from __future__ import annotations

from .event_relation import _order
from .review_evidence import Assessment
from .revisit_read import RevisitRead, cited_clauses


class Frontier:
    """Feasibility of a partial order prefix, including unfinished names."""

    def __init__(self, task):
        self.names = task.people
        self.facts = tuple(f for f in task.facts if f.event == task.query.event)
        self.order = _order(self.names, ((f.before, f.after) for f in self.facts))

    def read(self, text):
        if self.order is None or not self.facts or "\ufffd" in text or "\r" in text:
            return Assessment("unverified")
        if "\n" in text[:-1]:
            return Assessment("unverified")
        # A trailing separator or space closes the name. A partial spelling
        # remains feasible if even one matching unused name is available.
        complete = text.endswith("\n")
        fields = text.removesuffix("\n").split(",")
        used = set()
        for index, field in enumerate(fields):
            name = field.strip()
            last = index == len(fields)-1
            partial = last and not complete and (not name or not field[-1].isspace())
            if partial:
                matches = [p for p in self.names if p not in used and p.startswith(name)]
            elif name in self.names and name not in used:
                matches = [name]
            else:
                return Assessment("unverified")
            if not matches:
                return Assessment("unverified")
            blockers = []
            for target in matches:
                # Preserve all unresolved ancestors, including parallel source
                # occurrences. Already accepted ancestors have been satisfied.
                group = tuple(f.origin for f in self.facts if f.before not in used
                              and (f.after == target or (f.after,target) in self.order.reaches))
                if not group:
                    break
                blockers.append(group)
            else:
                return Assessment("blocked", tuple(blockers))
            if partial:
                return Assessment("open")
            used.add(name)
        return Assessment("open" if not complete or len(used)==len(self.names) else "unverified")

    def forecast(self, request, token):
        tokenizer = request.tokenizer
        if token in getattr(tokenizer, "all_special_ids", ()):
            return None
        try:
            projected = tokenizer.decode(request.ids+[token], skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        except (TypeError, ValueError, UnicodeError, AttributeError):
            return None
        if (not isinstance(projected,str) or not projected.startswith(request.text)
                or "\ufffd" in projected):
            return None
        n = len(request.labels[1])
        # Only the proposed change can trigger a new read. Do not try to
        # repair or silently retract a name already shown to the caller.
        if self.read(request.text[n:]).state != "open":
            return None
        return self.transition(request.text[n:], projected[n:])

    def transition(self, current, proposed):
        next_state = self.read(proposed)
        return next_state if next_state.state == "blocked" else None


class PrefixRead(RevisitRead):
    operator = "prefix_centre_v30"

    def __init__(self, tokenizer, labels, prompt, task, parts):
        super().__init__(tokenizer, labels, prompt, task, parts)
        self.frontier = Frontier(task)
        self.reviewing = False
        self.probes = self.rechecks = self.review_calls = self.review_positions = 0
        self.review_clauses = self.review_width = 0

    def controls(self):
        return self.reviewing or super().controls()

    def release(self, phase):
        self.frontier = None
        self.reviewing = False
        super().release(phase)

    def reminder(self, state):
        return cited_clauses(self.links, state)

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        from .thought_buffer import _auxiliary_forwards
        self.reviewing = False
        logits, past = super().forward(runtime, tokens, past_key_values=past_key_values, **kwargs)
        if (self.phase != "active" or self.ready or self.request.line != 1
                or not self.request.in_body or not self.check or not self.parts
                or self.frontier.order is None or past is None
                or getattr(runtime, "_active_thought_anchor", None) is not None):
            return logits, past
        primary = runtime._develop_history
        if primary.source_skips:
            return logits, past
        self.probes += 1
        state = self.frontier.forecast(self.request, int(logits[0].argmax().item()))
        if state is None:
            return logits, past
        clauses = self.reminder(state)
        if not clauses:
            return logits, past
        # A private calculation lives for exactly this proposed position.
        # The main KV, subsequent proposal and final review retain the entire
        # actual stream. One pass only, even if the new leader is also blocked.
        engine = runtime.engine
        previous = getattr(engine, "_develop_source_history", None)
        old_reading = getattr(primary, "reading", None)
        calls, positions = self.calls, self.positions
        self.review_width = len(clauses)
        try:
            with _auxiliary_forwards(runtime):
                result = self._replay(runtime, primary, past, clauses+tuple(self.check))
            if result is None:
                self.release("unverified_prefix_return")
                return logits, past
            self.reviewing = True
            self.rechecks += 1
            self.review_clauses += self.review_width
            self.decisions += 1
            return result, past
        finally:
            self.review_calls += self.calls-calls
            self.review_positions += self.positions-positions
            primary.reading = old_reading
            engine._develop_source_history = previous
            if self.local is not None:
                self.peer_digest = self.local.peer_digest
                self.local.project_read = None
            self.cache = self.local = None

    def stats(self):
        return dict(super().stats(), prefix_review=dict(
            probes=self.probes, decisions=self.rechecks, positions=self.review_positions,
            calls=self.review_calls, cited=self.review_clauses,
            conclusion_decisions=self.decisions-self.rechecks))
