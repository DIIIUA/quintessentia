"""Lifetime of one literal enquiry. No role, rank or desired value enters this reader."""
from __future__ import annotations

from .source_relation import scope_relation, _FIELD


class SourceScope:
    """Replay only committed output. All alternatives can close the same local action.

    A masked row is a *query* reading an already available token. The row
    consuming a completed value must be free to start another relation.
    """
    def __init__(self, tokenizer, stop, key, values):
        self.tokenizer = tokenizer
        self.stop = stop
        self.key = key.casefold()
        self.values = frozenset(v.casefold() for v in values)
        # This reader deals only with one literal expression. A tokenizer
        # emitting unbounded whitespace/empty pieces must not grow its
        # retained prefix with the rest of the conversation.
        self.limit = max((len((key + " = " + v).encode("utf8")) for v in self.values), default=0)
        self.status = "open"
        self.pending = []
        self.trial = []
        self.trial_start = None
        self.committed = self.active = 0
        self.closed_at = None

    def classify(self, text):
        text = text.lstrip().casefold()
        # A tokenizer may end a row partway through a multibyte character.
        # Its incomplete suffix cannot establish a complete value.
        if text.endswith("\ufffd"):
            return "open"
        if self.key.startswith(text) or (text.startswith(self.key) and not text[len(self.key):].strip()):
            return "open"
        if text.startswith(self.key):
            tail = text[len(self.key):].lstrip()
            if tail.startswith(("=", ":")):
                text = tail[1:].lstrip()
        if not text:
            return "open"
        if any(len(v) > len(text) and v.startswith(text) for v in self.values):
            return "open"
        if text in self.values:
            return "observed"
        return "outside"

    def stage(self, start, tokens):
        """Query i may read tokens only through i. Restaging replaces a rejected trial."""
        if start < self.stop or self.status != "open":
            return
        self.trial_start = start
        self.trial.clear()
        if start != self.stop + self.committed or tokens.ndim != 2 or tokens.shape[0] != 1:
            return
        ids = list(self.pending)
        state = "open"
        for token in tokens[0].tolist():
            if state == "open":
                ids.append(token)
                try:
                    text = self.tokenizer.decode(ids, skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False)
                    state = self.classify(text) if len(ids) <= self.limit else "unverified"
                except (AttributeError, TypeError, ValueError, UnicodeError):
                    state = "unverified"
            self.trial.append((token, state))

    def prefix(self, start, size):
        if start < self.stop:
            return min(size, self.stop - start)
        if self.status != "open" or self.trial_start is None:
            return 0
        offset = start - self.trial_start
        if offset < 0 or offset + size > len(self.trial):
            return 0
        return sum(state == "open" for _, state in self.trial[offset:offset + size])

    def commit(self, start, n):
        if start < self.stop or self.status != "open":
            return
        if self.trial_start != start or len(self.trial) < n:
            self.status = "unverified"
        else:
            for token, state in self.trial[:n]:
                self.committed += 1
                self.status = state
                if state != "open":
                    self.closed_at = self.committed
                    break
                self.active += 1
                self.pending.append(token)
        self.trial.clear()
        self.trial_start = None
        if self.status != "open":
            self.pending.clear()
            self.values = frozenset()
            self.key = ""

    def stats(self):
        return dict(state=self.status, active_answer_rows=self.active,
                    closed_after=self.closed_at)


def make_scope(tokenizer, messages, span, ids, cached):
    """Use all presentations of the queried field, including incompatible origins.

    No token list is proposed to the sampler. A restored suffix is the real
    input through the pause boundary and never includes a speculative tail.
    """
    plan = getattr(span, "source", None)
    if not plan or not plan.blocked:
        return None
    relation, _ = scope_relation(messages)
    if relation.state != plan.state or len(relation.records) != plan.records:
        return None
    fields = []
    for a in relation.records:
        m = _FIELD.fullmatch(messages[a.row]["content"][a.start:a.stop])
        if m is None:
            return None
        fields.append((m[1], m[2].strip()))
    if not fields or len({key for key, _ in fields}) != 1:
        return None
    scope = SourceScope(tokenizer, plan.stop, fields[0][0], (v for _,v in fields))
    if cached > plan.stop:
        import torch
        known = ids[plan.stop:cached]
        scope.stage(plan.stop, torch.tensor([known], dtype=torch.long))
        scope.commit(plan.stop, len(known))
    return scope
