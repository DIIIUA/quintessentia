"""A tentative action has to serve the local facts and the open observation.

One private read per position. Its extra sentence describes the purpose of
the test and is selected from the quantifier alone, never from a verdict.
"""
from __future__ import annotations

from .event_paths import encode
from .question_probe import ProbeRead, QuestionFrontier
from .review_evidence import Assessment
from .revisit_read import cited_clauses


def purpose(modality, russian):
    if modality not in ("can", "must"):
        raise ValueError("An example or counterexample requires a known quantifier")
    if russian:
        verb = "выполняется" if modality == "can" else "нарушается"
        return f"Найди пример, где свойство из вопроса {verb}.\n"
    verb = "hold" if modality == "can" else "fail"
    return f"Try to make the property in the question {verb}.\n"


class MeetingFrontier(QuestionFrontier):
    """Two cuts of the same open boundary. A failed proposal is still data."""

    def transition(self, current, proposed):
        future = self.read(proposed)
        if future.state not in ("blocked", "open"):
            return None
        prior = self.possible(current)
        if not prior:
            return None
        # No meaningful alternative left: recover feasibility alone.
        if len(prior) == 1 or self.query.modality not in ("can", "must"):
            return future if future.state == "blocked" else None
        # A repair here can itself close the distinguishing branch. Carry
        # the requirement *with* the actual obstruction, before that repair.
        if future.state == "blocked":
            return Assessment("blocked_with_probe", future.exclusions)
        remaining = self.possible(proposed)
        if remaining and (self.query.modality == "can") not in remaining:
            return Assessment("lost_probe")
        return None


class MeetingRead(ProbeRead):
    operator = "meeting_centre_v32"

    @classmethod
    def build(cls, tokenizer, labels, prompt, task, parts, spare):
        question, links = parts
        width = len(question) + sum(len(ids) for _, ids in links)
        text = tokenizer.decode(list(question), skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
        russian = text.casefold().startswith(("может ли ", "обязательно ли "))
        role = encode(tokenizer, purpose(task.query.modality, russian), spare - width)
        if not role:
            return ProbeRead(tokenizer, labels, prompt, task, parts)
        return cls(tokenizer, labels, prompt, task, parts, role)

    def __init__(self, tokenizer, labels, prompt, task, parts, role):
        super().__init__(tokenizer, labels, prompt, task, parts)
        self.frontier = MeetingFrontier(task)
        self.role = tuple(role)
        self.extra_tokens += len(self.role)
        self.contact = None
        self.role_width = len(self.role)
        self.combined = self.combined_positions = 0

    def reminder(self, state):
        if state.state not in ("lost_probe", "blocked_with_probe"):
            return super().reminder(state)
        clauses = cited_clauses(self.links, state)
        if clauses is None or (state.state == "blocked_with_probe" and not clauses):
            return None
        self.contact = state.state
        self.pending_probe = True
        self.probe_attempts += 1
        return clauses + self.question + self.role

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        before, positions = self.rechecks, self.review_positions
        try:
            return super().forward(runtime, tokens, past_key_values=past_key_values, **kwargs)
        finally:
            if self.contact == "blocked_with_probe":
                self.combined += self.rechecks - before
                self.combined_positions += self.review_positions - positions
            self.contact = None

    def release(self, phase):
        self.role = ()
        super().release(phase)

    def stats(self):
        return dict(super().stats(), meeting=dict(
            combined_decisions=self.combined, combined_positions=self.combined_positions,
            purpose_width=self.role_width))
