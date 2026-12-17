"""Return a model's own example to a declared strict-order question.

The example is not an extra premise. Only a refutation of an already
committed proposal may authorize a temporary reading. The checker does not
produce words, choose a token, score candidates, or see either final output.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .event_read import parse
from .event_relation import _order
from .provisional_read import ProvisionalRead, Sections, validate


@dataclass(frozen=True)
class Assessment:
    state: str
    # A path or edges closing a proposed alternative. Keep occurrence IDs.
    exclusions: tuple[tuple[int, ...], ...] = ()

    @property
    def reopen(self):
        return self.state in ("opposing_example", "closed_alternatives")


def assess(task, proposal, example):
    """Domain of strict total extensions of a partial order, without ties.

    A universal claim can be disproved by one admissible order. A single
    example *outside* the proposed existential case does not disprove it.
    Require an obstruction to every realization of that claim.
    """
    q = task.query
    people = tuple(task.people)
    if (type(proposal) is not bool or q.modality not in ("must", "can")
            or q.position not in ("first", "last", "before") or not q.event
            or len(people) < 2 or len(set(people)) != len(people)
            or q.subject not in people or (q.position != "before" and q.other is not None)
            or (q.position == "before" and (q.other not in people or q.other == q.subject))):
        return Assessment("unsupported")
    facts = tuple(f for f in task.facts if f.event == q.event)
    if (not facts or len(set(f.origin for f in task.facts)) != len(task.facts)
            or any(f.before not in people or f.after not in people for f in facts)):
        return Assessment("unverified")
    order = _order(people, ((f.before, f.after) for f in facts))
    if order is None:
        return Assessment("inconsistent")
    if len(example) != len(people) or set(example) != set(people):
        return Assessment("incomplete")
    rank = {p: i for i, p in enumerate(example)}
    if any(rank[f.before] >= rank[f.after] for f in facts):
        return Assessment("inadmissible")
    if q.position == "before":
        positive = rank[q.subject] < rank[q.other]
    else:
        positive = example[0 if q.position == "first" else -1] == q.subject
    existential = proposal == (q.modality == "can")
    if positive == proposal:
        return Assessment("supported_example" if existential else "compatible")
    if not existential:
        return Assessment("opposing_example")

    if q.position == "before":
        # The proposed direction is blocked only by an actual reverse path.
        a,b = (q.other, q.subject) if proposal else (q.subject, q.other)
        if (a,b) not in order.reaches:
            return Assessment("open_alternative")
        ids = tuple(f.origin for f in facts
                    if (a == f.before or (a,f.before) in order.reaches)
                    and (b == f.after or (f.after,b) in order.reaches))
        return Assessment("closed_alternatives", (ids,))
    # A first (last) candidate is possible iff no direct predecessor
    # (successor) exists. Include all occurrences; never count a repeat as
    # another participant or an independent vote.
    required = (q.subject,) if proposal else tuple(p for p in people if p != q.subject)
    groups = tuple(tuple(f.origin for f in facts
                         if (f.after if q.position == "first" else f.before) == person)
                   for person in required)
    if not all(groups):
        return Assessment("open_alternative")
    return Assessment("closed_alternatives", groups)


def instructions(labels, *, russian=False, inline=False):
    """Optional public format contract. Only the caller may put it in a prompt."""
    a,b,c = validate(labels)
    if inline:
        if russian:
            return (f"Напиши ровно три строки. В первой строке после «{a}» только Да или Нет без точки. "
                    f"Во второй после «{b}» напиши один допустимый порядок всех участников нужного "
                    f"раунда через запятые, от первого до последнего. В третьей после «{c}» только "
                    "Да или Нет. Проверь версию по моим условиям.")
        return (f"Write exactly three lines. On the first line write {a} followed by just Yes or No "
                f"without punctuation. On the second write {b} followed by one possible order of all "
                f"participants in the requested round, comma separated, first to last. On the third "
                f"write {c} followed by just Yes or No. Check the draft against the facts in the question.")
    if russian:
        return (f"Дай ровно три строки без точек. {a} затем только Да или Нет. "
                f"{b} затем один допустимый порядок всех участников нужного события "
                f"через запятые, от первого до последнего. {c} затем только Да или Нет. "
                "Проверь версию по исходным условиям.")
    return (f"Write exactly three lines without periods. {a} then just Yes or No. "
            f"{b} then one possible order of all participants in the requested event, "
            f"comma separated, first to last. {c} then just Yes or No. "
            "Check the draft against the facts.")


def declared_task(messages, labels):
    """No unparsed premises, implicit cross-turn assumptions or answer key."""
    if not messages or len(messages) > 2 or any(
            not isinstance(m,dict) or set(m) != {"role","content"}
            or not isinstance(m["content"],str) for m in messages):
        return None
    if messages[-1]["role"] != "user":
        return None
    if len(messages) == 2 and (messages[0]["role"] != "system" or messages[0]["content"] not in
            (instructions(labels), instructions(labels, russian=True))):
        return None
    text = messages[-1]["content"]
    if len(messages) == 1:
        # Only the exact caller-owned format can be separated from the
        # premises. Always pass the original message to the language model.
        for ru in (False, True):
            suffix = "\n" + instructions(labels, russian=ru, inline=True)
            if text.endswith(suffix):
                text = text[:-len(suffix)]
                break
    task = parse(text, bare_question=True)
    return task if task and task.query.modality in ("must","can") else None


class EvidenceSections(Sections):
    def __init__(self,tokenizer,labels,task):
        super().__init__(tokenizer,labels)
        self.task = task
        self.proposal = None
        self.assessment = Assessment("pending")

    def finish_line(self):
        value = self.text[len(self.labels[self.line]):].strip()
        if self.line == 0:
            self.proposal = {"yes":True,"да":True,"no":False,"нет":False}.get(value.casefold())
            if self.proposal is None:
                self.assessment = Assessment("unreadable")
                return False
            return True
        example = tuple(re.split(r"\s*,\s*", value))
        self.assessment = assess(self.task, self.proposal, example)
        return self.assessment.reopen

    def stats(self):
        a = self.assessment
        return dict(super().stats(), evidence=dict(
            state=a.state, groups=len(a.exclusions),
            origins=sum(map(len, a.exclusions)), permits_review=a.reopen))


class EvidenceRead(ProvisionalRead):
    def __init__(self, tokenizer, labels, stop, task):
        super().__init__(tokenizer, labels, stop)
        self.request = EvidenceSections(tokenizer, labels, task)

    def controls(self):
        return self.request.assessment.reopen and super().controls()
