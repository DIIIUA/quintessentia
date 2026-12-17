"""Return a hypothetical outcome to its grounds, even when it has no witness.

For a verified strict order, every proposed occupant has either an admissible
extension or an obstruction in the very same event. An empty search without
a coverage certificate never authorizes this operation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from .contact_read import addresses
from .event_paths import encode
from .event_projection import project
from .event_relation import _order


@dataclass(frozen=True)
class Ground:
    participant: str
    witnesses: tuple  # indices into the lower observations
    obstacles: tuple  # original (before, after, all occurrence IDs) edges


def resolve(task, view):
    """Rebuild from original occurrences and check both directions.

    For an endpoint, making p first (last) requires removing every incoming
    (outgoing) edge. This is sufficient too: move p to that end of a valid
    order without changing the order of anyone else. For a pair retain the
    entire opposing subgraph. A single path is insufficient for withdrawal,
    and the union of all edges is NOT necessarily a minimal cut.
    """
    q = task.query
    seen = {}
    for i, fact in enumerate(task.facts):
        if fact.origin != i:
            return None
        if fact.event == q.event:
            seen.setdefault((fact.before, fact.after), []).append(i)
    support = tuple((a, b, tuple(ids)) for (a, b), ids in seen.items())
    if (not support or view.event != q.event or view.support != support
            or project(task.people, support, view.paths, q, allow_which=True) != view):
        return None
    order = _order(task.people, seen)
    if order is None:
        return None
    rows = dict(view.groups)
    result = []
    for p in view.participants:
        if q.position == "before":
            other, = (n for n in view.participants if n != p)
            def blocks(edge):
                a, b, _ = edge
                return ((other == a or (other, a) in order.reaches)
                        and (b == p or (b, p) in order.reaches))
        else:
            def blocks(edge):
                return p == edge[1 if q.position == "first" else 0]
        obstacles = tuple(edge for edge in support if blocks(edge))
        witnesses = rows.get(p, ())
        if bool(witnesses) == bool(obstacles):
            return None
        result.append(Ground(p, witnesses, obstacles))
    return tuple(result)


def assumption(q, people, p, russian):
    """No fact, outcome or model score participates in wording a hypothesis."""
    if q.position == "before":
        other, = (n for n in people if n != p)
        return f"Гипотеза: {p} раньше {other}" if russian else f"Hypothesis: {p} before {other}"
    if russian:
        name = "первое" if q.position == "first" else "последнее"
        return f"Гипотеза: {name} место у {p}"
    return f"Hypothesis: {p} in {q.position} place"


@dataclass(frozen=True)
class Grounded:
    previous: object
    facts: tuple
    rows: tuple
    grounds: tuple
    focus: tuple

    @property
    def end(self):
        return self.previous.end

    @property
    def other(self):
        return self.previous.other + self.rows

    def local(self, start, stop):
        """Only direct reads in the transient hypothesis rows are changed.

        A repeated observation provides one forward key. Its other occurrences
        stay on the edge so removing the first cannot erase the others.
        """
        edits = []
        prev = self.previous
        fixed = prev.lower.sources + prev.comparisons + prev.evidence
        for i, ((a, b), item) in enumerate(zip(self.rows, self.grounds)):
            lo, hi = max(a, start), min(b, stop)
            if lo >= hi:
                continue
            origins = {ids[0] for _, _, ids in item.obstacles}
            denied = (fixed + self.rows[:i]
                      + tuple(v for j, v in enumerate(self.facts) if j not in origins)
                      + tuple(v for j, v in enumerate(prev.lower.targets) if j not in item.witnesses))
            edits.append((lo, hi, denied))
        return tuple(edits)

    def returns(self, start, stop):
        a, b = self.previous.check
        lo, hi = max(a, start), min(b, stop)
        hidden = tuple(v for j, v in enumerate(self.rows) if j not in self.focus)
        return ((lo, hi, hidden),) if hidden and lo < hi else ()

    def edits(self, start, count):
        return (self.previous.edits(start, count)
                + self.local(start, start+count) + self.returns(start, start+count))


def bind(tokenizer, task, spans, ids, view, link, start, room, russian):
    """Insert all hypotheses before the criterion, preserving earlier addresses."""
    q = task.query
    if (not spans or len(spans) != len(task.facts) or link.end != start + len(ids)
            or len(link.lower.targets) != len(view.paths)
            or link.identification != (q.modality == "which")):
        return None
    last = 0
    for a, b in spans:
        if not last <= a < b <= start:
            return None
        last = b
    grounds = resolve(task, view)
    if not grounds:
        return None
    # Existence needs a witness for p. Necessity must survive every rival.
    # Identification needs all alternatives. This selection uses no verdict.
    focus = tuple(i for i, p in enumerate(view.participants)
                  if q.modality == "which" or (p == q.subject) == (q.modality == "can"))
    if not focus:
        return None
    lines = tuple(assumption(q, view.participants, p, russian) for p in view.participants)
    insert = "\n".join(lines) + "\n\n"
    cut = link.check[0] - start
    if not 0 < cut < len(ids):
        return None
    try:
        def decode(seq):
            return tokenizer.decode(list(seq), skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        before, after = decode(ids[:cut]), decode(ids[cut:])
        if before + after != decode(ids) or not before.endswith("\n"):
            return None
    except (ValueError, TypeError, UnicodeError, AttributeError, NotImplementedError):
        return None
    text = before + insert + after
    joined = encode(tokenizer, text, room)
    size = len(joined) - len(ids)
    if size <= 0 or joined[:cut] != tuple(ids[:cut]) or joined[cut+size:] != tuple(ids[cut:]):
        return None
    matches = re.finditer(r"[^\n]+", text)
    selected = tuple(m for m in matches if len(before) <= m.start() < len(before)+len(insert))
    if tuple(m[0] for m in selected) != lines:
        return None
    rows = addresses(tokenizer, text, joined, start, selected)
    if not rows or rows[0][0] != start+cut or rows[-1][1] > start+cut+size:
        return None
    end = start + len(joined)
    shifted = replace(link, end=end, lower=replace(link.lower, end=end),
                      check=tuple(x+size for x in link.check))
    return joined, Grounded(shifted, tuple(spans), rows, grounds, focus)
