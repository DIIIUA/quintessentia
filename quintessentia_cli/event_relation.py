"""A partial order observed in one or more independent events.

This layer knows neither vocabulary IDs nor model scores. A question selects
which comparisons must survive a change of view. The original occurrences,
including repeats, stay available for withdrawal and for a different question.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    origin: int
    event: str
    before: str
    after: str


@dataclass(frozen=True)
class Query:
    event: str
    position: str                       # first, last, before
    subject: str | None = None
    other: str | None = None
    modality: str = "which"              # which, must, can


@dataclass(frozen=True)
class Reading:
    state: str                         # settled, open, inconsistent
    possible: tuple                    # possible names or truth values
    required: object                   # requested judgement, None when unresolved
    witnesses: tuple                   # one consistent total order per possibility
    support: tuple                     # edges with all their distinct origins
    foreign: tuple
    repeated: tuple
    unrelated: tuple
    retained: tuple

    @property
    def project(self):
        if self.state == "inconsistent":
            return ()
        return tuple(sorted(self.foreign + self.repeated + self.unrelated))


@dataclass(frozen=True)
class _Order:
    people: tuple
    edges: tuple
    reaches: frozenset
    sequence: tuple


def _order(people, edges):
    """Kahn traversal. The tie order only selects a witness, never a conclusion."""
    follow = {p: [] for p in people}
    count = dict.fromkeys(people, 0)
    edges = tuple(dict.fromkeys(edges))
    for a, b in edges:
        follow[a].append(b)
        count[b] += 1
    seq = [p for p in people if not count[p]]
    for p in seq:
        for b in follow[p]:
            count[b] -= 1
            if not count[b]:
                seq.append(b)
    if len(seq) != len(people):
        return None
    reach = {p: set() for p in people}
    for a in reversed(seq):
        for b in follow[a]:
            reach[a].add(b)
            reach[a].update(reach[b])
    return _Order(people, edges, frozenset((a,b) for a in people for b in reach[a]), tuple(seq))


def _demands(q, people):
    """Return the ordered contacts needed to decide the current question."""
    if q.position == "before":
        return ((q.subject, q.other), (q.other, q.subject))
    subjects = people if q.subject is None else (q.subject,)
    return tuple((p, t) if q.position == "first" else (t, p)
                 for p in subjects for t in people if t != p)


def _witnesses(order, q):
    """Exhibit positive and contrary outcomes, even for a question about necessity."""
    seq, reach = order.sequence, order.reaches
    if q.position == "before":
        for outcome, (a, b) in zip((True, False), _demands(q, order.people)):
            if (b, a) not in reach:
                yield outcome, _order(order.people, order.edges + ((a, b),)).sequence
        return
    # Every minimal/maximal participant can occupy the corresponding end.
    # Moving it there leaves the relative order of the other nodes untouched.
    first = q.position == "first"
    blocked = {b if first else a for a, b in order.edges}
    found = set()
    for p in order.people:
        if p in blocked:
            continue
        answer = p if q.subject is None else p == q.subject
        if answer not in found:
            remainder = tuple(a for a in seq if a != p)
            yield answer, ((p,) + remainder if first else remainder + (p,))
            found.add(answer)


def evaluate(people, observations, question, *, revoked=()):
    """Reopen dependencies by withdrawing occurrences, not by deleting a value.

    Reverse demand joins forward reachability at each *same event* contact.
    An occurrence outside all paths for the current question may be omitted
    in a temporary reading only after verifying both directions again.
    """
    people = tuple(people)
    facts = tuple(observations)
    q = question
    members = set(people)
    if not people or len(members) != len(people) or not all(people):
        raise ValueError("Expected distinct participants")
    if (q.position not in ("first", "last", "before") or not q.event
            or q.modality not in ("which", "must", "can")
            or ((q.modality == "which") != (q.subject is None))
            or (q.subject is not None and q.subject not in members)
            or (q.position == "before" and (q.subject is None or q.other not in members
                                             or q.subject == q.other))
            or (q.position != "before" and q.other is not None)):
        raise ValueError("Invalid question")
    keys = {f.origin for f in facts}
    removed = set(revoked)
    if (len(keys) != len(facts) or not removed <= keys or
            any(not f.event or f.before not in members or f.after not in members for f in facts)):
        raise ValueError("Invalid occurrence, participant or withdrawal")
    foreign, repeated, unrelated, keep = [], [], [], []
    evidence = {}
    for f in facts:
        if f.origin in removed:
            continue
        if f.event != q.event:
            foreign.append(f.origin)
        else:
            evidence.setdefault((f.before, f.after), []).append(f.origin)
    support = tuple((a,b,tuple(ids)) for (a,b),ids in evidence.items())
    state = _order(people, evidence)
    if state is None:
        return Reading("inconsistent", (), None, (), support, tuple(foreign), (), (), ())
    alternatives = tuple(_witnesses(state, q))
    values = tuple(k for k,_ in alternatives)
    required = ((values[0] if len(values) == 1 else None) if q.modality == "which"
                else (all(values) if q.modality == "must" else any(values)))
    # Relevance is conditional on the question. Do not collapse several
    # different proofs of the same comparison into the first proof found.
    checks = set(_demands(q, people))
    required_pairs = checks | {(b,a) for a,b in checks}
    paths = required_pairs & state.reaches
    relevant = []
    for a,b,ids in support:
        if q.subject is None or any(
            (x == a or (x,a) in state.reaches) and (y == b or (b,y) in state.reaches)
            for x,y in paths
        ):
            relevant.append((a,b))
            keep.append(ids[0])
            repeated.extend(ids[1:])
        else:
            unrelated.extend(ids)
    # Equivalence of reachable comparisons (including the negative question)
    # is stronger than agreement on the winning answer. Retain the full
    # original support for alternative derivations and later corrections.
    smaller = _order(people, relevant)
    if (smaller is None or smaller.reaches & required_pairs != paths or
            {a for a,_ in _witnesses(smaller, q)} != set(values)):
        raise RuntimeError("Lost a dependency while projecting an event")
    return Reading("settled" if len(values)==1 else "open", values, required,
                   tuple(w for _,w in alternatives), support, tuple(foreign),
                   tuple(repeated), tuple(unrelated), tuple(keep))
