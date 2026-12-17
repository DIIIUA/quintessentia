"""Common endpoint of a set of whole paths in one verified event.

A question can name a position in the whole event, or the first position
in the restriction to two people. Keep the fibres of the map back to the
witnesses. No answer word, candidate ID, or probability enters this module.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Endpoint:
    event: str
    position: str
    participants: tuple
    support: tuple
    paths: tuple
    groups: tuple

    @property
    def occupants(self):
        return tuple(p for p, _ in self.groups)

    def title(self, russian):
        if self.position == "before":
            item = ("Раньше из пары " if russian else "Earlier of ") + ", ".join(self.participants)
        elif self.position == "first":
            item = "Первое место" if russian else "First place"
        else:
            item = "Последнее место" if russian else "Last place"
        return f"[{self.event} · {item}]"

    def render(self, russian):
        label = "Возможные участники" if russian else "Possible occupants"
        return f"\n\n{self.title(russian)}\n{label}: " + ", ".join(self.occupants) + "\n"


def project(people, support, paths, query, *, allow_which=False):
    """Collapse only a single observable, checked in the reverse direction.

    Forward: each full path determines an occupant. Reverse: every possible
    occupant must be backed by at least one such path. In a finite strict
    partial order a member may be first iff no one must precede them in
    the chosen subset, including via participants outside the subset.
    """
    named = query.modality in ("can", "must") and query.subject in people
    open_place = (allow_which and query.modality == "which" and query.subject is None
                  and query.position in ("first", "last"))
    if (not (named or open_place)
            or query.position not in ("before", "first", "last")
            or not support or not paths):
        return None
    pair = query.position == "before"
    if pair and (query.other not in people or query.other == query.subject):
        return None
    if not pair and query.other is not None:
        return None
    roster = set(people)
    if len(roster) != len(people):
        return None
    participants = tuple(p for p in people if not pair or p in (query.subject, query.other))
    reverse = query.position == "last"
    # Independent closure check. No reliance on the order used by cover().
    earlier = {p: set() for p in people}
    for a, b, origins in support:
        if a not in roster or b not in roster or not origins:
            return None
        if reverse:
            a, b = b, a
        earlier[b].add(a)
    for pivot in people:
        for p in people:
            if pivot in earlier[p]:
                earlier[p].update(earlier[pivot])
    active = set(participants)
    eligible = {p for p in participants if not earlier[p].intersection(active)}
    groups = {p: [] for p in participants}
    for index, path in enumerate(paths):
        if len(path) != len(people) or set(path) != roster:
            return None
        pos = {p: k for k, p in enumerate(path)}
        if any(pos[a] >= pos[b] for a, b, _ in support):
            return None
        at = (max if reverse else min)(participants, key=pos.__getitem__)
        groups[at].append(index)
    fibres = tuple((p, tuple(ii)) for p, ii in groups.items() if ii)
    if {p for p, _ in fibres} != eligible:
        return None
    return Endpoint(query.event, query.position, participants, tuple(support), tuple(paths), fibres)
