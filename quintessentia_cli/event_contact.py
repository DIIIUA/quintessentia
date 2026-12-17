"""Which missing observation could change the local result?

Rows are complete realizations, not independent votes. No probabilities,
answer words, scores or token IDs enter this calculation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .event_projection import project
from .event_relation import _order


@dataclass(frozen=True)
class Change:
    # Two neighbouring rows, addressed both at the complete level and
    # at the level of the observation. The two directions stay distinct.
    participants: tuple
    rows: tuple
    groups: tuple


@dataclass(frozen=True)
class Inspection:
    projection: object
    images: tuple
    changes: tuple


def inspect(people, support, paths, query):
    """A certificate for first/last and pairwise order in a finite strict order.

    Different minimal elements can occupy the first two places in either
    order. The dual argument works at the end. For a restricted pair, put
    the union of its strict ancestors first. If the pair is incomparable,
    that prefix is closed, and the remaining suffix can be kept identical.

    Conversely, a single adjacent swap changing the requested observation
    must exchange its two possible occupants, and must change the image.
    Thus we need no enumeration of all linear extensions. Every comparison
    listed here is necessary if only direct comparisons can be observed.
    """
    view = project(people, support, paths, query, allow_which=True)
    if view is None:
        return None
    order = _order(people, ((a,b) for a,b,_ in support))
    if order is None:
        return None
    names = view.occupants
    images = tuple(p if query.subject is None else p == query.subject for p in names)
    index = {p:i for i,p in enumerate(paths)}
    if len(index) != len(paths):
        return None
    changes = []
    # Use one stable topological order from the cover. The chosen suffix
    # is only a witness and has no authority to decide between alternatives.
    for i,j in combinations(range(len(names)), 2):
        if images[i] == images[j]:
            continue
        a,b = names[i],names[j]
        rest = tuple(x for x in paths[0] if x not in (a,b))
        if query.position == "before":
            prefix = tuple(x for x in rest if (x,a) in order.reaches or (x,b) in order.reaches)
        else:
            prefix = rest if query.position == "last" else ()
        suffix = tuple(x for x in rest if x not in prefix)
        left = prefix + (a,b) + suffix
        right = prefix + (b,a) + suffix
        if query.position == "last":
            left, right = right, left
        pair = tuple(index.setdefault(p, len(index)) for p in (left, right))
        changes.append(Change((a,b),pair,(i,j)))
    # Return through the original proof including every occurrence. Check
    # each new row against all constraints, even those outside the target.
    complete = project(people, support, tuple(index), query, allow_which=True)
    if complete is None or complete.occupants != names:
        return None
    for change in changes:
        if any(row not in complete.groups[g][1] for row,g in zip(change.rows,change.groups)):
            return None
    return Inspection(complete, images, tuple(changes))
