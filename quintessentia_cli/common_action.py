"""Actions justified before an unobserved alternative becomes known.

The caller supplies complete admissible realizations (or a proven sufficient
cover). No ranking, vocabulary, model prediction or probability is assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable


@dataclass(frozen=True)
class Case:
    origin: Hashable
    observed: Hashable
    actions: frozenset

    def __post_init__(self):
        object.__setattr__(self, "actions", frozenset(self.actions))


@dataclass(frozen=True)
class Cell:
    observed: Hashable
    cases: tuple[Case, ...]
    possible: frozenset
    common: frozenset

    def evidence(self, action):
        """Both projections carry actual case addresses, including repeats."""
        keep, oppose = [], []
        for case in self.cases:
            (keep if action in case.actions else oppose).append(case.origin)
        return tuple(keep), tuple(oppose)


def partition(cases):
    """Group by information available at the point of action.

    Empty input has no cell. A cell with no common action is different:
    there is evidence that no single action will serve all these cases.
    """
    groups, seen = {}, set()
    for case in cases:
        if case.origin in seen:
            raise ValueError("Duplicate case address")
        seen.add(case.origin)
        groups.setdefault(case.observed, []).append(case)
    cells = []
    for observation, rows in groups.items():
        possible = frozenset().union(*(r.actions for r in rows))
        common = rows[0].actions
        for row in rows[1:]:
            common = common & row.actions
        cells.append(Cell(observation, tuple(rows), possible, common))
    return tuple(cells)


def place_cell(view, query):
    """Return through the same event and the same query, never its outcome.

    One full order may justify naming its occupant. In a yes/no enquiry, the
    local observation is membership of the named subject. Whether one or all
    witnesses matter is decided by the question one level above.
    """
    fact = (view.event, view.position, view.participants, view.support)
    rows = [None] * len(view.paths)
    for occupant, indices in view.groups:
        observation = occupant if query.subject is None else query.subject == occupant
        for i in indices:
            if rows[i] is not None:
                raise ValueError("Two observations for the same order")
            rows[i] = Case(i, fact, (observation,))
    if not rows or any(r is None for r in rows):
        raise ValueError("Incomplete cover")
    cell, = partition(rows)
    return cell
