"""Project the information needed to distinguish admissible actions.

This is an optional adapter for the existing strict-order grammar. It does
not set logits. All intervention is in the disposable reading.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from . import contact_read
from .common_action import place_cell
from .event_contact import inspect


@dataclass(frozen=True)
class Basis:
    # Indices into the complete uncompressed proof retained by the caller.
    chosen: tuple
    origins: tuple
    distinct: int


def basis(proof, query):
    """Keep one representative per occupant plus the endpoints of critical swaps.

    Conditions with the same local action do not count as independent votes.
    The discarded examples are still addressable in the proof. Reproject on
    a change of question or provenance. Do not reuse this for conjunctions.
    """
    v = proof.projection
    cell = place_cell(v, query)
    if cell.possible != frozenset(proof.images):
        return None
    keep = set()
    if not cell.common:
        # An actual disagreement must have a pair of complete witnesses
        # whose remaining relative order is unchanged.
        if not proof.changes:
            return None
        for change in proof.changes:
            a, b = change.rows
            left, right = cell.cases[a].actions, cell.cases[b].actions
            if left == right or not left or not right:
                return None
            keep.update((a, b))
    elif proof.changes:
        return None
    origins = []
    for _, group in v.groups:
        if not keep.intersection(group):
            keep.add(min(group, key=v.paths.__getitem__))
        origins.append(tuple(group))
    chosen = tuple(sorted(keep, key=v.paths.__getitem__))
    return Basis(chosen, tuple(origins), len(cell.possible))


def criterion(mode, russian):
    if mode != "which":
        return contact_read.requirement(mode, russian)
    if russian:
        return ("Называть человека можно, только если во всех допустимых случаях "
                "это один и тот же человек. Иначе укажи на нехватку сведений.")
    return ("Name a person only if the same person holds the position in every "
            "admissible case. Otherwise express the lack of information.")


def distinction(russian, *, paths=2):
    if paths > 2:
        if russian:
            return ("Показанные порядки согласуются с одними и теми же данными. "
                    "Для различения вариантов нужны дополнительные сведения.")
        return ("The displayed orders fit the same evidence. "
                "Distinguishing between alternatives requires further information.")
    if russian:
        return "Оба порядка согласуются с одними и теми же данными. Чтобы различить их, нужен дополнительный факт."
    return "Both orders fit the same evidence. Distinguishing them requires another fact."


@dataclass(frozen=True)
class CommonReturn(contact_read.Return):
    evidence: tuple
    identification: bool = True

    def __post_init__(self):
        super().__post_init__()
        if len(self.evidence) != int(self.identification and bool(self.comparisons)):
            raise ValueError("Missing or ungrounded observation")
        if self.evidence:
            a, b = self.evidence[0]
            if not self.comparisons[-1][1] <= a < b <= self.check[0]:
                raise ValueError("Unordered evidence address")

    @property
    def other(self):
        return super().other + self.evidence

    def edits(self, start, count):
        # The old criterion read each comparison. A new observation reads
        # those comparisons first. Only that return is directly exposed to
        # the criterion, alongside any unpaired observations.
        edits = list(super().edits(start, count))
        if self.evidence:
            lo, hi = self.evidence[0]
            if max(start, lo) < min(start+count, hi):
                edits.append((max(start, lo), min(start+count, hi),
                              self.lower.sources + self.lower.targets))
            a, b = self.check
            if max(start, a) < min(start+count, b):
                edits.append((max(start, a), min(start+count, b), self.comparisons))
        return tuple(edits)


def assemble(tokenizer, people, support, paths, query, start, room, russian):
    proof = inspect(people, support, paths, query)
    if proof is None:
        return None
    selected = basis(proof, query)
    if selected is None:
        return None
    representatives = tuple(proof.projection.paths[i] for i in selected.chosen)
    # Reopen and verify every required contact on the smaller representation.
    # A changed base path may change the tail of a witness, so keep the
    # original certificates and only remap addresses, then check coverage.
    from .event_projection import project
    from .event_contact import Inspection, Change
    v = project(people, support, representatives, query, allow_which=True)
    if v is None or v.occupants != proof.projection.occupants:
        return None
    cell = place_cell(v, query)
    if cell.possible != frozenset(proof.images):
        return None
    remap = {old: new for new, old in enumerate(selected.chosen)}
    changes = tuple(Change(c.participants, tuple(remap[j] for j in c.rows), c.groups)
                    for c in proof.changes)
    if any(row not in v.groups[g][1] for c in changes for row,g in zip(c.rows,c.groups)):
        return None
    review = Inspection(v, proof.images, changes)
    # A counterexample can decide necessity without deciding which order
    # occurred. Only identification requires a measurement of that order.
    # For a property of the set, the criterion reads the comparisons directly.
    identify = query.modality == "which"
    evidence = distinction(russian, paths=len(v.paths)) if identify and not cell.common else ""
    link = partial(CommonReturn, identification=identify)
    return contact_read.render_review(tokenizer, review, query, start, room, russian,
                                      criterion(query.modality, russian), evidence, link)
