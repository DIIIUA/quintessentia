"""Bind the two directions in a comparison to their actual witnesses.

Only query/key addresses in the disposable causal pass change. The same
complete alternatives, prompt, auxiliary tokens and weights are retained.
"""
from __future__ import annotations

from dataclasses import dataclass

from .common_action import place_cell
from .common_read import CommonReturn


@dataclass(frozen=True)
class Fork:
    # Both spans include their own words, never part of the arrow.
    clauses: tuple
    owners: tuple
    # None preserves both directions for identification.
    focus: int | None


@dataclass(frozen=True)
class DirectedReturn(CommonReturn):
    forks: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        if not self.forks or len(self.forks) != len(self.comparisons):
            raise ValueError("Every pair needs a direction")
        for (a, b), parents, fork in zip(self.comparisons, self.parents, self.forks):
            (lo, mid), (tail, hi) = fork.clauses
            if lo != a or hi != b or not lo < mid < tail < hi:
                raise ValueError("Comparison is not separable")
            if len(fork.owners) != 2 or set(fork.owners) != set(parents):
                raise ValueError("Mismatched comparison owners")
            if fork.focus not in ((None,) if self.identification else (0, 1)):
                raise ValueError("Unknown direction of return")

    def edits(self, start, count):
        base = super().edits(start, count)
        stop = start + count
        if stop <= self.comparisons[0][0] or start >= self.check[1]:
            return base
        return base + self.bindings(start, stop) + self.returns(start, stop)

    def bindings(self, start, stop):
        """At the local comparison, read an endpoint through its own row."""
        out = []
        for fork in self.forks:
            (a, b), (c, d) = fork.clauses
            left, right = (self.lower.targets[k] for k in fork.owners)
            if max(a, start) < min(b, stop):
                out.append((max(a, start), min(b, stop), (right,)))
            if max(c, start) < min(d, stop):
                # Direct access through the arrow would reintroduce the
                # other endpoint even when the outcome row is excluded.
                out.append((max(c, start), min(d, stop), (left, (a, c))))
        return tuple(out)

    def returns(self, start, stop):
        """Route the pending requirement through the appropriate clause."""
        a, b = max(self.check[0], start), min(self.check[1], stop)
        if a >= b or self.identification:
            return ()
        denied = []
        for fork in self.forks:
            (lo, mid), (tail, hi) = fork.clauses
            denied.append((mid, hi) if fork.focus == 0 else (lo, tail))
        return ((a, b, tuple(denied)),)


def _split(tokenizer, ids, span, start, lhs, rhs):
    lo, hi = span
    if not start <= lo < hi <= start + len(ids):
        return None
    part = list(ids[lo-start:hi-start])

    def decode(values):
        return tokenizer.decode(values, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    # Match original ID slices exactly. A token spanning the arrow and a
    # participant cannot be assigned to either role with this tokenizer.
    if decode(part) != lhs + " ↔ " + rhs:
        return None
    left = next((j for j in range(1, len(part)-1) if decode(part[:j]) == lhs), None)
    if left is None:
        return None
    for right in range(left+1, len(part)):
        separator = decode(part[left:right])
        if separator not in (" ↔", " ↔ "):
            continue
        if decode(part[right:]) == ("" if separator.endswith(" ") else " ") + rhs:
            return ((lo, lo+left), (lo+right, hi))
    return None


def bind(tokenizer, verified, query, start, russian):
    """Join each clause by its order, never by row number or name length.

    For last place, the two rows are listed by their *last* occupant.
    Their before-relations are therefore reversed relative to the labels.
    Fail closed to the verified common reading on any ambiguous address.
    """
    ids, view, link = verified
    if not link.parents or query.modality not in ("which", "must", "can"):
        return None
    if (view.event != query.event or view.position != query.position
            or link.identification != (query.modality == "which")
            or len(link.lower.targets) != len(view.paths)
            or link.end != start + len(ids)):
        return None
    cell = place_cell(view, query)
    owner = {j:p for p,group in view.groups for j in group}
    relation = " раньше " if russian else " before "
    forks = []
    for span, (i, j) in zip(link.comparisons, link.parents):
        a, b = owner[i], owner[j]
        x, y = view.paths[i], view.paths[j]
        diff = [k for k, (p, q) in enumerate(zip(x, y)) if p != q]
        if (len(diff) != 2 or diff[1] != diff[0]+1 or a == b
                or {x[diff[0]], x[diff[1]]} != {a, b}
                or y[diff[0]] != x[diff[1]] or y[diff[1]] != x[diff[0]]):
            return None
        owners = (i,j) if x[diff[0]] == a else (j,i)
        if cell.cases[i].actions == cell.cases[j].actions:
            return None
        focus = None
        if not link.identification:
            # Only a witness can establish an existential, only a
            # counterexample can disprove a universal. No label/ID is sent.
            needed = query.modality == "can"
            found = [k for k, row in enumerate(owners) if needed in cell.cases[row].actions]
            if len(found) != 1:
                return None
            focus = found[0]
        try:
            clauses = _split(tokenizer, ids, span, start, a+relation+b, b+relation+a)
        except (ValueError, TypeError, UnicodeError, NotImplementedError, AttributeError):
            return None
        if clauses is None:
            return None
        forks.append(Fork(clauses, owners, focus))
    return DirectedReturn(link.end, link.lower, link.comparisons, link.parents,
                          link.check, link.evidence, link.identification, tuple(forks))
