"""Address a local result through its own antecedents in a causal read.

A Binding has no access to text, weights, logits or the answer. Rows at
the two levels are ordered, non-overlapping absolute half-open intervals.
Its groups are inverse images of one observable on complete realizations.
"""
from dataclasses import dataclass
import re

from . import event_paths
from .event_projection import project
from .witness_read import partition


@dataclass(frozen=True)
class Binding:
    end: int
    sources: tuple
    targets: tuple
    groups: tuple
    focus: tuple

    def __post_init__(self):
        prev = 0
        for start, stop in self.sources + self.targets:
            if not prev <= start < stop <= self.end:
                raise ValueError("Unordered or overlapping row address")
            prev = stop
        if (not self.sources or not self.targets or len(self.groups) != len(self.targets)
                or not all(self.groups)
                or sorted(j for group in self.groups for j in group) != list(range(len(self.sources)))
                or not self.focus or len(set(self.focus)) != len(self.focus)
                or not set(self.focus) <= set(range(len(self.targets)))):
            raise ValueError("Expected a complete partition and a supported focus")

    @property
    def other(self):
        # The suffix can still use the prompt and all non-row keys. Route
        # the evidence in the row spans through the intermediate level.
        return self.sources + tuple(span for i, span in enumerate(self.targets) if i not in self.focus)

    def edits(self, start, count):
        """Absolute query intervals paired with earlier, disallowed keys."""
        stop = start + count
        if stop <= self.targets[0][0] or len(self.targets) == 1:
            return ()
        out = []
        for (a, b), group in zip(self.targets, self.groups):
            lo, hi = max(start, a), min(stop, b)
            if lo < hi:
                blocked = tuple(s for j, s in enumerate(self.sources) if j not in group)
                out.append((lo, hi, blocked))
        return tuple(out)


def _addresses(tokenizer, text, ids, start, rows):
    """Bind occurrences, never a global search for a person's name."""
    try:
        t = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = tuple(t.offset_mapping)
        if tuple(t.input_ids) != ids or len(offsets) != len(ids):
            return None
        result = []
        prev = 0
        for row in rows:
            indices = [j for j,(a,b) in enumerate(offsets) if a < row.end() and b > row.start()]
            if not indices:
                return None
            lo, hi = indices[0], indices[-1] + 1
            if (lo < prev or offsets[lo][0] != row.start() or offsets[hi-1][1] != row.end()
                    or any(not row.start() <= a <= b <= row.end() for a,b in offsets[lo:hi])
                    or tokenizer.decode(list(ids[lo:hi]), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False) != row[0]):
                return None
            result.append((start+lo, start+hi))
            prev = hi
        return tuple(result)
    except (ValueError, TypeError, AttributeError, NotImplementedError, UnicodeError):
        return None


def assemble(tokenizer, people, support, paths, query, start, room, russian):
    projection = project(people, support, paths, query, allow_which=True)
    if projection is None:
        return None
    # Keep the full cover, including both successes and failures. One line
    # per intermediate address makes the join independent of name token count.
    title = projection.title(russian)
    label = "Возможные участники" if russian else "Possible occupants"
    text = (event_paths.render(query.event, paths, russian) + "\n" + title + "\n"
            + label + "\n" + "\n".join(projection.occupants) + "\n")
    ids = event_paths.encode(tokenizer, text, room)
    if not ids:
        return None
    lines = tuple(re.finditer(r"[^\n]+", text))
    n = len(paths)
    if len(lines) != 3 + n + len(projection.groups):
        return None
    rows = lines[1:n+1]
    names = lines[n+3:]
    if (tuple(m[0] for m in names) != projection.occupants
            or any(m[0] != "  ".join(f"{i}. {p}" for i,p in enumerate(path, 1))
                   for m,path in zip(rows, paths))):
        return None
    addresses = _addresses(tokenizer, text, ids, start, rows + names)
    if addresses is None:
        return None
    sides = partition(projection.occupants, lambda name: name == query.subject, query.modality)
    focus = sides[0] if sides else tuple(range(len(names)))
    contact = Binding(start+len(ids), addresses[:n], addresses[n:],
                      tuple(group for _, group in projection.groups), focus)
    return ids, projection, contact
