"""Address a comparison within a *verified* row cover. No language-model decisions."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Contact:
    # Absolute key intervals for mutually exclusive paths in the local read.
    end: int
    relevant: tuple
    other: tuple


def partition(rows, holds, mode):
    """Simultaneous positive and contrary support, never a frequency vote.

    A single positive instance can establish possibility. One exception can
    disprove necessity. Only a disagreement needs distinct attention addresses.
    The caller must first establish that the question is covered by these rows.
    """
    if mode not in ("can", "must"):
        return None
    positive, contrary = [], []
    for i, row in enumerate(rows):
        (positive if holds(row) else contrary).append(i)
    if not positive or not contrary:
        return None
    return (tuple(positive), tuple(contrary)) if mode == "can" else (tuple(contrary), tuple(positive))


def locate(tokenizer, ids, text, paths, query, start):
    if query.subject is None or query.position not in ("first", "last", "before"):
        return None
    def holds(path):
        if query.position == "before":
            return path.index(query.subject) < path.index(query.other)
        return path[0 if query.position == "first" else -1] == query.subject
    sides = partition(paths, holds, query.modality)
    if sides is None:
        return None
    # Verify the entire serialization and bind *occurrences*, including
    # repeated names. Never identify a path just from its first or last word.
    lines = list(re.finditer(r"[^\n]+", text))
    if len(lines) != 1 + len(paths):
        return None
    try:
        tagged = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = tuple(tagged.offset_mapping)
        if tuple(tagged.input_ids) != tuple(ids) or len(offsets) != len(ids):
            return None
        spans = []
        for line, path in zip(lines[1:], paths):
            expected = "  ".join(f"{i}. {name}" for i, name in enumerate(path, 1))
            if line[0] != expected:
                return None
            matches = [j for j,(a,b) in enumerate(offsets) if a < line.end() and b > line.start()]
            if not matches:
                return None
            lo, hi = matches[0], matches[-1] + 1
            if (spans and spans[-1][1] > start + lo or offsets[lo][0] != line.start()
                    or offsets[hi-1][1] != line.end()
                    or tokenizer.decode(list(ids[lo:hi]), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False) != expected):
                return None
            spans.append((start + lo, start + hi))
    except (ValueError, AttributeError, TypeError, NotImplementedError, UnicodeError):
        return None
    keep, other = sides
    return Contact(start + len(ids), tuple(spans[i] for i in keep), tuple(spans[i] for i in other))
