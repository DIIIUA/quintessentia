"""Query-independent witnesses for a verified, finite, strict partial order."""
from __future__ import annotations

from .event_relation import _order


def cover(people, support):
    """Return at most 2*n extensions from the complete one-event support.

    An element can be placed immediately after its ancestors, or immediately
    before its descendants. These sets are predecessor/successor closed.
    Stable partition of any extension therefore produces two valid orders,
    witnessing both orientations for every incomparable pair. This preserves
    first/last/before questions, NOT arbitrary conjunctions or frequencies.
    All occurrence addresses stay on support for withdrawal before rebuilding.
    """
    if not 2 <= len(people) <= 32 or len(set(people)) != len(people):
        raise ValueError("Expected distinct participants")
    edges = {(a, b) for a, b, origins in support if origins}
    if len(edges) != len(support) or any(a not in people or b not in people for a,b in edges):
        raise ValueError("Expected one verified support per edge")
    # Keep declaration order as the tie convention independent of fact order.
    order = _order(people, ((a,b) for a in people for b in people if (a,b) in edges))
    if order is None:
        return ()
    seq, reach = order.sequence, order.reaches
    paths = {}
    for p in people:
        others = tuple(v for v in seq if v != p)
        for left in ({v for v in others if (v,p) in reach},
                     {v for v in others if (p,v) not in reach}):
            path = tuple(v for v in others if v in left) + (p,) + tuple(v for v in others if v not in left)
            paths[path] = None
    return tuple(paths)


def render(event, paths, russian):
    title = "Возможные порядки" if russian else "Possible orders"
    rows = ["  ".join(f"{i}. {name}" for i, name in enumerate(path, 1)) for path in paths]
    return "\n\n[" + title + " · " + event + "]\n" + "\n".join(rows) + "\n"


def encode(tokenizer, text, room):
    """No truncation, unknown symbols, special tokens or ambiguous round trips."""
    try:
        ids = tuple(tokenizer(text, add_special_tokens=False).input_ids)
        if not 0 < len(ids) <= room or set(ids).intersection(tokenizer.all_special_ids):
            return ()
        decoded = tokenizer.decode(list(ids), skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        return ids if decoded == text else ()
    except (TypeError, ValueError, UnicodeError, AttributeError, NotImplementedError):
        return ()
