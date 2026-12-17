"""Return the condition of a pending decision through its immediate participants.

The disposable view may inspect a different order without claiming it occurred.
Each comparison reads both of its own witnesses. The suffix sees a common
review of the original requirement. This constrains only direct row access.
"""
from dataclasses import dataclass
import re

from . import event_paths
from .adjacent_read import Binding
from .event_contact import inspect


@dataclass(frozen=True)
class Return:
    end: int
    lower: Binding
    comparisons: tuple
    parents: tuple
    check: tuple

    def __post_init__(self):
        if (not self.check or self.lower.end != self.end
                or len(self.comparisons) != len(self.parents)):
            raise ValueError("Incomplete comparison")
        last = self.lower.targets[-1][1]
        for a,b in self.comparisons + (self.check,):
            if not last <= a < b <= self.end:
                raise ValueError("Unordered review addresses")
            last = b
        for pair in self.parents:
            if (len(pair) != 2 or len(set(pair)) != 2
                    or not set(pair) <= set(range(len(self.lower.targets)))):
                raise ValueError("Expected two different witness addresses")

    @property
    def other(self):
        return self.lower.sources + self.lower.targets + self.comparisons

    def edits(self, start, count):
        # A row may straddle any number of chunks. Each edit affects only
        # queries in this interval and keys strictly before the given row.
        changes = list(self.lower.edits(start, count))
        stop = start + count
        def deny(row, keys):
            a,b = max(row[0],start), min(row[1],stop)
            if a < b and keys:
                changes.append((a,b,keys))
        src, targets = self.lower.sources, self.lower.targets
        for k,(span,pair) in enumerate(zip(self.comparisons,self.parents)):
            deny(span, src + tuple(t for j,t in enumerate(targets) if j not in pair)
                 + self.comparisons[:k])
        # A comparison stands for the two observations it actually read.
        # Unpaired observations remain readable. Never suppress their evidence.
        paired = {i for pair in self.parents for i in pair}
        deny(self.check, src + tuple(t for j,t in enumerate(targets) if j in paired))
        return tuple(changes)


def requirement(mode, russian):
    # Fixed semantics of the question, independent of truth, participants
    # and number of branches. No label to emit is specified.
    if russian:
        return {
            "which": "Критерий для имени — одно и то же имя во всех допустимых порядках.",
            "must": "Условие вопроса должно выполняться во всех допустимых порядках.",
            "can": "Достаточно хотя бы одного допустимого порядка с условием вопроса.",
        }[mode]
    return {
        "which": "Criterion for naming a person: the same person in every admissible order.",
        "must": "The condition in the question must hold in every admissible order.",
        "can": "One admissible order satisfying the condition in the question suffices.",
    }[mode]


def addresses(tokenizer, text, ids, start, rows):
    """Map ordered complete lines to exact ID occurrences in a single pass."""
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if tuple(enc.input_ids) != ids or len(enc.offset_mapping) != len(ids):
            return None
        loc = enc.offset_mapping
        j = 0
        result = []
        for row in rows:
            while j < len(ids) and loc[j][1] <= row.start():
                j += 1
            lo = j
            while j < len(ids) and loc[j][0] < row.end():
                a,b = loc[j]
                if not row.start() <= a < b <= row.end():
                    return None
                j += 1
            if (lo == j or loc[lo][0] != row.start() or loc[j-1][1] != row.end()
                    or tokenizer.decode(list(ids[lo:j]), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False) != row[0]):
                return None
            result.append((start+lo, start+j))
        return tuple(result)
    except (TypeError, AttributeError, ValueError, UnicodeError, NotImplementedError):
        return None


def assemble(tokenizer, people, support, paths, query, start, room, russian):
    review = inspect(people, support, paths, query)
    if review is None:
        return None
    return render_review(tokenizer, review, query, start, room, russian,
                         requirement(query.modality, russian))


def render_review(tokenizer, review, query, start, room, russian, question,
                  evidence="", link_type=Return):
    view = review.projection
    n = len(view.paths)
    changes = review.changes
    if 2*n + len(changes) + 1 > room:
        return None
    owner = {i:p for p,indices in view.groups for i in indices}
    targets = tuple(owner[j] for j in range(n))
    label = ("При неизменных остальных отношениях" if russian
             else "With every other comparison fixed")
    earlier = "раньше" if russian else "before"
    lines = tuple(f"{a} {earlier} {b} ↔ {b} {earlier} {a}"
                  for a,b in (c.participants for c in changes))
    text = (event_paths.render(query.event, view.paths, russian)
            + "\n" + view.title(russian) + "\n" + "\n".join(targets) + "\n"
            + (f"\n[{label}]\n" + "\n".join(lines) + "\n" if changes else "")
            + ("\n" + evidence + "\n" if evidence else "")
            + "\n" + question + "\n")
    ids = event_paths.encode(tokenizer, text, room)
    if not ids:
        return None
    rows = tuple(re.finditer(r"[^\n]+", text))
    if len(rows) != 3 + 2*n + len(lines) + int(bool(lines)) + int(bool(evidence)):
        return None
    extra = (evidence,) if evidence else ()
    selected = rows[1:n+1] + rows[n+2:n+2+n] + rows[-len(lines)-len(extra)-1:]
    expected = tuple("  ".join(f"{i}. {p}" for i,p in enumerate(path,1)) for path in view.paths)
    if tuple(v[0] for v in selected) != expected + targets + lines + extra + (question,):
        return None
    ranges = addresses(tokenizer,text,ids,start,selected)
    if not ranges:
        return None
    end = start + len(ids)
    lower = Binding(end,ranges[:n],ranges[n:2*n],tuple((j,) for j in range(n)),tuple(range(n)))
    cut = 2*n + len(lines)
    kwargs = {} if link_type is Return else {"evidence": ranges[cut:-1]}
    contact = link_type(end, lower, ranges[2*n:cut], tuple(c.rows for c in changes), ranges[-1], **kwargs)
    return ids, view, contact
