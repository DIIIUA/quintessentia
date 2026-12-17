"""Return an address in the role assigned by the *current* question.

The role of a possible case is independent of whether that case is feasible.
Keep both readings. No observed truth value, answer token or score is used
to decide how to route the intermediate rows.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from .contact_read import addresses
from .event_paths import encode
from .grounded_read import Grounded


@dataclass(frozen=True)
class Roles:
    """A partition of hypothetical local actions, including excluded ones."""
    support: tuple[int, ...]
    counter: tuple[int, ...]
    mode: str

    @property
    def active(self):
        return 0 if self.mode == "can" else 1

    @property
    def groups(self):
        return self.support, self.counter

    def __post_init__(self):
        members = self.support + self.counter
        if (self.mode not in ("can", "must") or not self.support or not self.counter
                or sorted(members) != list(range(len(members)))):
            raise ValueError("Two disjoint roles must cover the complete domain")


@dataclass(frozen=True)
class RoleContact(Grounded):
    roles: Roles
    slots: tuple

    def __post_init__(self):
        if (len(self.slots) != 2 or len(self.rows) != len(self.grounds)
                or len(self.rows) != sum(map(len, self.roles.groups))
                or self.focus != self.roles.groups[self.roles.active]):
            raise ValueError("Misaligned role addresses")
        last = self.rows[-1][1]
        for lo, hi in self.slots:
            if not last <= lo < hi <= self.previous.check[0]:
                raise ValueError("The role must lie between its premises and the criterion")
            last = hi

    @property
    def other(self):
        # Only the criterion, not a bypass from a later suffix.
        return super().other + self.slots

    def relay(self, start, stop):
        # Give each role its premises. Keep their origins one level below.
        edits = []
        hidden = self.facts + self.previous.other
        for i, (a, b) in enumerate(self.slots):
            lo, hi = max(a, start), min(b, stop)
            if lo < hi:
                keep = self.roles.groups[i]
                reject = tuple(v for j, v in enumerate(self.rows) if j not in keep)
                edits.append((lo, hi, hidden + reject + self.slots[:i]))
        return tuple(edits)

    def returns(self, start, stop):
        a, b = self.previous.check
        lo, hi = max(a, start), min(b, stop)
        if lo >= hi:
            return ()
        # Suppress the old direct links through observation rows as well.
        # This does not eliminate implicit paths such as recurrent memory.
        denied = self.previous.other + self.rows + (self.slots[1-self.roles.active],)
        return ((lo, hi, denied),)

    def edits(self, start, count):
        return super().edits(start, count) + self.relay(start, start+count)


def layout(query, contact):
    if query.modality not in ("can", "must") or query.subject is None:
        return None
    members = tuple(g.participant for g in contact.grounds)
    if (len(members) < 2 or len(set(members)) != len(members)
            or query.subject not in members or len(contact.rows) != len(members)):
        return None
    if query.position == "before":
        if len(members) != 2 or set(members) != {query.subject, query.other}:
            return None
    elif query.position not in ("first", "last") or query.other is not None:
        return None
    own = (members.index(query.subject),)
    roles = Roles(own, tuple(i for i in range(len(members)) if i not in own), query.modality)
    return roles if roles.groups[roles.active] == contact.focus else None


def bind(tokenizer, query, ids, contact, start, room, russian):
    """Refine only a complete, verified v24 reading. Fall back atomically."""
    if type(contact) is not Grounded or start + len(ids) != contact.end:
        return None
    roles = layout(query, contact)
    if roles is None:
        return None
    titles = (("Пример в пользу условия", "Пример против условия") if russian
              else ("Case for the claim", "Case against the claim"))
    offset = contact.previous.check[0] - start
    if not 0 < offset < len(ids):
        return None
    try:
        def decode(seq):
            return tokenizer.decode(list(seq), skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        before, after = decode(ids[:offset]), decode(ids[offset:])
        if before + after != decode(ids) or not before.endswith("\n"):
            return None
    except (ValueError, TypeError, AttributeError, NotImplementedError):
        return None
    insert = "\n".join(titles) + "\n\n"
    text = before + insert + after
    full = encode(tokenizer, text, room)
    size = len(full) - len(ids)
    if (size <= 0 or full[:offset] != tuple(ids[:offset])
            or full[offset+size:] != tuple(ids[offset:])):
        return None
    lines = tuple(m for m in re.finditer(r"[^\n]+", text)
                  if len(before) <= m.start() < len(before)+len(insert))
    if tuple(m[0] for m in lines) != titles:
        return None
    slots = addresses(tokenizer, text, full, start, lines)
    if not slots or slots[0][0] != start+offset or slots[-1][1] > start+offset+size:
        return None
    end = start + len(full)
    prev = contact.previous
    link = replace(prev, end=end, lower=replace(prev.lower, end=end),
                   check=tuple(x+size for x in prev.check))
    return full, RoleContact(link, contact.facts, contact.rows, contact.grounds,
                             contact.focus, roles, slots)
