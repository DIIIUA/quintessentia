"""One level above a literal prefix reader: has its *question* actually ended?

The additional read has no authority while the answer is unrecognized. A
content split must be witnessed in the current field, not inferred from the
confidence of either pass. No token IDs or probabilities are proposed.
"""
from __future__ import annotations

import re

from .source_relation import _FIELD, _UNSAFE


_SPEAKER = re.compile(
    r"(?i)\b(?:(?P<user>user|пользовател(?:ь|я|ю|ем|е))|"
    r"(?P<assistant>assistant|ассистент(?:а|у|ом|е)?)|"
    r"(?P<other>system|tool|систем(?:а|ы|е|ой|у)|инструмент(?:а|у|ом|е)?))\b"
)


def forks(value, alternatives):
    """Ordered common words and the incompatible acts still available there."""
    path = value.split()
    out = {}
    for other in alternatives:
        rival = other.split()
        n = 0
        while n < min(len(path), len(rival)) and path[n] == rival[n]:
            n += 1
        if n and (n != len(path) or n != len(rival)):
            key = " ".join(path[:n])
            relation = ("end" if n == len(path) else "extend" if n == len(rival)
                        else "diverge")
            out.setdefault(key, set()).add(relation)
    return out


def _word(s):
    return re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", re.IGNORECASE)


class Review:
    """An ordered, request-local observation of the first expression only.

    The direct reader remains responsible for literal output. When syntax
    fails, its failure remains visible. A dormant read may only contribute
    on a later shared boundary, for the decision at that boundary.
    """
    def __init__(self, key, selected, values, messages, stop, owners=()):
        self.branches = forks(selected, values)
        self.field = _word(key)
        # An explicit speaker in the reply is a second address. It can
        # invalidate a reading but cannot authorize a new source. A role
        # with competing records still needs a position to distinguish them.
        self.owners = set(owners)
        names = set()
        for row in messages[1:-1] if messages[0]["role"] == "system" else messages[:-1]:
            for clause in re.split(r"[;\n]", row["content"]):
                parsed = _FIELD.fullmatch(clause.strip())
                if parsed and parsed[1].casefold() != key.casefold():
                    names.add(parsed[1])
                elif parsed and parsed[2].strip() != selected:
                    self.owners.discard(row["role"])
        self.others = [_word(name) for name in names]
        self.records = [_word(value) for value in values]
        self.ids = []
        # A resource ceiling, not evidence of completion. Never retain
        # speculative KV past the original request's decode reservation.
        self.limit = min(stop, 2048)
        self.dormant = False
        self.steps = 0
        self.last = "direct"
        self.pivot = None
        self.actions = ()
        self.silent = self.decisions = 0
        self.selected = selected
        self.values = values
        self.entry = None

    def retire(self, reason):
        self.ids.clear()
        self.entry = None
        self.last = reason
        return False

    def advance(self, direct, token):
        self.steps += 1
        self.ids.append(token)
        if not self.dormant:
            if direct.advance(token):
                return True
            if direct.status[1] != "outside":
                return self.retire("literal_end")
            self.dormant = True
        if self.steps > self.limit:
            return self.retire("budget")
        try:
            text = direct.tokenizer.decode(self.ids, skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
        except (ValueError, TypeError, UnicodeError, AttributeError):
            return self.retire("unknown")
        if not isinstance(text, str):
            return self.retire("unknown")
        if self.entry is not None:
            # A single word may span several IDs. End the authority when
            # the accepted suffix distinguishes the readings, never by
            # counting the number of subword pieces.
            if not text.startswith(self.entry):
                return self.retire("unknown")
            tail = text[len(self.entry):]
            if (self.remaining.startswith(tail) and
                    any(other.startswith(tail) for other in self.rivals)):
                self.decisions += 1
                return True
            return self.retire("spent")
        if _UNSAFE.search(text) or re.search(r"[.!?;:\n\r=…]", text):
            return self.retire("boundary")
        if any(pattern.search(text) for pattern in self.others):
            return self.retire("other_field")
        labels = list(self.field.finditer(text))
        if len(labels) > 1:
            return self.retire("ambiguous")
        matches = [prefix for prefix in self.branches
                   if text.endswith(" " + prefix) or text == prefix]
        if len(matches) == 1 and len(labels) == 1:
            prefix = matches[0]
            start = len(text) - len(prefix)
            if labels[0].end() < start and not any(p.search(text[:start]) for p in self.records):
                # Check the complete lead only at the real fork. A role
                # name inside a field name or value is data, not a speaker.
                lead = text[:labels[0].start()] + " " + text[labels[0].end():start]
                stated = [m.lastgroup for m in _SPEAKER.finditer(lead)]
                if stated and (len(stated) != 1 or stated[0] not in self.owners):
                    return self.retire("speaker_unresolved")
                self.pivot = self.steps
                self.actions = tuple(sorted(self.branches[prefix]))
                self.last = "contact"
                self.entry = text
                self.remaining = self.selected[len(prefix):]
                self.rivals = tuple(x[len(prefix):] for x in self.values
                                    if x != self.selected and (x == prefix or x.startswith(prefix + " ")))
                self.decisions += 1
                return True
        if matches or any(p.search(text) for p in self.records):
            return self.retire("unaddressed")
        self.silent += 1
        self.last = "dormant"
        return True

    @property
    def controls(self):
        return not self.dormant or self.last == "contact"

    def stats(self):
        return dict(state=self.last, silent_inputs=self.silent, contact_after=self.pivot,
                    requirement=self.actions, committed_inputs=self.steps,
                    decisions=self.decisions)
