"""A request-local reading without direct evidence from a tentative line.

The caller declares the three roles. No content is synthesized, classified
by vocabulary, or treated as true. Both readings consume the same accepted
IDs. Only the second reading projects provisional content out of its inputs.
"""
from __future__ import annotations

from .conditional_read import ConditionalRead


def validate(labels):
    if (not isinstance(labels, tuple) or len(labels) != 3 or
            any(not isinstance(x, str) or not x or x.strip() != x
                or not x.isprintable() or "\ufffd" in x for x in labels)
            or any(i != j and x.startswith(y) for i, x in enumerate(labels)
                   for j, y in enumerate(labels))):
        raise ValueError("review_sections requires three distinct unambiguous line prefixes")
    return labels


class Sections:
    """Prefix-only parser. A merged boundary may never silently drop a fact."""

    def __init__(self, tokenizer, labels):
        self.tokenizer = tokenizer
        self.labels = validate(labels)
        self.line = 0
        self.in_body = False
        self.content = False
        self.text = ""
        self.ids = []
        self.hide = False
        self.expected = self.observations = self.steps = 0
        self.reason = None

    def stop(self, reason):
        self.reason = reason
        self.clear()
        return False

    def clear(self):
        self.ids.clear()
        self.text = ""
        self.hide = False

    def finish_line(self):
        return True

    def advance(self, token):
        if self.reason is not None:
            return False
        self.steps += 1
        self.hide = False
        self.ids.append(int(token))
        try:
            full = self.tokenizer.decode(self.ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        except (TypeError, ValueError, UnicodeError, AttributeError):
            return self.stop("decode")
        if not isinstance(full, str) or not full.startswith(self.text):
            return self.stop("realignment")
        # Do not mistake an incomplete UTF-8 codepoint for a distinct word.
        pending = full.endswith("\ufffd")
        if pending:
            full = full.rstrip("\ufffd")
        if "\ufffd" in full:
            return self.stop("encoding")
        tail = full[len(self.text):]
        self.text = full
        header = self.labels[self.line]
        if not self.in_body:
            if not header.startswith(full):
                return self.stop("unverified_header")
            if full == header and not pending:
                self.in_body = True
            return True

        if "\r" in tail:
            return self.stop("unsupported_break")
        if "\n" in tail:
            if self.line == 2:
                return self.stop("completed")
            if pending or tail.count("\n") != 1 or not tail.endswith("\n"):
                return self.stop("mixed_boundary")
            if self.line == 0 and tail != "\n":
                return self.stop("mixed_boundary")
            # A check and its trailing punctuation remain visible together.
            self.content |= bool(tail.strip())
            if not self.content:
                return self.stop("empty_section")
            if not self.finish_line():
                return self.stop("retained")
            self.line += 1
            self.in_body = self.content = False
            self.clear()
            return True
        if self.line == 0:
            self.hide = True
            self.expected += 1
        elif self.line == 1:
            self.observations += 1
        self.content |= bool(tail.strip())
        return True

    @property
    def deciding(self):
        return self.reason is None and self.line == 2 and self.in_body

    def stats(self):
        return dict(kind="provisional_sections", section=self.line, steps=self.steps,
                    proposed_positions=self.expected, check_positions=self.observations,
                    stop_reason=self.reason)


class ProvisionalRead(ConditionalRead):
    """Leave the full branch in charge until the declared conclusion."""

    def __init__(self, tokenizer, labels, stop):
        super().__init__(Sections(tokenizer, labels), ())
        self.stop = stop
        self.decisions = 0

    def boundary(self, primary):
        return self.stop

    def project(self, start, x):
        if self.request.hide:
            if start < self.stop or x.shape[1] != 1:
                raise RuntimeError("Unaligned provisional projection")
            self.projected += 1
            return x.new_zeros(x.shape)
        return x

    def controls(self):
        return (self.request.deciding and self.request.expected > 0
                and self.projected == self.request.expected)

    def selected(self):
        if not self.controls():
            return False
        self.decisions += 1
        return True

    def release(self, phase):
        self.request.clear()
        super().release(phase)

    def stats(self):
        return dict(super().stats(), decisions=self.decisions)
