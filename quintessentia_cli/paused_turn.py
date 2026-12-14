"""A single, server-local interruption checkpoint. No file or network side effects."""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any


def request_digest(messages, thinking, tools, choice, owner=""):
    # Equality is intentionally stricter than the token ledger's canonical
    # comparison. A new system instruction must never inherit the old reply.
    payload = json.dumps([owner, messages, bool(thinking), tools, choice],
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).digest()


@dataclass
class PausePoint:
    """The cache pointer is borrowed only between committed forward passes."""
    past: Any = None
    cursor: int = 0

    def writing(self):
        self.past = None
        self.cursor = 0

    def commit(self, past, cursor):
        self.past = past
        self.cursor = int(cursor)

    def take(self, ids):
        past, cursor = self.past, self.cursor
        self.writing()
        # The next forward requires an unfed input. Never shorten recurrent
        # states by merely slicing K/V, even by a single token.
        if not (0 < cursor < len(ids)) or not getattr(past, "layers", None):
            return None, 0
        for layer in past.layers:
            # For a dense attention layer verify its logical length, not
            # capacity. Linear layers have no sequence axis.
            if "Linear" in type(layer).__name__:
                continue
            get_len = getattr(layer, "get_seq_length", None)
            if callable(get_len) and int(get_len()) != cursor:
                return None, 0
        return past, cursor


@dataclass(repr=False)
class PausedTurn:
    secret_digest: bytes
    request: bytes
    prompt: list[int]
    generated: list[int]
    opened_think: bool
    chatml: bool
    recovery: dict = field(default_factory=dict, repr=False)
    cache: Any = field(default=None, repr=False)
    router_evidence: Any = field(default=None, repr=False)

    def matches(self, key, request):
        return (isinstance(key, str) and 0 < len(key) <= 128
                and hmac.compare_digest(self.secret_digest, hashlib.sha256(key.encode()).digest())
                and hmac.compare_digest(self.request, request))

    def discard(self):
        self.router_evidence = None
        if self.cache is not None:
            self.cache.reset()
            self.cache = None
