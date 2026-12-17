"""Two readings of an open, literal source enquiry.

The global v9 state always consumes the actual accepted inputs. A disposable
reading sees the same positions but with the inadmissible assignment projected
out. Choose the reading *before* execution. Never inspect scores or propose IDs.
"""
from __future__ import annotations

import re

from .source_relation import _FIELD, scope_relation
from .source_scope import SourceScope


def presentation(messages):
    """Recognize an explicit presentation request, leaving other wording unknown."""
    if not messages or messages[0].get("role") != "system":
        return "unspecified"
    text = " ".join(messages[0]["content"].casefold().split()).rstrip(".!")
    if re.fullmatch(r"(?:return|give|output|print|show|provide) only (?:the )?value|"
                    r"(?:в ответе )?(?:укажи|выведи|назови|верни|напиши) только значение", text):
        return "plain"
    if re.fullmatch(r"(?:return|give|output|print|show|provide) (?:the )?field name, (?:the )?equals sign,? and (?:the )?value|"
                    r"(?:в ответе )?(?:укажи|выведи|верни|напиши) (?:имя|название) поля, знак равенства и значение", text):
        return "assignment"
    return "unspecified"


def relation(prefix, words):
    """A node may end a path and still have children."""
    here = prefix in words
    further = any(len(w) > len(prefix) and w.startswith(prefix) for w in words)
    if here:
        return "both" if further else "complete"
    return "open" if further else "outside"


class Requirement:
    """Three questions about one committed prefix. No future observations."""

    def __init__(self, tokenizer, key, records, eligible, form):
        self.tokenizer = tokenizer
        self.form = form
        self.ids = []
        def surfaces(values):
            return frozenset(s for v in values for s in (v, key+"="+v))
        self.all = surfaces(records)
        self.allowed = surfaces(eligible)
        self.required = (frozenset(eligible) if form == "plain" else
                         frozenset(key+"="+v for v in eligible) if form == "assignment"
                         else self.allowed)
        self.limit = max(len(v.encode("utf8")) for v in self.all)
        self.status = ("open", "open", "open")
        self.closed = None
        self.steps = 0

    def advance(self, token):
        if self.closed is not None:
            return False
        self.steps += 1
        self.ids.append(int(token))
        try:
            text = self.tokenizer.decode(self.ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        except (TypeError, ValueError, UnicodeError, AttributeError):
            text = None
        if not isinstance(text, str) or self.steps > self.limit:
            self.status = ("unknown",)*3
        elif text.endswith("\ufffd"):
            # A split UTF-8 character is not evidence of a mismatch.
            self.status = ("pending",)*3
            return True
        else:
            self.status = tuple(relation(text, s) for s in (self.all, self.allowed, self.required))
        # A form error is not permission to change the source. If both
        # presentations are still possible, an explicit form can resolve
        # the ambiguity. Unknown syntax always releases the reading.
        _, source, required = self.status
        if source == "open" or (source == "both" and required != "complete"):
            return True
        self.closed = self.steps
        self.ids.clear()
        self.all = self.allowed = self.required = frozenset()
        return False

    def stats(self):
        common, eligible, joint = self.status
        return dict(presentation=self.form, possible=common, eligible=eligible,
                    eligible_with_form=joint, closed_after=self.closed,
                    boundary="last_committed_input")


def requirement(tokenizer, messages, history, *, review=False):
    span = history.user_span
    plan = getattr(span, "source", None)
    if (not plan or not plan.blocked or plan.state != "resolved" or plan.echoes
            or history.scope is None or history.cursor or history.cached
            or history.scope.stop != plan.stop or history.scope.status != "open"):
        return None
    prev = 0
    for start, stop in plan.blocked:
        if not 0 < start < stop <= span.start or start < prev:
            return None
        prev = stop
    r, echoes = scope_relation(messages)
    if (r.state != plan.state or echoes or len(r.records) != plan.records
            or len(r.admissible) != plan.admissible or len(r.excluded) != len(plan.blocked)):
        return None
    fields = {}
    for a in r.records:
        m = _FIELD.fullmatch(messages[a.row]["content"][a.start:a.stop])
        if m is None:
            return None
        fields[a] = (m[1], m[2].strip())
    keys = {k for k, _ in fields.values()}
    eligible = {fields[a][1] for a in r.admissible}
    if len(keys) != 1 or len(eligible) != 1:
        return None
    key = keys.pop()
    values = {v for _, v in fields.values()}
    request = Requirement(tokenizer, key, values, eligible, presentation(messages))
    if review:
        from .source_review import Review
        owners = {messages[a.row]["role"] for a in r.admissible}
        witness = Review(key, next(iter(eligible)), values, messages, plan.stop, owners)
        if witness.branches:
            request.review = witness
    return request


class ConditionalRead:
    """Request-local, direct, non-speculative execution with an independent cache."""

    extra_tokens = path_positions = 0

    def __init__(self, request, ranges):
        self.request = request
        self.review = getattr(request, "review", None)
        self.ranges = ranges
        self.local = self.cache = None
        self.phase = "pending"
        self.positions = self.calls = self.projected = 0
        self.dispatches = 0
        self.peer_digest = None

    def start(self, primary, device):
        from src.develop_history import DevelopHistory
        # New tensors for every layer, including the controller and the
        # measured reference. Only immutable span metadata is shared.
        local = DevelopHistory(primary.layers, primary.capacity, device,
                               rooted=True, shared=True, coupled=True, linked=True, scoped=True,
                               strategy_start=primary.strategy_start, user_span=primary.user_span)
        if primary.transition_reference is not None:
            local.enable_transitions(successors=primary.successor_moments is not None,
                                     retain=primary.shared.retain, reciprocal=primary.reciprocal)
        scope = primary.scope
        if scope is not None:
            local.scope = SourceScope(scope.tokenizer, scope.stop, scope.key, scope.values)
        local.project_read = self.project
        self.local = local
        self.phase = "active"

    def prepare(self, runtime, managed):
        primary = runtime._develop_history
        device = runtime.engine.device
        inner = getattr(runtime.engine.model, "model", None)
        from .host_memory_pool import active_pool
        if callable(getattr(inner, "_setup_cache", None)):
            self.release("internal_cache")
        elif getattr(inner, "hidden_size_per_layer_input", 0):
            self.release("per_layer_input")
        elif managed or (device.type == "cpu" and active_pool() is not None):
            self.release("managed_cache")
        elif device.type == "cuda" and (getattr(self, "room", -1) <
                                        getattr(self, "extra", 0) + self.history_bytes(primary)):
            self.release("insufficient_budget")
        elif device.type not in ("cuda", "cpu"):
            self.release("unsupported_device")
        else:
            self.start(primary, device)

    @staticmethod
    def history_bytes(history):
        import torch
        def size(t):
            if isinstance(t, torch.Tensor):
                return t.numel() * t.element_size()
            if isinstance(t, tuple):
                return sum(map(size, t))
            return 0
        return sum(size(t) for obj in (history, history.shared) for t in vars(obj).values())

    def project(self, start, x):
        masked = None
        for lo, hi in self.ranges:
            a, b = max(0, lo-start), min(x.shape[1], hi-start)
            if a < b:
                if masked is None:
                    masked = x.clone()
                masked[:, a:b, :].zero_()
                self.projected += b-a
        return x if masked is None else masked

    def release(self, phase):
        self.phase = phase
        if self.review is not None:
            self.review.ids.clear()
            self.review.entry = None
        if self.local is not None:
            self.dispatches = self.local.shared.cuda_dispatches
            self.peer_digest = self.local.peer_digest
            self.local.project_read = None
        self.local = self.cache = None

    def boundary(self, primary):
        scope = primary.scope
        if scope is not None and (scope.status == "open" or
                                  (self.review is not None and scope.status == "outside")):
            return scope.stop
        return None

    def selected(self):
        return self.review is None or self.review.controls

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        """Call for a complete prefill chunk or one already committed decode input."""
        engine = runtime.engine
        primary = runtime._develop_history
        if self.phase == "active":
            stop = self.boundary(primary)
            if primary.cursor + self.path_positions != self.local.cursor or stop is None:
                self.release("global_boundary")
            elif primary.cursor >= stop:
                if tokens.shape != (1, 1) or kwargs.get("prefill") is not False:
                    self.release("unsupported_step")
                else:
                    token = tokens[0, 0].item()
                    live = (self.request.advance(token) if self.review is None else
                            self.review.advance(self.request, token))
                    if not live:
                        self.release("returned")
        logits, past = engine._forward_step(tokens, past_key_values=past_key_values, **kwargs)
        if self.phase != "active":
            return logits, past
        if primary.source_skips or past is None:
            self.release("unverified_global")
            return logits, past

        from .thought_buffer import _auxiliary_forwards
        local = self.local
        previous = getattr(engine, "_develop_source_history", None)
        try:
            # The shadow has no right to update the task's routing,
            # capture buffers, observations, or canonical KV.
            primary.reading = local
            engine._develop_source_history = local
            with _auxiliary_forwards(runtime):
                if self.extra_tokens:
                    kwargs = self.extend(runtime, primary, tokens, past, kwargs)
                    if kwargs is None:
                        self.release("unverified_paths")
                        return logits, past
                before = getattr(self, "contact_calls", 0)
                proposal, self.cache = engine._forward_step(
                    tokens, past_key_values=self.cache, **kwargs)
                if getattr(self, "contact_blocks", 0):
                    self.verify_contact(before, local)
                local.commit(tokens.shape[1])
            self.calls += 1
            self.positions += tokens.shape[1]
            if self.cache is None or self.cache is past or local.source_skips:
                self.release("unverified_local")
                return logits, past
            if not self.selected():
                return logits, past
            return proposal, past
        finally:
            primary.reading = None
            engine._develop_source_history = previous

    def stats(self):
        peer = self.peer_digest if self.local is None else self.local.peer_digest
        extra = {}
        if peer is not None:
            from src.peer_return import summary
            extra["peer_return"] = summary(peer)
        return dict(phase=self.phase, calls=self.calls, positions=self.positions,
                    projected=self.projected, cuda_dispatches=(
                        self.local.shared.cuda_dispatches if self.local is not None else self.dispatches),
                    **self.request.stats(), **extra,
                    **({"review": self.review.stats()} if self.review is not None else {}))
