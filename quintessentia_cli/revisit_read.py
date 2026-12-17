"""Revisit the actual question only when a prior proposal has lost its basis.

The verifier sees the completed check. The language model sees the same prompt,
the check it actually wrote, the applicable source clauses (if any), and the
literal question. No generated answer, polarity or verdict is inserted.
"""
from __future__ import annotations

from .event_paths import encode
from .event_read import private_chunks
from .review_evidence import EvidenceRead


def operands(tokenizer, text, task, room):
    """Reserve an upper bound before generation. Never truncate a source."""
    if room <= 0:
        return None
    front, mark, _ = text.partition("?")
    if not mark:
        return None
    question = encode(tokenizer, front.rsplit(".", 1)[-1].strip() + "?\n", room)
    if not question:
        return None
    # Keep each occurrence address. Repetitions of the same directed fact
    # must not become multiple independently cited reasons.
    links = {}
    used = len(question)
    for fact, span in zip(task.facts, task.spans):
        if fact.event != task.query.event:
            continue
        key = (fact.before, fact.after)
        if key not in links:
            ids = encode(tokenizer, text[span.start:span.stop] + ".\n", room-used)
            if not ids:
                return None
            links[key] = ([], ids)
            used += len(ids)
        links[key][0].append(fact.origin)
    if not links:
        return None
    return question, tuple((tuple(origins), ids) for origins, ids in links.values())


def cited_clauses(links, assessment):
    """Read the directed obstruction from the original clauses in source order."""
    required = {o for group in assessment.exclusions for o in group}
    matched = set()
    clauses = []
    for origins, ids in links:
        covered = required.intersection(origins)
        if covered:
            matched.update(covered)
            clauses.extend(ids)
    if matched != required or (not required and assessment.state == "closed_alternatives"):
        return None
    return tuple(clauses)


class RevisitRead(EvidenceRead):
    """Delay an independent forward pass until both a refutation and final header.

    No speculative KV clone. For the rare actual review, replay the request in
    its admitted chunks. The original branch consumes all accepted IDs and is
    always the one returned to the caller for the next position.
    """
    operator = "revisit_centre_v29"

    def __init__(self, tokenizer, labels, prompt, task, parts):
        super().__init__(tokenizer, labels, len(prompt), task)
        self.prompt = tuple(prompt)
        self.question, self.links = parts
        self.extra_tokens = len(self.question) + sum(len(ids) for _, ids in self.links)
        self.parts = []
        self.check = []
        self.header = []
        self.ready = False
        self.recorded = self.cited = self.ask = self.checked = 0

    def start(self, primary, device):
        # Called after the same memory and isolation checks as v28. Defer
        # allocating the auxiliary history itself until it can participate.
        self.phase = "active"

    def project(self, start, x):
        return x

    def controls(self):
        return self.ready and self.request.assessment.reopen and self.request.deciding

    def release(self, phase):
        self.prompt = self.links = self.question = ()
        self.request.task = self.request.proposal = None
        self.parts.clear()
        self.check.clear()
        self.header.clear()
        self.ready = False
        super().release(phase)

    def _record(self, primary, tokens, prefill):
        pos = primary.cursor
        if pos < self.stop:
            end = pos + tokens.shape[1]
            if (not prefill or end > self.stop or pos != self.recorded
                    or tuple(tokens[0].tolist()) != self.prompt[pos:end]):
                self.release("unverified_prefix")
                return
            self.parts.append((pos,end))
            self.recorded = end
            return
        if (prefill is not False or tokens.shape != (1,1) or self.recorded != self.stop
                or pos != self.stop + self.request.steps):
            self.release("unsupported_step")
            return
        t = int(tokens[0,0].item())
        if self.request.line == 1:
            self.check.append(t)
        elif self.request.line == 2 and not self.ready:
            self.header.append(t)
        if not self.request.advance(t):
            self.release("returned")

    def _step(self, runtime, ids, past, *, prefill, end=False):
        import torch
        local = self.local
        n = len(ids)
        positions = torch.arange(local.cursor, local.cursor+n, dtype=torch.long)
        output, self.cache = runtime.engine._forward_step(
            torch.tensor([ids], dtype=torch.long), past_key_values=self.cache,
            cache_position=positions, prefill=prefill, prefill_end=end, prefetch_next=True)
        if self.cache is None or self.cache is past or local.source_skips:
            return None
        local.commit(n)
        self.calls += 1
        self.positions += n
        return output

    def _read(self, runtime, primary, tokens, past):
        if self.ready:
            return self._step(runtime, [int(tokens[0,0].item())], past, prefill=False, end=True)
        clauses = cited_clauses(self.links, self.request.assessment)
        if clauses is None or not self.header or not self.check or not self.parts:
            return None
        suffix = tuple(self.check) + clauses + self.question + tuple(self.header)
        self.checked, self.cited, self.ask = len(self.check), len(clauses), len(self.question)
        result = self._replay(runtime, primary, past, suffix)
        self.ready = result is not None
        self.prompt = self.links = self.question = ()
        self.parts.clear()
        self.header.clear()
        self.check.clear()
        return result

    def _replay(self, runtime, primary, past, suffix):
        if not 1 < len(suffix) <= self.request.steps + self.extra_tokens:
            return None
        super().start(primary, runtime.engine.device)
        primary.reading = runtime.engine._develop_source_history = self.local
        cap = min(self.local.capacity, getattr(runtime, "_kv_chunk_cap", self.local.capacity),
                  max(b-a for a,b in self.parts))
        if cap < 1 or any(b-a > cap for a,b in self.parts):
            return None
        for a,b in self.parts:
            if self._step(runtime, self.prompt[a:b], past, prefill=True, end=b==self.stop) is None:
                return None
        if self.local.cursor != self.stop or not self.local.returning():
            return None
        for a,b in private_chunks(len(suffix)-1, cap):
            if self._step(runtime, suffix[a:b], past, prefill=True) is None:
                return None
        return self._step(runtime, suffix[-1:], past, prefill=False, end=True)

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        from .thought_buffer import _auxiliary_forwards
        engine = runtime.engine
        primary = runtime._develop_history
        if self.phase == "active":
            self._record(primary, tokens, kwargs.get("prefill"))
        logits, past = engine._forward_step(tokens, past_key_values=past_key_values, **kwargs)
        if self.phase != "active" or not self.request.deciding:
            return logits, past
        if primary.source_skips or past is None:
            self.release("unverified_global")
            return logits, past
        previous = getattr(engine, "_develop_source_history", None)
        try:
            primary.reading = engine._develop_source_history = self.local
            with _auxiliary_forwards(runtime):
                candidate = self._read(runtime, primary, tokens, past)
            if candidate is None or not self.selected():
                self.release("unverified_return")
                return logits, past
            return candidate, past
        finally:
            primary.reading = None
            engine._develop_source_history = previous

    def stats(self):
        return dict(super().stats(), revisit=dict(
            prompt_positions=self.stop if self.calls else 0,
            checked=self.checked, cited=self.cited, question=self.ask))
