"""Opt-in, bounded private continuations at the first open choice.

There is one immutable prompt boundary. The model constructs the provisional
relation, checks it in the other direction, then answers using the updated
state. No second pass over the original prompt, no per-layer changes to
trained parameters and no public draft. Private positions never enter a
subsequent turn. This is an experiment, not a correctness oracle.
"""
from __future__ import annotations

import time

import torch

from .open_review import Decline, OpenReview, _tail
from .thought_buffer import _auxiliary_forwards


# Fixed roles, variable content. The control instructions are confined to the
# fork. They supply no new facts, category-specific examples or target labels.
RELATION = (
    "For the original request, state the decisive relationship in one short sentence. "
    "Use the user's actual facts and latest corrections. Distinguish who asserted what, "
    "what changed and what is being asked. Keep any unknown quantity unknown."
)
RECONSIDER = (
    "Treat your last statement as a hypothesis. What must hold for it to answer the "
    "original question? Test that against the source, looking for a counterexample "
    "or a missing condition. If necessary change the approach. Give just the corrected "
    "result or remaining uncertainty in one short sentence."
)
RETURN = (
    "Now answer the original user request directly. Your intermediate statements "
    "are fallible and add no facts. Respect the original language and format. "
    "Output only the requested answer, without any review or internal notes."
)


class IncrementalReview(OpenReview):
    steps = (("relation", RELATION), ("reconsider", RECONSIDER), ("answer", RETURN))

    def __init__(self, runtime, prompt_ids, limit, output_limit, opened, policy, check):
        super().__init__(runtime, len(prompt_ids), limit, output_limit, opened, policy, check)
        self.prompt_ids = prompt_ids
        self.metrics = dict(
            operator="incremental_v35", policy=self.policy, status="pending",
            used=False, first_choice_changed=None, stages=[], private_positions=0,
            commit_positions=0, prefix_replays=0, calls=0, buffered_tokens=0, review_ms=0.0,
        )

    def _prepare_templates(self):
        if self.opened:
            raise Decline("thinking_in_progress")
        self.tails = [(role, self._encode(_tail(self.tk, text))) for role, text in self.steps]
        # A partial step must never be silently treated as a conclusion.
        self._admit(self.length + sum(len(ids) + 1 for _, ids in self.tails))

    def _advance(self):
        past = self._branch()
        cursor = self.length
        for role, tail in self.tails:
            self.check("decode")
            budget = self.window if role == "answer" else min(self.u.open_review_tokens, 64)
            previous = cursor
            ids, past, cursor = self._continue(past, cursor, tail, budget)
            if cursor != previous + len(tail) + len(ids) or past.get_seq_length() != cursor:
                raise Decline("increment_mismatch")
            self._text(ids)
            self.metrics["stages"].append({
                "role": role, "start": previous, "end": cursor,
                "added": len(tail) + len(ids), "generated": len(ids),
            })
        if role != "answer" or self.root.get_seq_length() != self.length:
            raise Decline("lost_prefix")
        # Only return IDs from the final stage. Drop the working cache before
        # reconstructing the public session, so there is at most one live fork.
        return ids, self._ending

    @torch.no_grad()
    def _attempt(self, use_session):
        self._refresh_budget()
        with _auxiliary_forwards(self.u):
            ids, eos = self._advance()
            past = None
            if use_session:
                _, past = self._forward(self._branch(), ids, self.length, commit=True)
        self.check("decode")
        return ids + [eos], past

    def stream(self, inner, use_session):
        # The native generator is suspended at the first unissued prediction.
        # Preserve that exact generator as a fallback until every check passes.
        started = time.perf_counter()
        try:
            for event in inner:
                if event["kind"] != "tokens":
                    yield event
                    continue
                first = event["new_ids"]
                if self.root is None or len(first) != 1 or first[0] in self.eos:
                    if self.root is not None:
                        self.stop("no_open_choice")
                    yield event
                    yield from inner
                    return
                boundary = time.perf_counter()
                chosen = None
                try:
                    chosen, past = self._attempt(use_session)
                except Decline as exc:
                    self.stop(str(exc))
                except torch.OutOfMemoryError:
                    if getattr(self.u.engine, "_failed", False):
                        raise
                    self.stop("review_oom")
                finally:
                    self.root = None
                elapsed = time.perf_counter() - boundary
                self.metrics["review_ms"] = round(elapsed * 1000, 2)
                if chosen is None:
                    yield event
                    yield from inner
                    return
                inner.close()
                if self.u.speculator is not None:
                    self.u.speculator.reset()
                pause = getattr(self.u, "_pause_point", None)
                if pause is not None:
                    pause.writing()
                self.metrics.update(
                    used=True, status="answered", first_choice_changed=chosen[0] != first[0],
                    buffered_tokens=len(chosen),
                )
                yield from self._publish(chosen)
                yield {
                    "kind": "final_state", "past": past, "last_fed_h": None,
                    "all_ids": self.prompt_ids + chosen,
                    "consumed_tokens": self.length + len(chosen) - 1,
                    "decode_tokens": len(chosen) - 1, "decode_s": elapsed,
                    "prefill_ms": (boundary - started) * 1000,
                    "backbone_passes": self.metrics["calls"],
                }
                return
        finally:
            self.root = None
            if hasattr(inner, "close"):
                inner.close()
