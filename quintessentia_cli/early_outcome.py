"""Opt-in, stateless, one-value prefill proposals for locally checkable tasks.

A verifier is trusted application code. It must check the entire answer against
the live conditions without decoding, searching alternatives, or replacing it.
A proposal is never a sufficient reason to end a chat by itself.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import torch


@dataclass(frozen=True)
class VerifiedOutcome:
    """A local contract for a single alphanumeric value, never an explanation.

    Only the literal boolean True accepts. The callable must be pure, bounded,
    and independent of future model output. It receives one proposed value.
    The 'head' control uses the ordinary first token with no extra projections.
    """

    verify: Callable[[str], bool]
    readout: str = "head"

    def __post_init__(self):
        if not callable(self.verify):
            raise TypeError("verify must be a local callable")
        if self.readout not in ("transport", "previous", "head"):
            raise ValueError("readout must be transport, previous or head")


def transport(earlier: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
    """Continue the directed displacement on the sqrt(probability) sphere."""
    if earlier.ndim != 1 or earlier.shape != later.shape or earlier.device != later.device:
        raise ValueError("expected two aligned vocabulary vectors")
    a = (earlier.float().log_softmax(-1) * 0.5).exp()
    b = (later.float().log_softmax(-1) * 0.5).exp()
    # Tangent component of the last movement, continued at b. Retain sign.
    return 2 * torch.dot(a, b) * b - a


def unique_leader(values: torch.Tensor) -> int | None:
    if values.ndim != 1 or values.numel() < 2:
        return None
    top, indices = values.topk(2)
    if not bool(torch.isfinite(values).all() & (top[0] > top[1])):
        return None
    return int(indices[0])


class PrefillOutcome:
    """Ephemeral state. At most one call to the verifier per request."""

    def __init__(self, contract: VerifiedOutcome):
        if not isinstance(contract, VerifiedOutcome):
            raise TypeError("outcome must be a VerifiedOutcome")
        self.contract = contract
        self.frames = []
        self.reason = "unsupported"
        self.checked = False
        self.accepted = False
        self.extra_heads = 0
        self.elapsed_ms = 0.0
        self.differs = None
        self.attempted = False

    def report(self):
        return dict(readout=self.contract.readout, reason=self.reason, checked=self.checked,
                    accepted=self.accepted, extra_heads=self.extra_heads,
                    differs_from_first=self.differs, read_and_check_ms=round(self.elapsed_ms, 3))

    def _record(self, module, args, output):
        x = output[0] if isinstance(output, tuple) and output else output
        if len(self.frames) < 3 and isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[0] == 1:
            try:
                self.frames.append(x[:, -1:, :].detach().clone())
            except (MemoryError, torch.OutOfMemoryError):
                self.reason = "memory"
        else:
            self.reason = "unexpected_shape"

    @contextlib.contextmanager
    def capture(self, model):
        """Remove hooks before any extra readout, decode or graph capture."""
        from src.develop_state import decoder_blocks
        self.reason = "ready"
        with contextlib.ExitStack() as stack:
            if self.contract.readout != "head":
                layers = decoder_blocks(model) or list(getattr(getattr(model, "backbone", None), "layers", ()))
                if len(layers) < 3 or len(set(map(id, layers[-3:]))) != 3:
                    self.reason = "unsupported_blocks"
                else:
                    for block in layers[-3:]:
                        stack.callback(block.register_forward_hook(self._record).remove)
            try:
                yield
            except BaseException:
                self.frames.clear()
                raise

    def _scores(self, model, logits):
        if self.contract.readout == "head":
            return logits
        if len(self.frames) != 3:
            self.reason = "missing_frames"
            return None
        for base, name in (("model", "norm"), ("transformer", "ln_f"), ("backbone", "norm_f")):
            norm = getattr(getattr(model, base, None), name, None)
            if callable(norm):
                break
        head = getattr(model, "lm_head", None)
        if not callable(norm) or not callable(head):
            self.reason = "unsupported_head"
            return None

        def project(frame):
            h = norm(frame)
            if name == "norm_f":
                h = h.to(head.weight.dtype)
            self.extra_heads += 1
            return head(h).reshape(-1).float()

        # Same normalization, row shape and operator must reproduce the actual final logits.
        if not torch.equal(project(self.frames[-1]), logits.float()):
            self.reason = "operator_mismatch"
            return None
        near = project(self.frames[-2])
        if self.contract.readout == "previous":
            return near
        return transport(project(self.frames[-3]), near)

    def propose(self, model, tokenizer, logits, eos_ids, picked):
        if self.attempted or self.reason != "ready":
            self.frames.clear()
            return None
        self.attempted = True
        start = perf_counter()
        try:
            if picked in eos_ids:
                self.reason = "eos"
                return None
            if logits.is_cuda and self.contract.readout != "head":
                from .runtime_config import _query_physical_avail_vram
                free, _ = _query_physical_avail_vram(logits.device, None)
                # Leave room for the engine plus intermediate FP32 vocab rows.
                if free is None or free < (256 << 20) + 12 * 4 * logits.numel():
                    self.reason = "memory"
                    return None
            scores = self._scores(model, logits)
            if scores is None:
                return None
            token = unique_leader(scores)
            if token is None or token in eos_ids or token in (getattr(tokenizer, "all_special_ids", ()) or ()):
                self.reason = "no_unique_value"
                return None
            self.differs = token != picked
            raw = tokenizer.decode([token], skip_special_tokens=False)
            if not raw.lstrip(" ").isalnum():
                self.reason = "not_one_value"
                return None
            self.checked = True
            try:
                verdict = self.contract.verify(raw.strip())
            except Exception as exc:
                from .runtime_config import GenerationCancelled
                if isinstance(exc, GenerationCancelled):
                    raise
                self.reason = "check_error"
                return None
            if verdict is not True:
                self.reason = "unconfirmed"
                return None
            self.accepted = True
            self.reason = "verified"
            return token
        except (AttributeError, IndexError, TypeError, ValueError, KeyError, NotImplementedError, MemoryError, torch.OutOfMemoryError):
            self.reason = "unavailable"
            return None
        finally:
            self.frames.clear()
            self.elapsed_ms = (perf_counter() - start) * 1000.0
