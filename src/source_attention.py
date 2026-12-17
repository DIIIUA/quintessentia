"""Condition direct reads on a verified prompt and any still-open local action."""
from __future__ import annotations

import torch


def restrict(mask, hidden, start, spans, rows=None):
    """Restrict a full causal token mask. Never unmask a key or edit a shared tensor.

    Absolute key coordinates are valid only for prefix-aligned full attention.
    In particular a sliding or static mask is not interchangeable with this one.
    """
    if (not isinstance(mask, torch.Tensor) or mask.ndim != 4 or
            mask.shape[:2] != (1, 1) or mask.shape[-2:] != (hidden.shape[1], start + hidden.shape[1])
            or mask.device != hidden.device or not (mask.dtype == torch.bool or mask.is_floating_point())
            or not spans or any(not 0 <= a < b <= start for a, b in spans)):
        return None
    if rows is None:
        rows = hidden.shape[1]
    if not 0 < rows <= hidden.shape[1]:
        return None
    conditional = mask.clone()
    for a, b in spans:
        conditional[..., :rows, a:b] = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
    return conditional


def restrict_rows(mask, hidden, start, edits):
    """Preserve every existing prohibition, including within one prefill chunk."""
    count = hidden.shape[1]
    if (not isinstance(mask, torch.Tensor) or mask.shape != (1, 1, count, start + count)
            or mask.device != hidden.device or not edits
            or not (mask.dtype == torch.bool or mask.is_floating_point())):
        return None
    result = mask.clone()
    denied = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
    for lo, hi, spans in edits:
        if not start <= lo < hi <= start + count or not spans:
            return None
        for a, b in spans:
            if not 0 <= a < b <= lo:
                return None
            result[..., lo-start:hi-start, a:b] = denied
    return result


def _attach_witness(layers, primary, view, handles):
    """Limit direct key access only in the disposable read.

    An adjacent read can additionally bind each intermediate row to its
    source rows while the row itself is built. Indirect dependencies and
    the recurrent blocks still see the full evidence.
    """
    modules = [layer.self_attn for layer in layers if getattr(layer, "self_attn", None) is not None]
    if not modules or any(
            type(m).__name__ not in {"Qwen3_5Attention", "LlamaAttention"}
            or getattr(m, "sliding_window", None)
            or getattr(getattr(m, "config", None), "_attn_implementation", None) not in ("sdpa", "eager")
            for m in modules):
        view.contact_skips += 1
        return

    def apply(module, args, kwargs):
        local = getattr(primary, "reading", None)
        if local is None or local is not view.local or view.phase != "active":
            return
        edits = view.row_edits
        if local.cursor < view.contact.end and not edits:
            return
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        start = local.cursor
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[0] != 1
                or hidden.is_cuda and torch.cuda.is_current_stream_capturing()):
            view.contact_skips += 1
            local.source_skips += 1
            return
        if mask is None and hidden.shape[1] == 1:
            shape = (1, 1, 1, start + 1)
            mask = (torch.ones(shape, dtype=torch.bool, device=hidden.device)
                    if module.config._attn_implementation == "sdpa" else hidden.new_zeros(shape))
        selected = (restrict_rows(mask, hidden, start, edits) if edits else
                    restrict(mask, hidden, start, view.contact.other))
        if selected is None:
            view.contact_skips += 1
            local.source_skips += 1
            return
        updated = dict(kwargs, attention_mask=selected)
        if getattr(module.forward, "__name__", "") == "_safwd":
            updated["_linked_mask"] = True
        if edits:
            view.row_calls += 1
        else:
            view.contact_calls += 1
        return args, updated

    view.contact_blocks = len(modules)
    for module in modules:
        handles.append(module.register_forward_pre_hook(apply, with_kwargs=True))


def attach(layers, history, handles, engine=None):
    view = getattr(history, "conditional", None)
    if getattr(view, "contact", None) is not None:
        _attach_witness(layers, history, view, handles)
    span = history.user_span
    plan = getattr(span, "source", None)
    if plan is None or not plan.blocked:
        return

    primary = history

    def apply(module, args, kwargs):
        history = getattr(primary, "reading", None) or primary
        start = history.cursor
        scope = history.scope
        # A verifier can run an entire trial through each block one row at
        # a time. History advances only when the verifier accepts a prefix.
        # Use the actual row for both key length and the local condition.
        row = getattr(getattr(engine, "_rowwise_verification", None), "current_row", None)
        if row is not None:
            start += row
        if start < span.end or (start >= plan.stop and (scope is None or scope.status != "open")):
            return
        x = kwargs.get("hidden_states", args[0] if args else None)
        # No prefill before the question closes. In v9 the still-open
        # portion of an answer is determined by its own causal prefix.
        if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[0] != 1
                or (scope is None and start + x.shape[1] > plan.stop)
                or (x.is_cuda and torch.cuda.is_current_stream_capturing())):
            history.source_skips += 1
            return
        rows = scope.prefix(start, x.shape[1]) if scope is not None else x.shape[1]
        if not rows:
            return
        mask = kwargs.get("attention_mask")
        if (mask is None and scope is not None and start >= plan.stop and x.shape[1] == 1
                and module.config._attn_implementation in ("sdpa", "eager")):
            # A single last query over a dynamic full prefix needs no
            # triangular mask. Do not synthesize a missing multi-row mask.
            shape = (1, 1, 1, start+1)
            mask = (torch.ones(shape, dtype=torch.bool, device=x.device)
                    if module.config._attn_implementation == "sdpa" else x.new_zeros(shape))
        conditional = restrict(mask, x, start, plan.blocked, rows)
        if conditional is None:
            history.source_skips += 1
            return
        updated = dict(kwargs, attention_mask=conditional)
        if getattr(module.forward, "__name__", "") == "_safwd":
            updated["_linked_mask"] = True
        history.source_calls += 1
        return args, updated

    for block in layers:
        attention = getattr(block, "self_attn", None)
        if attention is None:
            continue
        if (type(attention).__name__ not in {"Qwen3_5Attention", "LlamaAttention"}
                or getattr(attention, "sliding_window", None)
                or getattr(getattr(attention, "config", None), "_attn_implementation", None)
                   not in ("sdpa", "eager")):
            history.source_skips += 1
            continue
        handles.append(attention.register_forward_pre_hook(apply, with_kwargs=True))
