"""Optional, thread-local GQA substitution for dense static graph construction.

No torch or Transformers function is replaced globally. A replay runs the
captured operations, with the live mask and K/V tensors at their fixed addresses.
"""
from functools import wraps

import torch
from torch.nn import functional as F


def _supported(q, k, v, mask, *, scale, dropout, causal, grouped):
    if (not grouped or causal or dropout != 0 or scale not in (None, 0.0625)
            or not isinstance(mask, torch.Tensor) or q.ndim != 4 or k.ndim != 4):
        return False
    m, n = q.size(2), k.size(2)
    return (1 <= m <= 4 and 1 <= n <= 32768 and q.shape == (1, 16, m, 256)
            and k.shape == v.shape == (1, 4, n, 256) and mask.shape == (1, 1, m, n)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and mask.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and all(t.device == q.device and t.layout == torch.strided and t.stride(-1) == 1
                    and not t.requires_grad for t in (q, k, v, mask)))


class _GraphAttention(torch.overrides.TorchFunctionMode):
    def __init__(self, fn):
        self.fn = fn
        self.used = 0
        self.standard = 0
        self.reason = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is F.scaled_dot_product_attention:
            if (self.fn is not None and 3 <= len(args) <= 6
                    and not kw.keys() - {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}):
                q, k, v = args[:3]
                mask = args[3] if len(args) > 3 else kw.get("attn_mask")
                if _supported(q, k, v, mask, scale=kw.get("scale"), grouped=kw.get("enable_gqa", False),
                              dropout=args[4] if len(args) > 4 else kw.get("dropout_p", 0),
                              causal=args[5] if len(args) > 5 else kw.get("is_causal", False)):
                    try:
                        result = self.fn(q, k, v, mask)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as exc:
                        # A failed graph capture must unwind through the runner's
                        # cache restore. Only warmup can fall back in place.
                        if torch.cuda.is_current_stream_capturing():
                            raise
                        self.reason = type(exc).__name__
                        self.fn = None
                    else:
                        self.used += 1
                        return result
            self.standard += 1
        return func(*args, **kw)


def _load(dev):
    if dev.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(dev)[0] < 8:
        return None, "unsupported_device"
    try:
        from src.tiled_gqa import online
        return _GraphAttention(online), None
    except Exception as exc:
        return None, type(exc).__name__


def graph_attention_body(fn):
    """Decide once per runner, before graph capture on the warmup stream."""
    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, "_attention_policy"):
            self._attention_policy = None
            if getattr(self, "_requested_attention", "sdpa") == "tiled":
                self._attention_policy, self._attention_reason = _load(self.dev)
        policy = self._attention_policy
        if policy is None:
            return fn(self, *args, **kwargs)
        policy.used = policy.standard = 0
        with policy:
            result = fn(self, *args, **kwargs)
        if torch.cuda.is_current_stream_capturing():
            self._attention_counts.append((policy.used, policy.standard))
        return result
    return wrapper


def attention_status(runner):
    if getattr(runner, "_requested_attention", "sdpa") != "tiled":
        return {"requested": "sdpa", "used": "sdpa"}
    counts = getattr(runner, "_attention_counts", ())
    tiled = sum(x[0] for x in counts)
    standard = sum(x[1] for x in counts)
    result = {"requested": "tiled", "used": ("mixed" if standard else "tiled") if tiled else "sdpa",
              "tiled_nodes": tiled, "sdpa_nodes": standard}
    if not tiled or standard:
        policy = getattr(runner, "_attention_policy", None)
        result["reason"] = (getattr(runner, "_attention_reason", None)
                            or getattr(policy, "reason", None) or "unsupported_attention")
    return result
