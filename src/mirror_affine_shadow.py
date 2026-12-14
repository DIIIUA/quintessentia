"""Compute a real affine residual step beside an unchanged model output."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch


@dataclass
class AffineShadowResult:
    model_output: torch.Tensor
    candidate: torch.Tensor
    alpha: Optional[torch.Tensor]
    residual: Optional[torch.Tensor]
    difference: torch.Tensor
    anchored: bool
    operator_contract: str = "caller_supplied_fixed_affine"


class AffineMirrorShadow:
    """One affine projection; input and output spaces need not share a size.

    ``apply_operator`` must compute the SAME affine f(x)=Wx+b at the SAME
    precision/depth as the retained (x_old,y_old). No activation/nonlinearity is
    included. The full residual is computed, never gated by its magnitude.
    A retained input is an operator anchor, not a prediction of the next input
    and not a substitute for missing temporal-role expectations.
    """

    def __init__(self):
        self._x: Optional[torch.Tensor] = None
        self._y: Optional[torch.Tensor] = None
        self._operator_key: Any = None
        self.errors: list[dict[str, str]] = []

    def clear(self) -> None:
        self._x = self._y = None
        self._operator_key = None

    @torch.no_grad()
    def observe(
        self, x: torch.Tensor, model_output: torch.Tensor, *,
        operator_key: Any, apply_operator: Callable[[torch.Tensor], torch.Tensor],
        bias: Optional[torch.Tensor] = None,
        operator_contract: str = "caller_supplied_fixed_affine",
    ) -> AffineShadowResult:
        if x.ndim != 1 or model_output.ndim != 1:
            raise ValueError("A shadow step expects one input/output vector")
        if x.device != model_output.device:
            raise ValueError("Input and output must be on the same device")
        compatible = (self._x is not None and self._y is not None
                      and self._operator_key == operator_key
                      and self._x.shape == x.shape and self._y.shape == model_output.shape
                      and self._x.device == x.device and self._y.device == model_output.device)
        alpha = residual = None
        candidate = model_output.clone()
        if compatible:
            previous = self._x.float()
            squared = previous.square().sum()
            # where avoids host synchronization on CUDA; a known zero input
            # still has a full live residual, rather than UNKNOWN information.
            alpha = torch.where(squared > 0, (previous * x.float()).sum() / squared.clamp_min(torch.finfo(torch.float32).tiny),
                                torch.zeros_like(squared))
            residual = x.float() - alpha * previous
            fresh = apply_operator(residual)
            if fresh.shape != model_output.shape or fresh.device != model_output.device:
                raise ValueError("Residual action must return the same output space/device")
            candidate = alpha * self._y.float() + fresh.float()
            if bias is not None:
                # f(r) already includes b; inherited alpha*y_old includes alpha*b.
                candidate = candidate - alpha * bias.float()
        # Clone only one row, never retain the entire prefill allocation. Keep
        # baseline anchors so rounding in a proposal cannot accumulate unseen.
        self._x, self._y = x.detach().clone(), model_output.detach().clone()
        self._operator_key = operator_key
        return AffineShadowResult(model_output, candidate, alpha, residual,
                                  candidate.float() - model_output.float(), compatible, operator_contract)


def attach_affine_shadow(module: torch.nn.Module, record: Callable[[AffineShadowResult], None]):
    """Opt-in hook for ONE real linear projection; returns (handle, probe).

    This deliberately performs extra work and may synchronize in ``record``.
    It is a correctness experiment, not an acceleration benchmark. CUDA graph
    capture must be disabled for a recording run. No output is returned by the
    hook, so PyTorch retains the exact original output tensor.

    Q1's live baseline may use adaptive plane stopping and a frozen prefill
    anchor; its fresh full-depth POPC10 path also rounds activations. Therefore
    this branch is labeled a numerical hypothesis, not an established fixed
    affine identity. It must not be promoted merely because its tensors fit.
    """
    probe = AffineMirrorShadow()
    from src.binary_halving_q1 import BinaryHalvingQ1Linear
    is_q1 = isinstance(module, BinaryHalvingQ1Linear)
    if not is_q1 and not isinstance(module, torch.nn.Linear):
        raise TypeError("Only affine nn.Linear / BinaryHalvingQ1Linear projections are supported")

    def tensor_key(tensor):
        if tensor is None:
            return None
        try:
            version = tensor._version
        except RuntimeError:
            version = None
        return (id(tensor), tensor.data_ptr(), version, tuple(tensor.shape), tensor.dtype, tensor.device)

    def observe(mod, args, output):
        x = args[0].reshape(-1, mod.in_features)[-1]
        y = output.reshape(-1, mod.out_features)[-1]
        if x.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Disable CUDA graph capture before recording an affine shadow")
        if is_q1:
            # Also supports the UNMODIFIED production Q1 class. Observing it
            # must not require enabling the candidate's anchor/control fixes.
            signature = getattr(mod, "_effective_operator_signature", None)
            if callable(signature):
                key = signature()
            else:
                # Packet properties return fresh views on each read. Track their
                # owning tensor, including its mutation counter, across ticks.
                packet = getattr(mod, "packed_pkt", None)
                weights = ((packet,) if packet is not None
                           else (mod.packed_lo, mod.qscale, mod.qzero))
                key = (
                    int(mod.active_cubes), mod.root_bits, getattr(mod, "_stored_planes", None),
                    mod.group_size, mod.use_fwht, mod.law,
                    *(tensor_key(v) for v in (*weights, mod.row_scale, mod.col_scale, mod.bias)),
                )
            key = (key, mod.mirror_diff_tol, mod.branch_stop_tol)
            planes = max(1, min(mod.root_bits, int(mod.active_cubes)))
            def apply(r):
                if r.device.type == "cuda":
                    if not mod.use_fwht:
                        raise ValueError("Q1 CUDA shadow requires the existing FWHT operator")
                    return mod._forward_cuda_fast(r.to(x.dtype).unsqueeze(0), planes).squeeze(0)
                weight = mod.reconstruct_weight(planes, dtype=torch.float32)
                return torch.nn.functional.linear(r, weight, None if mod.bias is None else mod.bias.float())
        else:
            key = (tensor_key(mod.weight), tensor_key(mod.bias))
            def apply(r):
                return torch.nn.functional.linear(r.to(mod.weight.dtype), mod.weight, mod.bias)
        result = probe.observe(x, y, operator_key=key, apply_operator=apply, bias=mod.bias,
            operator_contract="q1_numerical_hypothesis" if is_q1 else "fixed_linear_finite_precision")
        record(result)
        # Returning a candidate here would replace the actual model output.
        return None

    def hook(mod, args, output):
        try:
            observe(mod, args, output)
        except Exception as exc:
            # Recording is optional. Its failure must be visible to the
            # experiment without replacing or aborting an existing answer.
            probe.clear()
            probe.errors.append({"type": type(exc).__name__, "message": str(exc)})
            del probe.errors[:-16]
        return None

    return module.register_forward_hook(hook), probe
