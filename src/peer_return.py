"""One bounded return through disjoint groups at a sealed user boundary.

One address = decoder block, ordered span pair, previous outcome. Its four
exits are measured *joint* outcomes, not the four roles of the equation.
No occurrence can supply its own outside evidence. Nothing is added to KV.
"""
from __future__ import annotations

import ctypes
import os
from typing import NamedTuple

import torch


class Review(NamedTuple):
    value: torch.Tensor
    messages: torch.Tensor
    counts: torch.Tensor
    backend: str


def summary(digest):
    backend, counts = digest
    return dict(backend=backend, **dict(zip(
        ('addresses', 'participating_exits', 'revised_exits', 'revised_addresses'),
        counts.tolist())))


def _tree_sum(x):
    return (x[..., 0] + x[..., 1]) + (x[..., 2] + x[..., 3])


def _outside(x):
    # Use disjoint siblings directly. (total - self) loses a small neighbour
    # when one input is much larger than the remaining three.
    a, b, c, d = x.unbind(-1)
    left, right = a + b, c + d
    return torch.stack((b + right, a + right, left + d, left + c), dim=-1)


def _messages(moments):
    cov, power = moments.unbind(-1)
    other_cov, other_power = _outside(cov), _outside(power)
    available = (power > 0) & (other_power > 0)
    request = other_cov / torch.where(available, other_power, 1.) * power
    # Fit one local coefficient to its own quadratic loss, constrained
    # to the segment from zero to the outside proposal. Keep numerator
    # units; the returned evidence has exactly its original energy.
    revised = torch.where(cov > 0, torch.minimum(cov, request.clamp_min(0.)),
                          torch.maximum(cov, request.clamp_max(0.)))
    return torch.stack((other_cov, other_power, torch.where(available, revised, cov)), -1)


_MODULES = {}
_KERNEL = r"""
extern "C" __global__ void return_peers(const double *x, double *out, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    int i = id % 4;
    const double *g = x + (id - i) * 2;
    double c = g[i*2], p = g[i*2+1];
    int other = i < 2 ? 4 : 0;
    int sibling = (i ^ 1) * 2;
    double u = g[sibling] + (g[other] + g[other+2]);
    double v = g[sibling+1] + (g[other+1] + g[other+3]);
    double revised = c;
    if (v > 0. && p > 0.) {
        double requested = (u/v)*p;
        if (c > 0.) revised = fmin(c, fmax(0., requested));
        else revised = fmax(c, fmin(0., requested));
    }
    out[id*3] = u;
    out[id*3+1] = v;
    out[id*3+2] = revised;
}
"""


def _load(device):
    from .mirror_equality_nvrtc import _load_module
    return _load_module(device, _MODULES, (b'return_peers',), _KERNEL)


def _cuda_messages(moments, driver, funcs):
    data = moments.contiguous()
    out = data.new_empty((*data.shape[:-1], 3))
    n = data.numel() // 2
    args = (ctypes.c_void_p(data.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(n))
    ptr = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    with torch.cuda.device(data.device):
        stream = ctypes.c_void_p(torch.cuda.current_stream(data.device).cuda_stream)
        rc = driver.cuLaunchKernel(funcs[b'return_peers'], (n+127)//128, 1, 1, 128, 1, 1,
                                   0, stream, ptr, None)
    if rc:
        raise RuntimeError(f'return_peers launch failed, CUresult={rc}')
    return out


def review(candidate, moments, *, cuda=False):
    """Review an already bounded candidate; never create or strengthen it."""
    if (moments.shape != (*candidate.shape, 4, 2) or moments.device != candidate.device
            or moments.dtype != torch.float64 or candidate.dtype != torch.float64):
        raise ValueError('Expected matching float64 references and four exit pairs')
    backend = 'torch'
    use_cuda = cuda and moments.is_cuda and 0 < moments.numel() // 2 < 2**29
    if use_cuda:
        try:
            driver, funcs = _load(moments.device)
        except (ImportError, OSError, RuntimeError) as exc:
            if os.environ.get('QUINTESSENTIA_SHARED_CUDA') == '1' or isinstance(exc, torch.OutOfMemoryError):
                raise
            data = _messages(moments)
            backend = 'torch_fallback'
        else:
            data = _cuda_messages(moments, driver, funcs)
            backend = 'cuda'
    else:
        data = _messages(moments)
    cov, power = moments.unbind(-1)
    revised = data[..., 2]
    total = _tree_sum(power)
    signal = _tree_sum(revised)
    valid = ((power >= 0) & ((power > 0) | (cov == 0)) & torch.isfinite(cov)).all(-1)
    valid = valid & torch.isfinite(total) & torch.isfinite(signal) & torch.isfinite(candidate)
    measured = power > 0
    shared = valid & (measured.sum(-1) > 1)
    # Same least-squares coordinates as Fit. Retain the original limits
    # (including inherited premises and all observed failure groups).
    proposal = signal / torch.where(shared, total, 1.)
    allowed = (candidate.sign() * proposal).clamp_min(0.)
    value = torch.where(shared, candidate.sign() * torch.minimum(candidate.abs(), allowed), candidate)
    value = torch.where(valid, value, 0.)
    counts = torch.stack((shared.sum(), (shared[..., None] & measured).sum(),
                          (shared[..., None] & (cov != revised)).sum(), (value != candidate).sum()))
    return Review(value, data, counts, backend)
