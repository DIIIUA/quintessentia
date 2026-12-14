"""Tensor shadow of center-relative contacts; never replaces model outputs.

The four reads are past->center, past->center, center->future, center->future.
The next four are measured temporal role seams; the ninth is the center seam.
Unknown expectations stay unknown. No role is averaged into the center.
"""
from __future__ import annotations

import ctypes
import math
from typing import Optional

import torch

from src.mirror_contacts import RoleFrame, centered_mirror_step


CENTERED_MIRROR_CUDA_SOURCE = r"""
// Squaring finite FP32 inputs directly in FP32 can turn the same contact
// into a zero or an infinity under a simple change of units. Only this
// diagnostic kernel uses wide accumulators. Its external ABI stays FP32.
__device__ __forceinline__ double pm_center_sum(double v, double* shared) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off=16; off>0; off>>=1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    double total = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += shared[w];
    __syncthreads();
    return total;
}

extern "C" __global__ void centered_mirror_shadow_f32(
    const float* center, const float* roles,
    const float* expected_roles, const float* expected_center,
    float* statistics, float* residuals,
    float* candidate_roles, float* candidate_center, int D
) {
    int b = blockIdx.x, contact = blockIdx.y;
    const float* s = center + (long long)b * D;
    const float* source = nullptr;
    const float* target = nullptr;
    if (contact < 4) {
        const float* p = roles + ((long long)b * 4 + contact) * D;
        source = contact < 2 ? p : s;
        target = contact < 2 ? s : p;
    } else if (contact < 8) {
        int i = contact - 4;
        target = roles + ((long long)b * 4 + i) * D;
        if (expected_roles) source = expected_roles + ((long long)b * 4 + i) * D;
    } else {
        target = s;
        if (expected_center) source = expected_center + (long long)b * D;
    }
    long long row = (long long)b * 9 + contact;
    if (!source) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            residuals[row * D + d] = 0.0f;
            if (contact < 8) candidate_roles[((long long)b*4 + contact-4)*D+d] = target[d];
            else candidate_center[(long long)b*D+d] = target[d];
        }
        if (threadIdx.x == 0) {
            for (int j = 0; j < 7; ++j) statistics[row*7+j] = nanf("");
            statistics[row*7+4] = 0.0f; // absent expectation, NOT identity
        }
        return;
    }
    __shared__ double scratch[8];
    double uu=0., vv=0., uv=0.;
    for (int d=threadIdx.x; d<D; d+=blockDim.x) {
        double u=source[d], v=target[d];
        uu += u*u; vv += v*v; uv += u*v;
    }
    uu=pm_center_sum(uu,scratch);
    vv=pm_center_sum(vv,scratch);
    uv=pm_center_sum(uv,scratch);
    double nu=sqrt(uu), nv=sqrt(vv);
    double cosine=(nu>0. && nv>0.) ? fmin(1.,fmax(-1.,(uv/nu)/nv)) : nan("");
    double alpha=uu>0. ? uv/uu : 0.;
    double rr=0., plus=0., minus=0.;
    for (int d=threadIdx.x; d<D; d+=blockDim.x) {
        double u=source[d], v=target[d], r=v-alpha*u;
        residuals[row*D+d]=r;
        rr+=r*r;
        if (nu>0.0f && nv>0.0f) {
            double a=u/nu+v/nv, z=u/nu-v/nv;
            plus+=a*a; minus+=z*z;
        }
        // These are proposals in separate buffers. The live model center and
        // all supplied role/expectation tensors remain read-only.
        if (contact>=4 && contact<8)
            candidate_roles[((long long)b*4+contact-4)*D+d]=alpha*u+r;
        else if (contact==8) candidate_center[(long long)b*D+d]=alpha*u+r;
    }
    rr=pm_center_sum(rr,scratch);
    plus=sqrt(pm_center_sum(plus,scratch));
    minus=sqrt(pm_center_sum(minus,scratch));
    if (threadIdx.x==0) {
        float tie=(nu>0.0f && nv>0.0f) ? (plus-minus)/(plus+minus) : nanf("");
        float* out=statistics+row*7;
        out[0]=alpha; out[1]=cosine; out[2]=tie;
        out[3]=nv>0.0 ? sqrt(rr)/nv : 0.0;
        out[4]=1.0f; out[5]=nu; out[6]=nv;
    }
}
"""


@torch.no_grad()
def centered_mirror_shadow(
    center: torch.Tensor,
    roles: torch.Tensor,
    *,
    expected_roles: Optional[torch.Tensor] = None,
    expected_center: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Return proposals/evidence separately; ``center`` is the unchanged input.

    Float32 device arithmetic has its own roundoff. Statistics columns are
    alpha, signed cosine, signed Tie, relative scar norm, known, ||u||, ||v||.
    No GPU-to-CPU synchronization is introduced on the CUDA path.
    """
    if center.ndim != 2 or center.shape[1] == 0 or roles.shape != (center.shape[0], 4, center.shape[1]):
        raise ValueError("Expected center [B,D] and four typed roles [B,4,D], D>0")
    for value, shape in ((expected_roles, roles.shape), (expected_center, center.shape)):
        if value is not None and value.shape != shape:
            raise ValueError("Expectation must match the role/center shape")
    inputs = (center, roles, expected_roles, expected_center)
    if any(v is not None and v.device != center.device for v in inputs):
        raise ValueError("All participants must be on the same device")
    s, p, ep, es = tuple(None if v is None else v.float().contiguous() for v in inputs)
    b, d = s.shape
    stats = torch.empty((b, 9, 7), dtype=torch.float32, device=s.device)
    residuals = torch.zeros((b, 9, d), dtype=torch.float32, device=s.device)
    candidate_roles, candidate_center = torch.empty_like(p), torch.empty_like(s)
    if b and s.device.type == "cuda":
        from src.pure_mirror_agents_nvrtc import get_pure_mirror_kernels
        driver, kernels = get_pure_mirror_kernels(s.device)
        ptrs = [ctypes.c_void_p(0 if v is None else v.data_ptr())
                for v in (s, p, ep, es, stats, residuals, candidate_roles, candidate_center)]
        dim = ctypes.c_int(d)
        args = (ctypes.c_void_p * 9)(*(ctypes.addressof(v) for v in ptrs), ctypes.addressof(dim))
        with torch.cuda.device(s.device):
            rc = driver.cuLaunchKernel(
                kernels[b"centered_mirror_shadow_f32"], b, 9, 1, 256, 1, 1, 0,
                ctypes.c_void_p(torch.cuda.current_stream(s.device).cuda_stream), args, None,
            )
        if rc:
            raise RuntimeError(f"cuLaunchKernel(centered_mirror_shadow_f32) failed: {rc}")
    else:
        for i in range(b):
            actual = RoleFrame(tuple(tuple(row) for row in p[i].tolist()))
            expected = None if ep is None else RoleFrame(tuple(tuple(row) for row in ep[i].tolist()))
            step = centered_mirror_step(s[i].tolist(), actual, expected=expected,
                                        expected_center=None if es is None else es[i].tolist())
            contacts = step.readings + tuple(step.role_contacts.matrix[j][j] for j in range(4)) + (step.seam,)
            candidate_roles[i].copy_(p[i])
            candidate_center[i].copy_(s[i])
            for j, c in enumerate(contacts):
                if c is None:
                    stats[i, j].fill_(float("nan"))
                    stats[i, j, 4] = 0
                    continue
                nu, nv = math.hypot(*c.source), math.hypot(*c.target)
                stats[i, j] = torch.tensor((c.alpha, c.cosine if c.cosine is not None else float("nan"),
                    c.signed_tie if c.signed_tie is not None else float("nan"),
                    c.residual_norm / nv if nv else 0, 1, nu, nv))
                residuals[i, j] = torch.tensor(c.residual)
                if 4 <= j < 8:
                    candidate_roles[i, j - 4] = torch.tensor(c.advance())
                elif j == 8:
                    candidate_center[i] = torch.tensor(c.advance())
    return {"center": center, "candidate_center": candidate_center,
            "candidate_roles": candidate_roles, "statistics": stats, "residuals": residuals}
