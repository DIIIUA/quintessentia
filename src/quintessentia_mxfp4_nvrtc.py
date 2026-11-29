"""Self-contained NVRTC CUDA kernels for lossless GGML MXFP4 (type 39) dequantization
and unified combinatorial multi-cube MoE execution (`gate + up + clamped SwiGLU/SiLU`
and `down + bias + router-weighted accumulation` directly over packed 17-byte MXFP4 blocks).

Eliminates multi-GB temporary BF16 dequantization buffers and Python tensor-allocation
overhead during MoE decode while combining experts in-place from heterogeneous memory tiers
(L1 VRAM Cube arena + L2/L3 Combinatorial Staging buffer) in a single GPU launch.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import torch

from src.quintessentia_q1_cube_nvrtc import PTX_CACHE_DIR, _load_driver_and_nvrtc


_MXFP4_CUDA_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

// Register-only branchless FP4 E2M1 (doubled) decoder: ZERO __constant__ warp serialization!
// Maps 0..7 -> {0, 1, 2, 3, 4, 6, 8, 12} and 8..15 -> {-0, -1, -2, -3, -4, -6, -8, -12}.
__device__ __forceinline__ float mxfp4_nib_doubled(uint32_t q) {
    uint32_t mag = q & 7u;
    uint32_t v = (mag < 2u) ? mag : ((2u + (mag & 1u)) << ((mag >> 1) - 1u));
    float f = __uint2float_rn(v);
    return (q & 8u) ? -f : f;
}

__device__ __forceinline__ float mxfp4_e8m0_half(uint8_t e) {
    uint32_t eu = (uint32_t)e;
    uint32_t bits = (eu < 2u) ? (0x00200000u << eu) : ((eu - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    // Round-to-nearest-even to BF16
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Kernel 1: Fast GGML MXFP4 (17B/32 weights) -> BF16 bulk dequantizer (for prefill & general loads)
extern "C" __global__ void mxfp4_dequant_bf16(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t num_blocks
) {
    int64_t b = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (b >= num_blocks) return;

    const uint8_t* blk = src + b * 17LL;
    float d = mxfp4_e8m0_half(blk[0]);
    uint16_t* out = dst + b * 32LL;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t q = blk[1 + j];
        out[j]      = f32_to_bf16_rn(d * mxfp4_nib_doubled(q & 0x0Fu));
        out[j + 16] = f32_to_bf16_rn(d * mxfp4_nib_doubled(q >> 4));
    }
}

__device__ __forceinline__ const uint8_t* expert_slot_ptr(
    const uint8_t* arena_ptr, int sid, int64_t stride, int block_rows
) {
    if (block_rows > 0) {
        const uint64_t* blocks = reinterpret_cast<const uint64_t*>(arena_ptr);
        return reinterpret_cast<const uint8_t*>(blocks[sid / block_rows])
            + (int64_t)(sid % block_rows) * stride;
    }
    return arena_ptr + (int64_t)sid * stride;
}

// Kernel 2: Coalesced 16-lanes-per-block Unified Combinatorial Multi-Cube Gate + Up + Bias + Activation
// Each warp (32 lanes) processes 2 contiguous 17-byte MXFP4 blocks in parallel (16 lanes = 16 contiguous bytes!).
extern "C" __global__ void mxfp4_comb_gate_up_act_f32(
    const float* __restrict__ x_in,
    const uint8_t* __restrict__ arena_ptr,
    const uint8_t* __restrict__ stage_ptr,
    const int32_t* __restrict__ slot_ids,
    const uint16_t* __restrict__ gate_bias_bf16,
    const uint16_t* __restrict__ up_bias_bf16,
    float* __restrict__ act_out,
    int E,
    int N,
    int K,
    int64_t arena_stride,
    int64_t stage_stride,
    int64_t gate_off,
    int64_t up_off,
    float alpha,
    float limit,
    int up_plus_one,
    int arena_block_rows
) {
    extern __shared__ float smem_x[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        smem_x[i] = x_in[i];
    }
    __syncthreads();

    int e = blockIdx.y;
    if (e >= E) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    int32_t sid = slot_ids[e];
    const uint8_t* exp_base = (sid >= 0)
        ? expert_slot_ptr(arena_ptr, sid, arena_stride, arena_block_rows)
        : (stage_ptr + (int64_t)(-sid - 1) * stage_stride);

    int nb = K >> 5;
    int64_t row_bytes = (int64_t)nb * 17LL;
    const uint8_t* g_row = exp_base + gate_off + (int64_t)n * row_bytes;
    const uint8_t* u_row = exp_base + up_off   + (int64_t)n * row_bytes;

    int sub = lane & 15;       // 0..15 -> exact contiguous byte index inside the 16-byte nibble payload!
    int half_id = lane >> 4;   // 0 or 1 -> 2 blocks per warp iteration

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    for (int b = half_id; b < nb; b += 2) {
        const uint8_t* gb = g_row + (int64_t)b * 17LL;
        const uint8_t* ub = u_row + (int64_t)b * 17LL;
        float x0 = smem_x[(b << 5) + sub];
        float x1 = smem_x[(b << 5) + 16 + sub];

        float dg = mxfp4_e8m0_half(__ldg(gb));
        float du = mxfp4_e8m0_half(__ldg(ub));
        uint8_t qg = __ldg(gb + 1 + sub);
        uint8_t qu = __ldg(ub + 1 + sub);

        float vg = fmaf(mxfp4_nib_doubled(qg & 0x0Fu), x0, mxfp4_nib_doubled(qg >> 4) * x1);
        float vu = fmaf(mxfp4_nib_doubled(qu & 0x0Fu), x0, mxfp4_nib_doubled(qu >> 4) * x1);
        sum_g = fmaf(dg, vg, sum_g);
        sum_u = fmaf(du, vu, sum_u);
    }

    sum_g = warp_reduce_sum_f32(sum_g);
    sum_u = warp_reduce_sum_f32(sum_u);

    if (lane == 0) {
        int64_t idx = (int64_t)e * (int64_t)N + (int64_t)n;
        if (gate_bias_bf16 != 0) sum_g += bf16_to_f32(gate_bias_bf16[idx]);
        if (up_bias_bf16   != 0) sum_u += bf16_to_f32(up_bias_bf16[idx]);

        if (limit > 0.0f) {
            if (sum_g > limit) sum_g = limit;
            if (sum_u > limit) sum_u = limit;
            if (sum_u < -limit) sum_u = -limit;
        }
        float sig = 1.0f / (1.0f + __expf(-sum_g * alpha));
        float glu = sum_g * sig;
        float act = up_plus_one ? ((sum_u + 1.0f) * glu) : (sum_u * glu);
        act_out[idx] = act;
    }
}

// Kernel 3: Coalesced 16-lanes-per-block Unified Combinatorial Multi-Cube Down + Bias + Router Weights
// Precomputes per-block absmax in shared memory once per block so exact zero-block skip costs 1 register check.
extern "C" __global__ void mxfp4_comb_down_weighted_f32(
    const float* __restrict__ act_in,
    const uint8_t* __restrict__ arena_ptr,
    const uint8_t* __restrict__ stage_ptr,
    const int32_t* __restrict__ slot_ids,
    const uint16_t* __restrict__ down_bias_bf16,
    const float* __restrict__ router_weights,
    float* __restrict__ partial_out,
    int E,
    int N_out,
    int K_in,
    int64_t arena_stride,
    int64_t stage_stride,
    int64_t down_off,
    float zero_block_thresh,
    int arena_block_rows
) {
    int e = blockIdx.y;
    if (e >= E) return;

    int nb = K_in >> 5;
    extern __shared__ float smem[];
    float* smem_a = smem;
    float* smem_bmax = smem + K_in;

    const float* a_src = act_in + (int64_t)e * (int64_t)K_in;
    for (int i = threadIdx.x; i < K_in; i += blockDim.x) {
        smem_a[i] = a_src[i];
    }
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float* ab = smem_a + (b << 5);
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float av = fabsf(ab[j]);
            if (av > am) am = av;
        }
        smem_bmax[b] = am;
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N_out) return;

    int32_t sid = slot_ids[e];
    const uint8_t* exp_base = (sid >= 0)
        ? expert_slot_ptr(arena_ptr, sid, arena_stride, arena_block_rows)
        : (stage_ptr + (int64_t)(-sid - 1) * stage_stride);

    int64_t row_bytes = (int64_t)nb * 17LL;
    const uint8_t* d_row = exp_base + down_off + (int64_t)n * row_bytes;

    int sub = lane & 15;
    int half_id = lane >> 4;
    float sum_d = 0.0f;

    for (int b = half_id; b < nb; b += 2) {
        if (smem_bmax[b] <= zero_block_thresh) continue;
        const uint8_t* db = d_row + (int64_t)b * 17LL;
        float a0 = smem_a[(b << 5) + sub];
        float a1 = smem_a[(b << 5) + 16 + sub];
        float dd = mxfp4_e8m0_half(__ldg(db));
        uint8_t qd = __ldg(db + 1 + sub);
        float vd = fmaf(mxfp4_nib_doubled(qd & 0x0Fu), a0, mxfp4_nib_doubled(qd >> 4) * a1);
        sum_d = fmaf(dd, vd, sum_d);
    }

    sum_d = warp_reduce_sum_f32(sum_d);
    if (lane == 0) {
        int64_t idx = (int64_t)e * (int64_t)N_out + (int64_t)n;
        if (down_bias_bf16 != 0) sum_d += bf16_to_f32(down_bias_bf16[idx]);
        partial_out[idx] = sum_d * router_weights[e];
    }
}
"""

_KERNEL_NAMES = (
    "mxfp4_dequant_bf16",
    "mxfp4_comb_gate_up_act_f32",
    "mxfp4_comb_down_weighted_f32",
)

_MOD_CACHE: dict[int, tuple[Any, dict[str, Any]]] = {}
_SCRATCH_CACHE: dict[int, dict[str, torch.Tensor]] = {}


def _compile_mxfp4_ptx(major: int, minor: int, nvrtc: Any) -> bytes:
    src_bytes = _MXFP4_CUDA_SRC.encode("utf-8")
    digest = hashlib.sha256(src_bytes).hexdigest()[:16]
    cache_dir = Path(os.environ.get("QUINTESSENTIA_PTX_CACHE", str(PTX_CACHE_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"quintessentia_mxfp4_sm{major}{minor}_{digest}.ptx"
    if cache_file.is_file():
        data = cache_file.read_bytes()
        return data if data.endswith(b"\x00") else data + b"\x00"

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"quintessentia_mxfp4.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram(mxfp4) failed rc={rc}")
    try:
        arch_flag = f"--gpu-architecture=compute_{major}{minor}".encode("utf-8")
        opts = (ctypes.c_char_p * 2)(arch_flag, b"--use_fast_math")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError(f"NVRTC MXFP4 compile failed ({rc}):\n{log_buf.value.decode('utf-8', errors='replace')}")
        ptx_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        rc = nvrtc.nvrtcGetPTX(prog, ptx_buf)
        if rc != 0:
            raise RuntimeError(f"nvrtcGetPTX(mxfp4) failed rc={rc}")
        raw_ptx = ptx_buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    try:
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(raw_ptx)
        os.replace(tmp, cache_file)
    except OSError:
        pass
    return raw_ptx


def _get_mxfp4_kernels(device: torch.device) -> tuple[Any, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _MOD_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    nvcuda, nvrtc = _load_driver_and_nvrtc()
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f"cuda:{dev_idx}")
        major, minor = torch.cuda.get_device_capability(dev_idx)
        ptx = _compile_mxfp4_ptx(major, minor, nvrtc)
        ptx_buf = ctypes.create_string_buffer(ptx)

        mod = ctypes.c_void_p()
        rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(ptx_buf, ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData(mxfp4) failed rc={rc}")

        fns: dict[str, Any] = {"_module": mod}
        for name in _KERNEL_NAMES:
            fn = ctypes.c_void_p()
            rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            fns[name] = fn

    _MOD_CACHE[dev_idx] = (nvcuda, fns)
    return nvcuda, fns


def _get_scratch(device: torch.device, e_cnt: int, inter_n: int, hidden_d: int) -> dict[str, torch.Tensor]:
    dev_idx = 0 if device.index is None else int(device.index)
    sc = _SCRATCH_CACHE.get(dev_idx)
    if sc is None:
        sc = {}
        _SCRATCH_CACHE[dev_idx] = sc

    if "act" not in sc or sc["act"].shape[0] < e_cnt or sc["act"].shape[1] < inter_n:
        sc["act"] = torch.empty((max(e_cnt, 8), inter_n), dtype=torch.float32, device=device)
    if "partial" not in sc or sc["partial"].shape[0] < e_cnt or sc["partial"].shape[1] < hidden_d:
        sc["partial"] = torch.empty((max(e_cnt, 8), hidden_d), dtype=torch.float32, device=device)
    if "slots" not in sc or sc["slots"].numel() < e_cnt:
        sc["slots"] = torch.empty(max(e_cnt, 16), dtype=torch.int32, device=device)
    if "slots_pin_ring" not in sc or sc["slots_pin_ring"].shape[1] < e_cnt:
        sc["slots_pin_ring"] = torch.empty((8, max(e_cnt, 16)), dtype=torch.int32, pin_memory=True)
        sc["slots_ring_i"] = 0
        sc["slots_events"] = [torch.cuda.Event() for _ in range(8)]
        sc["slots_event_pending"] = [False] * 8
    if "weights" not in sc or sc["weights"].numel() < e_cnt:
        sc["weights"] = torch.empty(max(e_cnt, 16), dtype=torch.float32, device=device)
    return sc


def launch_mxfp4_dequant_bf16(u8: torch.Tensor, numel: int) -> torch.Tensor:
    """Fast NVRTC CUDA dequantization of GGML MXFP4 (`u8`) directly to `torch.bfloat16`."""
    if not u8.is_cuda or numel == 0 or (numel & 31) != 0:
        raise ValueError("launch_mxfp4_dequant_bf16 requires CUDA uint8 tensor with numel % 32 == 0")
    num_blocks = numel // 32
    if u8.numel() != num_blocks * 17:
        raise ValueError(f"MXFP4 byte size mismatch: got {u8.numel()}, expected {num_blocks * 17}")
    u8_c = u8.contiguous()
    out = torch.empty(numel, dtype=torch.bfloat16, device=u8.device)

    nvcuda, fns = _get_mxfp4_kernels(u8.device)
    stream = torch.cuda.current_stream(u8.device).cuda_stream

    p_src = ctypes.c_void_p(u8_c.data_ptr())
    p_dst = ctypes.c_void_p(out.data_ptr())
    p_nb = ctypes.c_int64(num_blocks)
    params = (ctypes.c_void_p * 3)(ctypes.addressof(p_src), ctypes.addressof(p_dst), ctypes.addressof(p_nb))

    block = 256
    grid = (num_blocks + block - 1) // block
    rc = nvcuda.cuLaunchKernel(
        fns["mxfp4_dequant_bf16"],
        grid, 1, 1,
        block, 1, 1,
        0,
        ctypes.c_void_p(stream),
        params,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(mxfp4_dequant_bf16) failed rc={rc}")
    return out


def launch_mxfp4_combinatorial_moe_t1(
    *,
    x: torch.Tensor,
    arena: Optional[torch.Tensor],
    stage: Optional[torch.Tensor],
    slot_ids: Optional[list[int]] = None,
    slot_ids_gpu: Optional[torch.Tensor] = None,
    router_weights: torch.Tensor,
    inter_dim: int,
    hidden_dim: int,
    arena_stride: int,
    stage_stride: int,
    gate_off: int,
    up_off: int,
    down_off: int,
    gate_bias: Optional[torch.Tensor] = None,
    up_bias: Optional[torch.Tensor] = None,
    down_bias: Optional[torch.Tensor] = None,
    alpha: float = 1.702,
    limit: float = 7.0,
    up_plus_one: bool = True,
    zero_block_thresh: float = 0.0,
) -> torch.Tensor:
    """Execute a combinatorial multi-expert MoE forward for T=1 directly on packed MXFP4 blocks.

    Experts are read in-place from `arena` (`slot_ids[e] >= 0`) and/or `stage` (`slot_ids[e] < 0`)
    with zero BF16 expansion and zero temporary weight copies. Passing `slot_ids_gpu` (int32 CUDA)
    eliminates all CPU-GPU synchronization across all layers.
    """
    dev = x.device
    if slot_ids_gpu is not None:
        e_cnt = int(slot_ids_gpu.numel())
    else:
        e_cnt = len(slot_ids) if slot_ids is not None else 0
    if e_cnt == 0:
        return torch.zeros((1, hidden_dim), dtype=x.dtype, device=dev)
    if (hidden_dim & 31) != 0 or (inter_dim & 31) != 0:
        raise ValueError(f"MXFP4 fused MoE requires dims divisible by 32, got H={hidden_dim}, I={inter_dim}")

    nvcuda, fns = _get_mxfp4_kernels(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    sc = _get_scratch(dev, e_cnt, inter_dim, hidden_dim)

    x_f32 = x.reshape(-1).float().contiguous()
    if slot_ids_gpu is not None:
        slots_t = slot_ids_gpu.to(device=dev, dtype=torch.int32).contiguous()
    else:
        slots_t = sc["slots"][:e_cnt]
        ring_i = int(sc["slots_ring_i"]) & 7
        sc["slots_ring_i"] = ring_i + 1
        ev = sc["slots_events"][ring_i]
        if sc["slots_event_pending"][ring_i]:
            ev.synchronize()
        sp = sc["slots_pin_ring"][ring_i, :e_cnt]
        for _i, _sid in enumerate(slot_ids):
            sp[_i] = int(_sid)
        slots_t.copy_(sp, non_blocking=True)
        ev.record(torch.cuda.current_stream(dev))
        sc["slots_event_pending"][ring_i] = True
    w_t = sc["weights"][:e_cnt]
    w_t.copy_(router_weights.reshape(-1).float())

    act_buf = sc["act"][:e_cnt, :inter_dim]
    partial_buf = sc["partial"][:e_cnt, :hidden_dim]

    gb_c = gate_bias.to(device=dev, dtype=torch.bfloat16).contiguous() if gate_bias is not None else None
    ub_c = up_bias.to(device=dev, dtype=torch.bfloat16).contiguous() if up_bias is not None else None
    db_c = down_bias.to(device=dev, dtype=torch.bfloat16).contiguous() if down_bias is not None else None

    arena_block_rows = int(getattr(arena, 'rows_per_block', 0))
    arena_ptr_v = (arena.block_ptrs.data_ptr() if arena_block_rows else arena.data_ptr()) if arena is not None else 0
    stage_ptr_v = stage.data_ptr() if stage is not None else 0

    # --- Launch Kernel 2: fused gate + up + bias + activation ---
    p_x = ctypes.c_void_p(x_f32.data_ptr())
    p_arena = ctypes.c_void_p(arena_ptr_v)
    p_stage = ctypes.c_void_p(stage_ptr_v)
    p_slots = ctypes.c_void_p(slots_t.data_ptr())
    p_gb = ctypes.c_void_p(gb_c.data_ptr() if gb_c is not None else 0)
    p_ub = ctypes.c_void_p(ub_c.data_ptr() if ub_c is not None else 0)
    p_act = ctypes.c_void_p(act_buf.data_ptr())
    p_E = ctypes.c_int32(e_cnt)
    p_N = ctypes.c_int32(inter_dim)
    p_K = ctypes.c_int32(hidden_dim)
    p_as = ctypes.c_int64(int(arena_stride))
    p_ss = ctypes.c_int64(int(stage_stride))
    p_go = ctypes.c_int64(int(gate_off))
    p_uo = ctypes.c_int64(int(up_off))
    p_alpha = ctypes.c_float(float(alpha))
    p_limit = ctypes.c_float(float(limit))
    p_up1 = ctypes.c_int32(1 if up_plus_one else 0)
    p_block_rows = ctypes.c_int32(arena_block_rows)

    params1 = (ctypes.c_void_p * 18)(
        ctypes.addressof(p_x), ctypes.addressof(p_arena), ctypes.addressof(p_stage), ctypes.addressof(p_slots),
        ctypes.addressof(p_gb), ctypes.addressof(p_ub), ctypes.addressof(p_act),
        ctypes.addressof(p_E), ctypes.addressof(p_N), ctypes.addressof(p_K),
        ctypes.addressof(p_as), ctypes.addressof(p_ss), ctypes.addressof(p_go), ctypes.addressof(p_uo),
        ctypes.addressof(p_alpha), ctypes.addressof(p_limit), ctypes.addressof(p_up1),
        ctypes.addressof(p_block_rows),
    )
    warps_per_block = 8
    block_sz = warps_per_block * 32
    grid_x1 = (inter_dim + warps_per_block - 1) // warps_per_block
    smem1 = hidden_dim * 4
    rc = nvcuda.cuLaunchKernel(
        fns["mxfp4_comb_gate_up_act_f32"],
        grid_x1, e_cnt, 1,
        block_sz, 1, 1,
        smem1,
        ctypes.c_void_p(stream),
        params1,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(mxfp4_comb_gate_up_act_f32) failed rc={rc}")

    # --- Launch Kernel 3: fused down + bias + router weight ---
    p_db = ctypes.c_void_p(db_c.data_ptr() if db_c is not None else 0)
    p_w = ctypes.c_void_p(w_t.data_ptr())
    p_part = ctypes.c_void_p(partial_buf.data_ptr())
    p_N2 = ctypes.c_int32(hidden_dim)
    p_K2 = ctypes.c_int32(inter_dim)
    p_do = ctypes.c_int64(int(down_off))
    p_zth = ctypes.c_float(float(zero_block_thresh))

    params2 = (ctypes.c_void_p * 15)(
        ctypes.addressof(p_act), ctypes.addressof(p_arena), ctypes.addressof(p_stage), ctypes.addressof(p_slots),
        ctypes.addressof(p_db), ctypes.addressof(p_w), ctypes.addressof(p_part),
        ctypes.addressof(p_E), ctypes.addressof(p_N2), ctypes.addressof(p_K2),
        ctypes.addressof(p_as), ctypes.addressof(p_ss), ctypes.addressof(p_do), ctypes.addressof(p_zth),
        ctypes.addressof(p_block_rows),
    )
    grid_x2 = (hidden_dim + warps_per_block - 1) // warps_per_block
    smem2 = (inter_dim + (inter_dim >> 5)) * 4
    rc = nvcuda.cuLaunchKernel(
        fns["mxfp4_comb_down_weighted_f32"],
        grid_x2, e_cnt, 1,
        block_sz, 1, 1,
        smem2,
        ctypes.c_void_p(stream),
        params2,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(mxfp4_comb_down_weighted_f32) failed rc={rc}")

    return partial_buf.sum(dim=0, keepdim=True).to(dtype=x.dtype)
