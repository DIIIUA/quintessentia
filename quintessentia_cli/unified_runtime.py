"""Quintessentia runtime: W4A16 + NVRTC kernels + native MTP speculative decoding + budgeted VRAM.

`QuintessentiaUnifiedEngine` combines:
- NVRTC CUDA kernels, including single-weight-read multi-row kernels (`M in {1,2,3,4}`)
- Native MTP head (`QuintessentiaNativeMTPHead`, ~130 MiB Q4)
- `QuintessentiaDraftVocab`, `QuintessentiaSpecGate`, `quintessentia_spec_lookup`, `HybridSpecSnapshotManager`
- VRAM modes `normal` (almost all free VRAM, with a safety reserve) and `turbo` (all of it):
  all layers resident when they fit, otherwise resident layers + an equal-slot streaming ring
- Chunked prefill that projects only the last position onto the vocabulary
- Cooperative cancellation and guaranteed VRAM cleanup (`try/finally`) for every generation
- `QuintessentiaKVPrefixSession`: universal multi-turn KV / GatedDeltaNet prefix reuse with host-RAM parking
- Quintessentia containers, standard Hugging Face shards, and sliced GGUF checkpoints (see `model_source`)
- Optional `ZeroProbSubspaceVocabHead` (`--fast-vocab`, off by default)
"""
from __future__ import annotations

from .host_memory_pool import with_host_pool, close_engine_pool, engine_pool_stats, active_pool, optional_cache_bytes, pooled_cpu, PoolExhausted, cleanup_resources

import contextlib
import copy
import functools
import hashlib
import inspect
import ctypes
from dataclasses import asdict, dataclass
import gc
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import types
from typing import Any, Callable, Iterator
from .early_outcome import PrefillOutcome, VerifiedOutcome

import torch


from .runtime_config import (compute_runtime_limits, model_context_limit, PROJECT_ROOT, VRAM_MODES, ContextBudgetExceeded, GenerationCancelled,
                             find_quintessentia_root, checkpoint_manifest_path)

_RUNTIME_WARN_LOCK = threading.Lock()
_RUNTIME_WARNED: set[str] = set()


def _warn_runtime_once(key: str, message: str) -> None:
    with _RUNTIME_WARN_LOCK:
        if key in _RUNTIME_WARNED or len(_RUNTIME_WARNED) >= 32:
            return
        _RUNTIME_WARNED.add(key)
    try:
        print(f"[Quintessentia] WARNING: {message}", file=sys.stderr, flush=True)
    except OSError:
        pass


def _safe_cuda_device_name(device: Any) -> str:
    try:
        dev_cnt = int(torch.cuda.device_count() or 0)
    except (AssertionError, RuntimeError, AttributeError):
        dev_cnt = 0
    if isinstance(device, torch.device) and device.type == "cuda" and dev_cnt > 0:
        idx = 0 if device.index is None else int(device.index)
        if idx < 0 or idx >= dev_cnt:
            return "NONE"
    try:
        return str(torch.cuda.get_device_name(device))
    except (AssertionError, RuntimeError, OSError):
        return "NONE"


DEFAULT_DRAFT_SEED_CORPUS = (
    "Quintessentia combines 4-bit group-64 quantization, NVRTC CUDA kernel fusion, "
    "Multi-Token Prediction (MTP), GatedDeltaNet recurrent state snapshots, and "
    "PCIe triple-ring asynchronous DMA prefetching.\n"
    "В физике шин памяти видеокарты главная задержка при генерации по одному токену "
    "возникает из-за повторного чтения весов слоёв из GDDR6. Спекулятивная проверка "
    "нескольких кандидатов за один проход делит чтение весов на 2-3 токена без потери точности.\n"
    "def verify_ring_slot_lease(slot_id: int, layer_idx: int) -> bool:\n"
    "    return slot_id >= 0 and layer_idx >= 0\n"
)


class QuintessentiaDraftVocab:
    """Port of `upstream_colibri/c/draft_vocab.h` scored via `indexed_vocab_gemv_q4_f32`."""

    NEAR_NUM = 3
    NEAR_DEN = 4
    HALVE_EVERY = 1024

    def __init__(self, vocab_size: int, top_k: int = 16000, device: torch.device = torch.device("cuda")):
        self.vocab_size = int(vocab_size)
        self.top_k = min(int(top_k), self.vocab_size)
        self.device = device
        self.counts = torch.zeros(self.vocab_size, dtype=torch.float32)
        self.in_conversation = torch.zeros(self.vocab_size, dtype=torch.bool)
        self.in_list = torch.zeros(self.vocab_size, dtype=torch.bool)
        self.counted = 0
        self.gpu_list: torch.Tensor | None = None
        self.stats = {"picks": 0, "picks_inside": 0, "appended": 0, "rebuilds": 0, "halvings": 0}

    def seed_from_corpus_tokens(self, token_ids: list[int]) -> None:
        for tid in token_ids:
            if 0 <= tid < self.vocab_size:
                self.counts[tid] += 1.0

    def _count_one(self, tok: int) -> bool:
        self.counts[tok] += 1.0
        self.counted += 1
        if self.counted >= self.HALVE_EVERY:
            self.counts.mul_(0.5)
            self.counted = 0
            self.stats["halvings"] += 1
            return True
        return False

    def rebuild(self) -> None:
        pos_mask = self.counts > 0
        n_pos = int(pos_mask.sum().item())
        if n_pos >= self.top_k:
            kth_val = float(torch.topk(self.counts, k=self.top_k).values[-1].item())
            cutoff = (self.NEAR_NUM / self.NEAR_DEN) * kth_val
            selected = (self.counts >= cutoff) | self.in_conversation
        else:
            selected = pos_mask | self.in_conversation
            rem = self.top_k - int(selected.sum().item())
            if rem > 0:
                not_sel = (~selected).nonzero(as_tuple=False).squeeze(-1)[:rem]
                selected[not_sel] = True

        self.in_list = selected
        idx_cpu = selected.nonzero(as_tuple=False).squeeze(-1).to(torch.int32)
        self.gpu_list = idx_cpu.to(self.device, non_blocking=True).unsqueeze(0).contiguous()
        self.stats["rebuilds"] += 1

    def begin_request(self, prompt_ids: list[int], cached_prompt_tokens: int = 0) -> None:
        self.in_conversation.zero_()
        for tid in prompt_ids:
            if 0 <= tid < self.vocab_size:
                self.in_conversation[tid] = True
        for tid in prompt_ids[cached_prompt_tokens:]:
            if 0 <= tid < self.vocab_size:
                self._count_one(tid)
        self.rebuild()

    def observe_picked_token(self, tok: int) -> None:
        if not (0 <= tok < self.vocab_size):
            return
        self.stats["picks"] += 1
        was_inside = bool(self.in_list[tok].item())
        if was_inside:
            self.stats["picks_inside"] += 1
        self.in_conversation[tok] = True
        halved = self._count_one(tok)
        if halved:
            self.rebuild()
        elif not was_inside:
            self.in_list[tok] = True
            new_id = torch.tensor([[tok]], dtype=torch.int32, device=self.device)
            self.gpu_list = torch.cat([self.gpu_list, new_id], dim=1).contiguous()
            self.stats["appended"] += 1


def quintessentia_spec_lookup(history: list[int], max_drafts: int = 2, max_n: int = 5, min_n: int = 2) -> list[int]:
    """Port of `spec_lookup` from `upstream_colibri/c/spec_draft.h`."""
    H = len(history)
    if H < min_n + 1 or max_drafts <= 0:
        return []
    search_start = max(0, H - 1024)
    for n in range(min(max_n, H - 1), min_n - 1, -1):
        pat = history[H - n :]
        last_tok = pat[-1]
        for pos in range(H - n - 1, search_start + n - 2, -1):
            if history[pos] == last_tok and history[pos - n + 1 : pos + 1] == pat:
                nxt_start = pos + 1
                nxt_end = min(H - 1, nxt_start + max_drafts)
                if nxt_end > nxt_start:
                    return history[nxt_start:nxt_end]
    return []


class QuintessentiaSpecGate:
    """Port of confidence-scheduled `SpecGate` from `upstream_colibri/c/spec_draft.h`."""

    SRC_MTP = 0
    SRC_LOOKUP = 1
    SRC_Q1 = 2
    NUM_SOURCES = 3
    PBINS = 10

    def __init__(self, max_drafts: int = 2, force_off: bool = False):
        self.max_drafts = max_drafts
        self.off = force_off
        # No synthetic accepted rows or latency samples on a fresh turn.
        self.acc = [[0.] * 4 for _ in range(self.NUM_SOURCES)]
        self.acc_w = [[0.] * 4 for _ in range(self.NUM_SOURCES)]
        self.t = [0.0] * 6
        self.t_w = [0.0] * 6
        self.rho = self.rho_w = 0.0
        self.d = [0.0] * self.NUM_SOURCES
        self.d_w = [0.0] * self.NUM_SOURCES
        self.pb = [{} for _ in range(self.NUM_SOURCES)]
        self.pb_w = [{} for _ in range(self.NUM_SOURCES)]
        self.deferred = [0] * self.NUM_SOURCES
        self.prop = [[0, 0, 0, 0] for _ in range(self.NUM_SOURCES)]
        self.hit = [[0, 0, 0, 0] for _ in range(self.NUM_SOURCES)]
        self.verifies = [0] * self.NUM_SOURCES
        self.declined = [0] * self.NUM_SOURCES

    @staticmethod
    def _ema(val: float, weight: float, sample: float, memory: float) -> tuple[float, float]:
        if weight < memory:
            weight += 1.0
        val += (sample - val) / weight
        return val, weight

    def record_forward(self, rows: int, seconds: float) -> None:
        if 1 <= rows < len(self.t) and seconds > 0.0:
            self.t[rows], self.t_w[rows] = self._ema(self.t[rows], self.t_w[rows], seconds, 8.0)
            if rows > 1 and self.t_w[1] > 0.0 and self.t[1] > 0.0:
                r = (seconds / self.t[1] - 1.0) / (rows - 1)
                self.rho, self.rho_w = self._ema(self.rho, self.rho_w, r, 8.0)

    def record_draft_cost(self, src: int, seconds: float) -> None:
        if 0 <= src < self.NUM_SOURCES:
            self.d[src], self.d_w[src] = self._ema(self.d[src], self.d_w[src], seconds, 8.0)

    def rows_cost(self, rows: int) -> float:
        if rows <= 1:
            return 1.0
        if rows < len(self.t) and self.t_w[rows] > 0.0 and self.t_w[1] > 0.0 and self.t[1] > 0.0:
            return self.t[rows] / self.t[1]
        return max(1., 1.0 + (rows - 1) * self.rho)

    def _pbin(self, p: float) -> int:
        b = int(p * self.PBINS) if p >= 0.0 else 0
        return max(0, min(self.PBINS - 1, b))

    def calibrated_p(self, src, p_est, pos_j):
        if p_est is not None:
            key = pos_j, self._pbin(p_est)
            if key in self.pb[src]:
                return self.pb[src][key]
        if self.acc_w[src][pos_j]:
            return self.acc[src][pos_j]
        return p_est  # None means that lookup supplied no distribution.

    def should_draft_second_mtp(self, p1: float) -> bool:
        if self.max_drafts < 2:
            return False
        return self.pick_depth(self.SRC_MTP, [p1, None]) >= 2

    def _choices(self, src, probs):
        survival = expected = 1.
        draft_cost = self.d[src] / self.t[1] if self.t[1] else 0.
        for j, p in enumerate(probs[:self.max_drafts]):
            rate = self.calibrated_p(src, p, j)
            if rate is None:
                break
            survival *= rate
            expected += survival
            yield expected / (self.rows_cost(j+2) + draft_cost)

    def expected_gain(self, src: int, probs: list[float]) -> float:
        # Gross expected yield until both times have been observed.
        return max(self._choices(src, probs), default=1.)

    def pick_depth(self, src: int, probs: list[float]) -> int:
        k = min(self.max_drafts, len(probs))
        if not k or self.off:
            return k
        vals = list(self._choices(src, probs))
        if len(vals) < k or not self.t[1]:
            return k
        best = max(range(k+1), key=lambda n: (vals[n-1] if n else 1., n))
        if best < k:
            if self.deferred[src] >= self.t_w[k+1]:
                self.deferred[src] = 0
                return k
            self.deferred[src] += 1
        if not best:
            self.declined[src] += 1
        return best

    def record_result(self, src: int, judged: int, accepted: int, probs: list[float] | None = None) -> None:
        if judged < 1 or not (0 <= src < self.NUM_SOURCES):
            return
        self.verifies[src] += 1
        for j in range(min(judged, 4)):
            self.prop[src][j] += 1
            ok = 1.0 if j < accepted else 0.0
            if j < accepted:
                self.hit[src][j] += 1
            self.acc[src][j], self.acc_w[src][j] = self._ema(self.acc[src][j], self.acc_w[src][j], ok, 16.0)
            if probs is not None and j < len(probs) and probs[j] is not None:
                b = j, self._pbin(probs[j])
                self.pb[src][b], self.pb_w[src][b] = self._ema(
                    self.pb[src].get(b, 0.), self.pb_w[src].get(b, 0.), ok, 64.0)

    def summary(self) -> dict[str, Any]:
        mtp_prop = sum(self.prop[0])
        mtp_hit = sum(self.hit[0])
        lkp_prop = sum(self.prop[1])
        lkp_hit = sum(self.hit[1])
        q1_prop = sum(self.prop[2])
        q1_hit = sum(self.hit[2])
        tot_prop = mtp_prop + lkp_prop + q1_prop
        tot_hit = mtp_hit + lkp_hit + q1_hit
        return {
            "mtp_verifies": self.verifies[0],
            "mtp_proposed": mtp_prop,
            "mtp_accepted": mtp_hit,
            "mtp_accept_rate_pct": round(100.0 * mtp_hit / max(1, mtp_prop), 2),
            "lookup_verifies": self.verifies[1],
            "lookup_proposed": lkp_prop,
            "lookup_accepted": lkp_hit,
            "lookup_accept_rate_pct": round(100.0 * lkp_hit / max(1, lkp_prop), 2),
            "q1_verifies": self.verifies[2],
            "q1_proposed": q1_prop,
            "q1_accepted": q1_hit,
            "q1_accept_rate_pct": round(100.0 * q1_hit / max(1, q1_prop), 2),
            "overall_accept_rate_pct": round(100.0 * tot_hit / max(1, tot_prop), 2),
            "declined_low_confidence": sum(self.declined),
            "measured_rho_extra_row_cost": round(self.rho, 4) if self.rho_w else None,
        }


class HybridSpecSnapshotManager:
    """GPU-resident snapshot slots for Qwen3.5's 24 GatedDeltaNet + 8 Full-Attention layers."""

    def __init__(self, config, device: torch.device, max_drafts: int = 3):
        self.device = device
        self.max_slots = max_drafts
        self.linear_layers = [i for i, lt in enumerate(config.layer_types) if lt == "linear_attention"]
        self.full_layers = [i for i, lt in enumerate(config.layer_types) if lt == "full_attention"]
        self.layer_to_lin_slot = {l_idx: pos for pos, l_idx in enumerate(self.linear_layers)}
        n_lin = len(self.linear_layers)
        conv_dim = (
            config.linear_key_head_dim * config.linear_num_key_heads * 2
            + config.linear_value_head_dim * config.linear_num_value_heads
        )
        conv_k = config.linear_conv_kernel_dim
        self.snap_conv = torch.empty((n_lin, self.max_slots, 1, conv_dim, conv_k), dtype=torch.bfloat16, device=device)
        self.snap_rec = torch.empty(
            (n_lin, self.max_slots, 1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim),
            dtype=torch.float32,
            device=device,
        )
        self.active_capture = False
        self.rollbacks = 0
        self._captured_row0_count = 0

    def begin_capture(self) -> None:
        self._captured_row0_count = 0
        self.active_capture = True

    def end_capture(self) -> None:
        self.active_capture = False

    @torch.inference_mode()
    def clear_snapshots(self) -> None:
        self.active_capture = False
        self._captured_row0_count = 0
        self.snap_conv.zero_()
        self.snap_rec.zero_()

    def save_row(self, layer_idx: int, row_r: int, conv_state: torch.Tensor, rec_state: torch.Tensor) -> None:
        if not self.active_capture or row_r >= self.max_slots:
            return
        lin_i = self.layer_to_lin_slot[layer_idx]
        c_len = conv_state.shape[-1]
        self.snap_conv[lin_i, row_r, :, :, :c_len].copy_(conv_state)
        self.snap_rec[lin_i, row_r].copy_(rec_state)
        if row_r == 0:
            self._captured_row0_count += 1

    def rollback_to_accepted(self, past_key_values: Any, accepted_drafts: int, total_drafts: int) -> bool:
        rejected = total_drafts - accepted_drafts
        if rejected <= 0:
            return True
        if accepted_drafts < 0 or accepted_drafts >= self.max_slots:
            return False
        if self._captured_row0_count < len(self.linear_layers):
            return False
        for l_idx in self.linear_layers:
            lin_i = self.layer_to_lin_slot[l_idx]
            cs = past_key_values.get_conv_state(l_idx, state_idx=0)
            rs = past_key_values.get_recurrent_state(l_idx, state_idx=0)
            c_len = cs.shape[-1]
            cs.copy_(self.snap_conv[lin_i, accepted_drafts, :, :, :c_len])
            rs.copy_(self.snap_rec[lin_i, accepted_drafts])
        for l_idx in self.full_layers:
            if l_idx < len(past_key_values.layers):
                past_key_values.layers[l_idx].crop(-rejected)
        self.rollbacks += 1
        return True

    def rollback_linear_only(self, static_cache: Any, accepted_drafts: int) -> bool:
        """Graph-safe rollback of the 24 linear-attention states into StaticHybridKVCache (~0.15 ms)."""
        if accepted_drafts < 0 or accepted_drafts >= self.max_slots:
            return False
        for l_idx in self.linear_layers:
            lin_i = self.layer_to_lin_slot[l_idx]
            cs = static_cache.get_conv_state(l_idx, state_idx=0)
            rs = static_cache.get_recurrent_state(l_idx, state_idx=0)
            if cs is not None and rs is not None:
                c_len = cs.shape[-1]
                cs.copy_(self.snap_conv[lin_i, accepted_drafts, :, :, :c_len])
                rs.copy_(self.snap_rec[lin_i, accepted_drafts])
        self.rollbacks += 1
        return True


_DECODE_NO_MASK = {"full_attention": None, "linear_attention": None}


def fused_deltanet_multirow(
    gk: Any,
    lat_mod: Any,
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    snap_mgr: HybridSpecSnapshotManager | None = None,
) -> torch.Tensor:
    from .kernels import get_mr_kernels

    B, S, _ = hidden_states.shape
    if S == 1 and B <= 8:
        return gk.fused_deltanet_full_step(lat_mod, hidden_states, conv_state, recurrent_state)

    assert B == 1 and 2 <= S <= 4
    mrk = get_mr_kernels(gk.device)
    x_c = hidden_states.reshape(S, 4096)
    if not x_c.is_contiguous():
        x_c = x_c.contiguous()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(gk.device).cuda_stream)

    c_x = ctypes.c_uint64(x_c.data_ptr())
    c_qkv_q = ctypes.c_uint64(lat_mod.in_proj_qkv.qweight.data_ptr())
    c_qkv_s = ctypes.c_uint64(lat_mod.in_proj_qkv.scales.data_ptr())
    c_qkv_z = ctypes.c_uint64(lat_mod.in_proj_qkv.zeros.data_ptr())
    c_z_q = ctypes.c_uint64(lat_mod.in_proj_z.qweight.data_ptr())
    c_z_s = ctypes.c_uint64(lat_mod.in_proj_z.scales.data_ptr())
    c_z_z = ctypes.c_uint64(lat_mod.in_proj_z.zeros.data_ptr())
    c_b_q = ctypes.c_uint64(lat_mod.in_proj_b.qweight.data_ptr())
    c_b_s = ctypes.c_uint64(lat_mod.in_proj_b.scales.data_ptr())
    c_b_z = ctypes.c_uint64(lat_mod.in_proj_b.zeros.data_ptr())
    c_a_q = ctypes.c_uint64(lat_mod.in_proj_a.qweight.data_ptr())
    c_a_s = ctypes.c_uint64(lat_mod.in_proj_a.scales.data_ptr())
    c_a_z = ctypes.c_uint64(lat_mod.in_proj_a.zeros.data_ptr())

    c_oqkv = ctypes.c_uint64(gk.ws_qkv.data_ptr())
    c_oz = ctypes.c_uint64(gk.ws_z.data_ptr())
    c_ob = ctypes.c_uint64(gk.ws_b.data_ptr())
    c_oa = ctypes.c_uint64(gk.ws_a.data_ptr())

    p_proj = (ctypes.c_void_p * 17)(
        ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_qkv_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_qkv_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_qkv_z), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_z_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_z_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_z_z), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_b_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_b_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_b_z), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_a_q), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_a_s), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_a_z), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oqkv), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oz), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_ob), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_oa), ctypes.c_void_p),
    )
    rc0 = mrk.nvcuda.cuLaunchKernel(mrk.qkv_fns[S], 1544, 1, 1, 256, 1, 1, S * 8448, stream_ptr, p_proj, None)
    if rc0 != 0:
        raise RuntimeError(f"multirow_qkvzba_m{S} failed: {rc0}")

    w2d = lat_mod.conv1d.weight.squeeze(1)
    if not w2d.is_contiguous():
        w2d = w2d.contiguous()
    c_st = ctypes.c_uint64(conv_state.data_ptr())
    c_w = ctypes.c_uint64(w2d.data_ptr())
    c_slen = ctypes.c_int(int(conv_state.shape[-1]))
    c_alog = ctypes.c_uint64(lat_mod.A_log.data_ptr())
    c_dtb = ctypes.c_uint64(lat_mod.dt_bias.data_ptr())
    c_nw = ctypes.c_uint64(lat_mod.norm.weight.data_ptr())
    c_rec = ctypes.c_uint64(recurrent_state.data_ptr())
    c_abf = ctypes.c_int(1 if lat_mod.A_log.dtype == torch.bfloat16 else 0)
    c_dbf = ctypes.c_int(1 if lat_mod.dt_bias.dtype == torch.bfloat16 else 0)

    for r in range(S):
        c_rqkv = ctypes.c_uint64(gk.ws_qkv[r].data_ptr())
        c_rqkvc = ctypes.c_uint64(gk.ws_qkv_conv[r].data_ptr())
        c_rz = ctypes.c_uint64(gk.ws_z[r].data_ptr())
        c_rb = ctypes.c_uint64(gk.ws_b[r].data_ptr())
        c_ra = ctypes.c_uint64(gk.ws_a[r].data_ptr())
        c_rcore = ctypes.c_uint64(gk.ws_core[r].data_ptr())

        p_conv = (ctypes.c_void_p * 5)(
            ctypes.cast(ctypes.byref(c_rqkv), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_st), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rqkvc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_slen), ctypes.c_void_p),
        )
        rc1 = gk.nvcuda.cuLaunchKernel(
            gk.fns[b"fused_causal_conv1d_silu_batched"], 32, 1, 1, 256, 1, 1, 0, stream_ptr, p_conv, None
        )
        if rc1 != 0:
            raise RuntimeError(f"conv row {r} failed: {rc1}")

        p_rec = (ctypes.c_void_p * 11)(
            ctypes.cast(ctypes.byref(c_rqkvc), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ra), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_alog), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dtb), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_nw), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rec), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_rcore), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_abf), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dbf), ctypes.c_void_p),
        )
        rc2 = gk.nvcuda.cuLaunchKernel(
            gk.fns[b"fused_gated_delta_recurrent_batched"], 32, 1, 1, 128, 1, 1, 0, stream_ptr, p_rec, None
        )
        if rc2 != 0:
            raise RuntimeError(f"delta row {r} failed: {rc2}")

        if snap_mgr is not None and r < S - 1:
            snap_mgr.save_row(lat_mod.layer_idx, r, conv_state, recurrent_state)

    return lat_mod.out_proj(gk.ws_core[:S].view(1, S, 4096))


def _cache_seq_len(past: Any) -> int:
    if past is None:
        return 0
    fn = getattr(past, "get_seq_length", None)
    if not callable(fn):
        return 0
    try:
        return int(fn())
    except (AttributeError, ValueError, TypeError):
        return 0


def forward_step_all_logits(
    engine: Any,
    step_tokens: torch.Tensor,
    past_key_values: Any = None,
    prefetch_next: bool = True,
    logits_to_keep: int = 0,
) -> tuple[torch.Tensor, Any]:
    """One backbone pass. ``logits_to_keep=1`` projects only the last position onto the vocabulary.

    Prefill must always pass ``logits_to_keep=1``: projecting every prompt position materialises
    ``[1, S, 248320]`` logits (about 0.5 MiB per token in BF16, 1-2 GiB for a multi-thousand-token prompt).
    """
    extra: dict[str, Any] = (
        {"logits_to_keep": int(logits_to_keep)}
        if (logits_to_keep and getattr(engine, "_supports_logits_to_keep", True))
        else {}
    )
    if hasattr(engine, "_anchor_ring_prepare"):
        return engine._anchor_ring_forward(
            step_tokens, past_key_values=past_key_values, prefetch_next=prefetch_next, **extra
        )

    engine._prefetch_next_step = prefetch_next
    num_layers = getattr(engine.config, "num_hidden_layers", None) or len(engine._decoder_layers())
    inputs_embeds = engine._embed_step_tokens(step_tokens)
    ple_fn = getattr(engine, "_compute_per_layer_inputs", None)
    ple_inputs = ple_fn(step_tokens) if callable(ple_fn) else None
    if ple_inputs is not None:
        extra["per_layer_inputs"] = ple_inputs
    if engine.num_slots > 1 or engine.pipeline_mode != "sequential":
        first_s = engine.vram_resident_layers
        for s in range(first_s, min(first_s + engine.num_slots, num_layers)):
            if s == first_s and engine.tail_prefetched:
                engine.tail_prefetched = False
                continue
            pinned_t = engine.weight_manager.load_layer_to_pinned_slot(s, target_slot_idx=s % engine.num_slots)
            slot = engine.pipeline.get_slot_for_loading(s)
            engine.pipeline.load_tensors_async(slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)

    B, S = step_tokens.shape
    cache_kw = getattr(engine, "_cache_kwarg", "past_key_values")
    mask_arg = (
        _DECODE_NO_MASK
        if (B == 1 and 1 <= S <= 4 and past_key_values is not None and _cache_seq_len(past_key_values) > 0)
        else None
    )
    if cache_kw is not None:
        extra[cache_kw] = past_key_values
    if getattr(engine, "_supports_use_cache", True):
        extra["use_cache"] = True
    if cache_kw == "past_key_values" or mask_arg is not None:
        extra["attention_mask"] = mask_arg
    tracker = getattr(engine, "survivor_tracker", None)
    is_prefill_call = bool(logits_to_keep == 1 and (past_key_values is None or step_tokens.shape[-1] > 1))
    is_aux_call = bool(getattr(engine, "_auxiliary_depth", 0))
    if tracker is not None:
        tracker.begin_prefill_chunk(is_last_chunk=is_prefill_call, auxiliary=is_aux_call)
    try:
        outputs = engine.model(
            inputs_embeds=inputs_embeds,
            input_ids=None,
            **extra,
        )
    finally:
        if tracker is not None:
            tracker.end_prefill_chunk()
            if is_prefill_call and not is_aux_call:
                tracker.sync_draft_vocab()
    next_cache = getattr(outputs, "past_key_values", None)
    if next_cache is None and cache_kw and cache_kw != "past_key_values":
        next_cache = getattr(outputs, cache_kw, None)
    return outputs.logits, next_cache


def install_quintessentia_multirow_unifications(
    engine: Any,
    gk: Any,
    snap_mgr: HybridSpecSnapshotManager | None = None,
    enable_vocab_pruner: bool = False,
    captured: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )
    from src.quantization_q4 import QuintessentiaQ4Linear
    from .kernels import ZeroProbSubspaceVocabHead, get_mr_kernels

    mrk = get_mr_kernels(gk.device)
    if captured is None:
        captured = {}

    if not getattr(engine, "_quintessentia_mr_installed", False):
        for mod in engine.model.modules():
            if type(mod).__name__ == "Qwen3_5RMSNorm":
                eps_val = float(mod.eps)

                def make_rn_fwd(e_v):
                    def _rnf(self, x):
                        if x.is_cuda and x.dtype == torch.bfloat16 and self.weight.dtype == torch.bfloat16:
                            return gk.rmsnorm_zero_centered(x, self.weight, e_v)
                        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + e_v)
                        return (out * (1.0 + self.weight.float())).type_as(x)

                    return _rnf

                mod.forward = types.MethodType(make_rn_fwd(eps_val), mod)

        for submod in engine.model.model.layers.modules():
            if isinstance(submod, QuintessentiaQ4Linear):
                orig_qf = submod.forward

                def _mr_qfwd(x, _m=submod, _of=orig_qf):
                    M = x.numel() // x.shape[-1]
                    if x.is_cuda and x.dtype == torch.bfloat16 and _m.qweight.is_cuda and 1 <= M <= 4:
                        return mrk.linear_q4(x, _m)
                    return _of(x)

                submod.forward = _mr_qfwd

        orig_final_norm = engine.model.model.norm.forward

        def _capturing_final_norm(x):
            out = orig_final_norm(x)
            captured["post_norm"] = out
            return out

        engine.model.model.norm.forward = _capturing_final_norm

        for layer in engine.model.model.layers:
            mlp = layer.mlp
            orig_mlp_fwd = mlp.forward

            def make_mlp_fwd(orig_f):
                def _mfwd(self, x):
                    if x.is_cuda and x.dtype == torch.bfloat16 and hasattr(self.gate_proj, "qweight"):
                        M = x.numel() // x.shape[-1]
                        if x.ndim == 3 and x.shape[1] == 1 and x.shape[0] <= 8:
                            act = gk.fused_mlp_gate_up_swiglu(x, self.gate_proj, self.up_proj)
                            return self.down_proj(act)
                        if 2 <= M <= 4:
                            act = mrk.gate_up_swiglu(x, self.gate_proj, self.up_proj)
                            return self.down_proj(act)
                    return orig_f(x)

                return _mfwd

            mlp.forward = types.MethodType(make_mlp_fwd(orig_mlp_fwd), mlp)

            lat = getattr(layer, "linear_attn", None)
            if lat is not None:
                orig_lat_fwd = lat.forward

                def make_lat_fwd(orig_lf):
                    def _lfwd(self, hidden_states, cache_params=None, attention_mask=None, **kw):
                        B, S, _ = hidden_states.shape
                        if (
                            hidden_states.is_cuda
                            and ((S == 1 and B <= 8) or (B == 1 and 2 <= S <= 4))
                            and attention_mask is None
                            and cache_params is not None
                            and not cache_params.is_recording_past(self.layer_idx)
                            and hasattr(self.in_proj_qkv, "qweight")
                        ):
                            cs = cache_params.get_conv_state(self.layer_idx, state_idx=0)
                            rs = cache_params.get_recurrent_state(self.layer_idx, state_idx=0)
                            if (
                                cs is not None
                                and rs is not None
                                and cs.is_contiguous()
                                and rs.is_contiguous()
                                and rs.dtype == torch.float32
                            ):
                                return fused_deltanet_multirow(gk, self, hidden_states, cs, rs, snap_mgr=snap_mgr)
                        return orig_lf(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kw)

                    return _lfwd

                lat.forward = types.MethodType(make_lat_fwd(orig_lat_fwd), lat)

            s_attn = getattr(layer, "self_attn", None)
            if s_attn is not None:
                orig_sa_fwd = s_attn.forward

                def make_sa_fwd(orig_sf):
                    def _safwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                        B, S, _ = hidden_states.shape
                        # A linked prefill mask must reach the normal attention
                        # implementation even for a 2-4 position final chunk.
                        if (
                            not kwargs.pop("_linked_mask", False)
                            and B == 1
                            and 2 <= S <= 4
                            and past_key_values is not None
                            and past_key_values.get_seq_length() > 0
                        ):
                            input_shape = hidden_states.shape[:-1]
                            hidden_shape = (*input_shape, -1, self.head_dim)
                            query_states, gate = torch.chunk(
                                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
                            )
                            gate = gate.reshape(*input_shape, -1)
                            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                            cos, sin = position_embeddings
                            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
                            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                                self.config._attn_implementation, eager_attention_forward
                            )
                            base_kv = key_states.shape[2] - S
                            row_outs = []
                            for r in range(S):
                                ao_r, _ = attention_interface(
                                    self,
                                    query_states[:, :, r : r + 1, :],
                                    key_states[:, :, : base_kv + r + 1, :],
                                    value_states[:, :, : base_kv + r + 1, :],
                                    None,
                                    dropout=0.0,
                                    scaling=self.scaling,
                                    **kwargs,
                                )
                                row_outs.append(ao_r)
                            attn_output = torch.cat(row_outs, dim=1).reshape(*input_shape, -1).contiguous()
                            attn_output = attn_output * torch.sigmoid(gate)
                            return self.o_proj(attn_output), None
                        return orig_sf(
                            hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs
                        )

                    return _safwd

                s_attn.forward = types.MethodType(make_sa_fwd(orig_sa_fwd), s_attn)

        engine._quintessentia_mr_installed = True

    raw_q4_head = engine.model.lm_head.q4_head if hasattr(engine.model.lm_head, "q4_head") else engine.model.lm_head
    if hasattr(raw_q4_head, "qweight") and raw_q4_head.qweight.is_cuda:
        if enable_vocab_pruner:
            pin_set = set(getattr(engine.tokenizer, "all_special_ids", []) or [])
            for tok_str in ("<think>", "</think>", "<|im_end|>", "<|im_start|>", "<|endoftext|>", "\n", "\n\n"):
                for tid in engine.tokenizer.encode(tok_str, add_special_tokens=False):
                    pin_set.add(int(tid))
            pruner = ZeroProbSubspaceVocabHead(
                raw_q4_head,
                gk,
                norm_weight=engine.model.model.norm.weight,
                zero_centered_norm=True,
                rank_r=512,
                survivors=12288,
                pinned_token_ids=sorted(pin_set),
            )
            engine.model.lm_head = pruner
        else:
            orig_h_fwd = raw_q4_head.forward

            def _phfwd(x, _q=raw_q4_head, _of=orig_h_fwd):
                if x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 3:
                    M = x.numel() // x.shape[-1]
                    if x.shape[1] == 1 and x.shape[0] <= 8:
                        return gk.persistent_gemv_q4(x, _q)
                    if 2 <= M <= 4:
                        return mrk.linear_q4(x, _q)
                return _of(x)

            raw_q4_head.forward = _phfwd
            engine.model.lm_head = raw_q4_head

    return captured


def fused_deltanet_q1_multirow(
    gk: Any,
    lat_mod: Any,
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    snap_mgr: HybridSpecSnapshotManager | None = None,
) -> torch.Tensor:
    """Fused CUDA causal_conv1d + gated_delta_recurrent + RMSNormGated over Q1-Cubes (or BF16) projections."""
    B, S, _ = hidden_states.shape
    assert B == 1 and 1 <= S <= 4
    qkv = lat_mod.in_proj_qkv(hidden_states).reshape(S, 8192).contiguous()
    z = lat_mod.in_proj_z(hidden_states).reshape(S, 4096).contiguous()
    b = lat_mod.in_proj_b(hidden_states).reshape(S, 32).contiguous()
    a = lat_mod.in_proj_a(hidden_states).reshape(S, 32).contiguous()

    buf = getattr(gk, "_q1_dn_argbuf", None)
    if buf is None:
        c_rqkv = ctypes.c_uint64(0)
        c_st = ctypes.c_uint64(0)
        c_w = ctypes.c_uint64(0)
        c_rqkvc = ctypes.c_uint64(0)
        c_slen = ctypes.c_int(0)
        c_rz = ctypes.c_uint64(0)
        c_rb = ctypes.c_uint64(0)
        c_ra = ctypes.c_uint64(0)
        c_alog = ctypes.c_uint64(0)
        c_dtb = ctypes.c_uint64(0)
        c_nw = ctypes.c_uint64(0)
        c_rec = ctypes.c_uint64(0)
        c_rcore = ctypes.c_uint64(0)
        c_abf = ctypes.c_int(0)
        c_dbf = ctypes.c_int(0)
        c_stream = ctypes.c_void_p(0)
        p_conv = (ctypes.c_void_p * 5)(
            ctypes.addressof(c_rqkv), ctypes.addressof(c_st), ctypes.addressof(c_w),
            ctypes.addressof(c_rqkvc), ctypes.addressof(c_slen),
        )
        p_rec = (ctypes.c_void_p * 11)(
            ctypes.addressof(c_rqkvc), ctypes.addressof(c_rz), ctypes.addressof(c_rb),
            ctypes.addressof(c_ra), ctypes.addressof(c_alog), ctypes.addressof(c_dtb),
            ctypes.addressof(c_nw), ctypes.addressof(c_rec), ctypes.addressof(c_rcore),
            ctypes.addressof(c_abf), ctypes.addressof(c_dbf),
        )
        buf = (
            c_rqkv, c_st, c_w, c_rqkvc, c_slen, c_rz, c_rb, c_ra,
            c_alog, c_dtb, c_nw, c_rec, c_rcore, c_abf, c_dbf, c_stream,
            p_conv, p_rec, gk.fns[b"fused_causal_conv1d_silu_batched"], gk.fns[b"fused_gated_delta_recurrent_batched"],
        )
        gk._q1_dn_argbuf = buf
    (
        c_rqkv, c_st, c_w, c_rqkvc, c_slen, c_rz, c_rb, c_ra,
        c_alog, c_dtb, c_nw, c_rec, c_rcore, c_abf, c_dbf, c_stream,
        p_conv, p_rec, fn_conv, fn_rec,
    ) = buf

    w2d = lat_mod.conv1d.weight.squeeze(1)
    if not w2d.is_contiguous():
        w2d = w2d.contiguous()
    c_stream.value = torch.cuda.current_stream(gk.device).cuda_stream
    c_st.value = conv_state.data_ptr()
    c_w.value = w2d.data_ptr()
    c_slen.value = int(conv_state.shape[-1])
    c_alog.value = lat_mod.A_log.data_ptr()
    c_dtb.value = lat_mod.dt_bias.data_ptr()
    c_nw.value = lat_mod.norm.weight.data_ptr()
    c_rec.value = recurrent_state.data_ptr()
    c_abf.value = 1 if lat_mod.A_log.dtype == torch.bfloat16 else 0
    c_dbf.value = 1 if lat_mod.dt_bias.dtype == torch.bfloat16 else 0

    qkv_base = qkv.data_ptr()
    qkvc_base = gk.ws_qkv_conv.data_ptr()
    z_base = z.data_ptr()
    b_base = b.data_ptr()
    a_base = a.data_ptr()
    core_base = gk.ws_core.data_ptr()
    launch = gk.nvcuda.cuLaunchKernel

    for r in range(S):
        c_rqkv.value = qkv_base + r * (8192 * 2)
        c_rqkvc.value = qkvc_base + r * (8192 * 2)
        c_rz.value = z_base + r * (4096 * 2)
        c_rb.value = b_base + r * (32 * 2)
        c_ra.value = a_base + r * (32 * 2)
        c_rcore.value = core_base + r * (4096 * 2)

        rc1 = launch(fn_conv, 32, 1, 1, 256, 1, 1, 0, c_stream, p_conv, None)
        if rc1 != 0:
            raise RuntimeError(f"q1_deltanet conv row {r} failed: {rc1}")

        rc2 = launch(fn_rec, 32, 1, 1, 128, 1, 1, 0, c_stream, p_rec, None)
        if rc2 != 0:
            raise RuntimeError(f"q1_deltanet delta row {r} failed: {rc2}")

        if snap_mgr is not None and r < S - 1:
            snap_mgr.save_row(lat_mod.layer_idx, r, conv_state, recurrent_state)

    return lat_mod.out_proj(gk.ws_core[:S].view(1, S, 4096))


def install_q1_qwen35_fast_decode_unifications(
    engine: Any,
    *,
    max_drafts: int = 0,
    full_residency: bool = False,
) -> HybridSpecSnapshotManager | None:
    """Attach fused Qwen3.5 RMSNorm + GatedDeltaNet CUDA kernels and zero-replay snapshot slots to Q1-Cubes."""
    cfg = getattr(engine, "config", None)
    dev = getattr(engine, "device", None)
    if (
        cfg is None
        or dev is None
        or torch.device(dev).type != "cuda"
        or not torch.cuda.is_available()
        or getattr(cfg, "model_type", None) != "qwen3_5_text"
        or int(getattr(cfg, "hidden_size", 0)) != 4096
        or int(getattr(cfg, "linear_num_key_heads", 0)) != 16
        or int(getattr(cfg, "linear_num_value_heads", 0)) != 32
        or int(getattr(cfg, "linear_key_head_dim", 0)) != 128
        or int(getattr(cfg, "linear_value_head_dim", 0)) != 128
        or int(getattr(cfg, "linear_conv_kernel_dim", 0)) != 4
    ):
        return None
    if getattr(engine, "_q1_qwen35_fast_installed", False):
        return getattr(engine, "_q1_snap_mgr", None)

    from .kernels import GrandUnifiedKernels

    gk = getattr(engine, "_q1_gk", None)
    if gk is None:
        gk = GrandUnifiedKernels(torch.device(dev), max_batch=8)
        engine._q1_gk = gk
    snap_mgr: HybridSpecSnapshotManager | None = None
    if full_residency and max_drafts > 0:
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            slots = min(2, max(1, int(max_drafts)))
            # 24 layers * (64 KiB + 2 MiB) * slots ~= 50 MiB * slots (2 slots saves 54 MiB VRAM for long-context KV!)
            need_b = slots * 54 * MiB
            if free_b >= need_b + 384 * MiB:
                snap_mgr = HybridSpecSnapshotManager(cfg, torch.device(dev), max_drafts=slots)
        except Exception:
            snap_mgr = None

    for mod in engine.model.modules():
        if type(mod).__name__ == "Qwen3_5RMSNorm":
            eps_val = float(mod.eps)

            def make_rn_fwd(e_v):
                def _rnf(self, x):
                    if x.is_cuda and x.dtype == torch.bfloat16 and self.weight.dtype == torch.bfloat16:
                        return gk.rmsnorm_zero_centered(x, self.weight, e_v)
                    out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + e_v)
                    return (out * (1.0 + self.weight.float())).type_as(x)

                return _rnf

            mod.forward = types.MethodType(make_rn_fwd(eps_val), mod)

    for layer in engine._decoder_layers():
        lat = getattr(layer, "linear_attn", None)
        if lat is None:
            continue
        orig_lat_fwd = lat.forward

        def make_q1_lat_fwd(orig_lf):
            def _q1_lfwd(self, hidden_states, cache=None, attention_mask=None, **kw):
                c_obj = cache if cache is not None else kw.get("cache_params")
                B, S, _ = hidden_states.shape
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and B == 1
                    and 1 <= S <= 4
                    and attention_mask is None
                    and c_obj is not None
                    and getattr(self.conv1d, "bias", None) is None
                    and not c_obj.is_recording_past(self.layer_idx)
                ):
                    cs = c_obj.get_conv_state(self.layer_idx, state_idx=0)
                    rs = c_obj.get_recurrent_state(self.layer_idx, state_idx=0)
                    if (
                        cs is not None
                        and rs is not None
                        and cs.is_contiguous()
                        and rs.is_contiguous()
                        and cs.shape == (1, 8192, 4)
                        and rs.shape == (1, 32, 128, 128)
                        and cs.dtype == torch.bfloat16
                        and rs.dtype == torch.float32
                    ):
                        return fused_deltanet_q1_multirow(gk, self, hidden_states, cs, rs, snap_mgr=snap_mgr)
                if cache is not None:
                    return orig_lf(hidden_states, cache=cache, attention_mask=attention_mask, **kw)
                return orig_lf(hidden_states, attention_mask=attention_mask, **kw)

            return _q1_lfwd

        lat.forward = types.MethodType(make_q1_lat_fwd(orig_lat_fwd), lat)

    engine._q1_snap_mgr = snap_mgr
    engine._q1_qwen35_fast_installed = True
    return snap_mgr


class QuintessentiaNativeMTPHead:
    """Loads `model-mtp.safetensors` as Q4 (130.5 MiB VRAM) and scores over `QuintessentiaDraftVocab`."""

    def __init__(self, engine: Any, gk: Any, draft_vocab: QuintessentiaDraftVocab):
        from safetensors import safe_open
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
        from src.quintessentia_integrated import set_module_tensor_to_device
        from src.quintessentia_nvrtc import can_use_fused_dense_q4, fused_dense_linear_q4
        from src.quantization_q4 import QuintessentiaQ4Linear, quantize_tensor_q4
        from .kernels import get_mr_kernels

        self._DynamicCache = DynamicCache
        self.engine = engine
        self.gk = gk
        self.draft_vocab = draft_vocab
        self.device = engine.device
        self.dtype = engine.dtype
        cfg = engine.config

        mtp_cfg = copy.deepcopy(cfg)
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["full_attention"]
        mtp_cfg._attn_implementation = getattr(cfg, "_attn_implementation", "sdpa")
        self.mtp_cfg = mtp_cfg

        mtp_raw = {}
        source = getattr(engine, "model_source", None)
        if source is not None:
            for k, (path, stored) in source.mtp_entries().items():
                with safe_open(path, framework="pt", device="cpu") as f:
                    mtp_raw[k] = f.get_tensor(stored)
        else:
            with safe_open(str(Path(engine.model_dir) / "model-mtp.safetensors"), framework="pt", device="cpu") as f:
                for k in f.keys():
                    mtp_raw[k] = f.get_tensor(k)

        layer = Qwen3_5DecoderLayer(mtp_cfg, layer_idx=0).to(dtype=self.dtype)
        for parent in (layer.self_attn, layer.mlp):
            for ch_name, ch in list(parent.named_children()):
                if isinstance(ch, torch.nn.Linear):
                    setattr(
                        parent,
                        ch_name,
                        QuintessentiaQ4Linear(
                            out_features=ch.out_features,
                            in_features=ch.in_features,
                            has_bias=(ch.bias is not None),
                            group_size=64,
                            compute_dtype=self.dtype,
                            scratch_provider=engine._get_q4_scratch,
                        ),
                    )
        self.fc_q4 = QuintessentiaQ4Linear(
            out_features=cfg.hidden_size,
            in_features=cfg.hidden_size * 2,
            has_bias=False,
            scratch_provider=engine._get_q4_scratch,
            group_size=64,
            compute_dtype=self.dtype,
        )
        p_fc, s_fc, z_fc = quantize_tensor_q4(
            mtp_raw.pop("mtp.fc.weight"),
            group_size=64,
            compute_dtype=self.dtype,
            quant_device=self.device,
            target_device=self.device,
        )
        self.fc_q4.bind_q4_tensors(p_fc, s_fc, z_fc)

        for mod_name, submod in layer.named_modules():
            if isinstance(submod, QuintessentiaQ4Linear):
                w_cpu = mtp_raw.pop(f"mtp.layers.0.{mod_name}.weight")
                pq, sq, zq = quantize_tensor_q4(
                    w_cpu,
                    group_size=64,
                    compute_dtype=self.dtype,
                    quant_device=self.device,
                    target_device=self.device,
                )
                submod.bind_q4_tensors(pq, sq, zq)

        for p_name, _ in list(layer.named_parameters()):
            w_cpu = mtp_raw.pop(f"mtp.layers.0.{p_name}")
            set_module_tensor_to_device(
                layer, p_name, self.device, value=w_cpu.to(device=self.device, dtype=self.dtype), clear_cache=False
            )

        self.layer = layer.eval()
        self.enorm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=self.device, dtype=self.dtype)
        self.hnorm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=self.device, dtype=self.dtype)
        self.head_norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=self.device, dtype=self.dtype)
        self.enorm.weight.data.copy_(mtp_raw.pop("mtp.pre_fc_norm_embedding.weight").to(device=self.device, dtype=self.dtype))
        self.hnorm.weight.data.copy_(mtp_raw.pop("mtp.pre_fc_norm_hidden.weight").to(device=self.device, dtype=self.dtype))
        self.head_norm.weight.data.copy_(mtp_raw.pop("mtp.norm.weight").to(device=self.device, dtype=self.dtype))
        assert len(mtp_raw) == 0, f"Unconsumed MTP tensors: {list(mtp_raw.keys())}"

        mrk = get_mr_kernels(self.device)
        for mod in [self.fc_q4, self.enorm, self.hnorm, self.head_norm, *self.layer.modules()]:
            if type(mod).__name__ == "Qwen3_5RMSNorm":
                eps_v = float(mod.eps)

                def make_rn(ev):
                    def _rf(s_mod, x):
                        if x.is_cuda and x.dtype == torch.bfloat16:
                            return gk.rmsnorm_zero_centered(x, s_mod.weight, ev)
                        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + ev)
                        return (out * (1.0 + s_mod.weight.float())).type_as(x)

                    return _rf

                mod.forward = types.MethodType(make_rn(eps_v), mod)
            elif isinstance(mod, QuintessentiaQ4Linear):
                orig_f = mod.forward

                def _qfwd(x, _m=mod, _of=orig_f):
                    if x.is_cuda and x.dtype == torch.bfloat16:
                        M = x.numel() // x.shape[-1]
                        if M == 1 and can_use_fused_dense_q4(x, _m.qweight, _m.scales, _m.zeros, _m.group_size):
                            return fused_dense_linear_q4(
                                x, _m.qweight, _m.scales, _m.zeros, bias=_m._buffers["bias"], group_size=_m.group_size
                            )
                        if 2 <= M <= 4:
                            return mrk.linear_q4(x, _m)
                    return _of(x)

                mod.forward = _qfwd

        orig_mtp_mlp = self.layer.mlp.forward

        def _mtp_mlp_fwd(s_mlp, x):
            if x.is_cuda and x.dtype == torch.bfloat16:
                M = x.numel() // x.shape[-1]
                if x.ndim == 3 and x.shape[1] == 1 and x.shape[0] == 1:
                    act = gk.fused_mlp_gate_up_swiglu(x, s_mlp.gate_proj, s_mlp.up_proj)
                    return s_mlp.down_proj(act)
                if 2 <= M <= 4:
                    act = mrk.gate_up_swiglu(x, s_mlp.gate_proj, s_mlp.up_proj)
                    return s_mlp.down_proj(act)
            return orig_mtp_mlp(x)

        self.layer.mlp.forward = types.MethodType(_mtp_mlp_fwd, self.layer.mlp)
        self._QuintessentiaQ4Linear = QuintessentiaQ4Linear
        self.kv_cache = DynamicCache(config=self.mtp_cfg)
        self.committed_len = 0
        self.mtp_step_times_ms: list[float] = []

    def reset_cache(self) -> None:
        self.kv_cache = self._DynamicCache(config=self.mtp_cfg)
        self.committed_len = 0
        self.mtp_step_times_ms.clear()

    def q4_vram_bytes(self) -> int:
        total = 0
        for m in [self.fc_q4, *self.layer.modules(), self.enorm, self.hnorm, self.head_norm]:
            if isinstance(m, self._QuintessentiaQ4Linear):
                total += m.qweight.nbytes + m.scales.nbytes + m.zeros.nbytes
        for p in [*self.layer.parameters(), *self.enorm.parameters(), *self.hnorm.parameters(), *self.head_norm.parameters()]:
            total += p.numel() * p.element_size()
        return total

    def _raw_lm_head(self):
        h = self.engine.model.lm_head
        return h.q4_head if hasattr(h, "q4_head") else h

    def _score_draft(self, normed_last_1x1xd: torch.Tensor) -> tuple[int, float]:
        x2d = normed_last_1x1xd.reshape(1, -1)
        cand = self.draft_vocab.gpu_list
        scores = self.gk.indexed_vocab_scores(x2d, cand, self._raw_lm_head())[0]
        top_vals, top_pos = torch.topk(scores, k=min(64, scores.numel()), dim=-1)
        probs_top = torch.softmax(top_vals, dim=-1)
        best_tok = cand[0, top_pos[0]]
        tok_f, conf = torch.stack([best_tok.to(torch.float32), probs_top[0]]).tolist()
        return int(tok_f), float(conf)

    def _forward_pairs(self, h_post_seq: torch.Tensor, next_token_ids: list[int], start_pos: int) -> torch.Tensor:
        L = len(next_token_ids)
        tok_t = torch.tensor([next_token_ids], dtype=torch.long)
        emb = self.engine._embed_step_tokens(tok_t)
        en = self.enorm(emb)
        hn = self.hnorm(h_post_seq)
        x = self.fc_q4(torch.cat([en, hn], dim=-1))

        pos_1d = torch.arange(start_pos, start_pos + L, device=self.device, dtype=torch.long)
        pos_3d = pos_1d.view(1, 1, L).expand(3, 1, L)
        pos_emb = self.engine.model.model.rotary_emb(x, pos_3d)

        attn_mask = None
        if L > 1:
            total_kv = start_pos + L
            mask = torch.zeros((L, total_kv), device=self.device, dtype=self.dtype)
            causal_part = torch.triu(torch.full((L, L), float("-inf"), device=self.device, dtype=self.dtype), diagonal=1)
            mask[:, start_pos:] = causal_part
            attn_mask = mask.view(1, 1, L, total_kv)

        out = self.layer(
            x,
            attention_mask=attn_mask,
            position_ids=pos_1d.unsqueeze(0),
            past_key_values=self.kv_cache,
            use_cache=True,
            position_embeddings=pos_emb,
        )
        if isinstance(out, tuple):
            out = out[0]
        return self.head_norm(out)

    def commit_and_draft_first(self, h_post_seq: torch.Tensor, next_token_ids: list[int]) -> tuple[int, float, torch.Tensor]:
        t0 = time.perf_counter()
        cur_kv = self.kv_cache.get_seq_length()
        if cur_kv > self.committed_len:
            self.kv_cache.layers[0].crop(-(cur_kv - self.committed_len))

        L = len(next_token_ids)
        normed = self._forward_pairs(h_post_seq, next_token_ids, start_pos=self.committed_len)
        self.committed_len += L
        last_normed = normed[:, -1:, :]
        d1, p1 = self._score_draft(last_normed)
        if L <= 4:
            self.mtp_step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return d1, p1, last_normed

    def draft_more(self, prev_mtp_normed: torch.Tensor, prev_draft_tok: int) -> tuple[int, float, torch.Tensor]:
        t0 = time.perf_counter()
        cur_kv = self.kv_cache.get_seq_length()
        normed = self._forward_pairs(prev_mtp_normed, [prev_draft_tok], start_pos=cur_kv)
        last_normed = normed[:, -1:, :]
        d2, p2 = self._score_draft(last_normed)
        self.mtp_step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return d2, p2, last_normed


def install_quintessentia_anchor_ring_schedule(engine: Any, resident_set: set[int]) -> dict[str, Any]:
    """Installs `.coli_analysis.json` / `PriorityRanker` non-contiguous Anchor Residency + 3-slot queue."""
    from src.quintessentia_integrated import set_module_tensor_to_device

    for h in engine._hook_handles:
        h.remove()
    engine._hook_handles.clear()

    for r_idx in sorted(resident_set):
        engine._load_resident_layer(r_idx)

    num_layers = engine.config.num_hidden_layers
    stream_layers = [i for i in range(num_layers) if i not in resident_set]
    next_stream_layer: dict[int, int | None] = {
        l_id: (stream_layers[pos + 1] if pos + 1 < len(stream_layers) else None)
        for pos, l_id in enumerate(stream_layers)
    }
    slot_queues: list[list[int]] = [[] for _ in range(engine.num_slots)]
    next_in_slot_queue: dict[int, int | None] = {}
    for s_idx in stream_layers:
        slot_queues[s_idx % engine.num_slots].append(s_idx)
    for q in slot_queues:
        for pos, l_id in enumerate(q):
            next_in_slot_queue[l_id] = q[pos + 1] if (pos + 1 < len(q)) else None

    tail_prefetched_slot = [False] * engine.num_slots
    dynamic_tail_prefetched = [False]
    layer_q4_bindings = []
    layer_param_names = []
    for layer_mod in engine.model.model.layers:
        qb, rp = engine._collect_layer_bindings(layer_mod)
        layer_q4_bindings.append(qb)
        layer_param_names.append(rp)

    engine.active_slot_per_layer = [None] * num_layers

    for idx, layer_module in enumerate(engine.model.model.layers):
        layer_module._air_layer_idx = idx

        def _pre_hook(module, _args):
            cancel_fn = getattr(engine, "_step_cancel_check", None)
            if cancel_fn is not None:
                cancel_fn()
            i = module._air_layer_idx
            warm = getattr(engine, "probability_warmup", None)
            dynamic = bool(warm is not None and warm.dynamic_regions)
            if dynamic:
                warm.before_layer(i)
            if i in resident_set:
                return
            slot = engine.pipeline.acquire_slot_for_compute(i)
            engine.active_slot_per_layer[i] = slot
            slot_map = getattr(slot, "active_tensors", None) or slot.tensors
            for submod, q_k, s_k, z_k in layer_q4_bindings[i]:
                submod.bind_q4_tensors(slot_map[q_k], slot_map[s_k], slot_map[z_k])
            for k in layer_param_names[i]:
                if k in slot_map:
                    set_module_tensor_to_device(module, k, engine.device, value=slot_map[k], clear_cache=False)
            if dynamic:
                nxt_s = next_stream_layer.get(i)
                if nxt_s is not None:
                    nxt_sid = nxt_s % engine.num_slots
                    nxt_slot = engine.pipeline.slots[nxt_sid]
                    if nxt_slot.current_layer_idx != nxt_s or not nxt_slot.loaded_keys:
                        pinned_t = engine.weight_manager.load_layer_to_pinned_slot(nxt_s, target_slot_idx=nxt_sid)
                        ready_slot = engine.pipeline.get_slot_for_loading(nxt_s)
                        engine.pipeline.load_tensors_async(ready_slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)

        def _post_hook(module, _args, output):
            i = module._air_layer_idx
            if i in resident_set:
                return output
            slot = engine.active_slot_per_layer[i]
            engine.pipeline.release_slot_after_compute(slot)
            engine.active_slot_per_layer[i] = None

            warm = getattr(engine, "probability_warmup", None)
            if warm is not None and warm.dynamic_regions:
                if next_stream_layer.get(i) is None and engine.tail_to_head_prefetch and engine._prefetch_next_step and stream_layers:
                    first_l = stream_layers[0]
                    first_sid = first_l % engine.num_slots
                    first_slot = engine.pipeline.slots[first_sid]
                    if first_slot.state.value == "FREE" and not dynamic_tail_prefetched[0]:
                        pinned_t = engine.weight_manager.load_layer_to_pinned_slot(first_l, target_slot_idx=first_sid)
                        next_slot = engine.pipeline.get_slot_for_loading(first_l)
                        engine.pipeline.load_tensors_async(next_slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)
                        dynamic_tail_prefetched[0] = True
                return output

            sid = slot.slot_id
            nxt_l = next_in_slot_queue[i]
            if nxt_l is not None:
                pinned_t = engine.weight_manager.load_layer_to_pinned_slot(nxt_l, target_slot_idx=sid)
                next_slot = engine.pipeline.get_slot_for_loading(nxt_l)
                engine.pipeline.load_tensors_async(next_slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)
            elif engine.tail_to_head_prefetch and engine._prefetch_next_step and slot_queues[sid]:
                first_l = slot_queues[sid][0]
                pinned_t = engine.weight_manager.load_layer_to_pinned_slot(first_l, target_slot_idx=sid)
                next_slot = engine.pipeline.get_slot_for_loading(first_l)
                engine.pipeline.load_tensors_async(next_slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)
                tail_prefetched_slot[sid] = True
            return output

        engine._hook_handles.append(layer_module.register_forward_pre_hook(_pre_hook))
        engine._hook_handles.append(layer_module.register_forward_hook(_post_hook))

    def _anchor_ring_forward(
        step_tokens: torch.Tensor, past_key_values: Any = None, prefetch_next: bool = True, **model_kwargs
    ):
        engine._prefetch_next_step = prefetch_next
        warm = getattr(engine, "probability_warmup", None)
        is_prefill = past_key_values is None or step_tokens.shape[-1] > 1
        if warm is not None:
            warm.begin_step(step_tokens, past_key_values, prefill=is_prefill, prefill_end=True)
        inputs_embeds = engine._embed_step_tokens(step_tokens)
        if warm is not None and warm.dynamic_regions:
            if stream_layers:
                if dynamic_tail_prefetched[0]:
                    dynamic_tail_prefetched[0] = False
                else:
                    first_l = stream_layers[0]
                    first_sid = first_l % engine.num_slots
                    pinned_t = engine.weight_manager.load_layer_to_pinned_slot(first_l, target_slot_idx=first_sid)
                    slot = engine.pipeline.get_slot_for_loading(first_l)
                    engine.pipeline.load_tensors_async(slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)
        else:
            for sid, q in enumerate(slot_queues):
                if not q:
                    continue
                if tail_prefetched_slot[sid]:
                    tail_prefetched_slot[sid] = False
                    continue
                first_l = q[0]
                pinned_t = engine.weight_manager.load_layer_to_pinned_slot(first_l, target_slot_idx=sid)
                slot = engine.pipeline.get_slot_for_loading(first_l)
                engine.pipeline.load_tensors_async(slot, pinned_t, pinned_pool=engine.weight_manager.pinned_pool)
        B, S = step_tokens.shape
        mask_arg = (
            _DECODE_NO_MASK
            if (B == 1 and 1 <= S <= 4 and past_key_values is not None and _cache_seq_len(past_key_values) > 0)
            else None
        )
        tracker = getattr(engine, "survivor_tracker", None)
        is_aux_ring = bool(getattr(engine, "_auxiliary_depth", 0) or (warm is not None and getattr(warm, "_auxiliary_depth", 0)))
        if tracker is not None:
            tracker.begin_prefill_chunk(is_last_chunk=bool(is_prefill), auxiliary=is_aux_ring)
        try:
            outputs = engine.model(
                inputs_embeds=inputs_embeds,
                input_ids=None,
                attention_mask=mask_arg,
                past_key_values=past_key_values,
                use_cache=True,
                **model_kwargs,
            )
        finally:
            if tracker is not None:
                tracker.end_prefill_chunk()
                if is_prefill and not is_aux_ring:
                    tracker.sync_draft_vocab()
        if warm is not None:
            warm.end_step(outputs.logits, outputs.past_key_values)
        return outputs.logits, outputs.past_key_values

    def _reset_anchor_ring() -> None:
        for idx_s in range(len(tail_prefetched_slot)):
            tail_prefetched_slot[idx_s] = False
        dynamic_tail_prefetched[0] = False

    engine._anchor_ring_prepare = True
    engine._anchor_ring_forward = _anchor_ring_forward
    engine._anchor_ring_reset = _reset_anchor_ring
    return {"resident_layers": sorted(resident_set), "streamed_layers": stream_layers, "slot_queues": slot_queues}


def _detach_park_cpu(tensor: torch.Tensor, allow_pin: bool) -> torch.Tensor:
    if active_pool() is not None:
        return pooled_cpu(tensor, tag='session_park', reuse=True)
    cpu_t = tensor.detach().to("cpu", non_blocking=False)
    if allow_pin:
        try:
            return cpu_t.pin_memory()
        except RuntimeError:
            return cpu_t
    return cpu_t


def _optional_session_parking(fn):
    @functools.wraps(fn)
    def park(self, *args, **kwargs):
        self.last_park_error = None
        try:
            return fn(self, *args, **kwargs)
        except PoolExhausted as exc:
            # The response is complete. A full optional prefix cache must not
            # turn that successful response into an HTTP error or retain a
            # partially copied recurrent state for the next turn.
            self.reset()
            self.tainted = True
            self.last_park_error = str(exc)
            return 0.0
    return park


class QuintessentiaKVPrefixSession:
    """Multi-turn KV + GatedDeltaNet + MTP session ledger with Host-RAM & Temp Disk L3 parking (`0 MiB` idle VRAM)."""

    def __init__(self, *, disk_l3_store: Any = None):
        self.relation_mode = "original"
        self.develop_prefix = None
        self.develop_user_span = None
        self.develop_start = 0
        self.develop_replay_from = 0
        self.fed: list[int] = []
        self.unfed_tail: list[int] = []
        self.chatml_think_format: bool = False
        self.tainted: bool = False
        self.parked_backbone: dict[int, dict[str, Any]] | None = None
        self.parked_mtp: dict[str, torch.Tensor] | None = None
        self.parked_mtp_committed_len: int = 0
        self.config = None
        self.park_ms: float = 0.0
        self.parked_bytes: int = 0
        self.parked_disk_bytes: int = 0
        self._pending_bridge_h: torch.Tensor | None = None
        self.disk_l3_store: Any = disk_l3_store

    def _close_parked_disk_files(self) -> None:
        if self.parked_backbone:
            for entry in self.parked_backbone.values():
                lf = entry.pop("disk_l3", None)
                if lf is not None:
                    try:
                        lf.close()
                    except Exception:
                        pass

    def reset(self) -> None:
        self._close_parked_disk_files()
        self.develop_prefix = None
        self.develop_user_span = None
        self.develop_start = 0
        self.develop_replay_from = 0
        self.fed = []
        self.unfed_tail = []
        self.chatml_think_format = False
        self.tainted = False
        self.parked_backbone = None
        self.parked_mtp = None
        self.parked_mtp_committed_len = 0
        self.parked_bytes = 0
        self.parked_disk_bytes = 0
        self._pending_bridge_h = None

    @_optional_session_parking
    def record_turn_end(
        self,
        config: Any,
        all_ids_full: list[int],
        past_key_values: Any,
        last_fed_h_post: torch.Tensor | None,
        engine: Any,
        mtp_head: QuintessentiaNativeMTPHead | None,
        captured: dict[str, torch.Tensor],
        chatml_think_format: bool = False,
        consumed_tokens: int | None = None,
    ) -> float:
        self.config = config
        # Cache-only callers need no engine. Their GPU-to-CPU copies below are
        # blocking, so only an actual CUDA executor needs allocator/sync work.
        execution_device = torch.device(getattr(engine, "device", "cpu"))
        using_cuda = execution_device.type == "cuda"
        self.chatml_think_format = bool(chatml_think_format)
        all_ids = list(all_ids_full)
        need_bridge = (mtp_head is not None) or (last_fed_h_post is not None) or ("post_norm" in captured)
        if not hasattr(past_key_values, "layers"):
            del past_key_values
            self.reset()
            self.tainted = True
            gc.collect()
            if using_cuda:
                torch.cuda.empty_cache()
            return 0.0
        # Pure recurrent caches have no KV sequence axis. Generation owns the
        # number of committed inputs; a state tensor's shape cannot supply it.
        past_len = _cache_seq_len(past_key_values) if consumed_tokens is None else int(consumed_tokens)
        if not 0 <= past_len <= len(all_ids):
            raise ValueError("consumed_tokens must index the committed input prefix")
        if past_len <= 0 and not need_bridge:
            del past_key_values
            self.reset()
            self.tainted = True
            gc.collect()
            if using_cuda:
                torch.cuda.empty_cache()
            return 0.0
        if need_bridge:
            if past_len < len(all_ids):
                unfed = all_ids[past_len:]
                with torch.no_grad():
                    st = torch.tensor([unfed], dtype=torch.long)
                    _, past_key_values = forward_step_all_logits(
                        engine, st, past_key_values=past_key_values, prefetch_next=False
                    )
                    last_h = captured["post_norm"][:, -1:, :].clone()
            else:
                last_h = last_fed_h_post
            self.fed = all_ids
            self.unfed_tail = []
        else:
            last_h = None
            self.fed = all_ids[:past_len]
            self.unfed_tail = all_ids[past_len:]

        ram_budget = _streaming_ram_budget_bytes()
        from .kv_offload import empty_host_pinned_cache, release_kv_cache_gpu_buffers
        from .runtime_config import _available_host_ram_bytes
        est_kv_bytes = sum(
            (int(lc.keys.nbytes + lc.values.nbytes) if getattr(lc, "keys", None) is not None else 0)
            for lc in getattr(past_key_values, "layers", ())
        )
        avail_ram_b = _available_host_ram_bytes()
        allow_pin = bool(
            using_cuda
            and (ram_budget is None or ram_budget >= 512 * MiB)
            and est_kv_bytes <= 1024 * MiB
            and (avail_ram_b <= 0 or (avail_ram_b - est_kv_bytes) >= int(1.5 * GiB))
        )
        self._pending_bridge_h = _detach_park_cpu(last_h, allow_pin) if last_h is not None else None

        t0 = time.perf_counter()
        release_kv_cache_gpu_buffers(past_key_values)
        if using_cuda:
            torch.cuda.synchronize(execution_device)
        self._close_parked_disk_files()
        self.parked_backbone = {}
        total_bytes = 0
        total_disk_bytes = 0
        disk_store = self.disk_l3_store

        def _park_kv_to_disk(k_t: torch.Tensor, v_t: torch.Tensor, *, is_bshd: bool) -> tuple[Any, int] | None:
            if disk_store is None or not disk_store.enabled:
                return None
            k_b = k_t if is_bshd else k_t.transpose(1, 2).contiguous()
            v_b = v_t if is_bshd else v_t.transpose(1, 2).contiguous()
            b, s, h, d = k_b.shape
            dv = int(v_b.shape[3])
            lf = disk_store.create_layer_file(b=b, h=h, d=d, dv=dv, dtype=k_b.dtype, tag="park")
            lf.write_tokens(0, k_b, v_b)
            return lf, int(s)

        for l_idx, l_cache in enumerate(past_key_values.layers):
            entry: dict[str, Any] = {}
            disk_handle = l_cache.export_disk_handle() if hasattr(l_cache, "export_disk_handle") else None
            if disk_handle is not None:
                lf, seq_n = disk_handle
                entry["disk_l3"] = lf
                entry["disk_seq_len"] = seq_n
                total_disk_bytes += lf.disk_bytes
                l_cache.reset()
            else:
                bshd_pair = l_cache.export_bshd_slices() if hasattr(l_cache, "export_bshd_slices") else None
                if bshd_pair is not None:
                    backing = l_cache.export_bshd_backing() if hasattr(l_cache, "export_bshd_backing") else None
                    try:
                        entry["keys"] = _detach_park_cpu(bshd_pair[0], allow_pin)
                        entry["values"] = _detach_park_cpu(bshd_pair[1], allow_pin)
                        entry["layout"] = "bshd"
                        if (
                            backing is not None
                            and entry["keys"].data_ptr() == backing[0].data_ptr()
                            and entry["values"].data_ptr() == backing[1].data_ptr()
                        ):
                            # Preserve full preallocated backing handle (0 extra bytes: same pooled storage)
                            # so unpark_to_gpu can adopt it zero-copy without 2x RAM pool duplication!
                            entry["_backing_k"] = backing[0]
                            entry["_backing_v"] = backing[1]
                        total_bytes += entry["keys"].nbytes + entry["values"].nbytes
                    except (PoolExhausted, MemoryError):
                        entry.pop("keys", None)
                        entry.pop("values", None)
                        spilled = _park_kv_to_disk(bshd_pair[0], bshd_pair[1], is_bshd=True)
                        if spilled is None:
                            raise
                        entry["disk_l3"], entry["disk_seq_len"] = spilled
                        total_disk_bytes += spilled[0].disk_bytes
                    l_cache.reset()
                elif getattr(l_cache, "keys", None) is not None and l_cache.keys.numel() > 0:
                    try:
                        entry["keys"] = _detach_park_cpu(l_cache.keys, allow_pin)
                        entry["values"] = _detach_park_cpu(l_cache.values, allow_pin)
                        total_bytes += entry["keys"].nbytes + entry["values"].nbytes
                    except (PoolExhausted, MemoryError):
                        entry.pop("keys", None)
                        entry.pop("values", None)
                        spilled = _park_kv_to_disk(l_cache.keys, l_cache.values, is_bshd=False)
                        if spilled is None:
                            raise
                        entry["disk_l3"], entry["disk_seq_len"] = spilled
                        total_disk_bytes += spilled[0].disk_bytes
                    if getattr(l_cache, "is_quintessentia_pinned_layer", False) or getattr(
                        l_cache, "is_quintessentia_prealloc_layer", False
                    ):
                        l_cache.reset()
            # Sliding KV tensors only retain a window, not the absolute position.
            if hasattr(l_cache, "cumulative_length"):
                entry["cumulative_length"] = int(l_cache.cumulative_length)
            if hasattr(l_cache, "conv_states"):
                states = {}
                for state_idx in l_cache.has_previous_state:
                    state = {"has_previous_state": bool(l_cache.has_previous_state[state_idx])}
                    for name, flags in (("conv_states", "is_conv_states_initialized"),
                                        ("recurrent_states", "is_recurrent_states_initialized")):
                        tensor = getattr(l_cache, name).get(state_idx)
                        if getattr(l_cache, flags).get(state_idx, False) and tensor is not None:
                            state[name] = _detach_park_cpu(tensor, allow_pin)
                            total_bytes += tensor.nbytes
                    if "conv_states" in state:
                        state["conv_kernel_size"] = l_cache.conv_kernel_size[state_idx]
                    states[state_idx] = state
                entry["linear_states"] = states
            self.parked_backbone[l_idx] = entry

        if mtp_head is not None and mtp_head.kv_cache.get_seq_length() > 0:
            mtp_l0 = mtp_head.kv_cache.layers[0]
            self.parked_mtp = {
                "keys": _detach_park_cpu(mtp_l0.keys, allow_pin),
                "values": _detach_park_cpu(mtp_l0.values, allow_pin),
            }
            total_bytes += self.parked_mtp["keys"].nbytes + self.parked_mtp["values"].nbytes
            self.parked_mtp_committed_len = mtp_head.committed_len
            mtp_head.reset_cache()
        else:
            self.parked_mtp = None
            self.parked_mtp_committed_len = 0

        del past_key_values
        gc.collect()
        if using_cuda:
            torch.cuda.empty_cache()
            from .kv_offload import empty_host_pinned_cache
            empty_host_pinned_cache()
            torch.cuda.synchronize(execution_device)
        self.park_ms = (time.perf_counter() - t0) * 1000.0
        self.parked_bytes = total_bytes
        self.parked_disk_bytes = total_disk_bytes
        return self.park_ms

    def can_truncate_parked_prefix(self) -> bool:
        """True iff parked KV layers are pure full-attention tensors that can be truncated to an earlier prefix.

        Recurrent layers (`linear_states`, e.g. GatedDeltaNet/Mamba), sliding-window caches
        (`cumulative_length`), and bridged MTP caches cannot be rewound cleanly without full replay.
        """
        if self.tainted or self.parked_backbone is None or self.parked_mtp is not None:
            return False
        if not self.parked_backbone:
            return False
        for entry in self.parked_backbone.values():
            if entry.get("linear_states") or ("cumulative_length" in entry):
                return False
        return True

    def truncate_parked_prefix(self, new_len: int) -> bool:
        """Trim parked pure-attention KV tensors in-place to `new_len` tokens."""
        n = int(new_len)
        if not self.can_truncate_parked_prefix() or n <= 0 or n > len(self.fed):
            return False
        if n == len(self.fed):
            self.unfed_tail = []
            return True
        total_bytes = 0
        total_disk_bytes = 0
        assert self.parked_backbone is not None
        for entry in self.parked_backbone.values():
            if "disk_l3" in entry:
                lf = entry["disk_l3"]
                cur_n = int(entry.get("disk_seq_len", lf.seq_len))
                if cur_n < n:
                    return False
                lf.truncate(n)
                entry["disk_seq_len"] = n
                total_disk_bytes += lf.disk_bytes
            elif "keys" in entry and "values" in entry:
                is_bshd = entry.get("layout") == "bshd"
                k_t = entry["keys"]
                v_t = entry["values"]
                seq_dim = 1 if is_bshd else 2
                if k_t.shape[seq_dim] < n or v_t.shape[seq_dim] < n:
                    return False
                if is_bshd:
                    entry["keys"] = k_t[:, :n, :, :].contiguous()
                    entry["values"] = v_t[:, :n, :, :].contiguous()
                else:
                    entry["keys"] = k_t[:, :, :n, :].contiguous()
                    entry["values"] = v_t[:, :, :n, :].contiguous()
                entry.pop("_backing_k", None)
                entry.pop("_backing_v", None)
                total_bytes += entry["keys"].nbytes + entry["values"].nbytes
        self.fed = list(self.fed[:n])
        if self.develop_prefix is not None:
            self.develop_prefix = self.develop_prefix[:n].clone()
        self.unfed_tail = []
        self.parked_bytes = total_bytes
        self.parked_disk_bytes = total_disk_bytes
        return True

    def kv_prefix_reuse(self, new_prompt_ids: list[int], *, allow_truncate: bool = True) -> int:
        L = len(self.fed)
        if self.relation_mode == "develop" and (self.develop_prefix is None or len(self.develop_prefix) != L):
            return 0
        if self.tainted or L <= 0 or self.parked_backbone is None:
            return 0
        if L < len(new_prompt_ids) and new_prompt_ids[:L] == self.fed:
            return L
        if allow_truncate and self.can_truncate_parked_prefix():
            # Find exact longest common token prefix, keeping >= 1 new token for prefill
            limit = min(L, len(new_prompt_ids) - 1)
            common = 0
            while common < limit and new_prompt_ids[common] == self.fed[common]:
                common += 1
            if common > 0 and self.truncate_parked_prefix(common):
                return common
        return 0

    def unpark_to_gpu(
        self,
        device: torch.device,
        mtp_head: QuintessentiaNativeMTPHead | None,
        first_new_token: int,
        *,
        offload_kv: bool = False,
        offload_layer_count: int | None = None,
        disable_prefetch: bool = False,
        initial_capacity: int = 0,
        chunk_pad: int = 512,
    ) -> tuple[Any, float]:
        from transformers.cache_utils import DynamicCache

        t0 = time.perf_counter()
        tcfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        if offload_kv and device.type == "cuda":
            from .kv_offload import make_offloaded_kv_cache
            past = make_offloaded_kv_cache(
                tcfg,
                initial_capacity=max(len(self.fed) + chunk_pad, int(initial_capacity)),
                chunk_pad=chunk_pad,
                device=device,
                disable_prefetch=disable_prefetch,
                offload_layer_count=offload_layer_count,
                disk_l3_store=self.disk_l3_store,
            )
        else:
            past = DynamicCache(config=tcfg)
        parked_map = self.parked_backbone or {}
        self.parked_backbone = None
        self.parked_bytes = 0
        self.parked_disk_bytes = 0
        try:
            # Pass 1: unpark GPU-resident & recurrent layers FIRST so their parked Host RAM buffers
            # are freed and coalesced in the fixed RAM pool BEFORE Pass 2 allocates/grows CPU offload layers!
            pass1_ids: list[int] = []
            pass2_ids: list[int] = []
            for l_idx in list(parked_map.keys()):
                l_cache = past.layers[l_idx] if l_idx < len(past.layers) else None
                if l_cache is not None and getattr(l_cache, "is_quintessentia_pinned_layer", False):
                    pass2_ids.append(l_idx)
                else:
                    pass1_ids.append(l_idx)

            def _restore_layer(l_idx: int, entry: dict[str, Any]) -> None:
                if l_idx < len(past.layers):
                    l_cache = past.layers[l_idx]
                    if "disk_l3" in entry:
                        lf = entry.pop("disk_l3")
                        seq_n = int(entry.pop("disk_seq_len", lf.seq_len))
                        if hasattr(l_cache, "adopt_disk_handle") and l_cache.adopt_disk_handle(lf, seq_n, device):
                            pass
                        elif hasattr(l_cache, "seed_from_cpu_tensors"):
                            k_cpu, v_cpu = lf.read_dequantized_cpu(seq_n)
                            lf.close()
                            l_cache.seed_from_cpu_tensors(k_cpu, v_cpu, device, is_bshd=True)
                        else:
                            k_cpu, v_cpu = lf.read_dequantized_cpu(seq_n)
                            lf.close()
                            k_gpu = k_cpu.transpose(1, 2).contiguous().to(device, non_blocking=True)
                            v_gpu = v_cpu.transpose(1, 2).contiguous().to(device, non_blocking=True)
                            l_cache.update(k_gpu, v_gpu)
                    elif "keys" in entry:
                        is_bshd = entry.get("layout") == "bshd"
                        bk = entry.pop("_backing_k", None)
                        bv = entry.pop("_backing_v", None)
                        adopted = False
                        if (
                            is_bshd
                            and bk is not None
                            and bv is not None
                            and hasattr(l_cache, "adopt_cpu_buffers")
                        ):
                            seq_len = int(entry["keys"].shape[1])
                            entry.pop("keys", None)
                            entry.pop("values", None)
                            adopted = l_cache.adopt_cpu_buffers(bk, bv, seq_len, device)
                            if not adopted:
                                l_cache.seed_from_cpu_tensors(
                                    bk[:, :seq_len, :, :], bv[:, :seq_len, :, :], device, is_bshd=True
                                )
                            del bk, bv
                        if not adopted and "keys" in entry:
                            if hasattr(l_cache, "seed_from_cpu_tensors"):
                                l_cache.seed_from_cpu_tensors(entry["keys"], entry["values"], device, is_bshd=is_bshd)
                            else:
                                k_src = entry["keys"].transpose(1, 2).contiguous() if is_bshd else entry["keys"]
                                v_src = entry["values"].transpose(1, 2).contiguous() if is_bshd else entry["values"]
                                k_gpu = k_src.to(device, non_blocking=True)
                                v_gpu = v_src.to(device, non_blocking=True)
                                l_cache.update(k_gpu, v_gpu)
                            entry.pop("keys", None)
                            entry.pop("values", None)
                    if "cumulative_length" in entry:
                        l_cache.cumulative_length = entry["cumulative_length"]
                    for state_idx, state in entry.get("linear_states", {}).items():
                        c_gpu = state.get("conv_states")
                        r_gpu = state.get("recurrent_states")
                        c_gpu = c_gpu.to(device, non_blocking=True) if c_gpu is not None else None
                        r_gpu = r_gpu.to(device, non_blocking=True) if r_gpu is not None else None
                        l_cache.lazy_initialization(conv_states=c_gpu, recurrent_states=r_gpu,
                                                    state_idx=state_idx,
                                                    conv_kernel_size=state.get("conv_kernel_size"))
                        if c_gpu is not None:
                            dst_c = (
                                l_cache.conv_states.get(state_idx)
                                if isinstance(l_cache.conv_states, dict)
                                else l_cache.conv_states[state_idx]
                            )
                            if dst_c is None:
                                l_cache.conv_states[state_idx] = c_gpu.clone()
                            else:
                                dst_c.copy_(c_gpu)
                            if hasattr(l_cache, "is_conv_states_initialized"):
                                l_cache.is_conv_states_initialized[state_idx] = True
                            if hasattr(l_cache, "conv_kernel_size"):
                                cks = state.get("conv_kernel_size")
                                if cks is None and c_gpu.ndim >= 1:
                                    cks = int(c_gpu.shape[-1])
                                if cks is not None:
                                    l_cache.conv_kernel_size[state_idx] = int(cks)
                        if r_gpu is not None:
                            dst_r = (
                                l_cache.recurrent_states.get(state_idx)
                                if isinstance(l_cache.recurrent_states, dict)
                                else l_cache.recurrent_states[state_idx]
                            )
                            if dst_r is None:
                                l_cache.recurrent_states[state_idx] = r_gpu.clone()
                            else:
                                dst_r.copy_(r_gpu)
                            if hasattr(l_cache, "is_recurrent_states_initialized"):
                                l_cache.is_recurrent_states_initialized[state_idx] = True
                        l_cache.has_previous_state[state_idx] = state["has_previous_state"]
                elif "keys" in entry:
                    entry.pop("_backing_k", None)
                    entry.pop("_backing_v", None)
                    is_bshd = entry.get("layout") == "bshd"
                    k_src = entry["keys"].transpose(1, 2).contiguous() if is_bshd else entry["keys"]
                    v_src = entry["values"].transpose(1, 2).contiguous() if is_bshd else entry["values"]
                    k_gpu = k_src.to(device, non_blocking=True)
                    v_gpu = v_src.to(device, non_blocking=True)
                    past.update(k_gpu, v_gpu, l_idx)
                    entry.pop("keys", None)
                    entry.pop("values", None)

            for l_idx in pass1_ids:
                entry = parked_map.pop(l_idx)
                _restore_layer(l_idx, entry)
                del entry
            if pass2_ids:
                pool = active_pool()
                if pool is not None:
                    gc.collect()
                    pool.reclaim()
                for l_idx in pass2_ids:
                    entry = parked_map.pop(l_idx)
                    _restore_layer(l_idx, entry)
                    del entry
                    if pool is not None:
                        pool.reclaim()
        except BaseException:
            for entry in parked_map.values():
                lf = entry.pop("disk_l3", None)
                if lf is not None:
                    try:
                        lf.close()
                    except Exception:
                        pass
            parked_map.clear()
            del past
            self.reset()
            gc.collect()
            pool = active_pool()
            if pool is not None:
                try:
                    pool.reclaim()
                except Exception:
                    pass
            raise

        if mtp_head is not None and self.parked_mtp is not None and self._pending_bridge_h is not None:
            mtp_head.reset_cache()
            mk = self.parked_mtp["keys"].to(device, non_blocking=True)
            mv = self.parked_mtp["values"].to(device, non_blocking=True)
            mtp_head.kv_cache.layers[0].update(mk, mv)
            mtp_head.committed_len = self.parked_mtp_committed_len
            with torch.no_grad():
                h_bridge = self._pending_bridge_h.to(device, non_blocking=True)
                mtp_head._forward_pairs(h_bridge, [first_new_token], start_pos=mtp_head.committed_len)
                mtp_head.committed_len += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            from .kv_offload import empty_host_pinned_cache
            empty_host_pinned_cache()
        # H2D and the MTP bridge have finished using parked sources. Holding
        # the previous MTP allocation into the next parking pass fragments the
        # fixed arena and can require two copies of the same long-context KV.
        self.parked_mtp = None
        self.parked_mtp_committed_len = 0
        self._pending_bridge_h = None
        return past, (time.perf_counter() - t0) * 1000.0


class _IncrementalThinkSplitter:
    """UTF-8 & tag-boundary-safe splitter emitting `("thinking"|"answer", text_delta)`."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self, start_in_thinking: bool):
        self.phase = "thinking" if start_in_thinking else "answer"
        self.buf = ""
        self._strip_leading_newlines = False
        # Templates such as SmolLM3's leave `<think>` to the model: the prompt ends at
        # `assistant\n` and the reasoning block opens in the generated text itself.
        self._may_open = not start_in_thinking
        self._strip_think_newlines = False
        self._answer_boundary = True

    def push(self, new_text: str, final: bool = False) -> list[tuple[str, str]]:
        if not new_text and not final:
            return []
        self.buf += new_text
        out: list[tuple[str, str]] = []

        if self._may_open:
            head = self.buf.lstrip()
            if head.startswith(self.OPEN_TAG):
                self.buf = head[len(self.OPEN_TAG) :]
                self.phase = "thinking"
                self._may_open = False
                self._strip_think_newlines = True
            elif self.OPEN_TAG.startswith(head) and not final:
                return out  # still may become `<think>`
            else:
                self._may_open = False

        if self.phase == "thinking" and self._strip_think_newlines:
            self.buf = self.buf.lstrip("\r\n")
            if not self.buf and not final:
                return out
            self._strip_think_newlines = False

        if self.phase == "thinking":
            idx = self.buf.find(self.CLOSE_TAG)
            if idx != -1:
                before = self.buf[:idx]
                if before:
                    out.append(("thinking", before))
                self.buf = self.buf[idx + len(self.CLOSE_TAG) :]
                self.phase = "answer"
                self._strip_leading_newlines = True
            else:
                if final:
                    if self.buf:
                        out.append(("thinking", self.buf))
                        self.buf = ""
                    return out
                # Hold back up to 7 chars if suffix matches a prefix of `</think>`
                hold = 0
                max_k = min(len(self.CLOSE_TAG) - 1, len(self.buf))
                for k in range(max_k, 0, -1):
                    if self.buf.endswith(self.CLOSE_TAG[:k]):
                        hold = k
                        break
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    out.append(("thinking", self.buf[:emit_n]))
                    self.buf = self.buf[emit_n:]
                return out

        if self.phase == "answer" and self.buf:
            if self._strip_leading_newlines:
                stripped = self.buf.lstrip("\r\n")
                if not stripped and not final:
                    self.buf = ""
                    return out
                self.buf = stripped
                self._strip_leading_newlines = False
            # Some chat templates produce an orphan close, or repeat the
            # delimiter around one stray character ("Б\n</think>\nБ").
            # Resolve it before publishing the first answer delta. Limit
            # lookahead to one alphanumeric and the delimiter, never scan
            # ordinary prose, code or subsequent occurrences for markup.
            while self._answer_boundary and self.buf:
                head = self.buf.lstrip("\r\n")
                if head[:1].isalnum():
                    head = head[1:].lstrip("\r\n")
                n = len(self.buf) - len(head)
                if n <= len(self.CLOSE_TAG):
                    if head.startswith(self.CLOSE_TAG):
                        if n:
                            out.append(("thinking", self.buf[:n]))
                        self.buf = head[len(self.CLOSE_TAG):].lstrip("\r\n")
                        self._strip_leading_newlines = not self.buf
                        continue
                    if not final and self.CLOSE_TAG.startswith(head):
                        return out
                self._answer_boundary = False
            if self.buf:
                out.append(("answer", self.buf))
                self.buf = ""
        return out


MiB = 1024 ** 2
GiB = 1024 ** 3
def _align(value: int, alignment: int = 2 * MiB) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def q4_bytes_for_shape(shape: tuple[int, ...], group_size: int = 64) -> int:
    """VRAM of one W4A16 matrix: packed nibbles + BF16 scales and zeros per group."""
    out_f, in_f = int(shape[0]), int(shape[1])
    return out_f * in_f // 2 + 2 * out_f * (in_f // group_size) * 2


def estimate_layer_vram_bytes(layer_shapes: dict[str, tuple[int, ...]], group_size: int = 64) -> int:
    """Resident VRAM of one decoder layer in the engine's Q4 format (from tensor shapes only)."""
    from src.quantization_q4 import is_q4_quantizable

    total = 0
    for name, shape in layer_shapes.items():
        short = name.split(".", 3)[-1] if name.startswith("model.layers.") else name
        if is_q4_quantizable(short, tuple(shape), group_size=group_size):
            total += q4_bytes_for_shape(shape, group_size)
        else:
            n = 1
            for s in shape:
                n *= int(s)
            total += 2 * n
    return total


def bf16_bytes_for_shape(shape: tuple[int, ...]) -> int:
    """Uncompressed BF16 storage of one tensor."""
    n = 1
    for s in shape:
        n *= int(s)
    return 2 * n


def state_bytes_from_config(cfg: dict[str, Any]) -> tuple[int, int, int, int]:
    """KV bytes per token, recurrent-state bytes, hidden size, intermediate size.

    Qwen3.5 counts only ``full_attention`` layers toward KV and the GatedDeltaNet
    layers toward a fixed recurrent state. Pure SSM/RWKV models allocate fixed recurrent
    state with zero KV growth, and MLA models account for QK/V head dimensions.
    """
    n = int(
        cfg.get("num_hidden_layers")
        or cfg.get("n_layers")
        or cfg.get("n_layer")
        or cfg.get("num_layers")
        or 1
    )
    hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model") or 1)
    n_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or cfg.get("n_heads") or 1)
    n_kv = int(
        cfg.get("num_key_value_heads")
        or cfg.get("num_kv_heads")
        or (1 if cfg.get("multi_query") else n_heads)
    )
    head = int(cfg.get("head_dim") or max(1, hidden // max(1, n_heads)))
    layer_types = cfg.get("layer_types") or []
    mtype = str(cfg.get("model_type") or "").lower()
    if layer_types:
        full = sum(1 for t in layer_types if t in ("full_attention", "attention", "sliding_attention"))
        lin = max(0, n - full)
    elif mtype in ("mamba", "mamba2", "falcon_mamba", "rwkv"):
        full = 0
        lin = n
    else:
        full = n
        lin = 0
    if mtype == "minicpm3" and cfg.get("kv_lora_rank"):
        # MiniCPM3 caches compressed MLA latent (kv_lora_rank) + RoPE key (qk_rope_head_dim) as 1 head.
        kv = full * (int(cfg["kv_lora_rank"]) + int(cfg.get("qk_rope_head_dim") or 0)) * 2
    elif cfg.get("qk_nope_head_dim") is not None or cfg.get("v_head_dim") is not None:
        qk_d = int(cfg.get("qk_nope_head_dim") or head) + int(cfg.get("qk_rope_head_dim") or 0)
        v_d = int(cfg.get("v_head_dim") or head)
        kv = full * n_kv * (qk_d + v_d) * 2
    else:
        kv = full * 2 * n_kv * head * 2
    rec = 0
    if lin and cfg.get("linear_num_value_heads"):
        rec = lin * (
            int(cfg.get("linear_num_value_heads", 32)) * int(cfg.get("linear_key_head_dim", 128))
            * int(cfg.get("linear_value_head_dim", 128)) * 4
            + 2 * int(cfg.get("linear_num_key_heads", 16)) * int(cfg.get("linear_key_head_dim", 128)) * 4 * 2
        )
    elif lin and (cfg.get("state_size") or cfg.get("mamba_d_state") or cfg.get("ssm_state_size")):
        d_inner = int(cfg.get("intermediate_size") or hidden * int(cfg.get("expand") or 2))
        d_state = int(cfg.get("state_size") or cfg.get("mamba_d_state") or cfg.get("ssm_state_size") or 16)
        d_conv = int(cfg.get("conv_kernel") or cfg.get("mamba_d_conv") or 4)
        rec = lin * (d_inner * d_state * 4 + d_inner * d_conv * 2)
    elif mtype == "rwkv":
        rec = n * hidden * 5 * 4
    moe_each = int(cfg.get("moe_intermediate_size") or 0)
    top_k = max(1, int(cfg.get("num_experts_per_tok") or cfg.get("num_selected_experts") or 1))
    moe_inter = moe_each * top_k
    moe_inter += int(
        cfg.get("shared_expert_intermediate_size")
        or (moe_each * int(cfg.get("n_shared_experts") or 0))
    )
    ffn_cfg = cfg.get("ffn_config") if isinstance(cfg.get("ffn_config"), dict) else {}
    inter = int(
        cfg.get("intermediate_size")
        or cfg.get("ffn_dim")
        or cfg.get("n_inner")
        or ffn_cfg.get("ffn_hidden_size")
        or moe_inter
        or hidden * 4
    )
    return kv, rec, hidden, inter


@dataclass
class VRAMPlan:
    """How the engine spends the VRAM budget for one run."""

    mode: str
    total_bytes: int
    free_bytes: int
    reserve_bytes: int
    budget_bytes: int
    layers_total: int
    resident_layers: int
    ring_slots: int
    slot_bytes: int
    full_residency: bool
    enable_mtp: bool
    prefill_chunk_tokens: int
    max_context_tokens: int
    weights_bytes: int
    sub_layer_cubes: bool = False
    streamed_lm_head: bool = False

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("total_bytes", "free_bytes", "reserve_bytes", "budget_bytes", "slot_bytes", "weights_bytes"):
            d[k.replace("_bytes", "_mib")] = round(d.pop(k) / MiB, 1)
        return d


def plan_vram(
    mode: str,
    total_bytes: int,
    free_bytes: int,
    layer_bytes: list[int],
    lm_head_bytes: int,
    mtp_bytes: int,
    kv_bytes_per_token: int,
    recurrent_state_bytes: int,
    hidden_size: int,
    intermediate_size: int,
    max_context_tokens: int | None = None,
    prefill_chunk_tokens: int | None = None,
    ring_slots: int = 3,
    prefill_wavefront: bool = False,
    allow_cube_subdivision: bool = False,
    max_slot_bytes: int | None = None,
    min_cube_slot_bytes: int = 2 * MiB,
    allow_single_slot: bool = False,
) -> VRAMPlan:
    """Splits the *available* VRAM between weights and a guaranteed working reserve.

    ``normal`` takes almost all free VRAM but keeps a safety margin for the OS/WDDM, the KV and
    GatedDeltaNet states, the chunked prefill workspace and CUDA library workspaces, so a long
    prompt cannot run the card out of memory. ``turbo`` keeps only a minimal margin.

    When the weights do not fit, the remaining budget is cut into ``ring_slots`` equal slots that
    rotate roles (computing -> clean -> receiving the next weights) so the next layer is already
    in VRAM when the current one finishes; as many layers as fit stay resident. When
    ``allow_cube_subdivision=True`` (or ``max_slot_bytes`` caps per-slot VRAM below a full layer
    or ``lm_head``), layers and/or ``lm_head`` subdivide into 2D Q1 cubes along ``A -> B -> C(0) -> A``.
    """
    if mode not in VRAM_MODES:
        raise ValueError(
            f"vram_mode must be one of {VRAM_MODES} (got {mode!r}); fixed `4gb`/`8gb` profiles were removed"
        )
    if max_slot_bytes is not None and int(max_slot_bytes) <= 0:
        raise ValueError("max_slot_bytes must be positive")
    low_vram = total_bytes <= 5 * GiB
    chunk = int(prefill_chunk_tokens or (256 if low_vram else 512))
    max_ctx = int(max_context_tokens or (4096 if low_vram else 8192))
    context_bytes = kv_bytes_per_token * max_ctx + 2 * recurrent_state_bytes
    prefill_bytes = _align(int(chunk * (4 * hidden_size + 3 * intermediate_size) * 2 * 1.5))
    if prefill_wavefront:
        # Three simultaneous layer workspaces plus four chunks of activations.
        prefill_bytes = 3 * prefill_bytes + _align(4 * chunk * hidden_size * 2) + 96 * MiB
    logits_bytes = 4 * MiB
    if mode == "normal":
        guard = _align(max(160 * MiB, int(0.045 * total_bytes))) if low_vram else _align(max(384 * MiB, int(0.055 * total_bytes)))
        slack = 256 * MiB
    else:
        guard = 84 * MiB if low_vram else 100 * MiB
        slack = 128 * MiB
    reserve = guard + slack + _align(context_bytes) + prefill_bytes + logits_bytes
    budget = max(0, int(free_bytes) - reserve)

    n = len(layer_bytes)
    max_layer = max(layer_bytes) if layer_bytes else 0
    explicit_sub_layer = max_slot_bytes is not None and max_layer > 0 and int(max_slot_bytes) < max_layer
    explicit_sub_head = max_slot_bytes is not None and lm_head_bytes > 0 and int(max_slot_bytes) < lm_head_bytes

    weights_all = sum(layer_bytes) + lm_head_bytes
    if not explicit_sub_layer and not explicit_sub_head and budget >= weights_all + mtp_bytes:
        return VRAMPlan(mode, total_bytes, free_bytes, reserve, budget, n, n, 0, 0, True, mtp_bytes > 0,
                        chunk, max_ctx, weights_all + mtp_bytes, False, False)

    min_slots = 1 if allow_single_slot else 3
    ring_slots = max(min_slots, min(4, int(ring_slots)))
    if explicit_sub_layer or explicit_sub_head:
        if not allow_cube_subdivision:
            raise RuntimeError(
                f"Not enough per-slot VRAM ({int(max_slot_bytes) / MiB:.1f} MiB) without Q1 cube subdivision"
            )
        cap = int(max_slot_bytes)
        slot = min(max_layer, cap) if max_layer > 0 else cap
        stream_head = bool(explicit_sub_head)
        eff_head = 0 if stream_head else lm_head_bytes
        if budget < eff_head + ring_slots * slot:
            if not stream_head and budget >= ring_slots * min(slot, max(1, budget // ring_slots)) and budget >= ring_slots * min(cap, min_cube_slot_bytes):
                stream_head = True
                eff_head = 0
                slot = min(slot, budget // ring_slots)
            elif stream_head and budget >= ring_slots * min(cap, min_cube_slot_bytes):
                slot = min(slot, budget // ring_slots)
            else:
                raise RuntimeError(
                    f"Not enough free VRAM for mode={mode}: budget {budget / MiB:.0f} MiB < "
                    f"{(eff_head + ring_slots * slot) / MiB:.0f} MiB"
                )
        weights = eff_head + ring_slots * slot
        return VRAMPlan(mode, total_bytes, free_bytes, reserve, budget, n, 0, ring_slots, slot, False,
                        False, chunk, max_ctx, weights,
                        sub_layer_cubes=bool(explicit_sub_layer or (max_layer > 0 and slot < max_layer)),
                        streamed_lm_head=stream_head)

    slot = max_layer
    base = lm_head_bytes + ring_slots * slot
    if budget < base:
        if not allow_cube_subdivision:
            raise RuntimeError(
                f"Not enough free VRAM for mode={mode}: budget {budget / MiB:.0f} MiB < "
                f"{base / MiB:.0f} MiB (LM head + {ring_slots} ring slots). Close other GPU programs or use --vram-mode turbo."
            )
        min_ring = ring_slots * int(min_cube_slot_bytes)
        if budget < min_ring:
            raise RuntimeError(
                f"Not enough free VRAM for mode={mode}: budget {budget / MiB:.0f} MiB < "
                f"{min_ring / MiB:.0f} MiB minimum Q1 cube streaming ring. Close other GPU programs or use --device cpu."
            )
        if budget >= lm_head_bytes + min_ring:
            slot_cap = (budget - lm_head_bytes) // ring_slots
            if max_slot_bytes is not None:
                slot_cap = min(slot_cap, int(max_slot_bytes))
            sub_slot = max(int(min_cube_slot_bytes), min(max_layer, slot_cap)) if max_layer > 0 else slot_cap
            weights = lm_head_bytes + ring_slots * sub_slot
            return VRAMPlan(mode, total_bytes, free_bytes, reserve, budget, n, 0, ring_slots, sub_slot, False,
                            False, chunk, max_ctx, weights, sub_layer_cubes=True, streamed_lm_head=False)
        slot_cap = budget // ring_slots
        if max_slot_bytes is not None:
            slot_cap = min(slot_cap, int(max_slot_bytes))
        sub_slot = max(int(min_cube_slot_bytes), slot_cap)
        weights = ring_slots * sub_slot
        return VRAMPlan(mode, total_bytes, free_bytes, reserve, budget, n, 0, ring_slots, sub_slot, False,
                        False, chunk, max_ctx, weights, sub_layer_cubes=True, streamed_lm_head=True)

    enable_mtp = mtp_bytes > 0 and budget - base - mtp_bytes >= min(layer_bytes or [0]) * 4
    room = budget - base - (mtp_bytes if enable_mtp else 0)
    resident = 0
    used = 0
    # The scheduler may select non-adjacent priority anchors. Budget the largest
    # layers so any selected resident set of this size remains within the limit.
    for b in sorted(layer_bytes, reverse=True):
        if used + b > room:
            break
        used += b
        resident += 1
    resident = min(resident, n - 1)
    weights = lm_head_bytes + used + ring_slots * slot + (mtp_bytes if enable_mtp else 0)
    return VRAMPlan(mode, total_bytes, free_bytes, reserve, budget, n, resident, ring_slots, slot, False,
                    enable_mtp, chunk, max_ctx, weights, False, False)


def _model_shape_inventory(model_dir: Path, source: Any, num_layers: int) -> tuple[list[dict[str, tuple]], dict[str, tuple], dict[str, tuple]]:
    """Reads tensor shapes (headers only) of every layer, the globals and the MTP head."""
    from .model_source import read_safetensors_header

    layers: list[dict[str, tuple]] = []
    if source is not None:
        for i in range(num_layers):
            layers.append({k: source.tensor_shape(e) for k, e in source.layer_entries(i).items()})
        globals_ = {k: source.tensor_shape(e) for k, e in source.globals_entries().items()}
        mtp = {k: source.tensor_shape(e) for k, e in source.mtp_entries().items()}
        return layers, globals_, mtp

    def _shapes(path: Path) -> dict[str, tuple]:
        if not path.is_file():
            return {}
        hdr, _ = read_safetensors_header(path)
        return {k: tuple(v["shape"]) for k, v in hdr.items() if k != "__metadata__"}

    for i in range(num_layers):
        layers.append(_shapes(model_dir / f"model-{i:05d}.safetensors"))
    return layers, _shapes(model_dir / "model-globals.safetensors"), _shapes(model_dir / "model-mtp.safetensors")


SUPPORTED_RUNTIME_WEIGHT_FORMATS = ("auto", "q1_cubes", "q1", "q2", "q4", "q6", "q8", "bf16")


def _q1_lm_head_telemetry(model: Any) -> dict[str, Any] | None:
    if model is None:
        return None
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
    if out_emb is None or (type(out_emb).__name__ != "IdealQ1LMHead" and not hasattr(out_emb, "vocab_rows_pruned_pct")):
        return None
    raw = out_emb.stats() if hasattr(out_emb, "stats") and callable(out_emb.stats) else {}
    planes = int(raw.get("q1_planes", getattr(out_emb, "q1_planes", getattr(out_emb, "planes", 1))))
    eff = float(raw.get("effective_bits", raw.get("avg_effective_bits", float(planes))))
    pruned = float(raw.get("vocab_rows_pruned_pct", 0.0))
    early = bool(raw.get("early_stop_enabled", getattr(out_emb, "early_stop", False)))
    return {
        **raw,
        "effective_bits": round(eff, 4),
        "vocab_rows_pruned_pct": round(pruned, 2),
        "early_stop_enabled": early,
        "q1_planes": planes,
    }


def _q1_cubes_storage_bytes(
    layers: list[dict[str, tuple]],
    globals_sh: dict[str, tuple],
    cfg: dict[str, Any],
    cfg_hidden: int,
    q1_p: int,
    lm_head_planes: int | None = None,
) -> tuple[list[int], int, int, int]:
    """Compute exact Binary Halving Q1 storage bytes per layer and for `lm_head` at plane depth `q1_p`."""
    layer_bytes: list[int] = []
    packed_count = 0
    for shapes in layers:
        size = 0
        for name, shape in shapes.items():
            sh = tuple(shape)
            lname = str(name).lower()
            is_router = (
                len(sh) == 2
                and int(sh[0]) <= 512
                and (
                    lname.endswith(".gate.weight")
                    or lname.endswith(".router.weight")
                    or lname.endswith(".router.layer.weight")
                    or ".router." in lname
                )
            )
            if len(sh) == 2 and lname.endswith(".weight") and not is_router and int(sh[1]) >= 64 and int(sh[1]) % 64 == 0:
                n_out, k_in = int(sh[0]), int(sh[1])
                # Shared qscale[0] Binary Halving Q1 storage: packed_lo + qscale[0] + qzero + Sinkhorn row/col scales
                size += int(q1_p) * n_out * (k_in // 8) + 2 * n_out * (k_in // 64) * 2 + 2 * (n_out + k_in)
                packed_count += 1
            else:
                size += bf16_bytes_for_shape(sh)
        layer_bytes.append(size)

    shape = tuple(globals_sh.get("lm_head.weight", (int(cfg.get("vocab_size") or 1), cfg_hidden)))
    bf16_lm_b = bf16_bytes_for_shape(shape)
    lm_root = 16 if int(q1_p) > 8 else 8
    if lm_head_planes is not None:
        lm_cubes = max(1, min(lm_root, int(lm_head_planes)))
    else:
        lm_cubes = max(1, min(lm_root, max(5, int(q1_p))))
    if len(shape) == 2 and bf16_lm_b >= 256 * MiB and int(shape[1]) >= 64 and int(shape[1]) % 64 == 0:
        v_sz, h_sz = int(shape[0]), int(shape[1])
        lm_head_bytes = lm_cubes * v_sz * (h_sz // 8) + 2 * v_sz * (h_sz // 64) * 2 + 2 * (v_sz + h_sz)
    else:
        lm_head_bytes = bf16_lm_b
    return layer_bytes, packed_count, int(lm_head_bytes), int(lm_cubes)


def plan_for_checkpoint(
    model_dir: str | Path,
    *,
    mode: str,
    total_bytes: int,
    free_bytes: int,
    enable_mtp: bool = True,
    max_context_tokens: int | None = None,
    prefill_chunk_tokens: int | None = None,
    weight_format: str = "auto",
    prefill_wavefront: bool = False,
    force_universal: bool = False,
    projection_metadata: dict | None = None,
    allow_cube_subdivision: bool = True,
    max_slot_bytes: int | None = None,
    q1_planes: int | None = None,
    auto_fit_q1_planes: bool = False,
    min_q1_planes: int = 3,
    max_q1_planes: int = 8,
    lm_head_planes: int | None = None,
) -> tuple[dict[str, Any], VRAMPlan, bool]:
    """Plan from headers and meta modules, including the actual packed projections.

    Native MTP remains guarded by the specialized Qwen geometry. Generic Q1/Q2/Q4/Q6/Q8
    uses architecture modules and bounded dense/expert kernels.
    """
    from .model_source import open_model_source, raw_text_config_dict, runtime_profile

    folder = Path(model_dir)
    profile = runtime_profile(folder)
    if prefill_wavefront and profile.get("model_type") != "llama":
        raise ValueError("Experimental wavefront prefill currently supports Llama models only")
    if weight_format not in SUPPORTED_RUNTIME_WEIGHT_FORMATS:
        raise ValueError(f"weight_format must be one of {SUPPORTED_RUNTIME_WEIGHT_FORMATS}")
    q1_p = int(q1_planes if q1_planes is not None else (16 if weight_format == "q1_cubes" else 4))
    if not 1 <= q1_p <= (16 if weight_format == "q1_cubes" else 8):
        raise ValueError("q1_planes exceeds the representation depth (q1_cubes supports 16)")
    profile = dict(profile)
    fast = bool(profile["fast_qwen"]) and weight_format in ("auto", "q4") and not force_universal
    selected_format = ("q4" if fast else "q6") if weight_format == "auto" else weight_format
    profile.update(
        fast_qwen=fast,
        weight_format=selected_format,
        backend=(
            "qwen35-q4"
            if fast
            else "unified-q1-cubes"
            if selected_format == "q1_cubes"
            else f"universal-{selected_format}"
        ),
    )
    if selected_format in ("q1", "q1_cubes"):
        profile["q1_planes"] = q1_p
    cfg = raw_text_config_dict(folder)
    num_layers = int(
        cfg.get("num_hidden_layers")
        or cfg.get("n_layers")
        or cfg.get("n_layer")
        or cfg.get("num_layers")
    )
    cfg_hidden = int(cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model"))
    tmp_source = open_model_source(folder)
    try:
        layers, globals_sh, mtp_sh = _model_shape_inventory(folder, tmp_source, num_layers)
    finally:
        if tmp_source is not None and hasattr(tmp_source, "close"):
            tmp_source.close()
    kv, rec, hidden_size, intermediate = state_bytes_from_config(cfg)
    fast = bool(profile["fast_qwen"])
    if fast:
        layer_bytes = [estimate_layer_vram_bytes(sh) for sh in layers]
        vocab, hidden = globals_sh.get("lm_head.weight", (cfg.get("vocab_size", 0), cfg_hidden))
        lm_head_bytes = q4_bytes_for_shape((int(vocab), int(hidden)))
        mtp_bytes = int(estimate_layer_vram_bytes({k: v for k, v in mtp_sh.items() if str(k).startswith("mtp.layers.")}))
        if "mtp.fc.weight" in mtp_sh:
            mtp_bytes += q4_bytes_for_shape(tuple(mtp_sh["mtp.fc.weight"]))
        has_mtp = "mtp.fc.weight" in mtp_sh
    elif selected_format == "q1_cubes":
        q1_p_req = int(q1_p)
        lm_req = int(lm_head_planes) if lm_head_planes is not None else None
        k_ceil = max(q1_p_req, min(16, int(max_q1_planes)))
        layer_bytes, packed_count, lm_head_bytes, lm_cubes = _q1_cubes_storage_bytes(
            layers, globals_sh, cfg, cfg_hidden, q1_p_req, lm_head_planes=lm_req
        )
        # Adaptive Binary Halving under VRAM constraints:
        # When the full model does not fit at `q1_p_req`, step down strictly by whole halving
        # planes (`k -> k-1 -> ... -> min_q1_planes`) so every layer stays resident at peak speed
        # instead of falling back to slow PCIe layer streaming.
        if auto_fit_q1_planes and q1_p_req > 1 and max_slot_bytes is None and free_bytes > 0:
            probe_plan = plan_vram(
                mode,
                total_bytes=total_bytes,
                free_bytes=free_bytes,
                layer_bytes=[0] * len(layers),
                lm_head_bytes=0,
                mtp_bytes=0,
                kv_bytes_per_token=kv,
                recurrent_state_bytes=rec,
                hidden_size=hidden_size,
                intermediate_size=intermediate,
                max_context_tokens=max_context_tokens,
                prefill_chunk_tokens=prefill_chunk_tokens,
                prefill_wavefront=False,
                allow_cube_subdivision=True,
                max_slot_bytes=None,
            )
            avail_budget = int(probe_plan.budget_bytes)
            is_moe_model = int(profile.get("num_experts") or 0) >= 2
            if is_moe_model:
                moe_reserve = 512 * MiB if avail_budget >= 768 * MiB else int(avail_budget * 0.35)
                target_budget = max(0, avail_budget - moe_reserve)
            else:
                target_budget = avail_budget

            if avail_budget > 0 and (sum(layer_bytes) + lm_head_bytes) > target_budget:
                k_floor = max(1, min(q1_p_req, int(min_q1_planes)))
                chosen = None
                for k_cand in range(q1_p_req - 1, k_floor - 1, -1):
                    # First try preserving requested/high-precision lm_head, then halve lm_head to match k_cand.
                    if lm_req is not None:
                        lm_candidates = [lm_req, min(lm_req, k_cand)] if k_cand < lm_req else [lm_req]
                    else:
                        lm_candidates = [max(5, k_cand), k_cand] if q1_p_req >= 5 and k_cand < 5 else [k_cand]
                    for lm_cand in lm_candidates:
                        c_layers, c_packed, c_lm_b, c_lm_k = _q1_cubes_storage_bytes(
                            layers, globals_sh, cfg, cfg_hidden, k_cand, lm_head_planes=lm_cand
                        )
                        if (sum(c_layers) + c_lm_b) <= target_budget:
                            chosen = (k_cand, c_layers, c_packed, c_lm_b, c_lm_k)
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    q1_p, layer_bytes, packed_count, lm_head_bytes, lm_cubes = chosen
                elif not is_moe_model and k_floor < q1_p_req:
                    # Even at k_floor the dense model exceeds VRAM; still halve to k_floor so
                    # maximum layers remain resident and streamed layers transfer faster over PCIe.
                    q1_p = k_floor
                    layer_bytes, packed_count, lm_head_bytes, lm_cubes = _q1_cubes_storage_bytes(
                        layers, globals_sh, cfg, cfg_hidden, k_floor, lm_head_planes=(lm_req if lm_req is not None else k_floor)
                    )
            elif avail_budget > 0 and not is_moe_model and q1_p_req < k_ceil:
                # Auto depth refinement (step-up): when a compact dense checkpoint fits
                # comfortably inside <= 35% of the available VRAM budget even at higher bit-plane
                # depth (up to `max_q1_planes`, default 8), step up automatically so outlier-heavy
                # small models retain more source detail while leaving >= 65% VRAM free.
                # This is a capacity heuristic, not an original-model quality measurement.
                refine_cap = int(target_budget * 0.35)
                for k_cand in range(k_ceil, q1_p_req, -1):
                    c_layers, c_packed, c_lm_b, c_lm_k = _q1_cubes_storage_bytes(
                        layers, globals_sh, cfg, cfg_hidden, k_cand, lm_head_planes=(lm_req if lm_req is not None else k_cand)
                    )
                    if (sum(c_layers) + c_lm_b) <= refine_cap:
                        q1_p, layer_bytes, packed_count, lm_head_bytes, lm_cubes = (
                            k_cand, c_layers, c_packed, c_lm_b, c_lm_k
                        )
                        break
        profile["q1_planes"] = int(q1_p)
        profile["q1_planes_requested"] = int(q1_p_req)
        profile["q1_planes_auto_halved"] = bool(int(q1_p) < int(q1_p_req))
        profile["q1_planes_auto_refined"] = bool(int(q1_p) > int(q1_p_req))
        profile["q1_lm_head_planes"] = int(lm_cubes)
        profile["packed_projections"] = packed_count
        profile["q1_cubes_layer_bytes"] = list(layer_bytes)
        profile["q1_cubes_lm_head_bytes"] = int(lm_head_bytes)
        mtp_bytes = 0
        has_mtp = "mtp.fc.weight" in mtp_sh
    else:
        quant_map = {}
        sel_bits = 0
        if selected_format != "bf16":
            sel_bits = int(selected_format[1:])
            from accelerate import init_empty_weights
            from transformers import AutoModelForCausalLM
            from .model_source import load_runtime_config
            from src.quantized_projection import projection_map, packed_specs
            if projection_metadata is not None:
                quant_map = projection_metadata
            else:
                with init_empty_weights():
                    probe_model = AutoModelForCausalLM.from_config(load_runtime_config(folder), dtype=torch.bfloat16)
                quant_map = projection_map(probe_model, layers, sel_bits, q1_planes=q1_p)
                del probe_model
        layer_bytes = []
        for idx, shapes in enumerate(layers):
            size = 0
            for name, shape in shapes.items():
                key = name.removeprefix(f"model.layers.{idx}.")
                spec = quant_map.get(idx, {}).get(key)
                if spec is None:
                    size += bf16_bytes_for_shape(tuple(shape))
                else:
                    size += sum(
                        math.prod(sh) * torch.empty((), dtype=dt).element_size()
                        for sh, dt in packed_specs(key, spec["shape"], sel_bits, q1_planes=q1_p).values()
                    )
            layer_bytes.append(size)
        profile["packed_projections"] = sum(len(v) for v in quant_map.values())
        shape = tuple(globals_sh.get("lm_head.weight", (int(cfg.get("vocab_size") or 1), cfg_hidden)))
        if selected_format == "q1" and len(shape) == 2 and shape[1] >= 16 and shape[1] % 16 == 0:
            v_sz, h_sz = int(shape[0]), int(shape[1])
            gs = 64 if h_sz % 64 == 0 else (32 if h_sz % 32 == 0 else 16)
            lm_head_bytes = sum(
                math.prod(sh) * torch.empty((), dtype=dt).element_size()
                for sh, dt in packed_specs("lm_head.weight", (v_sz, h_sz), 1, gs, q1_planes=q1_p).values()
            )
        else:
            lm_head_bytes = bf16_bytes_for_shape(shape)
        mtp_bytes = 0
        has_mtp = "mtp.fc.weight" in mtp_sh
    eff_allow_cube_sub = bool(allow_cube_subdivision and not prefill_wavefront and selected_format != "q1_cubes")
    eff_prefill_chunk = prefill_chunk_tokens
    if (
        eff_prefill_chunk is None
        and total_bytes > 5 * GiB
        and int(profile.get("num_experts") or 0) > 1
    ):
        # Disk-streamed MoE (e.g. Huihui-80B 512e, Qwen3.6-35B, GPTOSS-120B): every prefill chunk reads all active
        # experts from SSD. Using 2048-token chunks (when activation workspace stays <=192 MiB) cuts SSD prefill I/O 4x!
        est_2048 = int(2048 * (4 * hidden_size + 3 * intermediate) * 2 * 1.5)
        eff_prefill_chunk = 2048 if est_2048 <= 192 * MiB else 1024
    try:
        plan = plan_vram(
            mode,
            total_bytes=total_bytes,
            free_bytes=free_bytes,
            layer_bytes=layer_bytes,
            lm_head_bytes=lm_head_bytes,
            mtp_bytes=mtp_bytes if (enable_mtp and has_mtp and fast) else 0,
            kv_bytes_per_token=kv,
            recurrent_state_bytes=rec,
            hidden_size=hidden_size,
            intermediate_size=intermediate,
            max_context_tokens=max_context_tokens,
            prefill_chunk_tokens=eff_prefill_chunk,
            ring_slots=1 if selected_format == "q1_cubes" else 3,
            prefill_wavefront=prefill_wavefront,
            allow_cube_subdivision=eff_allow_cube_sub,
            max_slot_bytes=max_slot_bytes,
            allow_single_slot=(selected_format == "q1_cubes"),
        )
    except RuntimeError:
        if selected_format != "q1_cubes":
            raise
        # Binary Halving Q1 Cube mode streams strictly 1 active layer at a time (A->B->C(0)->A, 0 B standby),
        # so it succeeds whenever free VRAM fits lm_head + 1 active layer even if a 3-slot ring would not.
        max_layer = max(layer_bytes) if layer_bytes else 0
        probe_plan = plan_vram(
            mode,
            total_bytes=total_bytes,
            free_bytes=free_bytes,
            layer_bytes=[0] * len(layer_bytes),
            lm_head_bytes=0,
            mtp_bytes=0,
            kv_bytes_per_token=kv,
            recurrent_state_bytes=rec,
            hidden_size=hidden_size,
            intermediate_size=intermediate,
            max_context_tokens=max_context_tokens,
            prefill_chunk_tokens=prefill_chunk_tokens,
            prefill_wavefront=False,
            allow_cube_subdivision=True,
            max_slot_bytes=None,
        )
        if probe_plan.budget_bytes < lm_head_bytes + max_layer:
            raise
        plan = VRAMPlan(
            mode,
            total_bytes,
            free_bytes,
            probe_plan.reserve_bytes,
            probe_plan.budget_bytes,
            len(layer_bytes),
            0,
            1,
            max_layer,
            False,
            False,
            probe_plan.prefill_chunk_tokens,
            probe_plan.max_context_tokens,
            lm_head_bytes + max_layer,
            False,
            False,
        )
    profile = dict(profile)
    profile["mtp_weights"] = has_mtp
    profile["mtp_enabled"] = bool(has_mtp and enable_mtp and (plan.enable_mtp if fast else True))
    profile["sub_layer_cubes"] = bool(plan.sub_layer_cubes)
    profile["streamed_lm_head"] = bool(plan.streamed_lm_head)
    return profile, plan, has_mtp and fast


def choose_resident_layers(count: int, num_layers: int, priority_summary: dict[str, list[int]] | None) -> set[int]:
    """Picks which layers stay resident when the model is streamed: Colibrì priority ranks first."""
    order: list[int] = []
    if priority_summary:
        for rank in ("rank_1_critical", "rank_2_medium", "rank_3_standard"):
            for i in priority_summary.get(rank, []):
                if 0 <= int(i) < num_layers and int(i) not in order:
                    order.append(int(i))
    for i in range(num_layers):
        if i not in order:
            order.append(i)
    return set(order[: max(0, min(count, num_layers))])


def _streaming_ram_budget_bytes() -> int | None:
    """Bounds host-RAM layer caching to 35% of currently free RAM so streaming never swaps."""
    if active_pool() is not None:
        return optional_cache_bytes(lambda: 0)
    try:
        if os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return max(256 * MiB, int(stat.ullAvailPhys * 0.35))
        elif os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return max(256 * MiB, int(kb * 1024 * 0.35))
    except Exception:
        pass
    return None


def _eos_token_set(eos_token_id: Any) -> set[int]:
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    if isinstance(eos_token_id, (list, tuple, set)):
        return {int(x) for x in eos_token_id if x is not None}
    return set()


_CHAT_TEMPLATE_TURN_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "<|END_OF_TURN_TOKEN|>",
    "<|END_RESPONSE|>",
    "<|end_of_text|>",
    "<|return|>",
    "<|assistant_end|>",
    "<|end|>",
)


def _relation_boundary_ids(tokenizer: Any, eos_ids) -> set[int]:
    """Keep atomic protocol markers out of structural votes without adding stops."""
    ids = set(getattr(tokenizer, "all_special_ids", ()) or ()).union(eos_ids)
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    if not callable(encode) or not callable(decode):
        return ids
    for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>",
                   "<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>"):
        try:
            pieces = encode(marker, add_special_tokens=False)
            if len(pieces) != 1:
                continue  # never mask ordinary fragments such as '<' or 'think'
            token = int(pieces[0])
            if token not in ids and token >= 0 and decode([token], skip_special_tokens=False) == marker:
                ids.add(token)
        except (KeyError, ValueError, TypeError, NotImplementedError, OverflowError):
            continue
    return ids


def _resolve_effective_eos_ids(tokenizer: Any, config: Any = None, model_dir: Path | None = None) -> set[int]:
    """Collects primary EOS plus chat-template turn-end tokens (e.g. Phi `<|end|>`, Gemma `<end_of_turn>`).

    Avoids false-positive truncation on multi-channel formats (e.g. Harmony `<|channel|>` where
    `<|end|>` separates reasoning channels and `<|return|>` terminates the turn).
    """
    eos = _eos_token_set(getattr(tokenizer, "eos_token_id", None))
    if config is not None:
        tcfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        eos |= _eos_token_set(getattr(tcfg, "eos_token_id", None))
        eos |= _eos_token_set(getattr(config, "eos_token_id", None))
    if model_dir is not None:
        gen_cfg_path = Path(model_dir) / "generation_config.json"
        if gen_cfg_path.is_file():
            try:
                gdata = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                eos |= _eos_token_set(gdata.get("eos_token_id"))
            except Exception:
                pass
    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, str) and tmpl:
        is_harmony = "<|channel|>" in tmpl and "<|return|>" in tmpl
        unk_id = getattr(tokenizer, "unk_token_id", None)
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            for tok_str in _CHAT_TEMPLATE_TURN_STOP_TOKENS:
                if tok_str == "<|end|>" and is_harmony:
                    continue
                if tok_str in tmpl:
                    try:
                        tid = convert(tok_str)
                    except Exception:
                        tid = None
                    if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
                        eos.add(tid)
    return eos


@dataclass
class SamplingConfig:
    """Fast GPU token sampling + anti-loop penalty parameters."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    penalty_window: int = 256
    seed: int | None = None

    @property
    def is_greedy_plain(self) -> bool:
        return (
            float(self.temperature) <= 0.0
            and float(self.repetition_penalty) == 1.0
            and float(self.presence_penalty) == 0.0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(float(self.temperature), 4),
            "top_p": round(float(self.top_p), 4),
            "top_k": int(self.top_k),
            "repetition_penalty": round(float(self.repetition_penalty), 4),
            "presence_penalty": round(float(self.presence_penalty), 4),
            "penalty_window": int(self.penalty_window),
            "seed": self.seed,
        }


@torch.no_grad()
def sampling_probs_from_logits(
    logits_row: torch.Tensor,
    gen_history: list[int] | None,
    cfg: SamplingConfig | None,
) -> torch.Tensor:
    """Compute exact normalized float32 target token probabilities `[V]` matching `sample_next_token`."""
    row = logits_row.reshape(-1)
    scores = torch.nan_to_num(row.float(), nan=-1e4, posinf=1e4, neginf=-1e4).clone()
    vocab = int(scores.numel())

    if cfg is not None:
        rp = float(cfg.repetition_penalty)
        pp = float(cfg.presence_penalty)
        if (rp != 1.0 or pp != 0.0) and gen_history:
            win = int(cfg.penalty_window)
            tail = gen_history[-win:] if win > 0 else gen_history
            uniq = sorted({int(t) for t in tail if 0 <= int(t) < vocab})
            if uniq:
                idx = torch.tensor(uniq, dtype=torch.long, device=scores.device)
                vals = scores.index_select(0, idx)
                if rp != 1.0:
                    vals = torch.where(vals < 0.0, vals * rp, vals / rp)
                if pp != 0.0:
                    vals = vals - pp
                scores.index_copy_(0, idx, vals)

        temp = float(cfg.temperature)
        if temp <= 0.0:
            probs = torch.zeros_like(scores)
            probs[int(scores.argmax(dim=-1).item())] = 1.0
            return probs

        scores = scores / temp
        top_k = int(cfg.top_k)
        top_p = float(cfg.top_p)

        if 0 < top_k < vocab:
            top_v, top_i = torch.topk(scores, k=top_k)
            sub_p = torch.softmax(top_v, dim=-1)
            if 0.0 < top_p < 1.0:
                cdf = torch.cumsum(sub_p, dim=-1)
                keep = (cdf - sub_p) <= top_p
                keep[0] = True
                sub_p = torch.where(keep, sub_p, torch.zeros_like(sub_p))
                sub_p = sub_p / sub_p.sum().clamp_min(1e-12)
            probs = torch.zeros_like(scores)
            probs.scatter_(0, top_i, sub_p)
            return probs

        if 0.0 < top_p < 1.0:
            sorted_v, sorted_i = torch.sort(scores, descending=True)
            sub_p = torch.softmax(sorted_v, dim=-1)
            cdf = torch.cumsum(sub_p, dim=-1)
            keep = (cdf - sub_p) <= top_p
            keep[0] = True
            sub_p = torch.where(keep, sub_p, torch.zeros_like(sub_p))
            sub_p = sub_p / sub_p.sum().clamp_min(1e-12)
            probs = torch.zeros_like(scores)
            probs.scatter_(0, sorted_i, sub_p)
            return probs

    return torch.softmax(scores, dim=-1)


@torch.no_grad()
def sample_next_token(
    logits_row: torch.Tensor,
    gen_history: list[int] | None,
    cfg: SamplingConfig | None,
    *,
    rng: torch.Generator | None = None,
    relations=None,
) -> int:
    """Selects next token id on GPU/CPU with optional anti-loop penalties and top-k/top-p sampling.

    When `cfg is None` or `cfg.is_greedy_plain`, runs zero-overhead exact `argmax`.
    Penalties apply strictly to `gen_history` (model-generated tokens, never the user prompt).
    """
    row = logits_row.reshape(-1)
    if cfg is None or cfg.is_greedy_plain:
        if relations is not None:
            return relations.greedy(row)
        return int(row.argmax(dim=-1).item())

    scores = row.float().clone()
    vocab = int(scores.numel())

    rp = float(cfg.repetition_penalty)
    pp = float(cfg.presence_penalty)
    if (rp != 1.0 or pp != 0.0) and gen_history:
        win = int(cfg.penalty_window)
        tail = gen_history[-win:] if win > 0 else gen_history
        uniq = sorted({int(t) for t in tail if 0 <= int(t) < vocab})
        if uniq:
            idx = torch.tensor(uniq, dtype=torch.long, device=scores.device)
            vals = scores.index_select(0, idx)
            if rp != 1.0:
                vals = torch.where(vals < 0.0, vals * rp, vals / rp)
            if pp != 0.0:
                vals = vals - pp
            scores.index_copy_(0, idx, vals)

    temp = float(cfg.temperature)
    if temp <= 0.0:
        if relations is not None:
            return relations.greedy(scores)
        return int(scores.argmax(dim=-1).item())

    scores = scores / temp
    top_k = int(cfg.top_k)
    top_p = float(cfg.top_p)

    def _multinomial_pick(p: torch.Tensor, ids=None) -> int:
        if relations is not None:
            p, witness = relations.distribution(p, ids)
        if rng is not None and rng.device != p.device:
            p = p.to(rng.device)
        pos = int(torch.multinomial(p, num_samples=1, generator=rng).item())
        token = pos if ids is None else int(ids[pos].item())
        if relations is not None:
            relations.commit(token, witness)
        return token

    if 0 < top_k < vocab:
        top_v, top_i = torch.topk(scores, k=top_k)
        probs = torch.softmax(top_v, dim=-1)
        if 0.0 < top_p < 1.0:
            cdf = torch.cumsum(probs, dim=-1)
            keep = (cdf - probs) <= top_p
            keep[0] = True
            probs = torch.where(keep, probs, torch.zeros_like(probs))
            probs = probs / probs.sum().clamp_min(1e-12)
        return _multinomial_pick(probs, top_i)

    if 0.0 < top_p < 1.0:
        sorted_v, sorted_i = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_v, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        keep = (cdf - probs) <= top_p
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum().clamp_min(1e-12)
        return _multinomial_pick(probs, sorted_i)

    probs = torch.softmax(scores, dim=-1)
    return _multinomial_pick(probs)


def _validate_model_before_pool(init):
    """Reject missing/unsupported checkpoints before reserving host RAM or CUDA."""
    signature = inspect.signature(init)

    @functools.wraps(init)
    def wrapped(self, *args, **kwargs):
        from .model_source import resolve_model_dir
        bound = signature.bind(self, *args, **kwargs)
        def argument(name):
            return bound.arguments.get(name, signature.parameters[name].default)
        if "puzzle_slice_ratio" in signature.parameters:
            ratio = float(argument("puzzle_slice_ratio"))
            if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
                raise ValueError("puzzle_slice_ratio must be between 0.0 and 1.0")
        root = find_quintessentia_root(argument("quintessentia_root"))
        bound.arguments["model_dir"] = resolve_model_dir(
            argument("model_dir"), root, allow_download=bool(argument("allow_download")))
        return init(*bound.args, **bound.kwargs)

    return wrapped


class QuintessentiaUnifiedEngine:
    """High-level self-contained unified engine for CLI `ask`, `chat`, and LAN `serve`."""

    @_validate_model_before_pool
    @with_host_pool
    def __init__(
        self,
        model_dir: str | Path | None = None,
        quintessentia_root: str | Path | None = None,
        vram_mode: str = "normal",
        enable_mtp: bool = True,
        enable_vocab_pruner: bool = False,
        max_drafts: int = 3,
        verbose: bool = True,
        max_context_tokens: int | None = None,
        prefill_chunk_tokens: int | None = None,
        allow_download: bool = False,
        weight_format: str = "auto",
        prefill_wavefront: bool = False,
        cpu_first: bool | None = None,
        progressive_start: bool = True,
        device: str = "auto",
        speculation: str = "auto",
        mtp_head_path: str | Path | None = None,
        mtp_head_budget_mib: int = 512,
        prune_regions: bool = True,
        thought_anchor: bool = False,
        max_slot_mib: float | int | None = None,
        max_slot_bytes: int | None = None,
        q1_planes: int | None = None,
        q1_early_stop: bool = True,
        puzzle_overlay: bool = False,
        puzzle_slice_ratio: float = 0.35,
        cube_root_bits: int = 16,
        cube_blueprint: Any = None,
        cube_relay: bool = True,
        q1_micro_agent_tol: float | None = None,
        q1_moe_fabric: bool = False,
        q1_expert_relay: bool = False,
        q1_expert_rest_tol: float | None = None,
        q1_expert_rest_min: int = 3,
        q1_imprint_puzzle: bool = False,
        q1_imprint_depths: tuple[int, int, int, int] = (5, 4, 3, 2),
        q1_fixation_cov_thresh: float = 1.0,
        q1_graphify_feedback: Any = False,
        auto_fit_q1_planes: bool | None = None,
        min_q1_planes: int = 3,
        max_q1_planes: int = 8,
        lm_head_planes: int | None = None,
        q1_kl_target: float | None = None,
        enable_rssf_balance: bool = True,
        enable_token_ledger: bool = True,
        token_ledger_dir: str | Path | None = None,
        session_id: str = "default",
        ram_pool: str = "off",
        execution_feedback: str = "active",
        graph_attention: str = "sdpa",
        relation_mode: str = "original",
    ):
        if graph_attention not in ("sdpa", "tiled"):
            raise ValueError("graph_attention must be sdpa or tiled")
        self.graph_attention = graph_attention
        from src.relational_state import check_mode
        self.relation_mode = check_mode(relation_mode)
        # Bind the operator for this engine's lifetime. A hot environment
        # change must never reinterpret a paused prefix or captured graph.
        transfer = os.environ.get("QUINTESSENTIA_DEVELOP_TRANSFER", "selective")
        self._selective_transfer = transfer == "selective"
        self._selective_contact = None
        self._open_review = None
        self.open_review_policy = os.environ.get("QUINTESSENTIA_OPEN_REVIEW", "off")
        if self.open_review_policy not in ("selective", "always", "off", "incremental"):
            raise ValueError("QUINTESSENTIA_OPEN_REVIEW must be selective, always, incremental or off")
        self.open_review_tokens = int(os.environ.get("QUINTESSENTIA_OPEN_REVIEW_TOKENS", "256"))
        if self.open_review_tokens < 1:
            raise ValueError("QUINTESSENTIA_OPEN_REVIEW_TOKENS must be positive")
        self._endpoint_develop_transfer = transfer == "endpoint"
        self._meeting_develop_transfer = transfer == "meeting"
        self._probe_develop_transfer = self._meeting_develop_transfer or transfer == "probe"
        self._prefix_develop_transfer = self._probe_develop_transfer or transfer == "prefix"
        self._revisit_develop_transfer = self._prefix_develop_transfer or transfer == "revisit"
        self._evidence_develop_transfer = self._revisit_develop_transfer or transfer == "evidence"
        self._reciprocal_develop_transfer = self._evidence_develop_transfer or transfer == "reciprocal"
        self._roles_develop_transfer = self._reciprocal_develop_transfer or transfer == "roles"
        self._grounded_develop_transfer = self._roles_develop_transfer or transfer == "grounded"
        self._develop_prefill = (os.environ.get("QUINTESSENTIA_DEVELOP_PREFILL", "natural")
                                 if self._grounded_develop_transfer else "natural")
        if self._develop_prefill not in ("natural", "boundary", "matrix"):
            raise ValueError("QUINTESSENTIA_DEVELOP_PREFILL must be natural, boundary or matrix")
        self._directed_develop_transfer = self._grounded_develop_transfer or transfer == "directed"
        self._common_develop_transfer = self._directed_develop_transfer or transfer == "common"
        self._contact_develop_transfer = self._common_develop_transfer or transfer == "contact"
        self._adjacent_develop_transfer = self._contact_develop_transfer or transfer == "adjacent"
        self._precise_develop_transfer = self._adjacent_develop_transfer or transfer in ("retained_fp32", "endpoint")
        self._retain_develop_transfer = self._precise_develop_transfer or transfer == "retained"
        self._witness_develop_transfer = self._retain_develop_transfer or transfer == "witness"
        if self._witness_develop_transfer:
            transfer = "paths"
        self._path_develop_transfer = transfer == "paths"
        if self._path_develop_transfer:
            transfer = "successors"
        self._successor_develop_transfer = transfer == "successors"
        self._transition_develop_transfer = transfer in ("transitions", "successors")
        if self._transition_develop_transfer:
            transfer = "event"
        self._event_develop_transfer = transfer == "event"
        self._review_develop_transfer = transfer in ("review", "event")
        self._conditional_develop_transfer = transfer in ("conditional", "review", "event")
        if self._conditional_develop_transfer:
            transfer = "scoped"
        if transfer not in ("selective", "weighted", "bounded", "rooted", "shared", "coupled", "linked", "scoped"):
            raise ValueError("QUINTESSENTIA_DEVELOP_TRANSFER must be selective, weighted, bounded, rooted, shared, coupled, linked, scoped, conditional, review, event, transitions, successors, paths, witness, retained, retained_fp32, endpoint, adjacent, contact, common, directed, grounded, roles, reciprocal, evidence, revisit, prefix, probe or meeting")
        self._bounded_develop_transfer = transfer == "bounded"
        self._rooted_develop_transfer = transfer in ("rooted", "shared", "coupled", "linked", "scoped")
        self._shared_develop_transfer = transfer in ("shared", "coupled", "linked", "scoped")
        self._coupled_develop_transfer = transfer in ("coupled", "linked", "scoped")
        self._linked_develop_transfer = transfer in ("linked", "scoped")
        self._scoped_develop_transfer = transfer == "scoped"
        self._develop_dialogue = os.environ.get("QUINTESSENTIA_DEVELOP_DIALOGUE", "on") != "off"
        self._turn_relations = None
        from src.execution_feedback import MODES
        if execution_feedback not in MODES:
            raise ValueError(f"execution_feedback must be one of {MODES}")
        self.execution_feedback = execution_feedback if enable_rssf_balance else "off"
        self._turn_feedback = None
        self._session_router_evidence = None
        if device not in ("auto", "cpu"):
            raise ValueError("device must be auto or cpu")
        if q1_micro_agent_tol is not None and (
                not math.isfinite(float(q1_micro_agent_tol)) or float(q1_micro_agent_tol) < 0):
            raise ValueError("q1_micro_agent_tol must be finite and nonnegative")
        if q1_micro_agent_tol is not None and weight_format != "q1_cubes":
            raise ValueError("q1_micro_agent_tol requires weight_format=q1_cubes")
        self.q1_micro_agent_tol = None if q1_micro_agent_tol is None else float(q1_micro_agent_tol)
        if q1_moe_fabric and weight_format != "q1_cubes":
            raise ValueError("q1_moe_fabric requires weight_format=q1_cubes")
        self.q1_moe_fabric = bool(q1_moe_fabric)
        if q1_expert_rest_tol is not None and (
                not math.isfinite(float(q1_expert_rest_tol)) or float(q1_expert_rest_tol) < 0):
            raise ValueError("q1_expert_rest_tol must be finite and nonnegative")
        if not math.isfinite(float(q1_fixation_cov_thresh)) or not (0.0 <= float(q1_fixation_cov_thresh) <= 1.0):
            raise ValueError("q1_fixation_cov_thresh must be between 0.0 and 1.0")
        from src.stanok_contour import normalize_feedback_mode
        _fb_mode = normalize_feedback_mode(q1_graphify_feedback)
        if (
            q1_expert_relay
            or q1_expert_rest_tol is not None
            or q1_imprint_puzzle
            or float(q1_fixation_cov_thresh) < 1.0
            or _fb_mode != "off"
        ) and weight_format != "q1_cubes":
            raise ValueError(
                "q1_expert_relay, q1_expert_rest_tol, q1_imprint_puzzle, q1_fixation_cov_thresh, and q1_graphify_feedback require weight_format=q1_cubes"
            )
        self.q1_expert_relay = bool(q1_expert_relay)
        self.q1_expert_rest_tol = None if q1_expert_rest_tol is None else float(q1_expert_rest_tol)
        self.q1_expert_rest_min = max(1, int(q1_expert_rest_min))
        self.q1_imprint_puzzle = bool(q1_imprint_puzzle)
        self.q1_imprint_depths = tuple(int(x) for x in q1_imprint_depths)
        self.q1_fixation_cov_thresh = float(q1_fixation_cov_thresh)
        self.q1_graphify_feedback = _fb_mode if _fb_mode != "off" else False
        if speculation not in ("auto", "off", "lookup", "native", "q1") or mtp_head_budget_mib <= 0:
            raise ValueError("Invalid speculation mode or native head budget")
        if weight_format not in SUPPORTED_RUNTIME_WEIGHT_FORMATS:
            raise ValueError("Unsupported runtime weight format")
        if q1_planes is None:
            q1_planes = cube_root_bits if weight_format == "q1_cubes" else 4
        if not 1 <= int(q1_planes) <= (16 if weight_format == "q1_cubes" else 8):
            raise ValueError("q1_planes exceeds the representation depth (q1_cubes supports 16)")
        if cube_root_bits not in (2, 4, 8, 16):
            raise ValueError("cube_root_bits must be 2, 4, 8 or 16")
        if weight_format == "q1_cubes" and int(q1_planes) > cube_root_bits:
            raise ValueError("q1_planes cannot exceed cube_root_bits")
        if max_slot_bytes is not None:
            resolved_slot_bytes = int(max_slot_bytes)
        elif max_slot_mib is not None:
            resolved_slot_bytes = int(float(max_slot_mib) * MiB)
        else:
            resolved_slot_bytes = None
        if resolved_slot_bytes is not None and resolved_slot_bytes <= 0:
            raise ValueError("max_slot_mib / max_slot_bytes must be positive")
        if speculation == "native" and not enable_mtp:
            raise ValueError("Conflicting options: speculation='native' cannot be combined with enable_mtp=False")
        if speculation == "auto" and not enable_mtp:
            speculation = "off"
        if speculation == "off":
            enable_mtp = False
        self._lifecycle_lock = threading.RLock()
        self._closed = False
        self._diagnostics: dict[str, Any] = {}
        self.speculator = self._region_controller = None
        self.survivor_tracker = None
        self.stanok_contour = None
        self.probability_bus = None
        self.cold_warmup_scale = None
        self._q1_cubes_runner = None
        self.thought_anchor_enabled = bool(thought_anchor)
        self._session_thought_anchor = None
        self.enable_rssf_balance = bool(enable_rssf_balance)
        self.enable_token_ledger = bool(enable_token_ledger)
        self._token_ledger_dir = token_ledger_dir
        self.session_id = str(session_id or "default")
        self.token_ledger: Any = None
        self._last_ledger_recovery: dict[str, Any] = {
            "kind": "fresh",
            "matched_turn_index": -1,
            "disk_prefix_tokens": 0,
            "kv_reused_tokens": 0,
        }
        from src.rssf_dynamic_operators import GenerationBalanceTracker
        self.generation_balance = GenerationBalanceTracker() if self.enable_rssf_balance else None
        self.q1_prefill_verify = (os.environ.get("QUINTESSENTIA_PREFILL_VERIFY") == "1")
        self._prefill_verified = False
        self.last_layer_verification_report: Any = None
        self.enable_fds_monitor = (os.environ.get("QUINTESSENTIA_FDS_MONITOR") == "1")
        self.last_fds_monitor: Any = None
        self.moe_fast_draft = (os.environ.get("QUINTESSENTIA_MOE_FAST_DRAFT") == "1")
        self.moe_split_mass_threshold = float(os.environ.get("QUINTESSENTIA_MOE_SPLIT_MASS", "0.72"))
        self.last_moe_draft_stats: dict[str, Any] | None = None
        self.mtp_diagnosis: Any = None
        self._active_sampling: SamplingConfig | None = None
        self._sampling_rng: torch.Generator | None = None
        self.max_slot_bytes = resolved_slot_bytes
        self.q1_planes = int(q1_planes)
        self.q1_planes_loaded = int(q1_planes)
        self.q1_planes_requested = int(q1_planes)
        self.q1_lm_head_planes: int | None = (int(lm_head_planes) if lm_head_planes is not None else None)
        self.cube_root_bits = int(cube_root_bits)
        self.cube_relay = bool(cube_relay)
        from src.stanok_contour import load_cube_blueprint
        self.cube_blueprint, self.cube_expert_blueprint, bp_max_depth = load_cube_blueprint(
            cube_blueprint, expected_root_bits=self.cube_root_bits
        )
        if self.cube_blueprint and weight_format != "q1_cubes":
            raise ValueError("A cube blueprint requires weight_format=q1_cubes")
        if bp_max_depth > 0:
            self.q1_planes = max(self.q1_planes, bp_max_depth)
            self.q1_planes_loaded = self.q1_planes
        if self.q1_lm_head_planes is not None and not (1 <= self.q1_lm_head_planes <= 16):
            raise ValueError("lm_head_planes must be between 1 and 16")
        if int(min_q1_planes) > int(max_q1_planes):
            raise ValueError(f"Conflicting options: min_q1_planes ({min_q1_planes}) exceeds max_q1_planes ({max_q1_planes})")
        self.min_q1_planes = max(1, int(min_q1_planes))
        self.max_q1_planes = max(self.min_q1_planes, min(16, int(max_q1_planes)))
        self.q1_kl_target: float | None = (
            max(1e-4, float(q1_kl_target)) if (q1_kl_target is not None and float(q1_kl_target) > 0) else None
        )
        self.q1_kl_calibration: dict[str, Any] | None = None
        if self.max_q1_planes > self.cube_root_bits and weight_format == "q1_cubes":
            self.cube_root_bits = 16 if self.max_q1_planes > 8 else 8
        self.auto_fit_q1_planes = (
            bool(weight_format == "q1_cubes" and self.cube_blueprint is None)
            if auto_fit_q1_planes is None
            else bool(auto_fit_q1_planes)
        )
        self.q1_early_stop = bool(q1_early_stop)
        self.puzzle_overlay = bool(puzzle_overlay)
        self.puzzle_slice_ratio = float(puzzle_slice_ratio)
        self.root = find_quintessentia_root(quintessentia_root)
        # Historical spelling remains accepted by local experiments; it no
        # longer means that GPU startup waits for CPU work.
        if cpu_first is not None:
            progressive_start = bool(cpu_first)
        from .live_hud_beacon import LiveTelemetryBeacon
        self._hud_beacon = LiveTelemetryBeacon()
        use_direct_q1_cubes_gpu = bool(weight_format == "q1_cubes" and device != "cpu" and torch.cuda.is_available())
        if (progressive_start and not use_direct_q1_cubes_gpu) or device == "cpu":
            self._init_progressive(model_dir, vram_mode, enable_mtp, enable_vocab_pruner,
                                 max_drafts, verbose, max_context_tokens,
                                 prefill_chunk_tokens, allow_download, weight_format,
                                 prefill_wavefront, allow_gpu=device != "cpu")
            self._configure_general_stream(
                speculation,
                mtp_head_path,
                mtp_head_budget_mib,
                bool(prune_regions and self.profile.get("weight_format") != "q1_cubes"),
            )
            self._hud_beacon.publish_engine_ready(self)
            return
        from src.quintessentia_engine import PriorityRanker
        from src.quintessentia_integrated import QuintessentiaModel
        from src.catalog_bridge import ExistingCrossLayerCatalog
        from src.existing_hooks import ExistingForwardHookAdapter
        from src.lease_ack_bridge import ExistingRingAcknowledgementAdapter
        from src.upstream_bridge import NativeTierPolicy
        from .model_source import (
            PreadSafetensorsReader,
            open_model_source,
            resolve_model_dir,
        )

        if vram_mode not in VRAM_MODES:
            raise ValueError(
                f"vram_mode must be one of {VRAM_MODES} (got {vram_mode!r}); fixed `4gb`/`8gb` profiles were removed"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required to run QuintessentiaUnifiedEngine.")

        self.engine = None
        self.pread_reader = None
        self.native_policy = None
        self.device = torch.device("cuda:0")
        self.gpu_name = _safe_cuda_device_name(self.device)
        self.model_dir = resolve_model_dir(model_dir, self.root, allow_download=allow_download)
        self.model_id = self.model_dir.name
        self.model_source = open_model_source(self.model_dir)
        self.model_format = getattr(self.model_source, "kind", "hf") if self.model_source is not None else "quintessentia"

        from .gpu_memory import measure_gpu_memory
        self.memory_probe = measure_gpu_memory(self.device)
        free_b, total_b = self.memory_probe["free_bytes"], self.memory_probe["total_bytes"]
        self.total_vram_gib = round(total_b / GiB, 2)
        extra_plan_kw = {"max_slot_bytes": self.max_slot_bytes} if self.max_slot_bytes is not None else {}
        if weight_format in ("q1", "q1_cubes") or self.q1_planes != 4:
            extra_plan_kw["q1_planes"] = self.q1_planes
        if weight_format == "q1_cubes":
            extra_plan_kw["auto_fit_q1_planes"] = self.auto_fit_q1_planes
            extra_plan_kw["min_q1_planes"] = self.min_q1_planes
            extra_plan_kw["max_q1_planes"] = self.max_q1_planes
            if self.q1_lm_head_planes is not None:
                extra_plan_kw["lm_head_planes"] = self.q1_lm_head_planes
        self.profile, self.plan, has_mtp = plan_for_checkpoint(
            self.model_dir,
            mode=vram_mode,
            total_bytes=total_b,
            free_bytes=free_b,
            enable_mtp=enable_mtp,
            max_context_tokens=max_context_tokens,
            prefill_chunk_tokens=prefill_chunk_tokens,
            weight_format=weight_format,
            prefill_wavefront=prefill_wavefront,
            force_universal=(
                mtp_head_path is not None
                or speculation in ("native", "lookup", "q1")
                or self.max_slot_bytes is not None
                or self.puzzle_overlay
            ),
            **extra_plan_kw,
        )
        if self.profile.get("weight_format") == "q1_cubes":
            self.q1_planes = int(self.profile.get("q1_planes", self.q1_planes))
            self.q1_planes_loaded = int(self.q1_planes)
            self.q1_planes_requested = int(self.profile.get("q1_planes_requested", self.q1_planes_requested))
            self.q1_lm_head_planes = self.profile.get("q1_lm_head_planes")
            if self.q1_planes_loaded > self.cube_root_bits:
                self.cube_root_bits = 16 if self.q1_planes_loaded > 8 else 8
        self.fast_qwen = bool(self.profile["fast_qwen"])
        self.vram_mode = vram_mode
        self.prefill_chunk_tokens = self.plan.prefill_chunk_tokens
        self.prefill_wavefront = bool(prefill_wavefront)
        self._wavefront_windows: list[dict[str, Any]] = []
        num_layers = int(self.plan.layers_total)

        dll_path = self.root / "data" / "native" / "colibri_tier.dll"
        self.has_native_dll = dll_path.exists() and os.name == "nt"
        self.pread_reader = PreadSafetensorsReader(max_handles=8)

        t_boot0 = time.perf_counter()
        if verbose:
            p = self.plan
            layout = (
                f"all {p.layers_total} layers resident"
                if p.full_residency
                else f"{p.resident_layers}/{p.layers_total} resident + {p.ring_slots}-slot ring ({p.slot_bytes / MiB:.0f} MiB each)"
            )
            planes_tag = ""
            if self.profile.get("weight_format") == "q1_cubes":
                if self.profile.get("q1_planes_auto_halved"):
                    planes_tag = f" (k={self.q1_planes}, auto-halved from k={self.q1_planes_requested})"
                else:
                    planes_tag = f" (k={self.q1_planes})"
            print(
                f"[Quintessentia] GPU: {self.gpu_name} ({self.total_vram_gib} GiB, free {free_b / GiB:.2f} GiB) | "
                f"Mode: {vram_mode} | Backend: {self.profile['backend']}{planes_tag} | "
                f"Budget: {p.budget_bytes / GiB:.2f} GiB, reserve {p.reserve_bytes / GiB:.2f} GiB | "
                f"{layout} | Model: {self.model_id} ({self.model_format})",
                flush=True,
            )

        self.max_drafts = max(0, min(3, int(max_drafts)))
        self.gk = None
        self.snap_mgr = None
        self.captured = {}
        self.draft_vocab = None
        self.mtp_head = None
        self.mtp_vram_mib = 0.0
        self.enable_vocab_pruner = False
        self.anchor_schedule = {"resident_layers": [], "streamed_layers": []}

        if self.fast_qwen:
            from .kernels import GrandUnifiedKernels

            q4_cache = Path(os.environ.get("QUINTESSENTIA_CACHE_DIR") or (self.root / "data" / "q4-g64-cache"))
            if self.model_source is not None:
                use_cache_dir, use_manifest = str(q4_cache), None
            else:
                manifest = checkpoint_manifest_path(self.root)
                have = q4_cache.exists() and manifest.exists()
                use_cache_dir = str(q4_cache) if have else None
                use_manifest = str(manifest) if have else None
            self.gk = GrandUnifiedKernels(self.device)
            common = dict(
                pipeline_mode="triple_ring_prefetch",
                weight_format="q4",
                quantize_lm_head=True,
                q4_group_size=64,
                q4_cache_dir=use_cache_dir,
                checkpoint_manifest=use_manifest,
                model_source=self.model_source,
                weight_reader=self.pread_reader,
            )
            if self.plan.full_residency:
                self.engine = QuintessentiaModel(str(self.model_dir), vram_resident_layers=num_layers, **common)
                self.anchor_schedule = {"resident_layers": list(range(num_layers)), "streamed_layers": []}
            else:
                prio = None
                if self.model_source is None:
                    try:
                        prio = PriorityRanker(str(self.model_dir)).get_priority_summary()
                    except Exception:
                        prio = None
                resident_set = choose_resident_layers(self.plan.resident_layers, num_layers, prio)
                max_ram_layers = max(4, min(num_layers, 16))
                if self.has_native_dll:
                    try:
                        self.native_policy = NativeTierPolicy(
                            str(dll_path), num_layers=num_layers, capacity=max_ram_layers, mode="apply", decay_interval=16
                        )
                    except Exception:
                        self.native_policy = None
                self.engine = QuintessentiaModel(
                    str(self.model_dir),
                    vram_resident_layers=0,
                    max_ram_layers=max_ram_layers,
                    max_ram_bytes=_streaming_ram_budget_bytes(),
                    cache_policy="lru",
                    num_slots=self.plan.ring_slots,
                    control_mode="off",
                    native_policy=self.native_policy,
                    **common,
                )
                self.engine.tail_to_head_prefetch = True
                self.anchor_schedule = install_quintessentia_anchor_ring_schedule(self.engine, resident_set)
                if self.model_source is None:
                    catalog = ExistingCrossLayerCatalog(str(self.model_dir))
                    self.engine.trace_adapter = ExistingForwardHookAdapter(self.engine, catalog).install()
                    self.engine.ack_adapter = ExistingRingAcknowledgementAdapter(self.engine.pipeline).install()

            self.snap_mgr = HybridSpecSnapshotManager(self.engine.config, self.device, max_drafts=max(2, self.max_drafts))
            self.captured = install_quintessentia_multirow_unifications(
                self.engine,
                self.gk,
                snap_mgr=self.snap_mgr,
                enable_vocab_pruner=enable_vocab_pruner,
            )
            self.enable_vocab_pruner = enable_vocab_pruner
            self.mtp_enabled = bool(enable_mtp and has_mtp and self.plan.enable_mtp and self.max_drafts >= 1)
            if self.mtp_enabled:
                self.draft_vocab = QuintessentiaDraftVocab(self.engine.config.vocab_size, top_k=16000, device=self.device)
                seed_ids = self.engine.tokenizer(DEFAULT_DRAFT_SEED_CORPUS, add_special_tokens=False).input_ids
                self.draft_vocab.seed_from_corpus_tokens(seed_ids)
                self.mtp_head = QuintessentiaNativeMTPHead(self.engine, self.gk, self.draft_vocab)
                self.mtp_vram_mib = round(self.mtp_head.q4_vram_bytes() / MiB, 2)
        elif self.profile["weight_format"] == "q1_cubes":
            from src.binary_halving_q1 import attach_q1_cubes_to_engine

            self.engine = QuintessentiaModel(
                str(self.model_dir),
                pipeline_mode="sequential",
                vram_resident_layers=0,
                max_ram_layers=0,
                max_ram_bytes=0,
                cache_policy="lru",
                num_slots=1,
                weight_format="bf16",
                universal_quantization=False,
                quantize_lm_head=False,
                use_fused_q4_gemv=False,
                model_source=self.model_source,
                weight_reader=self.pread_reader,
                expert_cache_bytes=0,
                defer_q1_cube_head=True,
            )
            has_moe = bool(
                self.model_source is not None and getattr(self.model_source, "_expert_loader", None) is not None
            )
            layer_b_list = list(self.profile.get("q1_cubes_layer_bytes") or [])
            lm_head_b = int(self.profile.get("q1_cubes_lm_head_bytes", 0))
            if has_moe:
                from .cache_budget import plan_moe_cache_budget, read_host_cache_memory
                host_memory = read_host_cache_memory()
                cache_budget = plan_moe_cache_budget(
                    weight_budget_bytes=int(self.plan.budget_bytes),
                    lm_head_bytes=lm_head_b,
                    layer_bytes=layer_b_list,
                    host_budget_bytes=optional_cache_bytes(host_memory.optional_cache_bytes),
                    # Retain the existing additional expert/prefill safety reserve.
                    # This is a workspace reserve, not a ceiling on cache capacity.
                    extra_workspace_bytes=768 * MiB,
                )
                moe_gpu_bytes = cache_budget.gpu_expert_bytes
                moe_host_bytes = cache_budget.host_expert_bytes
                layer_host_bytes = cache_budget.host_layer_bytes
                resident = cache_budget.resident_layers
                self._moe_cache_budget = cache_budget.as_dict()
                self._host_cache_memory_probe = host_memory.as_dict()
            else:
                moe_gpu_bytes = 0
                resident = num_layers if self.plan.full_residency else int(self.plan.resident_layers)
                ram_budget = _streaming_ram_budget_bytes()
                if ram_budget is None:
                    ram_budget = 2048 * MiB
                layer_host_bytes = min(8192 * MiB, ram_budget)
                moe_host_bytes = 0
            is_v4_isolated = (self.q1_graphify_feedback == "mirror_scales")
            if not is_v4_isolated:
                from src.stanok_contour import StanokContainmentContour, UnifiedProbabilityBus
                if self.stanok_contour is None:
                    self.stanok_contour = StanokContainmentContour(
                        device=self.device, enabled=(self.device.type == "cuda")
                    )
                if self.probability_bus is None:
                    self.probability_bus = UnifiedProbabilityBus(self.stanok_contour)
            self._q1_cubes_runner = attach_q1_cubes_to_engine(
                self.engine,
                cubes_per_proj=self.q1_planes,
                root_bits=self.cube_root_bits,
                layer_proj_cubes=self.cube_blueprint,
                layer_expert_cubes=self.cube_expert_blueprint,
                enable_relay=False if is_v4_isolated else self.cube_relay,
                micro_agent_tol=self.q1_micro_agent_tol,
                moe_fabric=self.q1_moe_fabric,
                enable_expert_relay=self.q1_expert_relay,
                expert_rest_tol=self.q1_expert_rest_tol,
                expert_rest_min=self.q1_expert_rest_min,
                imprint_puzzle=self.q1_imprint_puzzle,
                imprint_depths=self.q1_imprint_depths,
                fixation_cov_thresh=self.q1_fixation_cov_thresh,
                stanok_contour=None if is_v4_isolated else self.stanok_contour,
                graphify_feedback=self.q1_graphify_feedback,
                mirror_v4_trunk=is_v4_isolated,
                lm_head_cubes=self.q1_lm_head_planes,
                resident_layers=resident,
                host_cache_bytes=layer_host_bytes,
                moe_gpu_cache_bytes=moe_gpu_bytes,
                moe_host_cache_bytes=moe_host_bytes,
            )
            if is_v4_isolated:
                from src.mirror_scales_v4 import MirrorColdWarmupScale, warmup_v4_cuda_kernels
                self.cold_warmup_scale = MirrorColdWarmupScale(
                    mode="plateau", min_layers_warm=2, plateau_confirm=2, max_warmup_seconds=6.0
                )
                self.cold_warmup_scale.run_warmup(
                    kernel_warmup_fn=lambda: warmup_v4_cuda_kernels(self.device),
                    layer_warmup_fn=self._q1_cubes_runner.warmup_resident_layer,
                    total_resident_layers=resident,
                )
            self.anchor_schedule = {
                "resident_layers": list(range(resident)),
                "streamed_layers": list(range(resident, num_layers)),
            }
            self.mtp_enabled = False
            self.enable_vocab_pruner = False
        else:
            sub_cubes = bool(getattr(self.plan, "sub_layer_cubes", False))
            sub_head = bool(getattr(self.plan, "streamed_lm_head", False))
            resident = num_layers if self.plan.full_residency else int(self.plan.resident_layers)
            expert_cache_bytes = max(0, int(self.plan.budget_bytes - self.plan.weights_bytes - 256 * MiB))
            self.engine = QuintessentiaModel(
                str(self.model_dir),
                pipeline_mode="triple_ring_prefetch",
                vram_resident_layers=resident,
                max_ram_layers=max(4, min(num_layers, 16)),
                max_ram_bytes=None if self.plan.full_residency else _streaming_ram_budget_bytes(),
                cache_policy="lru",
                num_slots=None if self.plan.full_residency else self.plan.ring_slots,
                weight_format=self.profile["weight_format"],
                universal_quantization=True,
                quantize_lm_head=False,
                use_fused_q4_gemv=False,
                model_source=self.model_source,
                weight_reader=self.pread_reader,
                expert_cache_bytes=expert_cache_bytes,
                sub_layer_cubes=sub_cubes,
                streamed_lm_head=sub_head,
                q1_slot_budget_bytes=self.plan.slot_bytes if (sub_cubes or sub_head) else None,
                q1_planes=self.q1_planes,
                q1_early_stop=self.q1_early_stop,
                puzzle_overlay=self.puzzle_overlay,
                puzzle_slice_ratio=self.puzzle_slice_ratio,
                puzzle_slot_budget_bytes=(
                    self.max_slot_bytes or (self.plan.slot_bytes if self.plan.slot_bytes > 0 else 16 * MiB)
                ) if self.puzzle_overlay else None,
            )
            self.anchor_schedule = {
                "resident_layers": list(range(resident)),
                "streamed_layers": list(range(resident, num_layers)),
            }
            self.mtp_enabled = False
            self.enable_vocab_pruner = False

        from .kv_offload import enable_zero_copy_gqa_sdpa
        enable_zero_copy_gqa_sdpa()
        self.kv_offload_enabled = True
        self._kv_disk_l3_store: Any = None
        self.session = QuintessentiaKVPrefixSession(disk_l3_store=self._get_kv_disk_l3_store())
        self._session_messages: list[dict[str, Any]] = []
        self._session_prompt_messages: list[dict[str, Any]] = []
        self._session_last_tool_calls: list[dict[str, Any]] = []
        self._session_tools_sig: str = ""
        self._idle_free_vram_bytes: int | None = None
        self.calibration: dict[str, Any] | None = None
        self.last_metrics: dict[str, Any] = {}
        self.generations_started = 0
        self.generations_cancelled = 0

        is_q1_cubes = self.profile.get("weight_format") == "q1_cubes"
        self._attach_unified_primary_components(
            allow_dynamic_memory=bool(not self.prefill_wavefront and not is_q1_cubes)
        )

        if self.fast_qwen:
            warm_ids = self.engine.tokenizer("Привет!", return_tensors="pt").input_ids[0].tolist()
            for _ in self._stream_token_ids(warm_ids, max_new_tokens=4, stop_on_eos=True, cached_prefix_len=0, past_kv=None):
                pass
            self.reset_session(clear_ledger=False)
        self._init_token_ledger()
        if self.q1_kl_target is not None and self.profile.get("weight_format") == "q1_cubes":
            try:
                self.q1_kl_calibration = self.calibrate_q1_planes_by_kl(
                    kl_target=self.q1_kl_target,
                    min_k=self.min_q1_planes,
                )
                if verbose and self.q1_kl_calibration.get("ok"):
                    print(
                        f"[Quintessentia] KL-calibrated Q1 depth: k={self.q1_kl_calibration['chosen_k']}/"
                        f"{self.q1_kl_calibration['reference_k']} (target KL<={self.q1_kl_target}, "
                        f"actual KL={self.q1_kl_calibration['chosen_kl']})",
                        flush=True,
                    )
            except Exception as exc:
                self.q1_kl_calibration = {"ok": False, "error": str(exc)}
                self._diagnostics["kl_calibration_error"] = str(exc)
                _warn_runtime_once("kl_calibration", f"Q1 KL calibration failed: {exc}")

        if not self.fast_qwen:
            self._configure_general_stream(
                speculation, mtp_head_path, mtp_head_budget_mib, bool(prune_regions and not is_q1_cubes)
            )

        self.boot_seconds = round(time.perf_counter() - t_boot0, 2)
        self.resident_vram_mib = round(torch.cuda.memory_allocated(self.device) / MiB, 2)
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                _fb, _ = torch.cuda.mem_get_info(self.device)
                _alloc = int(torch.cuda.memory_allocated(self.device))
                _pending = max(0, int(getattr(self.plan, "weights_bytes", 0) or 0) - _alloc)
                self._idle_free_vram_bytes = max(
                    0, int(_fb) + max(0, int(torch.cuda.memory_reserved(self.device)) - _alloc) - _pending
                )
            except Exception as exc:
                self._diagnostics["idle_vram_probe_error"] = str(exc)
                _warn_runtime_once("idle_vram_probe", f"Idle VRAM probe failed: {exc}")
        if verbose:
            ec = self.expert_cache_stats()
            if ec is not None and ec.get("slots", 0) > 0:
                ec_str = f", ExpertCache: {ec['slots']} slots ({ec['arena_mib']} MiB)"
            elif ec is not None and "total_model_experts" in ec:
                ec_str = f", Q1MoECache: L1/L2 ({ec['total_model_experts']} experts)"
            else:
                ec_str = ""
            mtp_str = "off"
            fast_vocab_str = str(self.enable_vocab_pruner)
            if self.mtp_enabled:
                nat = getattr(self.speculator, "native", None) if self.speculator is not None else None
                if nat is not None:
                    qtag = f" Q1-k{nat.q1_planes}" if getattr(nat, "q1_compressed", False) else ""
                    mtp_str = f"on ({nat.device.type}, {nat.weight_bytes / MiB:.0f} MiB{qtag})"
                    if getattr(nat, "fast_vocab_enabled", False):
                        fv_k = (len(getattr(nat, "_shortlist_ids", ())) or 16384) // 1024
                        fast_vocab_str = f"True (MTP {fv_k}k shortlist)"
                else:
                    mtp_str = "on"
            print(
                f"[Quintessentia] Ready in {self.boot_seconds}s | Resident VRAM: {self.resident_vram_mib} MiB "
                f"(backend {self.profile['backend']}, MTP: {mtp_str}, "
                f"FastVocab: {fast_vocab_str}{ec_str})",
                flush=True,
            )
            if self.mtp_diagnosis is not None:
                print(self.mtp_diagnosis.summary_line(), flush=True)

        if getattr(self, "_hud_beacon", None) is not None:
            self._hud_beacon.publish_engine_ready(self)

    def _attach_unified_primary_components(self, *, allow_dynamic_memory: bool = True) -> None:
        """Attach the Unified Primary Engine mechanisms by default (A->B->C(0)->A + Survivor Tracker)."""
        eng = self.engine
        if eng is None:
            return
        src = getattr(eng, "model_source", None)
        exp_cache = getattr(src, "_expert_loader", None) if src is not None else None
        moe_q1_q2 = bool(exp_cache is not None and getattr(exp_cache, "bits", None) in (1, 2))
        if allow_dynamic_memory and not moe_q1_q2 and not getattr(self, "puzzle_overlay", False):
            prog = getattr(eng, "progressive", None)
            if prog is not None and not prog.complete:
                if prog.gpu_enabled:
                    try:
                        eng.enable_unified_memory(_auto_unified=True, gpu_budget_bytes=0, host_cache_bytes=64 * MiB)
                    except ValueError:
                        pass
            elif (
                not getattr(self.plan, "full_residency", False)
                and not getattr(self.plan, "sub_layer_cubes", False)
                and getattr(getattr(eng, "pipeline", None), "num_slots", 0) == 3
            ):
                try:
                    eng.enable_unified_memory(_auto_unified=True, gpu_budget_bytes=0, host_cache_bytes=64 * MiB)
                except ValueError:
                    pass
        if self.survivor_tracker is None:
            from src.survivor_probability_path import SurvivorProbabilityTracker
            self.survivor_tracker = SurvivorProbabilityTracker(
                eng,
                draft_vocab=self.draft_vocab,
                mirror_mode=(self.q1_graphify_feedback == "mirror_scales"),
            )
            eng.survivor_tracker = self.survivor_tracker
        if self.q1_graphify_feedback == "mirror_scales":
            # V4 Isolated Mirror Scales: NO UnifiedProbabilityBus, NO StanokContainmentContour coupling!
            eng.stanok_contour = None
            eng.probability_bus = None
            return
        from src.stanok_contour import StanokContainmentContour, UnifiedProbabilityBus
        if self.stanok_contour is None:
            dev = getattr(eng, "device", self.device)
            self.stanok_contour = StanokContainmentContour(
                device=dev, enabled=(torch.device(dev).type == "cuda")
            )
        if self.probability_bus is None:
            self.probability_bus = UnifiedProbabilityBus(self.stanok_contour)
        imprint_ov = None
        q1_runner = getattr(self, "_q1_cubes_runner", None)
        if q1_runner is not None and getattr(q1_runner, "moe_cache", None) is not None:
            imprint_ov = getattr(q1_runner.moe_cache, "_imprint_overlay", None)
        self.probability_bus.bind(
            survivor_tracker=self.survivor_tracker,
            route_exclusion=self._region_controller,
            imprint_overlay=imprint_ov,
        )
        eng.stanok_contour = self.stanok_contour
        eng.probability_bus = self.probability_bus

    def _configure_general_stream(self, mode, head_path, head_budget_mib, prune_regions):
        try:
            if prune_regions:
                from src.route_exclusion import RouteExclusion
                self._region_controller = RouteExclusion(self.engine)
                self.engine.route_exclusion = self._region_controller
                if self.probability_bus is not None:
                    self.probability_bus.bind(route_exclusion=self._region_controller)
            from src.mtp_diagnostics import diagnose_checkpoint_mtp
            ec_now = self.expert_cache_stats()
            alloc_vram_now = (
                int(torch.cuda.memory_allocated(self.device))
                if (self.device.type == "cuda" and torch.cuda.is_available())
                else 0
            )
            self.mtp_diagnosis = diagnose_checkpoint_mtp(
                self.model_source or self.model_dir,
                config=getattr(self.engine, "config", None),
                device_type=self.device.type,
                weight_format=str(self.profile.get("weight_format") or "bf16"),
                q1_planes=int(self.q1_planes or 5),
                trunk_vram_bytes=int(getattr(self.plan, "weights_bytes", 0) or 0),
                already_allocated_vram_bytes=alloc_vram_now,
                vram_reserve_bytes=int(getattr(self.plan, "reserve_bytes", 1024 * MiB) or (1024 * MiB)),
                full_residency=bool(getattr(self.plan, "full_residency", False)),
                is_moe=(ec_now is not None),
                external_head_path=head_path,
                head_budget_bytes=int(head_budget_mib) * MiB,
                user_enable_mtp=bool(getattr(self, "_requested_native_mtp", True)),
                user_speculation=str(mode),
            )
            explicit_non_mtp = mode in ("lookup", "q1")
            want_speculator = bool(
                mode != "off"
                and self.max_drafts
                and (self.mtp_diagnosis.auto_enable_mtp or explicit_non_mtp or mode == "native")
            )
            if want_speculator:
                from src.general_speculation import GeneralSpeculation
                self.speculator = GeneralSpeculation(
                    self,
                    mode,
                    head_path,
                    head_budget_mib*MiB,
                    mirror_mode=(self.q1_graphify_feedback == "mirror_scales"),
                )
                self.mtp_enabled = self.speculator.native is not None
            else:
                self.speculator = None
                self.mtp_enabled = False
            if (
                self.profile.get("weight_format") == "q1_cubes"
                and self.device.type == "cuda"
                and self.engine is not None
            ):
                snap_slots = max(3, int(self.max_drafts or 0)) if self.speculator is not None else 0
                self.snap_mgr = install_q1_qwen35_fast_decode_unifications(
                    self.engine,
                    max_drafts=snap_slots,
                    full_residency=bool(getattr(self.plan, "full_residency", False)),
                )
        except BaseException:
            self.close()
            raise

    def _init_progressive(self, model_dir, mode, enable_mtp, enable_vocab_pruner,
                        max_drafts, verbose, max_context, prefill_chunk,
                        allow_download, weight_format, prefill_wavefront, allow_gpu=True):
        from .model_source import (PreadSafetensorsReader, open_model_source,
                                   resolve_model_dir, runtime_profile, load_runtime_config)
        from src.quintessentia_integrated import QuintessentiaModel
        if mode not in VRAM_MODES:
            raise ValueError(f"vram_mode must be one of {VRAM_MODES}")
        if weight_format not in SUPPORTED_RUNTIME_WEIGHT_FORMATS:
            raise ValueError("Unsupported runtime weight format")
        self.engine = self.pread_reader = self.model_source = self.native_policy = None
        self.device = torch.device("cpu")
        self.gpu_name = "preparing in parallel" if allow_gpu and torch.cuda.is_available() else "NONE"
        self.total_vram_gib = 0.0
        self.model_dir = resolve_model_dir(model_dir, self.root, allow_download=allow_download)
        self.model_id = self.model_dir.name
        self.model_source = open_model_source(self.model_dir)
        self.model_format = getattr(self.model_source, "kind", "quintessentia")
        self.profile = runtime_profile(self.model_dir)
        fmt = ("q4" if self.profile["fast_qwen"] else "q6") if weight_format == "auto" else weight_format
        self.profile = dict(
            self.profile,
            fast_qwen=False,
            backend="unified-q1-cubes-cpu" if fmt == "q1_cubes" else "progressive-hf",
            weight_format=fmt,
        )
        if fmt in ("q1", "q1_cubes"):
            self.profile["q1_planes"] = self.q1_planes
        config = load_runtime_config(self.model_dir)
        layers = int(getattr(config, "num_hidden_layers", 0) or getattr(config, "n_layer", 0)
                     or getattr(config, "n_layers", 0))
        self.vram_mode = mode
        self.prefill_chunk_tokens = int(prefill_chunk or 512)
        context = int(max_context or 8192)
        if context < 1 or self.prefill_chunk_tokens < 1:
            raise ValueError("Context and prefill chunk must be positive")
        self.plan = VRAMPlan(mode, 0, 0, 0, 0, layers, 0, 3, 0, False, False,
                             self.prefill_chunk_tokens, context, 0)
        self.fast_qwen = False
        self.prefill_wavefront = bool(prefill_wavefront)
        self._wavefront_windows = []
        self.max_drafts = max(0, min(3, int(max_drafts)))
        self.gk = self.snap_mgr = self.draft_vocab = self.mtp_head = None
        self.captured = {}
        self.mtp_enabled = False
        self.mtp_vram_mib = 0.0
        self.enable_vocab_pruner = False
        self._requested_native_mtp = bool(enable_mtp)
        self.has_native_dll = False
        self.anchor_schedule = {"resident_layers": [], "streamed_layers": list(range(layers))}
        self.pread_reader = PreadSafetensorsReader(max_handles=8)
        from .kv_offload import enable_zero_copy_gqa_sdpa
        enable_zero_copy_gqa_sdpa()
        self.kv_offload_enabled = True
        self._kv_disk_l3_store = None
        self.session = QuintessentiaKVPrefixSession(disk_l3_store=self._get_kv_disk_l3_store())
        self._session_messages = []
        self._session_prompt_messages = []
        self._session_last_tool_calls = []
        self._session_tools_sig = ""
        self._idle_free_vram_bytes = None
        self.calibration = None
        self.last_metrics = {}
        self.generations_started = self.generations_cancelled = 0

        def prepare_gpu_plan(initializing_engine):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for progressive GPU takeover")
            gpu = torch.device("cuda:0")
            from .gpu_memory import measure_gpu_memory
            self.memory_probe = measure_gpu_memory(gpu)
            free, total = self.memory_probe["free_bytes"], self.memory_probe["total_bytes"]
            extra_plan_kw = {"max_slot_bytes": self.max_slot_bytes} if self.max_slot_bytes is not None else {}
            q1_p = getattr(self, "q1_planes", 4)
            if fmt in ("q1", "q1_cubes") or q1_p != 4:
                extra_plan_kw["q1_planes"] = q1_p
            _, plan, _ = plan_for_checkpoint(
                self.model_dir, mode=mode, total_bytes=total, free_bytes=free,
                enable_mtp=False, max_context_tokens=context,
                prefill_chunk_tokens=self.prefill_chunk_tokens, weight_format=fmt,
                prefill_wavefront=prefill_wavefront, force_universal=True,
                projection_metadata=initializing_engine.weight_manager.quantized_projections,
                **extra_plan_kw)
            self.plan = plan
            self.gpu_name = _safe_cuda_device_name(gpu)
            self.total_vram_gib = round(total / GiB, 2)
            self.anchor_schedule = {"resident_layers": list(range(plan.resident_layers)),
                                    "streamed_layers": list(range(plan.resident_layers, layers))}
            return plan

        boot = time.perf_counter()
        try:
            if fmt == "q1_cubes":
                from src.binary_halving_q1 import attach_q1_cubes_to_engine

                self.engine = QuintessentiaModel(
                    str(self.model_dir),
                    device=torch.device("cpu"),
                    pipeline_mode="sequential",
                    vram_resident_layers=0,
                    max_ram_layers=0,
                    max_ram_bytes=0,
                    cache_policy="lru",
                    num_slots=1,
                    weight_format="bf16",
                    universal_quantization=False,
                    use_fused_q4_gemv=False,
                    model_source=self.model_source,
                    weight_reader=self.pread_reader,
                    cpu_first_plan=None,
                    expert_cache_bytes=0,
                    progressive_gpu=False,
                )
                ram_b = _streaming_ram_budget_bytes()
                if ram_b is None:
                    ram_b = 512 * MiB
                is_v4_isolated = (self.q1_graphify_feedback == "mirror_scales")
                if not is_v4_isolated:
                    from src.stanok_contour import StanokContainmentContour, UnifiedProbabilityBus
                    if self.stanok_contour is None:
                        self.stanok_contour = StanokContainmentContour(device=torch.device("cpu"), enabled=False)
                    if self.probability_bus is None:
                        self.probability_bus = UnifiedProbabilityBus(self.stanok_contour)
                self._q1_cubes_runner = attach_q1_cubes_to_engine(
                    self.engine,
                    cubes_per_proj=self.q1_planes,
                    root_bits=self.cube_root_bits,
                    layer_proj_cubes=self.cube_blueprint,
                    layer_expert_cubes=self.cube_expert_blueprint,
                    enable_relay=False if is_v4_isolated else self.cube_relay,
                    micro_agent_tol=self.q1_micro_agent_tol,
                    moe_fabric=self.q1_moe_fabric,
                    enable_expert_relay=self.q1_expert_relay,
                    expert_rest_tol=self.q1_expert_rest_tol,
                    expert_rest_min=self.q1_expert_rest_min,
                    imprint_puzzle=self.q1_imprint_puzzle,
                    imprint_depths=self.q1_imprint_depths,
                    fixation_cov_thresh=self.q1_fixation_cov_thresh,
                    stanok_contour=None if is_v4_isolated else self.stanok_contour,
                    graphify_feedback=self.q1_graphify_feedback,
                    mirror_v4_trunk=is_v4_isolated,
                    lm_head_cubes=self.q1_lm_head_planes,
                    resident_layers=0,
                    host_cache_bytes=min(512 * MiB, ram_b // 3),
                    moe_gpu_cache_bytes=0,
                    moe_host_cache_bytes=min(1024 * MiB, ram_b - min(512 * MiB, ram_b // 3)),
                )
                self._attach_unified_primary_components(allow_dynamic_memory=False)
            else:
                direct_cpu_puzzle = bool(self.puzzle_overlay and not allow_gpu)
                self.engine = QuintessentiaModel(
                    str(self.model_dir), device=torch.device("cpu"),
                    vram_resident_layers=layers if direct_cpu_puzzle else 0,
                    max_ram_layers=max(4, min(max(1, layers), 16)),
                    max_ram_bytes=_streaming_ram_budget_bytes(), cache_policy="lru",
                    num_slots=1 if direct_cpu_puzzle else 3,
                    weight_format=fmt, universal_quantization=True,
                    use_fused_q4_gemv=False, model_source=self.model_source,
                    weight_reader=self.pread_reader,
                    cpu_first_plan=None if direct_cpu_puzzle else prepare_gpu_plan,
                    expert_cache_bytes=64*MiB, progressive_gpu=allow_gpu,
                    q1_planes=self.q1_planes, q1_early_stop=self.q1_early_stop,
                    puzzle_overlay=self.puzzle_overlay, puzzle_slice_ratio=self.puzzle_slice_ratio,
                    puzzle_slot_budget_bytes=self.max_slot_bytes)
                self._attach_unified_primary_components(allow_dynamic_memory=bool(allow_gpu and not prefill_wavefront))
        except BaseException:
            self.close()
            raise
        self._init_token_ledger()
        if self.q1_kl_target is not None and self.profile.get("weight_format") == "q1_cubes":
            try:
                self.q1_kl_calibration = self.calibrate_q1_planes_by_kl(
                    kl_target=self.q1_kl_target,
                    min_k=self.min_q1_planes,
                )
                if verbose and self.q1_kl_calibration.get("ok"):
                    print(
                        f"[Quintessentia] KL-calibrated Q1 depth: k={self.q1_kl_calibration['chosen_k']}/"
                        f"{self.q1_kl_calibration['reference_k']} (target KL<={self.q1_kl_target}, "
                        f"actual KL={self.q1_kl_calibration['chosen_kl']})",
                        flush=True,
                    )
            except Exception as exc:
                self.q1_kl_calibration = {"ok": False, "error": str(exc)}
                self._diagnostics["kl_calibration_error"] = str(exc)
                _warn_runtime_once("kl_calibration_prog", f"Q1 KL calibration failed: {exc}")
        self.boot_seconds = round(time.perf_counter() - boot, 2)
        metric_device = self._gpu_metric_device()
        self.resident_vram_mib = round(torch.cuda.memory_allocated(metric_device)/MiB, 2) if metric_device is not None else 0.0
        if metric_device is not None and torch.cuda.is_available():
            try:
                from .runtime_config import _query_physical_avail_vram
                q_avail, _ = _query_physical_avail_vram(metric_device, self.plan)
                if q_avail is not None:
                    self._idle_free_vram_bytes = q_avail
            except Exception as exc:
                self._diagnostics["idle_vram_probe_error"] = str(exc)
                _warn_runtime_once("idle_vram_probe_prog", f"Idle VRAM probe failed: {exc}")
        if verbose:
            policy = "Common CPU/GPU start" if getattr(self.engine.progressive, "gpu_enabled", False) else "CPU streaming"
            print(f"[Quintessentia] {policy} | {self.model_id} ({fmt}); work follows device readiness", flush=True)

    @property
    def tokenizer(self):
        return self.engine.tokenizer

    def expert_cache_stats(self) -> dict[str, Any] | None:
        q1_runner = getattr(self, "_q1_cubes_runner", None)
        if q1_runner is not None and q1_runner.moe_cache is not None:
            return q1_runner.moe_cache.stats()
        src = getattr(self, "model_source", None)
        if src is not None and hasattr(src, "expert_cache_stats"):
            return src.expert_cache_stats()
        return None

    # ------------------------------------------------------------------ state management

    def _gpu_metric_device(self):
        if self.engine.device.type == "cuda":
            return self.engine.device
        progressive = getattr(self.engine, "progressive", None)
        return (progressive.gpu if progressive is not None and progressive.gpu_enabled and progressive.error is None
                and progressive.plan is not None else None)

    def _sync_compute(self):
        self.device = self.engine.device
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _reset_compute_peaks(self):
        self.device = self.engine.device
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def _release_transient_state(self) -> None:
        """Drops per-generation tensors (MTP cache, captured hidden states, snapshots) and returns VRAM."""
        if self.mtp_head is not None:
            self.mtp_head.reset_cache()
        if self.speculator is not None:
            self.speculator.reset()
        if self.snap_mgr is not None:
            self.snap_mgr.active_capture = False
        if self.captured:
            self.captured.pop("post_norm", None)
        q1_runner = getattr(self, "_q1_cubes_runner", None)
        if q1_runner is not None and hasattr(q1_runner, "clear_mirror_anchors"):
            q1_runner.clear_mirror_anchors()
        gc.collect()
        pool = getattr(self, "_host_memory_pool", None) or active_pool()
        if pool is not None:
            try:
                pool.reclaim()
            except Exception:
                pass
        if self.engine is not None and self.engine.device.type == "cuda":
            torch.cuda.empty_cache()
            from .kv_offload import empty_host_pinned_cache
            empty_host_pinned_cache()
            try:
                from .runtime_config import _query_physical_avail_vram
                q_avail, _ = _query_physical_avail_vram(self.engine.device, getattr(self, "plan", None))
                if q_avail is not None:
                    self._idle_free_vram_bytes = q_avail
            except Exception:
                pass

    def _attach_feedback(self, feedback):
        """The engine owns one request. Reset forecasts even on error, cancellation and compaction."""
        self._turn_feedback = feedback
        runner = getattr(self, "_q1_cubes_runner", None)
        if runner is not None:
            runner.execution_feedback = feedback
            overlay = getattr(getattr(runner, "moe_cache", None), "_imprint_overlay", None)
            if overlay is not None and hasattr(overlay, "set_execution_feedback"):
                overlay.set_execution_feedback(feedback)

    @staticmethod
    def _prefill_forecast_available(physical, driver, device):
        """Compare like-for-like free bytes for the optional drain forecast.

        The physical estimator already includes a cap for context, pending
        weights, and allocator reuse. A raw driver sample by itself treats
        idle blocks held by this same allocator as if another process owned
        them. Inactive split blocks cannot be returned to the driver yet,
        but they can serve this allocator again for repeated tensor shapes.
        Exclude all still-active bytes (including pending stream frees).
        This is a trend signal only, never a grant for a new allocation.
        """
        if driver is None or driver >= physical:
            return physical
        try:
            stats = torch.cuda.memory_stats(device)
            reserved = int(stats["reserved_bytes.all.current"])
            active = int(stats["active_bytes.all.current"])
        except (RuntimeError, KeyError, AttributeError, TypeError, ValueError):
            return driver
        return min(physical, driver + max(0, reserved - active))

    def _effective_prefill_chunk(self, remaining_tokens: int) -> int:
        """Adapts the prefill chunk size via calibrated workspace need + RSSF EC/FDS/8-force balance."""
        base = max(1, min(int(self.prefill_chunk_tokens), getattr(self, "_kv_chunk_cap", self.prefill_chunk_tokens)))
        history = getattr(self, "_develop_history", None)
        if history is not None:
            base = history.limit_prefill(base)
        prior = getattr(self, "_turn_feedback", None)
        keep_observing = prior is not None and prior.mode != "off" and prior.prefill.previous is not None
        if (remaining_tokens <= 128 and not keep_observing) or self.engine is None or getattr(self.engine, "device", None) is None:
            return base
        gpu_dev = self._gpu_metric_device()
        is_cuda = bool(gpu_dev is not None and gpu_dev.type == "cuda" and torch.cuda.is_available())
        try:
            advised = base
            free_b: int
            total_b: int
            sec_free_b: int | None = None
            if is_cuda:
                from .runtime_config import _query_physical_avail_vram
                cuda_free_b, total_b = torch.cuda.mem_get_info(gpu_dev)
                phys_free_b, phys_total_b = _query_physical_avail_vram(gpu_dev, getattr(self, "plan", None))
                free_b = int(phys_free_b if phys_free_b is not None else cuda_free_b)
                if phys_total_b and phys_total_b > 0:
                    total_b = int(phys_total_b)
                sec_free_b = int(cuda_free_b)
                cal = getattr(self, "calibration", None)
                if isinstance(cal, dict) and cal.get("ok") and isinstance(cal.get("chunk_workspace_mib"), (int, float)):
                    # Keep full calibrated chunk whenever physical free VRAM covers measured workspace + safety guard.
                    ws_b = max(64 * MiB, int(float(cal["chunk_workspace_mib"]) * MiB))
                    need_full = int(ws_b * 1.5) + 96 * MiB
                    need_half = int(ws_b * 0.9) + 64 * MiB
                    if free_b < need_half:
                        advised = min(base, 128)
                    elif free_b < need_full:
                        advised = min(base, 256)
                else:
                    if free_b < 256 * MiB:
                        advised = min(base, 128)
                    elif free_b < 512 * MiB:
                        advised = min(base, 256)
            else:
                import psutil
                vm = psutil.virtual_memory()
                free_b, total_b = int(vm.available), int(vm.total)
            # Overlay scale-invariant EC Volterra + FDS T_end + 8-force balance (GPU & CPU alike!)
            gb = getattr(self, "generation_balance", None)
            if gb is not None and total_b > 0:
                reserve_b = max(192 * MiB, int(total_b * 0.05))
                rssf_chunk, _bal, _ec = gb.advise_prefill_chunk(
                    base_chunk=advised,
                    remaining_tokens=remaining_tokens,
                    free_bytes=free_b,
                    total_bytes=total_b,
                    reserve_bytes=reserve_b,
                    secondary_free_bytes=sec_free_b,
                )
                advised = min(advised, max(128, rssf_chunk))
            feedback = getattr(self, "_turn_feedback", None)
            if feedback is not None and total_b > 0:
                # Preserve every independently established ceiling, including
                # EC/FDS. A pressure forecast must never relax a physical guard.
                free = (self._prefill_forecast_available(free_b, sec_free_b, gpu_dev)
                        if is_cuda else free_b)
                stride = 4 if (getattr(self, "prefill_wavefront", False) and is_cuda
                               and getattr(self, "_develop_history", None) is None) else 1
                return feedback.prefill.advise(
                    limit=advised, remaining=remaining_tokens, available=free,
                    reserve=max(192 * MiB, int(total_b * 0.05)), stride=stride,
                    resident_bytes=getattr(getattr(self, "_q1_cubes_runner", None), "resident_bytes", None),
                    sensor="cuda" if is_cuda else "host")
            return advised
        except Exception:
            # A missing sensor breaks the trajectory. Never fall through to
            # a larger chunk if an earlier guard has already reduced it.
            if getattr(self, "_turn_feedback", None) is not None:
                self._turn_feedback.prefill.sensor_gap()
            return advised

    def _abort_cleanup(self, *, preserve_session: bool = False) -> None:
        """Restores a clean engine after a cancelled or failed generation (no VRAM or busy ring slot may stay behind)."""
        if not preserve_session:
            self._session_router_evidence = None
            self._session_thought_anchor = None
            self.session.reset()
            self._session_messages.clear()
            self._session_prompt_messages.clear()
            self._session_last_tool_calls.clear()
            self._session_tools_sig = ""
        eng = self.engine
        if eng is not None:
            if hasattr(eng, "reset_after_cancel"):
                eng.reset_after_cancel()
            elif getattr(eng, "active_slot_per_layer", None):
                for i, slot in enumerate(eng.active_slot_per_layer):
                    if slot is not None:
                        try:
                            eng.pipeline.release_slot_after_compute(slot)
                        except Exception:
                            pass
                        eng.active_slot_per_layer[i] = None
            if hasattr(eng, "_anchor_ring_reset"):
                eng._anchor_ring_reset()
        q1_runner = getattr(self, "_q1_cubes_runner", None)
        if q1_runner is not None and hasattr(q1_runner, "reset_after_abort"):
            try:
                q1_runner.reset_after_abort()
            except Exception:
                pass
        self._release_transient_state()

    def enable_unified_memory(self, **kwargs):
        """Configure or override the unified working-memory arena before generation starts."""
        if self.generations_started:
            raise ValueError('Enable unified memory before generation')
        return self.engine.enable_unified_memory(**kwargs)

    def _init_token_ledger(self) -> None:
        if not getattr(self, "enable_token_ledger", True):
            self.token_ledger = None
            return
        try:
            tok = self.tokenizer
        except Exception:
            tok = None
        if tok is None:
            self.token_ledger = None
            return
        from .token_ledger import DiskTokenLedger, compute_tokenizer_fingerprint

        env_ledger_dir = (os.environ.get("QUINTESSENTIA_TOKEN_LEDGER_DIR") or "").strip()
        base_dir = (
            Path(self._token_ledger_dir)
            if getattr(self, "_token_ledger_dir", None) is not None
            else (Path(env_ledger_dir) if env_ledger_dir else (self.root / "sessions"))
        )
        max_ctx = int(getattr(getattr(self, "plan", None), "max_context_tokens", 0) or 0) or None
        self.token_ledger = DiskTokenLedger(
            storage_dir=base_dir,
            model_id=getattr(self, "model_id", "model"),
            tokenizer_fingerprint=compute_tokenizer_fingerprint(tok),
            session_id=getattr(self, "session_id", "default"),
            enabled=True,
            max_active_tokens=max_ctx,
        )

    def _get_kv_disk_l3_store(self) -> Any:
        from .kv_disk_l3 import TempDiskKVL3Store, is_kv_disk_l3_enabled
        if not is_kv_disk_l3_enabled():
            return None
        store = getattr(self, "_kv_disk_l3_store", None)
        if store is None:
            store = TempDiskKVL3Store(enabled=True)
            self._kv_disk_l3_store = store
            if getattr(self, "session", None) is not None:
                self.session.disk_l3_store = store
        return store

    def _discard_paused_turn(self):
        paused = getattr(self, "_paused_turn", None)
        self._paused_turn = None
        if paused is not None:
            paused.discard()

    def can_resume_turn(self, key, messages, enable_thinking, tools, tool_choice, owner=""):
        from .paused_turn import request_digest
        paused = getattr(self, "_paused_turn", None)
        return paused is not None and paused.matches(
            key, request_digest(messages, enable_thinking, tools, tool_choice, owner))

    def _park_interruption(self, point, key, request, prompt, generated, *, feedback=None):
        from .paused_turn import PausedTurn
        paused = PausedTurn(hashlib.sha256(key.encode()).digest(), request, list(prompt), list(generated),
                            bool(getattr(self, "_last_prompt_opened_think", False)),
                            bool(getattr(self, "_last_prompt_chatml_think", False)),
                            recovery=dict(getattr(self, "_last_ledger_recovery", {}) or {}))
        self._discard_paused_turn()
        self._paused_turn = paused
        ids = paused.prompt + paused.generated
        try:
            past, cursor = point.take(ids)
            if past is None or getattr(self, "fast_qwen", False):
                return
            cache = QuintessentiaKVPrefixSession(disk_l3_store=self._get_kv_disk_l3_store())
            paused.cache = cache
            # Park only verified backbone inputs. The last sampled token
            # belongs to the next forward, never to a speculative MTP draft.
            cache.record_turn_end(config=self.engine.config, all_ids_full=ids[:cursor],
                                  past_key_values=past, last_fed_h_post=None, engine=self.engine,
                                  mtp_head=None, captured={}, consumed_tokens=cursor,
                                  chatml_think_format=paused.chatml)
            if not cache.parked_backbone or cache.tainted:
                paused.discard()
            elif feedback is not None and feedback.mode == "active":
                # Only completed prompt inputs. A verified draft, a guess or
                # the current forecast policy is never a prefix observation.
                paused.router_evidence = feedback.prompt.snapshot(prompt[:cursor])
        except Exception as exc:
            # A failed optional park must not mask cancellation or keep a
            # partially written cache. Token-only resume is still safe.
            paused.discard()
            _warn_runtime_once("pause_park", f"Token-only pause ({type(exc).__name__})")

    def _drop_gateway_prefix(self) -> None:
        state = getattr(self, "_gateway_prefix", None)
        self._gateway_prefix = None
        if state is not None:
            _, fields = state
            fields["session"].reset()
            if fields["_paused_turn"] is not None:
                fields["_paused_turn"].discard()

    @contextlib.contextmanager
    def gateway_session(self, scope: str, *, cache: bool):
        """One volatile gateway prefix, separate from the Desktop chat and its disk ledger.

        Hold the generation coordinator throughout, including the final generator.close().
        Only the local gateway creates the process nonce. Every request still needs its
        own history and passes the normal prompt, tool and token-prefix checks.
        """
        saved = getattr(self, "_gateway_prefix", None)
        if saved is not None and (not cache or saved[0] != scope):
            self._drop_gateway_prefix()
            saved = None
        remote = saved[1] if saved is not None else {
            "session": QuintessentiaKVPrefixSession(disk_l3_store=getattr(self, "_kv_disk_l3_store", None)),
            "_session_messages": [], "_session_prompt_messages": [], "_session_last_tool_calls": [],
            "_session_tools_sig": "", "_session_thought_anchor": None, "_session_router_evidence": None,
            "_paused_turn": None, "_last_ledger_recovery": {}, "token_ledger": None,
        }
        local = {key: getattr(self, key, None) for key in remote}
        self._gateway_prefix = None
        self.__dict__.update(remote)
        try:
            yield
        finally:
            try:
                if cache and (self.session.parked_backbone is not None or self._paused_turn is not None):
                    self._gateway_prefix = (scope, {key: getattr(self, key) for key in remote})
                else:
                    self.session.reset()
                    self._discard_paused_turn()
            finally:
                self.__dict__.update(local)

    def reset_session(self, *, clear_ledger: bool = True) -> None:
        self._drop_gateway_prefix()
        self._discard_paused_turn()
        self._session_router_evidence = None
        self.session.reset()
        self._session_messages.clear()
        self._session_prompt_messages.clear()
        self._session_last_tool_calls.clear()
        self._session_tools_sig = ""
        self._session_thought_anchor = None
        self._last_ledger_recovery = {
            "kind": "fresh",
            "matched_turn_index": -1,
            "disk_prefix_tokens": 0,
            "kv_reused_tokens": 0,
        }
        self._reset_turn_strategy()
        if clear_ledger and getattr(self, "token_ledger", None) is not None:
            self.token_ledger.clear_active_window(reason="session_reset")
        self._release_transient_state()

    def _reset_turn_strategy(self) -> None:
        """Release predictions, independently of the verified token/KV prefix."""
        self._reset_prompt_trackers()
        spec = getattr(self, "speculator", None)
        mirror = getattr(spec, "mirror_spec", None)
        if mirror is not None:
            mirror.reset()
        reset_draft = getattr(getattr(spec, "native", None), "reset_draft_history", None)
        if reset_draft is not None:
            reset_draft()
        runner = getattr(self, "_q1_cubes_runner", None)
        clear = getattr(runner, "clear_turn_anchors", None)
        if clear is not None:
            clear()
        route = getattr(self, "_region_controller", None)
        if route is not None:
            route.cancel_capture()
            route.decisions.clear()
        self._session_thought_anchor = None

    def _reset_prompt_trackers(self) -> None:
        """Discard per-prompt predictions without deleting a parked conversation or its ledger."""
        warmup = getattr(self.engine, "probability_warmup", None)
        if warmup is not None:
            warmup.reset()
        if getattr(self, "survivor_tracker", None) is not None:
            self.survivor_tracker.reset()
        if getattr(self, "generation_balance", None) is not None:
            self.generation_balance.reset_session()

    def compact_session(
        self,
        summary_text: str,
        *,
        keep_last_turns: int = 1,
        system_prompt: str | None = None,
        max_active_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Archive the current epoch in `ledger.jsonl` and rewrite `active_window.json` with a compact epoch.

        Stores the exact token sequence (`[system] + [summary] + [last K turns]`) sized to fit the
        active context so subsequent turns (and any server restart) retokenize 100% deterministically.
        """
        summary = str(summary_text or "").strip()
        if not summary:
            raise ValueError("summary_text must be non-empty")
        from .tool_calling import normalize_messages

        existing_msgs = list(getattr(self, "_session_messages", []) or [])
        if not existing_msgs and getattr(self, "token_ledger", None) is not None and self.token_ledger.turns:
            existing_msgs = list(self.token_ledger.turns[-1].get("messages") or [])
        existing_msgs = normalize_messages(existing_msgs, parse_tool_args_as_dict=False)

        compacted_msgs: list[dict[str, Any]] = []
        if system_prompt is not None and str(system_prompt).strip():
            compacted_msgs.append({"role": "system", "content": str(system_prompt).strip()})
        else:
            for m in existing_msgs:
                if m.get("role") == "system":
                    compacted_msgs.append(m)
                    break

        compacted_msgs.append({"role": "user", "content": f"[Context Summary]\n{summary}"})
        compacted_msgs.append({"role": "assistant", "content": "Understood. Continuing from the compacted context."})

        keep_k = max(0, int(keep_last_turns))
        if keep_k > 0:
            non_sys = [m for m in existing_msgs if m.get("role") != "system"]
            # Collect complete trailing (user .. assistant) turn pairs
            tail_pairs: list[dict[str, Any]] = []
            i = len(non_sys) - 1
            pairs = 0
            while i >= 1 and pairs < keep_k:
                if non_sys[i].get("role") == "assistant" and non_sys[i - 1].get("role") == "user":
                    tail_pairs = [non_sys[i - 1], non_sys[i]] + tail_pairs
                    pairs += 1
                    i -= 2
                else:
                    i -= 1
            compacted_msgs.extend(tail_pairs)

        # Render exact closed assistant prefix (no trailing generation prompt) for bit-exact ledger storage
        tok = self.tokenizer
        rendered: str | None = None
        if getattr(tok, "chat_template", None):
            try:
                rendered = tok.apply_chat_template(
                    compacted_msgs, tokenize=False, add_generation_prompt=False
                )
            except Exception:
                rendered = None
        if rendered is None:
            parts: list[str] = []
            for m in compacted_msgs:
                r = m["role"]
                c = m.get("content", "")
                if r == "system":
                    parts.append(f"System: {c}\n\n")
                elif r == "assistant":
                    parts.append(f"Assistant:{c}")
                else:
                    parts.append(f"User: {c}\n\n")
            rendered = "".join(parts)

        compacted_ids = tok(rendered, return_tensors="pt").input_ids[0].tolist()
        eos_ids = self._effective_eos_token_ids()
        eos_ended = bool(compacted_ids and compacted_ids[-1] in eos_ids)

        # Drop old parked RAM KV (prefix changed to the new compact epoch), keep disk archive intact
        self._discard_paused_turn()
        self.session.reset()
        self._session_messages = list(compacted_msgs)
        self._session_router_evidence = None
        self._session_prompt_messages = list(compacted_msgs[:-1]) if compacted_msgs else []
        self._session_last_tool_calls.clear()
        self._session_thought_anchor = None
        self._release_transient_state()

        if getattr(self, "token_ledger", None) is not None:
            report = self.token_ledger.compact_active_window(
                compacted_messages=compacted_msgs,
                compacted_token_ids=compacted_ids,
                eos_ended=eos_ended,
                tools_sig=getattr(self, "_session_tools_sig", ""),
                reason="compact_session",
                max_active_tokens=max_active_tokens,
            )
        else:
            report = {
                "closed_epoch": 0,
                "new_epoch": 1,
                "old_tokens": 0,
                "new_tokens": len(compacted_ids),
                "trimmed_to_cap": False,
                "active_path": None,
                "archive_path": None,
            }
        report["compacted_messages"] = compacted_msgs
        return report

    def set_active_q1_planes(self, k: int, *, lm_head_k: int | None = None) -> dict[str, Any]:
        """Switch active Q1 depth (`1 <= k <= q1_planes_loaded`) without weight reload; invalidate numerical session state when the operator changes."""
        if self.profile.get("weight_format") != "q1_cubes":
            raise ValueError(
                f"Live Q1 plane switching requires weight_format='q1_cubes' (current: {self.profile.get('weight_format')!r})"
            )
        loaded = max(1, int(getattr(self, "q1_planes_loaded", getattr(self, "q1_planes", 5))))
        target_k = int(k)
        previous_precision = (int(self.q1_planes), self.q1_lm_head_planes)
        if not 1 <= target_k <= loaded:
            raise ValueError(f"k must be between 1 and {loaded} (loaded planes), got {target_k}")

        from src.binary_halving_q1 import BinaryHalvingQ1Linear, BinaryHalvingMoEExperts

        updated = 0
        lm_updated = False
        model = getattr(self.engine, "model", None)
        if model is not None:
            lm_ref = getattr(model, "lm_head", None)
            for mod in model.modules():
                is_q1 = isinstance(mod, (BinaryHalvingQ1Linear, BinaryHalvingMoEExperts)) or (
                    hasattr(mod, "active_cubes")
                    and hasattr(mod, "root_bits")
                    and getattr(mod, "packed_lo", None) is not None
                )
                if is_q1:
                    if mod is lm_ref:
                        if lm_head_k is not None:
                            lk = max(1, min(int(mod.root_bits), int(lm_head_k)))
                            mod.active_cubes = lk
                            self.q1_lm_head_planes = lk
                            lm_updated = True
                        else:
                            mod.active_cubes = min(int(mod.root_bits), max(target_k, int(self.q1_lm_head_planes or target_k)))
                    else:
                        mod.active_cubes = min(int(mod.root_bits), target_k)
                    updated += 1

        runner = getattr(self, "_q1_cubes_runner", None)
        if runner is not None:
            for attr in ("active_cubes", "n_cubes"):
                if hasattr(runner, attr):
                    try:
                        setattr(runner, attr, target_k)
                    except Exception:
                        pass
            moe_cache = getattr(runner, "moe_cache", None)
            if moe_cache is not None:
                for attr in ("active_cubes", "n_cubes", "moe_cubes"):
                    if hasattr(moe_cache, attr):
                        try:
                            setattr(moe_cache, attr, target_k)
                        except Exception:
                            pass

        self.q1_planes = target_k
        self.profile["q1_planes"] = target_k
        if previous_precision != (target_k, self.q1_lm_head_planes) and getattr(self, "session", None) is not None:
            # Parked KV/recurrent state was computed under a different operator.
            # Preserve the disk token history, but rebuild its numerical state.
            self.reset_session(clear_ledger=False)
        return {
            "q1_planes": target_k,
            "q1_planes_loaded": loaded,
            "cube_root_bits": int(getattr(self, "cube_root_bits", 8)),
            "lm_head_planes": self.q1_lm_head_planes,
            "lm_head_updated": lm_updated,
            "updated_modules": updated,
        }

    def calibrate_q1_planes_by_kl(
        self,
        *,
        kl_target: float = 0.05,
        min_k: int | None = None,
        probe_text: str | None = None,
    ) -> dict[str, Any]:
        """Select the smallest active Q1 plane depth `k` whose mean KL divergence vs the full
        loaded depth (`q1_planes_loaded`) stays at or below `kl_target` on a calibration passage.

        Never touches `embed_tokens` (stays native BF16) and switches `active_cubes` in-place in O(1).
        """
        if self.profile.get("weight_format") != "q1_cubes":
            return {"ok": False, "reason": "not_q1_cubes"}
        if not math.isfinite(float(kl_target)) or float(kl_target) <= 0:
            raise ValueError("KL target must be finite and positive")
        k_ref = max(1, int(getattr(self, "q1_planes_loaded", getattr(self, "q1_planes", 5))))
        k_lo = max(1, min(k_ref, int(min_k if min_k is not None else getattr(self, "min_q1_planes", 3))))
        if k_lo >= k_ref:
            return {"ok": True, "reference_k": k_ref, "reference_kind": "loaded_q1_depth_not_original_weights", "chosen_k": k_ref, "chosen_kl": 0.0, "kl_target": kl_target, "curve": {}}

        text = probe_text or (
            "The capital of France is Paris, renowned for the Eiffel Tower and the Louvre Museum. "
            "In computer architecture, memory bandwidth often limits autoregressive decoding because "
            "each generated token reads billions of parameters from graphics memory. Binary halving "
            "bit-planes allow selecting the minimal precision depth k that preserves model logits "
            "without distorting outlier channels or degrading downstream reasoning accuracy. "
            "Meanwhile, exact disk-backed token ledgers eliminate BPE whitespace drift across turns."
        )
        tok = self.tokenizer
        ids = tok(text, return_tensors="pt").input_ids
        if ids.shape[1] < 8:
            return {"ok": False, "reason": "probe_too_short"}
        dev = self.engine.device
        ids = ids[:, : min(256, int(ids.shape[1]))].to(dev)

        import torch.nn.functional as F

        curve: dict[str, dict[str, float]] = {}
        chosen_k = k_ref
        chosen_kl = 0.0
        previous_k, previous_head = self.q1_planes, self.q1_lm_head_planes
        def probe_logits():
            # Use the same bounded layer-delivery path as inference. Calling the
            # raw HF model bypasses the scheduler when some layers live on disk.
            with torch.inference_mode():
                logits, cache = self.engine._forward_step(
                    ids, prefill=True, prefill_end=True, return_all_logits=True, prefetch_next=False)
                result = logits[0, :-1].float()
                if not bool(torch.isfinite(result).all()):
                    raise RuntimeError("Nonfinite logits during Q1 calibration")
                return result
        try:
            self.set_active_q1_planes(k_ref)
            lg_ref = probe_logits()
            lp_ref = F.log_softmax(lg_ref, dim=-1)
            p_ref = lp_ref.exp()
            top1_ref = lg_ref.argmax(dim=-1)
            del lg_ref
            for k_cand in range(k_lo, k_ref):
                self.set_active_q1_planes(k_cand)
                lg_c = probe_logits()
                lp_c = F.log_softmax(lg_c, dim=-1)
                mean_kl = float((p_ref * (lp_ref - lp_c)).sum(dim=-1).mean().item())
                top1_pct = float((lg_c.argmax(dim=-1) == top1_ref).float().mean().item()) * 100.0
                del lg_c, lp_c
                curve[f"k={k_cand}"] = {"mean_kl": round(mean_kl, 5), "top1_match_pct": round(top1_pct, 2)}
                if mean_kl <= float(kl_target):
                    chosen_k, chosen_kl = k_cand, mean_kl
                    break
        finally:
            cleanup_resources([('restore calibration precision', lambda: self.set_active_q1_planes(previous_k, lm_head_k=previous_head))], primary=sys.exc_info()[1])
        self.set_active_q1_planes(chosen_k)
        del lp_ref, p_ref, top1_ref, ids
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "ok": True,
            "kl_target": float(kl_target),
            "reference_k": k_ref,
            "reference_kind": "loaded_q1_depth_not_original_weights",
            "chosen_k": chosen_k,
            "chosen_kl": round(chosen_kl, 5),
            "curve": curve,
        }

    def runtime_limits(self, *, busy: bool = False) -> dict[str, Any]:
        return compute_runtime_limits(self, busy=busy)

    def calibrate_hardware_limits(
        self,
        *,
        probe_tokens: int = 512,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Run a short 1-chunk prefill + decode hardware probe (never fills memory to OOM).

        Measures real post-weights VRAM/RAM headroom, real chunk activation workspace (`M_chunk`),
        real prefill/decode throughput, and RAM->GPU PCIe bandwidth on the user's machine, then
        releases all temporary buffers so the GPU stays clean for user requests.
        """
        if self.engine is None or self.tokenizer is None:
            return {"ok": False, "reason": "engine_not_ready"}

        t_all = time.perf_counter()
        dev = self.engine.device
        is_cuda = bool(dev.type == "cuda" and torch.cuda.is_available())
        pcie_gb_s: float | None = None
        if is_cuda:
            try:
                buf_cpu = torch.empty((4 * 1024 * 1024,), dtype=torch.float32, pin_memory=True)
                buf_gpu = torch.empty_like(buf_cpu, device=dev)
                buf_gpu.copy_(buf_cpu, non_blocking=True)
                torch.cuda.synchronize(dev)
                t_c0 = time.perf_counter()
                for _ in range(4):
                    buf_gpu.copy_(buf_cpu, non_blocking=True)
                torch.cuda.synchronize(dev)
                dt_c = max(1e-6, time.perf_counter() - t_c0)
                pcie_gb_s = round((4 * buf_cpu.nbytes / 1e9) / dt_c, 2)
                del buf_gpu, buf_cpu
                torch.cuda.empty_cache()
            except Exception:
                pcie_gb_s = None

        # Warm up lazy Q1 cube carving / CUDA Graph capture with a short 4-token decode pass so the
        # subsequent chunk probe measures steady-state prefill workspace (not one-time graph capture).
        hb = getattr(self, "_hud_beacon", None)
        cal_ctx = hb.calibration_scope(self) if (hb is not None and hasattr(hb, "calibration_scope")) else contextlib.nullcontext()
        try:
            with cal_ctx:
                for _ in self.stream_chat(
                    [{"role": "user", "content": "OK"}],
                    max_new_tokens=4,
                    enable_thinking=False,
                    use_session_cache=False,
                    stop_on_eos=False,
                    temperature=0.0,
                ):
                    pass
                self.reset_session(clear_ledger=False)
                if is_cuda:
                    torch.cuda.synchronize(dev)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)

                base_alloc_mib = (
                    round(torch.cuda.memory_allocated(dev) / MiB, 2) if is_cuda else 0.0
                )
                target_probe = max(64, min(int(probe_tokens), int(self.prefill_chunk_tokens or 512)))
                # Build a deterministic ~target_probe-token prompt without exceeding 1 chunk.
                unit = "Quintessentia hardware probe: measure chunk workspace, prefill throughput, and memory headroom. "
                u_ids = self.tokenizer.encode(unit, add_special_tokens=False) or [1]
                reps = max(1, (target_probe - 24) // max(1, len(u_ids)))
                probe_text = (unit * reps).strip()

                done_metrics: dict[str, Any] = {}
                for ev in self.stream_chat(
                    [{"role": "user", "content": probe_text}],
                    max_new_tokens=6,
                    enable_thinking=False,
                    use_session_cache=False,
                    stop_on_eos=False,
                    temperature=0.0,
                ):
                    if ev.get("type") == "done":
                        done_metrics = dict(ev.get("metrics") or {})

            self.reset_session(clear_ledger=False)
            if is_cuda:
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()

            post_alloc_mib = round(torch.cuda.memory_allocated(dev) / MiB, 2) if is_cuda else 0.0
            peak_mib = float(done_metrics.get("peak_vram_mib") or post_alloc_mib)
            n_probe = int(done_metrics.get("prompt_tokens") or target_probe)
            prefill_ms = float(done_metrics.get("prefill_ms") or 0.0)
            dec_tok_s = float(done_metrics.get("decode_tok_per_s") or 0.0)
            pre_tok_s = round(n_probe / max(1e-3, prefill_ms / 1000.0), 1) if prefill_ms > 0 else 0.0

            from .runtime_config import (
                _extract_text_config_dict,
                _kv_geometry_from_config_dict,
                _query_physical_avail_vram,
            )
            cfg = _extract_text_config_dict(self.engine) or _extract_text_config_dict(self)
            kv_per_tok, rec_b, _ = _kv_geometry_from_config_dict(cfg)
            probe_kv_mib = ((n_probe * (kv_per_tok or 0)) + rec_b) / MiB
            chunk_ws_mib = round(max(48.0, peak_mib - max(base_alloc_mib, post_alloc_mib) - probe_kv_mib), 1)

            phys_free_mib: float | None = None
            if is_cuda:
                q_avail, _ = _query_physical_avail_vram(dev, getattr(self, "plan", None))
                if q_avail is not None:
                    self._idle_free_vram_bytes = q_avail
                    phys_free_mib = round(q_avail / MiB, 1)

            self.calibration = {
                "ok": True,
                "probe_tokens": n_probe,
                "base_vram_mib": post_alloc_mib,
                "physical_free_vram_mib": phys_free_mib,
                "chunk_workspace_mib": chunk_ws_mib,
                "prefill_tok_per_s": pre_tok_s,
                "decode_tok_per_s": round(dec_tok_s, 2),
                "pcie_h2d_gb_s": pcie_gb_s,
                "elapsed_s": round(time.perf_counter() - t_all, 2),
            }
            # Only after the probe has released its KV. A live server must
            # never treat the free space left during a turn as the whole window.
            lim = compute_runtime_limits(self, simulate=True)
            self._calibrated_limits = lim
            self.calibration["fast_vram_context_length"] = lim.get("fast_vram_context_length")
            self.calibration["effective_context_length"] = lim.get("effective_context_length")
            if verbose:
                pcie_str = f" | PCIe H2D: {pcie_gb_s} GB/s" if pcie_gb_s else ""
                print(
                    f"[Quintessentia] Calibrated ({n_probe} tok in {self.calibration['elapsed_s']}s): "
                    f"chunk_ws={chunk_ws_mib} MiB | prefill={pre_tok_s} tok/s | decode={round(dec_tok_s, 2)} tok/s"
                    f"{pcie_str} | fast_vram_ctx={lim.get('fast_vram_context_length')} | hybrid_ctx={lim.get('effective_context_length')}",
                    flush=True,
                )
            return dict(self.calibration)
        except Exception as exc:
            self.reset_session(clear_ledger=False)
            self._calibrated_limits = None
            self.calibration = {"ok": False, "error": str(exc)}
            return dict(self.calibration)

    def status_snapshot(self) -> dict[str, Any]:
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            eng = getattr(self, "engine", None)
            if getattr(self, "_closed", False) or eng is None:
                return {
                    "closed": True,
                    "model_id": getattr(self, "model_id", ""),
                    "model_dir": str(getattr(self, "model_dir", "")),
                    "execution_device": "cpu",
                    "last_metrics": getattr(self, "last_metrics", {}),
                    "diagnostics": dict(getattr(self, "_diagnostics", {})),
                    "ram_pool": engine_pool_stats(self),
                }
            self.device = eng.device
            metric_device = self._gpu_metric_device()
            alloc_mib = round(torch.cuda.memory_allocated(metric_device) / MiB, 2) if metric_device is not None else 0.0
            plan_obj = getattr(self, "plan", None)
            eng_failed = bool(getattr(eng, "_failed", False) or getattr(eng, "model", True) is None)
            snap = {
                "closed": False,
                "failed": eng_failed,
                "model_id": self.model_id,
                "model_dir": str(self.model_dir),
                "model_format": self.model_format,
                "backend": self.profile.get("backend"),
                "weight_format": self.profile.get("weight_format"),
                "execution_device": str(self.device),
                "fast_qwen": self.fast_qwen,
                "gpu_name": self.gpu_name,
                "total_vram_gib": self.total_vram_gib,
                "vram_mode": self.vram_mode,
                "vram_plan": plan_obj.as_dict() if plan_obj is not None and hasattr(plan_obj, "as_dict") else None,
                "allocated_vram_mib": alloc_mib,
                "startup_memory_probe": getattr(self, "memory_probe", None),
                "moe_cache_budget": getattr(self, "_moe_cache_budget", None),
                "host_cache_memory_probe": getattr(self, "_host_cache_memory_probe", None),
                "ram_pool": engine_pool_stats(self),
                "mtp_enabled": self.mtp_enabled,
                "mtp_vram_mib": self.mtp_vram_mib,
                "vocab_pruner_enabled": self.enable_vocab_pruner,
                "prefill_wavefront_enabled": self.prefill_wavefront,
                "parked_session_tokens": len(self.session.fed),
                "parked_session_ram_mib": round(self.session.parked_bytes / MiB, 2),
                "parked_session_disk_mib": round(getattr(self.session, "parked_disk_bytes", 0) / MiB, 2),
                "session_park_error": getattr(self.session, 'last_park_error', None),
                "generations_started": self.generations_started,
                "generations_cancelled": self.generations_cancelled,
                "last_metrics": self.last_metrics,
            }
            ec = self.expert_cache_stats()
            if ec is not None:
                snap["expert_cache"] = ec
            snap["unified_primary_engine"] = True
            snap["thought_anchor_enabled"] = bool(
                self.thought_anchor_enabled or getattr(self, "_active_thought_anchor", None) is not None
            )
            progressive = getattr(eng, "progressive", None)
            if progressive is not None:
                snap["progressive_execution"] = progressive.stats()
                spec_src = self.speculator.stats().get("source") if self.speculator is not None else None
                snap["mtp_status"] = (
                    "native head on CPU; shared streamed verification" if self.mtp_enabled
                    else "q1 self-speculation" if spec_src == "q1_skeleton"
                    else "prompt lookup" if self.speculator is not None else "disabled"
                )
            if self.speculator is not None:
                snap["speculation"] = self.speculator.stats()
            if self._region_controller is not None:
                snap["route_exclusion"] = self._region_controller.stats()
            if getattr(self, "survivor_tracker", None) is not None:
                snap["survivor_probability_path"] = self.survivor_tracker.stats()
            if getattr(self, "stanok_contour", None) is not None:
                snap["stanok_contour"] = self.stanok_contour.stats()
            if getattr(self, "probability_bus", None) is not None:
                snap["probability_bus"] = self.probability_bus.stats()
            if getattr(self, "cold_warmup_scale", None) is not None:
                snap["cold_warmup_v4"] = self.cold_warmup_scale.stats()
            q1_arena = getattr(eng, "q1_arena", None)
            if q1_arena is not None:
                snap["q1_role_arena"] = q1_arena.stats()
            q1_lh = _q1_lm_head_telemetry(eng.model)
            if q1_lh is not None:
                snap["q1_lm_head"] = q1_lh
            puz_ctrl = getattr(eng, "puzzle_controller", None)
            if puz_ctrl is not None:
                snap["q1_puzzle_overlay"] = puz_ctrl.stats()
            q1_cubes_runner = getattr(self, "_q1_cubes_runner", None)
            if q1_cubes_runner is not None:
                snap["q1_cubes"] = q1_cubes_runner.stats()
                snap["q1_planes"] = getattr(self, "q1_planes", 4)
            if self.profile.get("weight_format") == "q1_cubes":
                snap["q1_planes"] = int(getattr(self, "q1_planes", 5))
                snap["q1_planes_loaded"] = int(getattr(self, "q1_planes_loaded", snap["q1_planes"]))
                snap["cube_root_bits"] = int(getattr(self, "cube_root_bits", 8))
                snap["q1_lm_head_planes"] = getattr(self, "q1_lm_head_planes", None)
                snap["auto_fit_q1_planes"] = bool(getattr(self, "auto_fit_q1_planes", False))
                if getattr(self, "q1_kl_calibration", None) is not None:
                    snap["q1_kl_calibration"] = self.q1_kl_calibration
            if self.profile.get("weight_format") == "q1":
                snap["q1_planes"] = getattr(self, "q1_planes", 4)
                snap["q1_early_stop_enabled"] = getattr(self, "q1_early_stop", True)
            from src.quantized_projection import projection_stats
            snap["packed_projections"] = projection_stats(eng.model)
            projection_io = getattr(self.model_source, "projection_io_stats", None)
            if callable(projection_io):
                snap["projection_io"] = projection_io()
            warmup = getattr(eng, "probability_warmup", None)
            if warmup is not None:
                snap["probability_warmup"] = warmup.stats()
            if getattr(self, "calibration", None) is not None:
                snap["calibration"] = self.calibration
            if getattr(self, "token_ledger", None) is not None:
                snap["token_ledger"] = self.token_ledger.stats()
            snap["rssf_balance_enabled"] = bool(getattr(self, "enable_rssf_balance", True))
            snap["execution_feedback_mode"] = getattr(self, "execution_feedback", "off")
            snap["relation_mode"] = getattr(self, "relation_mode", "original")
            diag_map = dict(getattr(self, "_diagnostics", {}))
            if diag_map:
                snap["diagnostics"] = diag_map
                if "cudagraph_fallback_reason" in diag_map:
                    snap["cudagraph_fallback_reason"] = diag_map["cudagraph_fallback_reason"]
                if "moe_cudagraph_fallback_reason" in diag_map:
                    snap["moe_cudagraph_fallback_reason"] = diag_map["moe_cudagraph_fallback_reason"]
            snap["limits"] = self.runtime_limits()
            if eng_failed and getattr(self, "_last_runtime_error", None):
                snap["failure_reason"] = self._last_runtime_error
            return snap
        finally:
            if lock is not None:
                lock.release()

    # ------------------------------------------------------------------ prompt preparation

    def _effective_eos_token_ids(self) -> set[int]:
        cached = getattr(self, "_cached_effective_eos_ids", None)
        if cached is not None:
            return cached
        cfg = getattr(getattr(self, "engine", None), "config", None)
        mdir = getattr(self, "model_dir", None)
        eos = _resolve_effective_eos_ids(self.tokenizer, config=cfg, model_dir=mdir)
        self._cached_effective_eos_ids = eos
        return eos

    def _develop_request_start(self, messages, ids, cached, enable_thinking):
        """Separate old context from the new question, including cold ledger replay.

        Match the template's token suffix, not decoded role markers inside user
        content. The verified cache can contain parts of a previous attempt.
        None of those observations can seed another request.
        """
        from .tool_calling import normalize_messages, render_incremental_turn_suffix
        rows = normalize_messages(messages, parse_tool_args_as_dict=False)
        if not rows:
            return cached
        index = len(rows)-1
        while index and rows[index]["role"] == rows[index-1]["role"] == "tool":
            index -= 1
        if not any(row["role"] in ("assistant", "user", "tool") for row in rows[:index]):
            return cached
        suffix = render_incremental_turn_suffix(
            self.tokenizer, rows[index:], enable_thinking=enable_thinking,
            prev_ended_with_eos=True)
        if suffix:
            tail = self.tokenizer(suffix, add_special_tokens=False).input_ids
            if tail and len(tail) <= len(ids) and ids[-len(tail):] == tail:
                return max(cached, len(ids)-len(tail))
        # Unknown templates can rewrite previous turns. Keep the full input
        # available to attention, but start voting afresh before first logits.
        return max(cached, len(ids)-1)

    def _prepare_prompt_and_cache(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        use_session_cache: bool,
        max_new_tokens: int = 0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> tuple[list[int], int, Any, float]:
        from .kv_offload import plan_kv_cache
        from .token_ledger import canonical_message_sig, canonical_message_sigs
        from .tool_calling import (
            apply_chat_template_with_tools,
            normalize_messages,
            render_incremental_turn_suffix,
            tool_calls_match_signature,
            tools_signature,
        )

        eos_ids = self._effective_eos_token_ids()
        norm_msgs = normalize_messages(messages, parse_tool_args_as_dict=False)
        cur_tools_sig = tools_signature(tools, tool_choice)
        ledger = getattr(self, "token_ledger", None)
        self._last_ledger_recovery = {
            "kind": "fresh",
            "matched_turn_index": -1,
            "disk_prefix_tokens": 0,
            "kv_reused_tokens": 0,
            "epoch": int(ledger.epoch) if ledger is not None else 0,
        }
        has_parked = (
            use_session_cache
            and cur_tools_sig == getattr(self, "_session_tools_sig", "")
            and len(self.session.fed) > 0
            and self.session.parked_backbone is not None
        )
        # Request-local evidence. Never serialize message text, token IDs or hashes.
        prior_len = len(self.session.fed)
        trace = self._prefix_trace = {
            "prior_fed": prior_len, "tools_match": cur_tools_sig == getattr(self, "_session_tools_sig", ""),
            "reason": ("disabled" if not use_session_cache else "empty" if not prior_len else
                       "no_backbone" if self.session.parked_backbone is None else
                       "tools_changed" if not has_parked else "history_shape"),
        }

        def _unpark_for(full_ids: list[int], reused: int) -> tuple[Any, float]:
            target_len = len(full_ids) + min(2048, max(0, int(max_new_tokens)))
            self._get_kv_disk_l3_store()
            use_managed, n_offload, disable_pf = plan_kv_cache(self, target_len, device=self.device)
            return self.session.unpark_to_gpu(
                self.device,
                self.mtp_head,
                first_new_token=full_ids[reused],
                offload_kv=use_managed,
                offload_layer_count=n_offload,
                disable_prefetch=disable_pf,
                initial_capacity=target_len,
                chunk_pad=max(1, int(self.prefill_chunk_tokens)),
            )

        def _try_unpark_for(full_ids: list[int], reused: int) -> tuple[Any, float, int]:
            try:
                past_kv, unpark_ms = _unpark_for(full_ids, reused)
                trace["reason"] = "reused"
                return past_kv, unpark_ms, reused
            except PoolExhausted:
                trace["reason"] = "unpark_pool_exhausted"
                # Optional parked session KV + growth transiently overflowed/fragmented the fixed RAM pool.
                # Drop the parked prefix cleanly and fall back to fresh 1.0x prefill without failing the turn!
                self.session.reset()
                gc.collect()
                pool = getattr(self, "_host_memory_pool", None) or active_pool()
                if pool is not None:
                    try:
                        pool.reclaim()
                    except Exception:
                        pass
                return None, 0.0, 0

        resume = getattr(self, "_resuming_turn", None)
        if resume is not None and use_session_cache:
            ids = resume.prompt + resume.generated
            self._check_context_budget(len(ids), max_new_tokens)
            self._last_prompt_opened_think = resume.opened_think
            self._last_prompt_chatml_think = resume.chatml
            if resume.recovery.get("epoch") == self._last_ledger_recovery["epoch"]:
                self._last_ledger_recovery.update(resume.recovery)
            self._last_ledger_recovery.update(recovery_mode="paused_tokens", kv_reused_tokens=0)
            if resume.cache is not None:
                reused = resume.cache.kv_prefix_reuse(ids, allow_truncate=False)
                if reused:
                    self.session.reset()
                    self.session, resume.cache = resume.cache, None
                    past, ms, count = _try_unpark_for(ids, reused)
                    if count:
                        self._last_ledger_recovery.update(recovery_mode="paused_kv", kv_reused_tokens=count)
                    return ids, count, past, ms
            return ids, 0, None, 0.0

        def _adopt_exact_pause(ids):
            # Normal conversation uses only what the client actually supplied.
            # No replay of a generated suffix or a guessed assistant turn.
            paused = getattr(self, "_paused_turn", None)
            if (use_session_cache and paused is not None and paused.cache is not None
                    and getattr(paused, "relation_mode", "original") == getattr(self.session, "relation_mode", "original")):
                if paused.cache.kv_prefix_reuse(ids, allow_truncate=False):
                    self.session.reset()
                    self.session, paused.cache = paused.cache, None

        def _render_suffix(tail_msgs: list[dict[str, Any]], prev_ended_eos: bool, chatml_fmt: bool) -> str | None:
            s = render_incremental_turn_suffix(
                self.tokenizer,
                tail_msgs,
                enable_thinking=enable_thinking,
                prev_ended_with_eos=prev_ended_eos,
            )
            if s is None and chatml_fmt and len(tail_msgs) == 1 and tail_msgs[0]["role"] == "user":
                lead = "" if prev_ended_eos else "<|im_end|>"
                think_tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
                s = (
                    f"{lead}\n<|im_start|>user\n{tail_msgs[0]['content']}<|im_end|>\n"
                    f"<|im_start|>assistant\n{think_tail}"
                )
            return s

        # Path 1: Fast RAM continuation (whitespace- & `<think>`-tolerant canonical comparison!)
        if has_parked:
            prev_prompt_msgs = getattr(self, "_session_prompt_messages", [])
            prev_n = len(prev_prompt_msgs)
            prev_tool_calls = getattr(self, "_session_last_tool_calls", [])
            prev_asst_msg = (
                self._session_messages[-1]
                if (self._session_messages and self._session_messages[-1].get("role") == "assistant")
                else None
            )
            is_direct_continuation = False
            tail_msgs: list[dict[str, Any]] = []
            before_sigs = canonical_message_sigs(prev_prompt_msgs)
            current_sigs = canonical_message_sigs(norm_msgs[:prev_n])
            if before_sigs != current_sigs:
                first = next((i for i, (a, b) in enumerate(zip(before_sigs, current_sigs)) if a != b),
                             min(len(before_sigs), len(current_sigs)))
                trace.update(reason="history_changed", changed_message=first)
                if first < min(prev_n, len(norm_msgs)):
                    old, new = prev_prompt_msgs[first], norm_msgs[first]
                    role = new.get("role")
                    trace["changed_role"] = role if role in ("system", "user", "assistant", "tool") else "other"
                    if old.get("role") != role:
                        trace["changed_field"] = "role"
                    elif old.get("content") != new.get("content"):
                        trace["changed_field"] = "content"
                        if role == "system":
                            a, b = str(old.get("content") or ""), str(new.get("content") or "")
                            common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                            trace["system_common_chars"] = common
                            trace["system_prev_chars"] = len(a)
                            trace["system_now_chars"] = len(b)
                    else:
                        trace["changed_field"] = "tool_metadata"
            if (
                prev_n > 0
                and len(norm_msgs) >= prev_n + 2
                and current_sigs == before_sigs
            ):
                asst_msg = norm_msgs[prev_n]
                cand_tail = norm_msgs[prev_n + 1 :]
                trace["reason"] = "unexpected_tail"
                if asst_msg.get("role") == "assistant" and cand_tail and all(
                    m.get("role") in ("tool", "user") for m in cand_tail
                ):
                    trace["reason"] = "assistant_changed"
                    if asst_msg.get("tool_calls") and prev_tool_calls:
                        trace["reason"] = "calls_changed"
                        is_direct_continuation = tool_calls_match_signature(
                            asst_msg.get("tool_calls"), prev_tool_calls
                        )
                    elif prev_asst_msg is not None and canonical_message_sig(asst_msg) == canonical_message_sig(prev_asst_msg):
                        is_direct_continuation = True
                    if is_direct_continuation:
                        tail_msgs = cand_tail
            elif (
                not tools
                and len(norm_msgs) >= 3
                and norm_msgs[-1]["role"] == "user"
                and canonical_message_sigs(norm_msgs[:-1]) == canonical_message_sigs(self._session_messages)
            ):
                is_direct_continuation = True
                tail_msgs = [norm_msgs[-1]]

            if is_direct_continuation and tail_msgs:
                prev_full = self.session.fed + self.session.unfed_tail
                prev_ended_eos = bool(prev_full and prev_full[-1] in eos_ids)
                suffix_str = _render_suffix(tail_msgs, prev_ended_eos, self.session.chatml_think_format)
                trace["reason"] = "parked_state_invalid" if suffix_str else "no_template_suffix"
                if suffix_str:
                    suffix_ids = self.tokenizer(suffix_str, add_special_tokens=False).input_ids
                    full_ids = prev_full + suffix_ids
                    self._check_context_budget(len(full_ids), max_new_tokens)
                    reused = self.session.kv_prefix_reuse(full_ids)
                    if reused > 0:
                        self._last_prompt_opened_think = suffix_str.rstrip().endswith("<think>")
                        self._last_prompt_chatml_think = (
                            self.session.chatml_think_format or "<|im_start|>assistant\n<think>" in suffix_str
                        )
                        past_kv, unpark_ms, reused = _try_unpark_for(full_ids, reused)
                        self._last_ledger_recovery = {
                            "kind": "exact_continuation" if reused > 0 else "fresh",
                            "matched_turn_index": (len(ledger.turns) - 1) if (ledger and ledger.turns) else -1,
                            "disk_prefix_tokens": len(prev_full),
                            "kv_reused_tokens": reused,
                            "epoch": int(ledger.epoch) if ledger is not None else 0,
                        }
                        if ledger is not None:
                            ledger.last_recovery_kind = "exact_kv_reuse" if reused > 0 else "ledger_exact_retokenize"
                            ledger.last_recovered_tokens = reused if reused > 0 else len(prev_full)
                        return full_ids, reused, past_kv, unpark_ms

        # Path 2: Disk Token Ledger recovery (handles server restarts, compacted epochs, and
        # mid-conversation edits / ordering disruptions with 100% bit-exact historical token IDs
        # + partial pure-attention KV prefix truncation when available!).
        if use_session_cache and ledger is not None and ledger.enabled:
            lm = ledger.match_messages(norm_msgs, tools_sig=cur_tools_sig)
            if lm.kind in ("exact_continuation", "partial_turn_prefix") and lm.tail_messages:
                suffix_str = _render_suffix(
                    lm.tail_messages, lm.prev_ended_with_eos, ledger.chatml_think_format
                )
                if suffix_str:
                    suffix_ids = self.tokenizer(suffix_str, add_special_tokens=False).input_ids
                    full_ids = list(lm.prefix_token_ids) + list(suffix_ids)
                    self._check_context_budget(len(full_ids), max_new_tokens)
                    self._last_prompt_opened_think = suffix_str.rstrip().endswith("<think>")
                    self._last_prompt_chatml_think = (
                        ledger.chatml_think_format or "<|im_start|>assistant\n<think>" in suffix_str
                    )
                    _adopt_exact_pause(full_ids)
                    reused = 0
                    if len(self.session.fed) > 0 and self.session.parked_backbone is not None:
                        reused = self.session.kv_prefix_reuse(full_ids, allow_truncate=True)
                    if reused > 0:
                        past_kv, unpark_ms, reused = _try_unpark_for(full_ids, reused)
                    if reused > 0:
                        rec_label = (
                            "partial_kv_truncate"
                            if lm.kind == "partial_turn_prefix"
                            else "exact_kv_reuse"
                        )
                        self._last_ledger_recovery = {
                            "kind": lm.kind,
                            "recovery_mode": rec_label,
                            "matched_turn_index": lm.matched_turn_index,
                            "disk_prefix_tokens": len(lm.prefix_token_ids),
                            "kv_reused_tokens": reused,
                            "epoch": lm.epoch,
                        }
                        ledger.last_recovery_kind = rec_label
                        ledger.last_recovered_tokens = len(lm.prefix_token_ids)
                        return full_ids, reused, past_kv, unpark_ms
                    # RAM KV unavailable (restart / compacted epoch / recurrent layer rewind):
                    # still replay 100% bit-exact historical token IDs from disk with zero BPE drift!
                    self.session.reset()
                    self._last_ledger_recovery = {
                        "kind": lm.kind,
                        "recovery_mode": "ledger_exact_retokenize",
                        "matched_turn_index": lm.matched_turn_index,
                        "disk_prefix_tokens": len(lm.prefix_token_ids),
                        "kv_reused_tokens": 0,
                        "epoch": lm.epoch,
                    }
                    ledger.last_recovery_kind = "ledger_exact_retokenize"
                    ledger.last_recovered_tokens = len(lm.prefix_token_ids)
                    return full_ids, 0, None, 0.0

        prompt_str = apply_chat_template_with_tools(
            self.tokenizer,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            enable_thinking=enable_thinking,
        )
        self._last_prompt_opened_think = prompt_str.rstrip().endswith("<think>")
        self._last_prompt_chatml_think = "<|im_start|>assistant\n<think>" in prompt_str
        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids[0].tolist()
        self._check_context_budget(len(prompt_ids), max_new_tokens)

        _adopt_exact_pause(prompt_ids)
        can_reuse_prefix = (
            use_session_cache
            and len(self.session.fed) > 0
            and self.session.parked_backbone is not None
        )
        if can_reuse_prefix:
            reused = self.session.kv_prefix_reuse(prompt_ids, allow_truncate=False)
            if not reused:
                trace["common_prefix_tokens"] = next(
                    (i for i, (a, b) in enumerate(zip(self.session.fed, prompt_ids)) if a != b),
                    min(len(self.session.fed), len(prompt_ids)))
            if reused > 0:
                past_kv, unpark_ms, reused = _try_unpark_for(prompt_ids, reused)
                if reused > 0:
                    # A paused prefill may match only part of a brand-new
                    # prompt. It proves nothing about the last *completed*
                    # disk turn. Never splice that turn's delta onto these IDs.
                    archived = getattr(ledger, "active_tokens", ())
                    same_branch = (not archived or
                                   (len(archived) <= len(prompt_ids)
                                    and prompt_ids[:len(archived)] == archived))
                    self._last_ledger_recovery = {
                        "kind": "exact_continuation" if same_branch else "fresh",
                        "recovery_mode": "exact_kv_reuse",
                        "matched_turn_index": -1,
                        "disk_prefix_tokens": 0,
                        "kv_reused_tokens": reused,
                        "epoch": int(ledger.epoch) if ledger is not None else 0,
                    }
                    if ledger is not None:
                        ledger.last_recovery_kind = "exact_kv_reuse"
                        ledger.last_recovered_tokens = reused
                    return prompt_ids, reused, past_kv, unpark_ms

        if use_session_cache:
            self.session.reset()
        return prompt_ids, 0, None, 0.0

    # ------------------------------------------------------------------ generation core

    def _check_context_budget(self, prompt_tokens: int, max_new_tokens: int) -> None:
        # Context and generation length are caller policy, not a server admission ceiling.
        # Allocation and the model implementation determine actual executable capacity.
        if prompt_tokens < 0 or max_new_tokens < 0:
            raise ValueError("Token counts must be non-negative")

    @staticmethod
    def _make_cancel_checker(cancel_check: Callable[[], bool] | None) -> Callable[[str], None]:
        def _check(phase: str) -> None:
            if cancel_check is not None and cancel_check():
                raise GenerationCancelled(phase)

        return _check

    def _commit_develop(self, count):
        history = getattr(self, "_develop_history", None)
        if history is not None:
            history.commit(count)

    def _prefill(
        self,
        tail_ids: list[int],
        past_kv: Any,
        use_mtp: bool,
        check: Callable[[str], None],
        prefetch_next: bool,
    ) -> tuple[int, Any, torch.Tensor, tuple[int, float, torch.Tensor] | None]:
        """Feeds the prompt tail in chunks; only the last position is projected to the vocabulary.

        Returns ``(first_token, past, last_hidden[1,1,H], mtp_draft or None)``. The MTP head is
        committed chunk by chunk so its attention never sees the whole prompt at once either.
        """
        n = len(tail_ids)
        past = past_kv
        picked = -1
        last_h = None
        mtp_draft = None
        a = 0
        while a < n:
            check("prefill")
            cur_chunk = self._effective_prefill_chunk(n - a)
            b = min(n, a + cur_chunk)
            is_last = b == n
            if getattr(self, "_turn_feedback", None) is not None:
                self._turn_feedback.prefill_final = is_last
            lg, past = forward_step_all_logits(
                self.engine,
                torch.tensor([tail_ids[a:b]], dtype=torch.long),
                past_key_values=past,
                prefetch_next=prefetch_next if is_last else True,
                logits_to_keep=1,
            )
            h_chunk = self.captured["post_norm"].clone()
            self._commit_develop(b - a)
            if is_last:
                t_anchor = getattr(self, "_active_thought_anchor", None)
                if t_anchor is not None:
                    lg = t_anchor.on_prefill_end(self, past, lg)
                relations = getattr(self, "_turn_relations", None)
                picked = (int(lg[0, -1].argmax(dim=-1).item()) if relations is None
                          else self._sample_next_token(lg[0, -1], list(self._resumed_output_ids)))
                last_h = h_chunk[:, -1:, :].clone()
            del lg
            if use_mtp:
                next_toks = tail_ids[a + 1 : b + 1] if not is_last else tail_ids[a + 1 :] + [picked]
                mtp_draft = self.mtp_head.commit_and_draft_first(h_chunk, next_toks)
            del h_chunk
            self.captured.pop("post_norm", None)
            a = b
        if getattr(self, "_turn_feedback", None) is not None:
            self._turn_feedback.finish_prefill()
        return picked, past, last_h, mtp_draft

    def _sample_next_token(self, logits_row: torch.Tensor, gen_history: list[int] | None = None) -> int:
        return sample_next_token(
            logits_row,
            gen_history,
            getattr(self, "_active_sampling", None),
            rng=getattr(self, "_sampling_rng", None),
            relations=getattr(self, "_turn_relations", None),
        )

    def _stream_bf16(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_on_eos: bool,
        cancel_check: Callable[[], bool] | None,
        cached_prefix_len: int = 0,
        past_kv: Any = None,
        disk_l3_store: Any = None,
        outcome: PrefillOutcome | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Greedy BF16 generation for HF and GGUF checkpoints on the ring.

        Prefill chunks pass ``cache_position`` starting at ``cached_prefix_len`` so unparked
        multi-turn KV + GatedDeltaNet caches stay aligned, and every decoder layer's pre-hook
        polls ``cancel_check`` for sub-layer stop latency.
        """
        eos_ids = self._effective_eos_token_ids()
        check = self._make_cancel_checker(cancel_check)
        if not prompt_ids:
            raise ValueError("empty prompt")
        chunk = max(1, int(self.prefill_chunk_tokens))
        n = len(prompt_ids)
        start = max(0, min(int(cached_prefix_len), n - 1))
        all_ids = list(prompt_ids)
        gen_history: list[int] = list(getattr(self, "_resumed_output_ids", ()))
        past = past_kv if start > 0 else None
        if past is None:
            from .kv_offload import make_offloaded_kv_cache, plan_kv_cache
            target_len = n + min(2048, max_new_tokens)
            use_managed, n_offload, disable_pf = plan_kv_cache(
                self, target_len, device=self.engine.device
            )
            if use_managed:
                past = make_offloaded_kv_cache(
                    self.engine.config,
                    initial_capacity=target_len,
                    chunk_pad=chunk,
                    device=self.engine.device,
                    disable_prefetch=disable_pf,
                    offload_layer_count=n_offload,
                    disk_l3_store=disk_l3_store if disk_l3_store is not None else self._get_kv_disk_l3_store(),
                )
        forward = self.engine._forward_step
        contact = getattr(self, "_selective_contact", None)
        if contact is not None:
            contact.prepare(self, past, start)
            if contact.observer is not None:
                forward = contact.reflect(self, forward, start)
        history = getattr(self, "_develop_history", None)
        view = getattr(history, "conditional", None)
        if view is not None:
            view.prepare(self, past is not None)
            if view.phase == "active":
                from functools import partial
                forward = partial(view.forward, self)
        if (getattr(self, "_precise_develop_transfer", False)
                and getattr(getattr(history, "shared", None), "retain", False)):
            from src.binary_halving_q1 import precise_head_forward
            forward = precise_head_forward(forward, getattr(self.engine.model, "lm_head", None), history)
        picked = -1
        phase_ref = ["prefill"]
        self._wavefront_windows = []
        # A wavefront interleaves chunks of several layers. Develop requires
        # a completed sequence of decoder blocks per verified chunk.
        wavefront = self.prefill_wavefront and getattr(self, "_develop_history", None) is None
        stride = chunk * (4 if wavefront else 1)
        pause = getattr(self, "_pause_point", None)
        if cancel_check is not None and pause is None:
            self.engine._step_cancel_check = lambda: check(phase_ref[0])
        try:
            with torch.no_grad():
                self._reset_compute_peaks()
                self._sync_compute()
                t_pre0 = time.perf_counter()
                prog = getattr(self.engine, "progressive", None)
                has_moe_loader = getattr(self.model_source, "_expert_loader", None) is not None
                a = start
                hud_beacon = getattr(self, "_hud_beacon", None)
                while a < n:
                    check("prefill")
                    if pause is not None:
                        pause.writing()
                    cur_chunk = self._effective_prefill_chunk(n - a)
                    cur_stride = cur_chunk * (4 if wavefront and self.engine.device.type == "cuda" else 1)
                    step_stride = (
                        min(cur_stride, 2)
                        if (
                            prog is not None
                            and prog.gpu_enabled
                            and prog.error is None
                            and not prog.complete
                            and not prog.bundle_ready.is_set()
                            and not wavefront
                            and has_moe_loader
                        )
                        else cur_stride
                    )
                    b = min(n, a + step_stride)
                    if getattr(self, "_turn_feedback", None) is not None:
                        self._turn_feedback.prefill_final = b == n
                    step = torch.tensor([prompt_ids[a:b]], dtype=torch.long)
                    cache_pos = torch.arange(a, b, dtype=torch.long)
                    if wavefront and b - a > cur_chunk and self.engine.device.type == "cuda":
                        logits, past = self.engine.prefill_wavefront(step, cur_chunk, past)
                        self._wavefront_windows.append(dict(self.engine.last_wavefront_stats))
                    else:
                        capture = (outcome.capture(self.engine.model) if outcome is not None and b == n
                                   else contextlib.nullcontext())
                        with capture:
                            logits, past = forward(
                                step,
                                past_key_values=past,
                                prefetch_next=(b < n or max_new_tokens > 1),
                                cache_position=cache_pos,
                                prefill=True, prefill_end=(b == n),
                            )
                    self._commit_develop(b - a)
                    if b == n:
                        t_anchor = getattr(self, "_active_thought_anchor", None)
                        if t_anchor is not None:
                            logits = t_anchor.on_prefill_end(self, past, logits)
                        picked = self._sample_next_token(logits[0], gen_history)
                        if contact is not None and contact.reason == "armed":
                            picked = contact.begin(self, past, picked)
                        review = getattr(self, "_open_review", None)
                        if review is not None:
                            review.capture(past)
                        if outcome is not None:
                            check("prefill")
                            token = outcome.propose(self.engine.model, self.tokenizer, logits[0], eos_ids, picked)
                            check("prefill")
                            if token is not None:
                                picked = token
                    del logits
                    a = b
                    if pause is not None:
                        pause.commit(past, b)
                    if hud_beacon is not None and b < n:
                        hud_beacon.on_prefill_progress(b, n)
                if getattr(self, "_turn_feedback", None) is not None:
                    self._turn_feedback.finish_prefill()
                all_ids.append(picked)
                gen_history.append(picked)
                self._sync_compute()
                prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
                yield {"kind": "tokens", "new_ids": [picked]}

                if outcome is not None and outcome.accepted:
                    # Only a stateless request can return here. Nothing speculative is parked.
                    yield {"kind": "final_state", "all_ids": all_ids, "past": None,
                           "last_fed_h": None, "consumed_tokens": n,
                           "prefill_ms": prefill_ms, "decode_s": 0.0, "decode_tokens": 0,
                           "backbone_passes": 0,
                           "kv_offloaded": bool(getattr(past, "is_quintessentia_offloaded", False)),
                           "kv_gpu_layers": int(getattr(past, "gpu_kv_layer_count", 0)),
                           "kv_offloaded_layers": int(getattr(past, "offloaded_kv_layer_count", 0))}
                    return
                if pause is not None:
                    check("decode")
                    pause.writing()
                generated = 1
                passes = 0
                cursor = n
                phase_ref[0] = "decode"
                from .kv_offload import DecodeKVReads, transition_kv_cache_to_decode
                transition_kv_cache_to_decode(
                    past,
                    self,
                    decode_pad=1,
                    extra_decode_tokens=min(2048, max(256, max_new_tokens)),
                )
                self._sync_compute()
                # Optional Stage-1 prefill layer-by-layer activation verification (assigns mixed-k before graph capture!)
                if (
                    (self.q1_prefill_verify or os.environ.get("QUINTESSENTIA_PREFILL_VERIFY") == "1")
                    and not self._prefill_verified
                    and not has_moe_loader
                ):
                    try:
                        from src.prefill_layer_verifier import PrefillActivationLayerVerifier
                        k_max_v = int(getattr(self, "q1_planes", 5) or 5)
                        k_calm_v = max(2, k_max_v - 1)
                        verifier = PrefillActivationLayerVerifier(k_max=k_max_v, k_calm=k_calm_v)
                        sample_ids = prompt_ids[max(0, n - 64) : n]
                        def _run_probe():
                            self.engine._forward_step(
                                torch.tensor([sample_ids], dtype=torch.long),
                                past_key_values=None,
                                prefetch_next=False,
                                cache_position=torch.arange(0, len(sample_ids), dtype=torch.long),
                                prefill=True,
                                prefill_end=True,
                            )
                        self.last_layer_verification_report = verifier.calibrate_from_projections(
                            self.engine.model, _run_probe
                        )
                        self._prefill_verified = True
                    except Exception as exc:
                        self.last_layer_verification_report = {"ok": False, "error": str(exc)}
                        self._diagnostics["prefill_verifier_error"] = str(exc)
                        _warn_runtime_once("prefill_verifier", f"Prefill verifier calibration failed: {exc}")
                fds_mon = None
                if self.enable_fds_monitor or os.environ.get("QUINTESSENTIA_FDS_MONITOR") == "1":
                    from src.fds_generation_monitor import FDSLoopAndEndMonitor
                    fds_mon = FDSLoopAndEndMonitor()
                    self.last_fds_monitor = fds_mon
                graph_runner = None
                moe_graph_runner = None
                from collections import Counter
                from src.dense_cudagraph_runner import RollingDenseGraphs, StaticDenseGraphRunner
                graph_counts = Counter()
                graph_session = RollingDenseGraphs(self,graph_counts)
                self._diagnostics.pop("cudagraph_fallback_reason", None)
                self._diagnostics.pop("moe_cudagraph_fallback_reason", None)
                # Fit decode CUDAGraph inside existing PreallocatedGPUDynamicLayer `_cap` (0 MiB KV realloc!)
                # so unlimited/65536-token server requests stay inside physical VRAM even at 13K-32K context.
                target_graph_seq = cursor + min(max(64, int(max_new_tokens)), 1024) + 32
                target_graph_seq = StaticDenseGraphRunner.safe_target_seq(past,cursor,max_new_tokens)
                _,graph_runner = graph_session.ensure(past,cursor,picked,max_new_tokens,False)
                if graph_runner is None and getattr(self, "_develop_history", None) is None and (
                    self.moe_fast_draft or os.environ.get("QUINTESSENTIA_MOE_FAST_DRAFT") == "1"
                ):
                    try:
                        from src.moe_cudagraph_runner import MoEStaticGraphRunner
                        if MoEStaticGraphRunner.can_use(self, past, target_graph_seq):
                            moe_graph_runner = MoEStaticGraphRunner(self, past, max_seq=target_graph_seq)
                            moe_graph_runner.capture(picked, cursor)
                    except Exception as exc:
                        self._diagnostics["moe_cudagraph_fallback_reason"] = str(exc)
                        _warn_runtime_once("cudagraph_moe", f"MoE CUDAGraph capture fallback: {exc}")
                        if moe_graph_runner is not None:
                            moe_graph_runner.close(sync_back=False)
                            moe_graph_runner = None
                self._sync_compute()
                t_dec0 = time.perf_counter()
                moe_split_thr = float(os.environ.get("QUINTESSENTIA_MOE_SPLIT_MASS", str(self.moe_split_mass_threshold)))
                kv_reads = DecodeKVReads(past)
                try:
                    while generated < max_new_tokens:
                        if stop_on_eos and picked in eos_ids:
                            break
                        if pause is not None:
                            pause.commit(past, cursor)
                        check("decode")
                        if pause is not None:
                            pause.writing()
                        if moe_graph_runner is None:
                            _,graph_runner = graph_session.ensure(past,cursor,picked,max_new_tokens-generated,False)
                        if graph_runner is not None and cursor < graph_runner.max_seq:
                            logits = graph_runner.step(picked, cursor)
                        elif moe_graph_runner is not None and cursor < moe_graph_runner.max_seq:
                            mres = moe_graph_runner.fast_draft_step(
                                picked, cursor, miss_mass_threshold=moe_split_thr
                            )
                            logits = mres.logits
                        else:
                            if moe_graph_runner is not None:
                                moe_graph_runner.close(sync_back=True)
                                moe_graph_runner = None
                            logits, past = forward(
                                torch.tensor([[picked]], dtype=torch.long),
                                past_key_values=past,
                                prefetch_next=(generated + 1 < max_new_tokens),
                                cache_position=torch.tensor([cursor], dtype=torch.long),
                                prefill=False,
                            )
                        self._commit_develop(1)
                        cursor += 1
                        t_anchor = getattr(self, "_active_thought_anchor", None)
                        if t_anchor is not None:
                            logits = t_anchor.transform_logits(logits, past, generated)
                            t_anchor.on_step_committed(past, 1)
                        fds_prep = fds_mon.prepare_logits(logits[0]) if fds_mon is not None else None
                        previous_id = picked
                        picked = self._sample_next_token(logits[0], gen_history)
                        if contact is not None and contact.frozen is not None:
                            picked = contact.step(self, previous_id, picked)
                        if fds_mon is not None and fds_prep is not None:
                            fds_mon.commit_token(fds_prep, picked)
                        if graph_runner is None and moe_graph_runner is None:
                            del logits
                        all_ids.append(picked)
                        gen_history.append(picked)
                        generated += 1
                        passes += 1
                        if pause is not None:
                            pause.commit(past, cursor)
                        yield {"kind": "tokens", "new_ids": [picked]}
                finally:
                    decode_kv_reads = kv_reads.finish()
                    graph_session.close()
                    self._diagnostics['cudagraph_windows'] = {
                        'events':list(graph_session.events),'counters':dict(graph_counts)}
                    if moe_graph_runner is not None:
                        self.last_moe_draft_stats = {
                            "mode": "fast_draft",
                            "num_layers": moe_graph_runner.num_layers,
                            "draft_equal_steps": moe_graph_runner.draft_equal_steps,
                            "draft_split_exact_steps": moe_graph_runner.draft_split_exact_steps,
                            "miss_mass_threshold": moe_split_thr,
                        }
                        moe_graph_runner.close(sync_back=True)
                        moe_graph_runner = None
                self._sync_compute()
                dec_s = time.perf_counter() - t_dec0
        finally:
            self.engine._step_cancel_check = None

        yield {
            "kind": "final_state",
            "all_ids": all_ids,
            "past": past,
            "last_fed_h": None,
            "consumed_tokens": cursor,
            "prefill_ms": prefill_ms,
            "decode_s": dec_s,
            "decode_tokens": max(0, generated - 1),
            "backbone_passes": passes,
            "decode_kv_reads": decode_kv_reads,
            "spec_gate": {"overall_accept_rate_pct": 0.0, "mtp_accept_rate_pct": 0.0,
                          **({"cudagraph_windows": list(graph_session.events)}
                             if getattr(self, "graph_attention", "sdpa") == "tiled" else {})},
            "kv_offloaded": bool(getattr(past, "is_quintessentia_offloaded", False)),
            "kv_gpu_layers": int(getattr(past, "gpu_kv_layer_count", 0)),
            "kv_offloaded_layers": int(getattr(past, "offloaded_kv_layer_count", 0)),
            "kv_promoted_layers": int(getattr(past, "promoted_layers_count", 0)),
        }

    def _stream_token_ids(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_on_eos: bool,
        cached_prefix_len: int,
        past_kv: Any,
        cancel_check: Callable[[], bool] | None = None,
        compaction_store: Any = None,
        outcome: PrefillOutcome | None = None,
    ) -> Iterator[dict[str, Any]]:
        if not self.fast_qwen:
            sampling = getattr(self, "_active_sampling", None)
            is_stochastic = bool(sampling is not None and float(sampling.temperature) > 0.0)
            diag = getattr(self, "mtp_diagnosis", None)
            # On stochastic chat turns (temp > 0), NativeMTPHead runs exact Leviathan/Chen stochastic
            # speculative decoding inside GeneralSpeculation (with StaticDenseMTPGraphRunner CUDAGraph!).
            # Only bypass GeneralSpeculation on temp > 0 when there is NO native MTP head.
            has_native_mtp = bool(self.speculator is not None and getattr(self.speculator, "native", None) is not None)
            use_cudagraph_for_chat = bool(
                is_stochastic
                and not has_native_mtp
                and diag is not None
                and diag.supports_dense_cudagraph
            )
            if self.speculator is not None and not use_cudagraph_for_chat:
                yield from self.speculator.stream(prompt_ids, max_new_tokens, stop_on_eos,
                    cached_prefix_len, past_kv, cancel_check, compaction_store=compaction_store)
                return
            if self.speculator is not None and getattr(self.speculator, "native", None) is not None:
                try:
                    self.speculator.native.reset()
                except Exception as exc:
                    if not hasattr(self, "_diagnostics") or self._diagnostics is None:
                        self._diagnostics = {}
                    self._diagnostics["native_mtp_reset_error"] = str(exc)
                    _warn_runtime_once("native_mtp_reset", f"Native MTP reset failed: {exc}")
            yield from self._stream_bf16(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                stop_on_eos=stop_on_eos,
                cancel_check=cancel_check,
                cached_prefix_len=cached_prefix_len,
                past_kv=past_kv,
                disk_l3_store=compaction_store,
                outcome=outcome,
            )
            return
        eos_ids = self._effective_eos_token_ids()
        check = self._make_cancel_checker(cancel_check)
        all_ids = list(prompt_ids)
        gen_history_fq: list[int] = list(getattr(self, "_resumed_output_ids", ()))
        tail_ids = prompt_ids[cached_prefix_len:]
        assert len(tail_ids) >= 1
        past = None

        # The legacy fast Qwen verifier is greedy only. Use the ordinary
        # sampler for a non-greedy develop request on this backend.
        relations = getattr(self, "_turn_relations", None)
        cfg = getattr(self, "_active_sampling", None)
        needs_sampler = relations is not None and cfg is not None and not cfg.is_greedy_plain
        if not self.mtp_enabled or self.mtp_head is None or self.draft_vocab is None or needs_sampler:
            with torch.no_grad():
                self._reset_compute_peaks()
                self._sync_compute()
                t_pre0 = time.perf_counter()
                picked, past, last_fed_h, _ = self._prefill(
                    tail_ids, past_kv, use_mtp=False, check=check, prefetch_next=max_new_tokens > 1
                )
                all_ids.append(picked)
                gen_history_fq.append(picked)
                self._sync_compute()
                prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
                yield {"kind": "tokens", "new_ids": [picked]}

                generated_count = 1
                passes = 0
                self._sync_compute()
                t_dec0 = time.perf_counter()
                while generated_count < max_new_tokens:
                    if stop_on_eos and picked in eos_ids:
                        break
                    check("decode")
                    lg, past = forward_step_all_logits(
                        self.engine,
                        torch.tensor([[picked]], dtype=torch.long),
                        past_key_values=past,
                        prefetch_next=(generated_count + 1 < max_new_tokens),
                    )
                    last_fed_h = self.captured["post_norm"][:, -1:, :].clone()
                    self._commit_develop(1)
                    t_anchor = getattr(self, "_active_thought_anchor", None)
                    if t_anchor is not None:
                        lg = t_anchor.transform_logits(lg, past, generated_count)
                        t_anchor.on_step_committed(past, 1)
                    picked = self._sample_next_token(lg[0, -1], gen_history_fq)
                    del lg
                    all_ids.append(picked)
                    gen_history_fq.append(picked)
                    generated_count += 1
                    passes += 1
                    yield {"kind": "tokens", "new_ids": [picked]}
                self._sync_compute()
                dec_s = time.perf_counter() - t_dec0

            yield {
                "kind": "final_state",
                "all_ids": all_ids,
                "past": past,
                "last_fed_h": last_fed_h,
                "consumed_tokens": len(all_ids) - 1,
                "prefill_ms": prefill_ms,
                "decode_s": dec_s,
                "decode_tokens": max(0, generated_count - 1),
                "backbone_passes": passes,
                "spec_gate": {"overall_accept_rate_pct": 0.0, "mtp_accept_rate_pct": 0.0},
            }
            return

        gate = QuintessentiaSpecGate(max_drafts=self.max_drafts, force_off=False)
        self.draft_vocab.begin_request(prompt_ids, cached_prompt_tokens=cached_prefix_len)
        if cached_prefix_len == 0:
            self.mtp_head.reset_cache()

        with torch.no_grad():
            self._reset_compute_peaks()
            self._sync_compute()
            t_pre0 = time.perf_counter()
            picked, past, last_fed_h_post, mtp_draft = self._prefill(
                tail_ids, past_kv, use_mtp=True, check=check, prefetch_next=True
            )
            d1, p1, last_mtp_norm = mtp_draft
            all_ids.append(picked)
            self.draft_vocab.observe_picked_token(picked)
            self._sync_compute()
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
            yield {"kind": "tokens", "new_ids": [picked]}

            generated_count = 1
            backbone_passes = 0
            self._sync_compute()
            t_dec0 = time.perf_counter()

            while generated_count < max_new_tokens:
                if stop_on_eos and picked in eos_ids:
                    break
                check("decode")
                rem = max_new_tokens - generated_count

                lkp = quintessentia_spec_lookup(all_ids, max_drafts=min(self.max_drafts, rem))
                if lkp and (not gate.verifies[gate.SRC_LOOKUP] or
                            gate.expected_gain(gate.SRC_LOOKUP, [None] * len(lkp)) >=
                            gate.expected_gain(gate.SRC_MTP, [p1])):
                    src = QuintessentiaSpecGate.SRC_LOOKUP
                    cand_drafts = lkp[: min(self.max_drafts, rem)]
                    cand_probs = [None] * len(cand_drafts)
                else:
                    src = QuintessentiaSpecGate.SRC_MTP
                    cand_drafts = [d1]
                    cand_probs = [p1]
                    if rem >= 2 and gate.should_draft_second_mtp(p1):
                        t_m2 = time.perf_counter()
                        d2, p2, _ = self.mtp_head.draft_more(last_mtp_norm, d1)
                        gate.record_draft_cost(src, time.perf_counter() - t_m2)
                        cand_drafts.append(d2)
                        cand_probs.append(p2)

                k_use = min(rem - 1, gate.pick_depth(src, cand_probs)) if rem > 1 else 0
                drafts = cand_drafts[:k_use]
                probs_used = cand_probs[:k_use]

                batch_tokens = [picked] + drafts
                step_t = torch.tensor([batch_tokens], dtype=torch.long)
                self.snap_mgr.active_capture = k_use > 0
                t_f0 = time.perf_counter()
                try:
                    logits_b, past = forward_step_all_logits(
                        self.engine,
                        step_t,
                        past_key_values=past,
                        prefetch_next=(generated_count + 1 < max_new_tokens),
                    )
                finally:
                    self.snap_mgr.active_capture = False
                h_post_b = self.captured["post_norm"]
                t_anchor = getattr(self, "_active_thought_anchor", None)
                if t_anchor is not None:
                    logits_b = t_anchor.transform_logits(logits_b, past, generated_count)

                if relations is None:
                    row_preds = logits_b[0].argmax(dim=-1).tolist()
                else:
                    row_preds = []
                    for j in range(k_use + 1):
                        prediction = relations.greedy(logits_b[0, j])
                        row_preds.append(prediction)
                        if (j == k_use or prediction != drafts[j]
                                or (stop_on_eos and prediction in eos_ids)):
                            break
                del logits_b
                gate.record_forward(1 + k_use, time.perf_counter() - t_f0)
                backbone_passes += 1

                step_emitted: list[int] = []
                accepted = 0
                hit_eos = False
                for j in range(k_use):
                    if drafts[j] == row_preds[j]:
                        accepted += 1
                        all_ids.append(drafts[j])
                        step_emitted.append(drafts[j])
                        self.draft_vocab.observe_picked_token(drafts[j])
                        generated_count += 1
                        if stop_on_eos and drafts[j] in eos_ids:
                            hit_eos = True
                            break
                    else:
                        break

                judged = accepted if (accepted == k_use or hit_eos) else (accepted + 1)
                if k_use > 0:
                    gate.record_result(src, judged=judged, accepted=accepted, probs=probs_used)

                self.snap_mgr.rollback_to_accepted(past, accepted_drafts=accepted, total_drafts=k_use)
                self._commit_develop(1 + accepted)
                if t_anchor is not None:
                    t_anchor.on_step_committed(past, accepted + (0 if (hit_eos or generated_count >= max_new_tokens) else 1))

                if hit_eos or generated_count >= max_new_tokens:
                    if accepted > 0:
                        self.mtp_head.commit_and_draft_first(h_post_b[:, :accepted, :].clone(), drafts[:accepted])
                    last_fed_h_post = h_post_b[:, accepted : accepted + 1, :].clone()
                    picked = all_ids[-1]
                    if step_emitted:
                        yield {"kind": "tokens", "new_ids": step_emitted}
                    break

                bonus_tok = row_preds[accepted]
                all_ids.append(bonus_tok)
                step_emitted.append(bonus_tok)
                self.draft_vocab.observe_picked_token(bonus_tok)
                generated_count += 1
                picked = bonus_tok
                last_fed_h_post = None
                yield {"kind": "tokens", "new_ids": step_emitted}

                mtp_tokens = drafts[:accepted] + [bonus_tok]
                if stop_on_eos and bonus_tok in eos_ids:
                    self.mtp_head.commit_and_draft_first(h_post_b[:, : accepted + 1, :].clone(), mtp_tokens)
                    break

                if generated_count < max_new_tokens:
                    d1, p1, last_mtp_norm = self.mtp_head.commit_and_draft_first(
                        h_post_b[:, : accepted + 1, :].clone(), mtp_tokens
                    )
                else:
                    self.mtp_head.commit_and_draft_first(h_post_b[:, : accepted + 1, :].clone(), mtp_tokens)
                del h_post_b

            self._sync_compute()
            dec_s = time.perf_counter() - t_dec0

        yield {
            "kind": "final_state",
            "all_ids": all_ids,
            "past": past,
            "last_fed_h": last_fed_h_post,
            "prefill_ms": prefill_ms,
            "decode_s": dec_s,
            "decode_tokens": max(0, generated_count - 1),
            "backbone_passes": backbone_passes,
            "spec_gate": gate.summary(),
        }

    @torch.inference_mode()
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int | None = 1024,
        enable_thinking: bool = True,
        use_session_cache: bool = False,
        stop_on_eos: bool = True,
        cancel_check: Callable[[], bool] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        penalty_window: int = 256,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        compaction: bool = False,
        pause_id: str | None = None,
        resume_id: str | None = None,
        pause_owner: str = "",
        relation_mode: str | None = None,
        outcome: VerifiedOutcome | None = None,
        analysis_window: int = 0,
        analysis_level: int = 1,
        review_sections: tuple[str, str, str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Streams UTF-8-safe `thinking` and `answer` deltas, followed by a `done` telemetry packet.

        Pass ``max_new_tokens=0`` (or ``None``) for unlimited generation up to natural EOS or the
        model's context window. ``cancel_check`` is polled before every prefill chunk, every decode
        step and, outside resumable mode, at streamed layer boundaries. A resumable
        request keeps only verified tokens and a complete checkpoint when possible.
        Speculative state is discarded even when a KV prefix can be reused.

        For a stateless, greedy, single-value task, a local VerifiedOutcome
        can confirm one prefill proposal. Other requests decode normally.
        In direct reciprocal, evidence, revisit, prefix, probe or meeting Develop, review_sections declares three
        line prefixes for a provisional claim, a check, and a conclusion.
        Evidence additionally requires an admissible refutation in the
        declared strict-order problem before switching the output reading.
        It neither edits the prompt nor requires a particular output token.
        """
        proposal = PrefillOutcome(outcome) if outcome is not None else None
        observer = None
        if analysis_window:
            from src.strategy_observer import StrategyObserver
            observer = StrategyObserver(analysis_window, analysis_level)
        from src.relational_state import check_mode
        requested = check_mode(getattr(self, "relation_mode", "original") if relation_mode is None else relation_mode)
        # Tool availability belongs to the chat template, not the decoder mode.
        # Keep isolated summaries on the original operator.
        effective_mode = "original" if compaction else requested
        selective = effective_mode == "develop" and getattr(self, "_selective_transfer", False)
        contact = None
        review = None
        if review_sections is not None and effective_mode == "develop":
            from .provisional_read import validate
            validate(review_sections)
        development = None
        # The client owns each summary. Never reuse or park its prompt, including on retry.
        if compaction:
            use_session_cache = False
        eos_ids = self._effective_eos_token_ids()
        check = self._make_cancel_checker(cancel_check)
        self.generations_started += 1
        from src.execution_feedback import ExecutionFeedback
        from .paused_turn import PausePoint, request_digest
        if resume_id is not None and (not use_session_cache or not self.can_resume_turn(
                resume_id, messages, enable_thinking, tools, tool_choice, pause_owner)):
            raise ValueError("No matching paused request")
        pause_id = (pause_id or resume_id) if use_session_cache else None
        resume = getattr(self, "_paused_turn", None) if resume_id is not None else None
        if resume is not None and getattr(resume, "relation_mode", "original") != effective_mode:
            raise ValueError("Paused request belongs to another relation_mode")
        fingerprint = request_digest(messages, enable_thinking, tools, tool_choice, pause_owner) if pause_id else None
        point = PausePoint() if pause_id else None
        restored = resume.generated if resume is not None else []
        prompt_ids = None
        raw_gen_ids = []
        feedback = ExecutionFeedback(getattr(self, "execution_feedback", "off"))
        # A tight KV placement can shrink this turn's chunk without changing
        # the configured size or carrying pressure into the next request.
        self._kv_chunk_cap = max(1, int(self.prefill_chunk_tokens))
        self._prefix_trace = {}
        self._prefill_plan_trace = {}
        completed = False
        compaction_store = None
        inner = None
        final_info: dict[str, Any] = {}
        auto_anchor_installed = False
        active_anchor_ref = getattr(self, "_active_thought_anchor", None)
        sampling_cfg = SamplingConfig(
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            presence_penalty=float(presence_penalty),
            penalty_window=int(penalty_window),
            seed=seed,
        )
        from src.rssf_dynamic_operators import _RSSF_ENABLED_OVERRIDE as _prev_rssf_override, set_rssf_balance_enabled
        _rssf_scoped = not bool(getattr(self, "enable_rssf_balance", True))
        if _rssf_scoped:
            set_rssf_balance_enabled(False)
        try:
            check("queue")
            if max_new_tokens is not None and int(max_new_tokens) < 0:
                raise ValueError("max_new_tokens must be >= 0 (0 = unlimited until EOS)")
            unlimited_tokens = (max_new_tokens is None) or (int(max_new_tokens) == 0)
            plan_reserve_tokens = 4096 if unlimited_tokens else int(max_new_tokens)
            if effective_mode == "develop" and not selective:
                from src.develop_state import DevelopState
                development = DevelopState(self.engine.model)
            # Token text can be replayed. Recurrent state, MTP and KV are
            # valid only for the forward operator that produced them.
            # Later K/V can contain a conditional read. An exact paused
            # continuation owns those rows. A fresh question cannot use them.
            previous_source = getattr(getattr(self.session, "develop_user_span", None), "source", None)
            if use_session_cache and (
                    getattr(self.session, "relation_mode", "original") != effective_mode
                    or (previous_source is not None and previous_source.blocked and resume is None)):
                self.session.reset()
                self._session_router_evidence = None
                self._session_thought_anchor = None
                self.session.relation_mode = effective_mode
            had_prior_archive = bool(
                use_session_cache and len(self.session.fed) > 0 and self.session.parked_backbone is not None
            )
            self._resuming_turn = resume
            self._reset_turn_strategy()
            prompt_ids, cached_len, past_kv, unpark_ms = self._prepare_prompt_and_cache(
                messages, enable_thinking=enable_thinking, use_session_cache=use_session_cache,
                max_new_tokens=plan_reserve_tokens, tools=tools, tool_choice=tool_choice,
            )
            self._resuming_turn = None
            if (use_session_cache and resume is not None and feedback.mode == "active"
                    and cached_len and self._last_ledger_recovery.get("recovery_mode") == "paused_kv"):
                feedback.prompt.restore(resume.router_evidence, prompt_ids, cached_len)
            if restored:
                # The unconsumed suffix belongs to the partial answer. Replaying
                # it is not evidence for the original user prompt. A token-only
                # fallback cannot safely split a mixed prompt/answer chunk.
                feedback.finish_prefill()
            if use_session_cache:
                self._discard_paused_turn()
            self._pause_point = point
            if point is not None and past_kv is not None:
                point.commit(past_kv, cached_len)
            if (use_session_cache and resume is None and feedback.mode == "active" and cached_len
                    and self._last_ledger_recovery.get("kind") == "exact_continuation"):
                feedback.prompt.restore(getattr(self, "_session_router_evidence", None), prompt_ids, cached_len)
            if not compaction:
                self._session_router_evidence = None
            self._attach_feedback(feedback)
            self._turn_relations = None  # no post-logit votes in either execution path
            self._develop_history = None
            if development is not None:
                prefix = getattr(self.session, "develop_prefix", None) if cached_len else None
                if cached_len and (prefix is None or len(prefix) != cached_len):
                    raise ValueError("Missing matching Develop history for KV prefix")
                paused_kv = (resume is not None and cached_len > 0 and
                             self._last_ledger_recovery.get("recovery_mode") == "paused_kv")
                strategy_start = (self.session.develop_start if paused_kv else
                                  self._develop_request_start(
                                      messages, resume.prompt if resume is not None else prompt_ids,
                                      cached_len, enable_thinking))
                user_span = None
                if self._rooted_develop_transfer:
                    from .develop_root import locate_user
                    user_span = locate_user(
                        self.tokenizer, messages, resume.prompt if resume is not None else prompt_ids,
                        thinking=enable_thinking, tools=tools, choice=tool_choice, cached=cached_len,
                        previous=getattr(self.session, "develop_user_span", None),
                        dialogue=self._develop_dialogue and not compaction,
                        linked=getattr(self, "_linked_develop_transfer", False),
                        scoped=getattr(self, "_scoped_develop_transfer", False))
                    # On a cold pass the question must always start from the
                    # same history boundary, regardless of *later* messages.
                    # Otherwise a tool suffix can change how the same user
                    # tokens are chunked and which system votes reach them.
                    # Exact pauses preserve their own boundary and working votes.
                    if not paused_kv and user_span is not None:
                        strategy_start = max(cached_len, user_span.start)
                development.enable_history(
                    max(int(self.prefill_chunk_tokens), int(getattr(self, "max_drafts", 0)) + 1, 64),
                    self.engine.device, prefix=prefix, park=use_session_cache,
                    bounded_transfer=self._bounded_develop_transfer,
                    rooted=self._rooted_develop_transfer, user_span=user_span,
                    shared=self._shared_develop_transfer,
                    coupled=self._coupled_develop_transfer,
                    linked=getattr(self, "_linked_develop_transfer", False),
                    scoped=getattr(self, "_scoped_develop_transfer", False),
                    strategy_start=strategy_start,
                    replay_from=self.session.develop_replay_from if paused_kv else None)
                self._develop_history = development.history
                if development.history.scoped:
                    from .source_scope import make_scope
                    development.bind_scope(self.engine, make_scope(
                        self.tokenizer, messages, user_span, prompt_ids, cached_len))
                    if (getattr(self, "_conditional_develop_transfer", False)
                            and (development.history.scope is not None or
                                 getattr(self, "_event_develop_transfer", False))
                            and not (use_session_cache or compaction or tools or tool_choice or resume
                                     or cached_len or enable_thinking or observer or self.fast_qwen
                                     or self.speculator or self.prefill_wavefront
                                     or self.thought_anchor_enabled or active_anchor_ref is not None
                                     or getattr(self.model_source, "_expert_loader", None) is not None
                                     or getattr(getattr(self.engine, "progressive", None), "gpu_enabled", False)
                                     or getattr(self.engine, "_cache_kwarg", None) not in ("cache", "past_key_values"))):
                        if (getattr(self, "_transition_develop_transfer", False)
                                and user_span is not None and outcome is None):
                            development.history.enable_transitions(
                                successors=getattr(self, "_successor_develop_transfer", False),
                                retain=getattr(self, "_retain_develop_transfer", False),
                                reciprocal=getattr(self, "_reciprocal_develop_transfer", False))
                        if development.history.scope is not None:
                            from .conditional_read import ConditionalRead, requirement
                            request = requirement(self.tokenizer, messages, development.history,
                                                  review=getattr(self, "_review_develop_transfer", False))
                            if request is not None:
                                development.history.conditional = ConditionalRead(request, user_span.source.blocked)
                        elif getattr(self, "_event_develop_transfer", False) and outcome is None:
                            from .event_read import attach
                            room = 0
                            if getattr(self, "_path_develop_transfer", False) and not unlimited_tokens:
                                limit = getattr(getattr(self, "plan", None), "max_context_tokens", 0)
                                room = max(0, int(limit or 0) - len(prompt_ids) - plan_reserve_tokens)
                            policy = getattr(self, "_develop_prefill", "natural")
                            alignment = {}
                            if getattr(self, "_grounded_develop_transfer", False) and policy != "natural":
                                alignment["prefill_policy"] = policy
                            attach(development.history, self.tokenizer, messages, prompt_ids, path_room=room,
                                   witness=getattr(self, "_witness_develop_transfer", False),
                                   endpoint=getattr(self, "_endpoint_develop_transfer", False),
                                   adjacent=getattr(self, "_adjacent_develop_transfer", False),
                                   contact_review=getattr(self, "_contact_develop_transfer", False),
                                   common=getattr(self, "_common_develop_transfer", False),
                                   directed=getattr(self, "_directed_develop_transfer", False),
                                   grounded=getattr(self, "_grounded_develop_transfer", False),
                                   roles=getattr(self, "_roles_develop_transfer", False), **alignment)
                        # Reserve a second reading only within the window already
                        # budgeted by plan_kv_cache. Never replace a source view.
                        h = development.history
                        if (review_sections is not None and h.reciprocal
                                and getattr(h, "conditional", None) is None
                                and h.scope is None and not paused_kv and not pause_id
                                and not unlimited_tokens and 0 < max_new_tokens <= 2048
                                and messages and messages[-1].get("role") == "user"):
                            if getattr(self, "_evidence_develop_transfer", False):
                                from .review_evidence import EvidenceRead, declared_task
                                task = declared_task(messages, review_sections)
                                if task is not None and getattr(self, "_revisit_develop_transfer", False):
                                    from .revisit_read import RevisitRead, operands
                                    limit = getattr(getattr(self, "plan", None), "max_context_tokens", 0)
                                    spare = int(limit or 0) - len(prompt_ids) - plan_reserve_tokens
                                    parts = operands(self.tokenizer, messages[-1]["content"], task, spare)
                                    if parts is not None:
                                        reader = RevisitRead
                                        if (getattr(self, "_prefix_develop_transfer", False)
                                                and sampling_cfg.is_greedy_plain):
                                            from .prefix_read import PrefixRead
                                            reader = PrefixRead
                                            if getattr(self, "_probe_develop_transfer", False):
                                                from .question_probe import ProbeRead
                                                reader = ProbeRead
                                                if getattr(self, "_meeting_develop_transfer", False):
                                                    from .meeting_read import MeetingRead
                                                    from functools import partial
                                                    reader = partial(MeetingRead.build, spare=spare)
                                        h.conditional = reader(self.tokenizer, review_sections,
                                                               prompt_ids, task, parts)
                                elif task is not None:
                                    h.conditional = EvidenceRead(self.tokenizer, review_sections, len(prompt_ids), task)
                            else:
                                from .provisional_read import ProvisionalRead
                                h.conditional = ProvisionalRead(self.tokenizer, review_sections, len(prompt_ids))
                if observer is not None:
                    if self._shared_develop_transfer and observer.level > development.history.shared.width:
                        raise ValueError("analysis_level exceeds shared centre depth")
                    observer.bind(development.history.layers, self.engine.device)
                    development.history.observer = observer
                development.install()
            gb = getattr(self, "generation_balance", None)
            if gb is not None:
                try:
                    entry_free_b, entry_total_b, entry_sec_b = 0, 1, None
                    if self.engine is not None and getattr(self.engine, "device", None) is not None and self.engine.device.type == "cuda" and torch.cuda.is_available():
                        from .runtime_config import _query_physical_avail_vram
                        c_free, c_tot = torch.cuda.mem_get_info(self.engine.device)
                        p_free, p_tot = _query_physical_avail_vram(self.engine.device, getattr(self, "plan", None))
                        entry_free_b = int(p_free if p_free is not None else c_free)
                        entry_total_b = int(p_tot if (p_tot and p_tot > 0) else c_tot)
                        entry_sec_b = int(c_free)
                    else:
                        import psutil
                        vm = psutil.virtual_memory()
                        entry_free_b, entry_total_b = int(vm.available), int(vm.total)
                    cal = getattr(self, "calibration", None)
                    pcie_v = float(cal["pcie_h2d_gb_s"]) if (isinstance(cal, dict) and isinstance(cal.get("pcie_h2d_gb_s"), (int, float))) else None
                    n_off = int(getattr(past_kv, "offloaded_kv_layer_count", 0)) if past_kv is not None else 0
                    n_gpu = int(getattr(past_kv, "gpu_kv_layer_count", 0)) if past_kv is not None else 0
                    off_ratio = (float(n_off) / float(n_off + n_gpu)) if (n_off + n_gpu) > 0 else 0.0
                    gb.begin_turn(
                        prompt_tokens=len(prompt_ids),
                        cached_prefix_tokens=cached_len,
                        had_prior_archive=had_prior_archive,
                        free_bytes=entry_free_b,
                        total_bytes=max(1, entry_total_b),
                        reserve_bytes=max(192 * MiB, int(entry_total_b * 0.05)),
                        secondary_free_bytes=entry_sec_b,
                        pcie_gb_s=pcie_v,
                        offload_ratio=off_ratio,
                    )
                except Exception:
                    pass
            if unlimited_tokens:
                lim = self.runtime_limits(busy=True)
                model_ctx = int(lim.get("effective_context_length") or lim.get("native_context_length") or 32768)
                eff_max_new = max(1, min(32768, max(2048, model_ctx - len(prompt_ids))))
            else:
                eff_max_new = int(max_new_tokens)

            self._active_sampling = sampling_cfg
            if sampling_cfg.seed is not None and sampling_cfg.temperature > 0.0:
                rng_dev = self.engine.device if getattr(self.engine, "device", None) is not None else torch.device("cpu")
                gen_rng = torch.Generator(device=rng_dev)
                gen_rng.manual_seed(int(sampling_cfg.seed))
                self._sampling_rng = gen_rng
            else:
                self._sampling_rng = None
            if self.thought_anchor_enabled and active_anchor_ref is None:
                from .thought_buffer import InitialProbabilityAnchor
                # M8 contains evolving probabilities and split leaves. Even
                # an exact chat continuation has a new first distribution.
                active_anchor_ref = InitialProbabilityAnchor(
                    mirror_mode=(self.q1_graphify_feedback == "mirror_scales"),
                )
                self._active_thought_anchor = active_anchor_ref
                auto_anchor_installed = True
            if self.probability_bus is not None and active_anchor_ref is not None:
                self.probability_bus.bind(initial_anchor=active_anchor_ref)

            started_in_think = bool(getattr(self, "_last_prompt_opened_think", enable_thinking))
            template = str(getattr(self.tokenizer, "chat_template", ""))
            if (getattr(self.engine.config, "model_type", "") == "gpt_oss"
                    or "<|channel|>" in template or "<|meta_sep|>" in template):
                from .stream_channels import HarmonyStreamSplitter
                splitter = HarmonyStreamSplitter(self.tokenizer.decode(prompt_ids[-256:], skip_special_tokens=False))
            else:
                splitter = _IncrementalThinkSplitter(start_in_thinking=started_in_think)
            clean_gen_ids: list[int] = []
            raw_gen_ids: list[int] = []
            committed_tok_idx = 0
            thinking_acc: list[str] = []
            answer_acc: list[str] = []
            hud_beacon = getattr(self, "_hud_beacon", None)
            if hud_beacon is not None:
                hud_beacon.begin_turn(len(prompt_ids), cached_len)

            if compaction:
                # A fragment can spill during prefill or decode. Give it its own lazy directory
                # even under speculative decoding, where the default store is process-wide.
                from .kv_disk_l3 import TempDiskKVL3Store
                compaction_store = TempDiskKVL3Store()
            # Repetition penalties depend on verified output tokens. The
            # predictor and the sampling strategy are freshly initialized.
            self._resumed_output_ids = tuple(restored)
            tracker = getattr(self, "survivor_tracker", None)
            feedback.network.begin_paths(tracker, active_anchor_ref)
            if selective:
                from .selective_contact import Contact
                limit = int(getattr(self.plan, "max_context_tokens", 0) or 0)
                contact = Contact(self.tokenizer, len(prompt_ids), limit)
                self._selective_contact = contact
                contact.observer = observer
                if (not (tools or tool_choice or started_in_think or enable_thinking
                         or restored or cached_len or pause_id or resume_id or unlimited_tokens
                         or self.fast_qwen or (self.speculator is not None and review_sections)
                         or self.prefill_wavefront
                         or self.thought_anchor_enabled or active_anchor_ref is not None
                         or self.enable_fds_monitor or os.environ.get("QUINTESSENTIA_FDS_MONITOR")=="1"
                         or getattr(self.model_source, "_expert_loader", None) is not None
                         or getattr(getattr(self.engine, "progressive", None), "gpu_enabled", False))
                        and sampling_cfg.is_greedy_plain and stop_on_eos
                        and self.plan.full_residency and not getattr(self.plan,"streamed_lm_head",False)
                        and getattr(self.engine,"_cache_kwarg",None) in ("cache","past_key_values")):
                    contact.plan(messages, review_sections)
                policy = getattr(self, "open_review_policy", "off")
                if (policy != "off" and contact.kind == "native" and not review_sections
                        and (policy != "incremental" or (
                            sampling_cfg.is_greedy_plain and not started_in_think
                            and not enable_thinking and not unlimited_tokens and observer is None))
                        and not (restored or resume_id or tools or tool_choice or proposal
                                 or self.fast_qwen or self.prefill_wavefront
                                 or self.thought_anchor_enabled or active_anchor_ref is not None
                                 or self.enable_fds_monitor or os.environ.get("QUINTESSENTIA_FDS_MONITOR")=="1"
                                 or getattr(self.model_source, "_expert_loader", None) is not None
                                 or getattr(getattr(self.engine,"progressive",None),"gpu_enabled",False))
                        and stop_on_eos and isinstance(splitter, _IncrementalThinkSplitter)
                        and (self.plan.full_residency or self.engine.device.type == "cpu")
                        and not getattr(self.plan, "streamed_lm_head", False)
                        and getattr(self.engine, "_cache_kwarg", None) in ("cache","past_key_values")
                        and messages and isinstance(messages[-1], dict)
                        and messages[-1].get("role") == "user"
                        and all(isinstance(m,dict) and set(m)=={"role","content"}
                                and m["role"] in ("user","assistant","system")
                                and isinstance(m["content"],str) for m in messages)):
                    if policy == "incremental":
                        from .incremental_review import IncrementalReview
                        review = IncrementalReview(self, prompt_ids, limit, eff_max_new,
                                                   started_in_think, policy, check)
                    else:
                        from .open_review import OpenReview
                        review = OpenReview(self, len(prompt_ids), limit, eff_max_new,
                                            started_in_think, policy, check)
                    self._open_review = review
            allow_proposal = (
                proposal is not None and not (use_session_cache or compaction or tools or tool_choice
                    or started_in_think or enable_thinking or restored or cached_len or pause_id or resume_id)
                and effective_mode == "original" and sampling_cfg.is_greedy_plain and stop_on_eos
                and isinstance(splitter, _IncrementalThinkSplitter)
                and not self.fast_qwen and self.speculator is None and not self.prefill_wavefront
                and getattr(self.model_source, "_expert_loader", None) is None
                and not getattr(self.plan, "streamed_lm_head", False)
                and (
                    (self.plan.full_residency and getattr(self.engine, "progressive", None) is None)
                    or (self.engine.device.type == "cpu" and
                        not getattr(getattr(self.engine, "progressive", None), "gpu_enabled", False))
                )
            )
            inner = self._stream_token_ids(
                prompt_ids,
                max_new_tokens=eff_max_new,
                stop_on_eos=stop_on_eos,
                cached_prefix_len=cached_len,
                past_kv=past_kv,
                cancel_check=cancel_check,
                compaction_store=compaction_store,
                **({"outcome": proposal} if allow_proposal else {}),
            )
            del past_kv
            if review is not None:
                inner = review.stream(inner, use_session_cache)
            events = feedback.decode.measure(inner)
            if restored:
                # Replace the partial assistant message, including a possibly
                # truncated network chunk. No previous tool is executed here.
                from itertools import chain
                events = chain(({"kind": "tokens", "new_ids": restored, "replayed": True},), events)
            for ev in events:
                if ev["kind"] == "tokens":
                    new_ids = ev["new_ids"]
                    if new_ids and not ev.get("replayed"):
                        feedback.network.committed_paths(tracker, active_anchor_ref)
                    raw_gen_ids.extend(new_ids)
                    if observer is not None:
                        observer.emitted(len(new_ids), ev.get("replayed", False), len(raw_gen_ids))
                    emitted_delta = False
                    for tid in new_ids:
                        if tid not in eos_ids:
                            clean_gen_ids.append(tid)
                    if len(clean_gen_ids) > committed_tok_idx:
                        if committed_tok_idx >= 4:
                            ctx_ids = clean_gen_ids[committed_tok_idx - 4 : committed_tok_idx]
                            win_ids = clean_gen_ids[committed_tok_idx - 4 :]
                            ctx_s = self.tokenizer.decode(ctx_ids, skip_special_tokens=False)
                            win_s = self.tokenizer.decode(win_ids, skip_special_tokens=False)
                            delta_cand = win_s[len(ctx_s) :] if win_s.startswith(ctx_s) else ""
                        else:
                            prev_s = (
                                self.tokenizer.decode(clean_gen_ids[:committed_tok_idx], skip_special_tokens=False)
                                if committed_tok_idx > 0
                                else ""
                            )
                            win_s = self.tokenizer.decode(clean_gen_ids, skip_special_tokens=False)
                            delta_cand = win_s[len(prev_s) :] if win_s.startswith(prev_s) else ""

                        if delta_cand and not delta_cand.endswith("�"):
                            committed_tok_idx = len(clean_gen_ids)
                            for phase, chunk in splitter.push(delta_cand, final=False):
                                if phase == "thinking":
                                    thinking_acc.append(chunk)
                                else:
                                    answer_acc.append(chunk)
                                if hud_beacon is not None:
                                    hud_beacon.on_tokens(
                                        len(raw_gen_ids),
                                        "" if compaction else "".join(answer_acc),
                                        "" if compaction else "".join(thinking_acc),
                                        phase=phase,
                                    )
                                emitted_delta = True
                                yield {"type": "delta", "phase": phase, "text": chunk, "tokens": len(raw_gen_ids)}
                    if not emitted_delta:
                        yield {"type": "progress", "phase": splitter.phase, "tokens": len(raw_gen_ids)}
                elif ev["kind"] == "final_state":
                    final_info = ev
            inner = None

            # Flush any remaining uncommitted tokens & buffered tail characters
            rem_raw = (
                self.tokenizer.decode(clean_gen_ids[committed_tok_idx:], skip_special_tokens=False)
                if len(clean_gen_ids) > committed_tok_idx
                else ""
            )
            for phase, chunk in splitter.push(rem_raw, final=True):
                if phase == "thinking":
                    thinking_acc.append(chunk)
                else:
                    answer_acc.append(chunk)
                yield {"type": "delta", "phase": phase, "text": chunk, "tokens": len(raw_gen_ids)}

            metric_device = self._gpu_metric_device()
            peak_vram_mib = round(torch.cuda.max_memory_allocated(metric_device) / MiB, 2) if metric_device is not None else 0.0
            dec_tokens = int(final_info.get("decode_tokens", 0))
            dec_s = float(final_info.get("decode_s", 0.0))
            tok_per_s = round(dec_tokens / max(1e-6, dec_s), 2) if dec_tokens > 0 else 0.0
            passes = max(1, int(final_info.get("backbone_passes", 1)))
            answer_text = "".join(answer_acc)
            thinking_text = "".join(thinking_acc)

            if point is not None:
                point.writing()
            park_ms = 0.0
            has_past = final_info.get("past") is not None
            parked_turn = use_session_cache and has_past
            if parked_turn:
                park_ms = self.session.record_turn_end(
                    config=self.engine.config,
                    all_ids_full=final_info["all_ids"],
                    past_key_values=final_info["past"],
                    last_fed_h_post=final_info.get("last_fed_h"),
                    engine=self.engine,
                    mtp_head=self.mtp_head,
                    captured=self.captured,
                    chatml_think_format=bool(getattr(self, "_last_prompt_chatml_think", False)),
                    consumed_tokens=final_info.get("consumed_tokens"),
                )
                if development is not None and self.session.parked_backbone is not None:
                    history = development.history
                    # record_turn_end may forward a previously unfed tail to
                    # construct the next MTP bridge. It is now part of KV.
                    extra = len(self.session.fed) - history.cursor
                    if extra > 0:
                        history.commit(extra)
                    self.session.develop_prefix = history.snapshot(len(self.session.fed))
                    self.session.develop_user_span = history.user_span
                    self.session.develop_start = history.strategy_start
                    self.session.develop_replay_from = history.replay_from
                from .tool_calling import normalize_messages, parse_tool_calls, tools_signature
                norm_prompt_msgs = normalize_messages(messages, parse_tool_args_as_dict=False)
                self._session_prompt_messages = norm_prompt_msgs
                _, self._session_last_tool_calls = parse_tool_calls(
                    answer_text, tools=tools, allow_bare_json=bool(tools)
                )
                self._session_messages = [
                    *norm_prompt_msgs,
                    {"role": "assistant", "content": answer_text},
                ]
                self._session_tools_sig = tools_signature(tools, tool_choice)
                ledger_ref = getattr(self, "token_ledger", None)
                if ledger_ref is not None and ledger_ref.enabled:
                    rec_info = getattr(self, "_last_ledger_recovery", {}) or {}
                    ledger_ref.record_turn(
                        full_messages=self._session_messages,
                        all_token_ids=final_info["all_ids"],
                        prompt_token_len=len(prompt_ids) - len(restored),
                        committed_len=len(self.session.fed),
                        eos_ended=bool(raw_gen_ids and raw_gen_ids[-1] in eos_ids),
                        tools_sig=self._session_tools_sig,
                        chatml_think_format=bool(getattr(self, "_last_prompt_chatml_think", False)),
                        recovery_kind=str(rec_info.get("kind", "fresh")),
                        matched_turn_index=int(rec_info.get("matched_turn_index", -1)),
                    )
            if compaction_store is not None:
                spill_bytes = compaction_store.total_disk_bytes()
                spill_layers = int(getattr(final_info.get("past"), "disk_kv_layer_count", 0))
            final_info.pop("past", None)
            final_info.pop("last_fed_h", None)
            if not use_session_cache:
                self._release_transient_state()
            else:
                gc.collect()
                if self.engine.device.type == "cuda":
                    torch.cuda.empty_cache()
                    try:
                        from .runtime_config import _query_physical_avail_vram
                        q_avail, _ = _query_physical_avail_vram(self.engine.device, getattr(self, "plan", None))
                        if q_avail is not None:
                            self._idle_free_vram_bytes = q_avail
                    except Exception as exc:
                        self._diagnostics["idle_vram_probe_error"] = str(exc)
                        _warn_runtime_once("idle_vram_turn", f"Post-turn idle VRAM probe failed: {exc}")

            stopped_by_eos = bool(raw_gen_ids and raw_gen_ids[-1] in eos_ids)
            metrics = {
                "prompt_tokens": len(prompt_ids) - len(restored),
                "cached_prefix_tokens": cached_len,
                "prefix_trace": {
                    **self._prefix_trace, **self._prefill_plan_trace,
                    "effective_use_session_cache": use_session_cache, "has_past": has_past,
                    "save_skip_reason": ("compaction" if compaction else "disabled_by_request" if not use_session_cache
                                         else "missing_past" if not has_past else "incompatible_state"
                                         if not self.session.fed or self.session.parked_backbone is None
                                         or self.session.tainted else "none"),
                },
                "resumed_tokens": len(restored),
                "newly_generated_tokens": len(raw_gen_ids) - len(restored),
                "prefill_input_tokens": len(prompt_ids) - cached_len,
                "generated_tokens": len(raw_gen_ids),
                "stopped_by_eos": stopped_by_eos,
                "finish_reason": "stop" if stopped_by_eos else "length",
                "unpark_ms": round(unpark_ms, 2),
                "prefill_ms": round(float(final_info.get("prefill_ms", 0.0)), 2),
                "prefill_chunk_tokens": self.prefill_chunk_tokens,
                "decode_s": round(dec_s, 3),
                "decode_tok_per_s": tok_per_s,
                "avg_tokens_per_backbone_pass": round(dec_tokens / passes, 3) if dec_tokens > 0 else 1.0,
                "peak_vram_mib": peak_vram_mib,
                "park_to_ram_ms": round(park_ms, 2),
                "session_park_error": getattr(self.session, 'last_park_error', None),
                "parked_session_ram_mib": round(self.session.parked_bytes / MiB, 2),
                "spec_gate": final_info.get("spec_gate", {}),
                "sampling": sampling_cfg.as_dict(),
                "unlimited_tokens": unlimited_tokens,
                "kv_offloaded": bool(final_info.get("kv_offloaded", False)),
                "kv_gpu_layers": int(final_info.get("kv_gpu_layers", 0)),
                "kv_offloaded_layers": int(final_info.get("kv_offloaded_layers", 0)),
                "kv_promoted_layers": int(final_info.get("kv_promoted_layers", 0)),
            }
            if "decode_kv_reads" in final_info:
                metrics["decode_kv_reads"] = final_info["decode_kv_reads"]
            if proposal is not None:
                metrics["early_outcome"] = proposal.report()
                if proposal.accepted:
                    metrics["finish_reason"] = "verified_outcome"
            if "cudagraph_fallback_reason" in self._diagnostics:
                metrics["cudagraph_fallback_reason"] = self._diagnostics["cudagraph_fallback_reason"]
            if "moe_cudagraph_fallback_reason" in self._diagnostics:
                metrics["moe_cudagraph_fallback_reason"] = self._diagnostics["moe_cudagraph_fallback_reason"]
            progressive = getattr(self.engine, "progressive", None)
            if progressive is not None:
                metrics["progressive_execution"] = progressive.stats()
            ec = self.expert_cache_stats()
            if ec is not None:
                metrics["expert_cache"] = ec
            from src.quantized_projection import projection_stats
            metrics["packed_projections"] = projection_stats(self.engine.model)
            if getattr(self, "survivor_tracker", None) is not None:
                metrics["survivor_probability_path"] = self.survivor_tracker.stats()
            if getattr(self, "stanok_contour", None) is not None:
                metrics["stanok_contour"] = self.stanok_contour.stats()
            if getattr(self, "probability_bus", None) is not None:
                metrics["probability_bus"] = self.probability_bus.stats()
            if getattr(self, "cold_warmup_scale", None) is not None:
                metrics["cold_warmup_v4"] = self.cold_warmup_scale.stats()
            if getattr(self.engine, "q1_arena", None) is not None:
                metrics["q1_role_arena"] = self.engine.q1_arena.stats()
            if getattr(self, "mtp_diagnosis", None) is not None:
                metrics["mtp_diagnostics"] = self.mtp_diagnosis.to_dict()
            q1_lh = _q1_lm_head_telemetry(self.engine.model)
            if q1_lh is not None:
                metrics["q1_lm_head"] = q1_lh
            puz_ctrl = getattr(self.engine, "puzzle_controller", None)
            if puz_ctrl is not None:
                metrics["q1_puzzle_overlay"] = puz_ctrl.stats()
            if active_anchor_ref is not None:
                metrics["thought_anchor"] = active_anchor_ref.telemetry.summary()
            if getattr(self, "token_ledger", None) is not None:
                metrics["token_ledger"] = {
                    **self.token_ledger.stats(),
                    **dict(getattr(self, "_last_ledger_recovery", {}) or {}),
                }
            if getattr(self, "generation_balance", None) is not None:
                try:
                    end_free_b, end_total_b = 0, 1
                    if self.engine is not None and getattr(self.engine, "device", None) is not None and self.engine.device.type == "cuda" and torch.cuda.is_available():
                        from .runtime_config import _query_physical_avail_vram
                        c_free, c_tot = torch.cuda.mem_get_info(self.engine.device)
                        p_free, p_tot = _query_physical_avail_vram(self.engine.device, getattr(self, "plan", None))
                        end_free_b = int(p_free if p_free is not None else c_free)
                        end_total_b = int(p_tot if (p_tot and p_tot > 0) else c_tot)
                    else:
                        import psutil
                        vm = psutil.virtual_memory()
                        end_free_b, end_total_b = int(vm.available), int(vm.total)
                    cal = getattr(self, "calibration", None)
                    cal_dec = float(cal["decode_tok_per_s"]) if (isinstance(cal, dict) and isinstance(cal.get("decode_tok_per_s"), (int, float))) else None
                    gb_summary = self.generation_balance.finish_turn(
                        prompt_tokens=len(prompt_ids),
                        cached_prefix_tokens=cached_len,
                        generated_tokens=len(raw_gen_ids) - len(restored),
                        free_bytes=end_free_b,
                        total_bytes=max(1, end_total_b),
                        kv_offloaded_layers=int(final_info.get("kv_offloaded_layers", 0)),
                        kv_gpu_layers=int(final_info.get("kv_gpu_layers", 0)),
                        decode_tok_per_s=float(tok_per_s),
                        calibrated_decode_tok_per_s=cal_dec,
                    )
                    scales_bal: dict[str, Any] = {}
                    kv_bal = getattr(self, "_last_kv_placement_balance", None)
                    if kv_bal is not None:
                        scales_bal["kv_placement"] = kv_bal
                    q1_runner = getattr(self, "_q1_cubes_runner", None)
                    if q1_runner is not None and hasattr(q1_runner, "stats"):
                        tm_v4 = (q1_runner.stats() or {}).get("trunk_mirror_v4") or {}
                        if tm_v4.get("rssf_balance") is not None:
                            scales_bal["m0_trunk_q1"] = tm_v4["rssf_balance"]
                        tb = tm_v4.get("v4_trunk_breather") or {}
                        if isinstance(tb.get("m1"), dict) and tb["m1"].get("rssf_balance") is not None:
                            scales_bal["m1_trunk_load"] = tb["m1"]["rssf_balance"]
                        if isinstance(tb.get("m2"), dict) and tb["m2"].get("rssf_balance") is not None:
                            scales_bal["m2_trunk_pool"] = tb["m2"]["rssf_balance"]
                    if getattr(self, "cold_warmup_scale", None) is not None:
                        m3_bal = (self.cold_warmup_scale.stats() or {}).get("rssf_balance")
                        if m3_bal is not None:
                            scales_bal["m3_cold_warmup"] = m3_bal
                    if getattr(self, "survivor_tracker", None) is not None:
                        m6_bal = (self.survivor_tracker.stats() or {}).get("rssf_balance")
                        if m6_bal is not None:
                            scales_bal["m6_probability_path"] = m6_bal
                    if active_anchor_ref is not None and hasattr(active_anchor_ref, "mirror_stats"):
                        m8_bal = (active_anchor_ref.mirror_stats() or {}).get("rssf_balance")
                        if m8_bal is not None:
                            scales_bal["m8_thought_buffer"] = m8_bal
                    if isinstance(metrics.get("expert_cache"), dict):
                        imp = metrics["expert_cache"].get("imprint_overlay") or {}
                        for k_src, k_dst in (
                            ("m1_load_dispatcher", "m1_moe_load"),
                            ("m2_region_breathing_pool", "m2_moe_pool"),
                            ("m4_post_prefill_warmup", "m4_moe_warmup"),
                        ):
                            sub = imp.get(k_src)
                            if isinstance(sub, dict) and sub.get("rssf_balance") is not None:
                                scales_bal[k_dst] = sub["rssf_balance"]
                    ms7 = (metrics.get("spec_gate") or {}).get("mirror_spec")
                    if ms7 is None and isinstance(metrics.get("speculative_decoding"), dict):
                        ms7 = metrics["speculative_decoding"].get("mirror_speculation")
                    if isinstance(ms7, dict) and ms7.get("rssf_balance") is not None:
                        scales_bal["m7_speculation"] = ms7["rssf_balance"]
                    gb_summary["active_scales"] = scales_bal
                    metrics["rssf_generation_balance"] = gb_summary
                except Exception as exc:
                    self._diagnostics["rssf_summary_error"] = str(exc)
                    _warn_runtime_once("rssf_summary", f"RSSF balance summary failed: {exc}")
            if self.prefill_wavefront:
                metrics["prefill_wavefront"] = {"enabled": True, "windows": list(self._wavefront_windows)}
            pool = getattr(self, '_host_memory_pool', None)
            if pool is not None:
                pool.reclaim()
            metrics['ram_pool'] = engine_pool_stats(self)
            if compaction_store is not None:
                metrics["compaction"] = True
                metrics["compaction_kv"] = {"disk_layers_at_finish": spill_layers, "disk_bytes_at_finish": spill_bytes}
            metrics["execution_feedback"] = feedback.stats()
            if observer is not None:
                metrics["analysis"] = observer.report(len(raw_gen_ids), len(restored))
            metrics["relations"] = (development.stats(len(raw_gen_ids)) if development is not None
                                    else {"mode": "original"})
            if contact is not None:
                metrics["relations"] = contact.report()
                if review is not None:
                    metrics["relations"]["open_review"] = dict(review.metrics)
                    if policy == "incremental":
                        metrics["relations"]["sampler_override"] = review.metrics["used"]
                    else:
                        metrics["relations"]["sampler_override"] = review.metrics["changed"]
                    if review.metrics["buffered_tokens"]:
                        # Releasing a held reply in small chunks does not
                        # measure individual model decoding intervals.
                        clock = metrics["execution_feedback"]["decode"]
                        clock.update(buffered_output=True, per_token_intervals_observable=False,
                                     wall_decode_tok_s=None)
                    self._open_review = None
                elif policy != "off":
                    metrics["relations"]["open_review"] = {
                        "policy": policy, "status": "formal" if contact.kind != "native" else "ineligible",
                        "changed": False,
                    }
                contact.close()
                self._selective_contact = None
            if effective_mode != requested:
                metrics["relations"].update(requested=requested, reason="compaction")
            if development is not None:
                development.close()
                development = None
                self._develop_history = None
            self._turn_relations = None
            if getattr(self, "graph_attention", "sdpa") == "tiled":
                windows = (metrics.get("spec_gate") or {}).get("cudagraph_windows", ())
                metrics["graph_attention"] = [
                    w.get("attention", {"requested": "tiled", "used": "standard", "route": w.get("route")})
                    for w in windows
                ]
            if parked_turn and feedback.mode == "active" and self.session.parked_backbone is not None:
                prefix = resume.prompt if resume is not None else prompt_ids
                self._session_router_evidence = feedback.prompt.snapshot(prefix)
            self.last_metrics = metrics
            self._resumed_output_ids = ()
            self._attach_feedback(None)
            self._reset_turn_strategy()
            completed = True
            if hud_beacon is not None:
                hud_beacon.finish_turn(self, metrics, "" if compaction else answer_text, "" if compaction else thinking_text)
            yield {
                "type": "done",
                "thinking_text": thinking_text,
                "answer_text": answer_text,
                "metrics": metrics,
            }
        except BaseException as exc:
            if isinstance(exc, GenerationCancelled):
                self.generations_cancelled += 1
            else:
                self._last_runtime_error = f"{type(exc).__name__}: {exc}"
            # The traceback keeps the finished generator frames alive, and with them the partial
            # KV cache / GatedDeltaNet states of the aborted request. Drop those frame locals now.
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            history = getattr(self, "_develop_history", None)
            self._develop_history = None
            if contact is not None:
                contact.close()
                self._selective_contact = None
            self._open_review = None
            if development is not None:
                development.close()
            self._turn_relations = None
            if getattr(self, "_turn_feedback", None) is feedback:
                self._attach_feedback(None)
            self._resumed_output_ids = ()
            if _rssf_scoped:
                set_rssf_balance_enabled(_prev_rssf_override)
            self._active_sampling = None
            self._sampling_rng = None
            if auto_anchor_installed:
                self._active_thought_anchor = None
                if self.probability_bus is not None:
                    self.probability_bus.initial_anchor = None
            try:
                if inner is not None:
                    inner.close()
                self._pause_point = None
                self._resuming_turn = None
                final_info.clear()
                if not completed:
                    if point is not None and prompt_ids:
                        original = resume.prompt if resume is not None else prompt_ids
                        self._park_interruption(point, pause_id, fingerprint, original, raw_gen_ids or restored,
                                                feedback=feedback)
                        if self._paused_turn is not None:
                            self._paused_turn.relation_mode = effective_mode
                            paused_cache = self._paused_turn.cache
                            if history is not None and paused_cache is not None:
                                if history.cursor == len(paused_cache.fed):
                                    paused_cache.relation_mode = effective_mode
                                    paused_cache.develop_prefix = history.snapshot(history.cursor)
                                    paused_cache.develop_user_span = history.user_span
                                    paused_cache.develop_start = history.strategy_start
                                    paused_cache.develop_replay_from = history.replay_from
                                else:
                                    self._paused_turn.discard()
                    hb = getattr(self, "_hud_beacon", None)
                    if hb is not None and hasattr(hb, "cancel_turn"):
                        hb.cancel_turn()
                    self._abort_cleanup(preserve_session=compaction)
            finally:
                if not completed:
                    self._reset_turn_strategy()
                if compaction_store is not None:
                    spill_dir = compaction_store.temp_dir
                    compaction_store.close()
                    cleaned = spill_dir is None or not spill_dir.exists()
                    if completed:
                        metrics["compaction_kv"].update(temp_created=spill_dir is not None, temp_cleaned=cleaned)
                    if not cleaned:
                        _warn_runtime_once("compaction_cleanup", "Could not remove a temporary compaction KV directory.")
                    self.last_fds_monitor = None
                    if self.snap_mgr is not None:
                        self.snap_mgr.clear_snapshots()

    def close(self) -> None:
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            self._closed = True
            if getattr(self, "_hud_beacon", None) is not None:
                try:
                    self._hud_beacon.close()
                except Exception:
                    pass
                self._hud_beacon = None
            # Optional ThoughtBuffer baselines belong to this engine's device lifetime.
            self._neutral_logprob_cache = None
            self._session_thought_anchor = None
            if getattr(self, "session", None) is not None:
                # Preserve disk Token Ledger across clean engine shutdown / server restart!
                self.reset_session(clear_ledger=False)
            if getattr(self, "_kv_disk_l3_store", None) is not None:
                try:
                    self._kv_disk_l3_store.close()
                except Exception:
                    pass
                self._kv_disk_l3_store = None
            if getattr(self, "survivor_tracker", None) is not None:
                self.survivor_tracker.close()
                self.survivor_tracker = None
            if getattr(self, "stanok_contour", None) is not None:
                try:
                    self.stanok_contour.close()
                except Exception:
                    pass
                self.stanok_contour = None
            self.probability_bus = None
            if getattr(self, "speculator", None) is not None:
                self.speculator.close()
                self.speculator = None
            if getattr(self, "_region_controller", None) is not None:
                self._region_controller.close()
                self._region_controller = None
            if getattr(self, "_q1_cubes_runner", None) is not None:
                try:
                    self._q1_cubes_runner.close()
                except Exception:
                    pass
                self._q1_cubes_runner = None
            if getattr(self, "pread_reader", None) is not None:
                try:
                    self.pread_reader.close()
                except Exception:
                    pass
                self.pread_reader = None
            if getattr(self, "snap_mgr", None) is not None:
                self.snap_mgr = None
            self.mtp_diagnosis = None
            if getattr(self, "engine", None) is not None:
                try:
                    self.engine._q1_snap_mgr = None
                    self.engine._q1_gk = None
                    self.engine._q1_qwen35_fast_installed = False
                    self.engine.close()
                except Exception:
                    pass
                self.engine = None
            if getattr(self, "model_source", None) is not None and hasattr(self.model_source, "close"):
                try:
                    self.model_source.close()
                except Exception:
                    pass
                self.model_source = None
            gc.collect()
            cleanup_resources([
                ('CUDA allocator', lambda: torch.cuda.empty_cache() if torch.cuda.is_initialized() else None),
                ('engine RAM pool', lambda: close_engine_pool(self)),
            ])
        except BaseException as exc:
            cleanup_resources([('engine RAM pool', lambda: close_engine_pool(self))], primary=exc)
            raise
        finally:
            if lock is not None:
                lock.release()

    def __enter__(self) -> "QuintessentiaUnifiedEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        cleanup_resources([('engine context', self.close)], primary=exc_val)
