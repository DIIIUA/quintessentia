"""Zero-courier full-layer CUDAGraph runner for 100% VRAM-resident dense Q1 models.

Eliminates per-token Python/driver launch overhead (~250-500 cuLaunchKernel calls/tok)
by capturing the entire M=1 transformer decode step (including static KV / linear-attention
state notebook on GPU) while enabling the 2-stage INT8 __dp4a Q1 GEMV path.

Engineering hygiene (not a new math formula): turns RTX 3060 Ti Qwythos-9B k=5 decode
from ~22 tok/s (112 GB/s) to ~48 tok/s (244 GB/s, 66% of real 370.7 GB/s GDDR6 ceiling)
with 10/10 exact parity vs eager and +0.00033 KL vs BF16.
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any

import torch
from src.graph_attention import attention_status, graph_attention_body


class StaticHybridKVCache:
    """Graph-safe fixed-shape mirror of HuggingFace DynamicCache / Qwen3.5 hybrid cache.

    Supports:
      - Standard full-attention DynamicLayer (`keys`, `values`)
      - Qwen3.5 / linear-attention layers (`get_conv_state`, `get_recurrent_state`, `update_recurrent_state`)
    All dynamic state (write position, conv/recurrent states, K/V buffers) lives in fixed-address
    GPU tensors so `torch.cuda.CUDAGraph` can replay every decode step with 0 host syncs.
    """

    def __init__(self, ref_cache: Any, max_seq: int, device: torch.device, *, skip_pinned: bool = False) -> None:
        self.max_seq = int(max_seq)
        if device.type == "cuda" and device.index is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.device = device
        self.pos_gpu = torch.zeros((1,), dtype=torch.long, device=device)
        self._active_pos_gpu = self.pos_gpu
        self.arange_seq = torch.arange(self.max_seq, dtype=torch.long, device=device)
        self.layers: list[Any] = []
        self._conv: dict[int, torch.Tensor | None] = {}
        self._rec: dict[int, torch.Tensor | None] = {}
        self._k: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}
        self._layer_kinds: dict[int, str] = {}
        self._prealloc_layers: set[int] = set()
        self._direct_linear_layers: set[int] = set()
        self.seq_len_init = 0

        for li, lyr in enumerate(ref_cache.layers):
            cname = type(lyr).__name__
            if "Linear" in cname:
                cs = ref_cache.get_conv_state(li, state_idx=0)
                rs = ref_cache.get_recurrent_state(li, state_idx=0)
                # Zero-copy alias directly onto ref_cache's live GPU linear states (saves ~50-100 MiB VRAM!).
                # Capture restores exact post-prefill state via snapshot_tensors/restore_tensors; real decode
                # updates the live tensors directly in-place.
                if cs is not None and rs is not None and cs.device == device and rs.device == device:
                    self._conv[li] = cs
                    self._rec[li] = rs
                    self._direct_linear_layers.add(li)
                else:
                    self._conv[li] = cs.clone() if cs is not None else None
                    self._rec[li] = rs.clone() if rs is not None else None
                self._layer_kinds[li] = "linear"
            elif skip_pinned and ("PinnedOffloaded" in cname or getattr(lyr, "is_quintessentia_pinned_layer", False)):
                # Leave offloaded pinned-RAM KV layers managed live on ref_cache (executed eagerly between segments).
                p_len = int(lyr.get_seq_length()) if hasattr(lyr, "get_seq_length") else 0
                if p_len >= self.max_seq:
                    raise ValueError(f"Initial pinned seq_len {p_len} >= max_seq {self.max_seq}")
                self.seq_len_init = max(self.seq_len_init, p_len)
                self._layer_kinds[li] = "pinned"
            else:
                k_src = lyr.keys
                v_src = lyr.values
                b, h, t, d = k_src.shape
                dv = int(v_src.shape[3])
                if int(t) >= self.max_seq:
                    raise ValueError(f"Initial seq_len {t} >= max_seq {self.max_seq}")
                self.seq_len_init = max(self.seq_len_init, int(t))
                if getattr(lyr, "is_quintessentia_prealloc_layer", False) and hasattr(lyr, "_ensure_gpu_capacity"):
                    # Zero-copy view directly over PreallocatedGPUDynamicLayer's fixed GPU buffer (0 MiB KV duplication!).
                    lyr._ensure_gpu_capacity(b, h, self.max_seq, d, k_src.dtype, device, dv=dv)
                    self._k[li] = lyr._gpu_k[:, : self.max_seq, :, :].transpose(1, 2)
                    self._v[li] = lyr._gpu_v[:, : self.max_seq, :, :].transpose(1, 2)
                    # PreallocatedGPUDynamicLayer allocates with torch.empty -> zero unused tail [t:max_seq]
                    # so masked SDPA slots can NEVER multiply 0.0 * NaN from recycled CUDA allocator pages!
                    if int(t) < self.max_seq:
                        self._k[li][:, :, int(t) :, :].zero_()
                        self._v[li][:, :, int(t) :, :].zero_()
                    self._prealloc_layers.add(li)
                else:
                    kb = torch.zeros((b, h, self.max_seq, d), dtype=k_src.dtype, device=device)
                    vb = torch.zeros((b, h, self.max_seq, dv), dtype=v_src.dtype, device=device)
                    kb[:, :, :t, :].copy_(k_src)
                    vb[:, :, :t, :].copy_(v_src)
                    self._k[li] = kb
                    self._v[li] = vb
                self._layer_kinds[li] = "kv"

        self.pos_gpu.fill_(self.seq_len_init)

    def snapshot_tensors(self, start_pos: int | None = None, tail: int = 8) -> tuple[dict, dict, dict, dict, int, int]:
        """Snapshot linear states + only the small KV tail `[start_pos : start_pos + tail]` touched during graph capture."""
        s0 = self.seq_len_init if start_pos is None else max(0, int(start_pos))
        s1 = min(self.max_seq, s0 + max(1, int(tail)))
        return (
            {i: None if t is None else t.clone() for i, t in self._conv.items()},
            {i: None if t is None else t.clone() for i, t in self._rec.items()},
            {i: t[:, :, s0:s1, :].clone() for i, t in self._k.items()},
            {i: t[:, :, s0:s1, :].clone() for i, t in self._v.items()},
            s0,
            s1,
        )

    def restore_tensors(self, snap: tuple) -> None:
        if len(snap) == 6:
            c_b, r_b, k_b, v_b, s0, s1 = snap
        else:
            c_b, r_b, k_b, v_b = snap
            s0, s1 = 0, self.max_seq
        for i, t in c_b.items():
            if t is not None and self._conv.get(i) is not None:
                self._conv[i].copy_(t)
        for i, t in r_b.items():
            if t is not None and self._rec.get(i) is not None:
                self._rec[i].copy_(t)
        for i, t in k_b.items():
            self._k[i][:, :, s0:s1, :].copy_(t)
        for i, t in v_b.items():
            self._v[i][:, :, s0:s1, :].copy_(t)

    def sync_back_to(self, ref_cache: Any, final_seq_len: int) -> None:
        """Copy updated GPU states back into the original HF/Preallocated cache for multi-turn KV prefix reuse."""
        seq = min(int(final_seq_len), self.max_seq)
        for li, kind in self._layer_kinds.items():
            if kind == "pinned":
                # Pinned offloaded KV layers were updated live in ref_cache during segmented decode.
                continue
            if kind == "linear":
                if li in self._direct_linear_layers:
                    # Live conv/recurrent tensors were updated in-place inside ref_cache (0 MiB copy!).
                    continue
                cs = self._conv.get(li)
                rs = self._rec.get(li)
                if cs is not None:
                    dst_c = ref_cache.get_conv_state(li, state_idx=0)
                    if dst_c is not None:
                        dst_c.copy_(cs)
                if rs is not None:
                    ref_cache.update_recurrent_state(rs.clone(), li, state_idx=0)
            else:
                lyr = ref_cache.layers[li]
                if li in self._prealloc_layers and getattr(lyr, "_gpu_k", None) is not None:
                    lyr._seq_len = seq
                    lyr.keys = lyr._gpu_k[:, :seq, :, :].transpose(1, 2)
                    lyr.values = lyr._gpu_v[:, :seq, :, :].transpose(1, 2)
                else:
                    lyr.keys = self._k[li][:, :, :seq, :].clone()
                    lyr.values = self._v[li][:, :, :seq, :].clone()

    # HF Cache / Qwen3.5 hybrid cache interface
    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._conv.get(layer_idx)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._rec.get(layer_idx)

    def update_recurrent_state(self, state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        self._rec[layer_idx].copy_(state)
        return self._rec[layer_idx]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_idx = self._active_pos_gpu
        self._k[layer_idx].index_copy_(2, pos_idx, key_states)
        self._v[layer_idx].index_copy_(2, pos_idx, value_states)
        return self._k[layer_idx], self._v[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len_init


class StaticDenseGraphRunner:
    """Captures and replays a full-model M=1 decode CUDAGraph for 100% resident dense Q1 models."""

    def __init__(
        self,
        unified_engine: Any,
        ref_cache: Any,
        *,
        max_seq: int,
    ) -> None:
        self.unified = unified_engine
        self._requested_attention = getattr(unified_engine, "graph_attention", "sdpa")
        self._attention_counts = []
        self.engine = unified_engine.engine
        self.model = self.engine.model
        self.cfg = self.model.config
        dev = self.engine.device
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.dev = dev
        self.dtype = getattr(self.engine, "dtype", torch.bfloat16)
        self.ref_cache = ref_cache
        self.max_seq = int(max_seq)
        self.cache = StaticHybridKVCache(ref_cache, self.max_seq, self.dev)
        self.graph: torch.cuda.CUDAGraph | None = None
        self._closed = False
        self._orig_tols: list[tuple[Any, Any]] = []
        self._prev_dp4a_active: bool = False
        self._last_pos: int = self.cache.seq_len_init

        vocab_size = int(getattr(self.cfg, "vocab_size", 0))
        hidden_size = int(getattr(self.cfg, "hidden_size", 0))
        self.static_emb = torch.zeros((1, 1, hidden_size), dtype=self.dtype, device=self.dev)
        self.static_logits = torch.zeros((1, vocab_size), dtype=self.dtype, device=self.dev)
        self._z0 = torch.zeros((), dtype=self.dtype, device=self.dev)
        self._ni = torch.tensor(torch.finfo(self.dtype).min, dtype=self.dtype, device=self.dev)
        self._ltypes = list(getattr(self.cfg, "layer_types", ["full_attention"] * int(self.cfg.num_hidden_layers)))

    @staticmethod
    def safe_target_seq(ref_cache: Any, cursor: int, max_new_tokens: int) -> int:
        """Choose a decode CUDAGraph max_seq that fits inside existing PreallocatedGPUDynamicLayer `_cap` (0 MiB realloc)."""
        cur = int(cursor)
        cap_win = 512 if cur >= 20480 else 1024
        window = min(max(64, int(max_new_tokens)), cap_win)
        desired = cur + window + 32
        min_pre_cap: int | None = None
        for c_lyr in getattr(ref_cache, "layers", ()) or ():
            if getattr(c_lyr, "is_quintessentia_prealloc_layer", False):
                c_cap = int(getattr(c_lyr, "_cap", 0) or 0)
                if c_cap > 0:
                    min_pre_cap = c_cap if min_pre_cap is None else min(min_pre_cap, c_cap)
        if min_pre_cap is not None and min_pre_cap >= cur + 64:
            return min(desired, min_pre_cap)
        return desired

    @staticmethod
    def can_use(unified_engine: Any, ref_cache: Any, target_seq: int, *, min_headroom_mib: int = 192) -> bool:
        if os.environ.get("QUINTESSENTIA_DISABLE_CUDAGRAPH") == "1":
            return False
        eng = getattr(unified_engine, "engine", None)
        if eng is None or getattr(eng, "device", None) is None or eng.device.type != "cuda":
            return False
        if getattr(unified_engine.model_source, "_expert_loader", None) is not None:
            return False
        anchor = getattr(unified_engine, "_active_thought_anchor", None)
        if anchor is not None and not getattr(anchor, "observer_only", False):
            return False
        if ref_cache is None or int(getattr(ref_cache, "offloaded_kv_layer_count", 0) or 0) > 0:
            return False
        if bool(getattr(ref_cache, "is_quintessentia_offloaded", False)):
            return False
        if not hasattr(ref_cache, "layers") or not ref_cache.layers:
            return False
        # Require all layers resident on CUDA (no streaming ring / meta layers)
        sched = getattr(unified_engine, "anchor_schedule", None) or {}
        if sched.get("streamed_layers"):
            return False
        model = getattr(eng, "model", None)
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "rotary_emb") or not hasattr(inner, "norm"):
            return False
        if not hasattr(model, "lm_head"):
            return False
        # Verify every layer is actually materialized on CUDA and every cache layer is supported
        for lyr in inner.layers:
            first_t = None
            for t in lyr.parameters():
                first_t = t
                break
            if first_t is None:
                for t in lyr.buffers():
                    first_t = t
                    break
            if first_t is None or first_t.device.type != "cuda":
                return False
        extra_kv_bytes = 0
        tgt = int(target_seq)
        if tgt > 32768:
            return False
        for c_lyr in ref_cache.layers:
            cname = type(c_lyr).__name__
            if "Sliding" in cname or "PinnedOffloaded" in cname:
                return False
            if "Linear" in cname:
                continue
            if not (hasattr(c_lyr, "keys") and hasattr(c_lyr, "values") and c_lyr.keys is not None):
                return False
            if getattr(c_lyr.keys, "device", None) is None or c_lyr.keys.device.type != "cuda":
                return False
            b, h, _, d = c_lyr.keys.shape
            dv = int(c_lyr.values.shape[3])
            elem = int(c_lyr.keys.element_size())
            if getattr(c_lyr, "is_quintessentia_prealloc_layer", False):
                cur_cap = int(getattr(c_lyr, "_cap", 0) or 0)
                if tgt > cur_cap:
                    # Reallocating one PreallocatedGPUDynamicLayer holds new_cap during copy_ before freeing old_cap.
                    extra_kv_bytes += b * h * tgt * (d + dv) * elem
            else:
                extra_kv_bytes += b * h * tgt * (d + dv) * elem
        try:
            if torch.cuda.memory_reserved(eng.device) - torch.cuda.memory_allocated(eng.device) > 64 * 1024 * 1024:
                torch.cuda.empty_cache()
            # Use physical VRAM guard (min of CUDA/NVML/phys_cap) so WSL2 WDDM shared-RAM overcommit
            # can NEVER fool CUDAGraph capture into spilling into host RAM!
            avail_vram: int | None = None
            try:
                from quintessentia_cli.runtime_config import _query_physical_avail_vram
                avail_vram, _ = _query_physical_avail_vram(eng.device, getattr(unified_engine, "plan", None))
            except Exception:
                avail_vram = None
            if avail_vram is None:
                free_vram, _ = torch.cuda.mem_get_info(eng.device)
                avail_vram = int(free_vram)
            if extra_kv_bytes + int(min_headroom_mib) * 1024 * 1024 > int(avail_vram):
                return False
        except Exception:
            if tgt > 8192:
                return False
        return True

    @graph_attention_body
    def _graph_body(self) -> None:
        h = self.static_emb
        p2d = self.cache.pos_gpu.view(1, 1)
        pe = self.model.model.rotary_emb(h, p2d)
        fm = torch.where(self.cache.arange_seq <= self.cache.pos_gpu[0], self._z0, self._ni).view(1, 1, 1, self.max_seq)
        for li, lyr in enumerate(self.model.model.layers):
            am = fm if self._ltypes[li] == "full_attention" else None
            h = lyr(
                h,
                position_embeddings=pe,
                attention_mask=am,
                position_ids=p2d,
                cache=self.cache,
                cache_position=self.cache.pos_gpu,
                use_cache=True,
            )
            if isinstance(h, tuple):
                h = h[0]
        h = self.model.model.norm(h)
        lg = self.model.lm_head(h)
        if lg.ndim == 3:
            lg = lg[:, -1, :]
        self.static_logits.copy_(lg)

    def capture(self, sample_token_id: int, start_pos: int) -> None:
        from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active

        # Switch resident Q1 projections off the slow plane-by-plane mirror_diff_tol else-branch
        # onto the 2-stage INT8 __dp4a path (restored cleanly on close()).
        self._orig_tols.clear()
        for m in self.model.modules():
            if hasattr(m, "mirror_diff_tol") and (getattr(m, "_is_binary_halving_q1_linear", False) or hasattr(m, "packed_lo")):
                if getattr(m, "record_geometry", False) or getattr(m, "branch_stop_tol", None) is not None:
                    continue
                self._orig_tols.append((m, m.mirror_diff_tol))
                m.mirror_diff_tol = None

        self._prev_dp4a_active = set_dp4a_m1_graph_active(True)

        snap = self.cache.snapshot_tensors(start_pos=int(start_pos), tail=4)
        try:
            self.static_emb.copy_(self.engine._embed_step_tokens(torch.tensor([[int(sample_token_id)]], dtype=torch.long)))
            self.cache.pos_gpu.fill_(int(start_pos))
            # Warmup on side stream (required by PyTorch CUDA Graph capture rules)
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._graph_body()
            torch.cuda.current_stream(self.dev).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._graph_body()
            torch.cuda.synchronize(self.dev)
            self.graph = g
        except Exception:
            self.close(sync_back=False)
            raise
        finally:
            # Always restore exact post-prefill KV/linear states before real decoding starts
            self.cache.restore_tensors(snap)
            del snap
            self._last_pos = int(start_pos)

    def step(self, token_id: int, pos: int) -> torch.Tensor:
        if self.graph is None:
            raise RuntimeError("StaticDenseGraphRunner.capture() must be called before step()")
        if int(pos) >= self.max_seq:
            raise RuntimeError(f"Decode pos {pos} reached static graph max_seq={self.max_seq}")
        self.static_emb.copy_(self.engine._embed_step_tokens(torch.tensor([[int(token_id)]], dtype=torch.long)))
        self.cache.pos_gpu.fill_(int(pos))
        self.graph.replay()
        self._last_pos = int(pos) + 1
        return self.static_logits

    def close(self, *, sync_back: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if sync_back and self.graph is not None:
                torch.cuda.synchronize(self.dev)
                self.cache.sync_back_to(self.ref_cache, self._last_pos)
        finally:
            self.graph = None
            from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active
            set_dp4a_m1_graph_active(self._prev_dp4a_active)
            for m, orig_tol in self._orig_tols:
                m.mirror_diff_tol = orig_tol
            self._orig_tols.clear()


class StaticDenseMTPGraphRunner:
    """Multi-row (M=1..4) CUDAGraph verifier for 100% resident dense models with Native MTP.

    Captures one CUDAGraph per batch size `m in 1..max_m` over the shared `StaticHybridKVCache`:
      - Outputs BOTH `logits [1, m, vocab]` and `post_norm hidden [1, m, hidden]` directly on GPU.
      - For `m >= 2` on hybrid DeltaNet+Full models (e.g. Qwen3.5 / Qwythos-9B), bakes
        `HybridSpecSnapshotManager.save_row(...)` right inside the CUDA Graph so rolling back
        rejected speculative tails takes ~0.15 ms with ZERO backbone replay!
      - On pure full-attention KV models, rollback is 0.00 ms (just advancing `pos` by `keep`).
    """

    def __init__(
        self,
        unified_engine: Any,
        ref_cache: Any,
        *,
        max_seq: int,
        max_drafts: int = 3,
    ) -> None:
        self.unified = unified_engine
        self._requested_attention = getattr(unified_engine, "graph_attention", "sdpa")
        self._attention_counts = []
        self.engine = unified_engine.engine
        self.model = self.engine.model
        self.cfg = self.model.config
        dev = self.engine.device
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.dev = dev
        self.dtype = getattr(self.engine, "dtype", torch.bfloat16)
        self.ref_cache = ref_cache
        self.max_seq = int(max_seq)
        self.snap_mgr = getattr(self.engine, "_q1_snap_mgr", None)
        eff_max_d = max(1, min(3, int(max_drafts)))
        if self.snap_mgr is not None:
            eff_max_d = min(eff_max_d, int(self.snap_mgr.max_slots))
        self.max_drafts = eff_max_d
        self.max_m = 1 + eff_max_d
        self.cache = StaticHybridKVCache(ref_cache, self.max_seq, self.dev)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._closed = False
        self._orig_tols: list[tuple[Any, Any]] = []
        self._prev_dp4a_active: bool = False
        self._last_pos: int = self.cache.seq_len_init

        vocab_size = int(getattr(self.cfg, "vocab_size", 0))
        hidden_size = int(getattr(self.cfg, "hidden_size", 0))
        self._emb_m: dict[int, torch.Tensor] = {}
        self._pos_m: dict[int, torch.Tensor] = {}
        self._off_m: dict[int, torch.Tensor] = {}
        self._logits_m: dict[int, torch.Tensor] = {}
        self._hidden_m: dict[int, torch.Tensor] = {}
        for m in range(1, self.max_m + 1):
            self._emb_m[m] = torch.zeros((1, m, hidden_size), dtype=self.dtype, device=self.dev)
            self._pos_m[m] = torch.zeros((m,), dtype=torch.long, device=self.dev)
            self._off_m[m] = torch.arange(m, dtype=torch.long, device=self.dev)
            self._logits_m[m] = torch.zeros((1, m, vocab_size), dtype=self.dtype, device=self.dev)
            self._hidden_m[m] = torch.zeros((1, m, hidden_size), dtype=self.dtype, device=self.dev)
        self._z0 = torch.zeros((), dtype=self.dtype, device=self.dev)
        self._ni = torch.tensor(torch.finfo(self.dtype).min, dtype=self.dtype, device=self.dev)
        self._ltypes = list(getattr(self.cfg, "layer_types", ["full_attention"] * int(self.cfg.num_hidden_layers)))

    @staticmethod
    def can_use(unified_engine: Any, ref_cache: Any, target_seq: int) -> bool:
        if not StaticDenseGraphRunner.can_use(unified_engine, ref_cache, target_seq, min_headroom_mib=256):
            return False
        has_linear = any("Linear" in type(c_lyr).__name__ for c_lyr in ref_cache.layers)
        if has_linear:
            snap_mgr = getattr(getattr(unified_engine, "engine", None), "_q1_snap_mgr", None)
            if snap_mgr is None or int(getattr(snap_mgr, "max_slots", 0)) < 1:
                return False
        return True

    @graph_attention_body
    def _graph_body_m(self, m: int) -> None:
        h = self._emb_m[m]
        p_vec = self._pos_m[m]
        self.cache._active_pos_gpu = p_vec
        p2d = p_vec.view(1, m)
        pe = self.model.model.rotary_emb(h, p2d)
        fm = torch.where(
            self.cache.arange_seq.unsqueeze(0) <= p_vec.unsqueeze(1),
            self._z0,
            self._ni,
        ).view(1, 1, m, self.max_seq)
        for li, lyr in enumerate(self.model.model.layers):
            am = fm if self._ltypes[li] == "full_attention" else None
            h = lyr(
                h,
                position_embeddings=pe,
                attention_mask=am,
                position_ids=p2d,
                cache=self.cache,
                cache_position=p_vec,
                use_cache=True,
            )
            if isinstance(h, tuple):
                h = h[0]
        h = self.model.model.norm(h)
        self._hidden_m[m].copy_(h)
        lg = self.model.lm_head(h)
        if lg.ndim == 2:
            lg = lg.unsqueeze(0)
        self._logits_m[m].copy_(lg)

    def capture(self, sample_token_id: int, start_pos: int) -> None:
        from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active

        self._orig_tols.clear()
        for mod in self.model.modules():
            if hasattr(mod, "mirror_diff_tol") and (getattr(mod, "_is_binary_halving_q1_linear", False) or hasattr(mod, "packed_lo")):
                if getattr(mod, "record_geometry", False) or getattr(mod, "branch_stop_tol", None) is not None:
                    continue
                self._orig_tols.append((mod, mod.mirror_diff_tol))
                mod.mirror_diff_tol = None

        self._prev_dp4a_active = set_dp4a_m1_graph_active(True)
        snap = self.cache.snapshot_tensors(start_pos=int(start_pos), tail=max(4, self.max_m + 2))
        prev_snap_active = bool(getattr(self.snap_mgr, "active_capture", False))
        try:
            s = torch.cuda.Stream(device=self.dev)
            for m in range(1, self.max_m + 1):
                if self.snap_mgr is not None:
                    self.snap_mgr.active_capture = (m >= 2)
                toks = [int(sample_token_id)] * m
                self._emb_m[m].copy_(self.engine._embed_step_tokens(torch.tensor([toks], dtype=torch.long)))
                self._pos_m[m].copy_(self._off_m[m] + int(start_pos))
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._graph_body_m(m)
                torch.cuda.current_stream(self.dev).wait_stream(s)
                self.cache.restore_tensors(snap)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._graph_body_m(m)
                torch.cuda.synchronize(self.dev)
                self.graphs[m] = g
                self.cache.restore_tensors(snap)
        except Exception:
            self.close(sync_back=False)
            raise
        finally:
            if self.snap_mgr is not None:
                self.snap_mgr.active_capture = prev_snap_active
            self.cache._active_pos_gpu = self.cache.pos_gpu
            self.cache.restore_tensors(snap)
            del snap
            self._last_pos = int(start_pos)

    def verify_step(self, token_ids: list[int], pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = len(token_ids)
        if m not in self.graphs:
            raise RuntimeError(f"StaticDenseMTPGraphRunner has no captured graph for M={m} (max_m={self.max_m})")
        if int(pos) + m > self.max_seq:
            raise RuntimeError(f"MTP verify pos {pos}+{m} exceeds static graph max_seq={self.max_seq}")
        self._emb_m[m].copy_(self.engine._embed_step_tokens(torch.tensor([token_ids], dtype=torch.long)))
        self._pos_m[m].copy_(self._off_m[m] + int(pos))
        self.graphs[m].replay()
        return self._logits_m[m], self._hidden_m[m]

    def rollback_to_accepted(self, accepted_drafts: int, total_drafts: int, new_pos: int) -> bool:
        self._last_pos = int(new_pos)
        if accepted_drafts >= total_drafts:
            return True
        if self.snap_mgr is not None:
            return bool(self.snap_mgr.rollback_linear_only(self.cache, accepted_drafts))
        return True

    def commit_pos(self, new_pos: int) -> None:
        self._last_pos = int(new_pos)

    def close(self, *, sync_back: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if sync_back and self.graphs:
                torch.cuda.synchronize(self.dev)
                self.cache.sync_back_to(self.ref_cache, self._last_pos)
        finally:
            self.graphs.clear()
            from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active
            set_dp4a_m1_graph_active(self._prev_dp4a_active)
            for mod, orig_tol in self._orig_tols:
                mod.mirror_diff_tol = orig_tol
            self._orig_tols.clear()


SEGMENTED_TARGET_LIMIT = 65536


class SegmentedHybridMTPGraphRunner:
    """Segmented CUDAGraph runner for 100%-weight-resident models with partially offloaded KV layers.

    Fixes the long-context throughput cliff (e.g. 63 -> 16 tok/s when even 1/8 full-attention KV
    layers overflows to pinned RAM):
      - Captures every contiguous GPU-resident layer segment + final `norm + lm_head` as CUDA Graphs
        (sharing one `graph_pool_handle` across all segments and batch sizes `m in 1..max_m`).
      - Runs ONLY the `1..K` offloaded KV layers eagerly between graph replays.
      - Overlaps PCIe H2D prefetch of the next offloaded KV layer on `ref_cache.prefetch_stream`
        behind the preceding GPU CUDAGraph segment (including `n_off == 1` via `prefetch_layer`!).
      - Supports both Native MTP (`verify_step` for `M=1..4` + instant rollback of linear & pinned KV)
        and plain M=1 decode (`step`).
    """

    def __init__(
        self,
        unified_engine: Any,
        ref_cache: Any,
        *,
        max_seq: int,
        max_drafts: int = 3,
    ) -> None:
        self.unified = unified_engine
        self.engine = unified_engine.engine
        self.model = self.engine.model
        self.cfg = self.model.config
        dev = self.engine.device
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.dev = dev
        self.dtype = getattr(self.engine, "dtype", torch.bfloat16)
        self.ref_cache = ref_cache
        self.max_seq = int(max_seq)
        self.snap_mgr = getattr(self.engine, "_q1_snap_mgr", None)
        req_d = max(0, min(3, int(max_drafts)))
        if req_d > 0 and self.snap_mgr is not None:
            req_d = min(req_d, int(self.snap_mgr.max_slots))
        self.max_drafts = req_d
        self.max_m = 1 + req_d

        self.cache = StaticHybridKVCache(ref_cache, self.max_seq, self.dev, skip_pinned=True)
        self.offload_indices: list[int] = [
            i for i, k in sorted(self.cache._layer_kinds.items()) if k == "pinned"
        ]
        if not self.offload_indices:
            raise ValueError("SegmentedHybridMTPGraphRunner requires >= 1 pinned offloaded KV layer")
        num_layers = len(self.model.model.layers)
        off_set = set(self.offload_indices)

        # Build ordered execution plan: ("graph", seg_id, layer_indices, include_rotary, include_head) | ("offload", li)
        self._ops: list[tuple] = []
        seg_id = 0
        cur_seg: list[int] = []
        rotary_assigned = False
        for li in range(num_layers):
            if li in off_set:
                if cur_seg:
                    self._ops.append(("graph", seg_id, cur_seg, not rotary_assigned, False))
                    rotary_assigned = True
                    seg_id += 1
                    cur_seg = []
                self._ops.append(("offload", li))
            else:
                cur_seg.append(li)
        if cur_seg:
            self._ops.append(("graph", seg_id, cur_seg, not rotary_assigned, True))
            rotary_assigned = True
            seg_id += 1
        else:
            self._ops.append(("graph", seg_id, [], not rotary_assigned, True))
            rotary_assigned = True
            seg_id += 1
        self._first_op_is_offload = bool(self._ops and self._ops[0][0] == "offload")

        # Map each offload op index -> next offload layer index (for lookahead prefetching)
        self._next_offload_after: dict[int, int | None] = {}
        for pos_i, oi in enumerate(self.offload_indices):
            self._next_offload_after[oi] = (
                self.offload_indices[pos_i + 1] if pos_i + 1 < len(self.offload_indices) else None
            )

        self._seg_graphs: dict[int, dict[int, torch.cuda.CUDAGraph]] = {}
        self._closed = False
        self._orig_tols: list[tuple[Any, Any]] = []
        self._prev_dp4a_active: bool = False
        self._last_pos: int = self.cache.seq_len_init

        vocab_size = int(getattr(self.cfg, "vocab_size", 0))
        hidden_size = int(getattr(self.cfg, "hidden_size", 0))
        self._h_m: dict[int, torch.Tensor] = {}
        self._pos_m: dict[int, torch.Tensor] = {}
        self._off_m: dict[int, torch.Tensor] = {}
        self._fm_m: dict[int, torch.Tensor] = {}
        self._cos_m: dict[int, torch.Tensor] = {}
        self._sin_m: dict[int, torch.Tensor] = {}
        self._logits_m: dict[int, torch.Tensor] = {}
        self._hidden_m: dict[int, torch.Tensor] = {}
        self._z0 = torch.zeros((), dtype=self.dtype, device=self.dev)
        self._ni = torch.tensor(torch.finfo(self.dtype).min, dtype=self.dtype, device=self.dev)
        self._ltypes = list(getattr(self.cfg, "layer_types", ["full_attention"] * num_layers))

        with torch.no_grad():
            for m in range(1, self.max_m + 1):
                h_buf = torch.zeros((1, m, hidden_size), dtype=self.dtype, device=self.dev)
                p_buf = torch.zeros((m,), dtype=torch.long, device=self.dev)
                self._h_m[m] = h_buf
                self._pos_m[m] = p_buf
                self._off_m[m] = torch.arange(m, dtype=torch.long, device=self.dev)
                self._fm_m[m] = torch.zeros((1, 1, m, self.max_seq), dtype=self.dtype, device=self.dev)
                c0, s0 = self.model.model.rotary_emb(h_buf, p_buf.view(1, m))
                self._cos_m[m] = torch.zeros_like(c0)
                self._sin_m[m] = torch.zeros_like(s0)
                self._logits_m[m] = torch.zeros((1, m, vocab_size), dtype=self.dtype, device=self.dev)
                self._hidden_m[m] = torch.zeros((1, m, hidden_size), dtype=self.dtype, device=self.dev)

    @staticmethod
    def can_use(
        unified_engine: Any,
        ref_cache: Any,
        target_seq: int,
        *,
        for_mtp: bool = True,
        min_headroom_mib: int = 192,
    ) -> bool:
        if os.environ.get("QUINTESSENTIA_DISABLE_CUDAGRAPH") == "1":
            return False
        if os.environ.get("QUINTESSENTIA_DISABLE_SEGMENTED_CUDAGRAPH") == "1":
            return False
        # Independently warmed segments replay only subsets of decoder
        # hooks. They cannot carry an ordered cross-block Develop ballot.
        if getattr(unified_engine, "_develop_history", None) is not None:
            return False
        eng = getattr(unified_engine, "engine", None)
        if eng is None or getattr(eng, "device", None) is None or eng.device.type != "cuda":
            return False
        if getattr(unified_engine.model_source, "_expert_loader", None) is not None:
            return False
        anchor = getattr(unified_engine, "_active_thought_anchor", None)
        if anchor is not None and not getattr(anchor, "observer_only", False):
            return False
        if ref_cache is None or not hasattr(ref_cache, "layers") or not ref_cache.layers:
            return False
        n_off = int(getattr(ref_cache, "offloaded_kv_layer_count", 0) or 0)
        if n_off <= 0 or n_off >= len(ref_cache.layers):
            return False
        sched = getattr(unified_engine, "anchor_schedule", None) or {}
        if sched.get("streamed_layers"):
            return False
        model = getattr(eng, "model", None)
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "rotary_emb") or not hasattr(inner, "norm"):
            return False
        if not hasattr(model, "lm_head"):
            return False
        for lyr in inner.layers:
            first_t = None
            for t in lyr.parameters():
                first_t = t
                break
            if first_t is None:
                for t in lyr.buffers():
                    first_t = t
                    break
            if first_t is None or first_t.device.type != "cuda":
                return False

        tgt = int(target_seq)
        if tgt > SEGMENTED_TARGET_LIMIT:
            return False
        has_linear = False
        extra_kv_bytes = 0
        pinned_seen = 0
        for c_lyr in ref_cache.layers:
            cname = type(c_lyr).__name__
            if "Sliding" in cname:
                return False
            if "Linear" in cname:
                has_linear = True
                continue
            if "PinnedOffloaded" in cname or getattr(c_lyr, "is_quintessentia_pinned_layer", False):
                pinned_seen += 1
                continue
            if not (hasattr(c_lyr, "keys") and hasattr(c_lyr, "values") and c_lyr.keys is not None):
                return False
            if getattr(c_lyr.keys, "device", None) is None or c_lyr.keys.device.type != "cuda":
                return False
            b, h, _, d = c_lyr.keys.shape
            dv = int(c_lyr.values.shape[3])
            elem = int(c_lyr.keys.element_size())
            if getattr(c_lyr, "is_quintessentia_prealloc_layer", False):
                cur_cap = int(getattr(c_lyr, "_cap", 0) or 0)
                if tgt > cur_cap:
                    extra_kv_bytes += b * h * tgt * (d + dv) * elem
            else:
                extra_kv_bytes += b * h * tgt * (d + dv) * elem
        if pinned_seen <= 0:
            return False
        if for_mtp and has_linear:
            snap_mgr = getattr(eng, "_q1_snap_mgr", None)
            if snap_mgr is None or int(getattr(snap_mgr, "max_slots", 0)) < 1:
                return False
        try:
            if torch.cuda.memory_reserved(eng.device) - torch.cuda.memory_allocated(eng.device) > 64 * 1024 * 1024:
                torch.cuda.empty_cache()
            avail_vram: int | None = None
            try:
                from quintessentia_cli.runtime_config import _query_physical_avail_vram
                avail_vram, _ = _query_physical_avail_vram(eng.device, getattr(unified_engine, "plan", None))
            except Exception:
                avail_vram = None
            if avail_vram is None:
                free_vram, _ = torch.cuda.mem_get_info(eng.device)
                avail_vram = int(free_vram)
            if extra_kv_bytes + int(min_headroom_mib) * 1024 * 1024 > int(avail_vram):
                return False
        except Exception:
            if tgt > 8192:
                return False
        return True

    def _segment_body(
        self,
        m: int,
        layer_indices: list[int],
        include_rotary: bool,
        include_head: bool,
    ) -> None:
        h = self._h_m[m]
        p_vec = self._pos_m[m]
        self.cache._active_pos_gpu = p_vec
        p2d = p_vec.view(1, m)
        if include_rotary:
            cos, sin = self.model.model.rotary_emb(h, p2d)
            self._cos_m[m].copy_(cos)
            self._sin_m[m].copy_(sin)
            fm = torch.where(
                self.cache.arange_seq.unsqueeze(0) <= p_vec.unsqueeze(1),
                self._z0,
                self._ni,
            ).view(1, 1, m, self.max_seq)
            self._fm_m[m].copy_(fm)
        pe = (self._cos_m[m], self._sin_m[m])
        fm_buf = self._fm_m[m]
        for li in layer_indices:
            am = fm_buf if self._ltypes[li] == "full_attention" else None
            h = self.model.model.layers[li](
                h,
                position_embeddings=pe,
                attention_mask=am,
                position_ids=p2d,
                cache=self.cache,
                cache_position=p_vec,
                use_cache=True,
            )
            if isinstance(h, tuple):
                h = h[0]
        if include_head:
            h = self.model.model.norm(h)
            self._hidden_m[m].copy_(h)
            lg = self.model.lm_head(h)
            if lg.ndim == 2:
                lg = lg.unsqueeze(0)
            self._logits_m[m].copy_(lg)
        else:
            self._h_m[m].copy_(h)

    def capture(self, sample_token_id: int, start_pos: int) -> None:
        from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active

        self._orig_tols.clear()
        for mod in self.model.modules():
            if hasattr(mod, "mirror_diff_tol") and (getattr(mod, "_is_binary_halving_q1_linear", False) or hasattr(mod, "packed_lo")):
                if getattr(mod, "record_geometry", False) or getattr(mod, "branch_stop_tol", None) is not None:
                    continue
                self._orig_tols.append((mod, mod.mirror_diff_tol))
                mod.mirror_diff_tol = None

        self._prev_dp4a_active = set_dp4a_m1_graph_active(True)
        snap = self.cache.snapshot_tensors(start_pos=int(start_pos), tail=max(4, self.max_m + 2))
        prev_snap_active = bool(getattr(self.snap_mgr, "active_capture", False))
        # Single shared CUDA graph memory pool across all segments and batch sizes -> minimal extra VRAM.
        shared_pool = torch.cuda.graph_pool_handle()
        try:
            s = torch.cuda.Stream(device=self.dev)
            for m in range(1, self.max_m + 1):
                if self.snap_mgr is not None:
                    self.snap_mgr.active_capture = (m >= 2)
                toks = [int(sample_token_id)] * m
                self._h_m[m].copy_(self.engine._embed_step_tokens(torch.tensor([toks], dtype=torch.long)))
                self._pos_m[m].copy_(self._off_m[m] + int(start_pos))
                # Pre-populate cos/sin/fm once so downstream segments see valid tensors during warmup.
                c0, s0 = self.model.model.rotary_emb(self._h_m[m], self._pos_m[m].view(1, m))
                self._cos_m[m].copy_(c0)
                self._sin_m[m].copy_(s0)
                self._fm_m[m].copy_(
                    torch.where(
                        self.cache.arange_seq.unsqueeze(0) <= self._pos_m[m].unsqueeze(1),
                        self._z0,
                        self._ni,
                    ).view(1, 1, m, self.max_seq)
                )
                seg_map: dict[int, torch.cuda.CUDAGraph] = {}
                for op in self._ops:
                    if op[0] != "graph":
                        continue
                    _, seg_id, layer_indices, inc_rot, inc_head = op
                    s.wait_stream(torch.cuda.current_stream(self.dev))
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            self._segment_body(m, layer_indices, inc_rot, inc_head)
                    torch.cuda.current_stream(self.dev).wait_stream(s)
                    self.cache.restore_tensors(snap)

                    g = torch.cuda.CUDAGraph()
                    try:
                        ctx = torch.cuda.graph(g, pool=shared_pool, capture_error_mode="thread_local")
                    except TypeError:
                        ctx = torch.cuda.graph(g, pool=shared_pool)
                    with ctx:
                        self._segment_body(m, layer_indices, inc_rot, inc_head)
                    torch.cuda.synchronize(self.dev)
                    seg_map[seg_id] = g
                    self.cache.restore_tensors(snap)
                self._seg_graphs[m] = seg_map
        except Exception:
            self.close(sync_back=False)
            raise
        finally:
            if self.snap_mgr is not None:
                self.snap_mgr.active_capture = prev_snap_active
            self.cache._active_pos_gpu = self.cache.pos_gpu
            self.cache.restore_tensors(snap)
            del snap
            self._last_pos = int(start_pos)

    def _run_offloaded_layer(self, li: int, m: int, pos: int) -> None:
        pf_stream = getattr(self.ref_cache, "prefetch_stream", None)
        if pf_stream is not None:
            torch.cuda.current_stream(self.dev).wait_stream(pf_stream)
        p_vec = self._pos_m[m]
        p2d = p_vec.view(1, m)
        if m == 1:
            off_am = None
        else:
            kv_len = int(pos) + m
            ar = self.cache.arange_seq[:kv_len]
            off_am = torch.where(
                ar.unsqueeze(0) <= p_vec.unsqueeze(1),
                self._z0,
                self._ni,
            ).view(1, 1, m, kv_len)
        pe = (self._cos_m[m], self._sin_m[m])
        h_out = self.model.model.layers[li](
            self._h_m[m],
            position_embeddings=pe,
            attention_mask=off_am,
            position_ids=p2d,
            cache=self.ref_cache,
            cache_position=p_vec,
            use_cache=True,
        )
        if isinstance(h_out, tuple):
            h_out = h_out[0]
        self._h_m[m].copy_(h_out)
        # Release staging view reference for this layer (staging buffer stays pooled in VRAM).
        off_lyr = self.ref_cache.layers[li]
        if hasattr(off_lyr, "offload"):
            off_lyr.offload()
        # Overlap next offloaded layer's PCIe H2D behind the upcoming GPU CUDAGraph segment.
        nxt_oi = self._next_offload_after.get(li)
        if nxt_oi is not None and hasattr(self.ref_cache, "prefetch_layer"):
            self.ref_cache.prefetch_layer(nxt_oi)

    def verify_step(self, token_ids: list[int], pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = len(token_ids)
        if m not in self._seg_graphs:
            raise RuntimeError(f"SegmentedHybridMTPGraphRunner has no captured graphs for M={m} (max_m={self.max_m})")
        if int(pos) + m > self.max_seq:
            raise RuntimeError(f"Segmented MTP verify pos {pos}+{m} exceeds static graph max_seq={self.max_seq}")
        self._h_m[m].copy_(self.engine._embed_step_tokens(torch.tensor([token_ids], dtype=torch.long)))
        self._pos_m[m].copy_(self._off_m[m] + int(pos))
        if self._first_op_is_offload:
            c0, s0 = self.model.model.rotary_emb(self._h_m[m], self._pos_m[m].view(1, m))
            self._cos_m[m].copy_(c0)
            self._sin_m[m].copy_(s0)
        # Launch async PCIe prefetch of the FIRST offloaded KV layer BEFORE replaying Segment 0!
        if hasattr(self.ref_cache, "prefetch_layer"):
            self.ref_cache.prefetch_layer(self.offload_indices[0])
        seg_map = self._seg_graphs[m]
        for op in self._ops:
            if op[0] == "graph":
                seg_map[op[1]].replay()
            else:
                self._run_offloaded_layer(op[1], m, int(pos))
        return self._logits_m[m], self._hidden_m[m]

    def step(self, token_id: int, pos: int) -> torch.Tensor:
        lg, _ = self.verify_step([int(token_id)], int(pos))
        self._last_pos = int(pos) + 1
        return lg[:, -1, :]

    def rollback_to_accepted(self, accepted_drafts: int, total_drafts: int, new_pos: int) -> bool:
        tgt = int(new_pos)
        self._last_pos = tgt
        for oi in self.offload_indices:
            off_lyr = self.ref_cache.layers[oi]
            cur_len = int(off_lyr.get_seq_length()) if hasattr(off_lyr, "get_seq_length") else tgt
            if cur_len > tgt and hasattr(off_lyr, "crop"):
                off_lyr.crop(-(cur_len - tgt))
        if accepted_drafts >= total_drafts:
            return True
        if self.snap_mgr is not None:
            return bool(self.snap_mgr.rollback_linear_only(self.cache, accepted_drafts))
        return True

    def commit_pos(self, new_pos: int) -> None:
        self._last_pos = int(new_pos)

    def close(self, *, sync_back: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if sync_back and self._seg_graphs:
                torch.cuda.synchronize(self.dev)
                self.cache.sync_back_to(self.ref_cache, self._last_pos)
        finally:
            self._seg_graphs.clear()
            from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active
            set_dp4a_m1_graph_active(self._prev_dp4a_active)
            for mod, orig_tol in self._orig_tols:
                mod.mirror_diff_tol = orig_tol
            self._orig_tols.clear()


class RollingDenseGraphs:
    """Keep bounded decode graphs across window boundaries, preserving committed KV.

    A window is a workspace bound, not a permanent switch to eager decoding.
    Capture failures retain the plain-graph fallback and observable diagnostics.
    """
    def __init__(self,unified,counters):
        self.unified,self.counters = unified,counters
        self.mtp = self.plain = None
        self.retry_at = 0
        self.events = deque(maxlen=16)

    def _note_failure(self, event, route, exc):
        event[f'{route}_error'] = f'{type(exc).__name__}: {str(exc)[:240]}'
        diagnostics = getattr(self.unified, '_diagnostics', None)
        if isinstance(diagnostics, dict):
            diagnostics['cudagraph_fallback_reason'] = str(exc)[:240]

    def ensure(self,past,cursor,token,remaining,native_ready):
        history = getattr(self.unified, "_develop_history", None)
        scope = getattr(history, "scope", None)
        view = getattr(history, "conditional", None)
        if ((scope is not None and scope.status == "open") or
                (view is not None and view.phase == "active")):
            # A per-row condition is still allowed to change within this
            # verification. A captured static mask cannot represent that.
            return None, None
        active = self.mtp if self.mtp is not None else self.plain
        required = 1
        if self.mtp is not None:
            required += min(self.mtp.max_drafts,max(0,remaining-1))
        if active is not None:
            if cursor+required <= active.max_seq:
                return self.mtp,self.plain
            self.close()
            self.counters['cudagraph_window_rollovers'] += 1
        if remaining <= 0 or cursor < self.retry_at:
            return None,None
        target = StaticDenseGraphRunner.safe_target_seq(past,cursor,remaining)
        event = dict(cursor=int(cursor),target_seq=int(target),route='unavailable',
                     offloaded_kv_layers=int(getattr(past,'offloaded_kv_layer_count',0) or 0))
        self.events.append(event)
        self.retry_at = cursor+256
        # Eligibility probes can allocate/query CUDA too. Treat their failures
        # just like capture failures: try the next route, then continue eagerly.
        try:
            mtp_eligible = native_ready and StaticDenseMTPGraphRunner.can_use(self.unified,past,target)
        except Exception as exc:
            mtp_eligible = False
            self._note_failure(event, 'mtp', exc)
            self.counters['cudagraph_mtp_eligibility_failures'] += 1
        if mtp_eligible:
            try:
                self.mtp = StaticDenseMTPGraphRunner(
                    self.unified,past,max_seq=target,
                    max_drafts=min(3,max(1,int(self.unified.max_drafts))))
                self.mtp.capture(token,cursor)
                self.counters['cudagraph_mtp_captures'] += 1
                event['route'] = 'mtp'
                if getattr(self.unified, 'graph_attention', 'sdpa') == 'tiled':
                    event['attention'] = attention_status(self.mtp)
                self.retry_at = 0
                return self.mtp,None
            except Exception as exc:
                self._note_failure(event, 'mtp', exc)
                self.counters['cudagraph_mtp_capture_failures'] += 1
                if self.mtp is not None:
                    self.mtp.close(sync_back=False)
                    self.mtp = None
        # Partially offloaded KV (long-context cliff fix): capture GPU-resident segments around pinned KV layers!
        try:
            seg_mtp_eligible = native_ready and SegmentedHybridMTPGraphRunner.can_use(
                self.unified, past, target, for_mtp=True, min_headroom_mib=192
            )
        except Exception as exc:
            seg_mtp_eligible = False
            self._note_failure(event, 'segmented_mtp', exc)
            self.counters['cudagraph_mtp_eligibility_failures'] += 1
        if seg_mtp_eligible:
            try:
                self.mtp = SegmentedHybridMTPGraphRunner(
                    self.unified, past, max_seq=target,
                    max_drafts=min(3, max(1, int(self.unified.max_drafts))),
                )
                self.mtp.capture(token, cursor)
                self.counters['cudagraph_mtp_captures'] += 1
                self.counters['cudagraph_segmented_kv_captures'] += 1
                event['route'] = 'segmented_mtp'
                self.retry_at = 0
                return self.mtp, None
            except Exception as exc:
                self._note_failure(event, 'segmented_mtp', exc)
                self.counters['cudagraph_mtp_capture_failures'] += 1
                if self.mtp is not None:
                    self.mtp.close(sync_back=False)
                    self.mtp = None
        try:
            plain_eligible = StaticDenseGraphRunner.can_use(self.unified,past,target,min_headroom_mib=160)
        except Exception as exc:
            plain_eligible = False
            self._note_failure(event, 'plain', exc)
            self.counters['cudagraph_plain_eligibility_failures'] += 1
        if plain_eligible:
            try:
                self.plain = StaticDenseGraphRunner(self.unified,past,max_seq=target)
                self.plain.capture(token,cursor)
                self.counters['cudagraph_plain_captures'] += 1
                event['route'] = 'plain'
                if getattr(self.unified, 'graph_attention', 'sdpa') == 'tiled':
                    event['attention'] = attention_status(self.plain)
                self.retry_at = 0
                return None,self.plain
            except Exception as exc:
                self._note_failure(event, 'plain', exc)
                self.counters['cudagraph_plain_capture_failures'] += 1
                if self.plain is not None:
                    self.plain.close(sync_back=False)
                    self.plain = None
        try:
            seg_plain_eligible = SegmentedHybridMTPGraphRunner.can_use(
                self.unified, past, target, for_mtp=False, min_headroom_mib=160
            )
        except Exception as exc:
            seg_plain_eligible = False
            self._note_failure(event, 'segmented_plain', exc)
            self.counters['cudagraph_plain_eligibility_failures'] += 1
        if seg_plain_eligible:
            try:
                self.plain = SegmentedHybridMTPGraphRunner(self.unified, past, max_seq=target, max_drafts=0)
                self.plain.capture(token, cursor)
                self.counters['cudagraph_plain_captures'] += 1
                self.counters['cudagraph_segmented_kv_captures'] += 1
                event['route'] = 'segmented_plain'
                self.retry_at = 0
                return None, self.plain
            except Exception as exc:
                self._note_failure(event, 'segmented_plain', exc)
                self.counters['cudagraph_plain_capture_failures'] += 1
                if self.plain is not None:
                    self.plain.close(sync_back=False)
                    self.plain = None
        self.counters['cudagraph_unavailable_attempts'] += 1
        if event['offloaded_kv_layers'] and target > SEGMENTED_TARGET_LIMIT:
            event['segmented_target_limit'] = SEGMENTED_TARGET_LIMIT
            self.counters['cudagraph_segmented_over_limit'] += 1
        error = (
            event.get('segmented_plain_error')
            or event.get('plain_error')
            or event.get('segmented_mtp_error')
            or event.get('mtp_error')
        )
        if error:
            from quintessentia_cli.unified_runtime import _warn_runtime_once
            reason = getattr(self.unified, '_diagnostics', {}).get('cudagraph_fallback_reason', error)
            _warn_runtime_once('dense_graph_fallback', f'Dense CUDAGraph capture fallback to eager: {reason}')
        return None,None

    def close(self):
        for name in ('mtp','plain'):
            graph = getattr(self,name)
            if graph is not None:
                graph.close(sync_back=True)
                setattr(self,name,None)
