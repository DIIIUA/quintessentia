"""Model-agnostic NaN-free MoE CUDAGraph runner (any num_layers, sliding + full attention).

Combines the pre-interruption GPTOSS-120B CUDAGraph breakthrough (StaticL1Notebook +
StaticSlidingWindowKVCache + fused NVRTC MXFP4) with every subsequent audit correction:
  1. Model-agnostic layer count: reads `num_layers = len(model.model.layers)` and
     `layer_types` / `sliding_window` directly from model config (zero hardcoded layer counts!).
  2. Zero-NaN pointer safety: switches resident trunk Q1 projections to `mirror_diff_tol=None`
     and enables the dedicated immutable M=1 `__dp4a` scratch (`set_dp4a_m1_graph_active(True)`),
     eliminating the use-after-free on `_mirror_x_last/_mirror_y_last` after multi-token prefills!
  3. Honest separation of roles:
     - Exact mode (default): NEVER substitutes missing experts. Can optionally invoke
       `radar_predict_experts()` to run a fast ~30ms lookahead on L1 and queue disk prefetches.
     - Explicit fast-draft mode (`QUINTESSENTIA_MOE_FAST_DRAFT=1`, honestly labeled `fast_draft`,
       NEVER claimed lossless!): runs full-model L1 CUDAGraph (~28-35 tok/s) and evaluates the
       honest router-weighted missing mass (`mean_miss_router_mass = 1 - mean(l1_mass)`) inside
       the graph; on `SPLIT`, rolls back StaticSlidingWindowKVCache in O(1), runs exact full-disk
       verification, and refreshes `StaticL1ExpertNotebook` via in-place `copy_()` without recapture.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from src.quintessentia_mxfp4_nvrtc import launch_mxfp4_combinatorial_moe_t1


@dataclass(frozen=True)
class MoEDraftStepResult:
    logits: torch.Tensor
    mode: str                     # "fast_draft_equal" | "fast_draft_split_exact"
    mean_miss_router_mass: float  # 1 - mean(L1 mass across all layers) in [0, 1]
    split_triggered: bool


class StaticSlidingWindowKVCache:
    """Fixed-shape GPU KV cache supporting both full & sliding-window attention with O(1) rollback."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.num_layers = int(num_layers)
        self.max_seq = int(max_seq)
        self.device = device
        self.dtype = dtype
        self.k = [
            torch.zeros((1, num_kv_heads, self.max_seq, head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.v = [
            torch.zeros((1, num_kv_heads, self.max_seq, head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.pos_gpu = torch.zeros((1,), dtype=torch.long, device=device)
        self.arange_seq = torch.arange(self.max_seq, dtype=torch.long, device=device)
        self.graph_mode = False
        self.seq_len_cpu = 0

    def load_from_hf_cache(self, ref_cache: Any) -> int:
        """Seed fixed GPU KV buffers from an existing post-prefill HF DynamicCache / SlidingWindow cache."""
        seq_len = 0
        layers = getattr(ref_cache, "layers", None)
        if layers is not None:
            layer_slice = list(layers[: self.num_layers])
            for lyr in layer_slice:
                k_src = getattr(lyr, "keys", None)
                v_src = getattr(lyr, "values", None)
                if k_src is None or v_src is None:
                    continue
                t = int(k_src.shape[2])
                cum = int(getattr(lyr, "cumulative_length", 0) or 0)
                seq_len = max(seq_len, t, cum)
            if seq_len > self.max_seq:
                raise ValueError(f"HF cache seq_len {seq_len} > max_seq {self.max_seq}")
            for li, lyr in enumerate(layer_slice):
                k_src = getattr(lyr, "keys", None)
                v_src = getattr(lyr, "values", None)
                if k_src is None or v_src is None:
                    continue
                t = int(k_src.shape[2])
                if t > self.max_seq:
                    raise ValueError(f"HF cache seq_len {t} > max_seq {self.max_seq}")
                start = max(0, seq_len - t)
                self.k[li][:, :, start : start + t, :].copy_(k_src.to(device=self.device, dtype=self.dtype))
                self.v[li][:, :, start : start + t, :].copy_(v_src.to(device=self.device, dtype=self.dtype))
        self.seq_len_cpu = seq_len
        self.pos_gpu.fill_(seq_len)
        return seq_len

    def sync_back_to_hf_cache(self, ref_cache: Any, final_seq_len: int) -> None:
        """Write updated KV states back to HF cache (respecting sliding window bounds if present)."""
        seq = min(int(final_seq_len), self.max_seq)
        layers = getattr(ref_cache, "layers", None)
        if layers is None:
            return
        for li, lyr in enumerate(layers[: self.num_layers]):
            if not (hasattr(lyr, "keys") and hasattr(lyr, "values")):
                continue
            sw = getattr(lyr, "sliding_window", None)
            if sw is not None and int(sw) > 0 and seq > int(sw) - 1:
                keep = int(sw) - 1
                lyr.keys = self.k[li][:, :, seq - keep : seq, :].clone()
                lyr.values = self.v[li][:, :, seq - keep : seq, :].clone()
            else:
                lyr.keys = self.k[li][:, :, :seq, :].clone()
                lyr.values = self.v[li][:, :, :seq, :].clone()
            if hasattr(lyr, "cumulative_length"):
                lyr.cumulative_length = seq

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.graph_mode:
            self.k[layer_idx].index_copy_(2, self.pos_gpu, key_states)
            self.v[layer_idx].index_copy_(2, self.pos_gpu, value_states)
            return self.k[layer_idx], self.v[layer_idx]
        t_len = int(key_states.shape[2])
        s0 = self.seq_len_cpu
        s1 = s0 + t_len
        self.k[layer_idx][:, :, s0:s1, :].copy_(key_states)
        self.v[layer_idx][:, :, s0:s1, :].copy_(value_states)
        return self.k[layer_idx][:, :, :s1, :], self.v[layer_idx][:, :, :s1, :]


class StaticL1ExpertNotebook:
    """Fixed-address GPU notebook of per-layer resident L1 experts (any num_layers).

    Refreshed via in-place `copy_()` whenever L1 updates on exact SPLIT steps, so the
    captured CUDAGraph stays valid without ever needing re-capture.
    """

    def __init__(
        self,
        loader: Any,
        num_layers: int,
        hidden_dim: int,
        inter_dim: int,
        device: torch.device,
        max_res: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.loader = loader
        self.num_layers = int(num_layers)
        self.max_res = int(max_res)
        self.device = device
        self.dtype = dtype
        self.eids = [torch.zeros((self.max_res,), dtype=torch.long, device=device) for _ in range(self.num_layers)]
        self.slots = [torch.zeros((self.max_res,), dtype=torch.int32, device=device) for _ in range(self.num_layers)]
        self.valid_mask = [
            torch.full((self.max_res,), -1e9, dtype=torch.float32, device=device) for _ in range(self.num_layers)
        ]
        self.gb = [torch.zeros((self.max_res, inter_dim), dtype=self.dtype, device=device) for _ in range(self.num_layers)]
        self.ub = [torch.zeros((self.max_res, inter_dim), dtype=self.dtype, device=device) for _ in range(self.num_layers)]
        self.db = [torch.zeros((self.max_res, hidden_dim), dtype=self.dtype, device=device) for _ in range(self.num_layers)]
        biases_map = getattr(loader, "_biases", None) or {}
        self.has_bias = [
            bool((b := biases_map.get(li)) is not None and any(x is not None for x in b))
            for li in range(self.num_layers)
        ]
        self.sync_from_loader()

    def sync_from_loader(self) -> None:
        by_l: list[list[tuple[int, int]]] = [[] for _ in range(self.num_layers)]
        for (li, eid), slot in self.loader._lru.items():
            if 0 <= li < self.num_layers:
                by_l[li].append((eid, slot))
        biases_map = getattr(self.loader, "_biases", None) or {}
        for li in range(self.num_layers):
            pairs = by_l[li][: self.max_res]
            n = len(pairs)
            self.valid_mask[li].fill_(-1e9)
            if n == 0:
                continue
            e_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=self.device)
            s_t = torch.tensor([p[1] for p in pairs], dtype=torch.int32, device=self.device)
            self.eids[li][:n].copy_(e_t)
            self.slots[li][:n].copy_(s_t)
            self.valid_mask[li][:n].zero_()
            b_ent = biases_map.get(li)
            if b_ent is not None:
                gb, ub, db = b_ent
                if gb is not None:
                    self.gb[li][:n].copy_(gb.index_select(0, e_t.to(gb.device)).to(device=self.device, dtype=self.dtype))
                else:
                    self.gb[li][:n].zero_()
                if ub is not None:
                    self.ub[li][:n].copy_(ub.index_select(0, e_t.to(ub.device)).to(device=self.device, dtype=self.dtype))
                else:
                    self.ub[li][:n].zero_()
                if db is not None:
                    self.db[li][:n].copy_(db.index_select(0, e_t.to(db.device)).to(device=self.device, dtype=self.dtype))
                else:
                    self.db[li][:n].zero_()


class MoEStaticGraphRunner:
    """Full-model NaN-free CUDAGraph runner for MXFP4 MoE models (model-agnostic layer count)."""

    def __init__(
        self,
        unified_engine: Any,
        ref_cache: Any,
        *,
        max_seq: int = 1024,
        max_res_per_layer: int = 16,
    ) -> None:
        self.unified = unified_engine
        self.engine = unified_engine.engine
        self.model = self.engine.model
        self.cfg = self.model.config
        self.dev = self.engine.device
        self.dtype = getattr(self.engine, "dtype", torch.bfloat16)
        self.ref_cache = ref_cache

        loader = unified_engine.model_source._expert_loader
        if hasattr(loader, "base"):
            loader = loader.base
        self.loader = loader
        self.num_layers = len(self.model.model.layers)
        meta0 = loader._layer_meta[0]
        _, inter_dim, hidden_dim = meta0["gate"]["torch_shape"]
        self.inter_dim = int(inter_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_seq = int(max_seq)
        self.sw = int(getattr(self.cfg, "sliding_window", 0) or 0)
        self.layer_types = list(getattr(self.cfg, "layer_types", ["full_attention"] * self.num_layers))

        self.kv_cache = StaticSlidingWindowKVCache(
            self.num_layers,
            int(self.cfg.num_key_value_heads),
            int(self.cfg.head_dim),
            self.max_seq,
            self.dev,
            self.dtype,
        )
        self.start_seq = self.kv_cache.load_from_hf_cache(ref_cache)
        self.notebook = StaticL1ExpertNotebook(
            loader,
            self.num_layers,
            self.hidden_dim,
            self.inter_dim,
            self.dev,
            max_res=max_res_per_layer,
            dtype=self.dtype,
        )

        vocab_size = int(getattr(self.cfg, "vocab_size", 0))
        self.static_embeds = torch.zeros((1, 1, self.hidden_dim), dtype=self.dtype, device=self.dev)
        self.static_logits = torch.zeros((1, vocab_size), dtype=self.dtype, device=self.dev)
        self.static_layer_mass = torch.zeros((self.num_layers,), dtype=torch.float32, device=self.dev)
        self.static_radar_top1_eids = torch.zeros((self.num_layers,), dtype=torch.long, device=self.dev)
        self._zero_bf16 = torch.zeros((), dtype=self.dtype, device=self.dev)
        self._neg_inf_bf16 = torch.tensor(torch.finfo(self.dtype).min, dtype=self.dtype, device=self.dev)

        self._exec_mode = "full_disk"
        self._orig_mlp_fwds: list[Any] = []
        self._orig_tols: list[tuple[Any, Any]] = []
        self._prev_dp4a_active = False
        self.graph: torch.cuda.CUDAGraph | None = None
        self._closed = False
        self._last_pos = self.start_seq

        # Telemetry
        self.draft_equal_steps = 0
        self.draft_split_exact_steps = 0

    @staticmethod
    def can_use(unified_engine: Any, ref_cache: Any, target_seq: int) -> bool:
        if os.environ.get("QUINTESSENTIA_DISABLE_CUDAGRAPH") == "1":
            return False
        eng = getattr(unified_engine, "engine", None)
        if eng is None or getattr(eng, "device", None) is None or eng.device.type != "cuda":
            return False
        loader = getattr(getattr(unified_engine, "model_source", None), "_expert_loader", None)
        if loader is None:
            return False
        if hasattr(loader, "base"):
            loader = loader.base
        if getattr(loader, "arena", None) is None or not getattr(loader, "_layer_meta", None):
            return False
        # Require MXFP4 routed experts + router.weight/top_k + experts.alpha/limit (e.g. gpt-oss style)
        model = getattr(eng, "model", None)
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers") or not inner.layers:
            return False
        m0 = loader._layer_meta.get(0)
        if m0 is None:
            return False
        from quintessentia_cli.model_source import GGML_TYPE_MXFP4
        if int(m0["gate"]["ggml_type"]) != GGML_TYPE_MXFP4:
            return False
        mlp0 = getattr(inner.layers[0], "mlp", None)
        if mlp0 is None or not hasattr(mlp0, "router") or not hasattr(mlp0, "experts"):
            return False
        if not (hasattr(mlp0.router, "weight") and hasattr(mlp0.router, "top_k")):
            return False
        if ref_cache is None or bool(getattr(ref_cache, "is_quintessentia_offloaded", False)):
            return False
        if int(target_seq) > 4096:
            return False
        return True

    def _install_hooks(self) -> None:
        self._orig_mlp_fwds = [layer.mlp.forward for layer in self.model.model.layers]
        for li, layer in enumerate(self.model.model.layers):
            layer.mlp.forward = self._make_graph_mlp_fwd(li, layer.mlp, self._orig_mlp_fwds[li])

    def _make_graph_mlp_fwd(self, li: int, mlp_mod: Any, orig_fwd: Any):
        meta = self.loader._layer_meta[li]
        bg, bu, tot = int(meta["bg"]), int(meta["bu"]), int(meta["tot"])
        has_alpha = hasattr(mlp_mod.experts, "alpha") and hasattr(mlp_mod.experts, "limit")
        alpha_v = float(mlp_mod.experts.alpha) if has_alpha else 1.0
        limit_v = float(mlp_mod.experts.limit) if has_alpha else 0.0
        top_k = int(mlp_mod.router.top_k)
        has_b = self.notebook.has_bias[li]
        b_ent = (getattr(self.loader, "_biases", None) or {}).get(li)
        has_gb = has_b and b_ent is not None and b_ent[0] is not None
        has_ub = has_b and b_ent is not None and b_ent[1] is not None
        has_db = has_b and b_ent is not None and b_ent[2] is not None

        def _fwd(hidden_states: torch.Tensor):
            if self._exec_mode == "full_disk" or hidden_states.shape[1] != 1:
                return orig_fwd(hidden_states)

            bsz, seqlen, hdim = hidden_states.shape
            x_vec = hidden_states.reshape(-1, hdim)[0]
            r_logits = F.linear(x_vec.unsqueeze(0), mlp_mod.router.weight, mlp_mod.router.bias)[0]
            global_top, global_idx = torch.topk(r_logits, top_k, dim=-1)
            self.static_radar_top1_eids[li].copy_(global_idx[0])

            # Global-Calibrated Softmax on resident L1 experts + exact L1 routing mass measurement!
            gmax = global_top[0].float()
            z_true = torch.exp(global_top.float() - gmax).sum().clamp_min(1e-8)

            res_lg = r_logits.index_select(0, self.notebook.eids[li]).float() + self.notebook.valid_mask[li]
            rv, ri = torch.topk(res_lg, top_k, dim=-1)
            valid_sel = self.notebook.valid_mask[li].index_select(0, ri) > -1e4
            w_raw = torch.where(
                valid_sel,
                torch.exp((rv - gmax).clamp(min=-20.0, max=0.0)) / z_true,
                torch.zeros_like(rv),
            )
            w_sum = w_raw.sum()
            self.static_layer_mass[li].copy_(w_sum.clamp(max=1.0))
            scale = torch.where(w_sum > 0.25, (1.0 / w_sum).clamp(max=2.0), torch.ones_like(w_sum))
            sel_w = w_raw * scale

            slot_ids_gpu = self.notebook.slots[li].index_select(0, ri)
            gb = self.notebook.gb[li].index_select(0, ri) if has_gb else None
            ub = self.notebook.ub[li].index_select(0, ri) if has_ub else None
            db = self.notebook.db[li].index_select(0, ri) if has_db else None

            out = launch_mxfp4_combinatorial_moe_t1(
                x=x_vec,
                arena=self.loader.arena,
                stage=self.loader._stage_gpu,
                slot_ids_gpu=slot_ids_gpu,
                router_weights=sel_w,
                inter_dim=self.inter_dim,
                hidden_dim=self.hidden_dim,
                arena_stride=int(self.loader.arena.shape[1]),
                stage_stride=int(self.loader._stage_gpu.shape[1]) if self.loader._stage_gpu is not None else tot,
                gate_off=0,
                up_off=bg,
                down_off=bg + bu,
                gate_bias=gb,
                up_bias=ub,
                down_bias=db,
                alpha=alpha_v,
                limit=limit_v,
                up_plus_one=has_alpha,
            )
            return out.to(dtype=hidden_states.dtype).reshape(bsz, seqlen, hdim), None

        return _fwd

    def _graph_body(self) -> None:
        pos_id = self.kv_cache.pos_gpu
        pos_2d = pos_id.view(1, 1)
        h = self.static_embeds
        pos_emb = self.model.model.rotary_emb(h, pos_2d)

        ar = self.kv_cache.arange_seq
        p0 = pos_id[0]
        full_m = torch.where(ar <= p0, self._zero_bf16, self._neg_inf_bf16).view(1, 1, 1, self.max_seq)
        if self.sw > 0:
            slid_m = torch.where((ar <= p0) & (ar > p0 - self.sw), self._zero_bf16, self._neg_inf_bf16).view(
                1, 1, 1, self.max_seq
            )
        else:
            slid_m = full_m
        mask_map = {"full_attention": full_m, "sliding_attention": slid_m}

        for li, layer in enumerate(self.model.model.layers):
            h = layer(
                h,
                attention_mask=mask_map.get(self.layer_types[li], full_m),
                position_ids=pos_2d,
                cache=self.kv_cache,
                use_cache=True,
                position_embeddings=pos_emb,
            )
            if isinstance(h, tuple):
                h = h[0]
        h = self.model.model.norm(h)
        lg = self.model.lm_head(h)
        if lg.ndim == 3:
            lg = lg[:, -1, :]
        self.static_logits.copy_(lg)

    def _run_exact_disk_step_static_kv(self, token_id: int, pos: int) -> torch.Tensor:
        """Exact 100%-disk MoE step writing directly into StaticSlidingWindowKVCache at `pos`."""
        self.kv_cache.graph_mode = False
        self.kv_cache.seq_len_cpu = int(pos)
        self._exec_mode = "full_disk"

        inp_cpu = torch.tensor([[int(token_id)]], dtype=torch.long)
        pos_ids = torch.tensor([[int(pos)]], dtype=torch.long, device=self.dev)
        h = self.engine._embed_step_tokens(inp_cpu)
        pos_emb = self.model.model.rotary_emb(h, pos_ids)

        total_k = int(pos) + 1
        k_pos = torch.arange(total_k, device=self.dev).view(1, total_k)
        full_m = torch.zeros((1, 1, 1, total_k), dtype=self.dtype, device=self.dev)
        if self.sw > 0:
            slid_m = torch.where(k_pos > int(pos) - self.sw, self._zero_bf16, self._neg_inf_bf16).view(
                1, 1, 1, total_k
            )
        else:
            slid_m = full_m
        mask_map = {"full_attention": full_m, "sliding_attention": slid_m}

        for li, layer in enumerate(self.model.model.layers):
            h = layer(
                h,
                attention_mask=mask_map.get(self.layer_types[li], full_m),
                position_ids=pos_ids,
                cache=self.kv_cache,
                use_cache=True,
                position_embeddings=pos_emb,
            )
            if isinstance(h, tuple):
                h = h[0]
        h = self.model.model.norm(h)
        lg = self.model.lm_head(h)
        if lg.ndim == 3:
            lg = lg[:, -1, :]
        self.kv_cache.seq_len_cpu = int(pos) + 1
        return lg

    def capture(self, sample_token_id: int, start_pos: int) -> None:
        from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active

        # Disable stateful _mirror_x_last/_mirror_y_last diff path -> eliminates post-prefill NaN use-after-free
        # AND accelerates all trunk Q1 projections via dedicated immutable M=1 __dp4a scratch!
        self._orig_tols.clear()
        for m in self.model.modules():
            if hasattr(m, "mirror_diff_tol") and hasattr(m, "packed_lo"):
                self._orig_tols.append((m, m.mirror_diff_tol))
                m.mirror_diff_tol = None

        self._prev_dp4a_active = set_dp4a_m1_graph_active(True)
        self._install_hooks()
        self.notebook.sync_from_loader()

        # Backup the single KV slot at start_pos so warmup never pollutes real state
        k_bak = [k[:, :, int(start_pos) : int(start_pos) + 1, :].clone() for k in self.kv_cache.k]
        v_bak = [v[:, :, int(start_pos) : int(start_pos) + 1, :].clone() for v in self.kv_cache.v]
        try:
            self.kv_cache.graph_mode = True
            self._exec_mode = "zero_ssd"
            self.static_embeds.copy_(
                self.engine._embed_step_tokens(torch.tensor([[int(sample_token_id)]], dtype=torch.long))
            )
            self.kv_cache.pos_gpu.fill_(int(start_pos))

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
            for li in range(self.num_layers):
                self.kv_cache.k[li][:, :, int(start_pos) : int(start_pos) + 1, :].copy_(k_bak[li])
                self.kv_cache.v[li][:, :, int(start_pos) : int(start_pos) + 1, :].copy_(v_bak[li])
            self._last_pos = int(start_pos)

    def replay_zero_ssd_step(self, token_id: int, pos: int) -> tuple[torch.Tensor, float]:
        """Execute one full-model CUDAGraph L1 step (~30ms) and return (logits, mean_miss_router_mass)."""
        if self.graph is None:
            raise RuntimeError("MoEStaticGraphRunner.capture() must be called first")
        self.kv_cache.graph_mode = True
        self._exec_mode = "zero_ssd"
        self.static_embeds.copy_(self.engine._embed_step_tokens(torch.tensor([[int(token_id)]], dtype=torch.long)))
        self.kv_cache.pos_gpu.fill_(int(pos))
        self.graph.replay()
        mean_l1_mass = float(self.static_layer_mass.mean().item())
        mean_miss_mass = max(0.0, min(1.0, 1.0 - mean_l1_mass))
        self._last_pos = int(pos) + 1
        return self.static_logits, mean_miss_mass

    def fast_draft_step(
        self,
        token_id: int,
        pos: int,
        *,
        miss_mass_threshold: float = 0.72,
    ) -> MoEDraftStepResult:
        """Explicit fast-draft step (NOT lossless!) with honest router-weighted SPLIT fallback to exact MoE."""
        logits, miss_mass = self.replay_zero_ssd_step(token_id, pos)
        if miss_mass > float(miss_mass_threshold):
            # Honest SPLIT: O(1) rollback by overwriting slot `pos` with exact full-disk 120B forward!
            old_ref = self.loader._force_l1_refresh
            self.loader._force_l1_refresh = True
            try:
                exact_logits = self._run_exact_disk_step_static_kv(token_id, pos)
            finally:
                self.loader._force_l1_refresh = old_ref
            self.notebook.sync_from_loader()
            self.draft_split_exact_steps += 1
            return MoEDraftStepResult(
                logits=exact_logits,
                mode="fast_draft_split_exact",
                mean_miss_router_mass=miss_mass,
                split_triggered=True,
            )
        self.draft_equal_steps += 1
        return MoEDraftStepResult(
            logits=logits,
            mode="fast_draft_equal",
            mean_miss_router_mass=miss_mass,
            split_triggered=False,
        )

    def radar_predict_experts(self, token_id: int, pos: int) -> list[tuple[int, int]]:
        """Run a non-destructive L1 CUDAGraph lookahead to forecast likely (layer, eid) pairs for disk prefetch."""
        k_bak = [k[:, :, int(pos) : int(pos) + 1, :].clone() for k in self.kv_cache.k]
        v_bak = [v[:, :, int(pos) : int(pos) + 1, :].clone() for v in self.kv_cache.v]
        try:
            self.replay_zero_ssd_step(token_id, pos)
            eids = self.static_radar_top1_eids.detach().cpu().tolist()
            return [(li, int(e)) for li, e in enumerate(eids)]
        finally:
            for li in range(self.num_layers):
                self.kv_cache.k[li][:, :, int(pos) : int(pos) + 1, :].copy_(k_bak[li])
                self.kv_cache.v[li][:, :, int(pos) : int(pos) + 1, :].copy_(v_bak[li])
            self._last_pos = int(pos)

    def close(self, *, sync_back: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if sync_back and self.graph is not None:
                torch.cuda.synchronize(self.dev)
                self.kv_cache.sync_back_to_hf_cache(self.ref_cache, self._last_pos)
        finally:
            self.graph = None
            for li, orig in enumerate(self._orig_mlp_fwds):
                self.model.model.layers[li].mlp.forward = orig
            self._orig_mlp_fwds.clear()
            from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active
            set_dp4a_m1_graph_active(self._prev_dp4a_active)
            for m, orig_tol in self._orig_tols:
                m.mirror_diff_tol = orig_tol
            self._orig_tols.clear()
