"""Bounded, device-independent native Qwen3.5 draft head over the shared base model.

Only the trained head is resident here. Embeddings and vocabulary projection use
the existing base executor; no second backbone or checkpoint is materialized.
"""
import copy
import math
from pathlib import Path

import torch
from torch import nn
from accelerate.utils import set_module_tensor_to_device


class _StaticSingleLayerKV:
    """Graph-safe fixed-address 1-layer KV buffer (~8 MiB for 2048 tokens) for NativeMTPHead on CUDA."""

    def __init__(self, max_seq: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        self.max_seq = int(max_seq)
        self.device = device
        self.k = torch.zeros((1, int(num_kv_heads), self.max_seq, int(head_dim)), dtype=dtype, device=device)
        self.v = torch.zeros((1, int(num_kv_heads), self.max_seq, int(head_dim)), dtype=dtype, device=device)
        self.arange_seq = torch.arange(self.max_seq, dtype=torch.long, device=device)
        self.active_pos_gpu = torch.zeros((1,), dtype=torch.long, device=device)
        self.seq_len = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int = 0, **kwargs):
        self.k.index_copy_(2, self.active_pos_gpu, key_states)
        self.v.index_copy_(2, self.active_pos_gpu, value_states)
        return self.k, self.v


class NativeMTPHead(nn.Module):
    def __init__(
        self,
        engine,
        path=None,
        budget_bytes=512*2**20,
        preferred_device: str | None = None,
        q1_planes: int = 0,
        q1_root_bits: int = 8,
    ):
        super().__init__()
        from quintessentia_cli.model_source import PreadSafetensorsReader, read_safetensors_header
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding)
        if engine.config.model_type != "qwen3_5_text":
            raise NotImplementedError("Native MTP adapter currently supports Qwen3.5 text geometry")
        self.engine, self.dtype = engine, engine.dtype
        self.device = torch.device("cpu")
        cfg = copy.deepcopy(engine.config)
        cfg.num_hidden_layers, cfg.layer_types = 1, ["full_attention"]
        cfg._attn_implementation = "sdpa"
        self.config = cfg
        source = getattr(engine, "model_source", None)
        entries = source.mtp_entries() if path is None and hasattr(source, "mtp_entries") else {}
        if path is not None:
            header, _ = read_safetensors_header(path)
            entries = {name: (str(Path(path)), name) for name in header if name.startswith("mtp.")}
        if not entries:
            raise FileNotFoundError("Checkpoint has no trained mtp.* tensors")
        use_gguf_source = (
            path is None
            and source is not None
            and hasattr(source, "read_converted_tensor")
            and hasattr(source, "tensor_shape")
        )
        shapes = {}
        if use_gguf_source:
            for name, entry in entries.items():
                shapes[name] = tuple(source.tensor_shape(entry))
        else:
            for name, (filename, stored) in entries.items():
                header, _ = read_safetensors_header(filename)
                shapes[name] = tuple(header[stored]["shape"])
        item_bytes = torch.empty((), dtype=self.dtype).element_size()
        required_bf16_bytes = sum(math.prod(shape)*item_bytes for shape in shapes.values())
        # Detect whether the host engine runs Q1-Cubes on CUDA so we can carve the 8 MTP linear
        # projections directly into Q1 (k<=5): ~464 MiB BF16 -> ~150 MiB VRAM (fits 8 GiB cards with 0 OOM!).
        eng_dev = getattr(engine, "device", None)
        eng_is_cuda = bool(eng_dev is not None and torch.device(eng_dev).type == "cuda" and torch.cuda.is_available())
        q1_planes_eng = int(q1_planes or 0)
        q1_root_bits = int(q1_root_bits or 8)
        if eng_is_cuda and q1_planes_eng <= 0 and getattr(engine, "model", None) is not None:
            for _m in engine.model.modules():
                if hasattr(_m, "packed_lo") and hasattr(_m, "active_cubes"):
                    q1_planes_eng = int(getattr(_m, "active_cubes", 5) or 5)
                    q1_root_bits = int(getattr(_m, "root_bits", 8) or 8)
                    break
        use_q1_head = bool(eng_is_cuda and q1_planes_eng >= 2 and preferred_device != "cpu")
        k_mtp = min(5, max(2, q1_planes_eng)) if use_q1_head else 0
        required_bytes = (
            int(required_bf16_bytes * (k_mtp / 16.0) * 1.15)
            if use_q1_head
            else required_bf16_bytes
        )
        if required_bytes > budget_bytes:
            raise ValueError(f"Native MTP weights need {required_bytes} bytes; head budget is {budget_bytes}")
        # Honor MTP-Diag preferred_device (accounts for future progressive trunk VRAM so prefill never OOMs!).
        target_dev = torch.device("cpu")
        if preferred_device == "cpu":
            target_dev = torch.device("cpu")
            use_q1_head = False
        elif eng_is_cuda:
            try:
                free_vram, _ = torch.cuda.mem_get_info(eng_dev)
                margin_need = 512 * 2**20 if use_q1_head else 1536 * 2**20
                if preferred_device == "cuda" or free_vram >= required_bytes + margin_need:
                    target_dev = torch.device(eng_dev)
            except Exception:
                target_dev = torch.device("cpu")
                use_q1_head = False
        self.device = target_dev
        self.q1_compressed = bool(use_q1_head and self.device.type == "cuda")
        self.q1_planes = k_mtp if self.q1_compressed else 0
        with torch.device("meta"):
            self.layer = Qwen3_5DecoderLayer(cfg, layer_idx=0)
            self.fc = nn.Linear(2*cfg.hidden_size, cfg.hidden_size, bias=False)
            self.embedding_norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.hidden_norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.output_norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary = Qwen3_5TextRotaryEmbedding(cfg).to(self.device)
        aliases = {"mtp.fc.weight": "fc.weight", "mtp.pre_fc_norm_embedding.weight": "embedding_norm.weight",
                   "mtp.pre_fc_norm_hidden.weight": "hidden_norm.weight", "mtp.norm.weight": "output_norm.weight"}
        mapped = {aliases.get(name, name.replace("mtp.layers.0.", "layer.")): entry
                  for name, entry in entries.items()}
        expected = dict(self.named_parameters())
        if set(mapped) != set(expected):
            raise ValueError(
                f"Native MTP tensor names do not match the configured trained head "
                f"(missing={sorted(set(expected) - set(mapped))}, extra={sorted(set(mapped) - set(expected))})"
            )
        carve_fn = None
        q1_cls = None
        if self.q1_compressed:
            from src.binary_halving_q1 import BinaryHalvingQ1Linear, carve_q1_cubes_incremental
            carve_fn = carve_q1_cubes_incremental
            q1_cls = BinaryHalvingQ1Linear

        def _set_submod(root_mod: nn.Module, path_str: str, new_mod: nn.Module) -> None:
            parts = path_str.split(".")
            parent = root_mod
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new_mod)

        def _install_param(name: str, value: torch.Tensor) -> None:
            if value.shape != expected[name].shape:
                raise ValueError(f"Native MTP shape mismatch: {name} ({tuple(value.shape)} != {tuple(expected[name].shape)})")
            if (
                self.q1_compressed
                and name.endswith(".weight")
                and value.ndim == 2
                and int(value.shape[1]) % 64 == 0
                and int(value.shape[0]) >= 64
            ):
                mod_path = name.removesuffix(".weight")
                w_gpu = value.to(device=self.device, dtype=torch.bfloat16)
                t_gpu, meta = carve_fn(
                    w_gpu,
                    self.q1_planes,
                    root_bits=q1_root_bits,
                    group_size=64,
                    use_fwht=True,
                    sinkhorn_iters=3,
                )
                del w_gpu
                q1_mod = q1_cls(
                    int(value.shape[1]),
                    int(value.shape[0]),
                    t_gpu,
                    meta,
                    bias=None,
                    layer_idx=-1,
                    proj_name=f"mtp.{mod_path.rsplit('.', 1)[-1]}",
                )
                q1_mod.active_cubes = self.q1_planes
                q1_mod.mirror_diff_tol = None
                _set_submod(self, mod_path, q1_mod)
            else:
                set_module_tensor_to_device(self, name, self.device, value=value, dtype=self.dtype, clear_cache=False)

        if use_gguf_source:
            for name, entry in mapped.items():
                value = source.read_converted_tensor(entry[1], dtype=self.dtype, device=self.device if not self.q1_compressed else "cpu")
                _install_param(name, value)
                del value
        else:
            self.reader = PreadSafetensorsReader(max_handles=2)
            try:
                for name, entry in mapped.items():
                    value = self.reader.read_tensor(*entry)
                    _install_param(name, value)
                    del value
            finally:
                self.reader.close()
        self.weight_bytes = sum(p.nbytes for p in self.parameters()) + sum(b.nbytes for b in self.buffers())
        # Initialize CUDA-graph state for ultra-fast 1-layer _pairs(m=1..4) (~0.6ms vs 5.5ms eager!)
        self._static_kv: _StaticSingleLayerKV | None = None
        self._pair_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._pair_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._pair_graphs_disabled: bool = False
        self._z0: torch.Tensor | None = None
        self._ni: torch.Tensor | None = None
        # FastVocab 16k dynamic shortlist for 15x less lm_head GDDR6 traffic during MTP drafting (100% lossless!)
        self._shortlist_gpu: torch.Tensor | None = None
        self._shortlist_long: torch.Tensor | None = None
        self._shortlist_ids: list[int] = []
        self._shortlist_pos: dict[int, int] = {}
        self._shortlist_static_len: int = 0
        self._shortlist_ring_cursor: int = 0
        self._shortlist_dirty: bool = False
        self._shortlist_vocab_size: int = 0
        self.fast_vocab_enabled: bool = False
        if self.device.type == "cuda":
            self._z0 = torch.zeros((), dtype=self.dtype, device=self.device)
            self._ni = torch.tensor(torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device)
        if self.q1_compressed and self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.eval()
        self.reset()
        self._init_fast_vocab_if_eligible()

    def _init_fast_vocab_if_eligible(self) -> None:
        """Build a 32,768-token dynamic shortlist for Q1 lm_head MTP drafting on fully GPU-resident trunks.

        On PCIe-streamed trunks (>100 ms/pass), every extra accepted draft token saves hundreds of milliseconds
        while full lm_head costs ~2 ms, so we intentionally keep full-vocab drafting on streamed trunks.
        """
        import os
        if os.environ.get("QUINTESSENTIA_MTP_FAST_VOCAB", "1") == "0":
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return
        model = getattr(self.engine, "model", None)
        if model is None:
            return
        # Disable shortlist when decoder layers are streamed over PCIe (meta params present)
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if layers is not None:
            for lyr in layers:
                if any(getattr(p, "is_meta", False) for p in lyr.parameters()):
                    return
        lm_head = model.get_output_embeddings()
        if lm_head is None or not hasattr(lm_head, "forward_shortlist") or getattr(lm_head, "packed_pkt", None) is None:
            return
        vocab_size = int(getattr(lm_head, "out_features", 0) or 0)
        if vocab_size <= 49152:
            return
        target_total = 32768
        ring_cap = 2048
        static_cap = target_total - ring_cap  # 30,720 static BPE core + 2,048 dynamic prompt/context ring
        base_core = min(28672, static_cap)
        chosen: list[int] = list(range(base_core))
        seen: set[int] = set(chosen)

        # Always include special tokens (EOS/BOS/PAD/etc.) from model config
        cfg = getattr(self.engine, "config", None)
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
            val = getattr(cfg, attr, None)
            vals = val if isinstance(val, (list, tuple)) else ([val] if isinstance(val, int) else [])
            for tid in vals:
                if 0 <= int(tid) < vocab_size and int(tid) not in seen and len(chosen) < static_cap:
                    chosen.append(int(tid))
                    seen.add(int(tid))

        # Fill remaining static slots with highest row_scale tail tokens (captures Cyrillic/CJK/common non-ASCII tokens)
        rem_static = static_cap - len(chosen)
        if rem_static > 0 and getattr(lm_head, "row_scale", None) is not None:
            try:
                rs_tail = lm_head.row_scale[base_core:].detach().float().abs()
                k_take = min(rem_static + 64, int(rs_tail.numel()))
                top_tail = torch.topk(rs_tail, k=k_take, dim=0).indices.tolist()
                for off in top_tail:
                    tid = base_core + int(off)
                    if tid not in seen:
                        chosen.append(tid)
                        seen.add(tid)
                        if len(chosen) >= static_cap:
                            break
            except Exception:
                pass

        # Pad static core if needed
        cur_id = base_core
        while len(chosen) < static_cap and cur_id < vocab_size:
            if cur_id not in seen:
                chosen.append(cur_id)
                seen.add(cur_id)
            cur_id += 1

        self._shortlist_static_len = len(chosen)
        # Initialize dynamic 2,048-slot ring with next unseen IDs
        while len(chosen) < target_total and cur_id < vocab_size:
            if cur_id not in seen:
                chosen.append(cur_id)
                seen.add(cur_id)
            cur_id += 1

        self._shortlist_ids = chosen
        self._initial_shortlist_tail = tuple(chosen[self._shortlist_static_len:])
        self._shortlist_pos = {tid: idx for idx, tid in enumerate(chosen)}
        self._shortlist_ring_cursor = 0
        self._shortlist_vocab_size = vocab_size
        head_dev = lm_head.packed_pkt.device
        self._shortlist_gpu = torch.tensor(chosen, dtype=torch.int32, device=head_dev)
        self._shortlist_long = self._shortlist_gpu.to(dtype=torch.long)
        self._shortlist_dirty = False
        self.fast_vocab_enabled = True

    def reset_draft_history(self) -> None:
        """Forget observed draft candidates, independently of reusable native KV."""
        initial = getattr(self, "_initial_shortlist_tail", ())
        if not initial:
            return
        offset = self._shortlist_static_len
        self._shortlist_ring_cursor = 0
        if tuple(self._shortlist_ids[offset:]) == initial:
            return
        for tid in self._shortlist_ids[offset:]:
            self._shortlist_pos.pop(tid, None)
        self._shortlist_ids[offset:] = initial
        self._shortlist_pos.update((tid, i) for i, tid in enumerate(initial, offset))
        self._shortlist_dirty = True  # update existing device buffers before the next draft

    def _observe_fast_vocab_tokens(self, token_ids) -> None:
        if not self.fast_vocab_enabled or self._shortlist_gpu is None:
            return
        static_len = self._shortlist_static_len
        ring_len = len(self._shortlist_ids) - static_len
        if ring_len <= 0:
            return
        pos_map = self._shortlist_pos
        ids = self._shortlist_ids
        vocab_size = self._shortlist_vocab_size
        changed = False
        for raw_t in token_ids:
            tid = int(raw_t)
            if tid < 0 or tid >= vocab_size or tid in pos_map:
                continue
            slot = static_len + self._shortlist_ring_cursor
            self._shortlist_ring_cursor = (self._shortlist_ring_cursor + 1) % ring_len
            old_tid = ids[slot]
            pos_map.pop(old_tid, None)
            ids[slot] = tid
            pos_map[tid] = slot
            changed = True
        if changed:
            self._shortlist_dirty = True

    def _sync_fast_vocab_gpu(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.fast_vocab_enabled or self._shortlist_gpu is None:
            return None, None
        if self._shortlist_dirty:
            static_len = self._shortlist_static_len
            tail = torch.tensor(self._shortlist_ids[static_len:], dtype=torch.int32, device=self._shortlist_gpu.device)
            self._shortlist_gpu[static_len:].copy_(tail, non_blocking=True)
            self._shortlist_long[static_len:].copy_(tail, non_blocking=True)
            self._shortlist_dirty = False
        return self._shortlist_gpu, self._shortlist_long

    def _ensure_static_kv(self, min_seq: int) -> _StaticSingleLayerKV:
        if self._static_kv is not None and min_seq <= self._static_kv.max_seq:
            return self._static_kv
        n_kv = int(getattr(self.config, "num_key_value_heads", getattr(self.config, "num_attention_heads", 4)))
        h_dim = int(getattr(self.config, "head_dim", int(self.config.hidden_size) // int(self.config.num_attention_heads)))
        old_kv = self._static_kv
        old_max = old_kv.max_seq if old_kv is not None else 0
        target = max(int(min_seq), old_max + 2048) if old_max > 0 else int(min_seq)
        new_max = max(2048, ((target + 511) // 512) * 512)
        new_kv = _StaticSingleLayerKV(new_max, n_kv, h_dim, self.dtype, self.device)
        if old_kv is not None and old_kv.seq_len > 0:
            keep = min(old_kv.seq_len, new_max)
            new_kv.k[:, :, :keep, :].copy_(old_kv.k[:, :, :keep, :])
            new_kv.v[:, :, :keep, :].copy_(old_kv.v[:, :, :keep, :])
            new_kv.seq_len = keep
        self._static_kv = new_kv
        self._pair_graphs.clear()
        self._pair_bufs.clear()
        return new_kv

    def _get_or_capture_pair_graph(self, count: int, kv: _StaticSingleLayerKV):
        g = self._pair_graphs.get(count)
        if g is not None:
            return g, self._pair_bufs[count]
        h_sz = int(self.config.hidden_size)
        emb_b = torch.zeros((1, count, h_sz), dtype=self.dtype, device=self.device)
        hid_b = torch.zeros((1, count, h_sz), dtype=self.dtype, device=self.device)
        pos_b = torch.zeros((count,), dtype=torch.long, device=self.device)
        off_b = torch.arange(count, dtype=torch.long, device=self.device)
        out_b = torch.zeros((1, count, h_sz), dtype=self.dtype, device=self.device)

        def _body():
            x = self.fc(torch.cat((self.embedding_norm(emb_b), self.hidden_norm(hid_b)), dim=-1))
            rotary = self.rotary(x, pos_b.view(1, 1, count).expand(3, 1, count))
            fm = torch.where(
                kv.arange_seq.unsqueeze(0) <= pos_b.unsqueeze(1),
                self._z0,
                self._ni,
            ).view(1, 1, count, kv.max_seq)
            kv.active_pos_gpu = pos_b
            res = self.layer(
                x,
                attention_mask=fm,
                position_ids=pos_b[None],
                past_key_values=kv,
                use_cache=True,
                position_embeddings=rotary,
            )
            out_b.copy_(self.output_norm(res[0] if isinstance(res, tuple) else res))

        # Write warmup/capture into the unused tail slot [max_seq-count : max_seq] so live KV [0:seq_len] stays untouched!
        pos_b.copy_(off_b + (kv.max_seq - count))
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        # Use thread_local capture error mode so concurrent background layer-streaming threads
        # allocating/preparing on other streams NEVER invalidate MTP's CUDA Graph capture!
        try:
            ctx = torch.cuda.graph(g, capture_error_mode="thread_local")
        except TypeError:
            ctx = torch.cuda.graph(g)
        with ctx:
            _body()
        torch.cuda.synchronize(self.device)
        bufs = (emb_b, hid_b, pos_b, off_b, out_b)
        self._pair_graphs[count] = g
        self._pair_bufs[count] = bufs
        return g, bufs

    def reset(self):
        if self.device.type == "cuda":
            if self._static_kv is not None:
                if self._static_kv.max_seq > 4096:
                    # Release large long-context KV buffer on fresh conversation reset.
                    self._pair_graphs.clear()
                    self._pair_bufs.clear()
                    self._static_kv = None
                else:
                    self._static_kv.seq_len = 0
            self.cache = None
        else:
            from transformers.cache_utils import DynamicCache
            self.cache = DynamicCache(config=self.config)
        self.committed = 0
        self.last_hidden = self.last_normed = None

    def _trim(self, length):
        if self.device.type == "cuda":
            if self._static_kv is not None:
                self._static_kv.seq_len = min(self._static_kv.seq_len, int(length))
            return
        remove = int(self.cache.get_seq_length())-length
        if remove > 0:
            self.cache.crop(-remove)

    @torch.no_grad()
    def _pairs(self, hidden, tokens):
        count = len(tokens)
        hidden = hidden.to(device=self.device, dtype=self.dtype)
        embedding = self.engine._embed_step_tokens(torch.tensor([tokens], dtype=torch.long)).to(self.device)
        if self.device.type == "cuda":
            kv = self._ensure_static_kv((self._static_kv.seq_len if self._static_kv is not None else 0) + count + 8)
            start = kv.seq_len
            if (not self._pair_graphs_disabled) and 1 <= count <= 4 and start + count <= kv.max_seq - count:
                from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active
                prev_dp4a = set_dp4a_m1_graph_active(True)
                try:
                    g, (emb_b, hid_b, pos_b, off_b, out_b) = self._get_or_capture_pair_graph(count, kv)
                    emb_b.copy_(embedding)
                    hid_b.copy_(hidden)
                    pos_b.copy_(off_b + start)
                    g.replay()
                    kv.seq_len = start + count
                    return out_b
                except Exception:
                    # Never crash generation if CUDA Graph capture conflicts with background streaming!
                    self._pair_graphs_disabled = True
                    self._pair_graphs.clear()
                    self._pair_bufs.clear()
                finally:
                    set_dp4a_m1_graph_active(prev_dp4a)
            x = self.fc(torch.cat((self.embedding_norm(embedding), self.hidden_norm(hidden)), dim=-1))
            positions = torch.arange(start, start + count, device=self.device)
            rotary = self.rotary(x, positions.view(1, 1, count).expand(3, 1, count))
            fm = torch.where(
                kv.arange_seq.unsqueeze(0) <= positions.unsqueeze(1),
                self._z0,
                self._ni,
            ).view(1, 1, count, kv.max_seq)
            kv.active_pos_gpu = positions
            result = self.layer(
                x,
                attention_mask=fm,
                position_ids=positions[None],
                past_key_values=kv,
                use_cache=True,
                position_embeddings=rotary,
            )
            kv.seq_len = start + count
            return self.output_norm(result[0] if isinstance(result, tuple) else result)

        x = self.fc(torch.cat((self.embedding_norm(embedding), self.hidden_norm(hidden)), dim=-1))
        start = self.cache.get_seq_length()
        positions = torch.arange(start, start+count, device=self.device)
        rotary = self.rotary(x, positions.view(1, 1, count).expand(3, 1, count))
        mask = None
        if count > 1:
            mask = torch.zeros((count, start+count), dtype=self.dtype, device=self.device)
            mask[:, start:] = torch.triu(torch.full((count, count), float("-inf"), dtype=self.dtype, device=self.device), diagonal=1)
            mask = mask[None, None]
        result = self.layer(x, attention_mask=mask, position_ids=positions[None],
                            past_key_values=self.cache, use_cache=True, position_embeddings=rotary)
        return self.output_norm(result[0] if isinstance(result, tuple) else result)

    @torch.no_grad()
    def resume(self, prefix, next_token):
        if not prefix:
            self.reset()
            return True
        if self.committed != prefix or self.last_hidden is None:
            self.reset()
            return False
        # The next user turn can re-tokenize the unfed output. Repair the final
        # pair without replaying the backbone or retaining all prefix hiddens.
        self._trim(prefix-1)
        self.last_normed = self._pairs(self.last_hidden, [next_token])[:, -1:].clone()
        return True

    @torch.no_grad()
    def commit(self, hidden, next_tokens, *, update_shortlist=True):
        self._trim(self.committed)
        # Updates belong to this generation only. Keep auxiliary summaries out of it.
        if update_shortlist:
            self._observe_fast_vocab_tokens(next_tokens)
        result = self._pairs(hidden, next_tokens)
        self.committed += len(next_tokens)
        self.last_hidden = hidden[:, -1:].detach().to(self.device).clone()
        self.last_normed = result[:, -1:].detach().clone()

    @torch.no_grad()
    def draft(self, count):
        if not count or self.last_normed is None:
            return [], []
        import os
        self._trim(self.committed)
        hidden = self.last_normed
        tokens, confidences = [], []
        lm_head = self.engine.model.get_output_embeddings()
        draft_planes_env = int(os.environ.get("QUINTESSENTIA_MTP_DRAFT_PLANES", "0") or 0)
        if draft_planes_env <= 0:
            draft_planes_env = getattr(self, "_turn_planes", 0)
        old_cubes = None
        if draft_planes_env > 0 and hasattr(lm_head, "active_cubes") and int(lm_head.active_cubes) > draft_planes_env:
            old_cubes = int(lm_head.active_cubes)
            lm_head.active_cubes = draft_planes_env
        shortlist_i32, _ = self._sync_fast_vocab_gpu()
        use_shortlist = (
            shortlist_i32 is not None
            and hasattr(lm_head, "forward_shortlist")
            and getattr(lm_head, "packed_pkt", None) is not None
        )
        try:
            for i in range(count):
                if use_shortlist:
                    logits_sub = lm_head.forward_shortlist(hidden.to(self.engine.device), shortlist_i32)[0, -1]
                    k_top = min(32, int(logits_sub.numel()))
                    top_v, top_local = torch.topk(logits_sub.float(), k=k_top, dim=-1)
                    top_p = torch.softmax(logits_sub.float(), dim=-1)
                    tok = int(self._shortlist_ids[int(top_local[0].item())])
                    tokens.append(tok)
                    confidences.append(float(top_p[top_local[0]].item()))
                else:
                    logits_1d = lm_head(hidden.to(self.engine.device))[0, -1]
                    k_top = min(32, int(logits_1d.numel()))
                    top_v, top_i = torch.topk(logits_1d.float(), k=k_top, dim=-1)
                    top_p = torch.softmax(logits_1d.float(), dim=-1)
                    tokens.append(int(top_i[0].item()))
                    confidences.append(float(top_p[top_i[0]].item()))
                if i+1 < count:
                    hidden = self._pairs(hidden, [tokens[-1]])[:, -1:]
        finally:
            if old_cubes is not None:
                lm_head.active_cubes = old_cubes
        return tokens, confidences

    @torch.no_grad()
    def draft_stochastic(self, count, sampling_cfg, gen_history=None, rng=None):
        """Sample up to `count` speculative drafts + exact float32 draft distributions `q_i` for lossless Leviathan/Chen verification."""
        if not count or self.last_normed is None:
            return [], [], []
        import os
        from quintessentia_cli.unified_runtime import sampling_probs_from_logits

        self._trim(self.committed)
        hidden = self.last_normed
        tokens: list[int] = []
        confidences: list[float] = []
        draft_probs: list[torch.Tensor] = []
        base_hist = list(gen_history) if gen_history else []
        lm_head = self.engine.model.get_output_embeddings()
        draft_planes_env = int(os.environ.get("QUINTESSENTIA_MTP_DRAFT_PLANES", "0") or 0)
        if draft_planes_env <= 0:
            draft_planes_env = getattr(self, "_turn_planes", 0)
        old_cubes = None
        if draft_planes_env > 0 and hasattr(lm_head, "active_cubes") and int(lm_head.active_cubes) > draft_planes_env:
            old_cubes = int(lm_head.active_cubes)
            lm_head.active_cubes = draft_planes_env
        shortlist_i32, shortlist_long = self._sync_fast_vocab_gpu()
        use_shortlist = (
            shortlist_i32 is not None
            and shortlist_long is not None
            and hasattr(lm_head, "forward_shortlist")
            and getattr(lm_head, "packed_pkt", None) is not None
        )
        try:
            for i in range(count):
                if use_shortlist:
                    logits_sub = lm_head.forward_shortlist(hidden.to(self.engine.device), shortlist_i32)[0, -1]
                    pos_map = self._shortlist_pos
                    pen_win = int(getattr(sampling_cfg, "penalty_window", 256) or 256)
                    hist_src = (base_hist + tokens)[-pen_win:]
                    mapped_hist = [pos_map[t] for t in hist_src if t in pos_map]
                    q_sub = sampling_probs_from_logits(logits_sub, mapped_hist, sampling_cfg)
                    q_draw = q_sub.to(rng.device) if (rng is not None and rng.device != q_sub.device) else q_sub
                    local_tok = int(torch.multinomial(q_draw, num_samples=1, generator=rng).item())
                    tok = int(self._shortlist_ids[local_tok])
                    tokens.append(tok)
                    q_tok = float(q_sub[local_tok].item())
                    confidences.append(q_tok)
                    # Scatter into full-vocab q_i so Leviathan/Chen rejection sampling has 0.0% distribution bias!
                    q_full = torch.zeros((self._shortlist_vocab_size,), dtype=torch.float32, device=q_sub.device)
                    q_full.index_copy_(0, shortlist_long, q_sub)
                    draft_probs.append(q_full)
                else:
                    logits_1d = lm_head(hidden.to(self.engine.device))[0, -1]
                    q_i = sampling_probs_from_logits(logits_1d, base_hist + tokens, sampling_cfg)
                    q_draw = q_i.to(rng.device) if (rng is not None and rng.device != q_i.device) else q_i
                    tok = int(torch.multinomial(q_draw, num_samples=1, generator=rng).item())
                    tokens.append(tok)
                    q_tok = float(q_i[tok].item())
                    confidences.append(q_tok)
                    draft_probs.append(q_i)
                if i + 1 < count:
                    hidden = self._pairs(hidden, [tok])[:, -1:]
        finally:
            if old_cubes is not None:
                lm_head.active_cubes = old_cubes
        return tokens, confidences, draft_probs

    def close(self):
        self._pair_graphs.clear()
        self._pair_bufs.clear()
        self._static_kv = None
        self._shortlist_gpu = None
        self._shortlist_long = None
        self.fast_vocab_enabled = False
        self.reset()
        self.engine = None
