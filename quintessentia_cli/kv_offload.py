"""Automatic hybrid VRAM/pinned-RAM KV cache & zero-copy GQA SDPA for Quintessentia.

Eliminates three major long-context bottlenecks on consumer GPUs (4-16 GB):
1. `enable_zero_copy_gqa_sdpa()`: forces PyTorch 2.5+ native `scaled_dot_product_attention(..., enable_gqa=True)`
   in transformers 5.x so chunked prefill never materializes `repeat_kv(K, G)` / `repeat_kv(V, G)` copies
   (saves ~360 MiB peak VRAM at 23K tokens on Qwythos-9B with 0.0 numerical diff and +15% speedup).
2. `PreallocatedGPUDynamicLayer`: keeps resident full-attention KV layers directly in GDDR6 inside
   geometrically growing preallocated buffers (ZERO `torch.cat` 2x spikes!), fitting ~23K-32K tokens
   of Qwythos-9B entirely in 8 GB GDDR6 at full native decode speed.
3. `PinnedOffloadedDynamicLayer` + `_SharedGPUStagingPool` + `QuintessentiaOffloadedKVCache`:
   - Layer-wise hybrid placement: keeps as many full-attention layers in GDDR6 as physically fit,
     offloading ONLY the overflow layers to pinned Host RAM.
   - Zero-malloc double-buffer GPU staging pool (capacity rounded to 2048-token steps): eliminates
     per-token WDDM `cudaMalloc`/`cudaFree` thrashing (~205 ms/tok -> ~4.0 ms/layer at 23.7 GB/s PCIe!).
   - `transition_kv_cache_to_decode()`: reclaims freed prefill workspace (`~250-350 MiB`) at the
     prefill->decode boundary and dynamically promotes offloaded layers back into GDDR6.
"""
from __future__ import annotations

from .host_memory_pool import PoolExhausted, active_pool, pooled_empty
from .kv_capacity import kv_layer_sizes, minimum_workspace
from .kv_disk_l3 import (
    DiskKVLayerFile,
    TempDiskKVL3Store,
    _SharedDiskHostStaging,
    get_default_kv_disk_store,
    is_kv_disk_l3_enabled,
)

import os
from typing import Any

import torch

from .runtime_config import (
    _available_host_ram_bytes,
    _extract_text_config_dict,
    _kv_geometry_from_config_dict,
    _query_physical_avail_vram,
)

_MIB = 1024 ** 2
_GIB = 1024 ** 3


def empty_host_pinned_cache() -> None:
    """Release cached `cudaHostAlloc` pinned RAM blocks back to the OS (critical on WSL2 `dxgkrnl` shmem)."""
    try:
        fn = getattr(torch._C, "_host_emptyCache", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def enable_zero_copy_gqa_sdpa() -> bool:
    """Enable native zero-copy GQA in transformers SDPA when PyTorch >= 2.5 supports `enable_gqa`."""
    try:
        parts = torch.__version__.split("+")[0].split(".")
        major, minor = int(parts[0]), int(parts[1])
    except Exception:
        major, minor = 0, 0
    if (major, minor) >= (2, 5) and hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        if os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA") is None:
            os.environ["TRANSFORMERS_SDPA_FORCE_GQA"] = "1"
        return os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA") == "1"
    return False


def _count_full_attention_layers(cfg: dict[str, Any]) -> int:
    if not cfg:
        return 0
    mtype = str(cfg.get("model_type") or "").lower()
    if mtype in ("mamba", "mamba2", "falcon_mamba", "rwkv"):
        return 0
    layer_types = cfg.get("layer_types") or []
    if layer_types:
        return sum(1 for t in layer_types if t in ("full_attention", "attention"))
    return int(
        cfg.get("num_hidden_layers")
        or cfg.get("n_layers")
        or cfg.get("n_layer")
        or cfg.get("num_layers")
        or 0
    )


def _calibrated_chunk_workspace_bytes(wrapper: Any, prefill_chunk: int, hidden_size: int) -> int:
    cal = getattr(wrapper, "calibration", None)
    if isinstance(cal, dict):
        ws_mib = cal.get("chunk_workspace_mib")
        if isinstance(ws_mib, (int, float)) and ws_mib > 0:
            # Add a small 25% safety margin on top of measured chunk activation peak.
            return max(64 * _MIB, int(float(ws_mib) * 1.25 * _MIB))
    return max(160 * _MIB, min(256 * _MIB, prefill_chunk * max(hidden_size, 1024) * 16))


def plan_kv_cache(
    wrapper: Any,
    total_tokens: int,
    *,
    device: torch.device | None = None,
) -> tuple[bool, int, bool]:
    """Plan hybrid VRAM/RAM KV placement: `(use_managed_kv, offload_layer_count, disable_prefetch)`.

    - `use_managed_kv=False`: short turn where stock `DynamicCache` is tiny and cheap.
    - `use_managed_kv=True, offload_layer_count=0`: ALL full-attention layers stay resident in GDDR6
      via `PreallocatedGPUDynamicLayer` (1.0x memory, zero `torch.cat`, full GDDR6 decode speed!).
    - `use_managed_kv=True, 0 < offload_layer_count < n_full`: partial layer-wise hybrid (as many
      layers as fit stay in GDDR6; only overflow layers live in pinned Host RAM).
    - `use_managed_kv=True, offload_layer_count == n_full`: all full-attention layers in pinned RAM
      with a zero-malloc double-buffer GPU staging pool.
    """
    policy = os.environ.get("QUINTESSENTIA_KV_OFFLOAD", "auto").strip().lower()
    if policy in ("0", "false", "never", "off"):
        return False, 0, False

    inner = getattr(wrapper, "engine", wrapper)
    dev = device or getattr(wrapper, "device", None) or getattr(inner, "device", None)
    if dev is None or getattr(dev, "type", str(dev)) != "cuda" or not torch.cuda.is_available():
        return False, 0, False

    cfg = _extract_text_config_dict(inner) or _extract_text_config_dict(wrapper)
    kv_per_tok, rec_bytes, hidden_size = _kv_geometry_from_config_dict(cfg)
    if not kv_per_tok or kv_per_tok <= 0:
        return False, 0, False

    n_full = max(1, _count_full_attention_layers(cfg))
    if policy in ("1", "true", "always", "on"):
        return True, n_full, False

    plan = getattr(wrapper, "plan", None)
    prefill_chunk = int(
        getattr(wrapper, "prefill_chunk_tokens", None)
        or (getattr(plan, "prefill_chunk_tokens", None) if plan is not None else None)
        or 512
    )
    vram_mode = str(
        getattr(wrapper, "vram_mode", None)
        or (getattr(plan, "mode", None) if plan is not None else None)
        or "normal"
    ).lower()

    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            if torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) > 64 * _MIB:
                torch.cuda.empty_cache()
        except Exception:
            pass
    avail_vram, total_b = _query_physical_avail_vram(dev, plan)
    if avail_vram is None or total_b <= 0:
        return False, 0, False

    prefill_ws = _calibrated_chunk_workspace_bytes(wrapper, prefill_chunk, hidden_size)
    # Universal proportional driver/WDDM/allocator guard across all GPU sizes (4 GB -> 24+ GB),
    # applied symmetrically to BOTH 100%-GPU and hybrid regimes so no card ever clips into WDDM swap.
    if total_b >= 12 * _GIB:
        base_guard = max(int(total_b * 0.04), 384 * _MIB)
    elif total_b >= 6 * _GIB:
        base_guard = max(int(total_b * 0.05), 352 * _MIB)
    else:
        base_guard = max(int(total_b * 0.05), 192 * _MIB)
    os_guard = int(base_guard * 0.7) if vram_mode == "turbo" else base_guard
    toks = max(1, int(total_tokens))
    per_layer_kv = max(1, kv_per_tok // n_full)
    per_layer_need, staging_1 = kv_layer_sizes(toks, per_layer_kv)
    total_prealloc_need = per_layer_need * n_full
    # Don't switch back to the full chunk if it crowds out the very slot
    # needed to read this prefix. Protect all recurrent and driver reserves.
    headroom = avail_vram - rec_bytes - os_guard
    fill = (getattr(wrapper, "_calibrated_limits", None) or {}).get("context_simulation") or {}
    # A host-limited startup simulation may need some GPU layers alongside
    # a single slot. Keep that option open, subject to today's free memory.
    min_resident = int(fill.get("gpu_layers", 0)) if toks <= fill.get("tokens", 0) else 0
    workspace_room = headroom - min(total_prealloc_need, min_resident * per_layer_need + staging_1)
    if workspace_room < prefill_ws:
        minimum = minimum_workspace(prefill_ws, prefill_chunk)
        cap = min(128, prefill_chunk)
        while cap * 2 <= prefill_chunk and prefill_ws * (cap * 2) <= workspace_room * prefill_chunk:
            cap *= 2
        prefill_ws = max(minimum, prefill_ws * cap // prefill_chunk)
        if hasattr(wrapper, "_kv_chunk_cap"):
            wrapper._kv_chunk_cap = cap
    safe_kv_vram = max(0, headroom - prefill_ws)
    review = getattr(wrapper, "_open_review", None)
    if review is not None:
        review.budget(safe_kv_vram-total_prealloc_need, kv_per_tok, rec_bytes, os_guard)
    # Optional independent reading must fit *in addition* to the ordinary
    # request, never displacing KV, staging buffers or the driver reserve.
    view = getattr(getattr(wrapper, "_develop_history", None), "conditional", None)
    contact = getattr(wrapper, "_selective_contact", None)
    if contact is not None and contact.reason == "armed":
        # Main answer plus one immutable boundary and a disposable branch.
        # The boundary shares its initial append-only keys with the prompt.
        room = safe_kv_vram - total_prealloc_need
        contact.room = room
        contact.budget(toks, per_layer_kv, n_full, rec_bytes, kv_layer_sizes)
    if view is not None:
        view.room = safe_kv_vram - total_prealloc_need
        view.extra = total_prealloc_need + rec_bytes
        if getattr(view, "extra_tokens", 0):
            longer, _ = kv_layer_sizes(toks + view.extra_tokens, per_layer_kv)
            view.extra = max(per_layer_need, longer) * n_full + rec_bytes

    # Case 1: All full-attention layers fit directly in GDDR6 with PreallocatedGPUDynamicLayer!
    from src.rssf_dynamic_operators import is_rssf_balance_enabled, observe_kv_placement_balance

    rssf_kv = bool(getattr(wrapper, "enable_rssf_balance", True)) and is_rssf_balance_enabled()
    cal = getattr(wrapper, "calibration", None)
    pcie_gb_s = (
        float(cal["pcie_h2d_gb_s"])
        if isinstance(cal, dict) and isinstance(cal.get("pcie_h2d_gb_s"), (int, float))
        else None
    )

    def _record_kv_bal(n_gpu_sel: int, n_off_sel: int, st_bytes: int, dis_pf: bool) -> Any:
        # Snapshot the actual prefill plan before decode can promote any layers.
        trace = getattr(wrapper, "_prefill_plan_trace", None)
        if isinstance(trace, dict):
            trace.update(prefill_planned_total_tokens=int(total_tokens),
                         prefill_gpu_kv_layers=int(n_gpu_sel), prefill_offloaded_kv_layers=int(n_off_sel),
                         prefill_chunk_cap=int(getattr(wrapper, "_kv_chunk_cap", prefill_chunk)),
                         prefill_free_vram_mib=int(avail_vram // _MIB))
        if not rssf_kv:
            try:
                wrapper._last_kv_placement_balance = None
            except Exception:
                pass
            return None
        bal = observe_kv_placement_balance(
            n_gpu=n_gpu_sel,
            n_full=n_full,
            kv_gpu_bytes=n_gpu_sel * per_layer_need,
            staging_bytes=st_bytes,
            avail_vram_bytes=avail_vram,
            total_vram_bytes=total_b,
            reserve_bytes=os_guard + rec_bytes,
            workspace_bytes=prefill_ws,
            pcie_gb_s=pcie_gb_s,
            is_decode=False,
        )
        try:
            wrapper._last_kv_placement_balance = {
                **bal.as_dict(),
                "phase": "prefill_plan",
                "n_gpu": int(n_gpu_sel),
                "n_off": int(n_off_sel),
                "disable_prefetch": bool(dis_pf),
                "actuates_placement": False,
            }
        except Exception:
            pass
        return bal

    if total_prealloc_need <= safe_kv_vram:
        _record_kv_bal(n_full, 0, 0, False)
        # Byte accounting already includes recurrent state, workspace, rounding
        # and driver reserve. A fitted diagnostic cannot veto this placement.
        if toks >= 2048 or total_prealloc_need >= 64 * _MIB:
            return True, 0, False
        return False, 0, False

    # Case 2: Partial or full layer-wise offloading to pinned Host RAM.
    if n_full == 1:
        _record_kv_bal(0, 1, int(per_layer_need * 1.06), True)
        return True, 1, True

    # Keep as many layers in GDDR6 as physically fit alongside staging buffers.
    # If only 1 layer needs offloading, 1 staging slot suffices (single-layer sync copy is ~4 ms).
    if (n_full - 1) * per_layer_need + per_layer_need <= int(safe_kv_vram * 0.95):
        _record_kv_bal(n_full - 1, 1, per_layer_need, True)
        return True, 1, True

    # For >=2 offloaded layers, prefer 2 staging slots (async double-buffer prefetch on prefetch_stream).
    staging_2 = 2 * staging_1
    if staging_2 <= int(safe_kv_vram * 0.92) and staging_2 + min_resident * per_layer_need <= safe_kv_vram:
        n_gpu = max(0, min(n_full - 2, (safe_kv_vram - staging_2) // max(1, per_layer_need)))
        _record_kv_bal(n_gpu, n_full - n_gpu, staging_2, False)
        return True, n_full - n_gpu, False

    # Very tight VRAM (e.g. very long context or small 4-6 GB card): use 1 staging slot (lowest VRAM footprint).
    n_gpu = max(0, min(n_full - 1, max(0, safe_kv_vram - staging_1) // max(1, per_layer_need)))
    _record_kv_bal(n_gpu, n_full - n_gpu, staging_1, True)
    return True, n_full - n_gpu, True


def should_offload_kv(
    wrapper: Any,
    total_tokens: int,
    *,
    device: torch.device | None = None,
) -> tuple[bool, bool]:
    """Legacy wrapper returning `(use_managed_kv, disable_prefetch)`."""
    use_managed, _n_off, disable_pf = plan_kv_cache(wrapper, total_tokens, device=device)
    return use_managed, disable_pf


def _resident_capacity(need):
    step = 1024 if need >= 1024 else 256
    return ((need+step-1)//step)*step


def _promotion_sizes(length, live_bytes, extra_pad, initial_capacity):
    """Byte cost of the actual resident and staging allocation units."""
    if length <= 0 or live_bytes <= 0:
        return None
    per_row = (live_bytes + length - 1)//length
    rows = length + max(128, int(extra_pad))
    resident = _resident_capacity(max(256, rows))
    staging = _SharedGPUStagingPool._round_cap(max(initial_capacity, rows))
    return per_row * resident, per_row * staging


def _promotion_plan(sizes, usable, slots):
    # All-fit is a separate case: it releases both staging slots.
    if not sizes or any(item is None for item in sizes):
        return 0, 0, 0
    costs = [x[0] for x in sizes]
    total = sum(costs)
    if total <= usable:
        return len(costs), total, 0
    floor = 0
    for i in reversed(range(len(costs))):
        total -= costs[i]
        floor = max(floor, sizes[i][1])
        staging = min(slots, len(costs)-i)*floor
        if total + staging <= usable:
            return i, total, staging
    return 0, 0, min(slots, len(costs))*floor


class _SharedGPUStagingPool:
    """Zero-malloc reusable GPU double-buffer staging pool for `PinnedOffloadedDynamicLayer`.

    Allocates at most `num_slots` (1 or 2) GPU K/V buffer pairs whose sequence capacity is rounded
    up to 2048-token steps. Eliminates per-token `torch.empty` / WDDM `cudaMalloc` thrashing
    (~205 ms/token overhead -> 0 ms, unlocking full PCIe H2D bandwidth ~23 GB/s).
    """

    def __init__(self, num_slots: int = 2, initial_capacity: int = 0) -> None:
        self.num_slots = max(1, int(num_slots))
        self._initial_capacity = max(0, int(initial_capacity))
        self._slots: list[tuple[torch.Tensor | None, torch.Tensor | None, int]] = [
            (None, None, 0) for _ in range(self.num_slots)
        ]
        self._last_slot: int = -1

    @staticmethod
    def _round_cap(need: int) -> int:
        step = 2048 if need >= 2048 else 256
        return max(step, ((int(need) + step - 1) // step) * step)

    def acquire_next(
        self, b: int, h: int, need: int, d: int, dtype: torch.dtype, device: torch.device, dv: int | None = None
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Acquire a `(b, cap, h, d)` / `(b, cap, h, dv)` BSHD staging buffer pair for contiguous DMA."""
        v_dim = d if dv is None else int(dv)
        slot_id = (self._last_slot + 1) % self.num_slots
        self._last_slot = slot_id
        gk, gv, cap = self._slots[slot_id]
        dev_norm = (
            torch.device(f"cuda:{torch.cuda.current_device() if device.index is None else int(device.index)}")
            if device.type == "cuda"
            else device
        )
        if (
            gk is None
            or gv is None
            or cap < need
            or gk.shape[0] != b
            or gk.shape[2] != h
            or gk.shape[3] != d
            or gv.shape[3] != v_dim
            or gk.dtype != dtype
            or gk.device != dev_norm
        ):
            # Preallocate straight to `initial_capacity` on first touch -> ZERO reallocations & ZERO fragmentation!
            target = max(need, cap, self._initial_capacity) if cap == 0 else max(need, cap + 4096)
            new_cap = self._round_cap(target)
            # Drop old slot tensor BEFORE allocating new one to avoid peak 2x overlap.
            self._slots[slot_id] = (None, None, 0)
            del gk, gv
            try:
                gk = torch.empty((b, new_cap, h, d), dtype=dtype, device=device)
                gv = torch.empty((b, new_cap, h, v_dim), dtype=dtype, device=device)
            except torch.cuda.OutOfMemoryError:
                # V can fail after K succeeds. Drop the partial pair before
                # empty_cache and before evaluating the fallback allocation.
                gk = gv = None
                # Reclaim all other idle staging slots and fall back to exact `need` without +4096 padding.
                self.release_all()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                new_cap = max(1, int(need))
                try:
                    gk = torch.empty((b, new_cap, h, d), dtype=dtype, device=device)
                    gv = torch.empty((b, new_cap, h, v_dim), dtype=dtype, device=device)
                except torch.cuda.OutOfMemoryError:
                    # Callers can retain the traceback while handling OOM;
                    # its frame must not keep a half-allocated pair alive.
                    gk = gv = None
                    raise
            self._slots[slot_id] = (gk, gv, new_cap)
        return slot_id, gk, gv

    def release_all(self) -> None:
        self._slots = [(None, None, 0) for _ in range(self.num_slots)]
        self._last_slot = -1


def _same_device(a: torch.device | None, b: torch.device | None) -> bool:
    if a is None or b is None:
        return a == b
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return True
    ia = 0 if a.index is None else int(a.index)
    ib = 0 if b.index is None else int(b.index)
    return ia == ib


class DecodeKVReads:
    """Prefix loads submitted by the offloaded layers in one decode loop.

    Count the source payload once per K/V pair, excluding newly appended rows,
    promotion, D2H, and GPU-to-GPU staging copies. No CUDA synchronization.
    """

    def __init__(self, cache):
        self.layers = [layer for layer in getattr(cache, "layers", ()) or ()
                       if hasattr(layer, "_decode_kv_reads")]
        self.slots = getattr(getattr(cache, "_staging_pool", None), "num_slots", 0)
        self.loads = {}
        self.reused = 0
        for layer in self.layers:
            layer._decode_kv_reads = self

    def record(self, layer, n, path, pinned=False):
        disk = layer._disk_layer
        if disk is not None:
            source = "disk_int8" if disk.quant_int8 else "disk"
            stride = disk.bytes_per_token
        else:
            source = "pinned" if pinned else "pageable"
            k, v = layer._cpu_k, layer._cpu_v
            stride = k.shape[0] * k.shape[2] * (
                k.shape[3] * k.element_size() + v.shape[3] * v.element_size())
        key = (source, path)
        calls, payload = self.loads.get(key, (0, 0))
        self.loads[key] = calls + 1, payload + int(n * stride)

    def finish(self):
        for layer in self.layers:
            layer._decode_kv_reads = None
        result = {
            "offloaded_layers": len(self.layers),
            "staging_slots": self.slots if self.layers else 0,
            "prefix_loads": sum(c for c, _ in self.loads.values()),
            "source_bytes": sum(b for _, b in self.loads.values()),
            "prefetched_updates": self.reused,
            "loads": [{"source": source, "path": path, "count": count, "bytes": size}
                      for (source, path), (count, size) in sorted(self.loads.items())],
        }
        self.layers.clear()
        return result


def _build_kv_classes():
    from transformers.cache_utils import DynamicCache, DynamicLayer
    _shared_same_device = _same_device

    class PreallocatedGPUDynamicLayer(DynamicLayer):
        """Full-attention KV layer resident in GDDR6 with geometric preallocation (zero `torch.cat`).

        Uses 1.0x VRAM instead of stock `DynamicLayer`'s ~1.85-2.0x reallocation spikes,
        and supports O(1) rollback (`crop`) plus zero-copy snapshot/restore for speculation.
        """

        is_quintessentia_prealloc_layer = True

        def __init__(
            self,
            *,
            initial_capacity: int = 4096,
            target_device: torch.device | None = None,
        ) -> None:
            super().__init__()
            self._initial_capacity = max(256, int(initial_capacity))
            self.device = target_device
            self._gpu_k: torch.Tensor | None = None
            self._gpu_v: torch.Tensor | None = None
            self._cap: int = 0
            self._seq_len: int = 0
            self.keys = None
            self.values = None
            self.is_initialized = False

        def set_chunk_pad(self, chunk_pad: int) -> None:
            return

        _same_device = staticmethod(_shared_same_device)

        def _ensure_gpu_capacity(
            self, b: int, h: int, need: int, d: int, dtype: torch.dtype, dev: torch.device, dv: int | None = None
        ) -> None:
            v_dim = d if dv is None else int(dv)
            if (
                self._gpu_k is not None
                and self._gpu_v is not None
                and need <= self._cap
                and self._gpu_k.shape[0] == b
                and self._gpu_k.shape[2] == h
                and self._gpu_k.shape[3] == d
                and self._gpu_v.shape[3] == v_dim
                and self._same_device(self._gpu_k.device, dev)
            ):
                return
            if self._cap == 0:
                new_cap = max(need, self._initial_capacity)
            else:
                # Grow conservatively on large contexts (>=16K) so 8 GB GPUs never jump +25% (+256 MiB) needlessly.
                extra = 1024 if self._cap >= 16384 else max(2048, self._cap // 4)
                new_cap = max(need, self._cap + extra)
            new_cap = _resident_capacity(new_cap)
            # Store in BSHD `(b, cap, h, d/v_dim)` layout so `[:, :n, :, :]` is 100% contiguous for fast DMA & views.
            nk = pooled_empty((b, new_cap, h, d), dtype=dtype, device=dev, pool_tag='kv')
            nv = pooled_empty((b, new_cap, h, v_dim), dtype=dtype, device=dev, pool_tag='kv')
            if self._gpu_k is not None and self._seq_len > 0:
                n = self._seq_len
                nk[:, :n, :, :].copy_(self._gpu_k[:, :n, :, :])
                nv[:, :n, :, :].copy_(self._gpu_v[:, :n, :, :])
            self._gpu_k = nk
            self._gpu_v = nv
            self._cap = new_cap
            self.device = nk.device
            # Rebind public views immediately so the previous `_gpu_k`/`_gpu_v` storage is freed at once!
            if self._seq_len > 0:
                self.keys = nk[:, :self._seq_len, :, :].transpose(1, 2)
                self.values = nv[:, :self._seq_len, :, :].transpose(1, 2)
            else:
                self.keys = None
                self.values = None

        def seed_from_cpu_tensors(
            self, k_cpu: torch.Tensor, v_cpu: torch.Tensor, target_device: torch.device, *, is_bshd: bool = False
        ) -> None:
            if is_bshd:
                b, seq_len, h, d = k_cpu.shape
                dv = int(v_cpu.shape[3])
                k_bshd, v_bshd = k_cpu, v_cpu
            else:
                b, h, seq_len, d = k_cpu.shape
                dv = int(v_cpu.shape[3])
                # Convert to contiguous BSHD on CPU so GPU never allocates a hidden temp transpose buffer!
                k_bshd = k_cpu.transpose(1, 2).contiguous()
                v_bshd = v_cpu.transpose(1, 2).contiguous()
            self.device = target_device
            self._ensure_gpu_capacity(b, h, max(seq_len, self._initial_capacity), d, k_bshd.dtype, target_device, dv=dv)
            assert self._gpu_k is not None and self._gpu_v is not None
            nb = k_bshd.is_contiguous() and k_bshd.is_pinned() and target_device.type == "cuda"
            self._gpu_k[:, :seq_len, :, :].copy_(k_bshd, non_blocking=nb)
            self._gpu_v[:, :seq_len, :, :].copy_(v_bshd, non_blocking=nb)
            self._seq_len = int(seq_len)
            self.keys = self._gpu_k[:, :seq_len, :, :].transpose(1, 2)
            self.values = self._gpu_v[:, :seq_len, :, :].transpose(1, 2)
            self.is_initialized = True

        def export_bshd_slices(self) -> tuple[torch.Tensor, torch.Tensor] | None:
            if self._gpu_k is None or self._gpu_v is None or self._seq_len <= 0:
                return None
            return self._gpu_k[:, :self._seq_len, :, :], self._gpu_v[:, :self._seq_len, :, :]

        def prefetch(self) -> None:
            return

        def offload(self) -> None:
            return

        def update(
            self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
        ) -> tuple[torch.Tensor, torch.Tensor]:
            dev = key_states.device
            if not self.is_initialized:
                self.device = dev
                self.is_initialized = True
            b, h, q_len, d = key_states.shape
            dv = int(value_states.shape[3])
            old_len = self._seq_len
            new_len = old_len + q_len
            self._ensure_gpu_capacity(b, h, new_len, d, key_states.dtype, dev, dv=dv)
            assert self._gpu_k is not None and self._gpu_v is not None
            self._gpu_k[:, old_len:new_len, :, :].copy_(key_states.transpose(1, 2))
            self._gpu_v[:, old_len:new_len, :, :].copy_(value_states.transpose(1, 2))
            self._seq_len = new_len
            self.keys = self._gpu_k[:, :new_len, :, :].transpose(1, 2)
            self.values = self._gpu_v[:, :new_len, :, :].transpose(1, 2)
            return self.keys, self.values

        def get_seq_length(self) -> int:
            return self._seq_len

        def crop(self, tokens_to_remove: int) -> None:
            if tokens_to_remove > 0:
                raise ValueError(
                    f"Calling `crop` with a positive value ({tokens_to_remove}) is not supported."
                )
            if tokens_to_remove == 0 or not self.is_initialized:
                return
            self._seq_len = max(0, self._seq_len - abs(tokens_to_remove))
            if self._gpu_k is not None:
                self.keys = self._gpu_k[:, :self._seq_len, :, :].transpose(1, 2)
                self.values = self._gpu_v[:, :self._seq_len, :, :].transpose(1, 2)

        def reset(self) -> None:
            self._gpu_k = None
            self._gpu_v = None
            self._cap = 0
            self._seq_len = 0
            self.keys = None
            self.values = None
            self.is_initialized = False
            self.__dict__.pop("_quintessentia_pinned_seq_len", None)

        def kv_bytes(self) -> int:
            if self._gpu_k is None:
                return 0
            return int(self._gpu_k.nbytes + self._gpu_v.nbytes)

    class PinnedOffloadedDynamicLayer(DynamicLayer):
        """Full-attention KV layer backed by geometrically growing pinned Host RAM buffers.

        - `update()` appends ONLY the newly generated `q_len` tokens to pinned CPU RAM (never
          re-copying the entire history GPU->CPU) and writes them in-place into a reusable GPU
          staging buffer from `_SharedGPUStagingPool` (ZERO per-token `torch.empty`!).
        - `prefetch()` asynchronously streams `[:seq_len]` from pinned RAM into the alternate
          staging pool slot on `Cache.prefetch_stream`.
        - `promote_to_gpu()` migrates the layer back into GDDR6 (`PreallocatedGPUDynamicLayer`)
          when prefill workspace is freed at the prefill->decode boundary.
        """

        is_quintessentia_pinned_layer = True
        _same_device = staticmethod(_shared_same_device)

        def __init__(
            self,
            *,
            initial_capacity: int = 4096,
            chunk_pad: int = 512,
            pin_memory: bool = True,
            target_device: torch.device | None = None,
            disable_prefetch: bool = False,
            staging_pool: _SharedGPUStagingPool | None = None,
            disk_l3_store: TempDiskKVL3Store | None = None,
            disk_host_staging: _SharedDiskHostStaging | None = None,
            start_on_disk: bool = False,
        ) -> None:
            super().__init__()
            self._initial_capacity = max(256, int(initial_capacity))
            self._chunk_pad = max(1, int(chunk_pad))
            self._pin_memory = bool(pin_memory)
            self._disable_prefetch = bool(disable_prefetch)
            self._staging_pool = staging_pool
            self._disk_l3_store = disk_l3_store
            self._disk_host_staging = disk_host_staging
            self._start_on_disk = bool(start_on_disk)
            self._decode_kv_reads = None
            self._disk_layer: DiskKVLayerFile | None = None
            self.device = target_device
            self._cpu_k: torch.Tensor | None = None
            self._cpu_v: torch.Tensor | None = None
            self._cap: int = 0
            self._seq_len: int = 0
            self._gpu_k_buf: torch.Tensor | None = None
            self._gpu_v_buf: torch.Tensor | None = None
            self._prefetched_len: int = 0
            self.keys = None
            self.values = None
            self.is_initialized = False

        @property
        def is_disk_backed(self) -> bool:
            return self._disk_layer is not None

        def _spill_to_disk(
            self, b: int, h: int, d: int, dv: int, dtype: torch.dtype
        ) -> bool:
            """Spill this layer to the self-cleaning temporary Disk L3 store (0 B persistent RAM)."""
            if self._disk_layer is not None:
                return True
            store = self._disk_l3_store
            if store is None or not store.enabled:
                return False
            try:
                lf = store.create_layer_file(b=b, h=h, d=d, dv=dv, dtype=dtype, tag="kv")
                if self._cpu_k is not None and self._cpu_v is not None and self._seq_len > 0:
                    if self.device is not None and self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    lf.write_tokens(
                        0,
                        self._cpu_k[:, :self._seq_len, :, :],
                        self._cpu_v[:, :self._seq_len, :, :],
                    )
            except Exception:
                return False
            self._cpu_k = None
            self._cpu_v = None
            self._cap = 0
            self._disk_layer = lf
            pool = active_pool()
            if pool is not None:
                try:
                    pool.reclaim()
                except Exception:
                    pass
            return True

        def set_chunk_pad(self, chunk_pad: int) -> None:
            self._chunk_pad = max(1, int(chunk_pad))

        def _alloc_cpu_pair(
            self, b: int, h: int, cap: int, d: int, dtype: torch.dtype, dv: int | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Store in BSHD `(b, cap, h, d/v_dim)` layout so `[:, :n, :, :]` is 100% contiguous for zero-copy PCIe DMA!
            # Guard OS headroom so pinned `cudaHostAlloc` (WSL2 `dxgkrnl` shmem) can NEVER starve the host kernel.
            v_dim = d if dv is None else int(dv)
            use_pin = self._pin_memory and torch.cuda.is_available()
            if active_pool() is not None:
                nk = pooled_empty((b, cap, h, d), dtype=dtype, device='cpu', pool_tag='kv')
                try:
                    nv = pooled_empty((b, cap, h, v_dim), dtype=dtype, device='cpu', pool_tag='kv')
                except BaseException:
                    nk = None
                    raise
                return nk, nv
            if use_pin:
                elem_b = torch.empty((), dtype=dtype).element_size()
                need_b = int(b * cap * h * (d + v_dim) * elem_b)
                os_floor = int(1.5 * _GIB)
                # WSL already has a Windows watcher. Bound every pair by
                # both guest RAM and the unspent host sample, even during
                # an unpark burst. Keep the slower probe for missing data.
                from . import commit_monitor
                from .host_memory_pool import is_wsl
                monitor = commit_monitor._ACTIVE
                if monitor is not None and is_wsl():
                    for attempt in range(2):
                        with monitor.kv_pin_credit(need_b, os_floor, _available_host_ram_bytes()) as allow:
                            if allow is None:
                                break
                            if allow:
                                try:
                                    return self._empty_cpu_pair(b, h, cap, d, v_dim, dtype, True)
                                except RuntimeError:
                                    use_pin = False
                                    break
                        if attempt == 0:
                            empty_host_pinned_cache()
                    else:
                        use_pin = False
                    if not use_pin:
                        return self._empty_cpu_pair(b, h, cap, d, v_dim, dtype, False)
                from .cache_budget import read_host_cache_memory
                def pin_headroom():
                    memory = read_host_cache_memory()
                    available = memory.available_bytes
                    if memory.commit_available_bytes is not None:
                        available = min(available,memory.commit_available_bytes)
                    return max(0,available)
                avail_ram = pin_headroom()
                if (avail_ram - need_b) < os_floor:
                    empty_host_pinned_cache()
                    avail_ram = pin_headroom()
                if (avail_ram - need_b) < os_floor:
                    use_pin = False
            if use_pin:
                try:
                    return self._empty_cpu_pair(b, h, cap, d, v_dim, dtype, True)
                except RuntimeError:
                    pass
            return self._empty_cpu_pair(b, h, cap, d, v_dim, dtype, False)

        @staticmethod
        def _empty_cpu_pair(b, h, cap, d, v_dim, dtype, pin):
            nk = torch.empty((b, cap, h, d), dtype=dtype, device="cpu", pin_memory=pin)
            nv = torch.empty((b, cap, h, v_dim), dtype=dtype, device="cpu", pin_memory=pin)
            return nk, nv

        def _ensure_cpu_capacity(
            self, b: int, h: int, need: int, d: int, dtype: torch.dtype, dv: int | None = None
        ) -> None:
            v_dim = d if dv is None else int(dv)
            if self._disk_layer is not None:
                return
            if self._start_on_disk and self._spill_to_disk(b, h, d, v_dim, dtype):
                return
            if (
                self._cpu_k is not None
                and self._cpu_v is not None
                and need <= self._cap
                and self._cpu_k.shape[0] == b
                and self._cpu_k.shape[2] == h
                and self._cpu_k.shape[3] == d
                and self._cpu_v.shape[3] == v_dim
            ):
                return
            if self._cap == 0:
                new_cap = max(need, self._initial_capacity)
            else:
                new_cap = max(need, self._cap + max(4096, self._cap // 2))
            pool = active_pool()
            elem_b = torch.empty((), dtype=dtype).element_size()
            per_tok_pair_b = max(1, int(b * h * (d + v_dim) * elem_b))
            if pool is not None:
                io_reserve = min(32 * _MIB, max(0, int(pool.capacity) // 16))
                # Use 256-token granularity inside a fixed RAM pool so QuintessentiaOffloadedKVCache's
                # fair-share per-layer initial_capacity is honored without layer 0 rounding up and starving layer N-1.
                step = 256
                cand_cap = ((new_cap + step - 1) // step) * step
                avail_for_kv = max(0, int(pool.available_bytes) - io_reserve)
                if cand_cap > need and (cand_cap * per_tok_pair_b) > avail_for_kv:
                    tight = ((need + 255) // 256) * 256
                    if (tight * per_tok_pair_b) <= avail_for_kv:
                        cand_cap = tight
                    else:
                        cand_cap = max(1, int(need))
                if (cand_cap * per_tok_pair_b) > avail_for_kv and self._spill_to_disk(b, h, d, v_dim, dtype):
                    return
                new_cap = cand_cap
            else:
                new_cap = ((new_cap + 1023) // 1024) * 1024
                if self._disk_l3_store is not None and self._disk_l3_store.enabled:
                    need_b = new_cap * per_tok_pair_b
                    avail_ram = _available_host_ram_bytes()
                    if avail_ram > 0 and (avail_ram - need_b) < int(1.0 * _GIB):
                        empty_host_pinned_cache()
                        avail_ram = _available_host_ram_bytes()
                        if avail_ram > 0 and (avail_ram - need_b) < int(1.0 * _GIB):
                            if self._spill_to_disk(b, h, d, v_dim, dtype):
                                return
            try:
                nk, nv = self._alloc_cpu_pair(b, h, new_cap, d, dtype, dv=v_dim)
            except (PoolExhausted, MemoryError, RuntimeError):
                if self._spill_to_disk(b, h, d, v_dim, dtype):
                    return
                raise
            if self._cpu_k is not None and self._seq_len > 0:
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                n = self._seq_len
                nk[:, :n, :, :].copy_(self._cpu_k[:, :n, :, :])
                nv[:, :n, :, :].copy_(self._cpu_v[:, :n, :, :])
            self._cpu_k = nk
            self._cpu_v = nv
            self._cap = new_cap

        def _acquire_gpu_staging(
            self, b: int, h: int, need: int, d: int, dtype: torch.dtype, dev: torch.device, dv: int | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            v_dim = d if dv is None else int(dv)
            if self._staging_pool is not None:
                _, gk, gv = self._staging_pool.acquire_next(b, h, need, d, dtype, dev, dv=v_dim)
                return gk, gv
            step = 2048 if need >= 2048 else 256
            cap = ((need + step - 1) // step) * step
            return (
                torch.empty((b, cap, h, d), dtype=dtype, device=dev),
                torch.empty((b, cap, h, v_dim), dtype=dtype, device=dev),
            )

        def seed_from_cpu_tensors(
            self, k_cpu: torch.Tensor, v_cpu: torch.Tensor, target_device: torch.device, *, is_bshd: bool = False
        ) -> None:
            if is_bshd:
                b, seq_len, h, d = k_cpu.shape
                dv = int(v_cpu.shape[3])
                k_bshd, v_bshd = k_cpu, v_cpu
            else:
                b, h, seq_len, d = k_cpu.shape
                dv = int(v_cpu.shape[3])
                k_bshd = k_cpu.transpose(1, 2)
                v_bshd = v_cpu.transpose(1, 2)
            self.device = target_device
            self._ensure_cpu_capacity(b, h, seq_len + self._chunk_pad, d, k_bshd.dtype, dv=dv)
            if self._disk_layer is not None:
                self._disk_layer.write_tokens(0, k_bshd, v_bshd)
                self._seq_len = int(seq_len)
                self._gpu_k_buf = None
                self._gpu_v_buf = None
                self._prefetched_len = 0
                self.keys = None
                self.values = None
                self.is_initialized = True
                return
            assert self._cpu_k is not None and self._cpu_v is not None
            self._cpu_k[:, :seq_len, :, :].copy_(k_bshd)
            self._cpu_v[:, :seq_len, :, :].copy_(v_bshd)
            self._seq_len = int(seq_len)
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            self.keys = self._cpu_k[:, :seq_len, :, :].transpose(1, 2)
            self.values = self._cpu_v[:, :seq_len, :, :].transpose(1, 2)
            self.is_initialized = True

        def export_bshd_slices(self) -> tuple[torch.Tensor, torch.Tensor] | None:
            if self._disk_layer is not None and self._seq_len > 0:
                return self._disk_layer.read_dequantized_cpu(self._seq_len)
            if self._cpu_k is None or self._cpu_v is None or self._seq_len <= 0:
                return None
            return self._cpu_k[:, :self._seq_len, :, :], self._cpu_v[:, :self._seq_len, :, :]

        def export_disk_handle(self) -> tuple[DiskKVLayerFile, int] | None:
            """Transfer ownership of the temporary Disk L3 file handle zero-copy (for session parking)."""
            if self._disk_layer is None or self._seq_len <= 0:
                return None
            lf = self._disk_layer
            n = int(self._seq_len)
            self._disk_layer = None
            self._seq_len = 0
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            self.keys = None
            self.values = None
            self.is_initialized = False
            return lf, n

        def adopt_disk_handle(
            self,
            lf: DiskKVLayerFile,
            seq_len: int,
            target_device: torch.device,
        ) -> bool:
            """Adopt a parked Disk L3 layer file handle zero-copy (`0 B` RAM, `0 ms` copy)."""
            n = int(seq_len)
            if lf is None or n <= 0:
                return False
            if self._disk_layer is not None and self._disk_layer is not lf:
                self._disk_layer.close()
            self._cpu_k = None
            self._cpu_v = None
            self._cap = 0
            self._disk_layer = lf
            self.device = target_device
            self._seq_len = n
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            self.keys = None
            self.values = None
            self.is_initialized = True
            return True

        def export_bshd_backing(self) -> tuple[torch.Tensor, torch.Tensor, int] | None:
            if self._cpu_k is None or self._cpu_v is None or self._seq_len <= 0:
                return None
            return self._cpu_k, self._cpu_v, int(self._seq_len)

        def adopt_cpu_buffers(
            self,
            k_buf: torch.Tensor,
            v_buf: torch.Tensor,
            seq_len: int,
            target_device: torch.device,
        ) -> bool:
            """Adopt existing BSHD host buffers zero-copy when capacity covers `seq_len + chunk_pad`."""
            n = int(seq_len)
            if (
                n <= 0
                or k_buf is None
                or v_buf is None
                or k_buf.device.type != "cpu"
                or v_buf.device.type != "cpu"
                or k_buf.ndim != 4
                or v_buf.ndim != 4
                or not k_buf.is_contiguous()
                or not v_buf.is_contiguous()
                or k_buf.shape[:3] != v_buf.shape[:3]
                or k_buf.shape[1] < n
            ):
                return False
            self.device = target_device
            self._cpu_k = k_buf
            self._cpu_v = v_buf
            self._cap = int(k_buf.shape[1])
            self._seq_len = n
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            self.keys = self._cpu_k[:, :n, :, :].transpose(1, 2)
            self.values = self._cpu_v[:, :n, :, :].transpose(1, 2)
            self.is_initialized = True
            return True

        def promote_to_gpu(self, extra_pad: int = 512) -> PreallocatedGPUDynamicLayer | None:
            """Promote this pinned-RAM or Disk-L3 layer into a resident GDDR6 `PreallocatedGPUDynamicLayer`."""
            if (
                not self.is_initialized
                or (self._cpu_k is None and self._disk_layer is None)
                or self.device is None
                or self.device.type != "cuda"
            ):
                return None
            n = self._seq_len
            gpu_layer = PreallocatedGPUDynamicLayer(
                initial_capacity=max(256, n + max(128, int(extra_pad))),
                target_device=self.device,
            )
            if n > 0:
                if self._disk_layer is not None:
                    lf = self._disk_layer
                    gpu_layer.device = self.device
                    gpu_layer._ensure_gpu_capacity(
                        lf.b, lf.h, max(n, gpu_layer._initial_capacity), lf.d, lf.dtype, self.device, dv=lf.dv
                    )
                    assert gpu_layer._gpu_k is not None and gpu_layer._gpu_v is not None
                    lf.read_into_gpu_slices(n, gpu_layer._gpu_k, gpu_layer._gpu_v, host_staging=self._disk_host_staging)
                    gpu_layer._seq_len = int(n)
                    gpu_layer.keys = gpu_layer._gpu_k[:, :n, :, :].transpose(1, 2)
                    gpu_layer.values = gpu_layer._gpu_v[:, :n, :, :].transpose(1, 2)
                    gpu_layer.is_initialized = True
                else:
                    assert self._cpu_k is not None and self._cpu_v is not None
                    gpu_layer.seed_from_cpu_tensors(
                        self._cpu_k[:, :n, :, :],
                        self._cpu_v[:, :n, :, :],
                        self.device,
                        is_bshd=True,
                    )
            self.reset()
            return gpu_layer

        def active_kv_bytes(self) -> int:
            if self._seq_len <= 0:
                return 0
            if self._disk_layer is not None:
                lf = self._disk_layer
                elem_b = torch.empty((), dtype=lf.dtype).element_size()
                return int(lf.b * lf.h * (lf.d + lf.dv) * elem_b) * self._seq_len
            if self._cpu_k is None or self._cpu_v is None:
                return 0
            per_tok = int(
                self._cpu_k.shape[0]
                * self._cpu_k.shape[2]
                * (self._cpu_k.shape[3] + self._cpu_v.shape[3])
                * self._cpu_k.element_size()
            )
            return per_tok * self._seq_len

        def prefetch(self, *, force: bool = False) -> None:
            if (
                (self._disable_prefetch and not force)
                or not self.is_initialized
                or self._seq_len <= 0
                or (self._cpu_k is None and self._disk_layer is None)
                or self.device is None
                or self.device.type != "cuda"
            ):
                return
            n = self._seq_len
            if self._gpu_k_buf is not None and self._prefetched_len == n:
                return
            if self._disk_layer is not None:
                lf = self._disk_layer
                gpu_need = n + self._chunk_pad
                try:
                    gk, gv = self._acquire_gpu_staging(lf.b, lf.h, gpu_need, lf.d, lf.dtype, self.device, dv=lf.dv)
                except torch.cuda.OutOfMemoryError:
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    return
                lf.read_into_gpu_slices(n, gk, gv, host_staging=self._disk_host_staging)
                if self._decode_kv_reads is not None:
                    self._decode_kv_reads.record(self, n, "prefetch")
                self._gpu_k_buf = gk
                self._gpu_v_buf = gv
                self._prefetched_len = n
                return
            assert self._cpu_k is not None and self._cpu_v is not None
            b, _, h, d = self._cpu_k.shape
            dv = int(self._cpu_v.shape[3])
            gpu_need = n + self._chunk_pad
            try:
                gk, gv = self._acquire_gpu_staging(b, h, gpu_need, d, self._cpu_k.dtype, self.device, dv=dv)
            except torch.cuda.OutOfMemoryError:
                # Prefetch is strictly optional; skip gracefully on tight VRAM so update() can proceed cleanly.
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                return
            nb = self._cpu_k.is_pinned()
            gk[:, :n, :, :].copy_(self._cpu_k[:, :n, :, :], non_blocking=nb)
            gv[:, :n, :, :].copy_(self._cpu_v[:, :n, :, :], non_blocking=nb)
            if self._decode_kv_reads is not None:
                self._decode_kv_reads.record(self, n, "prefetch", nb)
            self._gpu_k_buf = gk
            self._gpu_v_buf = gv
            self._prefetched_len = n

        def update(
            self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
        ) -> tuple[torch.Tensor, torch.Tensor]:
            dev = key_states.device
            if not self.is_initialized:
                self.device = dev
                self.is_initialized = True
            b, h, q_len, d = key_states.shape
            dv = int(value_states.shape[3])
            old_len = self._seq_len
            new_len = old_len + q_len
            self._ensure_cpu_capacity(b, h, new_len, d, key_states.dtype, dv=dv)

            # Make tiny new q_len slice contiguous in BSHD on GPU before async D2H DMA / Disk L3 append
            k_new_bshd = key_states.transpose(1, 2).contiguous()
            v_new_bshd = value_states.transpose(1, 2).contiguous()

            if (self._decode_kv_reads is not None and old_len and self._gpu_k_buf is not None
                    and self._prefetched_len == old_len and self._same_device(self._gpu_k_buf.device, dev)):
                self._decode_kv_reads.reused += 1
            if self._disk_layer is not None:
                self._disk_layer.write_tokens(old_len, k_new_bshd, v_new_bshd)
                if old_len == 0:
                    out_k = key_states
                    out_v = value_states
                elif (
                    self._gpu_k_buf is not None
                    and self._prefetched_len == old_len
                    and self._same_device(self._gpu_k_buf.device, dev)
                    and self._gpu_k_buf.shape[1] >= new_len
                ):
                    self._gpu_k_buf[:, old_len:new_len, :, :].copy_(k_new_bshd)
                    self._gpu_v_buf[:, old_len:new_len, :, :].copy_(v_new_bshd)
                    out_k = self._gpu_k_buf[:, :new_len, :, :].transpose(1, 2)
                    out_v = self._gpu_v_buf[:, :new_len, :, :].transpose(1, 2)
                else:
                    gk, gv = self._acquire_gpu_staging(b, h, new_len, d, key_states.dtype, dev, dv=dv)
                    if self._gpu_k_buf is not None and self._prefetched_len == old_len and self._same_device(self._gpu_k_buf.device, dev):
                        gk[:, :old_len, :, :].copy_(self._gpu_k_buf[:, :old_len, :, :])
                        gv[:, :old_len, :, :].copy_(self._gpu_v_buf[:, :old_len, :, :])
                    else:
                        self._disk_layer.read_into_gpu_slices(old_len, gk, gv, host_staging=self._disk_host_staging)
                        if self._decode_kv_reads is not None:
                            self._decode_kv_reads.record(self, old_len, "demand")
                    gk[:, old_len:new_len, :, :].copy_(k_new_bshd)
                    gv[:, old_len:new_len, :, :].copy_(v_new_bshd)
                    out_k = gk[:, :new_len, :, :].transpose(1, 2)
                    out_v = gv[:, :new_len, :, :].transpose(1, 2)
                self._seq_len = new_len
                self.keys = out_k
                self.values = out_v
                return out_k, out_v

            assert self._cpu_k is not None and self._cpu_v is not None
            nb_d2h = self._cpu_k.is_pinned() and dev.type == "cuda"
            self._cpu_k[:, old_len:new_len, :, :].copy_(k_new_bshd, non_blocking=nb_d2h)
            self._cpu_v[:, old_len:new_len, :, :].copy_(v_new_bshd, non_blocking=nb_d2h)

            if old_len == 0:
                out_k = key_states
                out_v = value_states
            elif (
                self._gpu_k_buf is not None
                and self._prefetched_len == old_len
                and self._same_device(self._gpu_k_buf.device, dev)
                and self._gpu_k_buf.shape[1] >= new_len
            ):
                self._gpu_k_buf[:, old_len:new_len, :, :].copy_(k_new_bshd)
                self._gpu_v_buf[:, old_len:new_len, :, :].copy_(v_new_bshd)
                out_k = self._gpu_k_buf[:, :new_len, :, :].transpose(1, 2)
                out_v = self._gpu_v_buf[:, :new_len, :, :].transpose(1, 2)
            else:
                gk, gv = self._acquire_gpu_staging(b, h, new_len, d, key_states.dtype, dev, dv=dv)
                if self._gpu_k_buf is not None and self._prefetched_len == old_len and self._same_device(self._gpu_k_buf.device, dev):
                    gk[:, :old_len, :, :].copy_(self._gpu_k_buf[:, :old_len, :, :])
                    gv[:, :old_len, :, :].copy_(self._gpu_v_buf[:, :old_len, :, :])
                else:
                    nb_h2d = self._cpu_k.is_pinned() and dev.type == "cuda"
                    gk[:, :old_len, :, :].copy_(self._cpu_k[:, :old_len, :, :], non_blocking=nb_h2d)
                    gv[:, :old_len, :, :].copy_(self._cpu_v[:, :old_len, :, :], non_blocking=nb_h2d)
                    if self._decode_kv_reads is not None:
                        self._decode_kv_reads.record(self, old_len, "demand", nb_h2d)
                gk[:, old_len:new_len, :, :].copy_(k_new_bshd)
                gv[:, old_len:new_len, :, :].copy_(v_new_bshd)
                out_k = gk[:, :new_len, :, :].transpose(1, 2)
                out_v = gv[:, :new_len, :, :].transpose(1, 2)

            self._seq_len = new_len
            self.keys = out_k
            self.values = out_v
            return out_k, out_v

        def offload(self) -> None:
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            if self._disk_layer is not None:
                self.keys = None
                self.values = None
            elif self._cpu_k is not None:
                self.keys = self._cpu_k[:, :self._seq_len, :, :].transpose(1, 2)
                self.values = self._cpu_v[:, :self._seq_len, :, :].transpose(1, 2)

        def get_seq_length(self) -> int:
            return self._seq_len

        def crop(self, tokens_to_remove: int) -> None:
            if tokens_to_remove > 0:
                raise ValueError(
                    f"Calling `crop` with a positive value ({tokens_to_remove}) is not supported."
                )
            if tokens_to_remove == 0 or not self.is_initialized:
                return
            self._seq_len = max(0, self._seq_len - abs(tokens_to_remove))
            if self._disk_layer is not None:
                self._disk_layer.truncate(self._seq_len)
            self.offload()

        def reset(self) -> None:
            if self._disk_layer is not None:
                try:
                    self._disk_layer.close()
                except Exception:
                    pass
                self._disk_layer = None
            self._cpu_k = None
            self._cpu_v = None
            self._cap = 0
            self._seq_len = 0
            self._gpu_k_buf = None
            self._gpu_v_buf = None
            self._prefetched_len = 0
            self.keys = None
            self.values = None
            self.is_initialized = False
            self.__dict__.pop("_quintessentia_pinned_seq_len", None)

    class QuintessentiaOffloadedKVCache(DynamicCache):
        """Drop-in hybrid `DynamicCache`: resident preallocated GDDR6 layers + pinned-RAM overflow layers."""

        is_quintessentia_hybrid_kv = True

        def __init__(
            self,
            config: Any = None,
            *,
            initial_capacity: int = 4096,
            chunk_pad: int = 512,
            pin_memory: bool = True,
            device: torch.device | None = None,
            disable_prefetch: bool = False,
            offload_layer_count: int | None = None,
            disk_l3_store: TempDiskKVL3Store | None = None,
        ) -> None:
            use_cuda = bool(device is not None and device.type == "cuda" and torch.cuda.is_available())
            will_offload = bool(use_cuda and (offload_layer_count is None or offload_layer_count > 0))
            super().__init__(
                config=config,
                offloading=will_offload,
                offload_only_non_sliding=True,
            )
            self._target_device = device
            self._initial_capacity = max(256, int(initial_capacity))
            self._chunk_pad = max(1, int(chunk_pad))
            self._pin_memory = bool(pin_memory)
            self._disable_prefetch = bool(disable_prefetch)
            self.promoted_layers_count: int = 0
            self._disk_l3_store = (
                disk_l3_store
                if disk_l3_store is not None
                else (get_default_kv_disk_store() if is_kv_disk_l3_enabled() else None)
            )
            self._disk_host_staging = _SharedDiskHostStaging(pin_memory=False)
            self._staging_pool = _SharedGPUStagingPool(
                num_slots=1 if disable_prefetch else 2,
                initial_capacity=self._initial_capacity,
            )
            self._offload_kwargs = dict(
                initial_capacity=self._initial_capacity,
                chunk_pad=self._chunk_pad,
                pin_memory=self._pin_memory,
                target_device=device,
                disable_prefetch=self._disable_prefetch,
                staging_pool=self._staging_pool,
                disk_l3_store=self._disk_l3_store,
                disk_host_staging=self._disk_host_staging,
            )
            if self.layers:
                dyn_indices = [idx for idx, layer in enumerate(self.layers) if type(layer) is DynamicLayer]
                n_dyn = len(dyn_indices)
                n_off = n_dyn if offload_layer_count is None else max(0, min(n_dyn, int(offload_layer_count)))
                n_gpu = n_dyn - n_off
                offload_kwargs = dict(self._offload_kwargs)
                n_ram_off = n_off
                if n_off > 0 and config is not None:
                    pool = active_pool()
                    cfg_d = _extract_text_config_dict(config)
                    kv_per_tok, _, _ = _kv_geometry_from_config_dict(cfg_d)
                    n_full_cfg = max(1, _count_full_attention_layers(cfg_d))
                    per_layer_tok_b = (kv_per_tok // n_full_cfg) if kv_per_tok else 0
                    if pool is not None and per_layer_tok_b > 0:
                        io_reserve = min(32 * _MIB, max(0, int(pool.capacity) // 16))
                        usable_pool = max(0, int(pool.available_bytes) - io_reserve)
                        max_fit_tok = usable_pool // max(1, n_off * per_layer_tok_b)
                        max_fit_cap = max(256, (max_fit_tok // 256) * 256)
                        if max_fit_tok < 256 and self._disk_l3_store is not None and self._disk_l3_store.enabled:
                            # Pool cannot even hold minimal slices for all layers: put fit layers in RAM, rest on Disk L3.
                            per_layer_need = max(1, self._initial_capacity * per_layer_tok_b)
                            n_ram_off = max(0, min(n_off, usable_pool // per_layer_need))
                        elif max_fit_cap < offload_kwargs["initial_capacity"]:
                            offload_kwargs["initial_capacity"] = max_fit_cap
                    elif pool is None and per_layer_tok_b > 0 and self._disk_l3_store is not None and self._disk_l3_store.enabled:
                        avail_ram = _available_host_ram_bytes()
                        if avail_ram > 0:
                            safe_ram = max(0, int((avail_ram - int(1.5 * _GIB)) * 0.65))
                            per_layer_need = max(1, self._initial_capacity * per_layer_tok_b)
                            if (n_off * per_layer_need) > safe_ram:
                                n_ram_off = max(0, min(n_off, safe_ram // per_layer_need))
                # Keep the first `n_gpu` attention layers in GDDR6; next `n_ram_off` in RAM; overflow in Disk L3.
                for rank, idx in enumerate(dyn_indices):
                    if rank < n_gpu and use_cuda:
                        self.layers[idx] = PreallocatedGPUDynamicLayer(
                            initial_capacity=self._initial_capacity,
                            target_device=device,
                        )
                    else:
                        off_rank = rank - n_gpu
                        l_kw = dict(offload_kwargs)
                        if off_rank >= n_ram_off:
                            l_kw["start_on_disk"] = True
                        self.layers[idx] = PinnedOffloadedDynamicLayer(**l_kw)
                if n_off == 0:
                    self.offloading = False
                    self._staging_pool.release_all()
                elif n_off == 1:
                    # Single offloaded layer: sync 1-slot staging avoids self-prefetch overlap.
                    self._staging_pool = _SharedGPUStagingPool(num_slots=1, initial_capacity=self._initial_capacity)
                    for idx in dyn_indices[n_gpu:]:
                        self.layers[idx]._staging_pool = self._staging_pool
                        self.layers[idx]._disable_prefetch = True
            else:
                if offload_layer_count == 0 and use_cuda:
                    cap, dev = self._initial_capacity, device
                    self.layer_class_to_replicate = lambda: PreallocatedGPUDynamicLayer(
                        initial_capacity=cap, target_device=dev
                    )
                    self.offloading = False
                else:
                    kw = dict(self._offload_kwargs)
                    self.layer_class_to_replicate = lambda: PinnedOffloadedDynamicLayer(**kw)

        @property
        def gpu_kv_layer_count(self) -> int:
            return sum(1 for layer in self.layers if isinstance(layer, PreallocatedGPUDynamicLayer))

        @property
        def offloaded_kv_layer_count(self) -> int:
            return sum(1 for layer in self.layers if isinstance(layer, PinnedOffloadedDynamicLayer))

        @property
        def is_quintessentia_offloaded(self) -> bool:
            return self.offloaded_kv_layer_count > 0

        def prefetch_layer(self, layer_idx: int) -> None:
            """Explicitly prefetch one offloaded KV layer onto `prefetch_stream` (works even when n_off == 1!)."""
            if not (0 <= int(layer_idx) < len(self.layers)):
                return
            lay = self.layers[int(layer_idx)]
            if not isinstance(lay, PinnedOffloadedDynamicLayer):
                return
            if self._target_device is None or self._target_device.type != "cuda" or not torch.cuda.is_available():
                return
            st = getattr(self, "prefetch_stream", None)
            if st is None:
                st = torch.cuda.Stream(device=self._target_device)
                self.prefetch_stream = st
            # Ensure any prior SDPA / D2H on the compute stream finished before refilling the staging slot.
            st.wait_stream(torch.cuda.current_stream(self._target_device))
            try:
                stream_ctx = st if hasattr(st, "__enter__") else torch.cuda.stream(st)
            except Exception:
                stream_ctx = torch.cuda.stream(st)
            with stream_ctx:
                lay.prefetch(force=True)

        def prefetch(self, layer_idx: int, only_non_sliding: bool = True):
            """Prefetch ONLY the next pinned-RAM offloaded layer, skipping resident GDDR6 layers."""
            if not self.offloading or getattr(self, "prefetch_stream", None) is None:
                return
            off_indices = [i for i, lay in enumerate(self.layers) if isinstance(lay, PinnedOffloadedDynamicLayer)]
            if len(off_indices) <= 1:
                return
            nxt = next((i for i in off_indices if i >= layer_idx), off_indices[0])
            try:
                stream_ctx = (
                    self.prefetch_stream
                    if hasattr(self.prefetch_stream, "__enter__")
                    else torch.cuda.stream(self.prefetch_stream)
                )
            except Exception:
                stream_ctx = torch.cuda.stream(self.prefetch_stream)
            with stream_ctx:
                self.layers[nxt].prefetch()

        def set_chunk_pad(self, chunk_pad: int) -> None:
            self._chunk_pad = max(1, int(chunk_pad))
            self._offload_kwargs["chunk_pad"] = self._chunk_pad
            for layer in self.layers:
                if hasattr(layer, "set_chunk_pad"):
                    layer.set_chunk_pad(chunk_pad)

        def promote_offloaded_layers(
            self,
            avail_vram_bytes: int,
            reserve_bytes: int,
            extra_pad: int = 512,
            *,
            total_vram_bytes: int = 0,
            pcie_gb_s: float | None = None,
            network=None, memory_plan=None,
        ) -> int:
            """Promote pinned-RAM layers into freed GDDR6 (e.g., after prefill workspace is released)."""
            off_indices = [i for i, lay in enumerate(self.layers) if isinstance(lay, PinnedOffloadedDynamicLayer)]
            if not off_indices or self._target_device is None or self._target_device.type != "cuda":
                return 0
            # Release staging buffers first so we see true free GDDR6 and avoid holding stale staging memory.
            self.release_gpu_buffers()
            torch.cuda.empty_cache()

            usable = max(0, int(avail_vram_bytes) - int(reserve_bytes))
            if usable <= 0:
                return 0

            sizes = [_promotion_sizes(self.layers[i].get_seq_length(), self.layers[i].active_kv_bytes(),
                                      extra_pad, self._initial_capacity) for i in off_indices]
            if any(item is None for item in sizes):
                return 0
            slots = 1 if self._disable_prefetch else 2
            count, planned_bytes, planned_staging = _promotion_plan(sizes, usable, slots)
            to_promote = off_indices[:count]

            # Archive the historical balance without letting fitted labels
            # override the physical promotion budget computed above.
            from src.rssf_dynamic_operators import is_rssf_balance_enabled, observe_kv_placement_balance

            if is_rssf_balance_enabled():
                cur_gpu = self.gpu_kv_layer_count
                n_full = max(1, cur_gpu + len(off_indices))
                tot_b = int(total_vram_bytes) if int(total_vram_bytes) > 0 else max(int(avail_vram_bytes), 1)
                bal_dec = None
                if to_promote:
                    st_after = planned_staging
                    bal_dec = observe_kv_placement_balance(
                        n_gpu=cur_gpu + len(to_promote),
                        n_full=n_full,
                        kv_gpu_bytes=planned_bytes,
                        staging_bytes=st_after,
                        avail_vram_bytes=int(avail_vram_bytes),
                        total_vram_bytes=tot_b,
                        reserve_bytes=int(reserve_bytes),
                        workspace_bytes=16 * _MIB,
                        pcie_gb_s=pcie_gb_s,
                        is_decode=True,
                    )
                if bal_dec is None:
                    st_cur = min(slots, len(off_indices))*max(x[1] for x in sizes)
                    bal_dec = observe_kv_placement_balance(
                        n_gpu=cur_gpu,
                        n_full=n_full,
                        kv_gpu_bytes=0,
                        staging_bytes=st_cur,
                        avail_vram_bytes=int(avail_vram_bytes),
                        total_vram_bytes=tot_b,
                        reserve_bytes=int(reserve_bytes),
                        workspace_bytes=16 * _MIB,
                        pcie_gb_s=pcie_gb_s,
                        is_decode=True,
                    )
                self.last_decode_kv_balance = {
                    **bal_dec.as_dict(),
                    "phase": "decode_transition",
                    "n_gpu": int(cur_gpu + len(to_promote)),
                    "n_off": int(len(off_indices) - len(to_promote)),
                    "promoted_planned": int(len(to_promote)),
                    "actuates_placement": False,
                }
            else:
                self.last_decode_kv_balance = None

            promoted = 0
            observed = network is not None and network.mode != "off"
            extra = 0
            prior = int(avail_vram_bytes)
            for ordinal, idx in enumerate(to_promote):
                if observed and ordinal:
                    # Optional work may stop early on a measured drain. No
                    # predicted release can spend the OS or staging reserve.
                    need = sum(row[0] for row in sizes[ordinal:count]) + planned_staging
                    if network.limit("kv_promote", 1, int(need + extra <= prior - reserve_bytes)) == 0:
                        break
                try:
                    gpu_layer = self.layers[idx].promote_to_gpu(extra_pad=extra_pad)
                    if gpu_layer is not None:
                        self.layers[idx] = gpu_layer
                        promoted += 1
                        if observed:
                            current, _ = _query_physical_avail_vram(self._target_device, memory_plan)
                            if current is None:
                                network.reset("kv_extra_bytes")
                                break
                            delta = prior - current - sizes[ordinal][0]
                            prior = current
                            predicted = network.observe("kv_extra_bytes", delta)
                            extra = max(0, predicted) if delta > 0 else 0
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    break

            self.promoted_layers_count += promoted
            rem_off = [i for i, lay in enumerate(self.layers) if isinstance(lay, PinnedOffloadedDynamicLayer)]
            if not rem_off:
                self.offloading = False
                self._staging_pool.release_all()
            elif len(rem_off) == 1:
                self._staging_pool = _SharedGPUStagingPool(num_slots=1)
                self.layers[rem_off[0]]._staging_pool = self._staging_pool
                self.layers[rem_off[0]]._disable_prefetch = True
            return promoted

        @property
        def disk_kv_layer_count(self) -> int:
            return sum(
                1
                for layer in self.layers
                if isinstance(layer, PinnedOffloadedDynamicLayer) and layer.is_disk_backed
            )

        def release_gpu_buffers(self) -> None:
            if getattr(self, "prefetch_stream", None) is not None and torch.cuda.is_available():
                try:
                    self.prefetch_stream.synchronize()
                except Exception:
                    pass
            for layer in self.layers:
                if isinstance(layer, PinnedOffloadedDynamicLayer):
                    layer.offload()
            self._staging_pool.release_all()
            self._disk_host_staging.release()

        def host_kv_bytes(self) -> int:
            total = 0
            for layer in self.layers:
                if isinstance(layer, PinnedOffloadedDynamicLayer) and layer._cpu_k is not None:
                    total += int(layer._cpu_k.nbytes + layer._cpu_v.nbytes)
            return total

        def disk_kv_bytes(self) -> int:
            total = 0
            for layer in self.layers:
                if isinstance(layer, PinnedOffloadedDynamicLayer) and layer._disk_layer is not None:
                    total += int(layer._disk_layer.disk_bytes)
            return total

    return PreallocatedGPUDynamicLayer, PinnedOffloadedDynamicLayer, QuintessentiaOffloadedKVCache


_CACHED_CLASSES: tuple[type, type, type] | None = None


def _get_classes() -> tuple[type, type, type]:
    global _CACHED_CLASSES
    if _CACHED_CLASSES is None:
        _CACHED_CLASSES = _build_kv_classes()
    return _CACHED_CLASSES


def make_pooled_cpu_kv_cache(config: Any, initial_capacity: int = 256):
    """Reuse the preallocated full-attention implementation on host tensors.

    Sliding/recurrent architectures keep their native state classes. Their fixed
    metadata/state cost is outside this ordinary full-attention KV arena.
    """
    from transformers.cache_utils import DynamicCache, DynamicLayer
    cls = next(c for c in _get_classes() if c.__name__ == 'PreallocatedGPUDynamicLayer')
    cache = DynamicCache(config=config)
    for index, layer in enumerate(cache.layers):
        if type(layer) is DynamicLayer:
            cache.layers[index] = cls(initial_capacity=initial_capacity, target_device=torch.device('cpu'))
    return cache


def make_offloaded_kv_cache(
    config: Any = None,
    *,
    initial_capacity: int = 4096,
    chunk_pad: int = 512,
    pin_memory: bool = True,
    device: torch.device | None = None,
    disable_prefetch: bool = False,
    offload_layer_count: int | None = None,
    disk_l3_store: TempDiskKVL3Store | None = None,
) -> Any:
    """Create a `QuintessentiaOffloadedKVCache` drop-in hybrid replacement for `DynamicCache`."""
    _, _, CacheCls = _get_classes()
    tcfg = config.get_text_config() if (config is not None and hasattr(config, "get_text_config")) else config
    return CacheCls(
        config=tcfg,
        initial_capacity=initial_capacity,
        chunk_pad=chunk_pad,
        pin_memory=pin_memory,
        device=device,
        disable_prefetch=disable_prefetch,
        offload_layer_count=offload_layer_count,
        disk_l3_store=disk_l3_store,
    )


def set_kv_cache_chunk_pad(cache: Any, chunk_pad: int) -> None:
    if cache is not None and hasattr(cache, "set_chunk_pad"):
        cache.set_chunk_pad(chunk_pad)


def release_kv_cache_gpu_buffers(cache: Any) -> None:
    if cache is not None and hasattr(cache, "release_gpu_buffers"):
        cache.release_gpu_buffers()


def transition_kv_cache_to_decode(
    cache: Any,
    wrapper: Any,
    *,
    decode_pad: int = 1,
    extra_decode_tokens: int = 512,
) -> int:
    """Prepare KV cache for decode and promote any offloaded layers that fit after prefill workspace frees."""
    if cache is None:
        return 0
    set_kv_cache_chunk_pad(cache, max(1, int(decode_pad)))
    if not getattr(cache, "is_quintessentia_hybrid_kv", False):
        return 0
    if getattr(cache, "offloaded_kv_layer_count", 0) <= 0:
        return 0
    dev = getattr(cache, "_target_device", None)
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    # Release transient prefill activations + staging buffers so we measure true post-prefill free VRAM.
    cache.release_gpu_buffers()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    plan = getattr(wrapper, "plan", None)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            if torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) > 64 * _MIB:
                torch.cuda.empty_cache()
        except Exception:
            pass
    avail_vram, total_b = _query_physical_avail_vram(dev, plan)
    if avail_vram is None or total_b <= 0:
        return 0
    # On decode (1-4 tokens), activation workspace is tiny (~16 MiB), only keep an OS/WDDM guard.
    vram_mode = str(getattr(wrapper, "vram_mode", "normal") or "normal").lower()
    if total_b >= 6 * _GIB:
        decode_reserve = (128 * _MIB) if vram_mode == "turbo" else (224 * _MIB)
    else:
        decode_reserve = (96 * _MIB) if vram_mode == "turbo" else (144 * _MIB)
    cal = getattr(wrapper, "calibration", None)
    pcie_gb_s = (
        float(cal["pcie_h2d_gb_s"])
        if isinstance(cal, dict) and isinstance(cal.get("pcie_h2d_gb_s"), (int, float))
        else None
    )
    promoted = cache.promote_offloaded_layers(
        avail_vram,
        decode_reserve,
        extra_pad=extra_decode_tokens,
        total_vram_bytes=total_b,
        pcie_gb_s=pcie_gb_s,
        network=getattr(getattr(wrapper, "_turn_feedback", None), "network", None), memory_plan=plan,
    )
    dec_bal = getattr(cache, "last_decode_kv_balance", None)
    if dec_bal is not None:
        try:
            wrapper._last_kv_placement_balance = dict(dec_bal)
        except Exception:
            pass
    return promoted
