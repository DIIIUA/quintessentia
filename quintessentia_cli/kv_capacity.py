"""Allocation-free context probe. All budgets are bytes remaining after reserves."""
from __future__ import annotations


def minimum_workspace(full_bytes: int, chunk: int) -> int:
    """Workspace for the smallest prefill chunk the runtime can select."""
    return min(full_bytes, max(128 << 20, full_bytes * 128 // max(128, chunk)))


def _aligned(n: int, step: int) -> int:
    return ((n + step - 1) // step) * step


def kv_layer_sizes(tokens: int, layer_bytes: int) -> tuple[int, int]:
    """Resident and staged K+V bytes with allocation rounding and driver margin."""
    resident = max(_aligned(tokens, 1024 if tokens >= 1024 else 256) * layer_bytes,
                   (tokens * layer_bytes * 106 + 99) // 100)
    slot = max(_aligned(tokens, 2048 if tokens >= 2048 else 256) * layer_bytes,
               (resident * 106 + 99) // 100)
    return resident, slot


def simulate_context_fill(
    *, native: int | None, layers: int, layer_bytes: int, vram: int, ram: int,
    disk: int, disk_layer_bytes: int, staging_ram: int, fixed_pool: bool,
    forced_offload: bool = False,
) -> dict[str, int | str]:
    """Find the largest feasible full window, including space for the reply.

    A layer has exactly one backing store. Offloaded layers share GPU staging;
    disk layers also share one host read buffer outside the fixed pool. Count
    the entire prefix, never just the last chunk. No allocation or I/O here.
    """
    def fit(n: int, *, single: bool = False) -> dict[str, int] | None:
        gpu_bytes, stage_bytes = kv_layer_sizes(n, layer_bytes)
        if not forced_offload and layers * gpu_bytes <= vram:
            resident, slots = layers, 0
        else:
            # Match plan_kv_cache: double buffering when possible, otherwise one slot.
            slots = 2 if not single and layers > 1 and (forced_offload or 2 * stage_bytes * 100 <= vram * 92) else 1
            if slots * stage_bytes > vram:
                return None
            resident = 0 if forced_offload else min(layers - 1, (vram - slots * stage_bytes) // gpu_bytes)
        offloaded = layers - resident
        host_bytes = _aligned(n, 256 if fixed_pool else 1024) * layer_bytes
        in_ram = min(offloaded, ram // host_bytes)
        read_buffer = 0
        if in_ram < offloaded:
            read_buffer = _aligned(n, 2048) * disk_layer_bytes
            if not fixed_pool:
                in_ram = min(in_ram, max(0, ram - read_buffer) // host_bytes)
        on_disk = offloaded - in_ram
        disk_used = on_disk * n * disk_layer_bytes
        if disk_used > disk or read_buffer > staging_ram:
            # More free VRAM must not shrink the window just because the
            # second prefetch slot now fits. Try keeping one more layer on GPU.
            if slots == 2 and not forced_offload:
                return fit(n, single=True)
            return None
        return dict(gpu_layers=resident, ram_layers=in_ram, disk_layers=on_disk,
                    staging_slots=slots, vram_bytes=resident * gpu_bytes + slots * stage_bytes,
                    ram_bytes=in_ram * host_bytes, host_staging_bytes=read_buffer,
                    disk_bytes=disk_used)

    # The entire model cannot exceed the single-layer staging bound.
    high = min(native or vram, vram // layer_bytes)
    low = probes = 0
    best = {}
    while low < high:
        mid = (low + high + 1) // 2
        probes += 1
        plan = fit(mid)
        if plan is None:
            high = mid - 1
        else:
            low, best = mid, plan
    return {"method": "virtual_fill", "tokens": low, "probes": probes, **best}
