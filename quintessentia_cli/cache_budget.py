"""Optional MoE cache budgets from measured headroom, without machine-size ceilings.

These are resource allocation policies. They do not select model probabilities,
reduce precision, or exclude a checkpoint that needs disk streaming.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess

MiB = 1024**2


@dataclass(frozen=True)
class HostCacheMemory:
    total_bytes: int
    available_bytes: int
    commit_available_bytes: int | None
    source: str

    def as_dict(self) -> dict:
        return asdict(self)

    def optional_cache_bytes(self) -> int:
        """Leave the existing 65% non-cache share free; no fixed minimum allocation."""
        available = max(0, self.available_bytes)
        if self.commit_available_bytes is not None:
            available = min(available, max(0, self.commit_available_bytes))
        return available * 35 // 100


def _windows_host_headroom_from_wsl() -> tuple[int, int] | None:
    """Startup/allocation-time bridge only. Never called from a token/layer loop."""
    program = shutil.which('powershell.exe')
    if program is None:
        return None
    command = (
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
        "$cacheMem=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory;"
        "@{available=[long]$cacheMem.AvailableBytes;"
        "commit=[long]$cacheMem.CommitLimit-[long]$cacheMem.CommittedBytes} | ConvertTo-Json -Compress"
    )
    try:
        r = subprocess.run([program, '-NoProfile', '-NonInteractive', '-Command', command],
                           capture_output=True, text=True, encoding='utf-8', timeout=3)
        if r.returncode != 0:
            return None
        data = json.loads(r.stdout.strip().lstrip('\ufeff'))
        return max(0, int(data['available'])), max(0, int(data['commit']))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return None


def read_host_cache_memory() -> HostCacheMemory:
    """Measure the physical host and, under WSL, the Windows commit boundary too.

    Unknown measurements disable optional cache allocation. Streaming remains
    available. A configured cache budget is never evidence that RAM is free.
    """
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    'total_phys', 'avail_phys', 'total_page', 'avail_page',
                    'total_virtual', 'avail_virtual', 'avail_extended')]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return HostCacheMemory(int(status.total_phys), int(status.avail_phys),
                                       int(status.avail_page), 'windows_physical_and_commit')
        except (OSError, AttributeError):
            pass
        return HostCacheMemory(0, 0, 0, 'unknown')
    try:
        values = {}
        for line in Path('/proc/meminfo').read_text(encoding='ascii').splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable'):
                values[key] = int(value.split()[0]) * 1024
        total, available = values['MemTotal'], values['MemAvailable']
        kernel = Path('/proc/sys/kernel/osrelease').read_text(encoding='ascii').lower()
        if 'microsoft' in kernel or os.environ.get('WSL_INTEROP'):
            host = _windows_host_headroom_from_wsl()
            if host is None:
                return HostCacheMemory(total, 0, 0, 'wsl_host_commit_unknown')
            host_available, host_commit = host
            return HostCacheMemory(total, min(available, host_available), host_commit,
                                   'wsl_guest_and_windows_physical_and_commit')
        return HostCacheMemory(total, available, None, 'linux_physical')
    except (OSError, ValueError, KeyError):
        return HostCacheMemory(0, 0, 0, 'unknown')


def safe_host_arena_bytes(requested_bytes: int, memory: HostCacheMemory,
                          *, auxiliary_bytes: int = 0) -> int:
    """Fit an optional arena plus its DMA workspace without consuming OS reserve."""
    available = max(0, memory.available_bytes)
    if memory.commit_available_bytes is not None:
        available = min(available, max(0, memory.commit_available_bytes))
    reserve = max(512 * MiB, max(0, memory.total_bytes) // 10)
    allowance = min(max(0, int(requested_bytes)), max(0, available - reserve))
    return max(0, allowance - max(0, int(auxiliary_bytes)))


@dataclass(frozen=True)
class MoECacheBudget:
    gpu_expert_bytes: int
    host_expert_bytes: int
    host_layer_bytes: int
    resident_layers: int
    resident_trunk_bytes: int
    streaming_layer_bytes: int
    extra_workspace_bytes: int

    def as_dict(self) -> dict:
        return asdict(self)


def plan_moe_cache_budget(*, weight_budget_bytes: int, lm_head_bytes: int,
                          layer_bytes: list[int], host_budget_bytes: int,
                          extra_workspace_bytes: int) -> MoECacheBudget:
    """Divide the already reserved weight budget; never impose a GiB cache cap.

    On a fitting trunk, all remaining weight headroom is available to experts.
    On a streaming trunk, retain the existing 45% initial expert share, then fit
    a prefix and one live streaming layer. M1 may adapt the optional cache later.
    """
    layers = [max(0, int(value)) for value in layer_bytes]
    workspace = max(0, int(extra_workspace_bytes))
    spendable = max(0, int(weight_budget_bytes) - max(0, int(lm_head_bytes)) - workspace)
    ram = max(0, int(host_budget_bytes))
    if not layers:
        return MoECacheBudget(0, ram, 0, 0, 0, 0, workspace)
    total = sum(layers)
    if layers and total <= spendable:
        return MoECacheBudget(spendable-total, ram, 0, len(layers), total, 0, workspace)
    streaming = min(spendable, max(layers, default=0))
    usable = max(0, spendable-streaming)
    experts = usable * 45 // 100
    resident_room = usable-experts
    used = 0
    resident = 0
    for size in layers:
        if used+size > resident_room:
            break
        used += size
        resident += 1
    # Unused bytes after a whole-layer prefix can serve expert slots too.
    experts += max(0, resident_room-used)
    layer_host = min(ram//3, sum(layers[resident:]))
    return MoECacheBudget(experts, ram-layer_host, layer_host, resident, used, streaming, workspace)
