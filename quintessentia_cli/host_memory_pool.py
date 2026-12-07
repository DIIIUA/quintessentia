"""One reusable, physically locked host arena. No device-memory allocator changes.

Only explicitly routed host tensors use this arena. Python/library metadata and
temporary operator allocations remain separately budgeted OS allocations. Import
is stdlib-only so help/model listing never initializes CUDA or reserves memory.
"""
from __future__ import annotations

import ctypes as C
from contextlib import contextmanager
import functools
import inspect
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

MiB, GiB = 1024**2, 1024**3
_ACTIVE = None
_ACTIVE_LOCK = threading.RLock()
_RETAINED = set()
_ADVISORY_PREFLIGHT = threading.local()
_WIN_QUOTA_LOCK = threading.RLock()
_WIN_QUOTA_USERS = 0
_WIN_LOCKED_BYTES = 0
_WIN_ORIGINAL_QUOTA = None


class PoolExhausted(MemoryError):
    """A fixed arena is exhausted; do not silently allocate another OS buffer."""


def cleanup_resources(actions, *, primary=None):
    """Attempt every teardown; retain the first failure and annotate later ones.

    A failed CUDA fence must never turn an original OOM into an unrelated
    empty_cache error, or allow auto admission to overlap unknown backing.
    """
    failure = primary
    for stage, action in actions:
        try:
            action()
        except Exception as exc:
            if failure is None:
                failure = exc
            elif hasattr(failure, 'add_note'):
                failure.add_note(f'Cleanup {stage} also failed: {type(exc).__name__}: {exc}')
            failure._resource_cleanup_failed = True
    if primary is None and failure is not None:
        raise failure


def parse_pool_size(value):
    """Return ('auto'|'off'|'bytes'|'percent', amount); bare sizes mean GiB."""
    text = str(value).strip().lower()
    if text in ('auto', 'off'):
        return text, 0
    match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(gib|gb|mib|mb|%)?', text)
    if not match:
        raise ValueError('RAM pool: use auto, off, 10GiB, 512MiB, or 75%')
    amount, unit = float(match[1]), match[2] or 'gib'
    if not math.isfinite(amount) or amount <= 0 or (unit == '%' and amount > 100):
        raise ValueError('RAM pool size must be positive; percent must be <= 100')
    if unit == '%':
        return 'percent', amount
    size = int(amount * (MiB if unit in ('mb', 'mib') else GiB))
    if size < 4096:
        raise ValueError('RAM pool must be at least one page (4096 bytes)')
    return 'bytes', size


def pool_size_arg(value):
    parse_pool_size(value)
    return str(value)


def is_wsl():
    try:
        return os.name != 'nt' and ('microsoft' in Path('/proc/sys/kernel/osrelease').read_text().lower()
                                     or bool(os.environ.get('WSL_INTEROP')))
    except OSError:
        return False


def _windows_memory():
    class Status(C.Structure):
        _fields_ = [('length', C.c_uint32), ('load', C.c_uint32)] + [
            (name, C.c_uint64) for name in ('total', 'available', 'commit_total', 'commit_available',
                                          'virtual_total', 'virtual_available', 'extended')]
    item = Status(); item.length = C.sizeof(item)
    if not C.WinDLL('kernel32', use_last_error=True).GlobalMemoryStatusEx(C.byref(item)):
        raise C.WinError(C.get_last_error())
    return dict(total=item.total, available=item.available, commit_available=item.commit_available)


_WINDOWS_MEMORY_COMMAND = r'''
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public class QuintPoolMemoryProbe {
 [StructLayout(LayoutKind.Sequential)] struct Memory {
  public uint length, load;
  public ulong total, available, commitLimit, commitAvailable, virtualTotal, virtualAvailable, extended;
 }
 [DllImport("kernel32.dll", SetLastError=true)] static extern bool GlobalMemoryStatusEx(ref Memory m);
 public static string Read() {
  var m=new Memory(); m.length=(uint)Marshal.SizeOf(typeof(Memory));
  if (!GlobalMemoryStatusEx(ref m)) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
  return "{\"total\":"+m.total+",\"available\":"+m.available+",\"commit_available\":"+m.commitAvailable+"}";
 }
}
'@
[QuintPoolMemoryProbe]::Read()
'''


def measure_linux_pool_memory():
    """Memory belonging to the Linux allocator, independent of Windows load."""
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, rest = line.split(':', 1)
        if key in ('MemTotal', 'MemAvailable'):
            values[key] = int(rest.split()[0]) * 1024
    return dict(total=values['MemTotal'], available=values['MemAvailable'],
                  guest_total=values['MemTotal'], guest_available=values['MemAvailable'],
                  commit_available=None, source='linux_physical')


def measure_pool_memory():
    """Initial capacity/diagnostics; Windows load is not a WSL pool-size input."""
    if os.name == 'nt':
        host = _windows_memory()
        return {**host, 'guest_available': host['available'], 'guest_total': host['total'],
                'source': 'windows_physical_and_commit'}
    result = measure_linux_pool_memory()
    if is_wsl():
        program = shutil.which('powershell.exe')
        if program is None:
            raise RuntimeError('Cannot measure Windows memory from WSL; RAM reservation was not attempted')
        # WMI/CIM can stall during Windows startup or paging. Query the same
        # native API as the Windows allocator, without depending on that service.
        r = subprocess.run([program, '-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden',
                            '-Command', _WINDOWS_MEMORY_COMMAND],
                           capture_output=True, text=True, encoding='utf-8', timeout=15, check=True)
        host = json.loads(r.stdout.strip().lstrip('\ufeff'))
        result.update({key: int(host[key]) for key in ('total', 'available', 'commit_available')})
        result['source'] = 'wsl_guest_and_windows_physical_and_commit'
    return result


def plan_pool(value, memory):
    """Plan host RAM pool from the actual OS/VM memory authority.

    On native Windows, the process runs directly on the host so auto targets up
    to 75% of host RAM (bounded live by Windows commit). Under WSL, Linux
    already has its own VM-allocated memory (`guest_total`), so auto and %
    targets derive from the Linux guest allocation instead of imposing a
    Windows-sized ceiling that can exceed what WSL was given.
    """
    mode, amount = parse_pool_size(value)
    vm_limited = (str(memory.get('source', '')).startswith('wsl_')
                  or int(memory['guest_total']) < int(memory['total']))
    authority_total = int(memory['guest_total']) if vm_limited else int(memory['total'])
    if mode == 'auto':
        target = authority_total if vm_limited else int(memory['total'] * 0.75)
    elif mode == 'percent':
        target = int(authority_total * amount / 100)
    else:
        target = int(amount)
    target = (target + 4095) // 4096 * 4096
    guest_floor = 512 * MiB if vm_limited else 0
    capacity = int(memory['total'])
    if vm_limited:
        # Auto may take an admitted prefix inside the Linux VM allocation.
        # A fixed operator request is exact: never rename a smaller allowance.
        guest_budget = memory['guest_available'] if mode == 'auto' else memory['guest_total']
        capacity = min(capacity, max(0, int(guest_budget) - guest_floor))
    if mode not in ('auto', 'off') and target > capacity:
        raise MemoryError(
            f'Fixed RAM pool requires {target / GiB:.3f} GiB, but the current '
            f'host/WSL capacity permits at most {capacity / GiB:.3f} GiB before runtime overhead. '
            'Increase WSL memory above the pool plus Linux/runtime usage, or choose a smaller fixed pool; '
            'the request was not reduced.')
    requested = (min(target, capacity) if mode == 'auto' else target) // 4096 * 4096
    if mode == 'off':
        requested = target = 0
    return dict(mode=mode, operator_ceiling_bytes=target, requested_bytes=requested,
                vm_limited=vm_limited, capacity_ceiling_bytes=capacity,
                budget_authority='linux_guest' if vm_limited else 'process_os',
                windows_load_controls_pool_size=not vm_limited,
                host_overhead_reserve_bytes=0, guest_overhead_reserve_bytes=guest_floor,
                exact_size_required=mode not in ('auto', 'off'),
                admission_policy='Exact fixed grant or error; auto takes max safe grant within VM/commit bounds. Windows free physical RAM is diagnostic',
                memory_probe=memory)


class _AddressRange:
    """Virtual address reservation; physical backing is obtained by the locker."""
    def __init__(self, size):
        self.size = size
        self.mapping = None
        if os.name == 'nt':
            self.k = C.WinDLL('kernel32', use_last_error=True)
            self.k.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint32]
            self.k.VirtualAlloc.restype = C.c_void_p
            self.k.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32]
            self.k.VirtualFree.restype = C.c_int
            self.address = self.k.VirtualAlloc(None, size, 0x2000, 4)
            if not self.address:
                raise C.WinError(C.get_last_error())
        else:
            self.mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                                     prot=mmap.PROT_READ | mmap.PROT_WRITE)
            self.address = C.addressof(C.c_ubyte.from_buffer(self.mapping))

    def commit(self, offset, size):
        if os.name == 'nt' and not self.k.VirtualAlloc(self.address + offset, size, 0x1000, 4):
            raise C.WinError(C.get_last_error())

    def discard(self, offset, size):
        if os.name == 'nt':
            if not self.k.VirtualFree(self.address + offset, size, 0x4000):
                raise C.WinError(C.get_last_error())
        elif hasattr(self.mapping, 'madvise'):
            self.mapping.madvise(mmap.MADV_DONTNEED, offset, size)

    def close(self):
        if not self.address:
            return
        if os.name == 'nt':
            if not self.k.VirtualFree(self.address, 0, 0x8000):
                raise C.WinError(C.get_last_error())
        else:
            self.mapping.close()
        self.address = 0


class _WindowsLock:
    name, cuda_registered = 'windows_virtual_lock', False

    def __init__(self):
        global _WIN_QUOTA_USERS, _WIN_ORIGINAL_QUOTA
        self.k = C.WinDLL('kernel32', use_last_error=True)
        self.k.GetCurrentProcess.restype = C.c_void_p
        self.handle = self.k.GetCurrentProcess()
        self.k.GetProcessWorkingSetSizeEx.argtypes = [C.c_void_p, C.POINTER(C.c_size_t),
                                                     C.POINTER(C.c_size_t), C.POINTER(C.c_uint32)]
        self.k.SetProcessWorkingSetSizeEx.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t, C.c_uint32]
        self.k.VirtualLock.argtypes = [C.c_void_p, C.c_size_t]
        self.k.VirtualUnlock.argtypes = [C.c_void_p, C.c_size_t]
        lo, hi, flags = C.c_size_t(), C.c_size_t(), C.c_uint32()
        if not self.k.GetProcessWorkingSetSizeEx(self.handle, C.byref(lo), C.byref(hi), C.byref(flags)):
            raise C.WinError(C.get_last_error())
        self.original = lo.value, hi.value, flags.value
        self.locked = 0
        self._closed = False
        with _WIN_QUOTA_LOCK:
            if not _WIN_QUOTA_USERS:
                _WIN_ORIGINAL_QUOTA = self.original
            _WIN_QUOTA_USERS += 1

    def lock(self, address, size):
        global _WIN_LOCKED_BYTES
        with _WIN_QUOTA_LOCK:
            minimum = max(self.original[0], _WIN_LOCKED_BYTES + size + MiB)
            maximum = max(self.original[1], minimum + MiB)
            if not self.k.SetProcessWorkingSetSizeEx(self.handle, minimum, maximum, self.original[2]):
                raise C.WinError(C.get_last_error())
            if not self.k.VirtualLock(address, size):
                raise C.WinError(C.get_last_error())
            self.locked += size
            _WIN_LOCKED_BYTES += size

    def unlock(self, address, size):
        global _WIN_LOCKED_BYTES
        with _WIN_QUOTA_LOCK:
            if not self.k.VirtualUnlock(address, size):
                raise C.WinError(C.get_last_error())
            self.locked -= size
            _WIN_LOCKED_BYTES -= size

    def synchronize(self):
        pass

    def close(self):
        global _WIN_QUOTA_USERS, _WIN_ORIGINAL_QUOTA
        with _WIN_QUOTA_LOCK:
            if self._closed:
                return
            if _WIN_QUOTA_USERS == 1:
                if not self.k.SetProcessWorkingSetSizeEx(self.handle, *_WIN_ORIGINAL_QUOTA):
                    raise C.WinError(C.get_last_error())
                _WIN_ORIGINAL_QUOTA = None
            _WIN_QUOTA_USERS -= 1
            self._closed = True


class _LinuxLock:
    name, cuda_registered = 'linux_mlock', False

    def __init__(self):
        if is_wsl():
            raise RuntimeError('Guest mlock alone is not a Windows physical-lock guarantee; CUDA host registration is required in WSL')
        self.lib = C.CDLL(None, use_errno=True)
        for name in ('mlock', 'munlock'):
            getattr(self.lib, name).argtypes = [C.c_void_p, C.c_size_t]
    def lock(self, address, size):
        if self.lib.mlock(address, size):
            raise OSError(C.get_errno(), os.strerror(C.get_errno()))
    def unlock(self, address, size):
        if self.lib.munlock(address, size):
            raise OSError(C.get_errno(), os.strerror(C.get_errno()))
    def synchronize(self):
        pass
    def close(self):
        pass


class _CudaLock:
    """Driver page-locking of HOST RAM, portable across native Windows and WSL.

    Does not allocate device memory. A primary context may be initialized; its
    ordinary driver overhead remains visible to the existing VRAM planner.
    """
    name, cuda_registered = 'cuda_host_register', True
    contiguous_registration = True

    def __init__(self, device=0):
        self.lib = C.WinDLL('nvcuda.dll') if os.name == 'nt' else C.CDLL('libcuda.so.1')
        self.device = int(device)
        self._registered = None
        self.context = C.c_void_p()
        self._get = self._fn('cuCtxGetCurrent', [C.POINTER(C.c_void_p)])
        self._set = self._fn('cuCtxSetCurrent', [C.c_void_p])
        self._register = self._fn('cuMemHostRegister_v2', [C.c_void_p, C.c_size_t, C.c_uint])
        self._unregister = self._fn('cuMemHostUnregister', [C.c_void_p])
        self._sync = self._fn('cuCtxSynchronize', [])
        self._release = self._fn('cuDevicePrimaryCtxRelease_v2', [C.c_int])
        self._fn('cuInit', [C.c_uint])(0)
        self._fn('cuDevicePrimaryCtxRetain', [C.POINTER(C.c_void_p), C.c_int])(
            C.byref(self.context), self.device)

    def _fn(self, name, args):
        fn = getattr(self.lib, name, None)
        if fn is None:
            fn = getattr(self.lib, name.removesuffix('_v2'))
        fn.argtypes, fn.restype = args, C.c_int
        def checked(*values):
            status = fn(*values)
            if status:
                raise RuntimeError(f'{name} failed with CUDA driver status {status}')
        return checked

    def _call(self, fn, *args):
        previous = C.c_void_p()
        self._get(C.byref(previous))
        if previous.value != self.context.value:
            self._set(self.context)
        try:
            fn(*args)
        finally:
            if previous.value != self.context.value:
                self._set(previous)

    def lock(self, address, size):
        # A single asynchronous CUDA copy cannot span separately registered
        # ranges on WDDM. Grow ONE prefix while the arena is still unpublished.
        previous = self._registered
        base, total = address, size
        if previous is not None:
            base, old_size = previous
            if address != base+old_size:
                raise ValueError('CUDA RAM registration must grow a contiguous prefix')
            total += old_size
            self._call(self._unregister, base)
            self._registered = None
        try:
            self._call(self._register, base, total, 1)  # CU_MEMHOSTREGISTER_PORTABLE
            self._registered = base, total
        except BaseException:
            if previous is not None:
                try:
                    self._call(self._register, previous[0], previous[1], 1)
                    self._registered = previous
                except Exception as restore_error:
                    raise ValueError('CUDA host-lock restoration failed; the unpublished pool must close') from restore_error
            raise
    def unlock(self, address, size):
        if self._registered is not None:
            if self._registered != (address,size):
                raise ValueError('CUDA host-lock teardown range differs from its registration')
            self._call(self._unregister, address)
            self._registered = None
    def synchronize(self):
        self._call(self._sync)
    def close(self):
        self._release(self.device)


class _Lease:
    def __init__(self, pool, token):
        self.pool, self.token = pool, token
    def __del__(self):
        pool = getattr(self, 'pool', None)
        if pool is not None:
            pool._retire(self.token)


class HostMemoryPool:
    """Contiguous reusable arena, backed only by successfully page-locked pages.

    CUDA leases become reusable after a context-wide fence at allocation pressure
    or explicit reclamation. This covers arbitrary transfer streams without a
    per-token synchronization and without early reuse of DMA source memory.
    """
    def __init__(self, requested_bytes, *, automatic=False, cuda=False,
                 block_bytes=64 * MiB, locker=None, region_factory=_AddressRange, admit_bytes=None):
        requested_bytes = (int(requested_bytes) + 4095) // 4096 * 4096
        if requested_bytes <= 0:
            raise ValueError('Pool capacity must be positive')
        self.requested_bytes = requested_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._freed = False
        self._live, self._pending = {}, []
        self._counter = self._peak = self._allocations = self._reuses = self._used = 0
        self._tags = {}
        self._ranges = []
        self.last_admission_error = None
        self.capacity = 0
        self.region = None
        self.locker = locker or (_CudaLock() if cuda else _WindowsLock() if os.name == 'nt' else _LinuxLock())
        try:
            self.region = region_factory(requested_bytes)
            chunk = max(4096, int(block_bytes) // 4096 * 4096)
            while self.capacity < requested_bytes:
                size = min(chunk, requested_bytes - self.capacity)
                try:
                    if admit_bytes is not None and not admit_bytes(self.capacity, size):
                        raise MemoryError('VM working capacity or critical commit reached; retaining already locked pages')
                    self.region.commit(self.capacity, size)
                    self.locker.lock(self.region.address + self.capacity, size)
                except (OSError, RuntimeError, MemoryError) as exc:
                    self.region.discard(self.capacity, size)
                    self.last_admission_error = str(exc)
                    if not automatic:
                        raise MemoryError(f'Cannot physically lock the requested RAM pool: {exc}') from exc
                    if size > 4096:
                        chunk = max(4096, (size // 2) // 4096 * 4096)
                        continue
                    break
                if getattr(self.locker, 'contiguous_registration', False):
                    self._ranges = [(0, self.capacity+size)]
                    chunk = min(requested_bytes, chunk*2)
                else:
                    self._ranges.append((self.capacity, size))
                self.capacity += size
            if not self.capacity:
                raise MemoryError('The OS/driver granted no physically locked RAM')
            self._free = [(0, self.capacity)]
        except BaseException as exc:
            cleanup_resources([('unpublished RAM backing', self._close_backing)], primary=exc)
            raise

    def _close_backing(self):
        if self._freed:
            return
        try:
            self.locker.synchronize()
            while self._ranges:
                offset, size = self._ranges[-1]
                self.locker.unlock(self.region.address + offset, size)
                self._ranges.pop()
            if self.region is not None:
                self.region.close()
            self.locker.close()
            self._freed = True
            _RETAINED.discard(self)
        except BaseException:
            # Never unmap live/pinned memory after an unsafe CUDA teardown.
            _RETAINED.add(self)
            raise

    @property
    def available_bytes(self):
        with self._lock:
            return sum(size for _, size in self._free)

    def _merge(self, offset, size):
        self._free = self._coalesce(self._free + [(offset, size)])

    @staticmethod
    def _coalesce(ranges):
        merged = []
        for start, length in sorted(ranges):
            if merged and merged[-1][0] + merged[-1][1] == start:
                merged[-1] = (merged[-1][0], merged[-1][1] + length)
            else:
                merged.append((start, length))
        return merged

    def reclaim(self):
        with self._lock:
            if self._pending:
                self.locker.synchronize()  # all streams; pressure/end-of-request only
                self._free = self._coalesce(self._free+[(offset,size) for offset,size,_ in self._pending])
                self._pending.clear()
            if self._closed and not self._live:
                self._close_backing()

    def _retire(self, token):
        with self._lock:
            entry = self._live.pop(token, None)
            if entry is None:
                return
            offset, size, tag = entry
            self._used -= size
            self._tags[tag] -= size
            if self.locker.cuda_registered:
                self._pending.append(entry)
            else:
                self._merge(offset, size)
            if self._closed:
                try:
                    self.reclaim()
                except Exception:
                    _RETAINED.add(self)

    def buffer(self, size, *, tag='host', alignment=64):
        """Buffer owner is retained by torch.frombuffer, including all aliases."""
        size = int(size)
        if size <= 0:
            raise ValueError('Pool buffer size must be positive')
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError('Alignment must be a power of two')
        aligned = (size + alignment - 1) // alignment * alignment
        with self._lock:
            if self._closed:
                raise RuntimeError('RAM pool is closed')
            for attempt in range(2):
                workspace = tag in ('weight_reader', 'io_staging', 'direct_io', 'ring_staging')
                candidates = []
                for index, (offset, length) in enumerate(self._free):
                    start = ((offset+length-aligned)//alignment*alignment if workspace else
                             (offset+alignment-1)//alignment*alignment)
                    if start < offset or start+aligned > offset+length:
                        continue
                    # Transient IO grows down from the high end. Persistent
                    # caches use best-fit holes at the low end, preserving a
                    # contiguous workspace despite deferred DMA recycling.
                    priority = (-(offset+length), length) if workspace else (length, offset)
                    candidates.append((priority, index, start))
                if candidates:
                    _, index, start = min(candidates)
                    offset, length = self._free[index]
                    if start + aligned > offset + length:
                        continue
                    self._free.pop(index)
                    if start > offset:
                        self._free.append((offset, start-offset))
                    if start+aligned < offset+length:
                        self._free.append((start+aligned, offset+length-start-aligned))
                    self._counter += 1
                    token = self._counter
                    self._live[token] = (start, aligned, tag)
                    self._tags[tag] = self._tags.get(tag, 0) + aligned
                    self._used += aligned
                    self._peak = max(self._peak, self._used)
                    self._allocations += 1
                    seen = getattr(self, '_seen_ranges', [])
                    end = start + aligned
                    self._reuses += int(any(start < hi and end > lo for lo, hi in seen))
                    merged = []
                    for lo, hi in sorted([*seen, (start, end)]):
                        if merged and lo <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                        else:
                            merged.append((lo, hi))
                    self._seen_ranges = merged
                    owner = (C.c_ubyte * size).from_address(self.region.address + start)
                    owner._pool_lease = _Lease(self, token)
                    return owner
                if not attempt:
                    self.reclaim()
            raise PoolExhausted(f'Fixed RAM pool exhausted: requested {size / MiB:.2f} MiB, '
                                f'free {self.available_bytes / MiB:.2f} MiB. '
                                f'Largest reusable span {max((n for _, n in self._free), default=0) / MiB:.2f} MiB. '
                                'Reduce context/cache sizes or choose a larger pool; no OS fallback was allocated.')

    def stats(self):
        with self._lock:
            return dict(largest_reusable_span_bytes=max((n for _, n in self._free), default=0),
                        reusable_span_count=len(self._free),
                        backend=self.locker.name, requested_bytes=self.requested_bytes,
                        allocated_bytes=self.capacity, physically_locked_bytes=0 if self._freed else self.capacity,
                        used_bytes=self._used,
                        pending_dma_bytes=sum(v[1] for v in self._pending), free_bytes=self.available_bytes,
                        peak_used_bytes=self._peak, allocations=self._allocations, reuse_count=self._reuses,
                        allocations_by_tag_bytes=dict(self._tags), closed=self._closed,
                        backing_released=self._freed, last_admission_error=self.last_admission_error,
                        coverage='explicit bulk host buffers; Python/library overhead outside the arena')

    def close(self):
        with self._lock:
            self._closed = True
            try:
                self.reclaim()
            except BaseException:
                _RETAINED.add(self)
                raise
            if self._live:
                _RETAINED.add(self)  # borrowed aliases still own backing pages


def active_pool():
    return _ACTIVE


def pooled_bytes(size, *, tag='weight_reader'):
    pool = active_pool()
    size = int(size)
    return pool.buffer(size, tag=tag) if pool is not None and size else bytearray(size)


@contextmanager
def using_pool(pool):
    """Scope for low-level engine components; the caller owns pool.close()."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is not None:
            raise RuntimeError('Another RAM pool is already active')
        _ACTIVE = pool
    try:
        yield pool
    finally:
        with _ACTIVE_LOCK:
            if _ACTIVE is pool:
                _ACTIVE = None
        cleanup_resources([('RAM arena fence', pool.reclaim)], primary=sys.exc_info()[1])


def pooled_empty(*size, **kwargs):
    """torch.empty-compatible dispatch for routed sites; GPU behavior unchanged."""
    import torch
    tag = kwargs.pop('pool_tag', 'host_tensor')
    pool = active_pool()
    device = kwargs.get('device', None)
    if pool is None or (device is not None and torch.device(device).type != 'cpu'):
        return torch.empty(*size, **kwargs)
    shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
    if any(int(n) < 0 for n in shape):
        raise ValueError('Negative tensor dimension')
    count = math.prod(shape)
    if not count:
        return torch.empty(*size, **kwargs)
    dtype = kwargs.get('dtype') or torch.get_default_dtype()
    if kwargs.get('layout', torch.strided) != torch.strided or kwargs.get('out') is not None:
        raise ValueError('RAM pool supports ordinary contiguous host tensors')
    width = torch.empty((), dtype=dtype).element_size()
    owner = pool.buffer(count * width, tag=tag)
    result = torch.frombuffer(owner, dtype=dtype, count=count).reshape(shape)
    if kwargs.get('requires_grad'):
        result.requires_grad_(True)
    return result


def pooled_pin(tensor, *, tag='host_cache'):
    """Copy into the shared arena instead of creating a private pinned cache."""
    pool = active_pool()
    if pool is None:
        return tensor.pin_memory()
    result = pooled_empty(tuple(tensor.shape), dtype=tensor.dtype, device='cpu', pool_tag=tag)
    result.copy_(tensor, non_blocking=False)
    return result


def pooled_cpu(tensor, *, tag='host_cache', reuse=False):
    pool = active_pool()
    if pool is None:
        return tensor.detach().cpu()
    if (reuse and tensor.device.type == 'cpu' and tensor.is_contiguous()
            and pool.region.address <= tensor.data_ptr()
            and tensor.data_ptr()+tensor.numel()*tensor.element_size() <= pool.region.address+pool.capacity):
        return tensor.detach()
    result = pooled_empty(tuple(tensor.shape), dtype=tensor.dtype, device='cpu', pool_tag=tag)
    result.copy_(tensor.detach(), non_blocking=False)
    return result


def pooled_tree(value):
    """Own the CPU cache copy, including packed-expert tuples and dictionaries."""
    if active_pool() is None:
        return value
    if isinstance(value, dict):
        return {k: pooled_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(pooled_tree(v) for v in value)
    if isinstance(value, list):
        return [pooled_tree(v) for v in value]
    import torch
    return pooled_cpu(value) if isinstance(value, torch.Tensor) else value


def optional_cache_bytes(fallback):
    pool = active_pool()
    return pool.available_bytes * 35 // 100 if pool is not None else fallback()


def arena_allowance(requested, auxiliary, fallback):
    pool = active_pool()
    if pool is None:
        return fallback()
    # Existing locked capacity is already paid for. Never subtract Windows free
    # RAM a second time or pretend it is new headroom for device allocations.
    return max(0, min(int(requested), pool.available_bytes * 9 // 10) - int(auxiliary))


def _process_working_set_bytes():
    """Runtime footprint, used as host workspace headroom during startup."""
    try:
        if os.name == 'nt':
            class Counters(C.Structure):
                _fields_ = [('cb', C.c_ulong), ('faults', C.c_ulong)] + [
                    (name, C.c_size_t) for name in ('peak_working_set', 'working_set',
                        'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
            value = Counters(); value.cb = C.sizeof(value)
            kernel = C.WinDLL('kernel32', use_last_error=True)
            kernel.GetCurrentProcess.restype = C.c_void_p
            kernel.K32GetProcessMemoryInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong]
            if kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), C.byref(value), value.cb):
                return int(value.working_set)
        else:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        pass
    return 0


def _live_host_commit_available(plan=None, sample=None):
    """Read live Windows commit headroom without spawning extra shells when monitor is active."""
    if sample is not None and sample.get('commit_available') is not None:
        return int(sample['commit_available'])
    try:
        from . import commit_monitor
        monitor = getattr(commit_monitor, '_ACTIVE', None)
        if monitor is not None:
            snap = monitor.snapshot()
            if snap is not None and snap.get('commit_available') is not None:
                return int(snap['commit_available'])
    except Exception:
        pass
    guest_authority = (plan or {}).get('budget_authority') == 'linux_guest'
    if os.name == 'nt' and not guest_authority:
        try:
            return int(_windows_memory()['commit_available'])
        except OSError:
            pass
    if plan is not None:
        probe = plan.get('memory_probe') or {}
        if probe.get('commit_available') is not None:
            return int(probe['commit_available'])
    return None


def _host_commit_ceiling(plan, commit_available):
    if commit_available is None:
        return None
    gpu_reserve = int(plan.get('gpu_commit_reserve_bytes', 0) if not plan.get('exact_size_required') else 0)
    runtime_reserve = int(plan.get('host_runtime_commit_reserve_bytes', 0))
    return max(0, int(commit_available) - 128 * MiB - gpu_reserve - runtime_reserve)


def live_admission(plan):
    """Recheck during pinning; amortize the WSL host bridge, never a decode loop."""
    sample, sample_capacity, sampled_at = None, 0, 0.0
    guest_authority = plan.get('budget_authority') == 'linux_guest'
    guard_wsl_commit = guest_authority and not plan.get('exact_size_required') and (
        (plan.get('memory_probe') or {}).get('commit_available') is not None
    )

    def admit(capacity, size):
        nonlocal sample, sample_capacity, sampled_at
        now = time.monotonic()
        if sample is None or os.name == 'nt' or now - sampled_at >= 1 or capacity - sample_capacity >= 512 * MiB:
            sample = (measure_linux_pool_memory() if guest_authority else measure_pool_memory())
            sample_capacity = capacity
            sampled_at = now
        limits = [plan['capacity_ceiling_bytes'] - sample_capacity]
        if plan.get('vm_limited'):
            limits.append(int(sample['guest_available']) - plan['guest_overhead_reserve_bytes'])
        if not guest_authority and sample.get('commit_available') is not None:
            # WDDM/WSL device allocations also consume host commit. Locking
            # all of it first can make a GPU allocation fail with ample free
            # VRAM. Preserve the measured future GPU allowance during pinning.
            limits.append(_host_commit_ceiling(plan, sample['commit_available']))
        elif guard_wsl_commit:
            # Low Windows free physical RAM never constrains WSL (Windows pages
            # out idle apps), but Windows Commit (RAM + pagefile) is a hard OS
            # ceiling: hitting 0 triggers 0x800705AF, kills WebView2 (black
            # screen), and OOMs the engine's own startup right after probing.
            live_commit = _live_host_commit_available(plan, sample)
            if live_commit is not None:
                # If falling back to the initial pre-pool probe, debit what was
                # already locked by this candidate so commit is not double-spent.
                if sample.get('commit_available') is None:
                    try:
                        from . import commit_monitor
                        has_live_monitor = getattr(commit_monitor, '_ACTIVE', None) is not None and commit_monitor._ACTIVE.snapshot() is not None
                    except Exception:
                        has_live_monitor = False
                    if not has_live_monitor:
                        held_gpu = int(plan.get('startup_gpu_held_bytes', 0))
                        live_commit = max(0, live_commit - held_gpu - sample_capacity)
                limits.append(_host_commit_ceiling(plan, live_commit))
        return capacity - sample_capacity + size <= max(0, min(limits))
    return admit


def _default_auto_quantum(target_bytes):
    if target_bytes >= 4 * GiB:
        return 256 * MiB
    if target_bytes >= GiB:
        return 128 * MiB
    return 64 * MiB


def reserve_auto_pool(plan, *, cuda=False, validate=None, pool_factory=None, quantum_bytes=None, live_ceiling=None):
    """Find a usable fixed grant from above, without growing a published arena.

    Every unsuccessful candidate releases its pages before another is tried.
    Keep the first valid grant: releasing it to probe upwards can temporarily
    retain WSL host commit and make a previously usable size fail on reacquisition.
    This is a live startup measurement, not a permanent hardware profile.
    """
    factory = pool_factory or HostMemoryPool
    target = int(plan['requested_bytes']) // 4096 * 4096
    raw_quantum = _default_auto_quantum(target) if quantum_bytes is None else int(quantum_bytes)
    quantum = max(4096, raw_quantum // 4096 * 4096)
    candidate = target
    if live_ceiling is not None:
        bound = live_ceiling()
        if bound is not None and bound < candidate:
            aligned_bound = (int(bound) // quantum) * quantum if bound >= quantum else (int(bound) // 4096 * 4096)
            candidate = max(4096, aligned_bound) if bound >= 4096 else 0
    search = dict(policy='strictly_descending_keep_first_valid_grant',
                  resolution_bytes=quantum, attempts=[])
    while candidate >= 4096:
        pool = None
        started = time.monotonic()
        row = dict(candidate_bytes=candidate)
        search['attempts'].append(row)
        print(f'[RAM pool] trying {candidate / GiB:.3f} GiB; startup reservation can page out other applications', flush=True)
        try:
            pool = factory(candidate, automatic=False, cuda=cuda, block_bytes=candidate,
                           admit_bytes=live_admission(plan))
            if pool.capacity != candidate:
                raise MemoryError('Auto candidate was not granted in full')
            evidence = validate(pool) if validate is not None else None
        except MemoryError as exc:
            row.update(accepted=False, error=str(exc), elapsed_s=time.monotonic() - started)
            print(f'[RAM pool] OS/driver declined {candidate / GiB:.3f} GiB; retrying a smaller grant: {exc}', flush=True)
            if pool is not None:
                cleanup_resources([('rejected RAM candidate', pool.close)], primary=exc)
            if getattr(exc, '_resource_cleanup_failed', False):
                raise  # Never retry or fall back over an unsafe CUDA lifetime.
            if candidate == 4096:
                break
            next_candidate = max(4096, candidate - quantum)
            if live_ceiling is not None:
                bound = live_ceiling()
                if bound is not None and bound < next_candidate:
                    aligned_bound = (int(bound) // quantum) * quantum if bound >= quantum else (int(bound) // 4096 * 4096)
                    next_candidate = max(4096, aligned_bound) if bound >= 4096 else 0
            if next_candidate >= candidate:
                next_candidate = max(4096, candidate - quantum)
            candidate = next_candidate
            continue
        except BaseException as exc:
            if pool is not None:
                cleanup_resources([('rejected RAM candidate', pool.close)], primary=exc)
            raise
        row.update(accepted=True, validation=evidence, elapsed_s=time.monotonic() - started)
        pool.requested_bytes = target
        search['selected_bytes'] = candidate
        return pool, search
    last_err = search['attempts'][-1]['error'] if search['attempts'] else 'No safe host commit headroom available'
    raise MemoryError('No usable physically locked RAM pool: ' + str(last_err))


@contextmanager
def _cuda_startup_reservation(device, *, bytes_limit=None, vram_fraction=0.90):
    """Make the driver's future 90% VRAM backing real while selecting host RAM.

    WDDM/WSL can charge more host commit than the byte count of a device buffer.
    Hold the actual allocations (up to `vram_fraction` of physical free VRAM,
    default 90% so DWM and the Desktop UI stay alive) during admission instead
    of assuming a 1:1 cost, and gracefully stop if the driver hits its ceiling.
    Release them before the model's ordinary VRAM planner observes the card.
    """
    import torch
    blocks = []
    block = None
    free = 0
    try:
        from .gpu_memory import measure_gpu_memory
        probe = measure_gpu_memory(device)
        free = int(probe.get('free_bytes') or 0)
    except Exception:
        free = 0
    if free <= 0:
        free = int(torch.cuda.mem_get_info(device)[0])
    frac = max(0.0, min(0.95, float(vram_fraction)))
    target = (int(free * frac) // 4096) * 4096
    if bytes_limit is not None:
        target = min(target, int(bytes_limit) // 4096 * 4096)
    allocated = 0
    step = 256 * MiB
    min_step = 32 * MiB
    oom_capped = False
    try:
        while allocated < target:
            want = min(step, target - allocated)
            try:
                block = torch.empty(want, dtype=torch.uint8, device=device)
                block.zero_()
                blocks.append(block)
                allocated += block.numel()
            except RuntimeError as exc:
                if 'out of memory' not in str(exc).lower():
                    raise
                block = None
                oom_capped = True
                if step <= min_step:
                    break
                step = max(min_step, step // 2)
        if allocated > 0:
            torch.cuda.synchronize(device)
        yield dict(device_bytes_held=allocated, target_device_bytes=target,
                   vram_fraction=frac, oom_capped=oom_capped,
                   remaining_probe_vram_bytes=max(0, free - allocated),
                   policy='actual 90% device backing held during host selection; released before model planning')
    finally:
        blocks.clear()
        block = None
        cleanup_resources([('startup CUDA reservation', torch.cuda.empty_cache)], primary=sys.exc_info()[1])


def _probe_cpu_workspace(pool):
    """A locked grant must accommodate a useful bounded I/O workspace.

    A default Linux memlock limit can let the descending search pin just one
    4 KiB page. Publishing that as the engine arena breaks even a tiny lm_head.
    CPU auto mode can use the existing bounded pageable/disk executor when no
    usable locked grant is available; explicit fixed pools remain strict.
    """
    buffer = None
    try:
        buffer = pool.buffer(MiB, tag='auto_cpu_probe')
        return dict(bounded_io_workspace_bytes=MiB, physically_locked_bytes=pool.capacity)
    finally:
        buffer = None
        pool.reclaim()


def _probe_cuda_workspace(pool, device):
    """Check DMA and lazy kernel/host-staging allocations before admitting RAM.

    Filling all free VRAM here over-constrains the host grant and does not model
    the engine's allocations. VRAM capacity remains the live model planner's
    responsibility. This probe checks the failure actually seen at tensor.item.
    """
    import torch
    io_evidence = _probe_cpu_workspace(pool)
    source = destination = copied = matrix = product = None
    size = min(16*MiB, pool.capacity//4)
    try:
        source = torch.frombuffer(pool.buffer(size, tag='auto_probe'), dtype=torch.uint8)
        destination = torch.frombuffer(pool.buffer(size, tag='auto_probe'), dtype=torch.uint8)
        source.fill_(37)
        copied = source.to(device, non_blocking=True)
        destination.copy_(copied, non_blocking=True)
        matrix = torch.ones((256,256), device=device)
        product = matrix @ matrix
        # In the observed failure the kernel ran, but this scalar readback
        # could not allocate its private CUDA host staging area.
        if not bool(torch.isfinite(product).all().item()):
            raise RuntimeError('CUDA validation returned non-finite matrix output')
        if float(product[0,0].item()) != 256:
            raise RuntimeError('CUDA validation returned incorrect matrix output')
        torch.cuda.synchronize(device)
        if not torch.equal(source,destination):
            raise RuntimeError('CUDA host-pool round trip changed data')
        return dict(host_dma_tested_bytes=size, scalar_readback=True, matrix_multiply=True,
                    bounded_io_workspace_bytes=io_evidence['bounded_io_workspace_bytes'],
                    physically_locked_bytes=pool.capacity,
                    scope='DMA and representative kernels; model VRAM planning remains separate')
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            raise MemoryError(f'RAM registration succeeded but CUDA workspace failed: {exc}') from exc
        raise
    finally:
        source = destination = copied = matrix = product = None
        cleanup_resources([
            ('CUDA probe DMA fence', pool.reclaim),
            ('CUDA probe allocator', torch.cuda.empty_cache),
        ], primary=sys.exc_info()[1])


@contextmanager
def advisory_preflight_context(doctor_preflight, *, max_age_s=15.0):
    """Provide an optional, approximate doctor memory probe as a starting baseline.

    Never mandatory: if the preflight is absent, failed, stale, or incomplete,
    `with_host_pool` transparently falls back to a fresh `measure_pool_memory()`.
    Live admission and the commit monitor still validate every allocation.
    """
    prev = getattr(_ADVISORY_PREFLIGHT, 'entry', None)
    entry = None
    if isinstance(doctor_preflight, dict):
        ram_plan = doctor_preflight.get('ram_pool_plan')
        probe = ram_plan.get('memory_probe') if isinstance(ram_plan, dict) else None
        if (isinstance(probe, dict)
                and int(probe.get('total') or 0) > 0
                and int(probe.get('guest_total') or 0) > 0):
            entry = (dict(probe), time.monotonic(), float(max_age_s))
    _ADVISORY_PREFLIGHT.entry = entry
    try:
        yield
    finally:
        _ADVISORY_PREFLIGHT.entry = prev


def _consume_advisory_memory_probe():
    entry = getattr(_ADVISORY_PREFLIGHT, 'entry', None)
    if entry is None:
        return None
    probe, captured_at, max_age_s = entry
    if (time.monotonic() - captured_at) > max_age_s:
        return None
    return dict(probe)


def with_host_pool(init):
    """Engine ownership and failed-constructor cleanup, including worker threads."""
    signature = inspect.signature(init)
    @functools.wraps(init)
    def wrapped(self, *args, **kwargs):
        global _ACTIVE
        bound = signature.bind(self, *args, **kwargs)
        value = bound.arguments.get('ram_pool', signature.parameters['ram_pool'].default)
        mode, _ = parse_pool_size(value)
        self._host_memory_pool = None
        self._host_commit_monitor = None
        use_cuda = False
        monitor_attached = False
        self._host_memory_pool_status = dict(mode=mode, allocated_bytes=0, physically_locked_bytes=0)
        with _ACTIVE_LOCK:
            if _ACTIVE is not None:
                raise RuntimeError('A shared RAM pool already belongs to another live engine in this process')
            if mode != 'off':
                pool = None
                try:
                    advisory_probe = _consume_advisory_memory_probe()
                    memory_snapshot = advisory_probe if advisory_probe is not None else measure_pool_memory()
                    plan = plan_pool(value, memory_snapshot)
                    if advisory_probe is not None:
                        plan['advisory_preflight_baseline'] = True
                    self._host_memory_pool_status.update(plan)
                    if plan['requested_bytes']:
                        import torch
                        use_cuda = bound.arguments.get('device', 'auto') != 'cpu' and torch.cuda.is_available()
                        if use_cuda:
                            # Start the nonblocking host commit monitor BEFORE
                            # peak locking so WSL does not spawn PowerShell on
                            # zero free commit, and live admission can read it.
                            from .commit_monitor import attach_monitor
                            attach_monitor(self)
                            monitor_attached = True
                            # Initialize PyTorch's runtime and its first kernel
                            # before locking most host pages. A driver-only
                            # context can register RAM successfully but leave
                            # lazy CUDA runtime initialization returning OOM.
                            requested_device = bound.arguments.get('device', 'auto')
                            cuda_device = 'cuda' if requested_device in ('auto', None) else requested_device
                            warmup = torch.zeros(1, device=cuda_device)
                            warmup.sum().item()  # Initialize implicit scalar-transfer host staging before pinning.
                            torch.cuda.synchronize(warmup.device)
                            del warmup
                            if plan.get('memory_probe', {}).get('commit_available') is not None:
                                plan['gpu_commit_reserve_bytes'] = int(torch.cuda.mem_get_info(cuda_device)[0])
                                plan['host_runtime_commit_reserve_bytes'] = max(GiB, _process_working_set_bytes())
                                if plan.get('vm_limited'):
                                    plan['guest_overhead_reserve_bytes'] = max(
                                        plan['guest_overhead_reserve_bytes'], plan['host_runtime_commit_reserve_bytes'])
                                    if mode == 'auto':
                                        guest_avail = int(plan['memory_probe'].get('guest_available', 0))
                                        capped = max(0, guest_avail - plan['guest_overhead_reserve_bytes']) // 4096 * 4096
                                        plan['capacity_ceiling_bytes'] = min(plan['capacity_ceiling_bytes'], capped)
                                        plan['requested_bytes'] = min(plan['requested_bytes'], plan['capacity_ceiling_bytes'])
                                self._host_memory_pool_status.update(plan)
                        if mode == 'auto':
                            validate = (lambda p: _probe_cuda_workspace(p, cuda_device)) if use_cuda else _probe_cpu_workspace
                            if use_cuda:
                                # Hold real 90% CUDA backing on WDDM before
                                # page-locking host RAM, then bound the start
                                # candidate by live remaining commit + guest RAM
                                # so probing never hammers commit to 0.
                                with _cuda_startup_reservation(cuda_device) as backing:
                                    # This debit is already present in the live host reading.
                                    # Subtracting free VRAM again would double-charge it.
                                    admission_plan = {
                                        **plan,
                                        'gpu_commit_reserve_bytes': 0,
                                        'startup_gpu_held_bytes': int(backing.get('device_bytes_held', 0)),
                                    }
                                    def _live_ceiling():
                                        bounds = [admission_plan['capacity_ceiling_bytes']]
                                        live_commit = _live_host_commit_available(admission_plan)
                                        if live_commit is not None:
                                            # When no live monitor sample exists yet, deduct
                                            # the held GPU reservation from the pre-GPU commit.
                                            try:
                                                from . import commit_monitor
                                                snap = getattr(commit_monitor, '_ACTIVE', None)
                                                live_snap = snap.snapshot() if snap is not None else None
                                            except Exception:
                                                live_snap = None
                                            if live_snap is None and os.name != 'nt':
                                                live_commit = max(0, live_commit - int(backing.get('device_bytes_held', 0)))
                                            bounds.append(_host_commit_ceiling(admission_plan, live_commit))
                                        return max(0, min(bounds))
                                    pool, search = reserve_auto_pool(
                                        admission_plan, cuda=True, validate=validate, live_ceiling=_live_ceiling)
                                    search['startup_cuda_reservation'] = backing
                            else:
                                pool, search = reserve_auto_pool(plan, cuda=use_cuda, validate=validate)
                            search['budget_authority'] = plan['budget_authority']
                            self._host_memory_pool_status['auto_selection'] = search
                        else:
                            pool = HostMemoryPool(plan['requested_bytes'], automatic=False, cuda=use_cuda,
                                                  admit_bytes=live_admission(plan))
                        _ACTIVE = self._host_memory_pool = pool
                        self._host_memory_pool_status.update(pool.stats())
                    else:
                        self._host_memory_pool_status['reservation_error'] = 'No safe physical RAM headroom; no pool reserved'
                except (OSError, RuntimeError, MemoryError, ValueError, subprocess.SubprocessError) as exc:
                    if pool is not None and self._host_memory_pool is not pool:
                        cleanup_resources([('unpublished selected RAM pool', pool.close)], primary=exc)
                    self._host_memory_pool_status['reservation_error'] = str(exc)
                    if mode != 'auto' or getattr(exc, '_resource_cleanup_failed', False):
                        from .commit_monitor import detach_monitor
                        detach_monitor(self)
                        raise
                status = self._host_memory_pool_status
                print(f"[RAM pool] {status.get('backend', 'unavailable')}: "
                      f"operator ceiling {status.get('operator_ceiling_bytes',0) / GiB:.3f} GiB, "
                      f"locked {status.get('physically_locked_bytes', 0) / GiB:.3f} GiB; "
                      f"{status.get('reservation_error', '')}", flush=True)
        if not use_cuda and bound.arguments.get('device', 'auto') != 'cpu':
            import torch
            use_cuda = torch.cuda.is_available()
        try:
            if use_cuda and not monitor_attached:
                from .commit_monitor import attach_monitor
                attach_monitor(self)
                monitor_attached = True
            return init(self, *args, **kwargs)
        except BaseException as exc:
            cleanup_resources([
                ('failed engine constructor', self.close),
                ('failed engine RAM pool', lambda: close_engine_pool(self)),
            ], primary=exc)
            raise
    return wrapped


def close_engine_pool(engine):
    global _ACTIVE
    from .commit_monitor import detach_monitor
    detach_monitor(engine)
    pool = getattr(engine, '_host_memory_pool', None)
    if pool is None:
        return
    with _ACTIVE_LOCK:
        if _ACTIVE is pool:
            _ACTIVE = None
        pool.close()
        engine._host_memory_pool_status.update(pool.stats())


def engine_pool_stats(engine):
    result = dict(getattr(engine, '_host_memory_pool_status', {}))
    pool = getattr(engine, '_host_memory_pool', None)
    if pool is not None:
        result.update(pool.stats())
    monitor = getattr(engine, '_host_commit_monitor', None)
    if monitor is not None:
        result['host_commit_live'] = monitor.snapshot()
    return result
