"""Self-cleaning temporary Disk L3 tier & symmetric INT8 quantization for KV cache.

Provides the 3rd memory tier (`GPU VRAM -> Host RAM -> Temporary SSD Disk L3`) so long contexts
can expand smoothly beyond Host RAM / fixed RAM pool limits without `PoolExhausted` crashes or
losing multi-turn parked KV prefix sessions:

- Each session/runtime gets an isolated temporary directory (`quintessentia_kv_l3_<pid>_...`)
  that is automatically removed on `reset()`, `close()`, interpreter exit (`atexit`), and GC
  (`weakref.finalize`). Stale directories left behind by previously crashed PIDs are swept on init.
- Uses `POSIX_FADV_DONTNEED` on Linux/WSL2 after disk I/O so spilled KV files do not bloat the
  Linux kernel page cache and starve Host RAM.
- Optional per-token per-head symmetric INT8 quantization (`QUINTESSENTIA_KV_QUANT=auto|int8|off`,
  enabled automatically for Disk L3) cuts SSD & PCIe transfer bytes by ~2x (`cos_sim > 0.9998`)
  while keeping VRAM-resident and normal RAM-offloaded layers bit-exact BF16/FP16 by default.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import torch

_MIB = 1024 ** 2
_GIB = 1024 ** 3

_DTYPE_TO_CODE: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}
_CODE_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def is_kv_disk_l3_enabled() -> bool:
    """True unless explicitly disabled via `QUINTESSENTIA_KV_DISK_L3=0|false|off|never`."""
    policy = os.environ.get("QUINTESSENTIA_KV_DISK_L3", "auto").strip().lower()
    return policy not in ("0", "false", "off", "never", "no")


def kv_quant_mode() -> str:
    """KV storage quantization policy: `'auto'` (INT8 on Disk L3, exact BF16/FP16 in RAM), `'int8'`, or `'off'`."""
    raw = os.environ.get("QUINTESSENTIA_KV_QUANT", "auto").strip().lower()
    if raw in ("int8", "q8", "8bit", "on", "1", "true"):
        return "int8"
    if raw in ("off", "none", "0", "false", "bf16", "fp16", "exact"):
        return "off"
    return "auto"


def _memory_backed(path: Path) -> bool:
    """On Linux, a tmpfs is not additional capacity on top of MemAvailable."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        device = path.stat().st_dev
        dev = f"{os.major(device)}:{os.minor(device)}"
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as mounts:
            for row in mounts:
                if row.split(" ", 3)[2] == dev:
                    return row.partition(" - ")[2].split(" ", 1)[0] in ("tmpfs", "ramfs")
    except (OSError, IndexError):
        pass
    return False


def resolve_kv_disk_base_dir() -> Path:
    custom = (os.environ.get("QUINTESSENTIA_KV_DISK_DIR") or "").strip()
    if custom:
        p = Path(custom).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    default = Path(tempfile.gettempdir())
    if _memory_backed(default):
        # WSL can mount /tmp in the same VM RAM that is already used for KV.
        # Keep the per-session lifecycle, including crash cleanup, on a real FS.
        try:
            cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
            candidate = cache / "quintessentia" / "kv-l3"
            candidate.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not _memory_backed(candidate) and os.access(candidate, os.W_OK | os.X_OK):
                return candidate
        except (OSError, RuntimeError):
            pass
    return default


def available_kv_disk_bytes(base_dir: Path | str | None = None) -> int:
    """Conservative usable disk budget for temporary KV L3 files (leaves OS headroom)."""
    if not is_kv_disk_l3_enabled():
        return 0
    try:
        target = Path(base_dir) if base_dir is not None else resolve_kv_disk_base_dir()
        target.mkdir(parents=True, exist_ok=True)
        if _memory_backed(target):
            return 0
        usage = shutil.disk_usage(target)
        free_b = int(usage.free)
        total_b = int(usage.total)
        reserve_b = max(2 * _GIB, int(total_b * 0.08))
        usable = max(0, free_b - reserve_b)
        max_gib_env = os.environ.get("QUINTESSENTIA_KV_DISK_MAX_GIB", "").strip()
        if max_gib_env:
            cap_b = max(0, int(float(max_gib_env) * _GIB))
        else:
            # Cap auto budget at min(32 GiB, 40% of headroom above OS reserve).
            cap_b = min(32 * _GIB, int(usable * 0.40))
        return min(usable, cap_b)
    except Exception:
        return 0


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        if os.name == "nt":
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return int(code.value) == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        else:
            os.kill(pid, 0)
            return True
    except PermissionError:
        return True
    except OSError:
        return False
    except Exception:
        return True


def _sweep_orphaned_kv_dirs(base_dir: Path) -> None:
    """Best-effort cleanup of temp KV L3 dirs left behind by crashed processes."""
    prefix = "quintessentia_kv_l3_"
    try:
        for entry in base_dir.iterdir():
            if not entry.is_dir() or not entry.name.startswith(prefix):
                continue
            rest = entry.name[len(prefix):]
            pid_part = rest.split("_", 1)[0]
            if not pid_part.isdigit():
                continue
            pid = int(pid_part)
            if pid != os.getpid() and not _pid_is_alive(pid):
                shutil.rmtree(entry, ignore_errors=True)
    except Exception:
        pass


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Hint Linux/WSL2 kernel to drop file pages from RAM page cache after Disk L3 I/O."""
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is None or flag is None:
        return
    try:
        fn(fd, int(offset), int(length), flag)
    except OSError:
        pass


def quantize_kv_int8_bshd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token per-head INT8 quantization of a `(B, S, H, D)` tensor.

    Returns `(q_int8, scale_fp16)` where `q_int8` has shape `(B, S, H, D)` and `scale_fp16`
    has shape `(B, S, H, 1)`. Achieves ~2.0x memory/bandwidth savings with >0.9998 cosine fidelity.
    """
    xf = x if x.dtype == torch.float32 else x.float()
    abs_max = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = (abs_max / 127.0).to(torch.float16)
    inv_scale = 1.0 / scale.float().clamp_min(1e-6)
    q = torch.round(xf * inv_scale).clamp_(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def dequantize_kv_int8_bshd(
    q: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize `(q_int8, scale_fp16)` back to `dtype` (optionally writing into `out`)."""
    res = q.to(dtype) * scale.to(dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _tensor_as_byte_view(t: torch.Tensor) -> memoryview:
    """Zero-copy raw byte memoryview of a contiguous CPU tensor (supports bfloat16/int8/float16/float32)."""
    tc = t if t.is_contiguous() else t.contiguous()
    raw_u8 = tc.view(torch.uint8).reshape(-1)
    return memoryview(raw_u8.numpy())


def _write_exact_at(fd: int, offset: int, data: memoryview) -> None:
    """Write all bytes in `data` starting at `offset` (cross-platform positional write)."""
    total = len(data)
    written = 0
    if hasattr(os, "pwrite"):
        while written < total:
            n = os.pwrite(fd, data[written:], offset + written)
            if n <= 0:
                raise OSError("short pwrite to Disk KV L3 file")
            written += n
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        while written < total:
            n = os.write(fd, data[written:])
            if n <= 0:
                raise OSError("short write to Disk KV L3 file")
            written += n


def _read_exact_at(fd: int, offset: int, dst: memoryview) -> None:
    """Read `len(dst)` bytes from `offset` directly into `dst` (cross-platform, zero extra copies)."""
    total = len(dst)
    pos = 0
    if hasattr(os, "pread"):
        while pos < total:
            chunk = os.pread(fd, total - pos, offset + pos)
            if not chunk:
                raise OSError(f"unexpected EOF in Disk KV L3 file at offset {offset + pos}/{offset + total}")
            n = len(chunk)
            dst[pos:pos + n] = chunk
            pos += n
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        while pos < total:
            chunk = os.read(fd, total - pos)
            if not chunk:
                raise OSError(f"unexpected EOF in Disk KV L3 file at offset {offset + pos}/{offset + total}")
            n = len(chunk)
            dst[pos:pos + n] = chunk
            pos += n


class _SharedDiskHostStaging:
    """Single reusable CPU staging arena shared across all Disk-L3 KV layers in one cache.

    Ensures reading N disk-backed layers consumes RAM for at most 1 layer at a time.
    """

    def __init__(self, *, pin_memory: bool = False) -> None:
        self._pin_memory = bool(pin_memory)
        self._k_buf: torch.Tensor | None = None
        self._v_buf: torch.Tensor | None = None
        self._ks_buf: torch.Tensor | None = None
        self._vs_buf: torch.Tensor | None = None
        self._cap: int = 0
        self._quant: bool = False

    def acquire(
        self,
        b: int,
        need: int,
        h: int,
        d: int,
        dv: int,
        dtype: torch.dtype,
        *,
        quant_int8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        val_dtype = torch.int8 if quant_int8 else dtype
        if (
            self._k_buf is not None
            and self._v_buf is not None
            and self._cap >= need
            and self._quant == quant_int8
            and self._k_buf.shape[0] == b
            and self._k_buf.shape[2] == h
            and self._k_buf.shape[3] == d
            and self._v_buf.shape[3] == dv
            and self._k_buf.dtype == val_dtype
        ):
            return self._k_buf, self._v_buf, self._ks_buf, self._vs_buf

        step = 2048 if need >= 2048 else 256
        new_cap = max(step, ((int(need) + step - 1) // step) * step)
        self.release()
        use_pin = self._pin_memory and torch.cuda.is_available()
        try:
            self._k_buf = torch.empty((b, new_cap, h, d), dtype=val_dtype, device="cpu", pin_memory=use_pin)
            self._v_buf = torch.empty((b, new_cap, h, dv), dtype=val_dtype, device="cpu", pin_memory=use_pin)
            if quant_int8:
                self._ks_buf = torch.empty((b, new_cap, h, 1), dtype=torch.float16, device="cpu", pin_memory=use_pin)
                self._vs_buf = torch.empty((b, new_cap, h, 1), dtype=torch.float16, device="cpu", pin_memory=use_pin)
            else:
                self._ks_buf = None
                self._vs_buf = None
        except RuntimeError:
            self._k_buf = torch.empty((b, new_cap, h, d), dtype=val_dtype, device="cpu")
            self._v_buf = torch.empty((b, new_cap, h, dv), dtype=val_dtype, device="cpu")
            if quant_int8:
                self._ks_buf = torch.empty((b, new_cap, h, 1), dtype=torch.float16, device="cpu")
                self._vs_buf = torch.empty((b, new_cap, h, 1), dtype=torch.float16, device="cpu")
            else:
                self._ks_buf = None
                self._vs_buf = None
        self._cap = new_cap
        self._quant = quant_int8
        return self._k_buf, self._v_buf, self._ks_buf, self._vs_buf

    def release(self) -> None:
        self._k_buf = None
        self._v_buf = None
        self._ks_buf = None
        self._vs_buf = None
        self._cap = 0


class DiskKVLayerFile:
    """Append-friendly positional binary backing for a single full-attention KV layer on SSD."""

    def __init__(
        self,
        store: TempDiskKVL3Store,
        file_id: str,
        *,
        b: int,
        h: int,
        d: int,
        dv: int,
        dtype: torch.dtype,
        quant_int8: bool,
    ) -> None:
        self._store = store
        self.file_id = file_id
        self.b = int(b)
        self.h = int(h)
        self.d = int(d)
        self.dv = int(dv)
        self.dtype = dtype
        self.quant_int8 = bool(quant_int8)
        self.seq_len: int = 0
        self._closed = False

        elem_b = 1 if self.quant_int8 else torch.empty((), dtype=dtype).element_size()
        self._k_tok_bytes = self.b * self.h * self.d * elem_b
        self._v_tok_bytes = self.b * self.h * self.dv * elem_b
        self._s_tok_bytes = (self.b * self.h * 2) if self.quant_int8 else 0

        root = store.ensure_dir()
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        self._paths: list[Path] = []
        self._fds: dict[str, int] = {}
        names = ("k", "v", "ks", "vs") if self.quant_int8 else ("k", "v")
        try:
            for name in names:
                p = root / f"{file_id}_{name}.bin"
                fd = os.open(str(p), flags, 0o600)
                self._paths.append(p)
                self._fds[name] = fd
        except BaseException:
            self.close()
            raise
        self._finalizer = weakref.finalize(self, _cleanup_fds_and_paths, self._fds, self._paths)

    @property
    def bytes_per_token(self) -> int:
        return self._k_tok_bytes + self._v_tok_bytes + 2 * self._s_tok_bytes

    @property
    def disk_bytes(self) -> int:
        return 0 if self._closed else self.seq_len * self.bytes_per_token

    def write_tokens(self, start_pos: int, k_bshd: torch.Tensor, v_bshd: torch.Tensor) -> None:
        """Write `q_len` BSHD tokens starting at `start_pos` (accepts GPU or CPU tensors)."""
        if self._closed:
            raise RuntimeError("DiskKVLayerFile is closed")
        pos = int(start_pos)
        q_len = int(k_bshd.shape[1])
        if q_len <= 0:
            return
        if self.quant_int8:
            kq, ks = quantize_kv_int8_bshd(k_bshd)
            vq, vs = quantize_kv_int8_bshd(v_bshd)
            kq_cpu = kq.detach().to("cpu", non_blocking=False)
            ks_cpu = ks.detach().to("cpu", non_blocking=False)
            vq_cpu = vq.detach().to("cpu", non_blocking=False)
            vs_cpu = vs.detach().to("cpu", non_blocking=False)
            _write_exact_at(self._fds["k"], pos * self._k_tok_bytes, _tensor_as_byte_view(kq_cpu))
            _write_exact_at(self._fds["v"], pos * self._v_tok_bytes, _tensor_as_byte_view(vq_cpu))
            _write_exact_at(self._fds["ks"], pos * self._s_tok_bytes, _tensor_as_byte_view(ks_cpu))
            _write_exact_at(self._fds["vs"], pos * self._s_tok_bytes, _tensor_as_byte_view(vs_cpu))
            if q_len >= 64:
                for fd in self._fds.values():
                    _fadvise_dontneed(fd, 0, 0)
        else:
            k_cpu = k_bshd.detach().to("cpu", dtype=self.dtype, non_blocking=False).contiguous()
            v_cpu = v_bshd.detach().to("cpu", dtype=self.dtype, non_blocking=False).contiguous()
            _write_exact_at(self._fds["k"], pos * self._k_tok_bytes, _tensor_as_byte_view(k_cpu))
            _write_exact_at(self._fds["v"], pos * self._v_tok_bytes, _tensor_as_byte_view(v_cpu))
            if q_len >= 64:
                for fd in self._fds.values():
                    _fadvise_dontneed(fd, 0, 0)
        self.seq_len = max(self.seq_len, pos + q_len)

    def read_range_to_cpu(
        self,
        n: int,
        host_staging: _SharedDiskHostStaging | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Read `0..n` into CPU tensors (reusing `host_staging` when provided)."""
        if self._closed:
            raise RuntimeError("DiskKVLayerFile is closed")
        n = int(n)
        if n <= 0:
            raise ValueError("n must be positive")
        if host_staging is not None:
            kb, vb, ksb, vsb = host_staging.acquire(
                self.b, n, self.h, self.d, self.dv, self.dtype, quant_int8=self.quant_int8
            )
            k_sl = kb[:, :n, :, :]
            v_sl = vb[:, :n, :, :]
            ks_sl = ksb[:, :n, :, :] if ksb is not None else None
            vs_sl = vsb[:, :n, :, :] if vsb is not None else None
        else:
            val_dtype = torch.int8 if self.quant_int8 else self.dtype
            k_sl = torch.empty((self.b, n, self.h, self.d), dtype=val_dtype, device="cpu")
            v_sl = torch.empty((self.b, n, self.h, self.dv), dtype=val_dtype, device="cpu")
            ks_sl = torch.empty((self.b, n, self.h, 1), dtype=torch.float16, device="cpu") if self.quant_int8 else None
            vs_sl = torch.empty((self.b, n, self.h, 1), dtype=torch.float16, device="cpu") if self.quant_int8 else None

        _read_exact_at(self._fds["k"], 0, _tensor_as_byte_view(k_sl))
        _read_exact_at(self._fds["v"], 0, _tensor_as_byte_view(v_sl))
        if self.quant_int8 and ks_sl is not None and vs_sl is not None:
            _read_exact_at(self._fds["ks"], 0, _tensor_as_byte_view(ks_sl))
            _read_exact_at(self._fds["vs"], 0, _tensor_as_byte_view(vs_sl))
        for fd in self._fds.values():
            _fadvise_dontneed(fd, 0, 0)
        return k_sl, v_sl, ks_sl, vs_sl

    def read_into_gpu_slices(
        self,
        n: int,
        dst_k: torch.Tensor,
        dst_v: torch.Tensor,
        host_staging: _SharedDiskHostStaging | None = None,
    ) -> None:
        """Load `0..n` from SSD directly into GPU BSHD destination slices `dst_k[:, :n]`, `dst_v[:, :n]`."""
        k_sl, v_sl, ks_sl, vs_sl = self.read_range_to_cpu(n, host_staging=host_staging)
        dev = dst_k.device
        nb = bool(k_sl.is_pinned() and dev.type == "cuda")
        if self.quant_int8:
            assert ks_sl is not None and vs_sl is not None
            # Stream in 8192-token sub-chunks when n is large to avoid temporary full-length GPU INT8 peak.
            step = 8192
            for a in range(0, n, step):
                b_end = min(n, a + step)
                kq_g = k_sl[:, a:b_end, :, :].to(dev, non_blocking=nb)
                ks_g = ks_sl[:, a:b_end, :, :].to(dev, non_blocking=nb)
                dequantize_kv_int8_bshd(kq_g, ks_g, self.dtype, out=dst_k[:, a:b_end, :, :])
                del kq_g, ks_g
                vq_g = v_sl[:, a:b_end, :, :].to(dev, non_blocking=nb)
                vs_g = vs_sl[:, a:b_end, :, :].to(dev, non_blocking=nb)
                dequantize_kv_int8_bshd(vq_g, vs_g, self.dtype, out=dst_v[:, a:b_end, :, :])
                del vq_g, vs_g
        else:
            dst_k[:, :n, :, :].copy_(k_sl, non_blocking=nb)
            dst_v[:, :n, :, :].copy_(v_sl, non_blocking=nb)

    def read_dequantized_cpu(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read `0..n` into fresh dequantized CPU BSHD tensors (for export/tests)."""
        k_sl, v_sl, ks_sl, vs_sl = self.read_range_to_cpu(n, host_staging=None)
        if self.quant_int8:
            assert ks_sl is not None and vs_sl is not None
            return (
                dequantize_kv_int8_bshd(k_sl, ks_sl, self.dtype),
                dequantize_kv_int8_bshd(v_sl, vs_sl, self.dtype),
            )
        return k_sl, v_sl

    def truncate(self, new_len: int) -> None:
        self.seq_len = max(0, min(self.seq_len, int(new_len)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.seq_len = 0
        if hasattr(self, "_finalizer"):
            self._finalizer.detach()
        _cleanup_fds_and_paths(self._fds, self._paths)
        self._store._unregister_file(self)


def _cleanup_fds_and_paths(fds: dict[str, int], paths: list[Path]) -> None:
    for k in list(fds.keys()):
        fd = fds.pop(k, None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _cleanup_temp_dir(path_box: list[Path | None]) -> None:
    d = path_box[0] if path_box else None
    if d is not None:
        path_box[0] = None
        shutil.rmtree(d, ignore_errors=True)


class TempDiskKVL3Store:
    """Self-cleaning temporary folder manager for spilled KV cache layers."""

    def __init__(self, base_dir: Path | str | None = None, *, enabled: bool | None = None) -> None:
        self._enabled = is_kv_disk_l3_enabled() if enabled is None else bool(enabled)
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self._lock = threading.Lock()
        self._dir_box: list[Path | None] = [None]
        self._counter: int = 0
        self._files: weakref.WeakSet[DiskKVLayerFile] = weakref.WeakSet()
        self._swept = False
        self._finalizer = weakref.finalize(self, _cleanup_temp_dir, self._dir_box)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def temp_dir(self) -> Path | None:
        return self._dir_box[0]

    def ensure_dir(self) -> Path:
        if not self._enabled:
            raise RuntimeError("TempDiskKVL3Store is disabled")
        with self._lock:
            if self._dir_box[0] is not None and self._dir_box[0].is_dir():
                return self._dir_box[0]
            base = self._base_dir if self._base_dir is not None else resolve_kv_disk_base_dir()
            base.mkdir(parents=True, exist_ok=True)
            if not self._swept:
                _sweep_orphaned_kv_dirs(base)
                self._swept = True
            d = Path(tempfile.mkdtemp(prefix=f"quintessentia_kv_l3_{os.getpid()}_", dir=str(base)))
            self._dir_box[0] = d
            return d

    def available_bytes(self) -> int:
        if not self._enabled:
            return 0
        base = self._dir_box[0] or self._base_dir
        return available_kv_disk_bytes(base)

    def create_layer_file(
        self,
        *,
        b: int,
        h: int,
        d: int,
        dv: int,
        dtype: torch.dtype,
        quant_int8: bool | None = None,
        tag: str = "layer",
    ) -> DiskKVLayerFile:
        with self._lock:
            self._counter += 1
            fid = f"{tag}_{self._counter}"
        if quant_int8 is None:
            qmode = kv_quant_mode()
            quant_int8 = (qmode != "off")
        lf = DiskKVLayerFile(
            self,
            fid,
            b=b,
            h=h,
            d=d,
            dv=dv,
            dtype=dtype,
            quant_int8=bool(quant_int8),
        )
        with self._lock:
            self._files.add(lf)
        return lf

    def _unregister_file(self, lf: DiskKVLayerFile) -> None:
        with self._lock:
            self._files.discard(lf)

    def total_disk_bytes(self) -> int:
        with self._lock:
            files = list(self._files)
        return sum(f.disk_bytes for f in files)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            files = list(self._files)
            tdir = self._dir_box[0]
        return {
            "enabled": self._enabled,
            "active_files": len(files),
            "used_bytes": sum(f.disk_bytes for f in files),
            "available_bytes": self.available_bytes() if self._enabled else 0,
            "temp_dir": str(tdir) if tdir is not None else None,
            "quant_mode": kv_quant_mode(),
        }

    def close(self) -> None:
        with self._lock:
            files = list(self._files)
            self._files.clear()
        for f in files:
            try:
                f.close()
            except Exception:
                pass
        if hasattr(self, "_finalizer"):
            self._finalizer.detach()
        _cleanup_temp_dir(self._dir_box)


_DEFAULT_STORE_LOCK = threading.Lock()
_DEFAULT_STORE: TempDiskKVL3Store | None = None


def get_default_kv_disk_store() -> TempDiskKVL3Store:
    """Process-wide self-cleaning temporary Disk L3 store (auto-deleted on interpreter exit)."""
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = TempDiskKVL3Store()
            atexit.register(_close_default_store)
        return _DEFAULT_STORE


def _close_default_store() -> None:
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        st = _DEFAULT_STORE
        _DEFAULT_STORE = None
    if st is not None:
        try:
            st.close()
        except Exception:
            pass
