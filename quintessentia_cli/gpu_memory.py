"""Conservative startup budget from CUDA and the matching GPU's NVML counter.

On the tested Windows/WDDM host CUDA's free counter did not reflect a second
process's allocation. Use the lower valid reading; never match NVML by an ordinal
that CUDA_VISIBLE_DEVICES can remap. NVML remains optional for CPU installations.
"""
import ctypes
import os
from pathlib import Path
import sys
import threading

_LOCK = threading.Lock()
_WARNED_NVML_KEYS: set[str] = set()


def _warn_nvml_once(key: str, message: str) -> None:
    with _LOCK:
        if key in _WARNED_NVML_KEYS or len(_WARNED_NVML_KEYS) >= 16:
            return
        _WARNED_NVML_KEYS.add(key)
    try:
        print(f"[gpu_memory] WARNING: {message}", file=sys.stderr)
    except OSError:
        pass


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _load_nvml_library():
    candidates = (
        [
            str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvml.dll"),
            "nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ]
        if os.name == "nt"
        else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    )
    last_exc = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as exc:
            last_exc = exc
    raise OSError(f"NVML library unavailable: {last_exc}")


def _nvml_memory(uuid):
    lib = _load_nvml_library()
    def check(code):
        if code:
            raise OSError(f"NVML returned status {code}")
    with _LOCK:
        check(lib.nvmlInit_v2())
        try:
            handle = ctypes.c_void_p()
            get_handle = lib.nvmlDeviceGetHandleByUUID
            get_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_handle.restype = ctypes.c_int
            check(get_handle(str(uuid).encode("ascii"), ctypes.byref(handle)))
            get_memory = lib.nvmlDeviceGetMemoryInfo
            get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory)]
            get_memory.restype = ctypes.c_int
            memory = _Memory()
            check(get_memory(handle, ctypes.byref(memory)))
            return int(memory.free), int(memory.total)
        finally:
            lib.nvmlShutdown()


class PhysicalVRAMMonitor:
    """Persistent, UUID-matched (~0.02 ms) physical GPU VRAM monitor.

    Single canonical NVML reader shared across startup planning and runtime
    containment (`StanokContainmentContour`). Matches the CUDA device by its
    GPU UUID (never a bare ordinal that `CUDA_VISIBLE_DEVICES` can remap) and
    falls back cleanly to `torch.cuda.mem_get_info` when NVML is absent.
    """

    def __init__(self, device=None):
        import torch

        self.device = torch.device("cuda:0" if device is None else device)
        self._lock = threading.Lock()
        self._lib = None
        self._handle = None
        self._get_memory = None
        self._get_utilization = None
        self.nvml_available = False
        self.gpu_uuid = None
        self.nvml_unavailable_reason = None
        self.last_nvml_error = None
        self._util_unavailable_reason = None

        if self.device.type != "cuda" or not torch.cuda.is_available():
            self.nvml_unavailable_reason = "cuda_unavailable"
            return

        try:
            dev_cnt = int(torch.cuda.device_count() or 0)
        except (AssertionError, RuntimeError, AttributeError):
            dev_cnt = 0
        dev_idx = 0 if self.device.index is None else int(self.device.index)
        if dev_cnt > 0 and (dev_idx < 0 or dev_idx >= dev_cnt):
            self.nvml_unavailable_reason = f"cuda_device_index_out_of_range:{dev_idx}/{dev_cnt}"
            _warn_nvml_once("device_idx", self.nvml_unavailable_reason)
            return

        try:
            props = torch.cuda.get_device_properties(self.device)
        except (AssertionError, RuntimeError, OSError, AttributeError) as exc:
            self.nvml_unavailable_reason = f"cuda_device_properties_failed: {exc}"
            self.last_nvml_error = self.nvml_unavailable_reason
            _warn_nvml_once("props", self.nvml_unavailable_reason)
            return

        uuid_obj = getattr(props, "uuid", None)
        if uuid_obj is None:
            self.nvml_unavailable_reason = "cuda_uuid_missing"
            return
        uuid_str = str(uuid_obj)
        if not uuid_str.startswith("GPU-"):
            uuid_str = f"GPU-{uuid_str}"
        self.gpu_uuid = uuid_str
        cls_hook = type(self)._try_open_nvml_by_uuid
        if cls_hook is getattr(PhysicalVRAMMonitor, "_ORIG_TRY_OPEN", None):
            opened, reason = self._try_open_nvml_by_uuid_diag(uuid_str)
        else:
            raw_opened = cls_hook(uuid_str)
            reason = None if raw_opened is not None else "nvml_open_failed"
            if raw_opened is None:
                opened = None
            elif len(raw_opened) == 4:
                opened = (*raw_opened, None)
            else:
                opened = tuple(raw_opened[:5])
        if opened is not None:
            self._lib, self._handle, self._get_memory, self._get_utilization, self._util_unavailable_reason = opened
            self.nvml_available = True
        else:
            self.nvml_unavailable_reason = reason or "nvml_open_failed"
            self.last_nvml_error = self.nvml_unavailable_reason
            _warn_nvml_once("open", f"NVML disabled ({self.nvml_unavailable_reason}); using CUDA fallback")

    @staticmethod
    def _try_open_nvml_by_uuid(uuid_str):
        opened, _reason = PhysicalVRAMMonitor._try_open_nvml_by_uuid_diag(uuid_str)
        if opened is None:
            return None
        return opened[:4]

    @staticmethod
    def _try_open_nvml_by_uuid_diag(uuid_str):
        try:
            lib = _load_nvml_library()
            rc_init = lib.nvmlInit_v2()
            if rc_init != 0:
                return None, f"nvmlInit_v2 returned status {rc_init}"
            handle = ctypes.c_void_p()
            get_handle = lib.nvmlDeviceGetHandleByUUID
            get_handle.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_handle.restype = ctypes.c_int
            # Try exact UUID string and stripped variant (NVIDIA drivers accept "GPU-<uuid>")
            ok = False
            last_rc = None
            for candidate in (uuid_str, uuid_str.removeprefix("GPU-")):
                last_rc = get_handle(candidate.encode("ascii"), ctypes.byref(handle))
                if last_rc == 0:
                    ok = True
                    break
            if not ok:
                try:
                    lib.nvmlShutdown()
                except (OSError, AttributeError, ctypes.ArgumentError):
                    pass
                return None, f"nvmlDeviceGetHandleByUUID returned status {last_rc}"
            get_memory = lib.nvmlDeviceGetMemoryInfo
            get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory)]
            get_memory.restype = ctypes.c_int
            get_utilization = None
            util_reason = None
            try:
                fn = lib.nvmlDeviceGetUtilizationRates
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Utilization)]
                fn.restype = ctypes.c_int
                get_utilization = fn
            except AttributeError as exc:
                get_utilization = None
                util_reason = f"nvmlDeviceGetUtilizationRates unavailable: {exc}"
            return (lib, handle, get_memory, get_utilization, util_reason), None
        except (OSError, AttributeError, UnicodeError, ctypes.ArgumentError) as exc:
            return None, str(exc)

    def query(self):
        """Return `(free_bytes, total_bytes, source)` where source is 'nvml' or 'cuda'."""
        import torch

        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0, 0, "cpu"
        with self._lock:
            if self.nvml_available and self._lib is not None and self._get_memory is not None:
                mem = _Memory()
                rc = self._get_memory(self._handle, ctypes.byref(mem))
                if rc == 0:
                    free_b, total_b = int(mem.free), int(mem.total)
                    if total_b > 0 and 0 <= free_b <= total_b:
                        return free_b, total_b, "nvml"
                    self.last_nvml_error = f"invalid NVML memory counters free={free_b} total={total_b}"
                else:
                    self.last_nvml_error = f"nvmlDeviceGetMemoryInfo returned status {rc}"
                _warn_nvml_once("query_mem", self.last_nvml_error)
        try:
            fb, tb = torch.cuda.mem_get_info(self.device)
            return int(fb), int(tb), "cuda"
        except (AssertionError, RuntimeError, OSError) as exc:
            self.last_nvml_error = f"torch.cuda.mem_get_info failed: {exc}"
            _warn_nvml_once("cuda_mem_info", self.last_nvml_error)
            return 0, 0, "unavailable"

    def query_utilization(self):
        """Return `(gpu_util_pct, mem_util_pct, source)` in [0, 100] via NVML or `(None, None, 'unavailable')`."""
        if self.device.type != "cuda":
            return None, None, "cpu"
        with self._lock:
            if self.nvml_available and self._lib is not None and self._get_utilization is not None:
                util = _Utilization()
                rc = self._get_utilization(self._handle, ctypes.byref(util))
                if rc == 0:
                    g = max(0, min(100, int(util.gpu)))
                    m = max(0, min(100, int(util.memory)))
                    return float(g), float(m), "nvml"
                self.last_nvml_error = f"nvmlDeviceGetUtilizationRates returned status {rc}"
                _warn_nvml_once("query_util", self.last_nvml_error)
        return None, None, "unavailable"

    def close(self):
        with self._lock:
            if self.nvml_available and self._lib is not None:
                try:
                    rc = self._lib.nvmlShutdown()
                    if rc != 0:
                        self.last_nvml_error = f"nvmlShutdown returned status {rc}"
                        _warn_nvml_once("shutdown", self.last_nvml_error)
                except (OSError, AttributeError, RuntimeError, ctypes.ArgumentError) as exc:
                    self.last_nvml_error = f"nvmlShutdown raised {exc}"
                    _warn_nvml_once("shutdown", self.last_nvml_error)
            self._lib = None
            self._handle = None
            self._get_memory = None
            self._get_utilization = None
            self.nvml_available = False


PhysicalVRAMMonitor._ORIG_TRY_OPEN = PhysicalVRAMMonitor._try_open_nvml_by_uuid


def measure_gpu_memory(device=None):
    import torch
    try:
        free, total = (int(n) for n in torch.cuda.mem_get_info(device))
    except (AssertionError, RuntimeError, OSError) as exc:
        msg = f"torch.cuda.mem_get_info failed: {exc}"
        _warn_nvml_once("measure_cuda", msg)
        return dict(
            cuda_free_bytes=0,
            cuda_total_bytes=0,
            free_bytes=0,
            total_bytes=0,
            source="unavailable",
            physical_counter_unavailable=msg,
        )
    result = dict(cuda_free_bytes=free, cuda_total_bytes=total,
                  free_bytes=free, total_bytes=total, source="cuda_only")
    try:
        uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        if uuid is None:
            raise OSError("CUDA did not expose a GPU UUID for NVML matching")
        physical_free, physical_total = _nvml_memory(uuid)
        if physical_total <= 0 or not 0 <= physical_free <= physical_total:
            raise OSError("Invalid NVML memory counters")
        result.update(physical_free_bytes=physical_free, physical_total_bytes=physical_total,
                      free_bytes=min(free, physical_free), total_bytes=min(total, physical_total),
                      source="cuda_nvml_min")
    except (OSError, AttributeError, UnicodeError, RuntimeError, AssertionError, ctypes.ArgumentError) as exc:
        result["physical_counter_unavailable"] = str(exc)
        _warn_nvml_once("measure_nvml", f"measure_gpu_memory NVML unavailable: {exc}")
    return result
