"""Side-effect-free, zero-subprocess NVML telemetry for server and HUD."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Dict


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


# Physical ceiling filter: PCIe 4.0 x16 max bidirectional is ~31.5 GB/s (~32000 MB/s).
# NVML occasionally emits transient counter wrap spikes (>32000 MB/s) on P-state wakeups.
_MAX_VALID_PCIE_MBS = 32000.0


class DirectNVMLReader:
    def __init__(self) -> None:
        self._lib = None
        self._handle = ctypes.c_void_p()
        self.gpu_name = "CPU / No NVIDIA GPU"
        self.power_cap_w = 0.0
        self.ok = False
        self._init()

    def _init(self) -> None:
        if os.name == "nt":
            candidates = [
                str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvml.dll"),
                "nvml.dll",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
            ]
        else:
            candidates = ["libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1", "libnvidia-ml.so"]
        lib = None
        for path in candidates:
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            return
        try:
            if lib.nvmlInit_v2() != 0:
                return
            get_h = lib.nvmlDeviceGetHandleByIndex_v2
            get_h.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            get_h.restype = ctypes.c_int
            if get_h(0, ctypes.byref(self._handle)) != 0:
                lib.nvmlShutdown()
                return

            lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            lib.nvmlDeviceGetName.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
            lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerUsage.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
            lib.nvmlDeviceGetPowerManagementLimit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetPowerManagementLimit.restype = ctypes.c_int
            lib.nvmlDeviceGetClockInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetClockInfo.restype = ctypes.c_int
            try:
                lib.nvmlDeviceGetFanSpeed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
                lib.nvmlDeviceGetFanSpeed.restype = ctypes.c_int
            except AttributeError:
                pass
            try:
                lib.nvmlDeviceGetPcieThroughput.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
                lib.nvmlDeviceGetPcieThroughput.restype = ctypes.c_int
            except AttributeError:
                pass

            name_buf = ctypes.create_string_buffer(96)
            if lib.nvmlDeviceGetName(self._handle, name_buf, 96) == 0:
                raw = name_buf.value.decode("utf-8", errors="ignore").strip()
                self.gpu_name = raw.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")

            lim = ctypes.c_uint(0)
            if lib.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(lim)) == 0 and lim.value > 0:
                self.power_cap_w = round(lim.value / 1000.0, 1)

            self._lib = lib
            self.ok = True
        except Exception:
            try:
                lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None
            self.ok = False

    def poll(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.gpu_name,
            "vram_used_mib": 0.0,
            "vram_free_mib": 0.0,
            "vram_total_mib": 0.0,
            "power_w": 0.0,
            "power_cap_w": self.power_cap_w,
            "temp_c": 0.0,
            "util_pct": 0.0,
            "mem_util_pct": 0.0,
            "clock_mhz": 0.0,
            "mem_clock_mhz": 0.0,
            "fan_pct": 0,
            "pcie_tx_mbs": 0.0,
            "pcie_rx_mbs": 0.0,
            "pcie_total_mbs": 0.0,
            "nvml_direct": self.ok,
        }
        if not self.ok or self._lib is None:
            return out

        lib = self._lib
        h = self._handle

        mem = _NvmlMemory()
        if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
            out["vram_used_mib"] = round(mem.used / (1024**2), 1)
            out["vram_free_mib"] = round(mem.free / (1024**2), 1)
            out["vram_total_mib"] = round(mem.total / (1024**2), 1)

        util = _NvmlUtilization()
        if lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0:
            out["util_pct"] = float(util.gpu)
            out["mem_util_pct"] = float(util.memory)

        temp = ctypes.c_uint(0)
        if lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp)) == 0:
            out["temp_c"] = float(temp.value)

        pwr = ctypes.c_uint(0)
        if lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(pwr)) == 0:
            out["power_w"] = round(pwr.value / 1000.0, 1)

        gclk = ctypes.c_uint(0)
        if lib.nvmlDeviceGetClockInfo(h, 0, ctypes.byref(gclk)) == 0:
            out["clock_mhz"] = float(gclk.value)

        mclk = ctypes.c_uint(0)
        if lib.nvmlDeviceGetClockInfo(h, 2, ctypes.byref(mclk)) == 0:
            out["mem_clock_mhz"] = float(mclk.value)

        try:
            fan = ctypes.c_uint(0)
            if lib.nvmlDeviceGetFanSpeed(h, ctypes.byref(fan)) == 0:
                out["fan_pct"] = int(fan.value)
        except Exception:
            pass

        try:
            tx = ctypes.c_uint(0)
            rx = ctypes.c_uint(0)
            tx_ok = lib.nvmlDeviceGetPcieThroughput(h, 0, ctypes.byref(tx)) == 0
            rx_ok = lib.nvmlDeviceGetPcieThroughput(h, 1, ctypes.byref(rx)) == 0
            tx_mbs = round(tx.value / 1024.0, 1) if tx_ok else 0.0
            rx_mbs = round(rx.value / 1024.0, 1) if rx_ok else 0.0
            # Drop physically impossible NVML counter wrap glitches
            if tx_mbs < 0.0 or tx_mbs > _MAX_VALID_PCIE_MBS:
                tx_mbs = 0.0
            if rx_mbs < 0.0 or rx_mbs > _MAX_VALID_PCIE_MBS:
                rx_mbs = 0.0
            out["pcie_tx_mbs"] = tx_mbs
            out["pcie_rx_mbs"] = rx_mbs
            out["pcie_total_mbs"] = round(tx_mbs + rx_mbs, 1)
        except Exception:
            pass

        return out

    def close(self) -> None:
        if self.ok and self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None
            self.ok = False
