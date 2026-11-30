"""Nonblocking Windows commit telemetry for WDDM-backed optional GPU caches.

One owned helper under WSL; no subprocess or host bridge in a layer/token loop.
Closing the helper's stdin (including parent death) ends its C# watch loop.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import threading
import time

MiB = 1024**2
_ACTIVE = None

_WATCH = r'''
Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
public class QuintCommitWatch {
 [StructLayout(LayoutKind.Sequential)] struct Memory {
  public uint length, load;
  public ulong total, available, commitLimit, commitAvailable, virtualTotal, virtualAvailable, extended;
 }
 [DllImport("kernel32.dll", SetLastError=true)] static extern bool GlobalMemoryStatusEx(ref Memory m);
 public static void Run() {
  Console.OutputEncoding = new UTF8Encoding(false);
  var stop = Task.Run(() => Console.ReadLine());
  while (!stop.IsCompleted) {
   var m = new Memory(); m.length = (uint)Marshal.SizeOf(typeof(Memory));
   if (GlobalMemoryStatusEx(ref m)) {
    Console.WriteLine("{\"commit_available\":" + m.commitAvailable + ",\"available\":" + m.available + "}");
    Console.Out.Flush();
   }
   Thread.Sleep(500);
  }
 }
}
'@
[QuintCommitWatch]::Run()
'''


class HostCommitMonitor:
    def __init__(self):
        self.sample = None
        self.sampled_at = 0.0
        self.error = None
        self._stop = threading.Event()
        self._process = None
        self._thread = None
        self._cache_budgets = {}
        self._sample_lock = threading.Lock()
        self._sequence = 0

    def start(self):
        from .host_memory_pool import is_wsl
        if os.name == 'nt':
            self._thread = threading.Thread(target=self._native, daemon=True, name='quint-host-commit')
        elif is_wsl():
            program = shutil.which('powershell.exe')
            if program is None:
                return self
            code = base64.b64encode(_WATCH.encode('utf-16le')).decode('ascii')
            self._process = subprocess.Popen([program, '-NoProfile', '-NonInteractive',
                '-WindowStyle', 'Hidden', '-EncodedCommand', code], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8')
            self._thread = threading.Thread(target=self._read, daemon=True, name='quint-host-commit')
        if self._thread is not None:
            self._thread.start()
        return self

    def _accept(self, value):
        with self._sample_lock:
            self.sample = {'commit_available': int(value['commit_available']), 'available': int(value['available'])}
            self.sampled_at = time.monotonic()
            self._sequence += 1

    def _native(self):
        from .host_memory_pool import _windows_memory
        while not self._stop.is_set():
            try:
                self._accept(_windows_memory())
            except Exception as exc:
                self.error = str(exc)
            self._stop.wait(0.5)

    def _read(self):
        try:
            for line in self._process.stdout:
                if self._stop.is_set():
                    break
                try:
                    self._accept(json.loads(line.lstrip('\ufeff')))
                except (ValueError, KeyError, TypeError):
                    continue
        except (OSError, ValueError) as exc:
            self.error = str(exc)

    def snapshot(self):
        with self._sample_lock:
            if self.sample is None or time.monotonic() - self.sampled_at > 3.0:
                return None
            return {**self.sample, 'sampled_at': self.sampled_at, 'sequence': self._sequence, 'age_s': time.monotonic() - self.sampled_at}

    def close(self):
        self._stop.set()
        if self._process is not None:
            try:
                self._process.stdin.close()  # EOF completes Console.ReadLine.
            except (OSError, ValueError):
                pass
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                self._process.wait(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=3)


def attach_monitor(engine):
    global _ACTIVE
    monitor = HostCommitMonitor()
    try:
        monitor.start()
    except (OSError, ValueError) as exc:
        monitor.error = str(exc)
    engine._host_commit_monitor = _ACTIVE = monitor


def detach_monitor(engine):
    global _ACTIVE
    monitor = getattr(engine, '_host_commit_monitor', None)
    if monitor is not None:
        if _ACTIVE is monitor:
            _ACTIVE = None
        monitor.close()
        engine._host_commit_monitor = None


def optional_gpu_cache_budget(current_bytes, maximum_bytes, *, reserve_bytes=512*MiB, owner=None):
    """Trade cache retention for host commit, never model work or precision."""
    snapshot = _ACTIVE.snapshot() if _ACTIVE is not None else None
    if snapshot is None:
        return int(maximum_bytes), None
    headroom = int(snapshot['commit_available'])
    key = id(owner)
    previous = _ACTIVE._cache_budgets.get(key)
    sample_id = snapshot.get('sequence', snapshot['sampled_at'])
    if previous is None or previous[0] != sample_id:
        # One measurement yields one absolute allowance. Reapplying the same
        # stale deficit at every layer would evict it dozens of times before
        # Windows reports the memory already returned by the first eviction.
        previous = (sample_id, int(current_bytes) + headroom - int(reserve_bytes))
        _ACTIVE._cache_budgets[key] = previous
    limit = max(0, min(int(maximum_bytes), previous[1]))
    return limit, headroom
