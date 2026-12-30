"""CPU, RAM and NVIDIA GPU load, read straight from Windows and the graphics driver."""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes


class _Memory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("load", wintypes.DWORD),
                *[(n, ctypes.c_ulonglong) for n in ("total", "avail", "pt", "pa", "vt", "va", "ve")]]


class _GpuMemory(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("total", "free", "used")]


class _GpuLoad(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Device:
    """``rows`` holds the latest [(label, text)]; a thread refreshes it every second."""

    def __init__(self):
        self.rows, self.gpu, self.last = [], None, None
        try:
            self.nv = ctypes.CDLL("nvml.dll")
            handle = ctypes.c_void_p()
            if self.nv.nvmlInit_v2() == 0 and self.nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0:
                self.gpu = handle
        except (OSError, AttributeError):
            pass  # no NVIDIA driver: CPU and RAM are still shown
        self.read()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(1)
            self.rows = self.read()

    def cpu(self):
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
        now, old = (idle.value, kernel.value + user.value), self.last  # kernel time includes idle time
        self.last = now
        if old is None or now[1] == old[1]:
            return None
        return 100 * (1 - (now[0] - old[0]) / (now[1] - old[1]))

    def read(self):
        rows, cpu = [], self.cpu()
        if cpu is not None:
            rows.append(("CPU", f"{cpu:.0f}%"))
        m = _Memory(ctypes.sizeof(_Memory))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            rows.append(("RAM", f"{m.load}% {(m.total - m.avail) / 2**30:.1f}G"))
        if self.gpu:
            load, mem, temp = _GpuLoad(), _GpuMemory(), ctypes.c_uint()
            if self.nv.nvmlDeviceGetUtilizationRates(self.gpu, ctypes.byref(load)) == 0:
                rows.append(("GPU", f"{load.gpu}%"))
            if self.nv.nvmlDeviceGetMemoryInfo(self.gpu, ctypes.byref(mem)) == 0:
                rows.append(("VRAM", f"{100 * mem.used / mem.total:.0f}% {mem.used / 2**30:.1f}G"))
            if self.nv.nvmlDeviceGetTemperature(self.gpu, 0, ctypes.byref(temp)) == 0:
                rows.append(("GPU temp", f"{temp.value} C"))
        return rows
