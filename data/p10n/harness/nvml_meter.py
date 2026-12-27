"""NVML through ctypes (no pynvml dependency): sampled power, cumulative energy counter, clocks, throttle reasons.

Works in WSL2 (libnvidia-ml.so.1 from /usr/lib/wsl/lib) and on a Linux host such as a Kaggle T4.
"""
from __future__ import annotations

import ctypes
import threading
import time


class NVML:
    def __init__(self, index: int = 0):
        self.L = ctypes.CDLL("libnvidia-ml.so.1")
        r = self.L.nvmlInit_v2()
        if r != 0:
            raise RuntimeError(f"nvmlInit failed {r}")
        self.h = ctypes.c_void_p()
        r = self.L.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.h))
        if r != 0:
            raise RuntimeError(f"handle failed {r}")

    def name(self) -> str:
        buf = ctypes.create_string_buffer(96)
        self.L.nvmlDeviceGetName(self.h, buf, 96)
        return buf.value.decode()

    def energy_mj(self) -> int:
        e = ctypes.c_ulonglong()
        r = self.L.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(e))
        return int(e.value) if r == 0 else -1

    def power_mw(self) -> int:
        p = ctypes.c_uint()
        r = self.L.nvmlDeviceGetPowerUsage(self.h, ctypes.byref(p))
        return int(p.value) if r == 0 else -1

    def clock_sm(self) -> int:
        c = ctypes.c_uint()
        r = self.L.nvmlDeviceGetClockInfo(self.h, 1, ctypes.byref(c))  # NVML_CLOCK_SM = 1
        return int(c.value) if r == 0 else -1

    def temp(self) -> int:
        t = ctypes.c_uint()
        r = self.L.nvmlDeviceGetTemperature(self.h, 0, ctypes.byref(t))
        return int(t.value) if r == 0 else -1

    def reasons(self) -> int:
        v = ctypes.c_ulonglong()
        fn = getattr(self.L, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
            self.L.nvmlDeviceGetCurrentClocksThrottleReasons
        r = fn(self.h, ctypes.byref(v))
        return int(v.value) if r == 0 else -1


# Clock event reason bits that are not "idle" or "applications clocks setting"
NON_IDLE_THROTTLE = 0x8 | 0x20 | 0x40 | 0x80  # hw slowdown, sw thermal, hw thermal, power brake (0x4 sw power cap is logged, not excluded)


class PowerPoller:
    """Background thread polling nvmlDeviceGetPowerUsage at `hz` (0 = do not poll). Also logs clock/temp/reasons ~1 Hz."""

    def __init__(self, nv: NVML, hz: float):
        self.nv, self.hz = nv, hz
        self.samples: list[tuple[float, float]] = []
        self.aux: list[tuple[float, int, int, int]] = []
        self._stop = threading.Event()
        self._t = None

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        period = 1.0 / self.hz if self.hz > 0 else 1.0
        nxt = time.perf_counter()
        last_aux = 0.0
        while not self._stop.is_set():
            now = time.perf_counter()
            if self.hz > 0:
                p = self.nv.power_mw()
                self.samples.append((now, p / 1000.0))
            if now - last_aux >= 1.0:
                self.aux.append((now, self.nv.clock_sm(), self.nv.temp(), self.nv.reasons()))
                last_aux = now
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                self._stop.wait(d)
            else:
                nxt = time.perf_counter()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join()
        return self
