"""Rare energy-counter reads from the controlling process (amendment A2). Returns (perf_counter_ns, mJ) or None."""
import time
import os
try:
    if os.environ.get("PT_FAKE_NVML"):
        import fake_pynvml as _N
    else:
        import pynvml as _N
    _N.nvmlInit()
    _H = _N.nvmlDeviceGetHandleByIndex(0)
    try:
        _N.nvmlDeviceGetTotalEnergyConsumption(_H)
        OK = True
    except _N.NVMLError:
        OK = False
except Exception:
    OK = False


def read():
    if not OK:
        return None
    t0 = time.perf_counter_ns()
    e = int(_N.nvmlDeviceGetTotalEnergyConsumption(_H))
    t1 = time.perf_counter_ns()
    return [(t0 + t1) // 2, e]


def instant_mw():
    return int(_N.nvmlDeviceGetPowerUsage(_H))
