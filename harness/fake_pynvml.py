"""Minimal stand-in for pynvml, used only for dry runs of the control scripts on a machine whose GPU must not be
touched (PT_FAKE_NVML=1). Returns synthetic values with a 100 ms update period."""
import time, random
NVML_CLOCK_SM = 1
NVML_TEMPERATURE_GPU = 0
class NVMLError(Exception):
    pass
_t0 = time.perf_counter(); _e = [0.0, time.perf_counter()]
def _p():
    k = int((time.perf_counter() - _t0) / 0.1)
    random.seed(k); return 30000 + random.randint(0, 2000)
def nvmlInit(): pass
def nvmlShutdown(): pass
def nvmlDeviceGetHandleByIndex(i): return i
def nvmlSystemGetDriverVersion(): return "fake-0.0"
def nvmlDeviceGetName(h): return "Tesla T4 (fake)"
class _V:
    def __init__(s, v): s.uiVal = v; s.ullVal = v
class _F:
    def __init__(s, fid, v, ret=0): s.fieldId = fid; s.nvmlReturn = ret; s.value = _V(v)
def nvmlDeviceGetFieldValues(h, ids):
    return [_F(i, _p() if i == 186 else (0 if i == 185 else int(nvmlDeviceGetTotalEnergyConsumption(h)))) for i in ids]
def nvmlDeviceGetPowerUsage(h): return _p()
def nvmlDeviceGetTotalEnergyConsumption(h):
    now = time.perf_counter(); _e[0] += (now - _e[1]) * _p(); _e[1] = now
    return int(_e[0])
def nvmlDeviceGetClockInfo(h, c): return 585
def nvmlDeviceGetTemperature(h, s): return 60
def nvmlDeviceGetCurrentClocksEventReasons(h): return 0
