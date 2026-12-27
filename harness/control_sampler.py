"""Sampler for the T4 polling control (amendment A9), run as its own process.

python control_sampler.py OUT.npz --mode {s350,paced,none} [--rate HZ]
  s350  : the loop of nvml_sampler.py --fast (instant field every loop, power.draw every tenth loop), unpaced
  paced : the same loop body, paced to --rate Hz
  none  : no power polling
Every mode also logs SM clock, temperature and clock-event reasons once per second. Stops when stdin closes or a line
arrives. Columns as in nvml_sampler.py (t_ns, dt_ns, pd_mw, in_mw) plus h_t, h_sm, h_temp, h_r (housekeeping).
"""
import argparse, json, os, sys, threading, time
from array import array
if os.environ.get("PT_FAKE_NVML"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fake_pynvml as N
else:
    import pynvml as N

pc = time.perf_counter_ns
FI_INST = 186


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["s350", "paced", "none"], required=True)
    ap.add_argument("--rate", type=float, default=0.0)
    a = ap.parse_args()
    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(0)
    name = N.nvmlDeviceGetName(h); drv = N.nvmlSystemGetDriverVersion()
    meta = {"name": name.decode() if isinstance(name, bytes) else name,
            "driver": drv.decode() if isinstance(drv, bytes) else drv, "mode": a.mode, "rate": a.rate}

    def reasons():
        try:
            return int(N.nvmlDeviceGetCurrentClocksEventReasons(h))
        except Exception:
            try:
                return int(N.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            except Exception:
                return -1

    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()
    T, D, PD, IN = array("q"), array("q"), array("q"), array("q")
    HT, HS, HTM, HR = array("q"), array("q"), array("q"), array("q")
    getpu, getfv = N.nvmlDeviceGetPowerUsage, N.nvmlDeviceGetFieldValues
    k = 0
    period = int(1e9 / a.rate) if (a.mode == "paced" and a.rate > 0) else 0
    nxt = pc()
    last_h = 0
    while not stop.is_set():
        now = pc()
        if now - last_h >= 1_000_000_000:
            try:
                sm = int(N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)); tm = int(N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU))
            except Exception:
                sm, tm = -1, -1
            HT.append(now); HS.append(sm); HTM.append(tm); HR.append(reasons()); last_h = now
        if a.mode == "none":
            time.sleep(0.05)
            continue
        if period:
            while pc() < nxt:
                if stop.is_set():
                    break
                time.sleep(0.0002)
            nxt += period
        t0 = pc()
        f = getfv(h, [FI_INST])[0]
        iv = int(f.value.uiVal) if f.nvmlReturn == 0 else -1
        pd = getpu(h) if k % 10 == 0 else -1
        t1 = pc()
        T.append((t0 + t1) // 2); D.append(t1 - t0); PD.append(int(pd)); IN.append(iv)
        k += 1
    meta["n"] = len(T)
    import numpy as np
    f64 = lambda x: np.frombuffer(x, dtype=np.int64)
    np.savez_compressed(a.out, t_ns=f64(T), dt_ns=f64(D), pd_mw=f64(PD), in_mw=f64(IN), h_t=f64(HT), h_sm=f64(HS),
                        h_temp=f64(HTM), h_r=f64(HR), meta=json.dumps(meta))
    N.nvmlShutdown()


if __name__ == "__main__":
    main()
