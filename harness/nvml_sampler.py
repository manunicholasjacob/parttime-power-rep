"""High-rate NVML sampler, run as its own process.

Usage: python nvml_sampler.py OUT.npz [--gpu 0] [--energy-every 10]
Stops when stdin closes or a line arrives, then writes OUT.npz with columns:
  t_ns   perf_counter_ns at the midpoint of the reads of this loop
  dt_ns  duration of the reads of this loop
  pd_mw  nvmlDeviceGetPowerUsage (what nvidia-smi power.draw reports), mW
  in_mw  field 186 NVML_FI_DEV_POWER_INSTANT, mW (-1 if unsupported)
  e_mj   nvmlDeviceGetTotalEnergyConsumption, mJ, every Nth loop if --energy-every N > 0, else -1 (by default the counter is read only at block ends,
         amendment A2)
plus a JSON metadata string (driver, name, field return codes, slowdown reasons at start and end).
"""
import argparse, json, sys, threading, time
from array import array

import pynvml as N

pc = time.perf_counter_ns
FI_ENERGY, FI_AVG, FI_INST = 83, 185, 186


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--energy-every", type=int, default=0, help="0 = never read the counter in the loop (amendment A2)")
    ap.add_argument("--fast", action="store_true", help="amendment A5: one NVML call per loop (instant field), "
                    "power.draw only every 10th loop, to keep the polling interval under the exclusion limit")
    a = ap.parse_args()

    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(a.gpu)
    meta = {"driver": N.nvmlSystemGetDriverVersion(), "name": N.nvmlDeviceGetName(h)}
    meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in meta.items()}
    fv = N.nvmlDeviceGetFieldValues(h, [FI_ENERGY, FI_AVG, FI_INST])
    meta["fields_at_start"] = {str(f.fieldId): {"ret": f.nvmlReturn, "u": int(f.value.uiVal),
                                                "ull": int(f.value.ullVal)} for f in fv}
    inst_ok = fv[2].nvmlReturn == 0
    try:
        N.nvmlDeviceGetTotalEnergyConsumption(h)
        e_ok = True
    except N.NVMLError as e:
        e_ok = False
        meta["energy_error"] = str(e)

    def reasons():
        try:
            return int(N.nvmlDeviceGetCurrentClocksEventReasons(h))
        except Exception:
            try:
                return int(N.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            except Exception:
                return -1

    meta["reasons_start"] = reasons()
    meta["inst_supported"] = inst_ok
    meta["energy_supported"] = e_ok
    meta["fast"] = bool(a.fast)

    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()

    T, D, PD, IN, E = array("q"), array("q"), array("q"), array("q"), array("q")
    # slowdown reasons sampled every ~100 ms (thermal or power cap) for the exclusion rule
    R_t, R_v = array("q"), array("q")
    k = 0
    every = max(1, a.energy_every)
    last_r = 0
    getpu, getfv, gete = N.nvmlDeviceGetPowerUsage, N.nvmlDeviceGetFieldValues, N.nvmlDeviceGetTotalEnergyConsumption
    while not stop.is_set():
        t0 = pc()
        if a.fast and inst_ok:
            f = getfv(h, [FI_INST])[0]
            iv = int(f.value.uiVal) if f.nvmlReturn == 0 else -1
            pd = getpu(h) if k % 10 == 0 else -1
            ev = -1
            t1 = pc()
            T.append((t0 + t1) // 2); D.append(t1 - t0); PD.append(int(pd)); IN.append(iv); E.append(ev)
            if t1 - last_r > 100_000_000:
                R_t.append(t1); R_v.append(reasons()); last_r = t1
            k += 1
            continue
        pd = getpu(h)
        if inst_ok:
            f = getfv(h, [FI_INST])[0]
            iv = int(f.value.uiVal) if f.nvmlReturn == 0 else -1
        else:
            iv = -1
        ev = -1
        if e_ok and a.energy_every > 0 and k % every == 0:
            ev = int(gete(h))
        t1 = pc()
        T.append((t0 + t1) // 2); D.append(t1 - t0); PD.append(int(pd)); IN.append(iv); E.append(ev)
        if t1 - last_r > 100_000_000:
            R_t.append(t1); R_v.append(reasons()); last_r = t1
        k += 1

    meta["reasons_end"] = reasons()
    meta["n"] = len(T)
    import numpy as np
    np.savez_compressed(a.out, t_ns=np.frombuffer(T, dtype=np.int64), dt_ns=np.frombuffer(D, dtype=np.int64),
                        pd_mw=np.frombuffer(PD, dtype=np.int64), in_mw=np.frombuffer(IN, dtype=np.int64),
                        e_mj=np.frombuffer(E, dtype=np.int64), r_t=np.frombuffer(R_t, dtype=np.int64),
                        r_v=np.frombuffer(R_v, dtype=np.int64), meta=json.dumps(meta))
    N.nvmlShutdown()


if __name__ == "__main__":
    main()
