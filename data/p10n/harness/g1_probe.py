"""G1: NVML telemetry probes (PREREG section 4, arm G1).

(a) update periods of sampled power and of the energy counter (poll both ~1 kHz, idle then steady load)
(b) polling effect: idle windows with power polled at 0/1/10/100/1000 Hz, counter read only at the ends
(c) square wave: 50% duty matmul bursts at several periods, random phase, versus steady busy/idle references
Writes JSONL records to --out.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

sys.path.insert(0, os.path.dirname(__file__))
from common import append_jsonl  # noqa: E402
from nvml_meter import NVML, PowerPoller  # noqa: E402


def matmul_session(n: int):
    a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [n, n])
    b = helper.make_tensor_value_info("B", TensorProto.FLOAT, [n, n])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [n, n])
    nodes = [helper.make_node("MatMul", ["A", "B"], ["T1"]), helper.make_node("MatMul", ["T1", "B"], ["Y"])]
    g = helper.make_graph(nodes, "mm", [a, b], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    so = ort.SessionOptions()
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CUDAExecutionProvider"])
    sess.disable_fallback()
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA provider not active: {sess.get_providers()}")
    io = sess.io_binding()
    A = ort.OrtValue.ortvalue_from_numpy(np.random.rand(n, n).astype(np.float32), "cuda", 0)
    B = ort.OrtValue.ortvalue_from_numpy(np.random.rand(n, n).astype(np.float32), "cuda", 0)
    io.bind_ortvalue_input("A", A)
    io.bind_ortvalue_input("B", B)
    io.bind_output("Y", "cuda")

    def step():
        sess.run_with_iobinding(io)
    for _ in range(20):
        step()
    return step


def busy_for(step, seconds):
    end = time.perf_counter() + seconds
    k = 0
    while time.perf_counter() < end:
        step()
        k += 1
    return k


def probe_update_periods(nv, step, out):
    for phase in ("idle", "load"):
        stop = threading.Event()
        if phase == "load":
            th = threading.Thread(target=lambda: [step() for _ in iter(lambda: stop.is_set(), True)], daemon=True)
            th.start()
            time.sleep(2.0)
        t_end = time.perf_counter() + 10.0
        pw, en = [], []
        while time.perf_counter() < t_end:
            t = time.perf_counter()
            pw.append((t, nv.power_mw()))
            en.append((t, nv.energy_mj()))
            time.sleep(0.001)
        stop.set()
        if phase == "load":
            th.join()

        def change_intervals(series):
            ts = [series[i][0] for i in range(1, len(series)) if series[i][1] != series[i - 1][1]]
            d = np.diff(ts) if len(ts) > 2 else np.array([np.nan])
            return float(np.median(d)), float(np.percentile(d, 10)), float(np.percentile(d, 90)), len(ts)
        p_med, p10, p90, pn = change_intervals(pw)
        e_med, e10, e90, en_n = change_intervals(en)
        span = pw[-1][0] - pw[0][0]
        e_mean_w = (en[-1][1] - en[0][1]) / 1000.0 / (en[-1][0] - en[0][0])
        append_jsonl(out, {"arm": "G1a", "phase": phase, "polls": len(pw), "span_s": span,
                           "power_change_med_s": p_med, "power_change_p10_s": p10, "power_change_p90_s": p90,
                           "power_changes": pn, "energy_change_med_s": e_med, "energy_change_p10_s": e10,
                           "energy_change_p90_s": e90, "energy_changes": en_n,
                           "mean_power_samples_w": float(np.mean([p for _, p in pw])) / 1000.0,
                           "mean_power_counter_w": e_mean_w})
        time.sleep(5.0)


def window(nv, seconds, hz, work=None):
    """Run `work(t0)` (or idle) for `seconds` with power polled at hz; return counter and sample estimates."""
    poll = PowerPoller(nv, hz).start()
    time.sleep(0.3)
    e0, t0 = nv.energy_mj(), time.perf_counter()
    extra = None
    if work:
        extra = work(t0, seconds)
    else:
        time.sleep(seconds)
    t1, e1 = time.perf_counter(), nv.energy_mj()
    time.sleep(0.2)
    poll.stop()
    s = [p for t, p in poll.samples if t0 <= t <= t1]
    hz1 = [p for t, p in poll.samples if t0 <= t <= t1]
    return {"counter_w": (e1 - e0) / 1000.0 / (t1 - t0), "span_s": t1 - t0,
            "samples_w": float(np.mean(s)) if s else float("nan"), "n_samples": len(s),
            "reasons": sorted({a[3] for a in poll.aux}), "clock_sm": [a[1] for a in poll.aux],
            "temp": [a[2] for a in poll.aux], **(extra or {})}


def counter_rate_window(nv, step, seconds, hz, load):
    """G1d: read ONLY the energy counter, at `hz` (0 = window ends only), idle or under steady load."""
    stop = threading.Event()
    th = None
    if load:
        th = threading.Thread(target=lambda: [step() for _ in iter(lambda: stop.is_set(), True)], daemon=True)
        th.start()
        time.sleep(2.0)
    e0, t0 = nv.energy_mj(), time.perf_counter()
    reads = 0
    if hz > 0:
        period = 1.0 / hz
        nxt = t0
        while time.perf_counter() - t0 < seconds:
            nv.energy_mj()
            reads += 1
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
    else:
        time.sleep(seconds)
    t1, e1 = time.perf_counter(), nv.energy_mj()
    stop.set()
    if th:
        th.join()
    return {"counter_w": (e1 - e0) / 1000.0 / (t1 - t0), "span_s": t1 - t0, "reads": reads,
            "clock_sm": nv.clock_sm(), "temp": nv.temp()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--poll-reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    try:
        ort.preload_dlls()
    except Exception:  # noqa: BLE001
        pass
    rng = random.Random(a.seed)
    nv = NVML()
    step = matmul_session(1024)
    append_jsonl(a.out, {"arm": "G1meta", "gpu": nv.name(), "ort": ort.__version__, "t": time.time(),
                         "providers": ["CUDAExecutionProvider"]})

    probe_update_periods(nv, step, a.out)

    # (d) counter read-rate effect (PREREG amendment A2): counter only, idle and steady load
    dur_d = 6 if a.quick else 20
    cells_d = [(hz, load, k) for k in range(a.poll_reps) for hz in (0, 1, 10, 100, 1000) for load in (False, True)]
    rng.shuffle(cells_d)
    for hz, load, k in cells_d:
        res = counter_rate_window(nv, step, dur_d, hz, load)
        append_jsonl(a.out, {"arm": "G1d", "counter_hz": hz, "load": load, "rep": k, **res})
        time.sleep(3)

    # (b) polling effect on idle counter energy
    rates = [0, 1, 10, 100, 1000]
    dur_b = 10 if a.quick else 60
    order = [(r, k) for k in range(a.poll_reps) for r in rates]
    rng.shuffle(order)
    for r, k in order:
        res = window(nv, dur_b, r)
        append_jsonl(a.out, {"arm": "G1b", "poll_hz": r, "rep": k, **res})
        time.sleep(3)

    # (c) square wave with steady references in the same session
    dur_c = 6 if a.quick else 20
    periods = [10, 20, 50, 100, 200, 500, 1000, 2000]

    def steady(t0, sec):
        busy_for(step, sec)

    def make_square(period_ms, phase):
        def work(t0, sec):
            half = period_ms / 2000.0
            time.sleep(phase * period_ms / 1000.0)
            end = t0 + sec
            busy = 0.0
            while time.perf_counter() < end:
                b0 = time.perf_counter()
                busy_for(step, min(half, max(0.0, end - b0)))
                busy += time.perf_counter() - b0
                rem = end - time.perf_counter()
                if rem <= 0:
                    break
                time.sleep(min(half, rem))
            return {"busy_frac": busy / (time.perf_counter() - t0)}
        return work
    cells = [(p, k) for k in range(a.reps) for p in periods]
    rng.shuffle(cells)
    for idx, (p, k) in enumerate(cells):
        if idx % 8 == 0:
            for lab, w in (("busy", steady), ("idle", None)):
                res = window(nv, dur_c, 10, w)
                append_jsonl(a.out, {"arm": "G1c_ref", "ref": lab, "block": idx // 8, **res})
                time.sleep(2)
        ph = rng.random()
        res = window(nv, dur_c, 10, make_square(p, ph))
        append_jsonl(a.out, {"arm": "G1c", "period_ms": p, "rep": k, "phase": ph, "block": idx // 8, **res})
        time.sleep(2)


if __name__ == "__main__":
    main()
