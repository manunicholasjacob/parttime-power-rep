"""Stages A to D of PREREG.md (update period, averaging window, step response, good practice on short kernels).

python run_square.py OUTDIR [--runs 32] [--ptx path] [--quick]
Writes OUTDIR/<stage>.npz (sampler trace) and OUTDIR/<stage>_iv.npz (kernel intervals), and OUTDIR/square.json.
"""
import argparse, json, os, random, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import squarewave as sw
import ptfit
import ctr

pc = time.perf_counter_ns
CHUNK_MS = 200.0     # long high states are split into kernels of at most this length (Windows TDR is 2 s)


def high(b, ms):
    iv = []
    left = ms
    while left > 1e-6:
        c = min(CHUNK_MS, left)
        iv.append(b.run(c))
        left -= c
    return iv


class Sampler:
    def __init__(self, path):
        self.path = path
        extra = os.environ.get("PT_SAMPLER_ARGS", "").split()
        self.p = subprocess.Popen([sys.executable, os.path.join(HERE, "nvml_sampler.py"), path] + extra,
                                  stdin=subprocess.PIPE)
        time.sleep(1.5)

    def stop(self, tail_s=1.5):
        time.sleep(tail_s)
        self.p.stdin.write(b"\n"); self.p.stdin.flush(); self.p.stdin.close()
        self.p.wait(timeout=120)
        return ptfit.load(self.path)


def save_iv(path, **arrays):
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.int64) for k, v in arrays.items()})


def reading_cols(tr):
    cols = {"pd": tr["pd_mw"]}
    if tr["meta"].get("inst_supported"):
        cols["inst"] = tr["in_mw"]
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--runs", type=int, default=32)
    ap.add_argument("--ptx", default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny version of every stage")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--stage-f", action="store_true", help="exploratory counter read-rate stage (off since amendment A3)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    b = sw.Burner(ptx_path=a.ptx)
    R = {"burner": b.info, "ptx": b.ptx_used, "seed": a.seed, "runs": a.runs, "quick": a.quick,
         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    J = os.path.join(a.out, "square.json")

    def dump():
        with open(J, "w") as f:
            json.dump(R, f, indent=1)

    # warm-up so the first stage does not start from the deepest idle state
    high(b, 2000)
    sw.spin_until(pc() + int(2e9))

    # ---- A: update period
    dur = 3 if a.quick else 10
    s = Sampler(os.path.join(a.out, "A1.npz")); iv1 = sw.square_wave(b, 20.0, 0.5, dur); tr1 = s.stop()
    s = Sampler(os.path.join(a.out, "A2.npz")); iv2 = sw.telegraph(b, dur, seed=a.seed); tr2 = s.stop()
    save_iv(os.path.join(a.out, "A1_iv.npz"), iv=iv1); save_iv(os.path.join(a.out, "A2_iv.npz"), iv=iv2)
    R["meta"] = tr1["meta"]
    R["poll_ms_median"] = float(np.median(np.diff(tr1["t_ns"])) / 1e6)
    A = {}
    for name, col in reading_cols(tr1).items():
        u1, _ = ptfit.changes(tr1["t_ns"], col)
        u2, _ = ptfit.changes(tr2["t_ns"], reading_cols(tr2)[name])
        A[name] = {"A1_ms": ptfit.update_period_ms(u1), "A2_ms": ptfit.update_period_ms(u2)}
    R["A"] = A
    prim = "inst" if "inst" in A else "pd"
    t1, t2 = A[prim]["A1_ms"], A[prim]["A2_ms"]
    Tu = t2 if (np.isfinite(t2) and (not np.isfinite(t1) or abs(t1 - t2) > 0.2 * t2)) else t1
    Tu = float(round(Tu))
    R["Tu_ms"] = Tu; R["Tu_reading"] = prim
    dump()
    print("A:", json.dumps(A), "Tu", Tu, flush=True)

    # ---- B: averaging window
    fracs = [2 / 3, 3 / 4, 4 / 5, 6 / 5, 5 / 4, 4 / 3]
    nruns = 2 if a.quick else a.runs
    runlen = 3 if a.quick else 9
    Wg = np.unique(np.concatenate([np.arange(1, 2 * Tu, 0.5), np.arange(2 * Tu, 1500, 10)]))
    dg = np.arange(0, max(Tu, 150.0), 0.5)
    B = []
    for fi, f in enumerate(fracs):
        s = Sampler(os.path.join(a.out, f"B{fi}.npz"))
        runs = []
        for r in range(nruns):
            runs.append(sw.square_wave(b, f * Tu, 0.5, runlen))
            sw.spin_until(pc() + int(0.3e9))
        tr = s.stop()
        save_iv(os.path.join(a.out, f"B{fi}_iv.npz"),
                **{f"run{r}": iv for r, iv in enumerate(runs)})
        quick = {}
        allv = sorted(x for rr in runs for x in rr)
        for name, col in reading_cols(tr).items():
            fits = []
            for r, iv in enumerate(runs[:2]):
                t0 = iv[0][0] + int(1e9); t1 = iv[-1][1]
                u, v = ptfit.changes(tr["t_ns"], col)
                m = (u >= t0) & (u <= t1)
                if m.sum() >= 5:
                    fits.append(ptfit.fit_window(u[m], v[m], allv, Wg, dg, refine=False))
            quick[name] = fits
        B.append({"f": f, "period_ms": f * Tu, "quick": quick})
        R["B"] = B; dump()
        print("B f=%.3f" % f, {k: [(round(x["W_ms"], 1), round(x["d_ms"], 1)) for x in v] for k, v in quick.items()},
              flush=True)
    Ws = [x["W_ms"] for e in B for x in e["quick"].get(prim, [])]
    ds = [x["d_ms"] for e in B for x in e["quick"].get(prim, [])]
    W = float(np.median(Ws)) if Ws else float("nan")
    d = float(np.median(ds)) if ds else 0.0
    cov = min(W / Tu, 1.0) if np.isfinite(W) else float("nan")
    R["quick_W_ms"], R["quick_d_ms"], R["quick_coverage"] = W, d, cov
    dump()

    # ---- C: step response
    cycles = 2 if a.quick else 5
    s = Sampler(os.path.join(a.out, "C.npz"))
    steps = []
    for _ in range(cycles):
        iv = high(b, 3000.0)
        steps.append((iv[0][0], iv[-1][1]))
        sw.spin_until(pc() + int(3e9))
    tr = s.stop()
    save_iv(os.path.join(a.out, "C_iv.npz"), steps=steps)
    R["C"] = {name: ptfit.rise_times(tr["t_ns"], col, [x[0] for x in steps], [x[1] for x in steps])
              for name, col in reading_cols(tr).items()}
    dump()
    rise_ms = np.nanmedian([x.get("t90_ms", np.nan) for x in R["C"][prim]]) if R["C"][prim] else Tu
    R["rise90_ms"] = float(rise_ms)

    # ---- D: good practice on short kernels
    D = {}
    for Dms in (25.0, 100.0):
        s = Sampler(os.path.join(a.out, f"D{int(Dms)}.npz"))
        naive = []
        for _ in range(4 if a.quick else 32):
            sw.spin_until(pc() + int(rng.uniform(0.5, 1.5) * 1e9))
            naive.append(b.run(Dms))
        trials = []
        delays = 8 if (np.isfinite(cov) and cov < 0.9) else 0
        for _ in range(2 if a.quick else 4):
            sw.spin_until(pc() + int(rng.uniform(0.0, 1.0) * 1e9))
            trials.append(sw.back_to_back(b, Dms, n=32, min_s=(1 if a.quick else 5), delays=delays,
                                          delay_ms=Tu / 8.0))
        sw.spin_until(pc() + int(1.5e9))
        # reference block: a lead-in of max(Tu, rise) is run first and dropped; the counter is read only at the
        # two ends of the kept part (amendment A2)
        skip_s = max(Tu, R["rise90_ms"] if np.isfinite(R["rise90_ms"]) else 0.0) / 1000.0
        ref_lead = sw.back_to_back(b, Dms, min_s=skip_s)
        c1 = ctr.read()
        ref = sw.back_to_back(b, Dms, min_s=(2 if a.quick else 10))
        c2 = ctr.read()
        tr = s.stop()
        save_iv(os.path.join(a.out, f"D{int(Dms)}_iv.npz"), naive=naive, ref=ref, ref_lead=ref_lead,
                ctr=[c1 or [0, -1], c2 or [0, -1]],
                **{f"trial{i}": t for i, t in enumerate(trials)})
        D[str(int(Dms))] = {"delays": delays, "delay_ms": Tu / 8.0, "n_naive": len(naive),
                            "n_per_trial": [len(t) for t in trials], "n_ref": len(ref), "skip_s": skip_s,
                            "ctr": [c1, c2]}
        R["D"] = D; dump()
        print("D", Dms, D[str(int(Dms))], flush=True)

    # ---- F (exploratory, amendment A2): does reading the energy counter change it?
    if ctr.OK and a.stage_f:
        F = []
        s = Sampler(os.path.join(a.out, "F.npz"))
        seg_s = 2 if a.quick else 6
        for state in ("idle", "load"):
            for rate in (0, 1, 2, 5, 10, 50, 0):
                sw.spin_until(pc() + int(2e9))
                reads = [ctr.read()]
                t0 = pc(); t_end = t0 + int(seg_s * 1e9); nxt = t0 + (int(1e9 / rate) if rate else t_end + 1)
                iv = []
                while pc() < t_end:
                    if state == "load":
                        iv.append(b.run(20.0))
                    if rate and pc() >= nxt:
                        reads.append(ctr.read()); nxt += int(1e9 / rate)
                reads.append(ctr.read())
                F.append({"state": state, "rate_hz": rate, "reads": reads, "n_kernels": len(iv),
                          "t0": t0, "t1": pc()})
        s.stop()
        R["F"] = F; dump()
        print("F done", flush=True)

    R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("square stages done", flush=True)


if __name__ == "__main__":
    main()
