"""T4 polling control, square-wave part (amendment A9).

python control_t4.py OUT [--blocks 4] [--quick]
For each block, the arms S350, S50, S10, C0 are visited in a seeded random order. Each visit: 20 s pause (no load, no
polling), then window I (30 s idle), window K (four steps 2 s on / 3 s off, two steps 2 s on / 20 s off) and, for S350
and S50, window Q (square waves at 0.8 and 1.25 of 101 ms, two 9 s runs each). The energy counter is read at every
phase boundary and nowhere else. Writes OUT/visit_<b>_<arm>.npz (sampler) and OUT/control.json (schedule, intervals,
counter reads).
"""
import argparse, json, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ctr
pc = time.perf_counter_ns
ARMS = {"S350": ("s350", 0), "S50": ("paced", 50), "S10": ("paced", 10), "C0": ("none", 0)}
TU = 101.0


class FakeBurner:
    info = {"fake": True}
    def run(self, ms):
        t0 = pc(); time.sleep(ms / 1000.0); return t0, pc()


def spin_until(t):
    while pc() < t:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--blocks", type=int, default=4); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261227)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    q = 0.1 if a.quick else 1.0           # time scale for dry runs
    if os.environ.get("PT_FAKE_NVML"):
        b = FakeBurner()
    else:
        import squarewave as sw
        b = sw.Burner()

    def high(ms):
        iv, left = [], ms
        while left > 1e-6:
            c = min(200.0, left); iv.append(b.run(c)); left -= c
        return iv

    def sq(period_ms, total_s):
        iv, P = [], int(period_ms * 1e6); t_next = pc(); t_stop = t_next + int(total_s * 1e9)
        while t_next < t_stop:
            spin_until(t_next); iv.append(b.run(period_ms * 0.5)); t_next += P
        return iv

    rng = random.Random(a.seed)
    R = {"seed": a.seed, "blocks": a.blocks, "quick": a.quick, "burner": getattr(b, "info", {}), "visits": [],
         "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    J = os.path.join(a.out, "control.json")
    high(2000 * q); spin_until(pc() + int(2e9 * q))
    for blk in range(a.blocks):
        order = list(ARMS); rng.shuffle(order)
        for arm in order:
            mode, rate = ARMS[arm]
            spin_until(pc() + int(20e9 * q))                       # pause: no load, no polling
            path = os.path.join(a.out, f"visit_{blk}_{arm}.npz")
            cmd = [sys.executable, os.path.join(HERE, "control_sampler.py"), path, "--mode", mode]
            if rate:
                cmd += ["--rate", str(rate)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            time.sleep(1.5)
            V = {"block": blk, "arm": arm, "file": os.path.basename(path), "windows": {}}
            # I: idle
            c0 = ctr.read(); t0 = pc(); spin_until(t0 + int(30e9 * q)); c1 = ctr.read()
            V["windows"]["I"] = {"t0": t0, "t1": pc(), "ctr": [c0, c1]}
            # K: steps
            steps = []
            for i, off_s in enumerate([3, 3, 3, 3, 20, 20]):
                ca = ctr.read(); iv = high(2000 * q); cb = ctr.read()
                o0 = pc(); spin_until(o0 + int(off_s * 1e9 * q)); cc = ctr.read()
                steps.append({"on": [iv[0][0], iv[-1][1]], "off": [o0, pc()], "off_s": off_s,
                              "ctr_on": [ca, cb], "ctr_off": [cb, cc]})
            V["windows"]["K"] = steps
            # Q: square waves
            if arm in ("S350", "S50"):
                runs = []
                for f in (0.8, 1.25):
                    for r in range(2):
                        ca = ctr.read(); iv = sq(f * TU, 9 * q); cb = ctr.read()
                        runs.append({"f": f, "run": r, "iv": iv, "ctr": [ca, cb]})
                        spin_until(pc() + int(0.3e9 * q))
                V["windows"]["Q"] = runs
            time.sleep(1.0)
            p.stdin.write(b"\n"); p.stdin.flush(); p.stdin.close(); p.wait(timeout=120)
            R["visits"].append(V)
            with open(J, "w") as fh:
                json.dump(R, fh)
            print("block", blk, arm, "done", flush=True)
    R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(J, "w") as fh:
        json.dump(R, fh)
    print("control square done", flush=True)


if __name__ == "__main__":
    main()
