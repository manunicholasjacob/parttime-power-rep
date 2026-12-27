"""Amendment A4 laptop rerun: C2 (step test with jittered onsets), D (good practice with the pre-registered 8 delays
and the identified shift), written to OUT. python rerun_a4.py OUT --Tu 500 --shift-ms 59 --skip-ms 560"""
import argparse, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import squarewave as sw
import ctr
from run_square import Sampler, high, save_iv
pc = time.perf_counter_ns

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--Tu", type=float, required=True)
ap.add_argument("--shift-ms", type=float, required=True); ap.add_argument("--skip-ms", type=float, required=True)
ap.add_argument("--seed", type=int, default=20261225)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = random.Random(a.seed)
b = sw.Burner()
R = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "args": vars(a), "burner": b.info}
J = os.path.join(a.out, "rerun.json")
high(b, 2000); sw.spin_until(pc() + int(2e9))

# C2: 10 steps of 2 s, off 3 s + uniform(0, Tu) so onsets fall at different update phases
s = Sampler(os.path.join(a.out, "C2.npz")); steps = []
for _ in range(10):
    iv = high(b, 2000.0); steps.append((iv[0][0], iv[-1][1]))
    sw.spin_until(pc() + int((3.0 + rng.uniform(0, a.Tu / 1000.0)) * 1e9))
s.stop(); save_iv(os.path.join(a.out, "C2_iv.npz"), steps=steps)
R["C2_n"] = len(steps); json.dump(R, open(J, "w"), indent=1)

# D with delays forced on (coverage 0.21 < 0.9 under the identified fit)
D = {}
for Dms in (25.0, 100.0):
    s = Sampler(os.path.join(a.out, f"D{int(Dms)}.npz"))
    naive = []
    for _ in range(32):
        sw.spin_until(pc() + int(rng.uniform(0.5, 1.5) * 1e9)); naive.append(b.run(Dms))
    trials = []
    for _ in range(4):
        sw.spin_until(pc() + int(rng.uniform(0.0, 1.0) * 1e9))
        trials.append(sw.back_to_back(b, Dms, n=32, min_s=5, delays=8, delay_ms=a.Tu / 8.0))
    sw.spin_until(pc() + int(1.5e9))
    ref_lead = sw.back_to_back(b, Dms, min_s=a.skip_ms / 1000.0)
    c1 = ctr.read(); ref = sw.back_to_back(b, Dms, min_s=10); c2 = ctr.read()
    s.stop()
    save_iv(os.path.join(a.out, f"D{int(Dms)}_iv.npz"), naive=naive, ref=ref, ref_lead=ref_lead,
            ctr=[c1 or [0, -1], c2 or [0, -1]], **{f"trial{i}": t for i, t in enumerate(trials)})
    D[str(int(Dms))] = {"delays": 8, "delay_ms": a.Tu / 8.0, "n_per_trial": [len(t) for t in trials], "n_ref": len(ref)}
    R["D"] = D; json.dump(R, open(J, "w"), indent=1)
R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); json.dump(R, open(J, "w"), indent=1)
print("rerun done", flush=True)
