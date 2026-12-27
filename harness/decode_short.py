"""Amendment A4 stage G: the good-practice protocol applied to short decode requests. For each model and N in
(16, 64): 4 trials 0 to 1 s apart, each 40 back-to-back requests with 8 evenly spaced delays of Tu/8; the counter
is read only at the two ends of each trial (just before the first request, just after the last).
python decode_short.py OUT --server PATH --model LABEL=PATH [--model ...] --Tu 500"""
import argparse, json, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ctr
from run_square import Sampler
import decode_energy as de
pc = time.perf_counter_ns

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--server", required=True); ap.add_argument("--model", action="append", required=True)
ap.add_argument("--Tu", type=float, required=True); ap.add_argument("--seed", type=int, default=20261226)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = random.Random(a.seed)
R = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}
for spec in a.model:
    label, path = spec.split("=", 1)
    logf = open(os.path.join(a.out, f"server_{label}.log"), "w")
    srv = subprocess.Popen([a.server, "-m", path, "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(de.PORT),
                            "--host", "127.0.0.1"], stdout=logf, stderr=subprocess.STDOUT)
    try:
        de.wait_health(srv); de.complete(64)
        s = Sampler(os.path.join(a.out, f"G_{label}.npz")); M = {}
        for n in (16, 64):
            trials = []
            for _ in range(4):
                time.sleep(rng.uniform(0.0, 1.0))
                gap_at = {int(round(40 / 9 * (k + 1))) for k in range(8)}
                reqs = []
                c_start = ctr.read()
                for i in range(40):
                    if i in gap_at:
                        t_end = pc() + int(a.Tu / 8.0 * 1e6)
                        while pc() < t_end:
                            pass
                    reqs.append(de.complete(n, read_ctr=False))
                c_end = ctr.read()
                trials.append({"reqs": reqs, "ctr_start": c_start, "ctr_end": c_end})
            M[str(n)] = trials
        s.stop()
        R["models"][label] = M
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        logf.close()
    json.dump(R, open(os.path.join(a.out, "short.json"), "w"))
R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(R, open(os.path.join(a.out, "short.json"), "w")); print("short done", flush=True)
