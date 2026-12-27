"""Stage E of PREREG.md: batch-1 LLM decode through llama-server with per-token arrival times, under the sampler.

python decode_energy.py OUTDIR --server PATH/llama-server --model LABEL=PATH [--model ...] [--quick]
"""
import argparse, hashlib, http.client, json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_square import Sampler
import ctr

pc = time.perf_counter_ns
PORT = 8089
PROMPT = "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle."
LENGTHS = (16, 64, 256, 1024)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def wait_health(proc, timeout=300):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited")
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            c.request("GET", "/health"); r = c.getresponse(); body = r.read()
            if r.status == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server not healthy")


def complete(n, read_ctr=True):
    body = json.dumps({"prompt": PROMPT, "n_predict": n, "stream": True, "ignore_eos": True, "temperature": 0.0,
                       "top_k": 1, "cache_prompt": False, "seed": 1})
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    t_req = pc()
    c.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    times, final = [], None
    c_first = None
    while True:
        line = r.fp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        t = pc()
        ev = json.loads(line[5:])
        if ev.get("stop"):
            final = ev
            if ev.get("content"):
                times.append(t)
            break
        times.append(t)
        if len(times) == 1 and read_ctr:
            c_first = ctr.read()     # counter read at the first token only (amendment A2)
    c_last = ctr.read() if read_ctr else None   # and after the last token
    c.close()
    tim = (final or {}).get("timings", {})
    return {"n_req": n, "t_req": t_req, "tok_t": times, "timings": tim, "ctr_first": c_first, "ctr_last": c_last,
            "predicted_n": tim.get("predicted_n"), "predicted_ms": tim.get("predicted_ms")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", action="append", required=True, help="LABEL=PATH")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261224)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    R = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prompt": PROMPT, "models": {}}
    J = os.path.join(a.out, "decode.json")
    for spec in a.model:
        label, path = spec.split("=", 1)
        M = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}
        R["models"][label] = M
        logf = open(os.path.join(a.out, f"server_{label}.log"), "w")
        srv = subprocess.Popen([a.server, "-m", path, "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(PORT),
                                "--host", "127.0.0.1"], stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_health(srv)
            warm = complete(64)
            rate = (warm["predicted_n"] or 64) / max(warm["predicted_ms"] or 1000, 1) * 1000.0
            M["warm_tok_s"] = rate
            n_gp = int(min(3500, max(1024, 6.0 * rate)))
            if a.quick:
                plan, n_gp, ngp = [16, 64], 128, 2
            else:
                plan = [n for n in LENGTHS for _ in range(a.reps)]
                ngp = 4
            rng.shuffle(plan)
            s = Sampler(os.path.join(a.out, f"E_{label}.npz"))
            reqs = []
            for n in plan:
                time.sleep(rng.uniform(1.0, 2.0))
                reqs.append(complete(n))
            gp = []
            for _ in range(ngp):
                time.sleep(rng.uniform(0.0, 1.0))
                gp.append(complete(n_gp))
            s.stop()
            M.update({"plan": plan, "n_gp": n_gp, "reqs": reqs, "gp": gp})
            print(label, "rate %.1f tok/s" % rate, "n_gp", n_gp, flush=True)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except Exception:
                srv.kill()
            logf.close()
        with open(J, "w") as f:
            json.dump(R, f)
    R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(J, "w") as f:
        json.dump(R, f)
    print("decode done", flush=True)


if __name__ == "__main__":
    main()
