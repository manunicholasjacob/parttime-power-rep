"""T4 polling control, decode part (amendment A9).

python control_decode.py OUT --server PATH --model PATH [--quick]
Arms S350 and S50, three blocks each, in a seeded alternating order; each visit: 20 s pause (no load, no polling),
then six 16-token, three 64-token and one 1024-token request in seeded random order, 1 to 2 s apart, counter read at the
first and last token (decode_energy.complete). Writes OUT/dvisit_<b>_<arm>.npz and OUT/control_decode.json.
"""
import argparse, json, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import decode_energy as de
ARMS = {"S350": ("s350", 0), "S50": ("paced", 50)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed); q = 0.1 if a.quick else 1.0
    R = {"seed": a.seed, "visits": [], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    logf = open(os.path.join(a.out, "server.log"), "w")
    srv = subprocess.Popen([a.server, "-m", a.model, "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(de.PORT),
                            "--host", "127.0.0.1"], stdout=logf, stderr=subprocess.STDOUT)
    try:
        de.wait_health(srv)
        de.complete(64)
        R["sha256"] = de.sha256(a.model)
        for blk in range(a.blocks):
            order = list(ARMS)
            if rng.random() < 0.5:
                order.reverse()
            for arm in order:
                mode, rate = ARMS[arm]
                time.sleep(20 * q)
                path = os.path.join(a.out, f"dvisit_{blk}_{arm}.npz")
                cmd = [sys.executable, os.path.join(HERE, "control_sampler.py"), path, "--mode", mode]
                if rate:
                    cmd += ["--rate", str(rate)]
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE); time.sleep(1.5)
                plan = [16] * 6 + [64] * 3 + [1024]
                rng.shuffle(plan)
                reqs = []
                for n in plan:
                    time.sleep(rng.uniform(1.0, 2.0) * q)
                    reqs.append(de.complete(n if not a.quick else min(n, 64)))
                time.sleep(1.0)
                p.stdin.write(b"\n"); p.stdin.flush(); p.stdin.close(); p.wait(timeout=120)
                R["visits"].append({"block": blk, "arm": arm, "file": os.path.basename(path), "reqs": reqs})
                with open(os.path.join(a.out, "control_decode.json"), "w") as fh:
                    json.dump(R, fh)
                print("decode block", blk, arm, "done", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
        logf.close()
    R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(a.out, "control_decode.json"), "w") as fh:
        json.dump(R, fh)
    print("control decode done", flush=True)


if __name__ == "__main__":
    main()
