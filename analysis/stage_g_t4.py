"""Stage G (short requests, exploratory) for the second T4 session: adds the "G" block to that session's results.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import ptfit
d = os.path.join(HERE, "..", "data", "kaggle_parttime-power-t4-s2", "out"); P = os.path.join(d, "results.json")
R = json.load(open(P)); G = {}
for lab, M in json.load(open(os.path.join(d, "short", "short.json")))["models"].items():
    z = ptfit.load(os.path.join(d, "short", f"G_{lab}.npz")); S = ptfit.StepHold(z["t_ns"], z["in_mw"], shift_ns=R["shift_ms"] * 1e6)
    for n, trials in M.items():
        tok, blk = [], []
        for T in trials:
            t0 = T["reqs"][0]["tok_t"][0]; kept = [r["tok_t"] for r in T["reqs"] if r["tok_t"][0] >= t0 + R["skip_ms"] * 1e6]
            tok.append(sum(S.integral_mj(t[0], t[-1]) for t in kept) / sum(len(t) - 1 for t in kept))
            (ta, ea), (tb, eb) = T["ctr_start"], T["ctr_end"]; blk.append(round(S.integral_mj(ta, min(tb, S.t_end)) / (eb - ea) - 1, 4))
        G[f"{lab}_{n}"] = {"mean": float(np.mean(tok)), "cv": float(np.std(tok, ddof=1) / np.mean(tok)), "block": blk}
R["G"] = G; json.dump(R, open(P, "w"), indent=1, default=float); print(json.dumps(G))
