"""Two post hoc checks (amendment A8). python posthoc_checks.py   writes data/posthoc_checks.json

1. Simulated one-second logging with 1000 evenly spaced phases per window, beside the registered 200 random phases.
2. T4 session 2: the stage D and long-request results with the trace shift set to 0, beside the per-run fitted delay.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harness"))
import ptfit
from ptfit import StepHold
DATA = os.path.join(HERE, "..", "data"); T4 = os.path.join(DATA, "kaggle_parttime-power-t4-s2", "out")
out = {"one_second_logging_median_abs_err_pct": {}, "t4_shift": {}}

for tag, d in (("laptop", os.path.join(DATA, "laptop")), ("T4", T4)):
    R = json.load(open(os.path.join(d, "results.json")))["E"]
    for lab, M in json.load(open(os.path.join(d, "decode", "decode.json")))["models"].items():
        z = ptfit.load(os.path.join(d, "decode", f"E_{lab}.npz")); P = StepHold(z["t_ns"], z["pd_mw"]); err = {}
        for kind in ("reqs", "gp"):
            for r in M[kind]:
                a, b = r["tok_t"][0], r["tok_t"][-1]; ctr = r["ctr_last"][1] - r["ctr_first"][1]
                for ph in np.linspace(0, 1e9, 1000, endpoint=False):
                    q = np.arange(a + ph, b + 1, 1e9); q = q if len(q) else np.array([a + ph])
                    if q[-1] <= P.t_end:
                        err.setdefault("gp" if kind == "gp" else str(r["n_req"]), []).append(P.value_at(q).mean() * (b - a) * 1e-9 / ctr - 1)
        for n, e in err.items():
            reg = R[lab]["summary"]["by_n"][n]["smi1_phase_abs_err"]["median"]
            out["one_second_logging_median_abs_err_pct"][f"{tag} {lab} {n}"] = {"random_200": round(100 * reg, 1), "even_1000": round(100 * float(np.median(np.abs(e))), 1)}

R = json.load(open(os.path.join(T4, "results.json"))); skip = R["skip_ms"] * 1e6
for name, sh in (("fitted", R["shift_ms"]), ("zero", 0.0)):
    o = out["t4_shift"][name] = {"shift_ms": sh}
    for D in ("25", "100"):
        z = ptfit.load(os.path.join(T4, "square", f"D{D}.npz")); iv = np.load(os.path.join(T4, "square", f"D{D}_iv.npz")); S = StepHold(z["t_ns"], z["in_mw"], sh * 1e6)
        Er = (iv["ctr"][1][1] - iv["ctr"][0][1]) / len(iv["ref"]); g, keep = [], []
        for k in range(4):
            t = iv[f"trial{k}"]; q = t[t[:, 0] >= t[0, 0] + skip]
            g.append(np.mean([S.integral_mj(a, b) for a, b in q]) / Er - 1); keep.append(not ptfit.excluded(z, t[0, 0], t[-1, 1]))
        o[f"D{D}_all_trials_err_pct"] = round(100 * float(np.mean(g)), 2); o[f"D{D}_kept_err_pct"] = round(100 * float(np.mean(np.array(g)[keep])), 2)
    for lab, M in json.load(open(os.path.join(T4, "decode", "decode.json")))["models"].items():
        z = ptfit.load(os.path.join(T4, "decode", f"E_{lab}.npz")); S = StepHold(z["t_ns"], z["in_mw"], sh * 1e6); g = []
        for r in M["gp"]:
            t = np.array(r["tok_t"], float); k = t[t >= t[0] + skip]; g.append(S.integral_mj(k[0], t[-1]) / (len(k) - 1))
        c = np.median([(r["ctr_last"][1] - r["ctr_first"][1]) / (len(r["tok_t"]) - 1) for r in M["reqs"] if r["n_req"] == 1024])
        o[f"E3_{lab}_err_pct"] = round(100 * float(np.mean(g) / c - 1), 2)
json.dump(out, open(os.path.join(DATA, "posthoc_checks.json"), "w"), indent=1); print(json.dumps(out, indent=1))
