"""Apply the registered polling and thermal exclusions to the bounded stage B fits stored in results.json and
recompute the summaries (A4 fit). python b_exclusion.py DEVICE_DIR [--pascal]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refit
BITS = 0x8 | 0x20 | 0x40 | 0x80
d = sys.argv[1]; lim = 2.0 if "--pascal" in sys.argv else 5.0
P = os.path.join(d, "results.json"); R = json.load(open(P)); SQ = os.path.join(d, "square")
bad = set()
for fi, f in enumerate(refit.FRACS):
    z = np.load(os.path.join(SQ, f"B{fi}.npz")); iv = np.load(os.path.join(SQ, f"B{fi}_iv.npz"))
    for k in iv.files:
        r = int(k[3:]); t0, t1 = iv[k][0][0] + int(1e9), iv[k][-1][1]
        tt = z["t_ns"][(z["t_ns"] >= t0) & (z["t_ns"] <= t1)]
        m = (z["r_t"] >= t0) & (z["r_t"] <= t1) & (z["r_v"] >= 0)
        if (len(tt) > 2 and np.median(np.diff(tt)) / 1e6 > lim) or np.any(z["r_v"][m] & BITS):
            bad.add((round(f, 3), r))
for name, b in R["B"].items():
    keep = [x for x in b["fits"] if (round(x["f"], 3), x["run"]) not in bad]
    Tu = R["Tu_ms"][name]; s = refit.summarise(keep, Tu)
    probe_max = max(refit.FRACS) * Tu; ident = s["W_ms"]["median"] < probe_max
    b.update({"W_ms": s["W_ms"], "d_ms": s["d_ms"], "r2": s["r2"], "per_fraction_W_median": s["per_fraction_W_median"],
              "n_at_bound": sum(x["at_bound"] for x in keep), "coverage": s["coverage"] if ident else None,
              "identified": bool(ident), "n_fits": len(keep), "excluded_runs": sorted(map(list, bad))})
    print(name, "kept", len(keep), "excluded", len(bad), "W med %.1f [%.1f, %.1f]" % (s["W_ms"]["median"], s["W_ms"]["q25"], s["W_ms"]["q75"]), "d %.1f" % s["d_ms"]["median"], "cov %.3f" % s["coverage"], "at bound", b["n_at_bound"])
json.dump(R, open(P, "w"), indent=1, default=float)
