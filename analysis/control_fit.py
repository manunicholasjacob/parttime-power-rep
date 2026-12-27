"""Exploratory (not in A9's registered list): the A4 bounded per-run window fit applied to the control's square-wave runs,
S350 against S50. python control_fit.py DIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit
d = sys.argv[1]
C = json.load(open(os.path.join(d, "square", "control.json")))
R = json.load(open(os.path.join(d, "control_results.json")))["square"]
out = {}
for arm in ("S350", "S50"):
    lo_c, hi_c = R[arm]["lvl20"], R[arm]["plateau"]
    blo, bhi = ptfit.amp_bounds(lo_c * 1e3, hi_c * 1e3)
    fits = []; pooled_u, pooled_v, pooled_iv = [], [], []
    for V in C["visits"]:
        if V["arm"] != arm or "Q" not in V["windows"]:
            continue
        z = np.load(os.path.join(d, "square", V["file"]))
        u, v = ptfit.changes(z["t_ns"], z["in_mw"]); u, v, _ = ptfit.merge_doublets(u, v)
        allv = sorted(tuple(x) for r in V["windows"]["Q"] for x in r["iv"])
        for r in V["windows"]["Q"]:
            a0, a1 = r["iv"][0][0] + int(1e9), r["iv"][-1][1]
            m = (u >= a0) & (u <= a1)
            if m.sum() < 6:
                continue
            c = ptfit.fit_window_bounded(u[m], v[m], allv, np.arange(1, 300, 5), np.arange(0, 101, 5), blo, bhi)
            c2 = ptfit.fit_window_bounded(u[m], v[m], allv, np.arange(max(0.5, c["W_ms"] - 6), c["W_ms"] + 6, 1),
                                          np.arange(max(0, c["d_ms"] - 6), c["d_ms"] + 6, 1), blo, bhi)
            c2["f"] = r["f"]; fits.append(c2)
    W = np.array([x["W_ms"] for x in fits]); dd = np.array([x["d_ms"] for x in fits])
    out[arm] = {"n": len(fits), "W_median": float(np.median(W)), "W_q25": float(np.percentile(W, 25)), "W_q75": float(np.percentile(W, 75)),
                "d_median": float(np.median(dd)), "at_bound": int(sum(x["at_bound"] for x in fits)), "bounds_w": [blo, bhi]}
    print(arm, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out[arm].items() if k != "bounds_w"})
json.dump(out, open(os.path.join(d, "control_fit.json"), "w"), indent=1)
