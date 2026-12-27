"""Amendment A4 window identification: bounded amplitudes from the step test, doublets merged, two-stage grid.
Imported by analyze.py; also runnable alone: python refit.py DEVICE_DIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit

FRACS = [2 / 3, 3 / 4, 4 / 5, 6 / 5, 5 / 4, 4 / 3]


def step_levels(trC, col, steps, d_ms=70.0):
    """idle level = lowest reading among the updates from 1 s before onset to d_ms after it (an update that early
    still reflects the idle before onset); plateau = median of the last third of each on phase."""
    t = trC["t_ns"]; v = col
    u, val = ptfit.changes(t, v)
    u, val, _ = ptfit.merge_doublets(u, val)
    los, his = [], []
    for s, e in steps:
        m = (u >= s - 1e9) & (u <= s + d_ms * 1e6)
        j = np.searchsorted(u, s - 1e9, side="right")
        cand = list(val[m]) + ([val[j - 1]] if j > 0 else [])
        los.append(float(min(cand)) if cand else float(v[v >= 0][0]))
        mm = (t > e - (e - s) / 3) & (t < e) & (v >= 0)
        his.append(float(np.median(v[mm])))
    return float(np.median(los)), float(np.median(his)), los, his


def bounded_fits(SQ, name, colkey, Tu, lo_c, hi_c, want_profile_run=(4, 0)):
    blo, bhi = ptfit.amp_bounds(lo_c, hi_c)
    fits, merged_total, profile = [], 0, None
    for fi, f in enumerate(FRACS):
        p = os.path.join(SQ, f"B{fi}.npz")
        if not os.path.exists(p):
            continue
        tr = ptfit.load(p); z = np.load(os.path.join(SQ, f"B{fi}_iv.npz"))
        runs = [[tuple(map(int, r)) for r in z[k]] for k in sorted(z.files, key=lambda s: int(s[3:]))]
        allv = sorted(x for r in runs for x in r)
        u, v = ptfit.changes(tr["t_ns"], tr[colkey])
        u, v, mg = ptfit.merge_doublets(u, v); merged_total += mg
        Wmax = min(1500.0, 3 * Tu)
        for r, iv in enumerate(runs):
            t0, t1 = iv[0][0] + int(1e9), iv[-1][1]
            m = (u >= t0) & (u <= t1)
            if m.sum() < 6:
                continue
            step = max(1.0, round(Tu / 100.0))
            Wg = np.arange(step, Wmax, 5 * step); dg = np.arange(0, Tu, 5 * step)
            c = ptfit.fit_window_bounded(u[m], v[m], allv, Wg, dg, blo, bhi)
            Wg2 = np.arange(max(0.5, c["W_ms"] - 6 * step), c["W_ms"] + 6 * step, step / 2)
            dg2 = np.arange(max(0.0, c["d_ms"] - 6 * step), c["d_ms"] + 6 * step, step / 2)
            prof = (fi, r) == tuple(want_profile_run)
            c2 = ptfit.fit_window_bounded(u[m], v[m], allv, Wg2, dg2, blo, bhi)
            if prof:
                pp = ptfit.fit_window_bounded(u[m], v[m], allv, Wg, dg, blo, bhi, profile=True)
                profile = {"f": f, "run": r, "profile": pp["profile"]}
            c2.update({"f": f, "run": r})
            fits.append(c2)
    return {"bounds_mw": [blo, bhi], "fits": fits, "merged_doublets": merged_total, "profile": profile}


def summarise(fits, Tu):
    W = np.array([x["W_ms"] for x in fits]); d = np.array([x["d_ms"] for x in fits]); r2 = np.array([x["r2"] for x in fits])
    q = lambda a: {"median": float(np.median(a)), "q25": float(np.percentile(a, 25)), "q75": float(np.percentile(a, 75)),
                   "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}
    per = {}
    for f in FRACS:
        w = [x["W_ms"] for x in fits if abs(x["f"] - f) < 1e-9]
        if w:
            per["%.3f" % f] = float(np.median(w))
    return {"W_ms": q(W), "d_ms": q(d), "r2": q(r2), "per_fraction_W_median": per,
            "coverage": float(min(np.median(W) / Tu, 1.0)), "n_at_bound": int(sum(x["at_bound"] for x in fits))}


if __name__ == "__main__":
    d = sys.argv[1]; SQ = os.path.join(d, "square")
    trA = ptfit.load(os.path.join(SQ, "A1.npz"))
    trC = ptfit.load(os.path.join(SQ, "C.npz")); st = [tuple(map(int, r)) for r in np.load(os.path.join(SQ, "C_iv.npz"))["steps"]]
    out = {}
    for name, key in (("inst", "in_mw"), ("pd", "pd_mw")):
        if key == "in_mw" and not trA["meta"].get("inst_supported"):
            continue
        u, _ = ptfit.changes(trA["t_ns"], trA[key]); u, _, mg = ptfit.merge_doublets(u, _)
        Tu = ptfit.update_period_ms(u)
        lo, hi, los, his = step_levels(trC, trC[key], st)
        b = bounded_fits(SQ, name, key, Tu, lo, hi)
        out[name] = {"Tu_ms_merged": Tu, "step_lo_mw": lo, "step_hi_mw": hi, "step_los": los, "step_his": his,
                     "summary": summarise(b["fits"], Tu), **b}
        s = out[name]["summary"]
        print(name, "Tu %.1f" % Tu, "lo %.0f hi %.0f" % (lo, hi), "W med %.1f [%.1f, %.1f]" % (s["W_ms"]["median"], s["W_ms"]["q25"], s["W_ms"]["q75"]),
              "d med %.1f" % s["d_ms"]["median"], "r2 %.3f" % s["r2"]["median"], "cov %.2f" % s["coverage"], "at_bound", s["n_at_bound"],
              "per", {k: round(v) for k, v in s["per_fraction_W_median"].items()}, flush=True)
    json.dump(out, open(os.path.join(d, "refit.json"), "w"), indent=1, default=float)
