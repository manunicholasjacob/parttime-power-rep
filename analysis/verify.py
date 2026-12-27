"""Second, independent computation of the headline numbers from the raw files, written without ptfit's helpers
(plain loops, its own change detection and integration), compared with results.json.

python verify.py DEVICE_DIR   -> prints one line per check: name, results.json value, recomputed value, OK/DIFF
"""
import json, os, sys
import numpy as np

d = sys.argv[1]
R = json.load(open(os.path.join(d, "results.json")))
prim = R["primary_reading"]
col = "in_mw" if prim == "inst" else "pd_mw"
out = []


def chk(name, a, b, rel=0.005, absol=None):
    ok = (abs(a - b) <= absol) if absol is not None else (abs(a - b) <= rel * max(abs(a), abs(b), 1e-12))
    out.append((name, a, b, "OK" if ok else "DIFF"))


def first_seen(t, v):
    us, vs = [], []
    prev = None
    for i in range(len(v)):
        if v[i] < 0:
            continue
        if prev is not None and v[i] != v[prev]:
            us.append(0.5 * (t[prev] + t[i])); vs.append(v[i])
        prev = i
    return np.array(us), np.array(vs, dtype=float)


_cache = {}


def integ(t, v, a, b, shift=0.0):
    """step-hold integral in mJ, by walking the change list."""
    key = (id(t), id(v))
    if key not in _cache:
        _cache[key] = first_seen(t, v)
    us, vs = _cache[key]
    us = us - shift
    v0 = float(v[v >= 0][0])
    j = int(np.searchsorted(us, a, side="right"))
    cur = vs[j - 1] if j > 0 else v0
    tot, x = 0.0, a
    while j < len(us) and us[j] < b:
        tot += (us[j] - x) * cur; x = us[j]; cur = vs[j]; j += 1
    tot += (b - x) * cur
    return tot * 1e-9


z = np.load(os.path.join(d, "square", "A1.npz"))
t = z["t_ns"].astype(float); v = z[col]
us, _ = first_seen(t, v)
chk("A1 update period (ms)", R["A"][prim]["A1_ms"], float(np.median(np.diff(us)) / 1e6))

Tu = R["Tu_ms"][prim]; shift = R["shift_ms"] * 1e6; skip = R["skip_ms"]
for D in ("25", "100"):
    if D not in R.get("D", {}):
        continue
    z = np.load(os.path.join(d, "square", f"D{D}.npz")); iv = np.load(os.path.join(d, "square", f"D{D}_iv.npz"))
    t = z["t_ns"].astype(float); v = z[col]
    naive = [integ(t, v, s, e) for s, e in iv["naive"]]
    ref = iv["ref"]
    ref_inst = sum(integ(t, v, s, e) for s, e in ref) / len(ref)
    chk(f"D{D} counter-free reference (mJ)", R["D"][D]["ref_inst_mj"], ref_inst)
    if "ctr" in iv.files and iv["ctr"][0][1] >= 0:
        (t1, e1), (t2, e2) = iv["ctr"]
        chk(f"D{D} counter reference (mJ)", R["D"][D]["ref_ctr_mj"], (e2 - e1) / len(ref))
    E_ref = R["D"][D]["E_ref_mj"]
    chk(f"D{D} naive median |err|", R["D"][D][f"naive_{prim}"]["abs_err"]["median"],
        float(np.median(np.abs(np.array(naive) / E_ref - 1))), absol=0.002)
    gp = []
    for k in sorted(k for k in iv.files if k.startswith("trial")):
        if k in R["D"][D].get("excluded_trials", []):
            continue
        tr = iv[k]; ts = tr[0][0]
        kept = [x for x in tr if x[0] >= ts + skip * 1e6]
        gp.append(sum(integ(t, v, s, e, shift) for s, e in kept) / len(kept))
    chk(f"D{D} good-practice err", R["D"][D]["gp"]["rel_err"], float(np.mean(gp) / E_ref - 1), absol=0.002)
    chk(f"D{D} good-practice CV", R["D"][D]["gp"]["cv"], float(np.std(gp, ddof=1) / np.mean(gp)), absol=0.002)

if "E" in R:
    dec = json.load(open(os.path.join(d, "decode", "decode.json")))
    for lab, M in dec["models"].items():
        z = np.load(os.path.join(d, "decode", f"E_{lab}.npz"))
        t = z["t_ns"].astype(float); v = z[col]
        for n in (16, 1024):
            errs = []
            for r in M["reqs"]:
                if r["n_req"] != n or not r.get("ctr_first"):
                    continue
                tt = r["tok_t"]; steps = len(tt) - 1
                c = (r["ctr_last"][1] - r["ctr_first"][1]) / steps
                errs.append(abs(integ(t, v, tt[0], tt[-1]) / steps / c - 1))
            if errs and R["E"][lab]["summary"]["ref"] == "ctr":
                chk(f"E {lab} N={n} inst median |err| vs ctr", R["E"][lab]["summary"]["by_n"][str(n)]["inst_abs_err"]["median"],
                    float(np.median(errs)), absol=0.002)
        c1024 = [(r["ctr_last"][1] - r["ctr_first"][1]) / (len(r["tok_t"]) - 1) for r in M["reqs"] if r["n_req"] == 1024 and r.get("ctr_first")]
        if c1024:
            chk(f"E {lab} ctr mJ/token at 1024", R["E"][lab]["summary"]["by_n"]["1024"]["ctr_mj"]["median"], float(np.median(c1024)))

for row in out:
    print("%-44s %12.5g %12.5g %s" % row)
print("ALL OK" if all(r[3] == "OK" for r in out) else "SOME DIFF")


# --- second pass on the identified window fit (A4): independent overlap function and scipy bounded least squares,
# one run per probe period, compared run by run with results.json
try:
    from scipy.optimize import lsq_linear
    FR = [2 / 3, 3 / 4, 4 / 5, 6 / 5, 5 / 4, 4 / 3]
    B = R["B"][prim]; (blo, bhi) = B["bounds_mw"]
    fits = {(round(x["f"], 3), x["run"]): x for x in B["fits"]}
    for fi, fr in enumerate(FR):
        z = np.load(os.path.join(d, "square", f"B{fi}.npz")); ivz = np.load(os.path.join(d, "square", f"B{fi}_iv.npz"))
        runs = [ivz[k] for k in sorted(ivz.files, key=lambda s: int(s[3:]))]
        allv = np.concatenate(runs).astype(float)
        t = z["t_ns"].astype(float); v = z[col]
        us, vs = first_seen(t, v)
        # merge doublets < 5 ms, keep later value
        mu, mv = [], []
        for a_, b_ in zip(us, vs):
            if mu and a_ - mu[-1] < 5e6:
                mu[-1], mv[-1] = a_, b_
            else:
                mu.append(a_); mv.append(b_)
        us, vs = np.array(mu), np.array(mv)
        iv0 = runs[0]; m = (us >= iv0[0][0] + 1e9) & (us <= iv0[-1][1]); uu, vv = us[m], vs[m]

        def frac(W, dd):
            a0 = uu - dd - W; a1 = uu - dd
            ov = np.zeros_like(uu)
            for s_, e_ in allv:
                ov += np.clip(np.minimum(a1, e_) - np.maximum(a0, s_), 0, None)
            return ov / W
        best = (np.inf, 0, 0)
        step = max(1.0, round(Tu / 100.0))
        for W in np.arange(step, min(1500, 3 * Tu), 5 * step):
            for dd in np.arange(0, Tu, 5 * step):
                fr_ = frac(W * 1e6, dd * 1e6)
                res = lsq_linear(np.vstack([1 - fr_, fr_]).T, vv, bounds=([blo[0], bhi[0]], [blo[1], bhi[1]]))
                sse = float(((np.vstack([1 - fr_, fr_]).T @ res.x - vv) ** 2).sum())
                if sse < best[0]:
                    best = (sse, W, dd)
        ref = fits.get((round(fr, 3), 0))
        if ref:
            chk(f"B f={fr:.3f} run0 W (ms, coarse grid)", ref["W_ms"], best[1], absol=6 * step)
            chk(f"B f={fr:.3f} run0 d (ms, coarse grid)", ref["d_ms"], best[2], absol=6 * step)
except Exception as ex:
    out.append(("window second pass failed: " + str(ex)[:60], 0, 0, "DIFF"))

# rise and median W/d as stored
rt = R["C"][prim]["t90_ms"]["median"]
z = np.load(os.path.join(d, "square", "C.npz")); st_ = np.load(os.path.join(d, "square", "C_iv.npz"))["steps"]
us, vs = first_seen(z["t_ns"].astype(float), z[col]); r90 = []
for s0, e0 in st_:
    pre = np.median(z[col][(z["t_ns"] > s0 - 500e6) & (z["t_ns"] < s0) & (z[col] >= 0)])
    pla = np.median(z[col][(z["t_ns"] > e0 - (e0 - s0) / 3) & (z["t_ns"] < e0) & (z[col] >= 0)])
    tt = z["t_ns"][(z["t_ns"] >= s0) & (z["t_ns"] <= e0)]; vv2 = z[col][(z["t_ns"] >= s0) & (z["t_ns"] <= e0)]
    ok = vv2 >= 0; fr2 = (vv2[ok] - pre) / (pla - pre)
    if np.any(fr2 >= 0.9):
        r90.append((tt[ok][np.argmax(fr2 >= 0.9)] - s0) / 1e6)
chk("C rise90 median (ms)", rt, float(np.median(r90)), absol=1.0)
print("--- window and rise second pass ---")
for row in out[-14:]:
    print("%-44s %12.5g %12.5g %s" % row)
print("ALL OK (incl. window)" if all(r[3] == "OK" for r in out) else "SOME DIFF (incl. window)")
