"""Re-derive stage D with the registered thermal/hardware exclusion applied to each trial and to the reference block
(same formulas as analyze.py). Overwrites results.json["D"] and keeps the unfiltered version as D_unfiltered.
python d_exclusion.py DEVICE_DIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit
from ptfit import StepHold
BITS = 0x8 | 0x20 | 0x40 | 0x80
d = sys.argv[1]; P = os.path.join(d, "results.json"); R = json.load(open(P)); SQ = os.path.join(d, "square")
prim = R["primary_reading"]; col = "in_mw" if prim == "inst" else "pd_mw"
shift = R["B"][prim]["d_ms"]["median"] * 1e6; skip = R["skip_ms"]
S = json.load(open(os.path.join(SQ, "square.json")))
def flag(z, a, b):
    m = (z["r_t"] >= a) & (z["r_t"] <= b) & (z["r_v"] >= 0); return bool(np.any(z["r_v"][m] & BITS))
newD = {}
for D in ("25", "100"):
    p = os.path.join(SQ, f"D{D}.npz")
    if not os.path.exists(p): continue
    z = np.load(p); tr = ptfit.load(p); iv = np.load(os.path.join(SQ, f"D{D}_iv.npz"))
    SH = StepHold(tr["t_ns"], tr[col]); SHs = StepHold(tr["t_ns"], tr[col], shift_ns=shift)
    ref = iv["ref"]; ref_ex = flag(z, ref[0][0], ref[-1][1])
    if "ref_lead" in iv.files:
        kept_ref = ref
    else:
        kept_ref = [x for x in ref if x[0] >= ref[0][0] + skip * 1e6]
    ref_inst = sum(SH.integral_mj(s, e) for s, e in kept_ref) / len(kept_ref)
    cw = iw = ref_ctr = float("nan")
    if "ctr" in iv.files and iv["ctr"][0][1] >= 0:
        (t1, e1), (t2, e2) = iv["ctr"]; cw = (e2 - e1) / ((t2 - t1) / 1e9) / 1e3
        iw = SH.integral_mj(t1, t2) / ((t2 - t1) / 1e9) / 1e3; ref_ctr = (e2 - e1) / len(kept_ref)
    valid = bool(np.isfinite(cw) and abs(cw / iw - 1) <= 0.2)
    E_ref = ref_ctr if valid else ref_inst
    trials = [k for k in sorted(iv.files) if k.startswith("trial")]
    excluded_trials = [k for k in trials if flag(z, iv[k][0][0], iv[k][-1][1])]
    gp = []
    for k in trials:
        if k in excluded_trials: continue
        t = iv[k]; kept = [x for x in t if x[0] >= t[0][0] + skip * 1e6]
        gp.append(sum(SHs.integral_mj(s, e) for s, e in kept) / len(kept))
    naive = np.array([SH.integral_mj(s, e) for s, e in iv["naive"]])
    nshift = np.array([SHs.integral_mj(s, e) for s, e in iv["naive"]])
    g = np.array(gp)
    rec = {"ref_excluded": ref_ex, "excluded_trials": excluded_trials, "n_trials_kept": len(gp),
           "E_ref_mj": float(E_ref), "ref_source": "ctr" if valid else "inst_block", "ref_ctr_mj": float(ref_ctr),
           "ref_inst_mj": float(ref_inst), "counter_w": float(cw), "inst_w": float(iw), "counter_valid": valid,
           "delays": (S.get("D", {}).get(D, {}) or {}).get("delays"),
           f"naive_{prim}": {"abs_err": {"median": float(np.median(np.abs(naive / E_ref - 1)))}, "cv": float(naive.std(ddof=1) / naive.mean()),
                             "rel_err": {"median": float(np.median(naive / E_ref - 1))}},
           "naive_shifted": {"abs_err": {"median": float(np.median(np.abs(nshift / E_ref - 1)))}},
           "gp": {"trials_mj": gp, "mean_mj": float(g.mean()) if len(g) else None,
                  "rel_err": float(g.mean() / E_ref - 1) if len(g) else None,
                  "cv": float(g.std(ddof=1) / g.mean()) if len(g) > 1 else None},
           "gp_vs_inst_ref": float(g.mean() / ref_inst - 1) if len(g) else None,
           "decided": (not ref_ex) and len(g) >= 2}
    newD[D] = rec
    print(os.path.basename(d.rstrip("/")), D, "ref_excl", ref_ex, "excl trials", excluded_trials, "gp err", rec["gp"]["rel_err"], "cv", rec["gp"]["cv"], "naive", rec[f"naive_{prim}"]["abs_err"]["median"], "ctrW %.1f instW %.1f" % (cw, iw))
if "D_unfiltered" not in R:
    R["D_unfiltered"] = R.get("D")
R["D"] = newD
json.dump(R, open(P, "w"), indent=1, default=float)
