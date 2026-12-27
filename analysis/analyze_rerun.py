"""Analysis of the A4 laptop rerun (C2 jittered steps, D with delays) and the stage G short-request protocol.
python analyze_rerun.py RERUN_DIR FIRST_RUN_RESULTS_JSON"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit
from ptfit import StepHold

d = sys.argv[1]; R1 = json.load(open(sys.argv[2]))
Tu = R1["Tu_ms"]["inst"]; W = R1["B"]["inst"]["W_ms"]["median"]; dsh = R1["B"]["inst"]["d_ms"]["median"]
skip_ms = max(Tu, R1["C"]["inst"]["t90_ms"]["median"])
out = {"shift_ms": dsh, "skip_ms": skip_ms}
SQ = os.path.join(d, "square")


def st(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    return {"n": int(len(x)), "median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())} if len(x) else {"n": 0}


# C2: time from onset to the first update that shows the load (instant) and the 10-90 rise of power.draw
tr = ptfit.load(os.path.join(SQ, "C2.npz")); steps = np.load(os.path.join(SQ, "C2_iv.npz"))["steps"]
for name, key in (("inst", "in_mw"), ("pd", "pd_mw")):
    u, v = ptfit.changes(tr["t_ns"], tr[key]); u, v, _ = ptfit.merge_doublets(u, v)
    first_hi, r1090 = [], []
    for s0, e0 in steps:
        pre = v[(u < s0)][-1] if np.any(u < s0) else np.nan
        pla = np.median(tr[key][(tr["t_ns"] > e0 - 600e6) & (tr["t_ns"] < e0) & (tr[key] >= 0)])
        lo = min([pre] + list(v[(u >= s0) & (u <= s0 + 70e6)]))
        m = (u > s0) & (u < e0)
        frac = (v[m] - lo) / (pla - lo); tt = (u[m] - s0) / 1e6
        if np.any(frac >= 0.5):
            first_hi.append(float(tt[np.argmax(frac >= 0.5)]))
        if np.any(frac >= 0.1) and np.any(frac >= 0.9):
            r1090.append(float(tt[np.argmax(frac >= 0.9)] - tt[np.argmax(frac >= 0.1)]) / 1000.0)
    out[f"C2_{name}"] = {"first_update_over_half_ms": st(first_hi), "rise10_90_s": st(r1090)}

# D rerun with delays
for D in ("25", "100"):
    tr = ptfit.load(os.path.join(SQ, f"D{D}.npz")); iv = np.load(os.path.join(SQ, f"D{D}_iv.npz"))
    SH = StepHold(tr["t_ns"], tr["in_mw"]); SHs = StepHold(tr["t_ns"], tr["in_mw"], shift_ns=dsh * 1e6)
    ref = iv["ref"]; (t1c, e1c), (t2c, e2c) = iv["ctr"]
    ref_ctr = (e2c - e1c) / len(ref)
    ref_inst = sum(SH.integral_mj(s, e) for s, e in ref) / len(ref)
    cw = (e2c - e1c) / ((t2c - t1c) / 1e9) / 1e3; iw = SH.integral_mj(t1c, t2c) / ((t2c - t1c) / 1e9) / 1e3
    valid = abs(cw / iw - 1) <= 0.2
    E_ref = ref_ctr if valid else ref_inst
    naive = np.array([SH.integral_mj(s, e) for s, e in iv["naive"]])
    nshift = np.array([SHs.integral_mj(s, e) for s, e in iv["naive"]])
    gp = []
    for k in sorted(k for k in iv.files if k.startswith("trial")):
        t = iv[k]; kept = [x for x in t if x[0] >= t[0][0] + skip_ms * 1e6]
        gp.append(sum(SHs.integral_mj(s, e) for s, e in kept) / len(kept))
    gp = np.array(gp)
    out[f"D{D}"] = {"counter_w": cw, "inst_w": iw, "counter_valid": bool(valid), "ref_source": "ctr" if valid else "inst_block",
                    "E_ref_mj": float(E_ref), "ref_inst_mj": float(ref_inst), "ref_ctr_mj": float(ref_ctr),
                    "naive_abs_err_median": float(np.median(np.abs(naive / E_ref - 1))), "naive_cv": float(naive.std(ddof=1) / naive.mean()),
                    "naive_shifted_abs_err_median": float(np.median(np.abs(nshift / E_ref - 1))),
                    "gp_trials_mj": gp.tolist(), "gp_err": float(gp.mean() / E_ref - 1), "gp_cv": float(gp.std(ddof=1) / gp.mean()),
                    "gp_vs_inst_block": float(gp.mean() / ref_inst - 1)}

# G: short-request protocol
SJ = os.path.join(d, "short", "short.json")
if os.path.exists(SJ):
    S = json.load(open(SJ)); out["G"] = {}
    for lab, M in S["models"].items():
        tr = ptfit.load(os.path.join(d, "short", f"G_{lab}.npz"))
        SHs = StepHold(tr["t_ns"], tr["in_mw"], shift_ns=dsh * 1e6); SH = StepHold(tr["t_ns"], tr["in_mw"])
        for n, trials in M.items():
            tok, blk = [], []
            for T in trials:
                t0 = T["reqs"][0]["tok_t"][0]
                e = st_ = 0.0; e_sum, steps = 0.0, 0
                for r in T["reqs"]:
                    tt = r["tok_t"]
                    if tt[0] < t0 + skip_ms * 1e6 or len(tt) < 2:
                        continue
                    e_sum += SHs.integral_mj(tt[0], tt[-1]); steps += len(tt) - 1
                tok.append(e_sum / steps)
                (ta, ea), (tb, eb) = T["ctr_start"], T["ctr_end"]
                blk.append(SHs.integral_mj(ta, tb) / (eb - ea) - 1)
            tok = np.array(tok)
            out["G"][f"{lab}_{n}"] = {"protocol_mj_per_token": tok.tolist(), "mean": float(tok.mean()), "cv": float(tok.std(ddof=1) / tok.mean()),
                                      "block_inst_vs_counter": blk}
json.dump(out, open(os.path.join(d, "rerun_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
