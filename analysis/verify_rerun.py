"""Second pass for the laptop rerun (D100) and stage G block agreement, own integration code."""
import json, os, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "laptop_a4")
R = json.load(open(D + "/rerun_results.json"))
def first_seen(t, v):
    ok = v >= 0; t, v = t[ok].astype(float), v[ok]
    idx = np.nonzero(np.diff(v))[0] + 1
    return (t[idx - 1] + t[idx]) / 2, v[idx].astype(float), float(v[0])
def integ(us, vs, v0, a, b, shift=0.0):
    u = us - shift; j = np.searchsorted(u, a, side="right"); cur = vs[j - 1] if j > 0 else v0
    tot, x = 0.0, a
    while j < len(u) and u[j] < b:
        tot += (u[j] - x) * cur; x = u[j]; cur = vs[j]; j += 1
    return (tot + (b - x) * cur) * 1e-9
z = np.load(D + "/square/D100.npz"); iv = np.load(D + "/square/D100_iv.npz"); us, vs, v0 = first_seen(z["t_ns"], z["in_mw"])
sh = R["shift_ms"] * 1e6; skip = R["skip_ms"]
(t1, e1), (t2, e2) = iv["ctr"]; ref = (e2 - e1) / len(iv["ref"])
gp = []
for k in sorted(k for k in iv.files if k.startswith("trial")):
    t = iv[k]; kept = [x for x in t if x[0] >= t[0][0] + skip * 1e6]
    gp.append(sum(integ(us, vs, v0, s, e, sh) for s, e in kept) / len(kept))
gp = np.array(gp); print("D100 rerun gp err pass1 %.4f pass2 %.4f; cv pass1 %.4f pass2 %.4f" % (R["D100"]["gp_err"], gp.mean() / ref - 1, R["D100"]["gp_cv"], gp.std(ddof=1) / gp.mean()))
S = json.load(open(D + "/short/short.json"))
for lab, n in (("q15", "16"), ("q3", "16"), ("q3", "64")):
    z = np.load(f"{D}/short/G_{lab}.npz"); us, vs, v0 = first_seen(z["t_ns"], z["in_mw"])
    blk = []; tok = []
    for T in S["models"][lab][n]:
        (ta, ea), (tb, eb) = T["ctr_start"], T["ctr_end"]; blk.append(integ(us, vs, v0, ta, tb, sh) / (eb - ea) - 1)
        t0 = T["reqs"][0]["tok_t"][0]; es = 0; st = 0
        for r in T["reqs"]:
            tt = r["tok_t"]
            if tt[0] < t0 + skip * 1e6: continue
            es += integ(us, vs, v0, tt[0], tt[-1], sh); st += len(tt) - 1
        tok.append(es / st)
    print(lab, n, "block pass1", [round(x, 3) for x in R["G"][f"{lab}_{n}"]["block_inst_vs_counter"]], "pass2", [round(x, 3) for x in blk],
          "mJ/tok pass1 %.1f pass2 %.1f" % (R["G"][f"{lab}_{n}"]["mean"], np.mean(tok)))
