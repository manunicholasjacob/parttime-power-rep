"""Further numbers quoted in the article, recomputed from the raw files."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ptfit, refit
from ptfit import StepHold
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
out = {}
# 1 laptop rerun D100
rr = json.load(open(f"{R}/laptop_a4/rerun_results.json"))
tr = [x / rr["D100"]["E_ref_mj"] - 1 for x in rr["D100"]["gp_trials_mj"]]
m, s = np.mean(tr), np.std(tr, ddof=1); h = stats.t.ppf(0.975, 3) * s / 2
out["rerun_D100_trials_pct"] = [round(100 * x, 1) for x in tr]; out["rerun_D100_ci_pct"] = [round(100 * (m - h), 1), round(100 * (m + h), 1)]
z = ptfit.load(f"{R}/laptop_a4/square/D100.npz"); iv = np.load(f"{R}/laptop_a4/square/D100_iv.npz")
SHs = StepHold(z["t_ns"], z["in_mw"], shift_ns=rr["shift_ms"] * 1e6)
gp = []
for k in sorted(k for k in iv.files if k.startswith("trial")):
    t = iv[k]; kept = [x for x in t if x[0] >= t[0][0] + 1.0e9]
    gp.append(sum(SHs.integral_mj(a, b) for a, b in kept) / len(kept))
gp = np.array(gp); out["rerun_D100_discard1s"] = [round(100 * (gp.mean() / rr["D100"]["E_ref_mj"] - 1), 1), round(100 * gp.std(ddof=1) / gp.mean(), 1)]
# 2 T4 window evidence
T = f"{R}/kaggle_parttime-power-t4-s2/out"; RT = json.load(open(f"{T}/results.json"))
sw = {}
for fi, f in enumerate(refit.FRACS):
    zz = np.load(f"{T}/square/B{fi}.npz"); ivz = np.load(f"{T}/square/B{fi}_iv.npz"); vals = []
    for k in ivz.files:
        a, b = ivz[k][0][0] + int(1e9), ivz[k][-1][1]; v = zz["in_mw"][(zz["t_ns"] >= a) & (zz["t_ns"] <= b)]; v = v[v >= 0]
        vals.append(np.percentile(v, 95) - np.percentile(v, 5))
    sw["%.1f ms" % (f * RT["Tu_ms"]["inst"])] = round(float(np.median(vals)) / 1000, 1)
out["t4_swing_5_95_W_by_period"] = sw
zc = np.load(f"{T}/square/C.npz"); st = np.load(f"{T}/square/C_iv.npz")["steps"]
u, v = ptfit.changes(zc["t_ns"], zc["in_mw"]); early = []
for s0, e0 in st:
    mm = (u > s0) & (u < s0 + 40e6); early.append([(round((a - s0) / 1e6, 1), round(b / 1000, 1)) for a, b in zip(u[mm], v[mm])])
out["t4_C_readings_first_40ms"] = early
# per-cycle rise (R5) T4 and laptop R3a sensitivity per cycle
out["t4_rise90_per_cycle_ms"] = [round(x, 1) for x in [r.get("t90_ms", np.nan) for r in ptfit.rise_times(zc["t_ns"], zc["in_mw"], [a for a, _ in st], [b for _, b in st])]]
# bound sensitivity on T4: 6 runs per period (36 runs)
zA = RT["B"]["inst"]; lo_c, hi_c = zA["step_lo_mw"], zA["step_hi_mw"]; mid = 0.5 * (lo_c + hi_c)
res = {}
for ub in (1.5 * hi_c, 120000.0, 160000.0):
    Ws = []
    for fi, f in enumerate(refit.FRACS):
        trB = ptfit.load(f"{T}/square/B{fi}.npz"); ivz = np.load(f"{T}/square/B{fi}_iv.npz")
        runs = [[tuple(map(int, r)) for r in ivz[k]] for k in sorted(ivz.files, key=lambda s: int(s[3:]))]
        allv = sorted(x for rr_ in runs for x in rr_)
        uu, vv = ptfit.changes(trB["t_ns"], trB["in_mw"]); uu, vv, _ = ptfit.merge_doublets(uu, vv)
        for r in range(6):
            iv0 = runs[r]; mk = (uu >= iv0[0][0] + 1e9) & (uu <= iv0[-1][1])
            c = ptfit.fit_window_bounded(uu[mk], vv[mk], allv, np.arange(1, 300, 5), np.arange(0, 101, 5), (0, mid), (mid, ub))
            Ws.append(c["W_ms"])
    res["%.0f W" % (ub / 1000)] = round(float(np.median(Ws)), 1)
out["t4_bound_sensitivity_median_W"] = res
# 3 laptop delay per period
L = json.load(open(f"{R}/laptop/results.json"))["B"]["inst"]["fits"]
per = {}
for f in refit.FRACS:
    dd = [x["d_ms"] for x in L if abs(x["f"] - f) < 1e-9]
    if dd: per["%.0f" % (f * 500)] = [round(float(np.median(dd)), 1), round(float(np.median(dd)) % (f * 500), 1)]
out["laptop_d_median_by_period_and_modulo"] = per
# 4 laptop R3a sensitivity per cycle
Lr = json.load(open(f"{R}/laptop/results.json"))
out["laptop_R3a_heldbaseline"] = Lr["C"]["pd"]["rise10_90_s_heldbaseline"]
# 5 T4 D100 unfiltered
out["t4_D100_unfiltered"] = {k: RT["D_unfiltered"]["100"]["gp"][k] for k in ("rel_err", "cv")} if "D_unfiltered" in RT else None
out["t4_D100_trials_mj"] = RT["D_unfiltered"]["100"]["gp"].get("trials_mj")
out["t4_D100_ref"] = RT["D"]["100"]["E_ref_mj"]
json.dump(out, open(f"{R}/r2_numbers.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
