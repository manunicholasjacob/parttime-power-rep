"""Registered exclusion check (thermal or hardware slowdown bits 0x8|0x20|0x40|0x80) for every D block, E window and
G trial. python thermal_check.py"""
import json, os, numpy as np
B = 0x8 | 0x20 | 0x40 | 0x80
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
def flag(z, a, b):
    rt, rv = z["r_t"], z["r_v"]; m = (rt >= a) & (rt <= b) & (rv >= 0)
    return bool(np.any(rv[m] & B))
out = {}
for run, d in (("laptop_run1", f"{R}/laptop/square"), ("laptop_rerun", f"{R}/laptop_a4/square"), ("t4_s2", f"{R}/kaggle_parttime-power-t4-s2/out/square"), ("t4_s1", f"{R}/kaggle_parttime-power-t4/out/square")):
    for D in ("25", "100"):
        p = f"{d}/D{D}.npz"
        if not os.path.exists(p): continue
        z = np.load(p); iv = np.load(f"{d}/D{D}_iv.npz")
        res = {k: flag(z, iv[k][0][0], iv[k][-1][1]) for k in iv.files if k.startswith("trial") or k == "ref"}
        res["naive_any"] = sum(flag(z, s, e + int(1e9)) for s, e in iv["naive"])
        out[f"{run}_D{D}"] = res
    for fi in range(6):
        p = f"{d}/B{fi}.npz"
        if os.path.exists(p):
            z = np.load(p); iv = np.load(f"{d}/B{fi}_iv.npz")
            out.setdefault(f"{run}_B_flagged", 0)
            out[f"{run}_B_flagged"] += sum(flag(z, iv[k][0][0], iv[k][-1][1]) for k in iv.files)
for run, d in (("laptop_run1", f"{R}/laptop/decode"), ("t4_s2", f"{R}/kaggle_parttime-power-t4-s2/out/decode")):
    if not os.path.exists(f"{d}/decode.json"): continue
    J = json.load(open(f"{d}/decode.json"))
    for lab, M in J["models"].items():
        z = np.load(f"{d}/E_{lab}.npz")
        fl = [flag(z, r["tok_t"][0], r["tok_t"][-1]) for r in M["reqs"] + M["gp"] if len(r["tok_t"]) > 1]
        out[f"{run}_E_{lab}"] = f"{sum(fl)}/{len(fl)} windows flagged"
for run, d in (("laptop_rerun", f"{R}/laptop_a4/short"), ("t4_s2", f"{R}/kaggle_parttime-power-t4-s2/out/short")):
    if not os.path.exists(f"{d}/short.json"): continue
    J = json.load(open(f"{d}/short.json"))
    for lab, M in J["models"].items():
        z = np.load(f"{d}/G_{lab}.npz")
        for n, trials in M.items():
            out[f"{run}_G_{lab}_{n}"] = [flag(z, T["ctr_start"][0], T["ctr_end"][0]) if T["ctr_start"] else None for T in trials]
json.dump(out, open(f"{R}/thermal_flags.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
