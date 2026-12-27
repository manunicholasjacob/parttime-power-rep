"""Article figures. python figures.py OUTDIR KEY=DEVICE_DIR [...]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit

out = sys.argv[1]; devs = dict(a.split("=", 1) for a in sys.argv[2:])
NAMES = {"LA": "RTX 3050 Laptop", "TF": "Tesla T4"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# 1. step response: first cycle of stage C, both readings, kernel on/off
fig, axes = plt.subplots(1, len(devs), figsize=(3.3 * len(devs), 2.2), squeeze=False)
for ax, (k, d) in zip(axes[0], devs.items()):
    tr = ptfit.load(os.path.join(d, "square", "C.npz")); st = np.load(os.path.join(d, "square", "C_iv.npz"))["steps"]
    s0, e0 = st[1]
    t = (tr["t_ns"] - s0) / 1e9
    m = (t > -0.5) & (t < (e0 - s0) / 1e9 + 1.0)
    for key, lab, ls in (("in_mw", "instant", "-"), ("pd_mw", "power.draw", "--")):
        v = tr[key][m] / 1e3; tt = t[m]; ok = v >= 0
        ax.step(tt[ok], v[ok], where="post", ls=ls, lw=1, label=lab)
    ax.axvspan(0, (e0 - s0) / 1e9, color="0.9", lw=0)
    ax.set_xlabel("time from kernel start (s)"); ax.set_ylabel("reported power (W)"); ax.set_title(NAMES.get(k, k))
    ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, "step.pdf")); plt.close(fig)

# 2. SSE profile over W for the profiled run (bounded fit), instant reading
fig, axes = plt.subplots(1, len(devs), figsize=(3.3 * len(devs), 2.0), squeeze=False)
for ax, (k, d) in zip(axes[0], devs.items()):
    r = json.load(open(os.path.join(d, "results.json")))
    p = r["B"]["inst"].get("profile")
    if not p:
        continue
    W = np.array([x[0] for x in p["profile"]]); S = np.array([x[1] for x in p["profile"]])
    ax.plot(W, S / S.min(), lw=1); ax.set_yscale("log")
    ax.set_xlabel("window W (ms)"); ax.set_ylabel("SSE / min SSE")
    ax.set_title("%s, period %.0f ms" % (NAMES.get(k, k), p["f"] * r["Tu_ms"]["inst"]))
fig.tight_layout(); fig.savefig(os.path.join(out, "profile.pdf")); plt.close(fig)

# 3. decode: instant-reading error against the counter versus window duration
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for k, d in devs.items():
    r = json.load(open(os.path.join(d, "results.json")))
    for lab, e in (r.get("E") or {}).items():
        rows = [x for x in e["rows"] if "ctr" in x]
        if not rows:
            continue
        x = [w["dur_s"] for w in rows]; y = [100 * (w["inst"] / w["ctr"] - 1) for w in rows]
        ax.scatter(x, y, s=8, label="%s, %s" % (NAMES.get(k, k), {"q15": "Qwen2-1.5B", "q3": "Qwen2.5-3B"}[lab]))
ax.axhline(0, color="0.5", lw=0.6); ax.set_xscale("log")
ax.set_xlabel("decode window (s)"); ax.set_ylabel("instant vs counter (%)"); ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(out, "decode_error.pdf")); plt.close(fig)
print("figures written")
