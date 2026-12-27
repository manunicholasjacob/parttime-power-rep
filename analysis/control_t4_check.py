"""Second route for the T4 polling control (amendment A9): separate code for the quantities behind P1 to P9.
No ptfit; own change detection, own step-hold integration (cumulative sums), own percentiles.
python control_t4_check.py DIR  -> prints the same quantities as control_t4.py for comparison."""
import json, os, sys
import numpy as np
BITS = 0x8 | 0x20 | 0x40 | 0x80
LIM = {"S350": (250, 1e9), "S50": (35, 65), "S10": (7, 13), "C0": (0, 1e9)}
d = sys.argv[1]


def pct(x, p):
    x = sorted(x); k = (len(x) - 1) * p / 100.0; f = int(k); c = min(f + 1, len(x) - 1)
    return x[f] + (x[c] - x[f]) * (k - f)


def ok(z, arm, a, b):
    m = (z["h_t"] >= a) & (z["h_t"] <= b)
    if np.any((z["h_r"][m] >= 0) & ((z["h_r"][m] & BITS) != 0)):
        return False
    if arm == "C0":
        return True
    n = int(((z["t_ns"] >= a) & (z["t_ns"] <= b)).sum())
    rate = n / ((b - a) / 1e9)
    return LIM[arm][0] <= rate * 1.0 <= LIM[arm][1] * 1.05


class Held:
    def __init__(s, t, v):
        keep = v >= 0; t = t[keep].astype(float); v = v[keep].astype(float)
        idx = [0] + [i for i in range(1, len(v)) if v[i] != v[i - 1]]
        s.u = np.array([t[0]] + [(t[i - 1] + t[i]) / 2 for i in idx[1:]]); s.v = v[idx]
        s.C = np.concatenate([[0.0], np.cumsum(np.diff(s.u) * s.v[:-1])])
    def at(s, x):
        return s.v[max(0, np.searchsorted(s.u, x, side="right") - 1)]
    def E(s, a, b):
        def F(x):
            j = max(0, np.searchsorted(s.u, x, side="right") - 1); return s.C[j] + (x - s.u[j]) * s.v[j]
        return (F(b) - F(a)) * 1e-9


C = json.load(open(os.path.join(d, "square", "control.json")))
Q = {}
for V in C["visits"]:
    arm = V["arm"]; z = np.load(os.path.join(d, "square", V["file"])); o = Q.setdefault(arm, {k: [] for k in ("idle", "lvl3", "lvl20", "plateau", "tu", "swing")})
    I = V["windows"]["I"]
    if ok(z, arm, I["t0"], I["t1"]):
        (ta, ea), (tb, eb) = I["ctr"]; o["idle"].append((eb - ea) / ((tb - ta) / 1e9) / 1e3)
    if arm == "C0":
        continue
    t, v = z["t_ns"], z["in_mw"]; h = Held(t, v)
    prev = 30
    K = V["windows"]["K"]
    for i, s in enumerate(K):
        on0, on1 = s["on"]; o0, o1 = s["off"]
        if ok(z, arm, on0 - int(1e9), o1):
            pl = v[(t >= on1 - int(1e9)) & (t <= on1) & (v >= 0)]
            o["plateau"].append(float(np.median(pl)) / 1e3)
            if prev == 3:
                o["lvl3"].append(h.at(on0 - 1) / 1e3)
            elif prev == 20:
                o["lvl20"].append(h.at(on0 - 1) / 1e3)
            if i == len(K) - 1:
                o["lvl20"].append(h.at(o1 - 1) / 1e3)
        prev = s["off_s"]
    if "Q" in V["windows"]:
        ch = []; vv = v[v >= 0]; tt = t[v >= 0]
        for i in range(1, len(vv)):
            if vv[i] != vv[i - 1]:
                m = (tt[i - 1] + tt[i]) / 2
                if ch and m - ch[-1] < 5e6:
                    ch[-1] = m
                else:
                    ch.append(m)
        o["tu"].append(float(np.median(np.diff(ch))) / 1e6)
        for r in V["windows"]["Q"]:
            if r["f"] == 0.8:
                a0, a1 = r["iv"][0][0] + int(1e9), r["iv"][-1][1]
                x = list(v[(t >= a0) & (t <= a1) & (v >= 0)] / 1e3)
                if len(x) > 10:
                    o["swing"].append(pct(x, 95) - pct(x, 5))
for arm, o in Q.items():
    print(arm, {k: (round(float(np.median(x)), 2) if x else None) for k, x in o.items()}, {k: len(x) for k, x in o.items()})
J = os.path.join(d, "decode", "control_decode.json")
if os.path.exists(J):
    D = json.load(open(J)); R = {}
    for V in D["visits"]:
        z = np.load(os.path.join(d, "decode", V["file"])); h = Held(z["t_ns"], z["in_mw"]); o = R.setdefault(V["arm"], {"e16": [], "c1024": []})
        if not ok(z, V["arm"], V["reqs"][0]["t_req"], V["reqs"][-1]["tok_t"][-1]):
            continue
        for r in V["reqs"]:
            tt = r["tok_t"]
            if len(tt) < 2 or not r.get("ctr_first"):
                continue
            n = len(tt) - 1; c = (r["ctr_last"][1] - r["ctr_first"][1]) / n
            if r["n_req"] == 16:
                o["e16"].append(abs(h.E(tt[0], tt[-1]) / n / c - 1))
            if r["n_req"] == 1024:
                o["c1024"].append(c)
    for arm, o in R.items():
        print("decode", arm, "abs16 median", round(float(np.median(o["e16"])), 4) if o["e16"] else None, "ctr1024 median",
              round(float(np.median(o["c1024"])), 2) if o["c1024"] else None, len(o["e16"]), len(o["c1024"]))
