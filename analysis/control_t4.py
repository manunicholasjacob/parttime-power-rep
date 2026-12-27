"""Analysis of the T4 polling control as registered in amendment A9.

python control_t4.py DIR      (DIR holds square/control.json, square/visit_*.npz, decode/control_decode.json, decode/dvisit_*.npz)
Writes DIR/control_results.json and prints the verdict of P1 to P9.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit
from ptfit import StepHold
BITS = 0x8 | 0x20 | 0x40 | 0x80
TARGET = {"S350": (250, 1e9), "S50": (35, 65), "S10": (7, 13), "C0": (0, 1e9)}


def W(c):   # counter pair -> mean power W
    (ta, ea), (tb, eb) = c
    return (eb - ea) / ((tb - ta) / 1e9) / 1e3


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def visit_ok(z, arm, t0, t1):
    ht, hr = z["h_t"], z["h_r"]; m = (ht >= t0) & (ht <= t1) & (hr >= 0)
    thermal = bool(np.any(hr[m] & BITS))
    if arm == "C0":
        return not thermal, None
    t = z["t_ns"][(z["t_ns"] >= t0) & (z["t_ns"] <= t1)]
    rate = (len(t) - 1) / ((t[-1] - t[0]) / 1e9) if len(t) > 2 else 0.0
    lo, hi = TARGET[arm]
    return (not thermal) and lo <= rate <= hi, rate


def square(d):
    C = json.load(open(os.path.join(d, "square", "control.json")))
    per = {a: {"idle_w": [], "idle_reading_w": [], "lvl3": [], "lvl20": [], "lvl3_ctr": [], "lvl20_ctr": [], "plateau": [],
               "plateau_ctr": [], "height3": [], "tu": [], "swing08": [], "rise90": [], "rate": [], "sm_idle": [],
               "sm_off20": [], "temp": [], "excluded_windows": 0} for a in ("S350", "S50", "S10", "C0")}
    for V in C["visits"]:
        arm = V["arm"]; z = np.load(os.path.join(d, "square", V["file"])); P = per[arm]
        t, iv = z["t_ns"], z["in_mw"]
        SH = StepHold(t, iv) if arm != "C0" and (iv >= 0).sum() > 2 else None
        I = V["windows"]["I"]
        ok, rate = visit_ok(z, arm, I["t0"], I["t1"])
        if rate is not None:
            P["rate"].append(rate)
        if ok:
            P["idle_w"].append(W(I["ctr"]))
            if SH:
                P["idle_reading_w"].append(SH.integral_mj(I["t0"], I["t1"]) / ((I["t1"] - I["t0"]) / 1e9) / 1e3)
            hm = (z["h_t"] >= I["t0"]) & (z["h_t"] <= I["t1"]); P["sm_idle"].append(med(z["h_sm"][hm]))
        else:
            P["excluded_windows"] += 1
        K = V["windows"]["K"]
        prev_off = 30   # the first step follows the idle window
        for i, s in enumerate(K):
            on0, on1 = s["on"]; o0, o1 = s["off"]
            ok, _ = visit_ok(z, arm, on0 - int(1e9), o1)
            if not ok:
                P["excluded_windows"] += 1; prev_off = s["off_s"]; continue
            P["plateau_ctr"].append(W(s["ctr_on"]))
            key = "lvl3_ctr" if s["off_s"] == 3 else "lvl20_ctr"
            P[key].append(W(s["ctr_off"]))
            if s["off_s"] == 20:
                hm = (z["h_t"] >= o1 - int(5e9)) & (z["h_t"] <= o1); P["sm_off20"].append(med(z["h_sm"][hm]))
            if SH:
                m_pl = (t >= on1 - int(1e9)) & (t <= on1) & (iv >= 0)
                plateau = float(np.median(iv[m_pl])) / 1e3 if m_pl.any() else float("nan")
                before = SH.value_at(on0 - 1) / 1e3
                P["plateau"].append(plateau)
                if prev_off == 3:
                    P["lvl3"].append(float(before)); P["height3"].append(plateau - float(before))
                elif prev_off == 20:
                    P["lvl20"].append(float(before))
                if s["off_s"] == 20 and i == len(K) - 1:
                    P["lvl20"].append(float(SH.value_at(o1 - 1) / 1e3))
                lo, hi = float(before) * 1e3, plateau * 1e3
                seg = (t >= on0) & (t <= on1) & (iv >= 0)
                if hi > lo and seg.any():
                    fr = (iv[seg] - lo) / (hi - lo)
                    if np.any(fr >= 0.9):
                        P["rise90"].append(float((t[seg][np.argmax(fr >= 0.9)] - on0) / 1e6))
            prev_off = s["off_s"]
        hm = np.ones(len(z["h_t"]), bool); P["temp"].append(med(z["h_temp"][hm]))
        if SH and "Q" in V["windows"]:
            u, v = ptfit.changes(t, iv); u, v, _ = ptfit.merge_doublets(u, v)
            P["tu"].append(ptfit.update_period_ms(u))
            for r in V["windows"]["Q"]:
                if r["f"] != 0.8:
                    continue
                a0, a1 = r["iv"][0][0] + int(1e9), r["iv"][-1][1]
                x = iv[(t >= a0) & (t <= a1) & (iv >= 0)] / 1e3
                if len(x) > 10:
                    P["swing08"].append(float(np.percentile(x, 95) - np.percentile(x, 5)))
    S = {a: {k: (med(v) if isinstance(v, list) else v) for k, v in P.items()} for a, P in per.items()}
    for a in S:
        S[a]["n_idle"] = len(per[a]["idle_w"]); S[a]["n_lvl3"] = len(per[a]["lvl3"]); S[a]["n_lvl20"] = len(per[a]["lvl20"])
    return S, per


def decode(d):
    J = os.path.join(d, "decode", "control_decode.json")
    if not os.path.exists(J):
        return None
    C = json.load(open(J)); out = {}
    for V in C["visits"]:
        arm = V["arm"]; z = np.load(os.path.join(d, "decode", V["file"])); SH = StepHold(z["t_ns"], z["in_mw"])
        ok, rate = visit_ok(z, arm, V["reqs"][0]["t_req"], V["reqs"][-1]["tok_t"][-1])
        o = out.setdefault(arm, {"err16": [], "err64": [], "ctr1024": [], "rates": [], "excluded_visits": 0})
        o["rates"].append(rate)
        if not ok:
            o["excluded_visits"] += 1; continue
        for r in V["reqs"]:
            tt = r["tok_t"]
            if len(tt) < 2 or not r.get("ctr_first") or not r.get("ctr_last"):
                continue
            steps = len(tt) - 1
            ctr = (r["ctr_last"][1] - r["ctr_first"][1]) / steps
            inst = SH.integral_mj(tt[0], tt[-1]) / steps
            if r["n_req"] == 16:
                o["err16"].append(inst / ctr - 1)
            elif r["n_req"] == 64:
                o["err64"].append(inst / ctr - 1)
            elif r["n_req"] == 1024:
                o["ctr1024"].append(ctr)
    res = {}
    for arm, o in out.items():
        res[arm] = {"abs16_med": med(np.abs(o["err16"])), "err16_med": med(o["err16"]), "n16": len(o["err16"]),
                    "abs64_med": med(np.abs(o["err64"])), "ctr1024_med": med(o["ctr1024"]), "n1024": len(o["ctr1024"]),
                    "rate_med": med([x for x in o["rates"] if x]), "excluded_visits": o["excluded_visits"],
                    "err16_all": o["err16"]}
    return res


def verdicts(S, D):
    r = lambda a, b: a / b - 1
    V = {}
    V["P1"] = {"S350_vs_C0": r(S["S350"]["idle_w"], S["C0"]["idle_w"]), "S50_vs_C0": r(S["S50"]["idle_w"], S["C0"]["idle_w"]),
               "S10_vs_C0": r(S["S10"]["idle_w"], S["C0"]["idle_w"])}
    V["P1"]["held"] = V["P1"]["S350_vs_C0"] >= 0.30 and abs(V["P1"]["S50_vs_C0"]) <= 0.05 and abs(V["P1"]["S10_vs_C0"]) <= 0.05
    V["P2a"] = {"S350_vs_S10": r(S["S350"]["lvl20"], S["S10"]["lvl20"])}; V["P2a"]["held"] = V["P2a"]["S350_vs_S10"] >= 0.30
    V["P2b"] = {"S350_vs_S10": r(S["S350"]["lvl3"], S["S10"]["lvl3"])}; V["P2b"]["held"] = abs(V["P2b"]["S350_vs_S10"]) <= 0.10
    V["P3"] = {"S350_vs_S10": r(S["S350"]["plateau"], S["S10"]["plateau"]), "S350_vs_S50": r(S["S350"]["plateau"], S["S50"]["plateau"])}
    V["P3"]["held"] = abs(V["P3"]["S350_vs_S10"]) <= 0.03 and abs(V["P3"]["S350_vs_S50"]) <= 0.03
    V["P4"] = {"S350_vs_S10": r(S["S350"]["height3"], S["S10"]["height3"])}; V["P4"]["held"] = abs(V["P4"]["S350_vs_S10"]) <= 0.10
    V["P5"] = {"S350_vs_S50": r(S["S350"]["tu"], S["S50"]["tu"])}; V["P5"]["held"] = abs(V["P5"]["S350_vs_S50"]) <= 0.05
    V["P6"] = {"S50_vs_S350": r(S["S50"]["swing08"], S["S350"]["swing08"])}; V["P6"]["held"] = abs(V["P6"]["S50_vs_S350"]) <= 0.20
    V["P7"] = {"diff_ms": S["S350"]["rise90"] - S["S50"]["rise90"]}; V["P7"]["held"] = abs(V["P7"]["diff_ms"]) < 20
    if D and "S350" in D and "S50" in D:
        V["P8"] = {"S50_minus_S350_points": 100 * (D["S50"]["abs16_med"] - D["S350"]["abs16_med"])}
        V["P8"]["held"] = abs(V["P8"]["S50_minus_S350_points"]) < 10
        V["P9"] = {"S350_vs_S50": r(D["S350"]["ctr1024_med"], D["S50"]["ctr1024_med"])}
        V["P9"]["held"] = abs(V["P9"]["S350_vs_S50"]) <= 0.03
    return V


if __name__ == "__main__":
    d = sys.argv[1]
    S, per = square(d); D = decode(d); V = verdicts(S, D)
    json.dump({"square": S, "decode": D, "verdicts": V}, open(os.path.join(d, "control_results.json"), "w"), indent=1, default=float)
    for a, s in S.items():
        print(a, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
    if D:
        for a, s in D.items():
            print("decode", a, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "err16_all"})
    for k, v in V.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
