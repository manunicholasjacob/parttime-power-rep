"""Offline analysis of one device session (PREREG.md sections 4 and 5).

python analyze.py DEVICE_DIR LABEL [--pascal]
DEVICE_DIR holds square/ and decode/ as written by the harness. Writes DEVICE_DIR/results.json.
"""
import argparse, json, os, random, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import ptfit
from ptfit import StepHold
import refit

FRACS = [2 / 3, 3 / 4, 4 / 5, 6 / 5, 5 / 4, 4 / 3]


def ivload(p):
    z = np.load(p)
    return {k: [tuple(map(int, r)) for r in z[k]] for k in z.files}


def cols(tr):
    c = {"pd": tr["pd_mw"]}
    if tr["meta"].get("inst_supported"):
        c["inst"] = tr["in_mw"]
    return c


def stats(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()),
            "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
            "min": float(x.min()), "max": float(x.max()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("label"); ap.add_argument("--pascal", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    a = ap.parse_args()
    SQ = os.path.join(a.dir, "square")
    S = json.load(open(os.path.join(SQ, "square.json")))
    out = {"label": a.label, "meta": S.get("meta"), "burner": S.get("burner"), "Tu_runtime_ms": S.get("Tu_ms")}
    poll_lim = 2.0 if a.pascal else 5.0

    # ---- A
    A = {}
    trA1, trA2 = ptfit.load(os.path.join(SQ, "A1.npz")), ptfit.load(os.path.join(SQ, "A2.npz"))
    for name in cols(trA1):
        u1, _ = ptfit.changes(trA1["t_ns"], cols(trA1)[name]); u2, _ = ptfit.changes(trA2["t_ns"], cols(trA2)[name])
        A[name] = {"A1_ms": ptfit.update_period_ms(u1), "A2_ms": ptfit.update_period_ms(u2),
                   "A1_intervals": stats(np.diff(u1) / 1e6), "A2_intervals": stats(np.diff(u2) / 1e6)}
    e_up = ptfit.counter_update_ms(trA1["t_ns"], trA1["e_mj"]) if trA1["meta"].get("energy_supported") else None
    out["A"] = A
    out["counter_update_ms"] = e_up
    out["poll_ms_median"] = float(np.median(np.diff(trA1["t_ns"])) / 1e6)
    prim = "inst" if "inst" in A else "pd"
    out["primary_reading"] = prim
    Tu = {}
    for name in A:
        t1, t2 = A[name]["A1_ms"], A[name]["A2_ms"]
        Tu[name] = t2 if (np.isfinite(t2) and (not np.isfinite(t1) or abs(t1 - t2) > 0.2 * t2)) else t1
    out["Tu_ms"] = Tu

    # ---- B
    B = {name: [] for name in A}
    excl = {"thermal_or_hw": 0, "poll": 0}
    for fi, f in enumerate(FRACS):
        p = os.path.join(SQ, f"B{fi}.npz")
        if not os.path.exists(p):
            continue
        tr = ptfit.load(p); ivs = ivload(os.path.join(SQ, f"B{fi}_iv.npz"))
        runs = [ivs[k] for k in sorted(ivs, key=lambda s: int(s[3:]))]
        allv = sorted(x for r in runs for x in r)
        for name, col in cols(tr).items():
            T = Tu[name]
            Wg = np.unique(np.concatenate([np.arange(1, 2 * T, 0.5 if T < 200 else 2.0), np.arange(2 * T, 1500, 10)]))
            dg = np.arange(0, max(T, 150.0), 0.5 if T < 200 else 2.0)
            u, v = ptfit.changes(tr["t_ns"], col)
            for r, iv in enumerate(runs):
                t0, t1 = iv[0][0] + int(1e9), iv[-1][1]
                tt = tr["t_ns"][(tr["t_ns"] >= t0) & (tr["t_ns"] <= t1)]
                if len(tt) > 2 and np.median(np.diff(tt)) / 1e6 > poll_lim:
                    excl["poll"] += 1; continue
                if ptfit.excluded(tr, t0, t1):
                    excl["thermal_or_hw"] += 1; continue
                m = (u >= t0) & (u <= t1)
                if m.sum() < 6:
                    continue
                fit = ptfit.fit_window(u[m], v[m], allv, Wg, dg, refine=not a.no_refine)
                fit.update({"f": f, "run": r})
                B[name].append(fit)
    out["B_excluded_runs"] = excl
    out["B"] = {}
    for name, fits in B.items():
        W = [x["W_ms"] for x in fits]; d = [x["d_ms"] for x in fits]; r2 = [x["r2"] for x in fits]
        perf = {}
        for f in FRACS:
            ww = [x["W_ms"] for x in fits if abs(x["f"] - f) < 1e-9]
            perf["%.3f" % f] = stats(ww)
        out["B"][name] = {"W_ms": stats(W), "d_ms": stats(d), "r2": stats(r2), "per_fraction": perf,
                          "coverage": (min(np.median(W) / Tu[name], 1.0) if W else None), "n_fits": len(fits)}

    # ---- B, amendment A4: identified fit with bounded amplitudes (replaces the free-amplitude fit above)
    out["B_free_superseded"] = out["B"]
    trC = ptfit.load(os.path.join(SQ, "C.npz")); st = ivload(os.path.join(SQ, "C_iv.npz"))["steps"]
    out["B"] = {}
    for name, key in (("inst", "in_mw"), ("pd", "pd_mw")):
        if name not in A:
            continue
        lo_c, hi_c, _, _ = refit.step_levels(trC, trC[key], st)
        bf = refit.bounded_fits(SQ, name, key, Tu[name], lo_c, hi_c)
        sm = refit.summarise(bf["fits"], Tu[name]) if bf["fits"] else None
        if sm is None:
            continue
        probe_max = max(FRACS) * Tu[name]
        ident = sm["W_ms"]["median"] < probe_max
        out["B"][name] = {"W_ms": sm["W_ms"], "d_ms": sm["d_ms"], "r2": sm["r2"],
                          "per_fraction_W_median": sm["per_fraction_W_median"], "n_at_bound": sm["n_at_bound"],
                          "coverage": sm["coverage"] if ident else None, "identified": bool(ident),
                          "n_fits": len(bf["fits"]), "bounds_mw": bf["bounds_mw"], "merged_doublets": bf["merged_doublets"],
                          "step_lo_mw": lo_c, "step_hi_mw": hi_c, "profile": bf["profile"],
                          "fits": [{k: x[k] for k in ("f", "run", "W_ms", "d_ms", "lo_mw", "hi_mw", "r2", "at_bound")} for x in bf["fits"]]}

    # ---- C
    out["C"] = {}
    for name, col in cols(trC).items():
        rt = ptfit.rise_times(trC["t_ns"], col, [s for s, _ in st], [e for _, e in st])
        out["C"][name] = {"t10_ms": stats([x.get("t10_ms", np.nan) for x in rt]),
                          "t90_ms": stats([x.get("t90_ms", np.nan) for x in rt]),
                          "ramp_r2": stats([x.get("ramp_r2", np.nan) for x in rt]),
                          "lo_mw": stats([x["lo_mw"] for x in rt]), "hi_mw": stats([x["hi_mw"] for x in rt])}
    # R3a sensitivity (A4 item 5): power.draw rise with the baseline taken as the held idle level at onset
    if "pd" in out["C"]:
        lo_h, hi_h, _, _ = refit.step_levels(trC, trC["pd_mw"], st)
        t = trC["t_ns"]; v = trC["pd_mw"].astype(float); sens = []
        for s0, e0 in st:
            seg = (t >= s0 + 70e6) & (t <= e0)      # after the update that still reflects the idle before onset
            fr = (v[seg] - lo_h) / (hi_h - lo_h)
            tt = (t[seg] - s0) / 1e6
            i10 = np.argmax(fr >= 0.1) if np.any(fr >= 0.1) else None
            i90 = np.argmax(fr >= 0.9) if np.any(fr >= 0.9) else None
            if i10 is not None and i90 is not None:
                sens.append((tt[i90] - tt[i10]) / 1000.0)
        out["C"]["pd"]["rise10_90_s_heldbaseline"] = stats(sens)
        out["C"]["pd"]["held_lo_mw"] = lo_h
    rise90 = out["C"][prim]["t90_ms"].get("median", Tu[prim])
    skip_ms = max(Tu[prim], rise90 if np.isfinite(rise90) else 0)
    W_prim = out["B"][prim]["W_ms"].get("median", float("nan"))
    d_prim = out["B"][prim]["d_ms"].get("median", 0.0)
    out["skip_ms"], out["shift_ms"] = skip_ms, d_prim

    # ---- D
    out["D"] = {}
    counter_ok = None
    for Dms in ("25", "100"):
        p = os.path.join(SQ, f"D{Dms}.npz")
        if not os.path.exists(p):
            continue
        tr = ptfit.load(p); iv = ivload(os.path.join(SQ, f"D{Dms}_iv.npz"))
        c = cols(tr)
        SH = {n: StepHold(tr["t_ns"], v) for n, v in c.items()}
        SHs = StepHold(tr["t_ns"], c[prim], shift_ns=d_prim * 1e6)
        ref = iv["ref"]; rs, re_ = ref[0][0], ref[-1][1]
        if "ref_lead" in iv:          # amendment A2 layout: lead-in already dropped, counter read at the ends
            kept_ref = ref
        else:
            kept_ref = [x for x in ref if x[0] >= rs + skip_ms * 1e6]
        ref_inst = sum(SH[prim].integral_mj(s, e) for s, e in kept_ref) / len(kept_ref)
        inst_mean_w = SH[prim].integral_mj(kept_ref[0][0], re_) / ((re_ - kept_ref[0][0]) / 1e9) / 1e3
        ref_ctr = cw = float("nan")
        if "ctr" in iv and iv["ctr"][0][1] >= 0:
            (t1c, e1c), (t2c, e2c) = iv["ctr"]
            cw = (e2c - e1c) / ((t2c - t1c) / 1e9) / 1e3
            inst_mean_w = SH[prim].integral_mj(t1c, t2c) / ((t2c - t1c) / 1e9) / 1e3
            ref_ctr = (e2c - e1c) / len(kept_ref)
        elif tr["meta"].get("energy_supported") and (tr["e_mj"] >= 0).sum() > 2:
            dE = ptfit.counter_delta_mj(tr["t_ns"], tr["e_mj"], kept_ref[0][0], re_)
            cw = dE / ((re_ - kept_ref[0][0]) / 1e9) / 1e3
            ref_ctr = dE / len(kept_ref)
        valid = bool(np.isfinite(cw) and abs(cw / inst_mean_w - 1) <= 0.20)
        counter_ok = valid if counter_ok is None else (counter_ok and valid)
        E_ref = ref_ctr if valid else ref_inst
        naive = {n: [SH[n].integral_mj(s, e) for s, e in iv["naive"]] for n in c}
        naive_shift = [SHs.integral_mj(s, e) for s, e in iv["naive"]]
        trials = [iv[k] for k in sorted(k for k in iv if k.startswith("trial"))]
        gp = []
        for t in trials:
            ts = t[0][0]
            kept = [x for x in t if x[0] >= ts + skip_ms * 1e6]
            gp.append(sum(SHs.integral_mj(s, e) for s, e in kept) / len(kept))
        gp_noshift = []
        for t in trials:
            ts = t[0][0]
            kept = [x for x in t if x[0] >= ts + skip_ms * 1e6]
            gp_noshift.append(sum(SH[prim].integral_mj(s, e) for s, e in kept) / len(kept))
        dur = np.median([(e - s) / 1e6 for s, e in iv["naive"]])
        rec = {"D_host_ms": float(dur), "E_ref_mj": E_ref, "ref_source": "ctr" if valid else "inst_block",
               "ref_ctr_mj": ref_ctr, "ref_inst_mj": ref_inst, "counter_w": cw, "inst_w": inst_mean_w,
               "counter_valid": valid, "delays": None}
        for n in c:
            x = np.asarray(naive[n]) / E_ref - 1
            rec[f"naive_{n}"] = {"rel_err": stats(x), "abs_err": stats(np.abs(x)),
                                 "cv": float(np.std(naive[n], ddof=1) / np.mean(naive[n]))}
        xs = np.asarray(naive_shift) / E_ref - 1
        rec["naive_shifted"] = {"rel_err": stats(xs), "abs_err": stats(np.abs(xs)),
                                "cv": float(np.std(naive_shift, ddof=1) / np.mean(naive_shift))}
        rec["delays"] = (S.get("D", {}).get(Dms, {}) or {}).get("delays")
        g = np.asarray(gp)
        rec["gp"] = {"trials_mj": gp, "mean_mj": float(g.mean()), "rel_err": float(g.mean() / E_ref - 1),
                     "cv": float(g.std(ddof=1) / g.mean()) if len(g) > 1 else None}
        gn = np.asarray(gp_noshift)
        rec["gp_vs_inst_ref"] = float(g.mean() / ref_inst - 1)
        rec["gp_noshift"] = {"mean_mj": float(gn.mean()), "rel_err": float(gn.mean() / E_ref - 1),
                             "cv": float(gn.std(ddof=1) / gn.mean()) if len(gn) > 1 else None}
        out["D"][Dms] = rec
    out["counter_valid"] = counter_ok

    # ---- F
    if False and S.get("F"):   # stage F removed from the study (amendment A3)
        trF = ptfit.load(os.path.join(SQ, "F.npz"))
        SHF = StepHold(trF["t_ns"], cols(trF)[prim])
        Fo = []
        for seg in S["F"]:
            r0, r1 = seg["reads"][0], seg["reads"][-1]
            if not r0 or not r1:
                continue
            cw_ = (r1[1] - r0[1]) / ((r1[0] - r0[0]) / 1e9) / 1e3
            iw_ = SHF.integral_mj(r0[0], r1[0]) / ((r1[0] - r0[0]) / 1e9) / 1e3
            Fo.append({"state": seg["state"], "rate_hz": seg["rate_hz"], "n_reads": len(seg["reads"]),
                       "counter_w": cw_, "inst_w": iw_, "ratio": cw_ / iw_})
        out["F"] = Fo
        for x in Fo:
            print("F", x["state"], x["rate_hz"], "ctr %.1f W inst %.1f W ratio %.2f" % (x["counter_w"], x["inst_w"], x["ratio"]))

    # ---- E
    DE = os.path.join(a.dir, "decode", "decode.json")
    if os.path.exists(DE):
        out["E"] = decode(a.dir, json.load(open(DE)), prim, d_prim, skip_ms, counter_ok)
    json.dump(out, open(os.path.join(a.dir, "results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("label", "primary_reading", "Tu_ms", "counter_update_ms",
                                          "poll_ms_median", "counter_valid")}, default=float))
    for name in out["B"]:
        print("B", name, "W", out["B"][name]["W_ms"].get("median"), "d", out["B"][name]["d_ms"].get("median"),
              "cov", out["B"][name]["coverage"], "n", out["B"][name]["n_fits"])
    for name in out["C"]:
        print("C", name, "t10", out["C"][name]["t10_ms"].get("median"), "t90", out["C"][name]["t90_ms"].get("median"),
              "r2", out["C"][name]["ramp_r2"].get("median"))
    for Dms, r in out["D"].items():
        print("D", Dms, "ref", r["ref_source"], round(r["E_ref_mj"], 1), "ctrW %.2f instW %.2f" % (r["counter_w"], r["inst_w"]),
              "naive abs med %.3f cv %.3f" % (r[f"naive_{prim}"]["abs_err"].get("median", np.nan), r[f"naive_{prim}"]["cv"]),
              "gp err %.3f cv %s" % (r["gp"]["rel_err"], r["gp"]["cv"]))


def decode(d, R, prim, d_ms, skip_ms, counter_ok):
    rng = random.Random(7)
    res = {}
    for label, M in R["models"].items():
        tr = ptfit.load(os.path.join(d, "decode", f"E_{label}.npz"))
        c = cols(tr)
        SH = {n: StepHold(tr["t_ns"], v) for n, v in c.items()}
        SHs = StepHold(tr["t_ns"], c[prim], shift_ns=d_ms * 1e6)
        has_e = bool(tr["meta"].get("energy_supported")) and bool(counter_ok)
        pd = SH["pd"]

        def smi1(a, b, steps):
            vals = []
            for _ in range(200):
                ph = rng.uniform(0, 1e9)
                k0 = int(np.ceil((a - ph) / 1e9)); k1 = int(np.floor((b - ph) / 1e9))
                ts = [ph + k * 1e9 for k in range(k0, k1 + 1)]
                if not ts:
                    ts = [ph + k0 * 1e9]   # first sample after the window
                if ts[-1] > pd.t_end:
                    continue
                vals.append(float(np.mean(pd.value_at(np.asarray(ts)))) * (b - a) * 1e-9 / steps)
            return vals

        rows = []
        for kind, reqs in (("win", M["reqs"]), ("gp", M["gp"])):
            for r in reqs:
                tt = r["tok_t"]
                if len(tt) < 2:
                    continue
                a, b = tt[0], tt[-1]; steps = len(tt) - 1
                row = {"kind": kind, "n": r["n_req"], "dur_s": (b - a) / 1e9, "steps": steps,
                       "inst": SH[prim].integral_mj(a, b) / steps, "pd": pd.integral_mj(a, b) / steps}
                if has_e and r.get("ctr_first") and r.get("ctr_last"):
                    (ta, ea), (tb, eb) = r["ctr_first"], r["ctr_last"]
                    row["ctr"] = (eb - ea) / steps
                    row["ctr_span_s"] = (tb - ta) / 1e9
                elif has_e and (tr["e_mj"] >= 0).sum() > 2:
                    row["ctr"] = ptfit.counter_delta_mj(tr["t_ns"], tr["e_mj"], a, b) / steps
                sm = smi1(a, b, steps)
                row["smi1_median"] = float(np.median(sm)) if sm else float("nan")
                row["smi1_all"] = sm
                if kind == "gp":
                    j = int(np.searchsorted(np.asarray(tt), a + skip_ms * 1e6))
                    if j < len(tt) - 2:
                        row["gp_tok"] = SHs.integral_mj(tt[j], b) / (len(tt) - 1 - j)
                rows.append(row)
        gp_val = float(np.mean([x["gp_tok"] for x in rows if "gp_tok" in x])) if any("gp_tok" in x for x in rows) else float("nan")
        refname = "ctr" if has_e else "gp"
        summ = {"ref": refname, "gp_mj_per_tok": gp_val, "rate_tok_s": M.get("warm_tok_s"), "by_n": {}}
        for n in sorted({x["n"] for x in rows if x["kind"] == "win"}) + ["gp", "ge5s"]:
            if n == "gp":
                sel = [x for x in rows if x["kind"] == "gp"]
            elif n == "ge5s":
                sel = [x for x in rows if x["dur_s"] >= 5.0]
            else:
                sel = [x for x in rows if x["kind"] == "win" and x["n"] == n]
            if not sel:
                continue
            ent = {"count": len(sel), "dur_s": stats([x["dur_s"] for x in sel])}
            for m in ("inst", "pd", "smi1_median", "ctr"):
                if m == "ctr" and not has_e:
                    continue
                ent[m + "_mj"] = stats([x.get(m, float("nan")) for x in sel])
                ref = [x.get("ctr", float("nan")) if has_e else gp_val for x in sel]
                if m != "ctr" or not has_e:
                    err = [x[m] / rr - 1 for x, rr in zip(sel, ref)]
                    ent[m + "_err"] = stats(err); ent[m + "_abs_err"] = stats(np.abs(err))
            if "smi1_all" in sel[0]:
                allerr = [v / (x.get("ctr", float("nan")) if has_e else gp_val) - 1 for x in sel for v in x["smi1_all"]]
                ent["smi1_phase_abs_err"] = stats(np.abs(allerr))
            summ["by_n"][str(n)] = ent
        if has_e:
            c1024 = [x["ctr"] for x in rows if x["kind"] == "win" and x["n"] == 1024 and "ctr" in x]
            summ["gp_vs_ctr1024"] = gp_val / float(np.median(c1024)) - 1 if c1024 else None
        for x in rows:
            x.pop("smi1_all", None)
        res[label] = {"summary": summ, "rows": rows}
        print("E", label, "ref", refname, "gp %.2f mJ/tok" % gp_val,
              {k: (round(v.get("inst_abs_err", {}).get("median", np.nan), 3),
                   round(v.get("smi1_median_abs_err", {}).get("median", np.nan), 3)) for k, v in summ["by_n"].items()})
    return res


if __name__ == "__main__":
    main()
