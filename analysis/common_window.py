"""Post hoc window analyses of stage B (amendment A8): one window and delay common to all runs of a session, and the
dependence of the per-run fit on its search grid. Neither replaces the registered or the amended per-run fit.

python common_window.py            writes data/common_window.json

Common fit: for every (W, d) on a lattice the amplitudes of each run are solved inside the bounds of amendment A4, each
run's squared error is divided by that run's total sum of squares, and the mean over the runs is minimised. A probe
period fixes d only modulo that period, so the six periods together separate W from d where a single run cannot.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harness")); sys.path.insert(0, HERE)
import ptfit, refit

DATA = os.path.join(HERE, "..", "data")


def runs_of(sq, key, excluded):
    """(period index, reading times in ns, readings in mW, cumulative on-time function) for every kept run."""
    out = []
    for fi, f in enumerate(refit.FRACS):
        tr = ptfit.load(os.path.join(sq, f"B{fi}.npz")); z = np.load(os.path.join(sq, f"B{fi}_iv.npz"))
        ks = sorted(z.files, key=lambda s: int(s[3:]))
        H = ptfit.H_builder(np.array(sorted(tuple(map(int, r)) for k in ks for r in z[k])))
        u, v = ptfit.changes(tr["t_ns"], tr[key]); u, v, _ = ptfit.merge_doublets(u, v)
        for k in ks:
            if (round(f, 3), int(k[3:])) in excluded:
                continue
            m = (u >= z[k][0][0] + int(1e9)) & (u <= z[k][-1][1])
            out.append((fi, u[m].astype(float), v[m].astype(float), H))
    return out


def sse_grid(u, v, H, step, W, d, lo, hi):
    """Bounded least squares on the (W, d) lattice; W and d are integer multiples of step (ms). Returns SSE / SStot."""
    off = np.arange(d.min(), d.max() + W.max() + 1)
    h = np.array([H(u - o * step * 1e6) for o in off]); base = h[d - off[0]]
    S = np.empty((len(W), len(d))); vv = (v * v).sum()
    for i, w in enumerate(W):
        F = (base - h[d + w - off[0]]) / (w * step * 1e6); G = 1 - F
        gg, ff, gf, gv, fv = (G * G).sum(1), (F * F).sum(1), (G * F).sum(1), (G * v).sum(1), (F * v).sum(1)
        e = lambda a, b: vv - 2 * a * gv - 2 * b * fv + a * a * gg + 2 * a * b * gf + b * b * ff
        det = np.maximum(gg * ff - gf * gf, 1e-9)
        a0, b0 = (gv * ff - fv * gf) / det, (fv * gg - gv * gf) / det
        c = [np.where((a0 >= lo[0]) & (a0 <= lo[1]) & (b0 >= hi[0]) & (b0 <= hi[1]), e(a0, b0), np.inf)]
        for a in lo:
            c.append(e(a, np.clip((fv - a * gf) / np.maximum(ff, 1e-9), *hi)))
        for b in hi:
            c.append(e(np.clip((gv - b * gf) / np.maximum(gg, 1e-9), *lo), b))
        S[i] = np.min(c, axis=0)
    return S / ((v - v.mean()) ** 2).sum()


def analyse(runs, step, W, d, lo, hi, Tu):
    """Three ways to choose the window from the same lattice of errors."""
    pc = np.zeros((6, len(W), len(d))); pr = np.zeros((6, len(W))); one = []; nn = d >= 0
    for fi, u, v, H in runs:
        S = sse_grid(u, v, H, step, W, d, lo, hi); Q = S[:, nn]
        pc[fi] += S; pr[fi] += Q.min(1)
        i, j = np.unravel_index(Q.argmin(), Q.shape); one.append((W[i] * step, d[nn][j] * step, Q[i, j]))
    n = len(runs); long_ = W * step >= 0.8 * Tu; res = {}
    arg = lambda x: tuple(int(q) for q in np.unravel_index(x.argmin(), x.shape))
    # 1. one window and one delay for all runs
    for name, ok in (("common_delay_free", d >= d.min()), ("common_delay_nonneg", nn)):
        P = pc[:, :, ok]; dd = d[ok]; T = P.sum(0) / n; prof = T.min(1); i, j = arg(T)
        near = W[prof <= prof.min() + 0.01] * step; loo = [arg(P.sum(0) - P[k]) for k in range(6)]
        res[name] = {"W_ms": float(W[i] * step), "d_ms": float(dd[j] * step), "unexplained": float(prof.min()),
                     "W_leave_one_period_out": [float(W[a] * step) for a, _ in loo],
                     "W_within_0.01": [float(near.min()), float(near.max())],
                     "unexplained_best_with_W_at_least_0.8Tu": float(prof[long_].min()),
                     "profile": [[float(w * step), round(float(p), 4), float(dd[k] * step)] for w, p, k in zip(W, prof, T.argmin(1))]}
    # 2. one window for all runs, a separate non-negative delay for each run
    q = pr.sum(0) / n; i = int(q.argmin())
    res["common_window_own_delay"] = {"W_ms": float(W[i] * step), "unexplained": float(q[i]),
                                      "W_leave_one_period_out": [float(W[(pr.sum(0) - pr[k]).argmin()] * step) for k in range(6)],
                                      "unexplained_best_with_W_at_least_0.8Tu": float(q[long_].min())}
    # 3. a separate window and delay for each run, exhaustive search
    a = np.array(one)
    res["per_run_exhaustive"] = {"W_median": float(np.median(a[:, 0])), "W_iqr": [float(x) for x in np.percentile(a[:, 0], [25, 75])],
                                 "d_median": float(np.median(a[:, 1])), "unexplained_median": float(np.median(a[:, 2])), "n": len(a)}
    return res


def job(spec):
    tag, sub, step, ub, W, d = spec
    R = json.load(open(os.path.join(DATA, sub, "results.json"))); B = R["B"]["inst"]; lo, hi = B["bounds_mw"]; Tu = R["Tu_ms"]["inst"]
    ex = {(round(a, 3), int(b)) for a, b in B.get("excluded_runs", [])}
    runs = runs_of(os.path.join(DATA, sub, "square"), "in_mw", ex)
    r = analyse(runs, step, W, d, lo, (hi[0], ub or hi[1]), Tu)
    r["n_runs"] = len(runs); r["bound_W"] = round((ub or hi[1]) / 1e3, 1); r["step_ms"] = step
    r["per_run_two_stage_A4"] = {"W_median": B["W_ms"]["median"], "W_iqr": [B["W_ms"]["q25"], B["W_ms"]["q75"]], "d_median": B["d_ms"]["median"]}
    return tag, r


def main():
    s2, s1 = "kaggle_parttime-power-t4-s2/out", "kaggle_parttime-power-t4/out"
    W, d = np.arange(1, 151), np.arange(-50, 102); ar = np.arange
    specs = [("T4_session2_%dW" % b if b else "T4_session2", s2, 1.0, b * 1e3, W, d) for b in (0, 75, 120, 160)]
    specs += [("T4_session1_excluded", s1, 1.0, 0, W, d), ("laptop_2.5ms", "laptop", 2.5, 0, ar(1, 201), ar(-20, 201)),
              ("laptop_5ms", "laptop", 5.0, 0, ar(1, 101), ar(-10, 101))]
    with Pool(4) as p:
        out = dict(p.map(job, specs, chunksize=1))
    for tag, r in out.items():
        print(tag, "bound %.1f W, %d runs" % (r["bound_W"], r["n_runs"]))
        for k, x in r.items():
            if isinstance(x, dict):
                print("   ", k, {a: b for a, b in x.items() if a != "profile"})
    json.dump(out, open(os.path.join(DATA, "common_window.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
