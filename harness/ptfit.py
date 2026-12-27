"""Analysis primitives shared by the runtime (quick fits inside a session) and the offline analysis.
numpy only; scipy is used for the Nelder-Mead refinement when it is importable."""
import json
import numpy as np

THERMAL_OR_HW = 0x8 | 0x20 | 0x40 | 0x80   # HW slowdown, SW thermal, HW thermal, HW power brake


def load(npz):
    z = np.load(npz, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def changes(t, v):
    """First-seen times of each new reading. t: ns, v: readings. Returns (u_ns, value) at each change."""
    t = np.asarray(t); v = np.asarray(v)
    ok = v >= 0
    t, v = t[ok], v[ok]
    if len(v) < 2:
        return t[:0], v[:0]
    idx = np.nonzero(np.diff(v) != 0)[0] + 1
    # a change happened between poll idx-1 and idx; take the midpoint
    u = (t[idx - 1] + t[idx]) // 2
    return u, v[idx]


def update_period_ms(u):
    if len(u) < 3:
        return float("nan")
    return float(np.median(np.diff(u)) / 1e6)


def H_builder(intervals):
    """Cumulative high time H(t) (ns) from a list of (start, end) ns intervals, as an interpolant."""
    iv = np.asarray(intervals, dtype=np.float64)
    xs = np.empty(2 * len(iv)); ys = np.empty(2 * len(iv))
    xs[0::2] = iv[:, 0]; xs[1::2] = iv[:, 1]
    dur = iv[:, 1] - iv[:, 0]
    cum = np.concatenate([[0.0], np.cumsum(dur)])
    ys[0::2] = cum[:-1]; ys[1::2] = cum[1:]
    return lambda t: np.interp(t, xs, ys, left=0.0, right=cum[-1])


def _sse(W, d, u, v, H):
    f = (H(u - d) - H(u - d - W)) / W
    A = np.vstack([np.ones_like(f), f]).T
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    r = v - A @ coef
    return float(r @ r), coef


def fit_window(u, v, intervals, W_grid_ms, d_grid_ms, refine=True):
    """Boxcar window W and delay d (ms) such that reading(u) = a + b * high_fraction([u-d-W, u-d])."""
    H = H_builder(intervals)
    u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    best = (np.inf, None, None)
    for W in W_grid_ms:
        Wn = W * 1e6
        # vectorise over d
        D = np.asarray(d_grid_ms)[:, None] * 1e6
        F = (H(u[None, :] - D) - H(u[None, :] - D - Wn)) / Wn          # (nd, nu)
        fm = F.mean(1, keepdims=True); vm = v.mean()
        cov = ((F - fm) * (v - vm)).sum(1); var = ((F - fm) ** 2).sum(1)
        b = np.where(var > 0, cov / np.where(var > 0, var, 1), 0.0)
        sse = ((v - vm) ** 2).sum() - b * cov
        i = int(np.argmin(sse))
        if sse[i] < best[0]:
            best = (float(sse[i]), float(W), float(d_grid_ms[i]))
    sse, W, d = best
    if refine:
        try:
            from scipy.optimize import minimize
            res = minimize(lambda p: _sse(max(p[0], 0.05) * 1e6, p[1] * 1e6, u, v, H)[0], [W, d],
                           method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1e-9, "maxiter": 400})
            if res.fun <= sse:
                W, d, sse = max(float(res.x[0]), 0.05), float(res.x[1]), float(res.fun)
        except ImportError:
            pass
    s, coef = _sse(W * 1e6, d * 1e6, u, v, H)
    tot = float(((v - v.mean()) ** 2).sum())
    return {"W_ms": W, "d_ms": d, "a_mw": float(coef[0]), "b_mw": float(coef[1]),
            "r2": 1 - s / tot if tot > 0 else float("nan"), "n": int(len(u))}


def stephold_integral_mj(t_ns, v_mw, t0, t1, shift_ns=0):
    """Integral (mJ) over [t0, t1] of the reading held from each first-seen change time; shift moves the trace
    earlier by shift_ns (aligning readings to the activity that produced them)."""
    u, val = changes(t_ns, v_mw)
    if len(u) == 0:
        return float("nan")
    u = u - shift_ns
    # value at a time x = last change at or before x (or the first reading before any change)
    t_all = np.asarray(t_ns); v_all = np.asarray(v_mw)
    first_v = v_all[v_all >= 0][0]
    edges = np.concatenate([[t0], u[(u > t0) & (u < t1)], [t1]]).astype(np.float64)
    vals = []
    for x in edges[:-1]:
        j = np.searchsorted(u, x, side="right") - 1
        vals.append(val[j] if j >= 0 else first_v)
    return float(np.sum(np.diff(edges) * np.asarray(vals, dtype=np.float64)) * 1e-9)   # ns x mW = 1e-12 J = 1e-9 mJ


def counter_delta_mj(t_ns, e_mj, t0, t1):
    ok = e_mj >= 0
    t, e = np.asarray(t_ns)[ok].astype(np.float64), np.asarray(e_mj)[ok].astype(np.float64)
    if len(t) < 2 or t0 < t[0] or t1 > t[-1]:
        return float("nan")
    return float(np.interp(t1, t, e) - np.interp(t0, t, e))


def counter_update_ms(t_ns, e_mj):
    ok = e_mj >= 0
    u, _ = changes(np.asarray(t_ns)[ok], np.asarray(e_mj)[ok])
    return update_period_ms(u)


def rise_times(t_ns, v_mw, starts, ends, lo_frac=0.1, hi_frac=0.9):
    """For each long high interval: times (ms from kernel start) at which the reading first reaches 10% and 90%
    of the step between the level before the start and the plateau in the last third of the interval."""
    t = np.asarray(t_ns); v = np.asarray(v_mw).astype(np.float64)
    ok = v >= 0; t, v = t[ok], v[ok]
    out = []
    for s, e in zip(starts, ends):
        pre = v[(t > s - 500e6) & (t < s)]
        pla = v[(t > e - (e - s) / 3) & (t < e)]
        if len(pre) == 0 or len(pla) == 0:
            continue
        lo, hi = np.median(pre), np.median(pla)
        seg_t, seg_v = t[(t >= s) & (t <= e)], v[(t >= s) & (t <= e)]
        frac = (seg_v - lo) / (hi - lo) if hi != lo else np.zeros_like(seg_v)
        i10 = np.argmax(frac >= lo_frac) if np.any(frac >= lo_frac) else None
        i90 = np.argmax(frac >= hi_frac) if np.any(frac >= hi_frac) else None
        r = {"lo_mw": float(lo), "hi_mw": float(hi)}
        if i10 is not None:
            r["t10_ms"] = float((seg_t[i10] - s) / 1e6)
        if i90 is not None:
            r["t90_ms"] = float((seg_t[i90] - s) / 1e6)
        if i10 is not None and i90 is not None and i90 > i10 + 2:
            x = (seg_t[i10:i90 + 1] - s) / 1e6; y = frac[i10:i90 + 1]
            p = np.polyfit(x, y, 1); yh = np.polyval(p, x)
            ss = ((y - y.mean()) ** 2).sum()
            r["ramp_r2"] = float(1 - ((y - yh) ** 2).sum() / ss) if ss > 0 else float("nan")
        out.append(r)
    return out


def excluded(d, t0, t1):
    rt, rv = d.get("r_t"), d.get("r_v")
    if rt is None or len(rt) == 0:
        return False
    m = (rt >= t0) & (rt <= t1) & (rv >= 0)
    return bool(np.any((rv[m] & THERMAL_OR_HW) != 0))


class StepHold:
    """A reading held from each first-seen change time; fast integrals via a cumulative piecewise-linear curve.
    shift_ns moves the whole trace earlier (aligning readings with the activity that produced them)."""

    def __init__(self, t_ns, v_mw, shift_ns=0.0):
        t_ns = np.asarray(t_ns); v_mw = np.asarray(v_mw)
        ok = v_mw >= 0
        u, val = changes(t_ns, v_mw)
        first_v = float(v_mw[ok][0])
        t_start = float(t_ns[ok][0]) - shift_ns
        t_end = float(t_ns[ok][-1]) - shift_ns
        self.x = np.concatenate([[t_start], u.astype(np.float64) - shift_ns, [t_end]])
        self.v = np.concatenate([[first_v], val.astype(np.float64)])          # value on [x[i], x[i+1])
        self.C = np.concatenate([[0.0], np.cumsum(np.diff(self.x) * self.v)])   # ns x mW
        self.t_start, self.t_end = t_start, t_end

    def integral_mj(self, a, b):
        if a < self.t_start or b > self.t_end:
            return float("nan")
        return float((np.interp(b, self.x, self.C) - np.interp(a, self.x, self.C)) * 1e-9)

    def value_at(self, t):
        j = np.searchsorted(self.x, t, side="right") - 1
        j = np.clip(j, 0, len(self.v) - 1)
        return self.v[j]


# ---------------------------------------------------------------------------------------------------------------
# Amendment A4: identified window fit. Free amplitudes let W trade against absurd amplitudes when W exceeds the probe
# period, so the amplitudes are bounded from the device's own step test (stage C) and b > 0 is enforced.

def merge_doublets(u, v, min_gap_ns=5e6):
    """Merge reading changes closer than min_gap_ns (sub-update doublets); keep the later value at the earlier time
    of the group's last member."""
    u = np.asarray(u); v = np.asarray(v)
    if len(u) == 0:
        return u, v, 0
    keep_u, keep_v = [u[0]], [v[0]]
    merged = 0
    for i in range(1, len(u)):
        if u[i] - keep_u[-1] < min_gap_ns:
            keep_u[-1] = u[i]; keep_v[-1] = v[i]; merged += 1
        else:
            keep_u.append(u[i]); keep_v.append(v[i])
    return np.asarray(keep_u), np.asarray(keep_v), merged


def amp_bounds(lo_c, hi_c):
    """P_lo in [0, mid], P_hi in [mid, 1.5 hi] with mid halfway between the step test's idle and plateau levels."""
    mid = 0.5 * (lo_c + hi_c)
    return (0.0, mid), (mid, 1.5 * hi_c)


def _clip_fit(f, v, blo, bhi):
    """Least squares v ~ lo + (hi - lo) f with lo, hi boxed: unconstrained solution, else best on the box edges."""
    A = np.vstack([1 - f, f]).T
    best = None
    sol, *_ = np.linalg.lstsq(A, v, rcond=None)
    cands = []
    if blo[0] <= sol[0] <= blo[1] and bhi[0] <= sol[1] <= bhi[1]:
        cands.append(sol)
    else:
        # fix one parameter at each bound, solve for the other, clip
        for lo in blo:
            ff = f[f != 0] if False else f
            den = (f * f).sum()
            hi = ((v - lo * (1 - f)) * f).sum() / den if den > 0 else bhi[0]
            cands.append(np.array([lo, np.clip(hi, *bhi)]))
        for hi in bhi:
            g = 1 - f; den = (g * g).sum()
            lo = ((v - hi * f) * g).sum() / den if den > 0 else blo[0]
            cands.append(np.array([np.clip(lo, *blo), hi]))
    for c in cands:
        r = v - A @ c; s = float(r @ r)
        if best is None or s < best[0]:
            best = (s, c)
    return best


def fit_window_bounded(u, v, intervals, W_grid_ms, d_grid_ms, blo, bhi, profile=False):
    H = H_builder(intervals)
    u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    best = (np.inf, None, None, None)
    prof = []
    for W in W_grid_ms:
        bw = (np.inf, None, None)
        for d in d_grid_ms:
            f = (H(u - d * 1e6) - H(u - (d + W) * 1e6)) / (W * 1e6)
            s, c = _clip_fit(f, v, blo, bhi)
            if s < bw[0]:
                bw = (s, d, c)
        prof.append((float(W), bw[0], bw[1]))
        if bw[0] < best[0]:
            best = (bw[0], float(W), bw[1], bw[2])
    s, W, d, c = best
    tot = float(((v - v.mean()) ** 2).sum())
    out = {"W_ms": W, "d_ms": float(d), "lo_mw": float(c[0]), "hi_mw": float(c[1]),
           "r2": 1 - s / tot if tot > 0 else float("nan"), "n": int(len(u)),
           "at_bound": bool(np.isclose(c[0], blo).any() or np.isclose(c[1], bhi).any())}
    if profile:
        out["profile"] = prof
    return out
