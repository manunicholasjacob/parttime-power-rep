"""Restore every *.packed.npz under data/ to the .npz trace the analysis reads. python tools/unpack_traces.py

Poll start and end times are multiples of 100 ns, so each poll is stored as its duration and the gap to the next poll,
split into byte planes; the other columns are stored as they are. The result has the same arrays as the original."""
import glob, os
import numpy as np


def pack(src, dst):
    z = np.load(src); t, dt = z["t_ns"], z["dt_ns"]; t0 = t - dt // 2
    gap = np.diff(t0) - dt[:-1]
    assert not (dt % 100).any() and not (t0 % 100).any() and gap.min() >= 0 and max(gap.max(), dt.max()) < 100 * 2**32
    planes = lambda x: np.ascontiguousarray((x // 100).astype("<u4").view(np.uint8).reshape(-1, 4).T)
    np.savez_compressed(dst, first=t0[:1], gap=planes(gap), dt=planes(dt), **{k: z[k] for k in z.files if k not in ("t_ns", "dt_ns")})


def unpack(src):
    z = np.load(src); ints = lambda b: np.ascontiguousarray(b.T).view("<u4").ravel().astype(np.int64) * 100
    dt = ints(z["dt"]); t0 = np.concatenate([z["first"], z["first"] + np.cumsum(ints(z["gap"]) + dt[:-1])])
    out = {"t_ns": t0 + dt // 2, "dt_ns": dt}
    out.update({k: z[k] for k in z.files if k not in ("first", "gap", "dt")})
    return out


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    for p in glob.glob(os.path.join(root, "**", "*.packed.npz"), recursive=True):
        np.savez_compressed(p.replace(".packed.npz", ".npz"), **unpack(p)); print("restored", p.replace(".packed.npz", ".npz"))
