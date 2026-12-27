"""CUDA driver API (ctypes) loader for the burn kernel, plus host-timed load patterns.

No PyTorch, no CuPy: works on Kaggle (libcuda.so.1) and Windows (nvcuda.dll) alike. The kernel is compiled to PTX
with nvcc when nvcc exists (Kaggle), otherwise a PTX file shipped next to this module is JIT-compiled by the driver.
All timestamps are time.perf_counter_ns(), the same clock the NVML sampler uses.
"""
import ctypes, os, platform, shutil, subprocess, time, random

HERE = os.path.dirname(os.path.abspath(__file__))
pc = time.perf_counter_ns


class CudaError(RuntimeError):
    pass


class Burner:
    def __init__(self, device=0, ptx_path=None, arch=None):
        lib = "nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1"
        self.cu = ctypes.CDLL(lib)
        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), device), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "ctxRetain")
        self._chk(self.cu.cuCtxSetCurrent(self.ctx), "ctxSetCurrent")
        major, minor = self.attr(75), self.attr(76)   # compute capability
        self.cc = f"{major}{minor}"
        self.sms = self.attr(16)
        ptx = self._ptx(ptx_path, arch or self.cc)
        self.mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(ptx + b"\0")
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod), buf), "cuModuleLoadData")
        self.fn = ctypes.c_void_p()
        self._chk(self.cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"burn"), "getFunction")
        nb = ctypes.c_int()
        self._chk(self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), self.fn, 256,
                                                                       ctypes.c_size_t(0)), "occupancy")
        self.blocks = self.sms * max(1, nb.value)   # one resident wave only, so duration == requested
        self.dout = ctypes.c_uint64()
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.dout), ctypes.c_size_t(16)), "cuMemAlloc")
        self._dur = ctypes.c_uint64(0)
        self._args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(self._dur), ctypes.c_void_p),
                                           ctypes.cast(ctypes.byref(self.dout), ctypes.c_void_p))
        self.info = {"cc": self.cc, "sms": self.sms, "blocks_per_sm": nb.value, "blocks": self.blocks,
                     "threads_per_block": 256}

    def _chk(self, r, what):
        if r != 0:
            raise CudaError(f"{what} failed with CUresult {r}")

    def attr(self, a):
        v = ctypes.c_int()
        self._chk(self.cu.cuDeviceGetAttribute(ctypes.byref(v), a, self.dev), f"attr {a}")
        return v.value

    def _ptx(self, ptx_path, arch):
        src = os.path.join(HERE, "burn.cu")
        nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
        if ptx_path is None and nvcc:
            out = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"burn_{arch}.ptx")
            subprocess.run([nvcc, "-ptx", f"-arch=compute_{arch}", "-O3", "-o", out, src], check=True)
            ptx_path = out
        if ptx_path is None:
            ptx_path = os.path.join(HERE, "burn_compute75.ptx")
        with open(ptx_path, "rb") as f:
            self.ptx_used = ptx_path
            return f.read()

    def run(self, dur_ms):
        """One kernel of dur_ms on every SM; returns (host start ns, host end ns)."""
        self._dur.value = int(dur_ms * 1e6)
        t0 = pc()
        self._chk(self.cu.cuLaunchKernel(self.fn, self.blocks, 1, 1, 256, 1, 1, 0, None, self._args, None), "launch")
        self._chk(self.cu.cuCtxSynchronize(), "sync")
        return t0, pc()


def spin_until(t_ns):
    while pc() < t_ns:
        pass


def square_wave(b, period_ms, duty, total_s):
    """Periodic load; low state is a host spin wait (GPU idle). Returns list of (start, end) ns."""
    iv = []
    P = int(period_ms * 1e6)
    hi = period_ms * duty
    t_next = pc()
    t_stop = t_next + int(total_s * 1e9)
    while t_next < t_stop:
        spin_until(t_next)
        iv.append(b.run(hi))
        t_next += P
    return iv


def telegraph(b, total_s, lo_ms=5, hi_ms=50, seed=1):
    rng = random.Random(seed)
    iv = []
    t_stop = pc() + int(total_s * 1e9)
    while pc() < t_stop:
        iv.append(b.run(rng.uniform(lo_ms, hi_ms)))
        spin_until(pc() + int(rng.uniform(lo_ms, hi_ms) * 1e6))
    return iv


def back_to_back(b, dur_ms, n=None, min_s=None, delays=0, delay_ms=0.0):
    """Repeat the kernel back to back; optionally insert `delays` evenly spaced idle gaps of delay_ms."""
    if n is None:
        n = 1
    if min_s is not None:
        n = max(n, int(min_s * 1000.0 / dur_ms + 0.999))
    gap_at = set()
    if delays:
        step = n / (delays + 1)
        gap_at = {int(round(step * (k + 1))) for k in range(delays)}
    iv = []
    for i in range(n):
        if i in gap_at:
            spin_until(pc() + int(delay_ms * 1e6))
        iv.append(b.run(dur_ms))
    return iv
