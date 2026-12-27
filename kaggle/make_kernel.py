"""Generate the private Kaggle notebooks (T4, P100) that run PREREG.md stages A to E.
The harness files are embedded verbatim so the notebook is self-contained. python make_kernel.py"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(HERE, "..", "harness")
FILES = ["burn.cu", "squarewave.py", "nvml_sampler.py", "ptfit.py", "ctr.py", "run_square.py", "decode_energy.py", "decode_short.py"]

MODELS = [("q15", "Qwen/Qwen2-1.5B-Instruct-GGUF", "qwen2-1_5b-instruct-q4_k_m.gguf"),
          ("q3", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf")]


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(True)}


def notebook(expect, slug, square=True, tu=None, fast=False):
    cells = []
    cells.append(cell(f'''# parttime-power-rep: PREREG.md stages A to E on a Kaggle {expect}. Private.
import os, subprocess, json, time, sys, pathlib
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
EXPECT = {expect!r}
OUT = pathlib.Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
def sh(cmd, check=True):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(p.stdout[-3000:]);
    if p.returncode: print("STDERR", p.stderr[-3000:])
    if check and p.returncode: raise RuntimeError(cmd)
    return p
q = sh("nvidia-smi --query-gpu=index,name,driver_version,compute_cap,power.limit --format=csv,noheader").stdout
print(q)
name = q.splitlines()[0].split(",")[1].strip()
info = {{"expect": EXPECT, "nvidia_smi": q, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
if EXPECT not in name:
    info["aborted"] = f"wrong device: got {{name!r}}, wanted {{EXPECT!r}}; nothing measured"
    json.dump(info, open(OUT / "session.json", "w"), indent=1)
    raise RuntimeError(info["aborted"])
json.dump(info, open(OUT / "session.json", "w"), indent=1)
print("device gate passed:", name)
'''))
    files = {f: open(os.path.join(H, f), encoding="utf-8").read() for f in FILES}
    cells.append(cell("FILES = " + json.dumps(files) + '''
H = pathlib.Path("/kaggle/working/harness"); H.mkdir(exist_ok=True)
for k, v in FILES.items():
    (H / k).write_text(v)
sh("pip install -q nvidia-ml-py", check=False)
import pynvml; print("pynvml ok")
os.environ["PT_SAMPLER_ARGS"] = ''' + repr("--fast" if fast else "") + '''
print("sampler args:", os.environ["PT_SAMPLER_ARGS"])
'''))
    if square:
      cells.append(cell('''# Stages A to D (square-wave characterisation and good practice), 32 runs per period as in the article
t0 = time.time()
p = subprocess.run([sys.executable, str(H / "run_square.py"), str(OUT / "square"), "--runs", "32"],
                   capture_output=True, text=True)
print(p.stdout[-6000:]); print(p.stderr[-4000:])
print("square stages took %.1f min" % ((time.time() - t0) / 60))
'''))
    cells.append(cell('''# Build llama.cpp b11309 llama-server for this GPU only (same release as the laptop binaries)
cc = sh("nvidia-smi --query-gpu=compute_cap --format=csv,noheader").stdout.split()[0].replace(".", "")
def find_cuda_driver():
    cands = ["/usr/local/nvidia/lib64/libcuda.so", "/usr/local/nvidia/lib64/libcuda.so.1",
             "/usr/local/cuda/compat/libcuda.so"]
    extra = sh("find /usr/local /usr/lib -name 'libcuda.so*' -not -path '*/julia/*' 2>/dev/null | head -10",
               check=False).stdout.split()
    lib = next((c for c in cands + extra if os.path.exists(c)), None)
    if lib:
        for stubs in ("/usr/local/cuda/lib64/stubs", "/usr/local/cuda/targets/x86_64-linux/lib/stubs"):
            os.makedirs(stubs, exist_ok=True)
            tgt = os.path.join(stubs, "libcuda.so")
            if not os.path.exists(tgt):
                sh(f"ln -sf {lib} {tgt}", check=False)
    return lib
sh("apt-get -qq update && apt-get -qq install -y cmake ninja-build >/dev/null 2>&1", check=False)
L = "/kaggle/working/llama.cpp"
if not os.path.exists(L):
    sh(f"git clone --depth 1 --branch b11309 https://github.com/ggml-org/llama.cpp {L}")
commit = sh(f"git -C {L} rev-parse HEAD").stdout.strip()
lib = find_cuda_driver()
extra = (f"-DCUDA_cuda_driver_LIBRARY={lib} -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs " if lib else "")
cfg = (f"cmake -S {L} -B {L}/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF "
       f"-DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_CUDA_ARCHITECTURES={cc} " + extra)
if sh(cfg + "-G Ninja", check=False).returncode:
    sh(f"rm -rf {L}/build", check=False); sh(cfg)
sh(f"cmake --build {L}/build -j $(nproc) --target llama-server")
SERVER = sh(f"find {L}/build -name llama-server -type f -perm -u+x | head -1").stdout.strip()
info["llama_commit"] = commit; info["server"] = SERVER
json.dump(info, open(OUT / "session.json", "w"), indent=1)
'''))
    cells.append(cell("MODELS = " + json.dumps(MODELS) + '''
from huggingface_hub import hf_hub_download
paths = []
for label, repo, fn in MODELS:
    p = hf_hub_download(repo_id=repo, filename=fn, local_dir="/tmp/models")
    paths.append(f"{label}={p}")
print(paths)
'''))
    cells.append(cell('''# Stage E: decode energy
p = subprocess.run([sys.executable, str(H / "decode_energy.py"), str(OUT / "decode"), "--server", SERVER]
                   + sum([["--model", x] for x in paths], []), capture_output=True, text=True)
print(p.stdout[-4000:]); print(p.stderr[-4000:])
TU = ''' + repr(tu) + '''
if TU:
    p = subprocess.run([sys.executable, str(H / "decode_short.py"), str(OUT / "short"), "--server", SERVER, "--Tu", str(TU)]
                       + sum([["--model", x] for x in paths], []), capture_output=True, text=True)
    print(p.stdout[-3000:]); print(p.stderr[-3000:])
info["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(info, open(OUT / "session.json", "w"), indent=1)
sh("rm -rf /kaggle/working/llama.cpp", check=False)
sh("ls -la /kaggle/working/out/*", check=False)
'''))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = os.path.join(HERE, slug)
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, "notebook.ipynb"), "w"), indent=1)
    meta = {"id": f"manunicholasjacob/{slug}", "title": slug, "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
            "enable_tpu": "false", "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4" if expect == "T4" else "NvidiaTeslaP100",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)


notebook("T4", "parttime-power-t4")
notebook("P100", "parttime-power-p100")
notebook("T4", "parttime-power-t4-decode", square=False, tu=101.0)
notebook("T4", "parttime-power-t4-s2", square=True, tu=101.0, fast=True)
print("ok")
