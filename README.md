# Replication of the part-time GPU power study: code and data

Code, pre-registration and raw traces for "[Re] Accurate and Convenient Energy Measurements for GPUs: a partial
replication on a Tesla T4 and an RTX 3050 Laptop GPU" by Manu Nicholas Jacob. The original study is Z. Yang, K. Adamek
and W. Armour, SC24, DOI 10.1109/SC41406.2024.00028 (preprint arXiv 2312.02741). All code here was written for the
replication; the original authors' code is at https://github.com/JimZeyuYang/GPU_Power_Benchmark.

## Contents

| Path | What it holds |
|---|---|
| `PREREG.md` | claims, tolerances, verdict rules and the dated amendments A1 to A9 |
| `prereg_versions/` | every committed version of `PREREG.md`, with commit times and SHA-256 sums in `HISTORY.md` |
| `harness/` | NVML sampler, square-wave load through the CUDA driver API, llama-server decode driver |
| `analysis/` | window fits, protocol evaluation, decode tables, second-pass checks, figures |
| `kaggle/` | notebook generator, the notebooks, and session times |
| `laptop/` | commands and logs of the two laptop sessions |
| `data/` | raw traces and derived results for each session |
| `MANIFEST.sha256` | checksum of every file |

Sessions in `data/`:

* `laptop`: RTX 3050 Laptop GPU, first session (registered).
* `laptop_a4`: laptop rerun with the inserted delays, jittered step test and short requests.
* `kaggle_parttime-power-t4-s2`: Tesla T4, second session (registered).
* `kaggle_parttime-power-t4`: Tesla T4, first session, excluded by the polling rule.
* `kaggle_parttime-power-t4-decode`: decode only, excluded by the polling rule.
* `kaggle_parttime-power-t4-control`: Tesla T4 polling control registered as amendment A9 (square-wave and decode
  parts); `analysis/control_t4.py` is the registered analysis and `analysis/control_t4_check.py` the second route.
* `kaggle_parttime-power-p100`: log of the P100 request, for which Kaggle assigned a T4; no measurement.
* `smoke_laptop`: harness tests made before the study and used for no claim.
* `p10n`: raw files of the two NVML read-rate arms (G1b, G1d; laptop RTX 3050 through WSL2, and a Kaggle T4) from a
  separate pre-registered study by the same author, with that study's pre-registration (`PREREG_p10n.md`), its
  deviation log and the probe code. `analysis/p10n_findings.py` recomputes the numbers the article quotes from them.

## Format

Traces are NumPy `.npz` files. `t_ns` is the host's monotonic clock at each poll, `dt_ns` the duration of the poll,
`in_mw` the instant reading, `pd_mw` the `power.draw` reading and `e_mj` the energy counter (-1 means not read);
`r_t` and `r_v` hold the clock-event reasons. Files ending in `_iv.npz` hold kernel start and end times.

Two traces are stored in a smaller lossless form as `*.packed.npz`. Restore them before running the analysis:

    python tools/unpack_traces.py

## Reproducing the results

    pip install -r requirements.txt
    bash analysis/run_all.sh OUTPUT_DIR

This writes the LaTeX tables and figures to `OUTPUT_DIR` and refreshes the result files in `data/`. Single steps can take
up to about 25 minutes on a laptop CPU; no GPU is needed. `analysis/common_window.py` and `analysis/posthoc_checks.py` are
the post hoc analyses of amendment A8 and can be run alone.

New measurements need an NVIDIA GPU, `nvidia-ml-py` and the CUDA driver: `harness/run_square.py` runs the timing and
protocol stages and `harness/decode_energy.py` the decode stage, which also needs llama.cpp release b11309 and the two
GGUF models whose SHA-256 sums are in each `decode.json`.

## Changes made for this release

Folder names on the author's laptop were cut from the model paths in the laptop `decode.json` files, and lines about unrelated jobs
in the laptop queue were cut from the logs. The llama-server logs, which no analysis uses, are left out. No measurement was altered.

## Licences

Code: MIT (`LICENSE`). Data under `data/`, and the text of the pre-registration: CC BY 4.0 (`LICENSE-DATA`).
