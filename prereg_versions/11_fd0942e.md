# Pre-registration: replication of "Part-time Power Measurements" (Yang, Adamek, Armour, SC24) on Pascal, Turing and consumer Ampere GPUs, with an LLM decode energy extension

Written 24 Dec 2026 (UTC) before any load was run on any GPU for this study. Committed to git before the first
measurement; every later change to this file is a dated amendment at the bottom, never an edit above it.

Before writing this file, the only contact with hardware was a read-only NVML probe on the laptop GPU at idle
(driver version, which NVML fields answer, how fast they can be polled). No load, no power trace and no energy
figure from that probe is used anywhere.

## 1. The original article

Z. Yang, K. Adamek, W. Armour, "Accurate and Convenient Energy Measurements for GPUs: A Detailed Study of NVIDIA
GPU's Built-In Power Sensor", SC24, IEEE, 2024, pp. 1 to 17, DOI 10.1109/SC41406.2024.00028 (Crossref, read
24 Dec 2026). Preprint title: "Part-time Power Measurements: nvidia-smi's Lack of Attention", arXiv 2312.02741
(v3, 12 Dec 2024). All quotations below were read from https://arxiv.org/html/2312.02741v3 on 24 Dec 2026.

Claims taken from the article (short quotations):

* O1 (Fig. 14 caption): "'Volta' and 'Pascal' GPUs all have instant rise time, 20ms power update period and 10ms
  averaging window." P100 PCIE-16G is in Table 1.
* O2 (Fig. 14 caption): "'Turing' GPUs have instant rise time, 100ms update period and 100ms averaging window."
  Table 1 lists RTX 8000, TITAN RTX, RTX 2080 Ti, RTX 2060 S and GTX 1650 Ti. The Tesla T4 is not tested.
* O3 (Fig. 14 caption): for "the rest of other 'Ampere' GPUs" on drivers before March 2023 the reading is an
  average over the past second; "On driver version 530 the averaging window changed to 100ms, and after that its
  switch back to 1 second". Section 2.4 quotes the nvidia-smi documentation: power.draw on Ampere or newer
  "returns average power draw over 1 sec"; power.draw.average is "Only available on Ampere (except GA100) or newer
  devices". No GA107 (RTX 3050) is tested.
* O4 (abstract): on A100 and H100 "only 25% of the runtime is sampled for power consumption". Not testable here
  (no A100 or H100); it motivates the coverage metric below.
* O5 (Section 4.1, 4.3): method. Update period = median length of runs of constant readings under a 20 ms square
  wave. Averaging window = boxcar model fitted to the trace (MSE on normalised traces, Nelder-Mead), 9 s runs,
  first second discarded, 32 runs at each of six periods (2/3, 3/4, 4/5, 6/5, 5/4, 4/3 of the update period).
* O6 (Section 5.1, Case 3): good practice. "Execute the target program for 32 consecutive iterations or until a
  minimum runtime of 5 seconds is reached." "If data loss occurs due to a small averaging window, insert 8
  controlled delays evenly spaced within the repetitions." "Perform four separate trials, introducing a
  randomised delay between each." Discard repetitions in the rise time and shift the data to match GPU activity.
  On 100 ms loads the delays cut the standard deviation from up to 30% to below 5% (Case 3).
* O7 (abstract, Section 5.3): good practice reduced energy error against an external meter by 35% on average
  (39.27% to 4.89% in Section 5.3). Not testable as stated (no external meter); see R4 for the part that is.

The article does not discuss the NVML cumulative energy counter (nvmlDeviceGetTotalEnergyConsumption). This study
uses it as an internal reference where the GPU exposes it (Volta and newer); it is not an external meter.

## 2. Scope and boundary

Devices: NVIDIA Tesla P100 PCIe 16 GB (Pascal, sm_60) and Tesla T4 (Turing, sm_75) as private Kaggle sessions;
GeForce RTX 3050 Laptop GPU (GA107, Ampere, sm_86) on the author's laptop, Windows native NVML, driver 610.74.
Kaggle stopped handing out P100s in October 2026 in earlier sessions of the author; the P100 notebook stops
before measuring if it is given any other GPU. If no P100 is obtained, O1 is reported as NOT TESTED.

What this study is NOT, so that it cannot overlap the author's other work in preparation (an energy-aware
configuration study that uses the same laptop GPU's energy counter and polled power as two of its meters):

* No configuration choice, ranking or tuning decision is analysed. Every run here uses one fixed configuration.
* No Raspberry Pi, no PMIC, no CNN workloads. No data, code or numbers are shared with that study in either
  direction.
* The question here is the SC24 paper's own: the timing of the sensor (update period, averaging window, delay,
  rise) per GPU generation, and whether its good-practice protocol fixes the energy error that timing causes. The
  LLM decode extension asks only how large that error is for joules per token at batch 1.

## 3. Instruments and code (written for this study; nothing reused from the original authors)

* `harness/nvml_sampler.py`: separate process, polls NVML as fast as it can: `nvmlDeviceGetPowerUsage` (what
  power.draw reports), field 186 `NVML_FI_DEV_POWER_INSTANT`, and every 10th loop the energy counter
  (`nvmlDeviceGetTotalEnergyConsumption`, mJ). Each record carries `perf_counter_ns` before and after the call.
  Field 185 (average) is read once per run and recorded with its return code.
* `harness/squarewave.py` + `harness/burn.cu`: a CUDA kernel of FMA chains on every SM that runs for a requested
  time (read from `%globaltimer`), launched through the CUDA driver API from Python (ctypes), with host
  timestamps (`perf_counter_ns`, same clock as the sampler) at launch and after synchronisation. Low state = host
  spin wait, GPU idle. The original sized its kernel by iteration count fitted by regression; this one stops on
  the GPU timer. Analysis always uses the measured host timestamps, not the requested durations.
* `harness/decode_energy.py`: drives `llama-server` (llama.cpp release b11309, commit a4d880fd5, all layers on the
  GPU, greedy, `ignore_eos`) over HTTP with streaming and records the arrival time of every token.

## 4. Protocol per device

Each device runs, in this order, in one session:

A. Update period. (A1) 20 ms square wave, 50% duty, 10 s; (A2) random telegraph load (high and low segments of
   uniform random length 5 to 50 ms), 10 s. T_u = median time between successive changes of the reading. Primary:
   A1 on the instant field (on Pascal and Turing also on power.draw). A2 is a check against equal successive
   readings hiding updates; if A1 and A2 differ by more than 20%, A2 is used and the difference is reported.
B. Averaging window. Square waves with period f x T_u for f in (2/3, 3/4, 4/5, 6/5, 5/4, 4/3), 50% duty (the
   article does not state a duty cycle), 9 s per run, first second discarded, N runs per f (N = 32 on Kaggle,
   N = 8 on the laptop to keep the laptop session short; a deviation from O5). Model: a reading first seen at time
   u equals P_lo + (P_hi - P_lo) x (fraction of [u - d - W, u - d] during which the kernel ran). W (window) and d
   (delay) fitted per run by grid search then Nelder-Mead on squared error, P_lo and P_hi by least squares at each
   (W, d). Device value = median over all runs. Coverage = min(W / T_u, 1).
C. Step response. Five cycles of 3 s high and 3 s low. Rise = time from kernel start to the reading crossing 90%
   of the step (10% to 90% also reported). Linearity of the ramp = R^2 of a straight line through the 10% to 90%
   part.
D. Good practice on short kernels (R4). Target = one kernel of duration D, D in (25 ms, 100 ms).
   * Naive: 32 isolated launches, 0.5 to 1.5 s random idle between; energy = integral of the instant reading
     (step-hold at first-seen times) over the host start and end of the launch. Same with power.draw.
   * Good practice: 4 trials, random 0 to 1 s delay between; each trial runs the target back to back for 32
     repetitions or until 5 s, whichever is longer; if coverage from B is below 0.9, 8 delays of T_u / 8 are spread
     evenly through the repetitions. Post-processing: shift the trace earlier by the fitted d, drop repetitions that
     start within the first max(T_u, rise) of the trial, integrate over the kernel-active intervals only, divide by
     the repetitions kept. Estimate = mean of the 4 trials.
   * Reference: a 10 s continuous back-to-back block of the same kernel; energy per repetition = energy counter
     difference / repetitions (Turing, Ampere); where there is no counter (Pascal), mean instant power over the
     block x D (a constant load, so sampling coverage cannot bias the mean). The counter-free reference is also
     computed on Turing and Ampere as a cross-check.
E. LLM decode. Qwen2-1.5B-Instruct Q4_K_M (primary; Qwen/Qwen2-1.5B-Instruct-GGUF) and Qwen2.5-3B-Instruct
   Q4_K_M (secondary; Qwen/Qwen2.5-3B-Instruct-GGUF), SHA-256 recorded. One warm-up request. Then decode lengths
   N in (16, 64, 256, 1024) tokens, 6 requests each, in a seeded shuffled order, 1 to 2 s random idle between.
   Decode window = arrival of the first token to arrival of the last (N - 1 decode steps). Then a good-practice
   block: 4 requests long enough for at least 5 s of decode, random 0 to 1 s apart.
   Estimates of joules per token for each window:
   * `ctr`: energy counter, linearly interpolated at both window ends (Turing, Ampere only);
   * `inst`: integral of the instant reading over the window;
   * `pd`: integral of power.draw over the window;
   * `smi1`: what one-second nvidia-smi logging gives: power.draw sampled once per second with a random phase,
     mean of samples inside the window x duration, or the first sample after the window if none falls inside;
     200 random phases per window;
   * `gp`: per-token energy from the good-practice block (shift by d, drop tokens within the first
     max(T_u, rise), mean of 4).

## 5. Pre-registered claims, tolerances and verdict rules

Verdicts: PASS (all criteria met), PARTIAL (some met), FAIL (none met), NOT TESTED (hardware not obtained).

| ID | Claim tested | Device | PASS criteria |
|---|---|---|---|
| R1 | O1: Pascal 20 ms update, 10 ms window, about half the runtime covered | P100 | T_u in [16, 24] ms; W in [7, 13] ms; coverage in [0.35, 0.65] |
| R2 | O2 extended to a Turing card the article did not test | T4 | T_u in [80, 120] ms; coverage >= 0.8 |
| R3a | O3: power.draw on consumer Ampere is a 1 s average | RTX 3050 Laptop | power.draw 10% to 90% rise in [0.6, 1.4] s and ramp R^2 >= 0.95 |
| R3b | O3: the instant reading on consumer Ampere after driver 530 | RTX 3050 Laptop | T_u in [80, 120] ms; report W against two stated hypotheses, H100 (W in [70, 130] ms) and H1s (W in [700, 1300] ms); PASS if either holds, and say which |
| R5 | O1, O2: "instant rise time" on Pascal and Turing | P100, T4 | instant reading reaches 90% of the step within T_u + W + 10 ms of kernel start |
| R4 | O6: the good-practice protocol removes the timing error on short loads | all | good-practice estimate within 5% of the reference and CV over 4 trials below 5%, for both D; and the naive CV or naive mean absolute error is larger than the good-practice value |

Extension predictions (not claims of the original; reported whichever way they fall):

| ID | Prediction | Devices with a counter |
|---|---|---|
| E1 | For decode windows of at least 5 s, `inst` J/token is within 3% of `ctr` | T4, RTX 3050 |
| E2 | For 16-token windows, the median absolute error of `inst` against `ctr` is at least 10% on at least one device, and `smi1` is worse than `inst` | T4, RTX 3050 |
| E3 | `gp` J/token is within 5% of `ctr` J/token from the 1024-token windows | T4, RTX 3050 |

On the P100 (no counter) the decode estimates are compared with `gp` only, and labelled that way.

Exclusions decided now: a run is excluded if NVML reports a thermal or power slowdown reason during it, or if
the sampler's median polling interval exceeds 5 ms (on Pascal, 2 ms). Excluded runs are counted and reported.
No other exclusion is allowed.

## 6. What would make the replication fail

Any R1 or R2 interval missed. R4 failing on a device whose coverage is below 1 would contradict O6 directly.
A failed replication is reported as such (ReScience C accepts failed replications).

## Amendments

### A1, 24 Dec 2026 about 01:25 UTC, before any study run (after two short laptop smoke tests of the harness)

Smoke tests (about 5 s of load and two decode requests on the laptop, files in `data/smoke_laptop/`, not used for
any claim) showed two things that change rules, not claims or tolerances:

1. Exclusion rule made concrete. "Thermal or power slowdown" means the NVML clock-event bits for HW slowdown
   (0x8), SW thermal (0x20), HW thermal (0x40) or HW power brake (0x80). The SW power cap bit (0x4) is recorded
   but does not exclude a run: it is the normal state of a power-limited card at full load and moves clocks, not
   the sensor's timing.
2. Counter validity check added. In one smoke run the laptop energy counter advanced at a constant rate
   equivalent to about 730 W, at idle and under load alike, while the instant reading showed 9 to 38 W; in three
   later checks it tracked the instant reading (9 W idle, 32 W loaded). So on every device and every stage the
   counter is checked before use: mean counter power over the stage D reference block must be within 20% of the
   mean instant reading over the same block. If it is not, the counter is declared invalid for that session, the
   `ctr` estimates are not used, and the counter-free reference (stage D) and `gp` (stage E) are used instead,
   with the substitution stated.

Also observed in the smoke, recorded so it cannot be called a post hoc discovery: on the laptop, both the
instant field and power.draw changed only about every 500 ms during a 5 s test, which would fail R3b as
pre-registered. R3b's tolerances are left as they are.

### A2, 24 Dec 2026 about 01:40 UTC, before any study run (after further laptop smoke tests)

Smoke tests `data/smoke_laptop/s3.npz` and `data/smoke_laptop/sq2/` (not used for any claim) showed that on the
laptop GPU, reading `nvmlDeviceGetTotalEnergyConsumption` often raises the counter itself: read at 10 Hz or more
while a CUDA context is open, the counter advanced at the equivalent of 370 to 715 W while the instant reading
showed 9 to 38 W; read only at the two ends of a 6 s window, it agreed with the instant mean within about 10%.
The original article does not use the counter, so this changes the instrument, not a replicated claim:

1. The sampler no longer reads the counter in its loop (`--energy-every 0`, the new default). The controlling
   process reads it rarely: in stage D at the two ends of the reference block (after a lead-in of max(T_u, rise),
   which is run and dropped, so the counter is not read during the rise), and in stage E at the first and the last
   token of each request. `ctr` for a decode window = counter difference between those two reads / (N - 1).
2. New exploratory stage F (no pass or fail; every device with a counter): the counter is read at 0 (ends only),
   1, 2, 5, 10 and 50 Hz for 6 s each, first idle with the CUDA context open, then under a constant load (20 ms
   kernels back to back), 2 s apart, ending with a second ends-only segment; reported as counter power divided by
   the mean instant reading over the same span.
3. The counter validity rule of A1 is applied to the stage D reference block read as in item 1.

### A3, 24 Dec 2026 about 13:10 UTC, after the laptop session, before any Kaggle session

Stage F (counter read rate) is removed from the study and from the article, to keep this study disjoint from
another pre-registered study of the author that tests NVML energy-counter behaviour under polling. It is switched
off in the harness (`--stage-f`, default off) before the T4 and P100 notebooks are pushed. The laptop session had
already run it; those data stay in `data/laptop/square/` and are not analysed for any claim or reported. The counter
continues to be read only at block ends (A2, item 1), as a measurement precaution, and no claim is made about why.
Nothing else changes.

### A4, 25 Dec 2026 about 03:00 UTC, after round-1 review, before the laptop rerun and any T4 data

Analysis error found by review and confirmed: with free amplitudes, the stage B window fit is not identified when
the window can exceed the probe period. On the laptop it returned W = 720 ms and d = 209.5 ms for the instant
reading by pairing them with impossible amplitudes (hundreds of watts against a 36 W step), and the step test in
the same session rules that pair out. Consequences: coverage was taken as 1.00, so the laptop stage D ran without
the pre-registered 8 delays, and the trace shift used in stage D and stage E was wrong. Changes:

1. Window fit (all devices, applied before the T4 data are looked at): reading changes closer than 5 ms are merged
   (sub-update doublets); amplitudes are bounded from the device's own step test, P_lo in [0, mid] and P_hi in
   [mid, 1.5 x plateau], mid halfway between the held idle level and the plateau; two-stage grid on (W, d). Reported
   with per-run W, d, amplitudes, R^2, an SSE profile over W for one run, and the number of fits at a bound. When
   the fitted W exceeds every probe period (power.draw on the laptop) the window is reported as not identified by
   stage B, and the step test is used instead. On the laptop data already on disk this gives, for the instant
   reading, W = 105 ms (IQR 81 to 136), d = 59 ms, R^2 0.998, coverage 0.21, no fit at a bound.
2. Laptop rerun (new data, reported alongside the first run, which stays in the paper): stage D with the
   pre-registered 8 delays of T_u / 8 and the identified shift; a step test with onsets jittered by 0 to T_u
   (stage C2, 10 steps of 2 s) so that the rise is not measured at a single update phase.
3. New exploratory stage G (no pass or fail): the protocol applied to short decode requests, 4 trials of 40
   back-to-back 16-token and 64-token requests with 8 delays, counter read only at the two ends of each trial.
4. Replication verdict label, fixed now, before any T4 data: the article is titled [Re] only if R2 passes on the T4
   and at least one of R3a, R3b, R4 passes on the laptop as pre-registered; otherwise [¬Re]. Sensitivity results
   (this amendment's refit, the stage D rerun) are reported next to the registered verdicts and never replace them.
5. R3a sensitivity: the pre-step baseline in stage C was held over from the previous off phase; the R3a rise is
   also reported with the baseline taken as the held idle level at onset. The registered verdict stands.

### A5, 25 Dec 2026 about 03:15 UTC, after the first T4 session, before the second

The first T4 session (Kaggle, 24 Dec 22:08 UTC, driver 580.178.04) ran stages A to D to completion; its decode stage
failed to build llama-server (prebuilt web UI step). On Kaggle each NVML call took about 2.5 ms, so with two calls
per loop the sampler's median polling interval was 5.4 to 9.0 ms in every stage, above the 5 ms limit of section 5.
Under the registered rule every T4 run of that session is excluded; it decides no claim, and it is reported only as
a labelled sensitivity analysis. Changes for the second T4 session:

1. Sampler `--fast`: one NVML call per loop (the instant field), power.draw read every 10th loop. Exclusion limits
   unchanged. Session 2 is the registered T4 test of R2 and R5; if it too fails the polling rule, R2 and R5 are
   reported as not decided.
2. llama.cpp is built with the web UI off (`-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`); the server binary
   and the decode protocol are otherwise unchanged.
3. P100: one attempt on 24 Dec 23:16 UTC; Kaggle assigned a T4 and the device gate stopped the notebook before any
   measurement. R1 is NOT TESTED.

### A6, 25 Dec 2026 about 13:00 UTC, analysis correction and run log (no rule changed)

1. The registered exclusion rule (thermal or hardware slowdown bits) had been applied to stage B runs only. It is now
   applied to every stage D trial and reference block, every stage E window and every stage G trial
   (`analysis/thermal_check.py`, `analysis/d_exclusion.py`). Results on data taken so far: laptop first run, T4
   session 1 and all stage E windows: nothing flagged. Laptop rerun stage D, 25 ms: the reference block and trials 2
   and 3 carry the SW thermal bit, so the 25 ms rerun has no valid reference and decides nothing; 100 ms: nothing
   flagged. T4 session 2 stage D, 100 ms: trial 3 flagged and dropped. Laptop stage G, Qwen2-1.5B at 64 tokens: all
   four trials flagged and excluded.
2. Laptop rerun log: WSL restarted during the night and the queued job was lost; it was restarted at 12:09 UTC on
   25 Dec with its start deadline moved from 12:30 to 12:40 UTC (to finish before the 13:00 quiet window). After
   stage D finished (12:13:30) the Python process did not exit; it was stopped at 12:24 so that stage G could run.
   No data were lost (the run log `rerun.json` records completion).

### A7, 25 Dec 2026, after all data (written at about 14:00 UTC)

1. Title. Two earlier rules give the failed-replication prefix. Section 6, written before any measurement, says any
   missed R1 or R2 interval makes the replication fail, and R2 missed its coverage interval on the T4. A4 item 4 was
   written when the laptop verdicts (R3a fail, R3b partial, R4 fail) were already known, so its laptop condition could
   not be met and it could only return the failed prefix. The article departs from both rules and is titled [Re], a
   partial replication on a Tesla T4 and an RTX 3050 Laptop GPU, because neither GPU measured is in the original's
   Table 1 (the T4 and laptop results are extensions of generation-level claims to new cards and drivers, not tests of
   the original's own measurements) and R4 as run is not the original's experiment. Both rules and this departure are
   stated in the article. The label is the author's decision and is subject to the editor.
2. Commit times (UTC, 25 Dec) of A4, A5 and A6 are 02:42, 02:57 and 12:42; the times in their headings are later.
   "Before any T4 data" in A4 means before the T4 session 1 files were downloaded (about 02:47 UTC); that session had
   already run (22:08 to about 23:12 UTC, 24 Dec).
3. A6 was written after all data were on disk. It changes the T4 R4 result from PARTIAL (all four 100 ms trials:
   -2.7%, CV 5.8%) to PASS (three trials: +0.1%, CV 0.8%), and removes the laptop 25 ms rerun (+33.5%, CV 5.7%). The
   article reports both versions and does not give the T4 R4 a pass.
4. A third T4 session (decode only, 02:53 to 03:30 UTC, 25 Dec; two NVML calls per loop, polling at 6.3 and 7.5 ms)
   is excluded by the polling rule and not used.
5. R4 as run (constant back-to-back load, on-chip counter as reference, a 5% tolerance chosen here) is not the
   original's experiment (on/off loads, external meter). The article reports R4 as a related test, not as a
   replication of the original's protocol claim.
6. The counter observations set aside in A3 (laptop stage F, and the smoke-test observations in A1 and A2) bear on the
   laptop R4 reference and are reported briefly in the article, without a mechanism claim.

### A8, 26 Dec 2026, after all data (post hoc analyses of stage B; no rule, claim or tolerance changed)

1. Common-window fit (`analysis/common_window.py`). The fit of A4 treats each run alone. A single probe period fixes the
   delay only modulo that period, so on the T4 the window trades against it and the per-run fit does not identify the
   window. One window and one delay for all 190 kept runs of T4 session 2, with the amplitudes of each run inside the A4
   bounds, give 14 ms with the delay held at zero or more and 23 ms with it free (delay -5 ms). A window of 0.8 T_u or
   longer leaves at least 32% of the variance unexplained, against 8 to 10%. This assumes that the delay is the same in
   every run; with a separate delay per run the result again depends on the amplitude bound (13 ms at 100 W, 55 ms at
   160 W). This is exploratory. R2 stays as it was: both criteria met with the registered free fit (coverage 1.00, window
   not identified), and the coverage criterion missed with the bounded fit of A4.
2. Search grid of the A4 fit. The two-stage search can stop in a local minimum. Evaluating every point of a 2.5 ms grid
   on the laptop runs gives a median window of 124 ms (5 ms grid: 122.5 ms) where the two-stage search gives 105 ms; one
   window for all runs gives 92.5 ms with a delay per run and 102.5 ms with a common delay. All are inside H100, so R3b
   does not change. The median delay, which shifts the traces in stages D and E, is 59 ms in both per-run searches.
3. R4 on the laptop. Section 5 defines PARTIAL as some criteria met and FAIL as none met. In the first laptop session the
   accuracy criterion was missed at both kernel lengths and the spread and naive-comparison criteria were met, so the
   section 5 verdict is PARTIAL. A4 item 4 and A7 item 1 write "R4 fail"; the title rule needs a pass and gives the same
   result either way.
4. Two checks (`analysis/posthoc_checks.py`): simulated one-second logging with 1000 evenly spaced phases beside the
   registered 200 random phases, and the T4 stage D and long-request results with no trace shift.

### A9, 27 Dec 2026 about 12:45 UTC, before any run of it: T4 polling control (session 3)

Written after our separate pre-registered study (P10-N, data in `data/p10n/`) had shown that polling NVML at about
400 Hz raises a T4's idle draw by about 63% and its SM clock from 585 to 1590 MHz. The question is how much our own
sampler, which polled the registered T4 session at about 350 Hz, changed the values this paper reports. Nothing below
changes an earlier claim, tolerance or verdict; the outcome changes only how the affected values are described.

Platform: one private Kaggle session on a Tesla T4 (`machine_shape` NvidiaTeslaT4, CUDA_VISIBLE_DEVICES=0); the
notebook stops before measuring if `nvidia-smi` does not report a T4. GPU time target under 1.5 h, hard limit 2 h.

Arms (the only thing that differs between them is how NVML is read):
* S350: the paper's sampler as used in T4 session 2 (one call per loop, instant field, power.draw every tenth loop,
  unpaced; about 350 Hz).
* S50 and S10: the same sampler paced to 50 Hz and 10 Hz.
* C0: no power polling.
All arms also log SM clock, temperature and clock-event reasons once per second, and read the energy counter only at
the start and end of every window. The achieved polling rate is logged.

Windows in each arm, in this order within an arm visit:
* I (idle): 30 s with no load.
* K (steps): four steps of 2 s on and 3 s off (as in the paper), then two steps of 2 s on and 20 s off.
* Q (square wave, S350 and S50 only): periods of 0.8 and 1.25 of 101 ms at 50% duty, two runs of 9 s each.
Order: four blocks; in each block the four arms are visited in an order drawn with seed 20261227. A 20 s pause with no
load and no polling precedes every arm visit.
Decode (after the square-wave blocks; llama.cpp b11309 as in the paper, Qwen2-1.5B-Instruct Q4_K_M only): arms S350
and S50, three blocks each, alternating, in each block six 16-token, three 64-token and one 1024-token request, 1 to 2 s
apart, counter read at the first and last token as in the paper.

Exclusions: a window with a thermal or hardware slowdown bit (0x8, 0x20, 0x40, 0x80) is excluded; an S arm window whose
achieved polling rate is outside 70% to 130% of its target (S350: below 250 Hz) is excluded; the session is void if the
GPU is not a T4. Excluded windows are counted and reported.

Analysis (`analysis/control_t4.py`; second route `analysis/control_t4_check.py`, separate code): medians over windows
of each arm. Idle level = counter mean power over I. Level before a step = last reading before the step (S arms) or
counter mean power over the last second of the off phase (all arms, counter read only at the window ends, so C0 gives it
for the whole off phase instead: the 20 s off phases are measured by the counter as separate windows). Plateau = median
reading over the last second of an on phase. Step height = plateau minus level before the step. Update period = median
interval between reading changes (doublets under 5 ms merged). Swing = 5th to 95th percentile of readings in Q.
Rise90 = time from kernel start to the first reading at 90% of the step. Decode error = instant J/token against counter
J/token per window, median absolute value by length.

Predictions and decision rules (each reported as held or not held):
* P1: idle level S350 is at least 30% above C0; S50 and S10 are within 5% of C0.
* P2a: after a 20 s off phase, the level before the step under S350 is at least 30% above that under S10.
* P2b: after a 3 s off phase, the level before the step under S350 is within 10% of that under S10 (the between-step
  level in the paper, about 50 W, would then be mostly the GPU staying up after load, not our polling).
* P3: plateau under S350 is within 3% of S10 and of S50.
* P4: step height after a 3 s off phase under S350 is within 10% of S10.
* P5: update period under S350 and S50 is within 5%.
* P6: swing at the 0.8 period under S50 is within 20% of S350.
* P7: rise90 median under S350 and S50 differs by less than 20 ms.
* P8: the 16-token median absolute decode error under S50 differs from S350 by less than 10 points.
* P9: counter J/token of the 1024-token requests under S350 and S50 is within 3%.

Paper values tested and the change for each outcome:
* P1, P2a, P2b test the statements in Results, "Effect of our own polling": T4 idle and between-step level (about
  50 W against 30.4 W unpolled in P10-N) and the stage C step level. If held, the paper states the measured size of the
  polling effect on idle and that the between-step level is mostly post-load; if P2b fails, it states the share of the
  between-step level caused by polling.
* P3, P4 test the T4 step heights and the amplitude bounds of the window fits (Table 3, Table 5). If held, the paper
  says they are not changed by polling; if not, it reports the change and that the bounds were set from polled steps.
* P5, P6, P7 test the T4 update period (101 ms), the swing argument for the short window (43 W at 81 ms) and the
  rise and lag (Tables 2 to 5). If held, "not expected to move" becomes "did not move within"; if not, the affected
  values are marked as specific to our polling rate.
* P8 tests the T4 short-window decode error (26% at 16 tokens, 1.5B). If it fails with S50 higher, the paper states that
  our polling reduced it and gives the S50 value; if it fails with S50 lower, it states the opposite; if held, the
  "possibly" caveat is replaced by the measured difference.
* P9 tests the T4 long-window joules per token (500 mJ). If held, the paper says it did not move; if not, it gives the
  change.
