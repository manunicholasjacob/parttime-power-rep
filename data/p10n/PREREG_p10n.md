# P10-N pre-registration (frozen 23 Dec 2026, before any experimental run)

Author: Manu Nicholas Jacob. Harness, chains and analysis drafted with AI assistance (disclosed in the paper).
This file is committed before any run of arms G1 to G4 or P1 to P4. Feasibility probes done before freezing
(listed in section 7) measured nothing that enters a result.

## 1. Question

Energy-aware configuration selection for DNN inference (pick the configuration with the least energy per request
that meets a latency SLO) is calibrated and judged with on-device telemetry. **Does the selected configuration, and
the saving it reports against the platform's shipped default, survive a change of on-device meter, a physical
validity gate, and a bounded systematic error, beyond the flips that measurement noise alone produces?**

We do not claim to know which meter is correct (no external meter). The measured quantities are decision flip
rates and the spread of reported savings across defensible meter choices, compared with a null flip rate obtained
by resampling one meter against itself.

Design review (23 Dec) found that sampled-power error on NVIDIA GPUs (Yang, Adamek, Armour, SC24), the energy versus
time tuning difference (Schoonhoven et al., PMBS 2022) and SLO-aware DVFS beating `ondemand` (Zhou and Lin JSA 2023;
zTT; GearDVFS) are known. They are background here, not claims. A policy-versus-governor saving is reported only as
an interval across meters.

## 2. Platforms

* **Pi**: Raspberry Pi 5 (BCM2712, 4x Cortex-A76, 2 GB), Raspberry Pi OS (2025-05-13 image), kernel 6.12.93, kernel
  default governor `ondemand` (CONFIG_CPU_FREQ_DEFAULT_GOV_ONDEMAND=y), 10 clocks 1500 to 2400 MHz, ONNX Runtime
  1.24.3 CPU EP, default intra-op threads (thread count is fixed and is never a knob). Meter: PMIC through the
  firmware mailbox (`/dev/vcio`, in-process, no fork), full 24-channel scan.
* **Laptop GPU**: RTX 3050 Laptop (4 GB, Ampere GA107), driver 610.74, WSL2 Ubuntu, ONNX Runtime GPU (CUDA EP).
  Clocks cannot be locked (verified), so the GPU knobs are precision and request batching. Meters: NVML sampled
  power (`nvmlDeviceGetPowerUsage`) polled at 10 Hz (and 1 Hz by subsampling, the `nvidia-smi -l 1` practice) and
  the NVML cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`) read at window start and end.
* **T4 (optional third platform)**: Kaggle Tesla T4 (Turing), private notebook, free quota; same GPU harness.
  Reported if obtained; its absence changes no prediction on the other two.

## 3. Workloads

* Calibration models (rule fitting only): ResNet-18, MobileNetV2, SqueezeNet 1.1, GoogLeNet (ONNX model zoo).
* Held-out models (all evaluations of transfer): SSD-MobileNetV1 (detection), UltraFace RFB-320 (face detection),
  Mosaic fast-neural-style (image-to-image), Tiny-YOLOv3 (detection), downloaded 23 Dec from github.com/onnx/models.
  Any held-out model that fails to run on a platform is dropped on that platform and reported; none is replaced.
* Traces (open-loop arrivals, seeded): periodic, Poisson, on-off bursty (exponential on and off periods, mean 2 s
  each, Poisson inside on-periods). Rate per model and platform = 0.3 / t_b1 for the periodic and Poisson traces and
  0.6 / t_b1 inside on-periods, where t_b1 is that model's batch-1 (GPU) or 2400 MHz (Pi) service time measured in
  the grid arm. SLO per model = 4 x t_b1 at p99 (Pi: 3 x the 2400 MHz service time).

## 4. Arms

* **G1 telemetry probes (laptop)**: (a) update periods: poll power and counter at about 1 kHz for 10 s idle and 10 s
  under a steady matmul load; (b) polling effect: 60 s idle windows with power polled at 0, 1, 10, 100, 1000 Hz,
  counter read at ends only, 5 reps, shuffled; (c) square wave: matmul bursts with 50% duty at periods 10, 20, 50,
  100, 200, 500, 1000, 2000 ms, 20 s windows, random phase, 3 reps; reference = duty-weighted mean of steady busy and
  idle power measured with the counter in the same session.
* **G2 grid + traces (laptop)**: for every model, configurations {fp32, fp16} x {immediate batch 1, coalesce 5 ms
  max 4, coalesce 20 ms max 16} (batching only where the model accepts a dynamic batch), each under each trace, 20 s
  windows, 5 reps, order shuffled within a rep; energy per served request by counter, by 10 Hz samples and by 1 Hz
  samples; p99 latency; GPU clock, temperature and throttle reasons logged.
* **P1 validity map (Pi)**: pure-compute floating-point loop in 0 to 4 processes x 10 clocks x 3 reps, 10 s
  windows, firmware clock and core voltage read per cell.
* **P2 square wave (Pi)**: 4-process busy/idle square wave, 50% duty, periods 20, 50, 100, 200, 500, 1000, 2000 ms,
  2400 MHz pinned, 20 s windows, random phase, 3 reps, steady busy and idle reference in the same session.
* **P3 grid (Pi)**: all 8 models x clocks {1500, 1700, 1900, 2100, 2300, 2400} saturating 8 s windows x 3 reps.
* **P4 traces (Pi)**: held-out models x 3 traces x {pinned 1500, 1700, 1900, 2100, 2300, 2400; governors
  ondemand (shipped), schedutil, conservative, performance, powersave} x 3 reps, 40 s windows, shuffled.

Gating (Pi): a clock fails the gate if in P1 any per-process power increment at that clock is negative or any two
increments differ by more than a factor of 2, or if the core-rail dynamic power at 4 processes departs from a
least-squares fit to V^2 f over the 10 clocks by more than 15%. All configurations at a failing clock are removed by
the gated meter. (Applied to multi-core configurations; the inference runtime uses 4 threads.)

## 5. Meters compared (all from the same runs)

* GPU: C = counter (reference role, called "best on-device reference", not ground truth); S10 = 10 Hz samples x
  time; S1 = 1 Hz subsample.
* Pi: M = full-scan summed rails at the achieved rate; M1 = same subsampled to 1 Hz; K = core rail only;
  A = affine missing-load band, P_in = 1.1451 P + 0.5879 W (a community fit, github.com/jfikar/RPi5-power, used only
  as a plausible systematic error, not as a calibration); G = M with the gate applied.
* Null: for each meter, decisions computed on two random disjoint halves of the repetitions (1000 splits); the null
  flip rate is the mean fraction of decisions that differ between halves.

Decision = argmin over configurations of energy per served request subject to p99 <= SLO, per (held-out model,
trace). Transferred rule = the configuration (GPU) or clock (Pi) minimizing the mean of energy normalized to the
default across calibration models under the same trace, applied to held-out models. Default = fp32 immediate
batch 1 (GPU), `ondemand` (Pi). Reported saving = 1 - E(selected)/E(default) under the same meter.

## 6. Predictions

| ID | Prediction | Fails if |
|---|---|---|
| H1 | GPU steady load: S10 and C agree within 3% | differ by more than 5% |
| H2 | GPU polling at 1000 Hz versus 0 Hz changes counter idle energy by less than 2% | more than 5% |
| H3 | GPU square wave: at some period of 200 ms or less, S10 departs from the reference by 10% or more while C stays within 5% at every period | C departs by more than 10% at any period (then C is not an integrator and is reported as such) |
| H4 | GPU laptop: S10-versus-C (and S1-versus-C) decision flips on held-out cases exceed the null flip rate of C by at least 10 points | flip rate within 5 points of null |
| H5 | Pi P1: the gate fails 1500 MHz and passes every clock of 1800 MHz and above | any clock at or above 1800 MHz fails (then those configurations are gated out and the failure is reported) |
| H6 | Pi decisions: across meters {M, M1, K, A, G} the selected clock changes in at least 25% of held-out (model, trace) cases, more than the null rate of M | changes within 5 points of null |
| H7 | Pi saving of the per-model selection against `ondemand`: the spread across meters is at least 5 percentage points for the median case | spread under 2 points |
| H8 | T4 (if run): S10-versus-C flips are fewer than on the laptop | more than on the laptop |
| H9 | Transferred rule (calibration to held-out) attains at least 80% of the per-model selection's saving under C (GPU) and G (Pi) | under 50% |

Kill criterion: if H4 and H6 both fail (no meter-induced flips beyond noise on either platform) and H7 fails, the
claim "the meter picks the policy" is false; the result is then written up as a robustness note (decisions are
stable to meter choice on these platforms), not as this paper.

## 7. Feasibility probes before freezing (no result use)

NVML counter and power readable in WSL2 (counter increments in mJ). `nvidia-smi -lgc` refused in WSL2 and as a
Windows non-administrator. Pi governors, frequency table, kernel default governor read from /boot/config. PMIC
readable through /dev/vcio (existing reader on the board).

## 8. Exclusions and deviations

Windows with a thermal or hardware slowdown reason (NVML clock-event bits 0x8, 0x20, 0x40, 0x80; GPU; the software power cap 0x4 is normal shipped behaviour and is logged, not excluded) or a nonzero `get_throttled` bit (Pi) are excluded and
counted. Any deviation from this file is logged in DEVIATIONS.md with date and reason before the affected analysis.

## 9. Amendments before any run

* A1 (23 Dec 2026, 23:10 UTC, before any Pi or GPU run; the laptop lock was held by another job and the Pi queue
  had not reached P10-N): a Pi P4 window lasts max(40 s, 15 / rate), so every window expects at least 15 requests.
  Reason: Mosaic's single-inference time (about 2 s on one laptop core, measured in a CPU feeds check) would leave
  about 6 requests in 40 s, too few for a p99.

* A2 (24 Dec 2026, 13:05 UTC, after the laptop smoke test and before any full G1 or G2 run on any platform): the
  smoke test (quick G1, 6 to 10 s windows, one repetition; not used for any result) showed that while the energy
  counter was itself polled at about 1 kHz together with the power reading (arm G1a), the counter's mean power was
  far below the sampled power (idle 3.3 W against 8.2 W; under load 5.7 W against 39.9 W), whereas in windows where
  the counter was read only at the ends it agreed with the samples to within about 10%. New arm **G1d**: counter
  only (power not polled), read at 0 (ends only), 1, 10, 100 and 1000 Hz, idle and under a steady matmul load,
  20 s windows, 5 repetitions, shuffled. **H2b**: under load, reading the counter at 1000 Hz lowers its mean power
  by at least 10% relative to reading it only at the ends; fails if the difference is under 5%. Because the smoke
  test suggested the direction, H2b is labelled confirmatory-after-pilot in the paper, and the smoke values are
  never reported as results.
* A3 (same time): the smoke G2 run ended without a traceback during model preparation (CUDA EP). G2 now probes
  every (precision, batch) combination in a child process before use; a combination that crashes is dropped and
  reported. No configuration was otherwise changed.

## 10. Deviations recorded before the affected analysis (DEVIATIONS)

* D1 (25 Dec 2026, before computing H9 on the Pi): section 5 defines the transferred rule against the default under
  each trace, but the Pi calibration models ran only in the saturating P3 grid (no traces, no governor). On the Pi
  the rule is therefore the pinned clock minimizing the mean energy per inference, normalized to 2400 MHz, across the
  four calibration models in P3, among clocks that pass the gate; it is applied to the held-out P4 cases and scored
  against the per-model selection under meter G.
* D2 (25 Dec 2026, before computing H6 and H7): the gated meter G removes every configuration that runs at a failing
  clock; besides the pinned clock this includes the powersave governor, which holds the minimum clock (1500 MHz).
* D3: the Pi split-half null uses halves of one repetition each (three repetitions), as section 5 implies.
* A4 (26 Dec 2026, 01:15 UTC, before any laptop G1 or G2 window that will be used): (i) the laptop chain was stopped
  at 01:12 UTC on 26 Dec. Its smoke gate had passed although no G2 model ran (a probe crashed with SIGBUS, rc -7), and
  a file search by another process overlapped the first G1 windows (01:04:53 to about 01:07:20 UTC). The 19 G1
  records taken are kept, marked contaminated, in data/partial_26dec/ and are not used. (ii) Cause of the SIGBUS:
  three CUDA libraries in the virtual environment the laptop chain borrowed were truncated on disk (cuDNN engines
  precompiled and ops, cuBLASLt). The chain now uses the same package versions (cuDNN 9.10.2.21, cuBLAS 12.8.4.1,
  CUDA runtime 12.8.90 and companions) from another environment on the same machine whose files match their pip
  RECORD sha256 hashes. (iii) Every GPU session is CUDA-only, refuses CPU fallback and records its active providers in
  each record; a session without the CUDA provider is an error. (iv) The smoke gate covers all eight models and fails
  if any model is skipped, any window lacks the CUDA provider, or FP32 batch-1 is unavailable. (v) G1 is rerun in
  full, including G1a and every window that started before 01:07:30 UTC, then G2.
* A5 (26 Dec 2026, 01:15 UTC): the Kaggle T4 G2 results are withdrawn from analysis. The run log shows that the CUDA
  provider failed at session creation for Mosaic, SSD-MobileNetV1, ResNet-18 and GoogLeNet FP32, and ONNX Runtime
  retried on the CPU, so those windows measured an idle GPU; the remaining held-out cases had at most one feasible
  configuration or ran at mean batch 1. No T4 decision is valid. The T4 G1 probes used a CUDA-only MatMul session and
  are kept. A repeat T4 G2 run with the A4 safeguards is prepared and needs approval before it is started.
* A6 (26 Dec 2026, 01:50 UTC, before the repeat T4 run): the repeat T4 G2 run is started as prepared, with one added
  check. A preflight runs one 2 s pass over all 8 models; the job stops unless all 8 files match their hashes and
  every model runs FP32 with the CUDA provider first. Preflight records are not analysed. Design, seeds, repetitions,
  hypotheses and decision rules are unchanged; H8 is judged on this run only.

## 11. Corrections to the record (26 Dec 2026, 01:30 UTC)

* A2 is stamped 13:05 UTC but was committed at 12:56 UTC on 24 Dec; the T4 run that used it started at 12:59:57 UTC.
  The stamp is wrong by nine minutes; the order (amendment committed before the T4 run) holds.
* D1 to D3 were written at about 18:14 UTC on 25 Dec, after the last Pi window (18:06:47 UTC) and after a first
  analysis pass had printed the Pi decision table. They are post hoc analysis choices and are reported as such; the
  paper gives the count of changed choices with and without D2. The H9 summary's median and 2% filter were not
  specified in section 5 either.
* H5 is a replication: an earlier campaign on this board had shown a negative per-core step at 1500 MHz.
* A repeat T4 decision run (G2 only, CUDA-only sessions, pinned CUDA 12.8 / cuDNN 9.10.2.21 wheels) is prepared in
  kaggle/kernel_v3_NOT_PUSHED/ and has not been pushed; expected about 2.5 GPU hours of the free weekly quota.
* 26 Dec 2026, 13:50 UTC: the analysis code for the repeat T4 run (commit 7b1d542, 01:53 UTC 26 Dec) was committed
  before the run's output arrived (13:43 UTC 26 Dec) and was not changed afterwards. The output has 360 decision
  windows, all with the CUDA provider first; none was excluded. H8 cannot be scored until the laptop run exists; the
  T4 side is recorded (S10 flip rate 2.2% against a null of 15.3%; 0 of 6 full-data flips).
* 27 Dec 2026: laptop G1 (108 records) and G2 (370 records, 360 windows) copied unchanged (sha256 7ca32d74..., c0cd4aa9...).
  All G2 windows CUDA first, none excluded (no thermal or hardware slowdown bit; 12 windows carry the software power
  cap, logged), every request served, GPU 50 to 68 C. The same 12 probe failures (FP16 conversions, fixed-shape batch)
  occurred in the smoke test and the main run and are dropped as A3 specifies. Verdicts as written: H1 did not hold
  as computed by the committed analysis (G1a, where the counter itself was polled; +135%); H2 did not hold (+27.8%);
  H2b held (-72.3%); H3 did not hold; H4 did not hold (S10 7.3%, S1 13.5%, null 37.9%); H8 held (T4 2.2% against
  laptop 7.3%); H9 GPU not evaluable (no held-out case saved more than 2%). Kill criterion not met as written (H7 held
  with the core rail). Exploratory: S10 and C as defined agree within 2.3% in the busy reference windows.
