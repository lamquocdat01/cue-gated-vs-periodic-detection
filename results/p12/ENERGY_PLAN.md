# Board energy on the Jetson Orin Nano: measurement plan (written and hashed before the first real run)

> Clean copy of the frozen original (sha256 aae1e6ef7c1ff109333d76ddb7e9e6a75adc9cd24c14bf4017d62c8e9b5f393c, frozen 2026-12-18). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Date: 2026-12-18. Status: **descriptive measurement, made after the confirmatory tests** (UAVDT v1, VisDrone v2 stage 3). It is not a
confirmatory test and changes no confirmatory number. Code: `code/p12/p12_make_schedules.py` (Windows), `code/p12/p12_orin_energy.py`
(on the board), `code/p12/p12_energy_analyze.py` (Windows). Queue evidence: `results/p12/QUEUE_CHECK.md`.

## 1. Device (recorded by the harness at start; read-only, nothing changed)
Jetson Orin Nano Engineering Reference Developer Kit Super, L4T R36.5.0 (`nvidia-l4t-core 36.5.0-20260115194252`), power mode
**15W (mode 0) as found — not changed**; `jetson_clocks` not run (needs sudo; the board stays under its default DVFS governors);
fan as found. TensorRT 10.3.0, OpenCV 4.13.0, NumPy 1.26.4, Python 3.10.12; PyTorch not installed (not needed).
Power: on-board INA3221 via the kernel hwmon driver (`/sys/class/hwmon/hwmon1`, rails VDD_IN = board input, VDD_CPU_GPU_CV, VDD_SOC),
the usual sysfs convention of the INA3221 driver (`in{n}_input` mV × `curr{n}_input` mA). **VDD_IN is the reported quantity**; the two sub-rails are logged.

## 2. Workload (real; no busy-loop is reported)
- **Detector:** the paper's main detector, YOLO26-s VisDrone @1024 (Kaggle ONNX export `yolo26s_visdrone_1024_1024.onnx`,
  sha256 2745b07e…3c734 = `exports.json`), TensorRT **FP16** engine built on the board with `trtexec --fp16`. CPU letterbox
  (114 pad, RGB, 1/255), end-to-end output (1, 400, 6), boxes with conf ≥ 0.001 rescaled to the frame. Backend differs from the
  laptop (OpenVINO on Iris Xe); weights are the same.
- **Cues:** `raw_diff`, `border_band`, `orb_lite_diff` = the paper's functions (`code/p2/p2_cues.py`, copied unchanged, OpenCV on the
  CPU). `tiny_det` = YOLO26-n VisDrone @320 (ONNX exported locally from `best.pt` sha256 4dc79ab7…72e3, opset 17, sha256
  38420871…4f81), TensorRT FP16 on the GPU, score = max confidence (the laptop ran it with OpenVINO on the CPU).
- **Frames:** all **10 VisDrone test-dev sequences with proxy ego label "moving"** (4 407 frames, 680×382 to 2720×1530 px; names
  in `results/p12/schedules.json`), JPEG-decoded **once** before the campaign (`--prep`) to raw uint8 arrays (16.3 GB) on the board's
  NVMe and read per frame with `np.load` in every configuration, paced at **30 frames/s**. This stands in for decoded frames delivered
  by a camera ISP: a functional test (not reported) showed CPU JPEG decoding alone takes ≈ 39 ms per 1360×765 frame on this board,
  more than a frame period, and it is absent on a camera node. The sequences are looped; the cue's previous frame is reset at each
  sequence start.
- **Operating point (frozen, not re-selected):** stage-2 TRAIN C2 selection of cell (proxy | moving | >20 | main | L = 10) at budget
  a = 0.25 — the only budget at which all four cues have a testable V1 cell. raw_diff θ = 0.1675, R = 15; border_band θ = 0.2157,
  R = 15; orb_lite_diff θ = 0.1696, R = 30; tiny_det θ = 0.9286, R = 15 (`selections_train.json`, hash-frozen).
- **Schedules (replayed, from the dumps/cue traces of test-dev; `p12_make_schedules.py`):** gate fires where the laptop cue score
  ≥ θ or local frame index ≡ 0 (mod R). Periodic fires on ⌊kS⌋ per sequence with S = 1/(a_G + c_main), i.e. at the **matched
  estimated compute cost** of the paper. On these sequences: a_G = 0.173 / 0.120 / 0.039 / 0.113 and periodic activation
  0.270 / 0.225 / 0.234 / 0.270 (raw / border / ORB / tiny). The board runs the cue on every frame (real cost) but the detector
  fires by the replayed pattern, so the gate's detector activity equals the one scored in the paper.

## 3. Configurations (14) and protocol
idle (both engines loaded, raw frames read and paced, no inference) · det_all (detector on every frame) · cue_<c> × 4 (cue on every
frame, no detector) · periodic_<c> × 4 · gate_<c> × 4.
Each run: 60 s warm-up (loop frames 0–1 799, not measured), then **600 s of video measured** (18 000 frames). If the work does not
fit in real time the measured window is longer than 600 s (wall time recorded; lag fraction reported).
**3 repeats** per configuration; the 42 runs in an order shuffled with `random.Random(28)`. Before every run: wait until tj ≤ 63 °C
(idle tj at the queue check: 61.5 °C), at most 15 min, wait logged. Board at rest (engines loaded, process sleeping) 120 s once at
the start, reported separately. Power sampled at **20 Hz** (≥ 10 Hz), temperatures and GPU/CPU clocks at 1 Hz, all saved per run.
Energy = trapezoidal integral of VDD_IN over the measured window.
**Validity:** a run is invalid if a docker container appears, sampler read errors > 1 % of samples, or effective sample rate < 10 Hz.
Invalid runs are listed and, if the window allows, repeated once at the end; no other run is discarded or repeated.

## 4. Quantities
- Per configuration: total J per second of video (E/600) and J per frame (E/18 000), mean over repeats with 95 % CI (t, 2 df).
- P_idle = mean power of `idle`. Incremental energies above idle: e_det = (E_det_all − P_idle·W)/n_det (J per detector call),
  e_cue(c) = (E_cue_c − P_idle·W)/n_frames (J per cue evaluation).
- Decomposition of each periodic/gate configuration per second of video: idle = P_idle·W/600; detector = e_det·n_det/600;
  cue = e_cue(c)·n_frames/600; total = measured; residual = total − sum (reported). Component CIs: parametric bootstrap over the
  configuration means (normal, se from the 3 repeats), 10 000 draws, seed 42.
- On-board times: median cue and detector time per frame (`cue_<c>` and `det_all` runs, median over repeats).
- **κ_Orin(c) = t_cue / t_det on the board** (time ratio, the on-board analogue of c). Its position on the κ sweep of the cue-cost sensitivity analysis is
  κ*(c) = κ_Orin(c) / c_main,bench(c) (that analysis scales the laptop bench c by κ). An energy ratio e_cue/e_det is also reported.
- Gate vs matched periodic, per cue: Δ_c = total(gate_c) − total(periodic_c) in J/s of video, Welch 95 % CI (3 vs 3), also as % of
  the periodic total and of the periodic above-idle energy.

## 5. Reading fixed in advance (descriptive; whatever comes out is reported verbatim)
For each cue c:
- **CI of Δ_c entirely below 0:** "At its frozen operating point the <c> gate drew less board energy than periodic detection at the
  matched estimated compute cost (Δ = x J/s, 95 % CI [l, u]); the miss-rate comparison at this cost still favours periodic
  detection (main text)."
- **CI contains 0:** "Board energy of the <c> gate and of periodic detection at the matched estimated compute cost did not differ
  resolvably (Δ = x J/s, 95 % CI [l, u])."
- **CI entirely above 0:** "The <c> gate drew more board energy than periodic detection at the matched estimated compute cost
  (Δ = x J/s, 95 % CI [l, u]): on this board the matched-cost comparison of the main text is, if anything, favourable to the gate."
No sentence says "saves energy" unless the first case holds. Laptop-time results keep the wording "estimated compute cost"; measured
energy is used only for this Orin measurement (Supplement S8 and one pointer in Limitations).

## 6. After the campaign
Copy `~/p28_energy/raw/` to `results/p12/raw/`, check every sha256 against the board's SHA256SUMS, then delete the board copies of
frames/engines/raw only after the check passes. Nothing on the board outside `~/p28_energy` is touched. Power mode and clocks were not
changed, so there is nothing to restore; the harness records nvpmodel and governors at start and the analysis records them at the end.

## 7. Harness shake-out before the plan was hashed (not reported)
`--smoke` at 11:28–11:30 (2 configurations × 20 s, files `raw/smoke_20261218_112815_*` on the board, never analysed): sampler 20.0 Hz,
VDD_IN value updates ≈ 18 Hz under load (constant at rest: the INA3221 reading is quantised), 0 read errors; detector call 73 ms
median including CPU letterbox/normalisation at the 15W clocks (TensorRT GPU compute 22.4 ms by `trtexec`); tiny-detector cue 10 ms.
Consequence fixed now: `det_all` cannot run at 30 frames/s, so its measured window is longer than 600 s (≈ 23 min); the incremental
energy per detector call is still E − P_idle·W over its own wall time. All other configurations fit a frame period on average.
Board power mode 15W (CPU ≤ 1.4976 GHz, schedutil; GPU 306–612 MHz, nvhost_podgov), fan PWM 114 (as found). Expected campaign end
≈ 21:30 ICT.
