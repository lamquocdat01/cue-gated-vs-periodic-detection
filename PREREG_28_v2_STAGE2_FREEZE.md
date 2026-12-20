# PREREG 28 v2 — stage-2 freeze (VisDrone TRAIN; no test-dev pixel decoded)

> Clean copy of the frozen original (sha256 6ae5464040dc3b8e6f4c204da993ea565eb94e6b8e25650e1fe6d9fe62353fac, frozen 2026-12-13). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Date: 2026-12-13. Frozen under PREREG v2 sec. 8 and amendment v2.1 (`PREREG_28_v2_AMENDMENT_1.md`, tag `prereg-28-v2.1`).
Everything below uses VisDrone2019-VID TRAIN (56 sequences, 1 964 E3 VEHICLE onset events) only. VAL (7 sequences) was dumped and
cue-traced but is not used for any selection. No test-dev frame has been decoded, and no test-dev dump or cue trace exists at the
time of this freeze. The scoring code (`p8c_engine.py score`, `p8c_run.py` split test-dev, `p8c_scene_overlap.py`) refuses to run
until the local tag `prereg-28-v2-stage2` exists.

## 1. Rule D2 (re-measured timing) and D1 classes
| detector | TRAIN dump median s (ms) | s·f at 30 fps | a_max (30 fps) | primary deadlines (D1, all of 24/25/30 fps) |
|---|---|---|---|---|
| yolo26s@1024 (main) | 109.70 | 3.29 | 0.304 | L = 10 (classified at the nominal 30 fps, PREREG v2 sec. 2; L = 5 would be primary at 25 and 24 fps, so the 30 fps class of L = 5 is not robust to the frame-rate screen — reported, class unchanged) |
| yolo26n@640 (fast) | 28.22 | 0.85 | 1.0 | L = 3, 5, 10 |

Details: `results/p8c/stage2/deadlines_visdrone_train.csv`. Budgets {0.10, 0.15, 0.25} are all below a_max for both detectors and are
kept. Change from stage 1 (prior from UAVDT): main L = 5 moved from primary to appendix (s rose from the UAVDT prior because VisDrone
frames are larger). c_fast = s_fast / s_main = 0.257 (prior 0.446).

## 2. Cue costs (v1 protocol, 200 VisDrone TRAIN frame pairs, seed 42, 3 repeats, decoded frames)
c = t_cue / t_det, both from the same bench (`code/p8c/p8c_bench_c.py`, a port of `p2_bench_c_real.py`); median over repeats.

| cue | t_cue (ms) | c, main branch (t_det = 70.2 ms) | c, fast branch (t_det = 21.5 ms) |
|---|---|---|---|
| raw_diff | 6.70 | 0.095 | 0.312 |
| border_band | 7.07 | 0.103 | 0.329 |
| tiny_det (yolo26n@320, CPU) | 11.15 | 0.156 | 0.522 |
| orb_lite_diff | 13.55 | 0.194 | 0.633 |

No cue has c ≥ 1, so none is excluded. Note: the bench detector time (70.2 ms, decoded frame in RAM) is lower than the dump median
(109.7 ms, includes the dump loop overhead); c uses the bench ratio as in v1, s uses the dump median as in D2.

**Fix before freeze (recorded for transparency).** The first stage-2 run of `p8c_engine.py` divided t_cue by the dump median, giving
lower cue costs (main 0.061–0.124) than the v1 protocol. This was corrected to the v1 bench ratio above before any selection was
frozen and before any test-dev data existed. It brings the code into line with PREREG v2 sec. 4; it is not a deviation.

## 3. Recall chain r(a), κ(g) (pooled TRAIN fit, `p7_v4.fit`)
| detector | r_onset | mean per-frame recall | κ (g = 1, 2, 3) |
|---|---|---|---|
| yolo26s@1024 | 0.766 | 0.794 | 3.94, 3.80, 3.72 |
| yolo26n@640 | 0.530 | 0.604 | 2.13, 2.08, 2.05 |

## 4. σ_eff (amendment A4 item 8)
Median over 147 TRAIN C2 cells = 0.620 (p75 0.980); prior from UAVDT = 1.109. The larger (1.109) is used, so n_min = 4 212 events
for the planned power statement (unchanged from stage 1).

## 5. Floors, ε, TRAIN-selected configurations
`results/p8c/stage2/selections_train.json` holds, for every stratification (proxy ego, ORB ego, pooled), stratum × M_bin × branch ×
L: floor, ε = floor + 0.05, the iso-miss periodic stride, the C1 selection per cue and oracle, the C2 selection per cue × budget,
and the oracle selection. Grid: `results/p8c/stage2/configs_train.json` (periodic S lattice, gates 4 cues × 9 fire rates ×
R ∈ {15, 30, 60, ∞}, oracle k ∈ {1, 2, 3, 5} × R). θ are TRAIN pooled cue quantiles. Hit caches:
`results/p8c/cache/hits_*_train.parquet`.

## 6. Stage-2 predictions (`code/p8b/p8b_prereg_v2.py predict --stage 2`)
`results/p8b/predictions_v2_stage2.{csv,json}` (54 rows: ego proxy × M_bin × L × budget). Oracle B1 sign: 22 "+", 18 "~0", 14 "−";
at the main primary deadline L = 10: hovering 2 "+", 5 "~0", 2 "−"; moving 0 "+", 3 "~0", 6 "−". B2 (cheaper-denser) sign:
18 "+", 2 "~0", 34 "−". Real cues: predicted "≤ +δ" (gate not better than periodic by more than δ) everywhere.

## 7. Hard-stop check (stage-2 work plan, step B)
- Primary cell families after D2: main L = 10; fast L = 3, 5, 10 → 4 deadline families, not 0.
- Oracle B1 has "+" cells in the stage-2 predictions, including on the main primary deadline (hovering, L = 10).
- No deviation from PREREG v2 is needed to continue (dumps complete, 0 errors; all four cue costs measured).
→ No hard stop. Proceed to test-dev after the tag.

## 8. Data (not re-hosted; large files outside the repo)
Dumps and cue traces: `D:\Datasets\_derived\28\{dumps,cues}` (TRAIN 56 + VAL 7 sequences, both detectors, four cues).
Weights: `D:\Datasets\_models\28` (best.pt sha256 as in `PREREG_28_FREEZE.md`).

## 9. Hashes (sha256)
```
6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0  PREREG_28_v2.md
942cc783f3d4ef959b9c7bc2f65e44ab8886bb15b5c5d7bb0c08b6ad722f9cd9  PREREG_28_v2_AMENDMENT_1.md
193438ad5d0b7f89e4325ecf6269bd153f8c79ddb13d2c20a31ff0964cb7e41f  code/p8c/p8c_engine.py
49ff473d7a8b8f03cdab8fed77c88137943958690cb43c742856c6a955af3f2f  code/p8c/p8c_bench_c.py
d75369f74591fdcd65de630ad7757d54835185170a59fa8f734f2441d398b5c0  code/p8c/p8c_run.py
9e4297430512dea042bdaa09271517fa0c5addc16f6b727cd0686209fa372763  code/p8c/p8c_scene_overlap.py
d8325e002d8a9ea24afc6e7ce1caf45c609b1e69cb5b48dc14a62dbc4bf17eb9  code/p8b/p8b_prereg_v2.py
e4b08983f486b9d6fa6a1e2fca9dd0171d4cffefa1631c1dc2ec4e82a56f58d6  results/p8c/stage2/bench_c_visdrone_train.json
b39c133bb08d13b185c0cde11b550efecba49072989e01826454962e44adb158  results/p8c/stage2/configs_train.json
95f487b7ff0576aa57960901080f4bfb59251a5777fe3aab909cb0233779c7c2  results/p8c/stage2/deadlines_visdrone_train.csv
3bda12b1e73964c413532ac5abe4459eb7eafa30c53d785dfa34debf69701442  results/p8c/stage2/meta_train_yolo26n_640.json
d37c15f31d5b06bdc0e922b35aff71039bbb53fcb61bf2e85e7dbc2ce27120eb  results/p8c/stage2/meta_train_yolo26s_1024.json
5e60ec29909fdc5e427a1c1bb93add5bd1184312abc68ba84b64a2995566959d  results/p8c/stage2/selections_train.json
b6a2b0e4c368d8da138d724a40e2406441d4769c8f74df9bbec8ec6a6ccb9e59  results/p8c/stage2/sigma_eff_train.csv
75cea5416bf4736c67c9b8c6568692fc243754aebf39fc1b2fcf7498d2b5d0b2  results/p8c/stage2/stage2_summary.json
7bd3a8dbdd40df1514d9a21611f5f1bada33bc8afb1f3675a933706da173f03f  results/p8b/stage2/recall_params_visdrone_train.json
c1cc083410338b1079bb69eee0761289c111f51fc89676e6cc4f75305c470962  results/p8b/stage2/timing_visdrone_train.json
30edbe14138fef643ef6066785f5d1e6e9831e33080dbb5aae7965458820e550  results/p8b/predictions_v2_stage2.csv
8c609602f4055ddd50153878e1d8ac13dd52d4527c15dd334d7f6128d285410a  results/p8b/predictions_v2_stage2.json
```
