# cue-gated-vs-periodic-detection

Code, pre-registrations, derived results and board energy data for the paper below.

## Paper

| | |
|---|---|
| title | **When Is Periodic Detection Enough? Two Pre-Registered Tests of Cue-Gated Detection on Edge Aerial Video** |
| author | Dat Lam Quoc — FPT School of Business and Technology (FSB) – FPT University, Ho Chi Minh City, Vietnam — ORCID [0009-0004-5432-9343](https://orcid.org/0009-0004-5432-9343) |
| status | manuscript, December 2026 (not included here) |
| release | `v1.0.1` (20 December 2026), the release cited by the manuscript |

## What the repository contains

A mobile or edge camera node — here a UAV — can run its detector on every *S*-th frame (periodic schedule) or only when a cheap
cue fires (cue-triggered gate), at the same estimated compute cost. The paper gives miss and onset-latency laws for both
policies, a gain–cost identity in which the cue cost enters linearly, a density / ego-motion condition under which no gate can
win with a perfect detector, and a post hoc low-budget screening bound on the cue's onset separation, valid with finite refresh
and dependent misses; from these it derives a screening procedure for gates. It then reports two pre-registered tests:

1. **UAVDT** (`PREREG_28.md`): channel parameters and thresholds estimated on TRAIN; the predicted sign of the gate advantage
   frozen for 72 confirmatory cells before TEST was opened. Result: **62 correct, 5 wrong, 5 inconclusive** (the 24 H2 iso-KPI
   cells count as correct under the scoring rule but carry no evidence); no gate beat the periodic schedule at matched cost.
2. **VisDrone2019-VID** (`PREREG_28_v2.md`, amendment 1, stage-2 freeze on TRAIN), frozen in two stages before any test-dev
   frame was decoded. Result: **H1 supported** — in all 19 testable primary cells no cue gate beat periodic detection (periodic
   better in 19, 18 after Holm). An oracle gate (positive control), analysed descriptively because H2 had no testable cell,
   beat periodic detection at equal cost in every testable density > 20 cell of the main branch and in 12 / 12 iso-miss cells.
   H3 (cheaper detector run more often) not refuted in any of 27 cells; H4 (recall-chain model of periodic miss, MAE ≤ 0.05)
   not supported (MAE 0.068); H5 (attainability of the miss target on TEST) holds only partly. Removing the 2 / 17 test-dev
   sequences that share a frame with the detector's training images (A3) changes no verdict.

Post hoc analyses (labelled as such; not part of either confirmatory family) extend the theory (`THEORY_28_V2.md`,
`results/p7`, `results/p8`), sweep the cue cost (`results/p11`) and measure board energy (`results/p12`, descriptive).

The paper calls the VisDrone hypotheses V1–V5; the files here call them H1–H5 (C1 = iso-miss, C2 = matched cost).

## Frozen files and hashes

Each pre-registration was frozen by sha256 before the corresponding test data were opened; the two post hoc plans were hashed
before their computation. The frozen originals are not distributed here: this repository holds English translations or clean
copies, and each copy states the sha256 of its original. **The originals match the hashes below, and the timestamped original
commits are provided to the editor and reviewers on request.** [`HASHES.md`](HASHES.md) lists every frozen document and every
file whose hash a freeze manifest lists, with the relation of the distributed copy to the frozen original (code copies keep every
code token; result files keep every key and value).

| item | file here | sha256 of the frozen original | frozen |
|---|---|---|---|
| UAVDT pre-registration | `PREREG_28.md` | `81c19b43473e54d9be13be4e7ecaebbaab9e35d479f6027b247afc6b0a3640ab` | 2026-10-01, tag `prereg-28-v1`, commit `5cfe901` |
| UAVDT confirmatory cells | `results/p2/prereg_cells.json` | `fb30790c2057755dfbc510e9001ef662a4ad3277b7934da2099a8fe41c8a087e` | same freeze |
| UAVDT freeze manifest | `PREREG_28_FREEZE.md` | `8b99819850e79e54ec63d64a8086e2914b69404bddbc835ab2d21d0878a147be` | same freeze |
| UAVDT TEST opened | — | — | once, 2026-10-03, with the frozen scorer `code/p2/p2_prereg_score.py` |
| VisDrone stage-1 pre-registration | `PREREG_28_v2.md` | `6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0` | 2026-12-12, tag `prereg-28-v2`, commit `95518ab` |
| VisDrone stage-1 freeze manifest | `PREREG_28_v2_FREEZE.md` | `3eb027b788e421e30d6bd4f3a57ba3e16d0c8e6f071f2651a2098edaf1cb074c` | same freeze |
| VisDrone amendment 1 (before any detector run on VisDrone) | `PREREG_28_v2_AMENDMENT_1.md` | `942cc783f3d4ef959b9c7bc2f65e44ab8886bb15b5c5d7bb0c08b6ad722f9cd9` | 2026-12-13, tag `prereg-28-v2.1`, commit `0fb7a83` |
| VisDrone stage-2 freeze (TRAIN only) | `PREREG_28_v2_STAGE2_FREEZE.md` | `6ae5464040dc3b8e6f4c204da993ea565eb94e6b8e25650e1fe6d9fe62353fac` | 2026-12-13, tag `prereg-28-v2-stage2`, commit `8729a2a` |
| VisDrone test-dev scored | — | — | once, 2026-12-13, `code/p8c/p8c_engine.py score` |
| cue-cost sensitivity plan (post hoc) | `results/p11/SENSITIVITY_PLAN.md` | `5b89d11fd7333199e185ed2ae534613bb9fd8b00d86fa022209e326dd15c2bf2` | 2026-12-18 |
| board energy plan and amendment (descriptive) | `results/p12/ENERGY_PLAN.md`, `results/p12/ENERGY_PLAN_AMENDMENT_1.md` | `aae1e6ef7c1ff109333d76ddb7e9e6a75adc9cd24c14bf4017d62c8e9b5f393c`, `b3e8c03bd8a5f65e40429c72cd8dcb2e73715525999dc8dd3a1f218dfda1aa0f` | 2026-12-18 |

Two scripts of the second pre-registration differ from their frozen hash by documented post-opening changes
(`code/p8c/p8c_engine.py`: on-time KPI guard and an optional output folder; `code/p8c/p8c_scene_overlap.py`: `--out` option);
see `RESULTS_28_V2.md` sec. 9 and 11. Machine-specific absolute paths are replaced by the placeholders `<repo>`, `<workspace>`,
`$THS_DATASETS` and `<home>` (listed in `HASHES.md`).

## Results: UAVDT TEST

| group | cells | correct | wrong | inconclusive |
|---|---|---|---|---|
| H2 | 24 | 24 | 0 | 0 |
| H3-H5 | 24 | 21 | 1 | 2 |
| H8 | 24 | 17 | 4 | 3 |
| **all** | 72 | 62 | 5 | 5 |

Δ̂ = miss_P − miss_G at matched cost (> 0: the gate misses fewer onsets); H8: ΔΔ̂ = Δ̂(yolo26n@640) − Δ̂(yolo26s@1024); H2 (iso-KPI):
a_G + c − a_P(ε) (−∞: no periodic stride reaches ε). 95 % paired sequence-bootstrap CI, B = 1000, seed 42. Full table with counts and
Holm values: `results/p3/cells_test.csv`, `RESULTS_28.md`; post hoc analyses: `RESULTS_28_EXPLORATORY.md`, `results/p3/exploratory/`.

<details><summary>All 72 cells</summary>

| # | hyp. | KPI | ego | M | cue | prediction | TEST estimate | 95 % CI | result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | H2 | iso_L3 | hovering | 6-20 | border band | <=0 | −∞ | [−∞, -0.580] | correct |
| 2 | H2 | iso_L5 | hovering | 6-20 | border band | <=0 | −∞ | [−∞, -0.559] | correct |
| 3 | H2 | iso_L3 | hovering | >20 | border band | <=0 | −∞ | [−∞, −∞] | correct |
| 4 | H2 | iso_L5 | hovering | >20 | border band | <=0 | −∞ | [−∞, −∞] | correct |
| 5 | H2 | iso_L3 | moving | 6-20 | border band | <=0 | −∞ | [−∞, −∞] | correct |
| 6 | H2 | iso_L5 | moving | 6-20 | border band | <=0 | −∞ | [−∞, −∞] | correct |
| 7 | H2 | iso_L3 | hovering | 6-20 | ORB-lite diff. | <=0 | −∞ | [−∞, -0.504] | correct |
| 8 | H2 | iso_L5 | hovering | 6-20 | ORB-lite diff. | <=0 | −∞ | [−∞, -0.446] | correct |
| 9 | H2 | iso_L3 | hovering | >20 | ORB-lite diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 10 | H2 | iso_L5 | hovering | >20 | ORB-lite diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 11 | H2 | iso_L3 | moving | 6-20 | ORB-lite diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 12 | H2 | iso_L5 | moving | 6-20 | ORB-lite diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 13 | H2 | iso_L3 | hovering | 6-20 | raw diff. | <=0 | −∞ | [−∞, -0.520] | correct |
| 14 | H2 | iso_L5 | hovering | 6-20 | raw diff. | <=0 | −∞ | [−∞, -0.458] | correct |
| 15 | H2 | iso_L3 | hovering | >20 | raw diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 16 | H2 | iso_L5 | hovering | >20 | raw diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 17 | H2 | iso_L3 | moving | 6-20 | raw diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 18 | H2 | iso_L5 | moving | 6-20 | raw diff. | <=0 | −∞ | [−∞, −∞] | correct |
| 19 | H2 | iso_L3 | hovering | 6-20 | tiny det. | <=0 | −∞ | [−∞, -0.526] | correct |
| 20 | H2 | iso_L5 | hovering | 6-20 | tiny det. | <=0 | −∞ | [−∞, -0.518] | correct |
| 21 | H2 | iso_L3 | hovering | >20 | tiny det. | <=0 | −∞ | [−∞, −∞] | correct |
| 22 | H2 | iso_L5 | hovering | >20 | tiny det. | <=0 | −∞ | [−∞, −∞] | correct |
| 23 | H2 | iso_L3 | moving | 6-20 | tiny det. | <=0 | −∞ | [−∞, −∞] | correct |
| 24 | H2 | iso_L5 | moving | 6-20 | tiny det. | <=0 | −∞ | [−∞, −∞] | correct |
| 25 | H3-H5 | 3 | hovering | 6-20 | border band | + (+0.040) | -0.099 | [-0.210, +0.220] | inconclusive |
| 26 | H3-H5 | 5 | hovering | 6-20 | border band | <=0 (-0.031) | -0.221 | [-0.322, +0.080] | inconclusive |
| 27 | H3-H5 | 3 | hovering | >20 | border band | + (+0.040) | -0.134 | [-0.193, -0.098] | wrong |
| 28 | H3-H5 | 5 | hovering | >20 | border band | <=0 (-0.030) | -0.209 | [-0.296, -0.158] | correct |
| 29 | H3-H5 | 3 | moving | 6-20 | border band | <=0 (-0.323) | -0.210 | [-0.277, -0.128] | correct |
| 30 | H3-H5 | 5 | moving | 6-20 | border band | <=0 (-0.376) | -0.342 | [-0.421, -0.247] | correct |
| 31 | H3-H5 | 3 | hovering | 6-20 | ORB-lite diff. | <=0 (-0.241) | -0.389 | [-0.519, -0.097] | correct |
| 32 | H3-H5 | 5 | hovering | 6-20 | ORB-lite diff. | <=0 (-0.309) | -0.498 | [-0.635, -0.243] | correct |
| 33 | H3-H5 | 3 | hovering | >20 | ORB-lite diff. | <=0 (-0.245) | -0.393 | [-0.548, -0.303] | correct |
| 34 | H3-H5 | 5 | hovering | >20 | ORB-lite diff. | <=0 (-0.313) | -0.462 | [-0.639, -0.363] | correct |
| 35 | H3-H5 | 3 | moving | 6-20 | ORB-lite diff. | <=0 (-0.437) | -0.513 | [-0.724, -0.286] | correct |
| 36 | H3-H5 | 5 | moving | 6-20 | ORB-lite diff. | <=0 (-0.312) | -0.506 | [-0.706, -0.302] | correct |
| 37 | H3-H5 | 3 | hovering | 6-20 | raw diff. | <=0 (-0.041) | -0.193 | [-0.342, +0.005] | correct |
| 38 | H3-H5 | 5 | hovering | 6-20 | raw diff. | <=0 (-0.129) | -0.391 | [-0.528, -0.209] | correct |
| 39 | H3-H5 | 3 | hovering | >20 | raw diff. | <=0 (-0.043) | -0.326 | [-0.457, -0.250] | correct |
| 40 | H3-H5 | 5 | hovering | >20 | raw diff. | <=0 (-0.131) | -0.458 | [-0.637, -0.356] | correct |
| 41 | H3-H5 | 3 | moving | 6-20 | raw diff. | <=0 (-0.268) | -0.437 | [-0.750, -0.086] | correct |
| 42 | H3-H5 | 5 | moving | 6-20 | raw diff. | <=0 (-0.144) | -0.431 | [-0.723, -0.111] | correct |
| 43 | H3-H5 | 3 | hovering | 6-20 | tiny det. | <=0 (-0.431) | -0.313 | [-0.515, -0.147] | correct |
| 44 | H3-H5 | 5 | hovering | 6-20 | tiny det. | <=0 (-0.388) | -0.361 | [-0.538, -0.179] | correct |
| 45 | H3-H5 | 3 | hovering | >20 | tiny det. | <=0 (-0.507) | -0.444 | [-0.636, -0.333] | correct |
| 46 | H3-H5 | 5 | hovering | >20 | tiny det. | <=0 (-0.391) | -0.509 | [-0.718, -0.387] | correct |
| 47 | H3-H5 | 3 | moving | 6-20 | tiny det. | <=0 (-0.375) | -0.575 | [-0.719, -0.311] | correct |
| 48 | H3-H5 | 5 | moving | 6-20 | tiny det. | <=0 (-0.396) | -0.564 | [-0.676, -0.302] | correct |
| 49 | H8 | H8_L3 | hovering | 6-20 | border band | <=0 (+0.002) | +0.024 | [+0.006, +0.032] | wrong |
| 50 | H8 | H8_L5 | hovering | 6-20 | border band | + (+0.011) | +0.043 | [+0.009, +0.062] | correct |
| 51 | H8 | H8_L3 | hovering | >20 | border band | <=0 (+0.002) | +0.033 | [+0.015, +0.069] | wrong |
| 52 | H8 | H8_L5 | hovering | >20 | border band | + (+0.011) | +0.049 | [+0.020, +0.107] | correct |
| 53 | H8 | H8_L3 | moving | 6-20 | border band | + (+0.028) | +0.047 | [+0.006, +0.082] | correct |
| 54 | H8 | H8_L5 | moving | 6-20 | border band | + (+0.028) | +0.078 | [+0.009, +0.125] | correct |
| 55 | H8 | H8_L3 | hovering | 6-20 | ORB-lite diff. | + (+0.025) | +0.073 | [+0.011, +0.125] | correct |
| 56 | H8 | H8_L5 | hovering | 6-20 | ORB-lite diff. | + (+0.025) | +0.078 | [+0.003, +0.143] | correct |
| 57 | H8 | H8_L3 | hovering | >20 | ORB-lite diff. | + (+0.026) | +0.098 | [+0.039, +0.228] | correct |
| 58 | H8 | H8_L5 | hovering | >20 | ORB-lite diff. | + (+0.026) | +0.107 | [+0.032, +0.254] | correct |
| 59 | H8 | H8_L3 | moving | 6-20 | ORB-lite diff. | + (+0.030) | +0.130 | [+0.020, +0.223] | correct |
| 60 | H8 | H8_L5 | moving | 6-20 | ORB-lite diff. | <=0 (-0.004) | +0.114 | [+0.016, +0.199] | wrong |
| 61 | H8 | H8_L3 | hovering | 6-20 | raw diff. | + (+0.021) | +0.046 | [+0.009, +0.069] | correct |
| 62 | H8 | H8_L5 | hovering | 6-20 | raw diff. | + (+0.029) | +0.073 | [+0.011, +0.104] | correct |
| 63 | H8 | H8_L3 | hovering | >20 | raw diff. | + (+0.021) | +0.082 | [+0.037, +0.186] | correct |
| 64 | H8 | H8_L5 | hovering | >20 | raw diff. | + (+0.029) | +0.106 | [+0.036, +0.244] | correct |
| 65 | H8 | H8_L3 | moving | 6-20 | raw diff. | + (+0.008) | +0.107 | [+0.008, +0.214] | correct |
| 66 | H8 | H8_L5 | moving | 6-20 | raw diff. | <=0 (-0.016) | +0.089 | [+0.001, +0.181] | inconclusive |
| 67 | H8 | H8_L3 | hovering | 6-20 | tiny det. | + (+0.037) | +0.051 | [-0.014, +0.100] | inconclusive |
| 68 | H8 | H8_L5 | hovering | 6-20 | tiny det. | + (+0.016) | +0.053 | [-0.021, +0.096] | inconclusive |
| 69 | H8 | H8_L3 | hovering | >20 | tiny det. | + (+0.034) | +0.106 | [+0.047, +0.241] | correct |
| 70 | H8 | H8_L5 | hovering | >20 | tiny det. | <=0 (+0.000) | +0.114 | [+0.044, +0.258] | wrong |
| 71 | H8 | H8_L3 | moving | 6-20 | tiny det. | + (+0.033) | +0.129 | [+0.025, +0.210] | correct |
| 72 | H8 | H8_L5 | moving | 6-20 | tiny det. | + (+0.022) | +0.104 | [+0.011, +0.180] | correct |

</details>


## Results: VisDrone2019-VID test-dev

17 test-dev sequences, 6 635 frames, 541 onset events of vehicles (E3) in the density bins 6–20 and > 20 (bin 1–5 has no test-dev
event). Main analysis: proxy ego-motion strata; Δ = miss_periodic − miss_gate at equal cost (> 0: the gate misses fewer onsets);
95 % sequence-bootstrap CI, B = 1000, seed 42; equivalence by TOST, δ = 0.05.

| hypothesis | testable cells | result |
|---|---|---|
| H1 real cue gates vs periodic (primary) | 19 (main detector, L = 10) | **supported**: 0 gate better; periodic better 19 (18 after Holm); Δ from −0.67 to −0.09 |
| H2 oracle gate (positive control) | 9 main-branch C2, 12 C1 | not testable (no testable cell predicted "+"); descriptive; oracle better in all 6 density > 20 cells and 12 / 12 C1 cells |
| H3 cheaper detector, run more often | 27 | not refuted (0 / 27, stage-1 and stage-2 predictions) |
| H4 recall-chain model of periodic miss | 54 predictions | not supported: MAE 0.068 (stage 2), 0.089 (stage 1) vs criterion 0.05 |
| H5 attainability of ε on TEST | 12 fast + 4 main | partly: fast 9 / 12, main 2 / 4 |
| A1 ORB ego / A2 pooled / 4-wheel / A3 scene overlap | — | H1 stable in every stratification; A3 flags 2 / 17 sequences, no verdict changes |

Full tables: `RESULTS_28_V2.md`, `results/p8c/stage3/{cells_test,b2_test,h5_test}.csv` (main, A1, A2, 4-wheel) and
`results/p8c/stage3_a3/` (same plus the A3 exclusion rows); stage-1/2 predictions: `results/p8b/predictions_v2_stage{1,2}.csv`;
stage-2 TRAIN selections: `results/p8c/stage2/`.

## Post hoc and descriptive analyses

- **Cue-cost sensitivity (post hoc, not pre-registered; plan `results/p11/SENSITIVITY_PLAN.md` hashed before test-dev was read again).**
  The cue cost of every VisDrone gate is scaled to κc (κ from 0 to 1, and the dump time base) and every gate is re-selected on
  TRAIN with the frozen rule. κ = 1 reproduces all 84 frozen YOLO26-s cells; no cell favours a cue gate at any κ, not even for a
  free cue. Low-budget cells exist only at the 3- and 5-frame deadlines; periodic detection is better in all 22 of them.
- **Board energy (descriptive, measured after the confirmatory tests; plan `results/p12/ENERGY_PLAN.md` and amendment 1,
  hashed before the runs).** Jetson Orin Nano Super developer kit, power mode 15W, TensorRT FP16, INA3221 VDD_IN at
  20 Hz; 14 configurations × 3 runs of 10 minutes of video; gate decisions of one VisDrone cell replayed from the laptop scores.
  At the matched estimated compute cost each gate drew 5.8 % to 9.8 % less board energy than the periodic schedule (all four
  95 % intervals below zero) yet missed more onsets (miss rates from the laptop replay); a cue call costs 0.047–0.116 of a
  detector run in board energy but 0.195–0.381 in board time; matched in board energy, 2 of the 4 comparisons become
  unresolved. Raw board files
  (`results/p12/raw/`) are byte copies with the board's sha256 lists.

## Repository structure

```
PREREG_28.md, PREREG_28_DRAFT.md, PREREG_28_FREEZE.md     UAVDT pre-registration, criteria wording, freeze manifest
PREREG_28_v2*.md         VisDrone2019-VID pre-registration: stage-1 document, freeze manifest, amendment 1, stage-2 freeze
THEORY_28.md             theory (frozen with the UAVDT pre-registration)
THEORY_28_V2.md          post hoc theory extensions (onset-age recall, dependence, finite refresh)
RESULTS_28.md            confirmatory results (UAVDT)
RESULTS_28_EXPLORATORY.md  post hoc analyses (UAVDT)
RESULTS_28_V2.md         confirmatory results (VisDrone test-dev), deviations, A3
HASHES.md                sha256 of every frozen original and status of every distributed copy
DATA_SOURCES.md          data sources (URLs, sha256 of the original zips)
requirements-lock.txt    full environment; requirements-numbers.txt = minimal environment of the number generators
code/paths.py            all data paths (dataset root from $THS_DATASETS)
code/p0_*.py, code/p0b_hover_threshold.py, code/theory_checks.py
                         UAVDT parsing, onset events, ego-motion, hover threshold; numerical checks of every theorem
code/p2/, code/p3/, code/p4/   UAVDT: detector dumps, cues, channel, pre-registration build, frozen scorer, TEST replay, macros
code/p7/, code/p8/       post hoc analyses on UAVDT and their macros (paper/v2/numbers_v2.tex)
code/p8b/, code/p8c/     VisDrone: annotation parsing, stage-1/2 predictions, dumps/cues driver, cue-cost bench, scoring engine
code/p9/                 macros and tables of the VisDrone results (paper/v3/numbers_v3.tex)
code/p11/, code/p12/     cue-cost sensitivity (paper/v4/numbers_p11.tex); board energy (paper/v4/numbers_energy.tex)
tests/                   pytest tests (fixtures are synthesised by the tests)
results/p1, p2, p3       UAVDT derived results (JSON/CSV)
results/p7, p8, p11      post hoc results
results/p8b, p8c         VisDrone derived results (per-frame counts, per-event tables, ego-motion statistics, predictions, selections, scores)
results/p12              board energy: raw board files with sha256 lists, summary, table
paper/numbers.tex        UAVDT macros (generated by code/p4/p4_numbers.py; input of code/p8/p8_numbers.py)
paper/v2, v3, v4         output folders of the macro and table generators
```

No dataset frame, annotation file, box-level annotation copy, detector dump, hit cache or weight file is included.

## Reproduction

### Paper numbers from the released results (no dataset needed)

Python 3.11.9 and the minimal pinned environment:

```bash
python -m venv .venv-numbers
.venv-numbers/Scripts/python -m pip install -r requirements-numbers.txt      # Linux/macOS: .venv-numbers/bin/python
.venv-numbers/Scripts/python code/p8/p8_numbers.py   # -> paper/v2/numbers_v2.tex (239 macros), paper/v2/tables/, paper/v2/figures/
.venv-numbers/Scripts/python code/p9/p9_numbers.py   # -> paper/v3/numbers_v3.tex (726 macros), paper/v3/tables/
.venv-numbers/Scripts/python code/p11/p11_numbers.py          # -> paper/v4/numbers_p11.tex (355 macros), paper/v4/tables/ (3 tables)
.venv-numbers/Scripts/python code/p12/p12_energy_analyze.py   # -> results/p12/energy_summary.json, energy_table.csv, paper/v4/numbers_energy.tex (126 macros)
```

The sensitivity generator reads `results/p11/`; the energy analysis reads the raw board files in `results/p12/raw/` and first checks every
sha256 against the board's `SHA256SUMS_campaign_20261218_134935.txt`. Both plans were hashed before their computation
(`results/p11/SENSITIVITY_PLAN.md`, `results/p12/ENERGY_PLAN.md` and its amendment; hashes in `HASHES.md`).

The first two generators only read and format the released result files (`results/p7`, `results/p8`, `results/p8b`, `results/p8c`,
`results/p3/cells_test.csv`, `results/p2/bench_real/bench_c_real.json`, `paper/numbers.tex`). In a fresh environment built from
`requirements-numbers.txt` they reproduce all 239 + 726 macros and the ten tables they generate (main text and supplement) byte for byte. The UAVDT macros
(`paper/numbers.tex`, 4 963 macros) are regenerated by `code/p4/p4_numbers.py`, which needs UAVDT-derived files (next section).

### Full pipeline

Full environment: Python 3.11.9 (Windows 11, Intel Core i7-1185G7, Iris Xe iGPU); `pip install -r requirements-lock.txt`
(ultralytics 8.4.163, openvino 2026.4.0). Datasets are **not** redistributed: download UAVDT, VisDrone2019-VID and
VisDrone2019-DET from the official sources (`DATA_SOURCES.md`) and set `THS_DATASETS` to their parent folder (layout in
`code/paths.py`).

**UAVDT-derived files not distributed** (UAVDT licence): `results/p0/` and `results/p0_stats.json`, regenerated from UAVDT at
`$THS_DATASETS/UAVDT`. Without them:

| needs the dataset | missing file(s) | regenerated by |
|---|---|---|
| `tests/test_p3.py::test_train_cell_construction_matches_frozen_counts` | `results/p0/hover_threshold.json` | `code/p0b_hover_threshold.py` |
| `tests/test_replay.py::test_roi_m0_equals_unfiltered` | `results/p0/frames_uavdt.parquet` | `code/p0_parse.py` |
| `code/p4/p4_numbers.py` (UAVDT macros and tables) | `results/p0_stats.json`, `results/p0/hover_threshold.json`, `results/p0/audit_prebirth_train.json` | `code/p0_stats.py`, `code/p0b_hover_threshold.py`, `code/p2/p2_audit_prebirth.py --split train` |
| `code/p7/*` (post hoc re-runs) | `results/p0/*`, UAVDT detector dumps and cue traces | UAVDT pipeline below |

**VisDrone-derived files not distributed**: the box-level parse `results/p8b/p0/rows_visdrone.parquet` and the per-track table
`results/p8b/p0/tracks_visdrone.parquet` (their sha256 are in `PREREG_28_v2_FREEZE.md`), detector dumps and cue traces, and the
hit caches `results/p8c/cache/`. They are regenerated by `code/p8b/p8b_p0_visdrone.py` and `code/p8c/p8c_run.py` from the dataset.
The released per-frame and per-event tables of `results/p8b/p0/` are the frozen outputs of the same script.

The frozen UAVDT scorer (`code/p2/p2_prereg_score.py` on `results/p2/prereg_cells.json` and `results/p3/obs_test.json`) runs without
the dataset, as do 64 of the 66 tests (59 UAVDT tests and 7 in `tests/test_p8.py`; `python -m pytest tests` in the environment of
`requirements-lock.txt`); the two others are listed in the table above.

## Weights

Detector weights are not included (trained on Kaggle on VisDrone2019-DET; the training notebooks are available on request).

| detector | sha256 of `weights/best.pt` |
|---|---|
| YOLO26-s, VisDrone2019-DET, imgsz 1024 (main detector; OpenVINO IR @1024) | `825dffcc41f8bfcd871d97b1e48b8fc3ba8fad2002cd3c0e743ae07e5a57bf84` |
| YOLO26-n, VisDrone2019-DET, imgsz 1024 (low-recall level, IR @640; tiny cue, IR @320) | `4dc79ab7b900ee4ba382719e3c101ce8a56b6f045c3bbc9ae0af15d3b29472e3` |


### From detector dumps to the score

#### VisDrone2019-VID

```bash
python code/p8b/p8b_p0_visdrone.py parse      # annotations -> per-frame counts, onset events (results/p8b/p0/)   } frozen at
python code/p8b/p8b_p0_visdrone.py orb        # ORB ego-motion samples (TRAIN/VAL)                                } prereg-28-v2
python code/p8b/p8b_p0_visdrone.py ego        # annotation-only ego proxy
python code/p8b/p8b_p0_visdrone.py counts     # strata x split counts
python code/p8b/p8b_prereg_v2.py deadlines && python code/p8b/p8b_prereg_v2.py predict --stage 1
# TRAIN/VAL dumps and cue traces with the frozen UAVDT code (one detector worker at a time):
python code/p8c/p8c_run.py dump --detector yolo26s --imgsz 1024 --split train --device GPU --dataset visdrone
python code/p8c/p8c_run.py dump --detector yolo26n --imgsz 640  --split train --device GPU --dataset visdrone
python code/p8c/p8c_run.py cues --dataset visdrone --split train --cues border_band,orb_lite_diff,raw_diff,tiny_det
python code/p8c/p8c_bench_c.py                # cue costs (200 TRAIN frame pairs, seed 42)
python code/p8c/p8c_engine.py stage2          # TRAIN selections -> results/p8c/stage2/, results/p8b/stage2/
python code/p8b/p8b_prereg_v2.py predict --stage 2      # frozen at prereg-28-v2-stage2
# test-dev (refused unless the local tag prereg-28-v2-stage2 exists):
python code/p8c/p8c_run.py dump ... --split test-dev   and   python code/p8c/p8c_run.py cues ... --split test-dev
python code/p8c/p8c_engine.py orb_test        # image ego label on test-dev
python code/p8c/p8c_engine.py score           # -> results/p8c/stage3/
python code/p8c/p8c_scene_overlap.py --det-train $THS_DATASETS/VisDrone2019-DET/VisDrone2019-DET-train/images --out results/p8c/stage3_a3/scene_overlap.json
python code/p8c/p8c_engine.py score results/p8c/stage3_a3   # A3 tables
python code/p9/p9_numbers.py
```

The scoring scripts refuse to run without the git tag `prereg-28-v2-stage2` (set in the development repository at the stage-2
freeze); in a clone of this repository create that tag yourself to re-run them. `code/p3/p3_replay_test.py` and
`code/p3/p3_score_report.py` accept the distributed `results/p2/prereg_cells.json` (English notes, every key and value identical
to the frozen original) and print which copy they found.

#### UAVDT

One detector worker at a time (heavy jobs stop below 6 GB free RAM):

```bash
python code/p0_parse.py && python code/p0_events.py && python code/p0_egomotion.py      # events, ego-motion (TRAIN)
python code/p2/p2_frames.py                                                              # frame index
python code/p2/p2_dump.py --detector yolo26s --imgsz 1024 --split all --device GPU --max-workers 1 --min-free-ram-gb 6
python code/p2/p2_dump.py --detector yolo26n --imgsz 640  --split all --device GPU --max-workers 1 --min-free-ram-gb 6
python code/p2/p2_cue_trace.py --dataset uavdt --split all
python code/p2/p2_detector_recall.py                                                     # per-look recall (TRAIN)
python code/p2/p2_estimate_channel.py --dataset uavdt                                    # TRAIN channel
python code/p2/p2_prereg_build.py                                                        # -> results/p2/prereg_cells.json
python code/p3/p3_prepare_test.py                                                        # TEST events, ego-motion with frozen threshold
python code/p3/p3_replay_test.py --split test                                            # -> results/p3/obs_test.json
python code/p2/p2_prereg_score.py --cells results/p2/prereg_cells.json --obs results/p3/obs_test.json
python code/p3/p3_score_report.py                                                        # -> RESULTS_28.md
python code/p3/exploratory/p3b_explore.py                                                # post hoc analyses
python code/p4/p4_numbers.py && python code/p4/p4_figures.py                             # numbers.tex, tables, figures
```

Rebuilding `prereg_cells.json` reproduces the frozen file only with the same dumps and cue traces; to check the scoring alone, run
the last five commands on the released `results/p3/obs_test.json`. Run the tests with `python -m pytest tests`.


## Licence

Code (`code/`, `tests/`): MIT ([`LICENSE-MIT`](LICENSE-MIT)). Documents, results and figures: CC BY 4.0 ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)).
UAVDT and VisDrone remain under their own licences.

## Citation

See [`CITATION.cff`](CITATION.cff). Release cited by the manuscript: `v1.0.1` (https://github.com/lamquocdat01/cue-gated-vs-periodic-detection/tree/v1.0.1).
