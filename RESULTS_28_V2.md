# RESULTS 28 v2 — VisDrone2019-VID test-dev (pre-registered, PREREG v2 + amendment v2.1)

Date: 2026-12-13. Rules: `PREREG_28_v2.md` (tag `prereg-28-v2`), `PREREG_28_v2_AMENDMENT_1.md` (tag `prereg-28-v2.1`), stage-2
freeze `PREREG_28_v2_STAGE2_FREEZE.md` (tag `prereg-28-v2-stage2`, created before any test-dev frame was decoded).
Scoring code: `code/p8c/p8c_engine.py score`. Outputs: `results/p8c/stage3/{cells_test.csv, b2_test.csv, h5_test.csv,
ego_orb_testdev.csv/json, score_meta.json}`. Bootstrap over sequences, B = 1000, seed 42; 95 % percentile CI (superiority),
90 % CI (TOST, δ = 0.05). Δ is signed so that **positive = the gate (or, for B2, the cheaper detector) misses fewer onsets**.
Every number below was computed once with the frozen rules; nothing was re-run with other parameters. One code fix after test-dev
was opened is listed in sec. 9 (it added a secondary KPI and left every primary number unchanged).

## 1. Test-dev sample and cell types
Test-dev: 17 sequences, 6 635 frames, 541 E3 VEHICLE onset events in M_bin 6–20 or > 20; **M_bin 1–5 has 0 test-dev events**.

| stratum (proxy ego) | TEST events | TEST sequences | cell status |
|---|---|---|---|
| hovering 1–5 / moving 1–5 | 0 | 0 | insufficient sample |
| hovering 6–20 | 11 | 1 | insufficient sample (< 30 events, < 3 sequences) |
| hovering > 20 | 78 | 5 | testable |
| moving 6–20 | 90 | 8 | testable |
| moving > 20 | 362 | 8 | testable |

Cell types, main analysis (proxy ego), all hypotheses: testable 67 (H1 19, H2 36, B1-C1 12), appendix deadline 62,
insufficient sample 134, vacuous 142 (C1: no policy reaches ε on TRAIN), undefined 315 (C2: no configuration with TRAIN cost ≤ a).
Primary deadlines after D2: main detector L = 10 only; fast detector L = 3, 5, 10.

Why most real-cue cells are not testable (structural, from the stage-2 freeze):
- **Fast branch, all real cues, C2:** undefined. Cue cost in fast-detector units is 0.31–0.63, above every budget.
- **Both branches, real cues, C1:** vacuous. No real-cue configuration reaches ε = floor + 0.05 on TRAIN.
- **Main branch, C2:** 19 testable cells, all at L = 10.

## 2. H1 — real cue gates vs periodic (primary)
Prediction: "gate not better than periodic by more than δ" in every testable cell.

| analysis | testable H1 cells | gate better (raw / after Holm) | periodic better (raw / after Holm) | equivalent | inconclusive | Holm family size |
|---|---|---|---|---|---|---|
| **main (proxy ego)** | 19 | 0 / 0 | 19 / 18 | 0 | 0 | 19 |
| A1 ORB ego | 24 | 0 / 0 | 23 / 18 | 0 | 1 | 24 |
| A2 pooled ego | 12 | 0 / 0 | 12 / 10 | 0 | 0 | 12 |
| 4-wheel sensitivity (not scored) | 19 | 0 / 0 | 19 / 17 | 0 | 0 | 19 |

**H1 supported** (no cell gate-better). All 19 primary cells are main detector, L = 10, C2. Δ (95 % CI) and the smallest equivalence margin
the cell could confirm (δ_min = max(|lo90|, |hi90|) of the 90 % CI, column `delta_min_confirmable`):

| ego | M_bin | budget | cue | n ev / seq | miss gate | miss periodic | Δ | 95 % CI | δ_min | Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| hovering | > 20 | 0.15 | border_band | 78 / 5 | 0.756 | 0.300 | −0.456 | [−0.578, −0.269] | 0.567 | P |
| hovering | > 20 | 0.25 | border_band | 78 / 5 | 0.521 | 0.254 | −0.267 | [−0.367, −0.154] | 0.352 | P |
| hovering | > 20 | 0.25 | orb_lite_diff | 78 / 5 | 0.729 | 0.247 | −0.482 | [−0.635, −0.305] | 0.612 | P |
| hovering | > 20 | 0.10 | raw_diff | 78 / 5 | 1.000 | 0.332 | −0.668 | [−0.821, −0.389] | 0.812 | P |
| hovering | > 20 | 0.15 | raw_diff | 78 / 5 | 0.756 | 0.295 | −0.461 | [−0.584, −0.275] | 0.572 | P |
| hovering | > 20 | 0.25 | raw_diff | 78 / 5 | 0.521 | 0.256 | −0.265 | [−0.359, −0.154] | 0.345 | P |
| hovering | > 20 | 0.25 | tiny_det | 78 / 5 | 0.514 | 0.248 | −0.266 | [−0.372, −0.157] | 0.352 | P |
| moving | 6–20 | 0.15 | border_band | 90 / 8 | 0.825 | 0.159 | −0.666 | [−0.732, −0.567] | 0.721 | P |
| moving | 6–20 | 0.25 | border_band | 90 / 8 | 0.307 | 0.124 | −0.184 | [−0.234, −0.119] | 0.227 | P |
| moving | 6–20 | 0.25 | orb_lite_diff | 90 / 8 | 0.706 | 0.123 | −0.583 | [−0.631, −0.530] | 0.621 | P |
| moving | 6–20 | 0.15 | raw_diff | 90 / 8 | 0.691 | 0.145 | −0.546 | [−0.589, −0.479] | 0.583 | P |
| moving | 6–20 | 0.25 | raw_diff | 90 / 8 | 0.305 | 0.114 | −0.191 | [−0.236, −0.130] | 0.229 | P |
| moving | 6–20 | 0.25 | tiny_det | 90 / 8 | 0.358 | 0.115 | −0.243 | [−0.312, −0.196] | 0.306 | P |
| moving | > 20 | 0.15 | border_band | 362 / 8 | 0.765 | 0.266 | −0.498 | [−0.606, −0.381] | 0.588 | P |
| moving | > 20 | 0.25 | border_band | 362 / 8 | 0.338 | 0.207 | −0.131 | [−0.218, −0.028] | 0.207 | P |
| moving | > 20 | 0.25 | orb_lite_diff | 362 / 8 | 0.668 | 0.203 | −0.465 | [−0.505, −0.436] | 0.497 | P |
| moving | > 20 | 0.15 | raw_diff | 362 / 8 | 0.683 | 0.253 | −0.430 | [−0.490, −0.353] | 0.481 | P |
| moving | > 20 | 0.25 | raw_diff | 362 / 8 | 0.276 | 0.187 | −0.089 | [−0.193, −0.000] | 0.177 | – |
| moving | > 20 | 0.25 | tiny_det | 362 / 8 | 0.442 | 0.187 | −0.255 | [−0.325, −0.145] | 0.321 | P |

P = periodic better after Holm (α = 0.025 per direction). Cells missing from the table (e.g. budget 0.10 for most cues) are
"undefined": the cue cost plus the cheapest refresh already exceeds the budget on TRAIN.

## 3. H2 — oracle gate B1 (positive control, main-branch C2) and B1 under C1
Stage-2 predicted sign of the oracle at the testable main-branch cells (L = 10): hovering > 20: ~0, ~0, −; moving 6–20: −, ~0, −;
moving > 20: −, ~0, − (budgets 0.10, 0.15, 0.25). **No testable cell was predicted "+"**, so the refutation rule of H2 ("a cell
predicted + is periodic-better or equivalent") has no cell to act on: **H2 is not refuted, but not tested either.** The "+"
predictions are all at strata with no test-dev events (M_bin 1–5) or at appendix deadlines.

Observed (main analysis), oracle vs periodic at equal TEST cost:

| ego | M_bin | budget | Δ | 95 % CI | verdict | stage-2 prediction |
|---|---|---|---|---|---|---|
| hovering | > 20 | 0.10 | +0.112 | [+0.071, +0.181] | gate better | ~0 |
| hovering | > 20 | 0.15 | +0.106 | [+0.082, +0.164] | gate better | ~0 |
| hovering | > 20 | 0.25 | +0.047 | [+0.012, +0.113] | gate better | − |
| moving | 6–20 | 0.10 | −0.018 | [−0.047, +0.002] | equivalent | − |
| moving | 6–20 | 0.15 | −0.018 | [−0.041, −0.004] | periodic better | ~0 |
| moving | 6–20 | 0.25 | −0.002 | [−0.008, +0.002] | equivalent | − |
| moving | > 20 | 0.10 | +0.113 | [+0.048, +0.159] | gate better | − |
| moving | > 20 | 0.15 | +0.076 | [+0.033, +0.106] | gate better | ~0 |
| moving | > 20 | 0.25 | +0.052 | [+0.019, +0.074] | gate better | − |

Fast branch (C2, appendix to H2 by amendment A4.5, reported): oracle better in 23 of 27 testable cells, inconclusive 3
(moving 6–20, L = 10), equivalent 1 (hovering > 20, L = 10, budget 0.25). B1 under C1 (iso-miss, cost saved by the oracle): gate better in **12 / 12** testable cells
(main L = 10 and fast L = 3/5/10), cost saving 0.06–0.37 of a detector run per frame.

**Positive control, reading.** The oracle beats periodic at equal cost in every testable > 20 cell of the main branch and in
12/12 C1 cells, so the setup can detect a gating advantage where one exists. The negative H1 cells are therefore informative. The
exception is moving 6–20, where even the oracle does not beat periodic (equivalent or periodic better). There the H1 cells show
only that real cues lose to periodic; they cannot show that no cue could win.

## 4. H3 — cheaper detector run more often (B2: yolo26n@640 at a / c_fast vs yolo26s@1024 at a)
c_fast = 0.257. 27 testable cells (fast-primary L = 3, 5, 10; 3 strata; 3 budgets), main analysis. Δ = miss_main − miss_fast.

| | predicted + | predicted − | predicted ~0 |
|---|---|---|---|
| stage 2 | 9 | 18 | 0 |
| observed: cheap better (CI > 0) | 9 | 0 | – |
| observed: inconclusive | 0 | 18 | – |

**H3 not refuted in any cell (stage 1: 0 / 27, stage 2: 0 / 27).** The 9 "+" cells are L = 3 and L = 5 at low budget (0.10, and
0.15 at L = 3). Main-detector miss at L = 3/5 is labelled an **optimistic reference**: those deadlines are real-time infeasible for
the main detector (appendix), so its frame-index miss understates its real miss. Under the on-time queue model (sec. 8) the main
detector misses 100 % at L = 3, which widens the gap. A1 ORB: 3 / 36 cells refuted (stage 1 and 2); A2 pooled: no predictions
exist for pooled strata (reported, not scored); 4-wheel: 0 / 27.

## 5. H4 — recall-chain model of periodic miss
Over the 27 testable B2 cells × 2 arms (54 predictions), main analysis:

| parameters | MAE main arm | MAE fast arm | MAE all | 95 % CI coverage all | verdict (MAE ≤ 0.05 and coverage ≥ 50 %) |
|---|---|---|---|---|---|
| stage 1 (UAVDT prior) | 0.095 | 0.083 | 0.089 | 0.69 | **not supported** (MAE) |
| stage 2 (VisDrone TRAIN fit) | 0.054 | 0.082 | 0.068 | 0.89 | **not supported** (MAE) |

A1 ORB: stage 2 MAE 0.077, coverage 0.86. 4-wheel: stage 1 MAE 0.046 (coverage 1.00), stage 2 MAE 0.124 (coverage 0.63),
reported only. The stage-2 fit is closer than the UAVDT prior, and the main arm is close to the 0.05 bound. Mean signed error (prediction −
observed, stage 2): main arm −0.068 (hovering > 20), +0.039 (moving 6–20), −0.053 (moving > 20); fast arm +0.052, +0.170, −0.012.
The largest miss is the fast arm in moving 6–20, where the model over-predicts the miss.

## 6. H5 — attainability of ε on TEST (periodic at the TRAIN iso-miss stride)
Main analysis: fast branch, primary deadlines **9 / 12** attained; main branch, primary L = 10 **2 / 4** attained (appendix L = 3/5:
2 / 8). Not attained: hovering > 20 main (all L; TEST floor 0.179 vs TRAIN 0.100 at L = 10), moving 6–20 main at the appendix L = 3/5,
and moving > 20 (main all L, fast all L; floor shift +0.01 to +0.08). Median TRAIN→TEST floor shift: fast −0.053, main +0.014 (L = 10). The hovering 6–20 rows (1 TEST
sequence) are reported but carry no weight. A1 ORB: fast 4 / 12, main primary 1 / 4. A2 pooled: fast 3 / 6, main primary 1 / 2.
**H5 holds only partly.** In the densest strata the TEST floor of the main detector is above its TRAIN floor, so ε is out of
reach for any schedule at L = 10. The full table is in `results/p8c/stage3/h5_test.csv`.

## 7. Secondary analyses (amendment v2.1)
**A1 ORB ego (frozen v1 code, threshold 0.6098 px/frame at 1024 width).**
- On test-dev the ORB label agrees with the proxy on 14 / 17 sequences (82 %, κ = 0.64): ORB counts 8 hovering and 9 moving, proxy
  7 and 10.
- H1 per stratum (rule A1):

| stratum | proxy H1 verdict | ORB H1 verdict | stability |
|---|---|---|---|
| hovering 6–20 | insufficient (11 ev / 1 seq) | supported (56 / 3; 3 of 6 cells periodic better after Holm) | stability not assessable; keeps the proxy status (insufficient) |
| hovering > 20 | supported | supported | stable |
| moving 6–20 | supported | supported | stable |
| moving > 20 | supported | supported | stable |

No stratum is "unstable across stratification".

**A2 pooled ego (density only).** 6–20: 101 ev / 9 seq; > 20: 440 / 13. H1: 12 / 12 periodic better raw, 10 after Holm, 0 gate
better: supported in both bins, stable with the ego-stratified analyses. Oracle (main, C2): 6–20 equivalent at all budgets;
> 20 gate better at all budgets (+0.059 to +0.120). C1 oracle better in both bins.

**A3 scene overlap (VisDrone-DET train vs VID test-dev).** Not run when this file was first written (official link quota-blocked).
Run on 2026-12-13 (sec. 11) with the training copy of the detector; see sec. 11 for the result.

**Sensitivity, 4-wheel vehicles (C2 and B2 only, not scored).** H1: 19 / 19 periodic better raw (17 after Holm), 0 gate better.
Oracle: gate better at > 20 at low budgets, otherwise equivalent or inconclusive. B2 is as in the main analysis.

## 8. Secondary KPI — on-time miss under the queue model (B2 periodic arms; labelled a model, not a live measurement)
Stage-2 timings: s_main = 109.7 ms, s_fast = 28.2 ms, 30 fps.
- **Main detector:** on-time miss is 1.00 at L = 3, 0.62–0.86 at L = 5, and 0.16–0.53 at L = 10.
- **Fast detector:** on-time miss is at most 0.054 above its frame-index miss (L = 3), at most 0.022 above at L = 10.
- **FIFO and latest:** the two queue disciplines give identical numbers in every cell, because at these strides no request waits.

At L = 10 and budget 0.25 the on-time miss of the two arms is comparable: main 0.16–0.27, fast 0.15–0.28. At L = 3 and 5 the
fast detector is better under the queue model in every cell, because the main detector cannot meet those deadlines.
Columns: `ontime_{main,fast}_{fifo,latest}` in `b2_test.csv`.

## 9. Deviations and fixes
- **Stage-2 cue cost (before freeze).** The first stage-2 run divided t_cue by the dump median instead of the bench detector time.
  It was corrected to the v1 protocol before the freeze and before any test-dev data existed (`PREREG_28_v2_STAGE2_FREEZE.md` sec. 2).
  Not a deviation.
- **On-time KPI (after test-dev was opened).** In `score_family` the queue-model block was guarded by `not tag and lab == "proxy"`, but
  the main analysis runs with tag "main", so the secondary KPI was silently skipped in the first scoring run. The guard was fixed to
  `tag == "main"` and scoring was re-run with identical parameters. `cells_test.csv` and `h5_test.csv` are identical in every value (pandas
  equality check against the first run), and `b2_test.csv` only gained the four `ontime_*` columns. Logged in `LOG_28.md`.
- No other deviation from PREREG v2 / v2.1. No result was re-run with other parameters.

## 10. Deviations from the stage-1 and stage-2 predictions
- **Deadline classes (D2).** Stage 1 had main L = 5 primary. On VisDrone the main detector's timing rose from 99.2 ms (UAVDT prior, mean of
  the v1 TEST dump) to 109.7 ms (median of the VisDrone TRAIN dump), so main L = 5 became appendix at 30 fps (still primary at 25 and 24 fps). Fast L = 3, 5, 10 are primary as predicted.
  c_fast is 0.257 (prior 0.446).
- **Oracle sign (H2).** The prediction model was pessimistic for the oracle at density > 20. It predicted ~0 or − in all 6 testable
  > 20 cells, and the oracle was better in all 6. At budget 0.10 for moving strata the model predicted no affordable oracle (k = 0,
  miss 1.0), but the TRAIN-selected oracle with refresh was affordable. At moving 6–20 the prediction (− / ~0) matched the
  observation (equivalent / periodic better).
- **Real cues (H1).** Predicted "≤ +δ" everywhere. Observed far worse than periodic: Δ from −0.09 to −0.67, because at budgets
  0.10–0.25 the cue cost (0.10–0.19 of a main-detector run, measured on VisDrone TRAIN) leaves the gate little detector budget.
- **B2 (H3).** All 27 stage-2 signs agree with the observations or are not contradicted.
- **Recall chain (H4).** MAE 0.068 (stage 2) and 0.089 (stage 1) against the 0.05 criterion.
- **Sample.** Stage-1 sample sizes predicted from annotation counts held, and test-dev has no 1–5 events. Hovering 6–20 test-dev
  has 11 events in 1 sequence under the proxy, below the 30 / 3 rule.

## 11. A3 scene overlap — run 2026-12-13, rule of amendment v2.1 unchanged
- **Data.** VisDrone2019-DET-train from the URL the pinned ultralytics 8.4.163 builds in `VisDrone.yaml`
  (`https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip`). This is the copy the detector weights
  were trained on: its sha256 `86a77eba…6f84` equals the training manifest (`dataset_manifest.json`). 6 471 images
  (`$THS_DATASETS\VisDrone2019-DET\DATA_SOURCES.md`).
- **Code.** `code/p8c/p8c_scene_overlap.py` → frozen v1 `p2_scene_overlap.run`, 64-bit pHash of first/middle/last frame, Hamming ≤ 6.
  The output went to `results/p8c/stage3_a3/` (new folder; the committed `results/p8c/stage3/` files were not touched). Scoring:
  `p8c_engine.py score results/p8c/stage3_a3`. Its main/A1/A2/4-wheel rows are identical in every value to `results/p8c/stage3/`
  (pandas equality check), and it adds `A3_excl_{proxy,orb,pooled}`.
- **Flagged (rule A3):** 2 / 17 test-dev sequences, both with an exact duplicate (Hamming 0) of their first frame in DET-train.
  - `uav0000201_00000_v` (proxy moving, ORB moving): matches `0000201_00000_d_0000171.jpg`.
  - `uav0000297_00000_v` (proxy moving, ORB moving): matches `0000297_00001_d_0000057.jpg`.
  - `name_match` = 0 / 17. The v1 rule compares the prefix before the first underscore ("uav0000201" vs "0000201"), so it never
    matches across the two naming schemes.
  - Post hoc observation, not a flag: on the numeric sequence id, a third test-dev sequence `uav0000297_02761_v` (min Hamming 16,
    proxy hovering) comes from the same flight as DET-train images `0000297_*`.
- **Tables without the 2 flagged sequences (TRAIN selections unchanged; cell types re-applied):**
  - **Strata:** moving 6–20 drops to 88 events / 7 sequences and moving > 20 to 319 / 6; hovering strata are unchanged under the
    proxy.
  - **H1:**

    | stratification | testable | gate better | periodic better after Holm |
    |---|---|---|---|
    | proxy | 19 | 0 | 18 |
    | ORB | 24 | 0 | 18 |
    | pooled | 12 | 0 | 10 |

    **H1 unchanged.**
  - **Oracle (main branch, C2):** gate better at all 6 > 20 cells (proxy), as before. Moving 6–20 is periodic better at 0.10 and
    0.15 and equivalent at 0.25 (before: equivalent, periodic better, equivalent). B1-C1 gate better 12 / 12 (proxy). **Positive
    control reading unchanged.**
  - **H3:** stage-2 refuted 0 / 27 (proxy), 3 / 36 (ORB), as before. One proxy cell turns from inconclusive to main detector
    better (moving > 20, L = 10, budget 0.25, Δ = −0.093 [−0.149, −0.004]), which matches its "−" prediction.
  - **H4:** stage-2 MAE 0.069 (proxy), 0.081 (ORB), still not supported.
  - **H5:** fast 9 / 12, main primary 2 / 4 (proxy), as before.
- **Reading.** Two test-dev sequences share at least one exact frame with the detector's training images. Removing them changes no
  hypothesis verdict and no Holm count of H1.
