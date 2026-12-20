# PREREG_28_v2 — Confirmatory test on VisDrone2019-VID (frozen before any detector is run on VisDrone)

> Clean copy of the frozen original (sha256 6a9d0f404c435d8256d652eca0f8e36e516c46a357eb7280547d74bc19b155e0, frozen 2026-12-12). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Status: frozen with tag `prereg-28-v2` (local). Hashes: `PREREG_28_v2_FREEZE.md`. PREREG v1 (`PREREG_28*.md`, tag `prereg-28-v1`)
and its UAVDT results are unchanged; every UAVDT analysis after 03-10-2026 is post hoc and serves here only as a planning prior.

## 0. What has been seen before freezing
- VisDrone2019-VID train / val / test-dev zips (official Google Drive links, sha256 in `DATA_SOURCES.md`), unpacked.
- **Annotations of all three splits** were read to count sequences, onset events and densities (premise-check counts, `results/p8b/p0_visdrone.json`).
- **Images:** TRAIN and VAL frames were decoded for the image-based ego-motion reference (ORB, frozen v1 code). For test-dev only the
  JPEG header (width, height) was read; no test-dev pixel has been decoded.
- **No detector and no cue** has been run on any VisDrone frame. Detector weights (`yolo26s_visdrone_1024`, `yolo26n_visdrone_1024`)
  are the v1 weights (sha256 in `PREREG_28_FREEZE.md`); they were trained on VisDrone2019-**DET** train (static images), not on VID.

## 1. Data, splits, events
- TRAIN = VisDrone2019-VID train (56 sequences); VAL = val (7); TEST = test-dev (17), the only confirmation set (sec. 9). TRAIN is the only split used to choose
  thresholds, refresh periods, miss targets, model parameters and timing. VAL is used only for the ego-proxy check (sec. 2).
- Events: frozen v1 premise-check code (`code/p0_parse.py`, `code/p0_events.py`), run unchanged on VisDrone: E3 onset = first VISIBLE run
  (occlusion < 2) of a track born inside the sequence; group VEHICLE = VisDrone classes 3–10 (bicycle, car, van, truck, tricycle,
  awning-tricycle, bus, motor); score-0 boxes, class 0 (ignored) and class 11 (others) dropped. Birth window W = 120 frames and
  M_bin at birth {1–5, 6–20, > 20} as in v1 (`p2_engine.load_events`).
- Sensitivity (reported, not scored): 4-wheel vehicles only (car, van, truck, bus), the UAVDT class set.
- Frame rate: VisDrone-VID ships image sequences without per-clip frame rate. Nominal 30 fps is used for every time conversion;
  the deadline screen is repeated at 25 and 24 fps (sec. 3).

## 2. Ego stratum (hovering / moving) without test-dev pixels
VisDrone frames range from 680 to 3840 px wide, so every shift is rescaled to a 1024-px-wide frame (x 1024 / W). UAVDT frames are
1024 wide, so the unit equals the v1 unit and the frozen v1 threshold applies unchanged.
- Reference label (TRAIN, VAL only): frozen v1 ORB homography shift (`p0_egomotion.process_seq`), rescaled; hovering if below the
  frozen v1 threshold 0.61 px/frame (`results/p0/hover_threshold.json`). VisDrone's own two-mode cut is reported as sensitivity.
- Label used for all splits: **annotation proxy** = mean over consecutive frame pairs of the 25th percentile of the box-centre
  displacement of objects present in both frames (>= 5 objects), rescaled. Its threshold maximises the balanced agreement with the
  ORB label on TRAIN; agreement on VAL (held out) and on UAVDT (post hoc data) is reported. Values: `results/p8b/ego_visdrone.json`.
  The proxy and its threshold are fixed now and are not changed after GO.

## 3. Real-time feasible deadlines (rule D1, closed form)
Periodic detection with stride S frames on one detector with service time s, capture at f fps. A run at onset age j has its result
at j/f + s; with S ≥ s·f there is no queue. Eligible ages n_elig(L) = ⌊L − s·f⌋ + 1 (0 if L < s·f); the largest sustainable
activation is a_max = min(1, 1/(s·f)). Upper bound on the on-time catch probability with perfect recall:
p_ub(L) = min(1, n_elig(L)·a_max).
**Rule D1:** a deadline L enters the primary family for detector d iff p_ub(L) = 1. Otherwise it goes to the appendix and is reported
as "not testable in real time" (no verdict).
- Candidate deadlines L ∈ {3, 5, 10} frames (100, 167, 333 ms at 30 fps).
- Timing used now (prior, UAVDT): main yolo26s@1024 s = 99.2 ms (mean per frame of the v1 TEST dump; s·f = 2.98 frames); fast
  yolo26n@640 s = 44.3 ms (median per frame of the v1 TRAIN dump; s·f = 1.33). Result (`results/p8b/deadlines_prior_uavdt.csv`):

| detector | L = 3 (100 ms) | L = 5 (167 ms) | L = 10 (333 ms) |
|---|---|---|---|
| main yolo26s@1024 | p_ub = 0.336 → **appendix** | primary | primary |
| fast yolo26n@640 | primary | primary | primary |

  The classification is the same at 25 and 24 fps.
- **Rule D2 (stage 2, before TEST):** s is re-measured as the median per-frame time of the VisDrone TRAIN dump of each detector on
  this machine (iGPU, OpenVINO, same dump script). D1 is re-applied with the TRAIN value; if a deadline changes class, the TRAIN value
  decides. Budgets above a_max of a detector are not sustainable and are dropped for that detector.
- **KPI.** Primary: frame-index miss within L (v1 definition) on the primary deadlines only. Secondary (every deadline): on-time miss
  under the queue model of the post hoc analyses (`code/p7/p7_v5.py`, FIFO and 1-slot "latest" buffer), labelled as a model, not a live measurement.

## 4. Policies and baselines
- **Periodic (main and fast branch):** stride 1/a with uniform phase (v1 engine `p2_engine.periodic`).
- **Cue gates:** the four v1 cues (border band, ORB-lite difference, raw difference, tiny detector yolo26n@320). Cue cost c is
  re-measured on 200 VisDrone TRAIN frame pairs with the v1 protocol (`p2_bench_c_real.py`, seed 42) before TEST; a cue with c ≥ 1
  is excluded (v1 cost rule). Grid: θ at TRAIN fire rates {0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30} × refresh
  R ∈ {15, 30, 60, ∞} (the sweep grid of the post hoc analyses). Fast branch: same cues, detector = fast, costs in fast-detector units.
- **Baseline B1, oracle gate (upper bound for any cue).** Cue = ground-truth onset indicator of every E3 onset of the sequence
  (no birth-window filter), c = 0: the detector runs at onset ages 0 … k−1 of each onset, plus refresh R. Grid k ∈ {1, 2, 3, 5}
  × R ∈ {15, 30, 60, ∞}; selected on TRAIN exactly like a cue. B1 is a **positive control**: if it does not beat periodic where it is
  predicted to (sec. 7, H2), the setup cannot detect a gating advantage and negative H1 cells are reported as uninformative.
- **Baseline B2, cheaper detector run more often at the same compute cost.** Periodic yolo26n@640 with activation a / c_fast, where
  c_fast = s_fast / s_main (prior 0.446; stage 2: ratio of the TRAIN dump medians). Compared with periodic main at budget a.
- **Not run (limitation, stated in the paper):** detect-and-track pipelines and published gating methods. Reasons: they need new
  training or integration and their own operating-point tuning, which the dumps used here do not support; their cost model
  (tracker, re-identification) is not comparable with the per-frame detector cost; scope decision of 12-12-2026.

## 5. Targets and comparisons (all selections on TRAIN)
- **Miss floor** floor_{s,L,d} = TRAIN miss of stratum s at deadline L when detector d runs on every frame.
  **Target** ε_{s,L,d} = floor_{s,L,d} + 0.05 (fixed formula).
- **Iso-miss (C1):** for periodic and for each gate (θ × R grid) the cheapest TRAIN operating point with TRAIN miss ≤ ε. TEST reports
  realised cost and miss. A cell where no gate configuration reaches ε on TRAIN is **vacuous** (sec. 6) and is not scored.
- **Matched cost (C2):** budgets a ∈ {0.10, 0.15, 0.25}. Gate configuration = min TRAIN miss subject to TRAIN cost (activation + c)
  ≤ a. On TEST the periodic stride is matched to the gate's realised TEST cost (v1 rule). Δ = miss_P − miss_G (Δ > 0: gate better).
  Same for B1 (Δ_oracle) and B2 (Δ_cheap = miss_P,main − miss_P,fast).
- Strata: ego × M_bin, all six; cell = stratum × detector branch × primary deadline × comparison × cue (or baseline) × budget.

## 6. Statistics and cell types
- Bootstrap over sequences, B = 1000, seed 42, percentile intervals (v1 ratio estimator, `p7_lib.seq_mean_boot`).
- **Cell types:** (i) *testable*: TEST has ≥ 30 events and ≥ 3 sequences in the stratum and the comparison is defined;
  (ii) *vacuous*: iso-miss cell where no policy of the pair reaches ε on TRAIN (not scored); (iii) *insufficient sample*:
  < 30 events or < 3 sequences on TEST (not scored, counts reported).
- **Outcomes per testable cell (two-sided):** gate better if the 95 % CI of Δ lies above 0; periodic better if it lies below 0;
  **equivalent** if the 90 % CI lies inside (−δ, +δ), δ = 0.05 (TOST, α = 0.05 per side); otherwise inconclusive. Holm correction over
  the primary family is applied separately to the two superiority directions; raw and Holm-adjusted counts are both reported.
- **Power / sample size for equivalence.** n_min = max(30, ⌈((z_0.95 + z_0.90)·σ_eff/δ)²⌉), σ_eff = per-event standard deviation of
  the paired difference including clustering (σ_eff = √n × bootstrap SD of Δ). Prior σ_eff from the UAVDT post hoc sweep
  (`results/p8b/p0_visdrone.json`); stage 2 recomputes σ_eff on TRAIN and uses the larger n_min. A testable cell with
  n < n_min can still show superiority, but an "equivalent" verdict there is flagged as under-powered.

## 7. Hypotheses, stated in both directions (every outcome is reported as observed)
- **H1 (cue gate vs periodic; main and fast branches; C1 and C2):** prediction "gate is not better than periodic by more than δ" in
  every testable cell. *Refuted* (gating works on VisDrone) if any primary cell is "gate better" after Holm. *Supported* if no cell
  is gate better; the counts of periodic better / equivalent / inconclusive are reported either way.
- **H2 (oracle gate, positive control):** sign_oracle per cell in `predictions_v2_stage1.csv` (stage 2 replaces it). Refuted if a
  cell predicted "+" is periodic-better or equivalent.
- **H3 (cheaper detector, denser):** sign_cheap per cell from the same file. Refuted per cell if the observed 95 % CI excludes the
  predicted side.
- **H4 (recall-chain model, THEORY_28_V2 sec. 1):** predicted miss_P of periodic per cell. Supported if MAE ≤ 0.05 over testable
  cells and the observed 95 % CI covers the prediction in ≥ 50 % of them; MAE and coverage are reported for stage 1 (UAVDT prior)
  and stage 2 (VisDrone TRAIN fit).
- **H5 (attainability):** where periodic reaches ε on TRAIN, it reaches ε on TEST. Reported per stratum with the TRAIN→TEST floor shift.

## 8. Two-stage freeze
- **Stage 1 (now):** this file, the premise-check counts, the ego proxy, the deadline screen, `predictions_v2_stage1.csv/json` and the code under
  `code/p8b/` are hashed and tagged `prereg-28-v2`.
- **Stage 2 (after GO, before any test-dev frame is read by a detector or a cue):** dump both detectors and trace the cues on TRAIN
  (and VAL), re-measure s and c, fit r(a), κ(g) on TRAIN (`p7_v4.fit`, same estimator), compute floors, ε, selected gate
  configurations, σ_eff and stage-2 predictions; hash them and commit with tag `prereg-28-v2-stage2`. Only then dump test-dev.
- Any later code fix is logged in `LOG_28.md` with its effect and tagged `prereg-28-v2.x`.

## 9. Sample size by stratum (premise check, annotation counts only) and the favourable region
Onset events in the birth window / sequences with such events (VEHICLE, `results/p8b/p0_strata_main_VEHICLE_p0.csv`):

| ego | M_bin | TRAIN ev / seq | VAL | TEST (test-dev) | VAL+TEST | TEST 4-wheel ev | TEST median D | TEST >= 30 ev & >= 3 seq |
|---|---|---|---|---|---|---|---|---|
| hovering | 1-5 | 13 / 3 | 1 / 1 | 0 / 0 | 1 / 1 | 0 | — | no |
| hovering | 6-20 | 59 / 3 | 27 / 1 | 11 / 1 | 38 / 2 | 8 | 180.0 | no |
| hovering | >20 | 459 / 15 | 0 / 0 | 78 / 5 | 78 / 5 | 43 | 146.0 | yes |
| moving | 1-5 | 23 / 4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 | — | no |
| moving | 6-20 | 229 / 16 | 12 / 1 | 90 / 8 | 102 / 9 | 81 | 99.5 | yes |
| moving | >20 | 1181 / 22 | 111 / 5 | 362 / 8 | 473 / 13 | 245 | 76.0 | yes |

- Ego split (annotation proxy, threshold 0.738 px/frame at 1024 px width): TRAIN 19 hovering / 37 moving, VAL 2 / 5, TEST 7 / 10.
  Proxy vs ORB label: TRAIN agreement 0.82 (kappa 0.62), VAL 0.71 (kappa 0.46); on UAVDT (post hoc data) only 0.57 (kappa 0.13).
  The proxy is a coarse stratifier; every ego-stratified result is reported with this caveat.
- **Favourable region (hovering, M 1-5): not testable on VisDrone.** TEST has 0 events, VAL 1, VAL + TEST 1; TRAIN 13 events / 3
  sequences. Merging VAL into TEST does not change this (nor does it give hovering M 6-20 three sequences). VisDrone-VID is dense.
- **Testable strata on TEST:** hovering > 20 (78 / 5), moving 6-20 (90 / 8), moving > 20 (362 / 8). Hovering 6-20 (11 / 1) and both
  M 1-5 strata are "insufficient sample".
- **Confirmation set = test-dev only.** VAL stays out: its pixels were decoded for the ORB reference, and adding it reaches no new
  testable stratum.
- **Equivalence power.** With the prior sigma_eff = 1.11 (UAVDT, clustering included), n_min = 4212 events for TOST at delta = 0.05;
  no TEST stratum comes close. The smallest margin TOST could confirm with 80 % power is 0.17 (moving > 20), 0.34 (moving 6-20) and
  0.37 (hovering > 20). An "equivalent" verdict at delta = 0.05 is therefore not expected anywhere; the rule stays (sec. 6) and each
  cell also reports its smallest confirmable margin. The informative outcomes are the two superiority directions.
- **Oracle positive control is weak where onsets are frequent:** at budget 0.10 the oracle cannot afford one look per onset in the
  moving strata (stage-1 k = 0), so H2 predicts "+" mainly at budget 0.15 and at L = 3-5 (`predictions_v2_stage1.csv`).

## 10. Limitations fixed in advance
Annotation proxy for ego (not image-based) on test-dev; nominal frame rate; possible scene overlap between VisDrone-DET train
(detector training) and VID (checked after GO with `code/p2/p2_scene_overlap.py` on TRAIN-side data, reported); self-held git tag,
no third-party registry; test-dev annotations were read for counts before freezing; cue costs measured on this laptop, not on an
edge device; baselines limited to B1 and B2.
