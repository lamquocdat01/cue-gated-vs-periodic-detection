# PREREG_28_v2 — Amendment 1 (v2.1): three pre-specified secondary analyses and operational definitions

> Clean copy of the frozen original (sha256 942cc783f3d4ef959b9c7bc2f65e44ab8886bb15b5c5d7bb0c08b6ad722f9cd9, frozen 2026-12-13). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Status: written on 13-12-2026 after GO, **before any test-dev pixel has been decoded and before any VisDrone detector or cue output
has been inspected** (the TRAIN dump had started in the background; no number from it was read for this file). Tag `prereg-28-v2.1`
(local). This amendment only ADDS. It does not change the scoring rules, the hypotheses H1–H5, the primary cell family, the deadline
rules D1/D2, the targets or the two-stage freeze of `PREREG_28_v2.md` (tag `prereg-28-v2`). Where sec. A4 makes a v2 rule
operational, the v2 text decides in case of conflict.

## A1. Secondary analysis: ego stratum from images (ORB label)
- After test-dev is opened (stage 3), the image-based ego label is computed on test-dev with the frozen v1 code
  (`code/p0_egomotion.py`, `process_seq`, ORB 2000 key points, GT boxes masked, RANSAC 3 px) exactly as done for TRAIN and VAL in
  VisDrone stage 1 (`code/p8b/p8b_p0_visdrone.py orb`): per-sequence median centre shift, rescaled to a 1024-px-wide frame (x 1024 / W);
  hovering iff shift < **0.6098054987937361 px/frame** (frozen v1 threshold, `results/p0/hover_threshold.json`).
- The whole analysis (TRAIN selection of thresholds and configurations, floors, targets, TEST scoring, cell types, Holm) is re-run
  with this label on every split (TRAIN and test-dev both labelled by ORB) and reported in full beside the main tables (annotation
  proxy). Its own Holm family; it does not enter the primary family.
- Reason: the proxy agrees with the ORB label in 71 % of VAL sequences only (kappa 0.46).
- **Interpretation rule (fixed now).** H1 verdict of a stratum (ego x M_bin) = "refuted in the stratum" if at least one primary
  H1 cell of the stratum is gate-better after Holm (within that stratification's family), otherwise "supported in the stratum".
  If the proxy and the ORB stratification give different H1 verdicts for a stratum, the stratum is reported as **"unstable
  across stratification"** and does not count toward the H1 conclusion. A stratum testable under one labelling and insufficient
  under the other is reported as "stability not assessable" and keeps its proxy verdict with that flag.

## A2. Secondary analysis: ego pooled (density only)
- Strata = M_bin only (6–20, > 20; 1–5 reported as counts). Timeline = all sequences of the split (no ego split). Same cell-type rule
  (testable iff >= 30 TEST events and >= 3 TEST sequences, comparison defined), same statistics, selection on TRAIN under the same
  pooled stratification. Own Holm family. This analysis does not depend on the ego proxy.

## A3. Scene overlap between VisDrone-DET train (detector training data) and VID test-dev
- Code: `code/p2/p2_scene_overlap.py` unchanged (output redirected to `results/p8c/scene_overlap.json`; v1 results are not touched).
  Per test-dev sequence, the first, middle and last frame are hashed (64-bit DCT pHash) and compared with every DET-train image.
- **Flag rule:** a test-dev sequence is flagged if at least one of its three probe frames is within Hamming distance
  **<= 6** of a DET-train image (`MAX_HAMMING = 6`, the v1 script value) or its name prefix matches a DET-train name prefix
  (`name_match`, as reported by the script).
- Flagged sequences stay in the main analysis. The full set of tables (main, A1, A2) is reported once more after removing them
  (TRAIN selections unchanged; cell types re-applied on the reduced TEST set).
- Data: DET-train images from the official VisDrone link (README github.com/VisDrone/VisDrone-Dataset, Google Drive). On 13-12-2026
  the automatic download returned "Quota exceeded"; no mirror is used. The detector was trained (Kaggle) on the Ultralytics copy
  (`dataset_manifest.json`, 6 471 train images, zip sha256 `86a77eba…6f84`); the official zip is checked against that image count and
  file names. If the official file is not available when `RESULTS_28_V2.md` is written, A3 is reported as **"not run (data
  unavailable)"** and added later with the same code and threshold; this is not a deviation.

## A4. Operational definitions (no rule change; fixed before any VisDrone detector output is seen)
1. **Detection, events, strata.** As v1: a detection is a dump box with score >= 0.25 matched one-to-one (IoU >= 0.5, greedy,
   class-agnostic) to a VEHICLE GT box (`p2_match.match_seq`); events = E3 birth-window events of `results/p8b/p0`; ego stratum is a
   sequence attribute and defines the timeline (costs are measured on the timeline of the ego stratum); M_bin is an event attribute.
2. **Gate grid.** Cue thresholds = quantiles (1 − fire rate) of the cue score pooled over all TRAIN frames (both ego strata), fire
   rates of PREREG v2 sec. 4; refresh R with uniform phase (`p2_engine.refresh`). Cost of a gate = activation + c, c in units of the
   branch's detector (main: t_cue / s_main; fast: t_cue / s_fast), t_cue from the VisDrone TRAIN benchmark.
3. **C2 (matched cost).** Per stratum, deadline and branch: configuration = argmin TRAIN miss subject to TRAIN cost <= a (ties: lower
   cost, then lower fire rate). No configuration with cost <= a → comparison undefined (cell not testable, reported). On TEST the
   periodic stride is matched to the gate's realised TEST cost (`matched_periodic_S`); Δ = mean over events of (miss_P − miss_G).
4. **C1 (iso-miss).** ε = TRAIN floor + 0.05. Periodic: largest stride whose TRAIN miss <= ε (`periodic_iso`). Gate: cheapest TRAIN
   configuration with TRAIN miss <= ε (vacuous if none). On TEST: Δ_C1 = cost_P − cost_G with both TRAIN-selected policies run
   on TEST (Δ_C1 > 0: gate cheaper); TEST misses of both are reported. The same outcome rules apply (δ = 0.05 in cost units).
5. **B1 oracle.** Run frames = onset ages 0 … k−1 of every E3 onset of the sequence (all E3 VISIBLE-main onsets, no birth-window
   filter) OR refresh R; c = 0; k in {1, 2, 3, 5}, R in {15, 30, 60, ∞}; selected for C1 and C2 like a cue. H2 is scored on the main
   branch C2 cells that carry a stage-2 sign prediction; other B1 cells are reported.
6. **B2.** Periodic main at activation a vs periodic fast at activation a / c_fast (capped at 1), both strides fixed in advance; Δ_cheap
   = miss_P,main − miss_P,fast per event. A B2 cell is primary iff L is primary for the fast detector; where L is an appendix deadline
   for the main detector, its frame-index miss is labelled an optimistic reference (real-time infeasible).
7. **Bootstrap, CIs, Holm.** Paired bootstrap over sequences of the stratum timeline (B = 1000, seed 42, `p7_lib.seq_mean_boot`);
   percentile 95 % CI (superiority) and 90 % CI (TOST). With B = 1000 a percentile p-value cannot go below 1/1001, so for Holm
   only, one-sided p-values use the bootstrap standard error: p_gate = Φ(−Δ̂/SE*), p_periodic = Φ(Δ̂/SE*), each direction Holm at
   α = 0.025 over the testable primary H1 cells (both branches, C1 and C2, all cues). A cell is "gate better after Holm" iff its raw
   verdict is gate-better and it survives Holm.
8. **σ_eff on TRAIN (stage 2).** For each C2 cell of the three TEST-testable strata on TRAIN: σ_eff = √n × bootstrap SD of the
   in-sample TRAIN Δ; the median over cells and the prior are compared and the larger gives n_min.
9. **H4.** Observed periodic miss at the fixed strides of B2 (main at a, fast at a / c_fast) per stratum × deadline × budget vs the
   stage-1 and stage-2 predictions (`miss_P_main`, `miss_P_fast`).
10. **Secondary KPI (on-time miss, queue model `code/p7/p7_v5.py`).** Reported for the periodic arms of B2 at every deadline, with
   the stage-2 TRAIN timings; labelled a model.
11. **Sensitivity, 4-wheel vehicles.** C2 and B2 only, reported, not scored.
12. **Implementation notes.** The frozen v1 dump and cue code run through `code/p8c/p8c_run.py`, which only points the sequence list
   to the VisDrone stage-1 parse (`results/p8b/p0`) and refuses test-dev until the tag `prereg-28-v2-stage2` exists. Outputs:
   `$THS_DATASETS/_derived/28/{dumps,cues}` with THS_DATASETS = D:\Datasets. VAL is dumped (PREREG v2 sec. 8) but not used for any
   selection.
