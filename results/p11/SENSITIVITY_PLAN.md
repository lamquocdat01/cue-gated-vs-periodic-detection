# Cue-cost sensitivity analyses (post hoc): plan (hashed and committed before any test-dev computation)

> Clean copy of the frozen original (sha256 5b89d11fd7333199e185ed2ae534613bb9fd8b00d86fa022209e326dd15c2bf2, frozen 2026-12-18). The original is not distributed; it matches this hash, and the timestamped original commit is available to the editor and reviewers on request. Internal planning labels were replaced by plain descriptions; no hypothesis, threshold, scoring rule or exclusion rule was added, removed or softened.

Date: 2026-12-18 (run during the board energy measurement). Label everywhere: **post hoc sensitivity, not pre-registered.** No confirmatory number changes:
`results/p8c/stage3*`, the main part of RESULTS_28_V2.md and every hashed PREREG file stay as they are. New files only in
`results/p11/`, `code/p11/`. Code: `code/p11/p11_sensitivity.py` (`train` = TRAIN only, already run; `score` = test-dev, refuses to
run unless this file's sha256 matches the plan's `.sha256` file and both are committed; `decode` = laptop JPEG decode timing).
Gate configurations are selected on TRAIN for every grid point with the frozen C2 rule of PREREG v2 (minimum TRAIN miss among
configurations of the cue with a_G + κc ≤ a; ties broken by cost, then fire rate); the threshold grid is the frozen
`configs_train.json`. Test-dev only reports. Sequence bootstrap B = 1000, seed 42 (frozen `p7_lib.boot_W`). Main detector
YOLO26-s@1024, proxy ego labelling (the main analysis), strata ego × M_bin; a cell is scored with ≥ 30 events in ≥ 3 sequences
(frozen rule). Verdicts use the frozen `p8c_engine.outcome` (gate_better / periodic_better / equivalent within δ = 0.05 /
inconclusive). No grid point is added or removed after this file is committed; every result is printed.

## Analysis 1 — break-even cue cost (S2)
Grid: κ ∈ {0, 0.1, 0.25, 0.5, 0.64, 0.75, 1}, c → κ·c for each of the four cues (c = frozen bench ratios, main branch
0.095 / 0.103 / 0.194 / 0.156 for raw / border / ORB-lite / tiny), budgets a ∈ {0.10, 0.15, 0.25}, main deadline L = 10.
κ = 0.64 ≈ 70.2/109.7 is the dump time base. **Reproduction gate:** at κ = 1 every L = 10 cell must reproduce the delta of
`results/p8c/stage3/cells_test.csv` (main, C2, YOLO26-s) within |Δ| ≤ 0.002 and with the same cells defined; otherwise STOP.
(TRAIN check already done: at κ = 1 the re-selection equals the frozen stage-2 selection in every cell, 0 mismatches.)
Reported per cue × stratum × budget: Δ(κ) with 95 % CI; **κ_CI** = the largest κ of the grid at which the 95 % CI of Δ is no longer
entirely below 0; **κ_win** = the largest κ at which the CI is entirely above 0 (gate better), if any; both also as cue time per
frame on the test laptop, κ·t_cue (t_cue = 6.70 / 7.07 / 13.55 / 11.15 ms). If even κ = 0 leaves the CI below 0 in a cell, the cell
is reported as **signal-limited** (the cue's separation, not its cost, is the limit). Cells whose TRAIN selection is undefined
(no configuration within the budget) are listed as such.
**Time base.** `decode` measures the JPEG read+decode time (`cv2.imread`) of the 400 frames of the cue-cost bench on the laptop.
Evidence already in the code: `p2_dump.dump_images` passes the file path to `predict()`, so the dump median (109.7 ms) includes the
JPEG read and decode, while the bench (70.2 ms) times `predict()` on frames decoded beforehand (`bench_c_visdrone_train.json`
field `timing`). The measured decode time is compared with the 39.5 ms gap; the remainder, if any, is reported as unexplained.

## Analysis 2 — low-budget cells (S1)
**Arithmetic stated before running.** The KPI window is T = T_e = min(D_e, L + 1) ≤ L + 1, and the low-budget condition of
Theorem 2 / Proposition 3 is T(a_G + c) < 1. A longer deadline makes T larger, so it makes the condition harder, not easier; and
the specified budgets a ∈ {0.02, 0.05} are below every measured c (≥ 0.095), so at κ = 1 no real-cue configuration fits these
budgets (TRAIN: undefined in every cell). With measured c the condition can hold only at short deadlines and budgets just above c.
The plan therefore scores three families, all fixed here:
- **F2 (specified grid):** L ∈ {20, 30, 60} (T = 21, 31, 61), a ∈ {0.02, 0.05}, real cues at every κ of the grid (κ = 1 is the
  specified case; it is undefined), oracle B1, periodic comparator. At L ∈ {20, 30, 60} "miss within the deadline" has less
  operational meaning (0.7–2 s at 30 fps); this family tests the region where the theory leaves room for a gate, not an operating
  recommendation.
- **F3 (low budget with measured c):** L ∈ {3, 5} (T = 4, 6), a ∈ {0.10, 0.15, 0.25}, real cues at every κ, oracle, periodic. At
  κ = 1 these are the appendix cells of the VisDrone test-dev scoring (YOLO26-s cannot return a result within 3 or 5 frames at 30 fps, so the deadline is a
  frame-count deadline, not a real-time one); the κ = 1 scores must equal those appendix deltas within 0.002 (same gate).
- **F1** cells (L = 10) that are low-budget at some κ are reported in the same summary.
**TRAIN list (computed before this plan; `train_lowbudget_list.csv`):** defined cells with T·(a_G + κc) < 1 on TRAIN, in the
three strata with test-dev events (hovering > 20, moving 6–20, moving > 20), by family × κ:

| family | κ=0 | 0.1 | 0.25 | 0.5 | 0.64 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|
| F1 (L = 10) | 6 | 3 | 7 | 1 | 0 | 2 | 0 |
| F2 (L = 20/30/60) | 37 | 16 | 8 | 0 | 0 | 0 | 0 |
| F3 (L = 3/5) | 62 | 60 | 60 | 56 | 48 | 44 | 41 |

At κ = 1 the low-budget real-cue cells are all in F3: hovering > 20 at L = 3 (raw a = 0.10/0.15/0.25, border 0.15/0.25, ORB 0.25,
tiny 0.25) and L = 5 (raw 0.10/0.15, border 0.15); moving 6–20 and moving > 20 at L = 3 (border and raw 0.15/0.25, ORB and tiny
0.25) and L = 5 (border and raw 0.15); T·cost 0.40–1.00 (full list in the CSV).
**Theory reading per cell (from TRAIN, fixed now):** if T(a_G + κc) ≥ 1 → Theorem 2 gives Δ ≤ 0 ("periodic"). Otherwise
Proposition 3 with constant recall: J*_R = T·κc / [(1 − 1/R)(w' − Tρ)], w = 5, J = q_in − q_out of the selected cue on TRAIN
(q_in = fire rate within 5 frames after an onset, q_out elsewhere, ρ = share of onset frames). J ≤ J*_R → "periodic" (the gate
cannot win); J > J*_R → "open" (theory allows a gate win); w' ≤ Tρ → "no prediction". At κ = 1 every low-budget real-cue cell on
TRAIN reads "periodic" (J = −0.006 to 0.099 against J*_R = 0.13 to 0.30).
**Reported:** for the low-budget group (test-dev T·cost < 1) of each family and κ: number of cells gate better / periodic better /
equivalent / inconclusive, events and sequences per cell, cells with insufficient sample, and agreement with the theory reading.

## κ_Orin overlay (from Part B of the board energy measurement)
If the Orin measurement exists: κ_Orin(c) = t_cue/t_det on the board; its position on this sweep is κ*(c) = κ_Orin(c)/c_bench(c).
The report says for each cue whether κ* lies above or below κ_CI of the testable cells. If Part B did not run: "no κ_Orin yet".

## Paper
Main: one paragraph + one small table or figure per analysis, labelled post hoc; Abstract, Sec. I, Limitations and Conclusion adjusted
without stronger wording than the numbers. Per-cell detail in the supplement. Macros (`code/p11/p11_numbers.py` → `numbers_p11.tex`), CHECK (items 1–8), SHA256SUMS.

## Hashes of inputs (sha256)
```
95cba2ecb45dd9ac1e20212de5d9ac5300338f03528a02f055c4580d5272243b  code/p11/p11_sensitivity.py
2e9721513c03c0014d64ab5ea9d511b062c8a9f383a387174019a35d76342a7a  results/p11/train_selections.csv
060ee51ba641640ecf8b113b0d68cf91e91a06a5c898f63372ad3797dcd84d72  results/p11/train_selections.json
a9461aeb2ea8be01a60a686e5e3ba38ea1c13faab459bc1643d009f376386016  results/p11/train_lowbudget_list.csv
205f5dae69fa725d114bc7da8f57f9aff0aa367a2e9545955c301e88f2b9153a  code/p8c/p8c_engine.py
b39c133bb08d13b185c0cde11b550efecba49072989e01826454962e44adb158  results/p8c/stage2/configs_train.json
5e60ec29909fdc5e427a1c1bb93add5bd1184312abc68ba84b64a2995566959d  results/p8c/stage2/selections_train.json
75cea5416bf4736c67c9b8c6568692fc243754aebf39fc1b2fcf7498d2b5d0b2  results/p8c/stage2/stage2_summary.json
37cbbc7cc1ef148b30648176db15b96797952455f748198451eda014414a989b  results/p8c/stage3/cells_test.csv
4ea102e2fb7386dbd44d6e4ca977b64ea67ec29ef4e75fe9be3635ab70e1c6dd  code/theory_checks.py
```
