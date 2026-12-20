# V6 — Screening condition with a finite refresh interval (POST HOC theory)

Label: POST HOC. Derived on 12-12-2026 after the review; it is not a scored prediction. Checks: `code/theory_checks.py --v2` →
`results/p8/theory_checks_v2.json` (4/4 PASS). Numbers: `code/p7/p7_v6.py` → `results/p7/v6_jstar.csv`.

## Setting
Window of T = L + 1 frames after onset; w' = min(w, T) onset-window frames fire with q_in, later frames with q_out (A-sparse);
refresh every R frames with a uniform phase; cue and refresh phase independent of the detector outcome (A-gate).
Detector recall may depend on onset age, r(a), and the outcomes at different ages may be dependent in ANY way.
r̄_T = mean_{a<T} r(a), r̄_in = mean_{a<w'} r(a). Periodic competitor at equal total cost a = a_G + c.

## Proposition A (periodic, low budget)
If T·a ≤ 1, the periodic schedule (stride 1/a, uniform phase) puts at most one look in the window, at a uniform age, so
miss_P = 1 − T a r̄_T exactly, for any dependence between looks.

## Proposition B (screening bound with refresh, age-specific recall, any dependence)
If T·(a_G + c) ≤ 1, then, with J = q_in − q_out,

  Δ = miss_P − miss_G ≤ (1 − 1/R) · J · (w' r̄_in − T ρ r̄_T) − T c r̄_T.

Proof. Each frame t of the window runs with probability π_t = 1/R + (1 − 1/R) q_t. By the union bound (no independence needed),
P(detected by the gate) ≤ Σ_t π_t r(t) = (T r̄_T)/R + (1 − 1/R)[q_in w' r̄_in + q_out (T r̄_T − w' r̄_in)].
By Proposition A, P(detected by periodic) = T a r̄_T with a = 1/R + (1 − 1/R)(ρ q_in + (1 − ρ) q_out) + c.
Subtracting, the 1/R terms cancel and the q_out terms combine with the q_in terms into J. ∎

**Corollary (screening rule with refresh).** If w' r̄_in > T ρ r̄_T (sparse events) and T(a_G + c) ≤ 1 (low budget), then

  J ≤ J*_R := T c r̄_T / [ (1 − 1/R)(w' r̄_in − T ρ r̄_T) ]  ⇒  Δ ≤ 0.

R = ∞ with constant recall gives the v1 value J* = T c / (w' − T ρ) (check V2-C, error 5e-15). Constant recall gives
J*_R = R/(R − 1) · J*; age-dependent recall multiplies it further by r̄_T / r̄_in-type factors.

## How well does the v1 threshold approximate it (R = 30, w = 5, ρ5 = 0.145, TRAIN r(a) per stratum)
- The v1 J* is 3.3 % (L = 3) to 6.1 % (L = 10) below J*_R; for constant recall J*/J*_R = 1 − 1/R, i.e. 3.3 % below at R = 30.
- The screening verdict (reject / not reject) of the four v1 cues is the same under J* and J*_R in all 36 stratum × deadline × cue
  cells at R = 30 (`v6_jstar.csv`).
- Applicability: the bound requires T(a_G + c) ≤ 1. At L = 3 (T = 4) it holds for all four cues; at L = 5 (T = 6) only for border
  band (a = 0.127); at L = 10 for none. Outside this low-budget regime the screening argument does not apply, and the design rule
  must say so. The sparsity condition w' r̄_in > T ρ r̄_T holds in every evaluated case (Tρ ≤ 1.6 < w' r̄_in).
- Necessary, not sufficient: raw difference and border band pass the screen at L = 3 (J above J*_R) and still lose to periodic on
  TEST (V3). The screen rules gates out; it never certifies a gate.

## Conditions to state with the design rule
(i) low budget: T(a_G + c) ≤ 1, i.e. a total budget below one detector run per deadline window;
(ii) sparse events: onset windows cover a fraction ρ < w' r̄_in / (T r̄_T) of frames;
(iii) cue independent of detector success at the same frame (A-gate). No independence across frames is required.
