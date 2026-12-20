# THEORY_28_V2 — post hoc extensions (POST HOC, 12-12-2026)

THEORY_28.md (frozen under tag prereg-28-v1) is unchanged. This file adds statements derived after the UAVDT TEST split was
opened; none of them was a scored prediction of v1. Numerical checks: `code/theory_checks.py --v2` (4/4 PASS,
`results/p8/theory_checks_v2.json`); unit tests: `tests/test_p8.py` (7/7 PASS); parameters: `results/p7/v4_recall_params.json`.

## 1. Recall model with onset age and temporal dependence
Let X_a ∈ {0,1} be "the detector finds the object at onset age a if run" (a = 0 is the first visible frame).
- **Onset-age recall** r(a) = P(X_a = 1). **Dependence ratio** κ(g) = P(X_{t+g}=0 | X_t=0) / P(X_{t+g}=0).
- **Recall-chain model** (first order): for looks at ages a_1 < … < a_n,
  P(all miss) = (1 − r(a_1)) ∏_{j≥2} min{1, (1 − r(a_j)) κ(a_j − a_{j−1})}.
- **Special case.** r(a) ≡ r and κ ≡ 1 give independent looks with constant recall, and therefore Lemma 1 of v1
  (check V2-D, error 1e-16) and Proposition G2 (test `test_chain_model_reduces_to_gate_formula`). All v1 statements that use a
  constant, independent recall are this special case.
- **Estimates (TRAIN, yolo26s@1024, score ≥ 0.25, IoU ≥ 0.5, birth-window onsets):**

| stratum | n | r(0) | mean r over window | P(hit at t+1 \| miss at t) | κ(1) | κ(10) |
|---|---|---|---|---|---|---|
| hovering, M 6–20 | 215 | 0.898 | 0.901 | 0.189 | 7.8 | 7.0 |
| hovering, M > 20 | 310 | 0.903 | 0.929 | 0.350 | 8.9 | 6.4 |
| moving, M 6–20 | 167 | 0.743 | 0.795 | 0.151 | 3.9 | 3.7 |
| TEST pooled (descriptive) | 737 | 0.731 | 0.772 | 0.114 | 3.8 | 3.7 |

  On TRAIN the onset-age effect is small (r(0) is 0.00–0.05 below the window mean). Dependence is strong and almost flat in the gap
  g: a missed object tends to stay missed for many frames. This acts like a per-event difficulty (a mixture of easy and hard events),
  not like a short-memory process, and it explains the observed miss floors. The detector was also weaker on TEST than on TRAIN
  (onset recall 0.73 vs 0.74–0.90): a distribution shift that no TRAIN-fitted model can foresee.
- **Prediction (re-scoring of the 72 frozen cells, POST HOC):** with the stratum's TRAIN fit, the full model predicts the 2 % target
  to be unattainable in 24/24 iso-KPI cells (constant model: 0/24 unattainable). Mean absolute error falls for miss_P
  (0.159 → 0.138), miss_G (0.293 → 0.233) and the H8 difference (0.062 → 0.043), but not for Δ (0.163 → 0.177).
  Sign agreement for Δ is 0.917 under both models. The model explains the floors; it does not create a gating advantage.

## 2. Periodic schedule under any recall profile (Proposition A)
If T·a ≤ 1, a periodic schedule with stride 1/a and uniform phase has at most one look in a T-frame window, at a uniform age, so
miss_P = 1 − T a r̄_T with r̄_T = mean_{a<T} r(a), for any joint law of (X_a).

## 3. Screening with a finite refresh interval (Proposition B)
Under A-gate (cue and refresh phase independent of the detector outcome), A-sparse, w' = min(w, T), J = q_in − q_out,
r̄_in = mean_{a<w'} r(a), and T(a_G + c) ≤ 1:
  Δ ≤ (1 − 1/R) J (w' r̄_in − T ρ r̄_T) − T c r̄_T,
so J ≤ J*_R := T c r̄_T / [(1 − 1/R)(w' r̄_in − T ρ r̄_T)] implies Δ ≤ 0 (when w' r̄_in > T ρ r̄_T).
Proof: union bound on the gate's detection probability with per-frame run probability 1/R + (1 − 1/R) q_t, and Proposition A;
see `results/p7/V6_COROLLARY2_REFRESH.md`. No independence across frames is needed. R = ∞ with constant recall gives the v1
J* = Tc/(w' − Tρ); constant recall gives J*_R = R/(R − 1)·J*.
Over the evaluated deadlines (L = 3, 5, 10) at R = 30 the v1 J* is 3.3–6.1 % below J*_R, and the screening verdict of the four
cues is unchanged in all 36 cells. The bound requires the **low-budget** condition T(a_G + c) ≤ 1 (all cues at L = 3; only border
band at L = 5; none at L = 10) and the **sparse-event** condition ρ < w' r̄_in/(T r̄_T). It is necessary, not sufficient.

## 4. Real-time consequence (model, not a measurement)
With a detector service time s, a serial cue time t_cue and a deadline of L frames at f fps, a detection made on the frame of
onset age a is available on time only if a/f + t_cue + s + (queueing delay) ≤ L/f. With s = 99.2 ms and L/f = 100 ms (L = 3 at 30 fps), only an immediate,
unqueued run on the onset frame without a serial cue can meet the deadline; any serial cue (t_cue > 0.8 ms) makes the gate
infeasible at this deadline. `results/p7/v5_timing.csv` quantifies this on TEST.
