"""VisDrone stage 1, part 2 — numbers frozen with PREREG_28_v2.md (no detector run on VisDrone; test-dev pixels never decoded).

  deadlines   real-time feasibility screen (closed form, PREREG v2 sec. 3) for the main and the fast detector
  predict     stage-1 predictions: recall-chain model (THEORY_28_V2 sec. 1) with the UAVDT TRAIN prior parameters, applied to
              the VisDrone TRAIN event structure (onset-window lengths, onset rate) of each stratum
              -> results/p8b/predictions_v2_stage1.csv / .json
Stage 2 (after GO, before test-dev is dumped) re-runs `predict --stage 2` with parameters fitted on VisDrone TRAIN dumps
(results/p8b/stage2/recall_params_visdrone_train.json + timing_visdrone_train.json); the stage-2 file is hashed and committed
before any test-dev frame is read by a detector.
Run: .venv\\Scripts\\python.exe code\\p8b\\p8b_prereg_v2.py deadlines|predict [--stage 1|2]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code" / "p7"))
sys.path.insert(0, str(ROOT / "code" / "p2" / "replay"))
OUT = ROOT / "results" / "p8b"
P0 = OUT / "p0"

FPS = 30
DEADLINES = (3, 5, 10)                      # frames after onset (100, 167, 333 ms at 30 fps)
BUDGETS = (0.10, 0.15, 0.25)                # compute cost in units of one main-detector run per frame
DELTA = 0.05
W_BIRTH = 120
# prior timing (UAVDT, pre-registration build / post hoc analyses): main = mean per-frame time of the yolo26s@1024 TEST dump
# (post hoc queue model);
# fast = median per-frame time of the yolo26n@640 TRAIN dump (results/p2/dump_queue_status.json)
PRIOR_MS = {"yolo26s_1024": 99.2, "yolo26n_640": 44.265099997574}
DETS = ("yolo26s_1024", "yolo26n_640")
STRATA = [(e, m) for e in ("hovering", "moving") for m in ("1-5", "6-20", ">20")]


def feasibility(s_ms, L, fps=FPS):
    """Periodic schedule, one detector server with service time s, capture at fps.
    A result for a run at onset age j (frames) is ready at j/fps + s (no queue when stride >= s*fps).
    n_elig(L) = floor(L - s*fps) + 1 eligible ages (0 if L < s*fps); max sustainable activation a_max = min(1, 1/(s*fps)).
    Upper bound on the on-time catch probability with perfect recall: p_ub = min(1, n_elig * a_max).
    Rule D1: deadline L enters the primary family for this detector iff p_ub = 1."""
    sf = s_ms / 1000 * fps
    n_elig = int(math.floor(L - sf + 1e-12)) + 1 if L >= sf else 0
    a_max = min(1.0, 1 / sf)
    p_ub = min(1.0, n_elig * a_max)
    return dict(s_ms=s_ms, s_frames=sf, L=L, deadline_ms=1000 * L / fps, n_elig_ages=n_elig, T_time=n_elig, a_max=a_max,
                p_catch_ub=p_ub, miss_lb=1 - p_ub, primary=bool(p_ub >= 1 - 1e-12))


def cmd_deadlines(ms=None, tag="prior_uavdt"):
    ms = ms or PRIOR_MS
    rows = [dict(detector=d, **feasibility(ms[d], L, f), fps=f) for d in DETS for L in DEADLINES for f in (FPS, 25, 24)]
    df = pd.DataFrame(rows)
    df["c_rel"] = df.detector.map({d: ms[d] / ms["yolo26s_1024"] for d in DETS})
    df.to_csv(OUT / f"deadlines_{tag}.csv", index=False)
    print(df[df.fps == FPS][["detector", "L", "deadline_ms", "s_frames", "n_elig_ages", "a_max", "p_catch_ub", "primary", "c_rel"]].to_string())
    return df


def load_params(stage):
    if stage == 1:
        p = json.loads((ROOT / "results" / "p7" / "v4_recall_params.json").read_text(encoding="utf-8"))["pooled_train"]
        return {"yolo26s_1024": p["yolo26s_1024"], "yolo26n_640": p["yolo26n_640"]}, PRIOR_MS, "UAVDT TRAIN pooled (post hoc prior)"
    s2 = OUT / "stage2"
    p = json.loads((s2 / "recall_params_visdrone_train.json").read_text(encoding="utf-8"))
    t = json.loads((s2 / "timing_visdrone_train.json").read_text(encoding="utf-8"))
    return p, {d: t[d]["median_ms"] for d in DETS}, "VisDrone TRAIN"


def train_events():
    fr = pd.read_parquet(P0 / "frames_visdrone.parquet")
    last = fr.groupby("seq").frame.max()
    e3 = pd.read_parquet(P0 / "events_E3_visdrone.parquet")
    e3 = e3[(~e3.never_visible) & (e3.vis_def == "main") & (e3.split == "train")].copy()
    e3["M_bin"] = pd.cut(e3.M_at_birth, [-np.inf, 5.5, 20.5, np.inf], labels=["1-5", "6-20", ">20"]).astype(str)
    ego = pd.read_csv(OUT / "ego_visdrone.csv").set_index("seq").ego
    e3["ego"] = e3.seq.map(ego)
    e3["in_window"] = (~e3.left_censored.astype(bool)) & (e3.start <= e3.seq.map(last) - W_BIRTH)
    nfr = fr[fr.split == "train"].groupby("seq").frame.max()
    return e3, nfr, ego


def cmd_predict(stage=1):
    from p7_v4 import miss_table, periodic_pattern_probs
    params, ms, src = load_params(stage)
    c_fast = ms["yolo26n_640"] / ms["yolo26s_1024"]
    e3, nfr, ego = train_events()
    rows = []
    for eg, mb in STRATA:
        d = e3[(e3.ego == eg) & (e3.M_bin == mb) & e3.in_window]
        seqs = [s for s in nfr.index if ego.get(s) == eg]
        frames = int(nfr[seqs].sum()) if seqs else 0
        # oracle activation per onset look: every E3 onset of the ego timeline (all M bins, no window filter) costs one run
        n_on = int(((e3.ego == eg)).sum())
        rho_on = n_on / max(frames, 1)
        if len(d) == 0:
            continue
        for L in DEADLINES:
            Te = np.minimum(d.D.values, L + 1).astype(int)
            u, cnt = np.unique(Te, return_counts=True)
            mt = {lv: {T: miss_table(int(T), np.asarray(params[lv]["r_a"]), np.asarray(params[lv]["kappa"])) for T in u} for lv in DETS}

            def per(lv, a):
                return float(sum(n * periodic_pattern_probs(int(T), min(a, 1.0)) @ mt[lv][T] for T, n in zip(u, cnt)) / cnt.sum())

            def floor(lv):
                return float(sum(n * mt[lv][T][-1] for T, n in zip(u, cnt)) / cnt.sum())

            def oracle(lv, k):
                # looks at onset ages 0..k-1 (bit pattern with the first min(k, T) ages set)
                tot = 0.0
                for T, n in zip(u, cnt):
                    kk = min(k, int(T))
                    idx = int("".join("1" if i < kk else "0" for i in range(int(T))), 2)
                    tot += n * mt[lv][T][idx]
                return float(tot / cnt.sum())

            fl = {lv: floor(lv) for lv in DETS}
            for a in BUDGETS:
                mP = per("yolo26s_1024", a)
                a_fast = a / c_fast
                mF = per("yolo26n_640", a_fast)
                k = int(math.floor(a / max(rho_on, 1e-12)))
                k = max(0, min(k, L + 1))
                mO = oracle("yolo26s_1024", k) if k > 0 else 1.0
                rows.append(dict(stage=stage, param_source=src, ego=eg, M_bin=mb, L=L, budget=a, n_events_train=int(len(d)),
                                 n_seq_train=int(d.seq.nunique()), floor_main=fl["yolo26s_1024"], floor_fast=fl["yolo26n_640"],
                                 eps_main=fl["yolo26s_1024"] + DELTA,
                                 miss_P_main=mP, c_fast=c_fast, a_fast=a_fast, miss_P_fast=mF,
                                 delta_cheap=mP - mF, sign_cheap="+" if mP - mF > DELTA else ("-" if mP - mF < -DELTA else "~0"),
                                 onset_rate_per_frame=rho_on, oracle_k=k, miss_oracle=mO, delta_oracle=mP - mO,
                                 sign_oracle="+" if mP - mO > DELTA else ("-" if mP - mO < -DELTA else "~0"),
                                 sign_gate_real_cue="<=+delta (gate not better than periodic by more than delta)"))
    df = pd.DataFrame(rows)
    tag = f"stage{stage}"
    df.to_csv(OUT / f"predictions_v2_{tag}.csv", index=False)
    (OUT / f"predictions_v2_{tag}.json").write_text(json.dumps(dict(
        label=f"PREREG v2 predictions, {tag}; parameters: {src}; event structure: VisDrone TRAIN annotations", c_fast=c_fast,
        timing_ms=ms, rows=rows), indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df[["ego", "M_bin", "L", "budget", "n_events_train", "floor_main", "miss_P_main", "miss_P_fast", "sign_cheap", "oracle_k",
              "miss_oracle", "sign_oracle"]].round(3).to_string())
    return df


if __name__ == "__main__":
    cmd = sys.argv[1]
    stage = int(sys.argv[sys.argv.index("--stage") + 1]) if "--stage" in sys.argv else 1
    if cmd == "deadlines":
        cmd_deadlines()
    elif cmd == "predict":
        cmd_predict(stage)
