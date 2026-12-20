"""POST HOC analysis — build the policy grid once per split and ego stratum (cache for V1–V5).

Policies on the real UAVDT hit tables (detector score >= 0.25, IoU >= 0.5, as in v1):
  periodic(S)   S on a geometric grid 1..80 (45 points) + {1}; 20 phases (exact phases for integer S <= 120)
  gate(cue, theta, R)   run = (cue >= theta) OR refresh(R), R in {15, 30, 60, inf}; theta from TRAIN pooled firing-rate
                        quantiles {1,2,4,6,8,10,15,20,30} % + the frozen v1 theta*. Cost = activation + c (frozen c).
Per config: cost, per-sequence expected runs (bootstrap of cost), per-event miss for L in {3, 5, any} at both detectors.
TRAIN thresholds are computed once from TRAIN and reused on TEST (written to cache/thetas.json).
Run: python code/p7/p7_build.py
"""
import json
import math
import time

import numpy as np
import pandas as pd

from p7_lib import CACHE, CUES, FROZEN, LOW, MAIN, cue_scores, load_split, miss_vec, periodic, refresh, stratum

S_GRID = np.unique(np.r_[1.0, np.geomspace(1.0, 80.0, 45)])
FIRE_RATES = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30]
R_SET = [15, 30, 60, math.inf]
LS = (3, 5, "miss")


def seq_runs(tl, run):
    return np.add.reduceat(np.atleast_2d(run).mean(axis=0), tl.off)


def thetas_from_train(Dtr):
    out = {}
    for cue in CUES:
        allsc = []
        for eg in ("hovering", "moving"):
            tl, _, _ = stratum(Dtr, eg)
            allsc.append(cue_scores(tl, cue, Dtr["n_frames"])[0])
        sc = np.concatenate(allsc)
        th = [float(np.quantile(sc, 1 - f)) for f in FIRE_RATES]
        out[cue] = dict(fire_rate=FIRE_RATES, theta=th, theta_v1=FROZEN[cue]["theta"], c=FROZEN[cue]["c"])
    return out


def build(split, thetas):
    t0 = time.time()
    D = load_split(split)
    for eg in ("hovering", "moving"):
        tl, ev, es = stratum(D, eg)
        cfg, act_seq, miss = [], [], {(lv, L): [] for lv in (MAIN, LOW) for L in LS}

        def add(meta, run, c):
            cfg.append(dict(meta, cost=float(np.atleast_2d(run).mean()) + c, act=float(np.atleast_2d(run).mean()), c=c))
            act_seq.append(seq_runs(tl, run))
            for lv in (MAIN, LOW):
                lat = es[lv].first_latency(run)
                for L in LS:
                    miss[(lv, L)].append(miss_vec(lat, L))

        for S in S_GRID:
            add(dict(policy="periodic", cue="", theta=np.nan, R="", S=float(S), fire_rate=np.nan, v1=False), periodic(tl, S), 0.0)
        for cue in CUES:
            sc, _ = cue_scores(tl, cue, D["n_frames"])
            th_list = list(zip(thetas[cue]["fire_rate"], thetas[cue]["theta"])) + [(np.nan, thetas[cue]["theta_v1"])]
            for fr, th in th_list:
                fire = sc >= th
                for R in R_SET:
                    run = refresh(tl, R) | fire[None, :]
                    add(dict(policy="gate", cue=cue, theta=th, R=("inf" if R == math.inf else str(int(R))), S=np.nan, fire_rate=fr,
                             v1=bool(np.isnan(fr))), run, thetas[cue]["c"])
        cfgdf = pd.DataFrame(cfg)
        cfgdf.to_parquet(CACHE / f"cfg_{split}_{eg}.parquet", index=False)
        ev.to_parquet(CACHE / f"ev_{split}_{eg}.parquet", index=False)
        np.savez_compressed(CACHE / f"arr_{split}_{eg}.npz", act_seq=np.array(act_seq), seq_frames=tl.L.astype(float),
                            seq_idx=es[MAIN].seq_idx, seqs=np.array(tl.seqs),
                            **{f"miss_{lv}_{L}": np.array(v) for (lv, L), v in miss.items()})
        print(f"{split} {eg}: {len(cfgdf)} configs, {len(ev)} events, {len(tl.seqs)} seqs, {time.time() - t0:.0f}s", flush=True)
    # hit tables at every frame for V4 (age-specific recall / dependence): (seq, track_id, start, D, rel) per hit
    rec = []
    for lv in (MAIN, LOW):
        for e in D["E3"].itertuples(index=False):
            h = D["hits"][lv].get(e.seq)
            f = h.frame.values[(h.tid.values == e.track_id) & (h.frame.values >= e.start) & (h.frame.values < e.start + min(e.D, 40))]
            rec.append(dict(level=lv, seq=e.seq, track_id=e.track_id, start=int(e.start), D=int(e.D), ego=e.ego, M_bin=e.M_bin,
                            rel=json.dumps(sorted(int(x) for x in (f - e.start)))))
    pd.DataFrame(rec).to_parquet(CACHE / f"hitrel_{split}.parquet", index=False)


def main():
    tp = CACHE / "thetas.json"
    if not tp.exists():
        th = thetas_from_train(load_split("train"))
        tp.write_text(json.dumps(th, indent=1), encoding="utf-8")
    th = json.loads(tp.read_text(encoding="utf-8"))
    for split in ("train", "test"):
        build(split, th)


if __name__ == "__main__":
    main()
