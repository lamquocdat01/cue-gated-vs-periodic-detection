"""V5 (POST HOC) — (ii) split of the 72 frozen cells into vacuous / testable; (iii) timing model (single-server queue).

(ii) H2 (iso-KPI at eps = 2 %): a cell is VACUOUS when the periodic schedule cannot reach eps even at S = 1 (a_P(eps) = inf) and the
     gate does not reach it either: the prediction "gate not cheaper" is then true by construction. H3–H5 and H8 cells compare two
     finite quantities and are TESTABLE. Outcomes are tabulated per group.
(iii) Timing model, trace driven on UAVDT TEST (v1 operating points: theta*, R = 30; periodic at matched cost), 30 fps capture.
     The cue runs on its own processor (CPU) on every frame (gate only; c x 94.6 ms, the benchmark denominator); the detector
     (one server, the iGPU) serves run frames after their cue decision (99.2 ms, measured mean per frame of the TEST dump). Two queue disciplines:
       fifo   unbounded FIFO, nothing dropped;
       latest a run frame that finds the detector busy waits in a 1-slot buffer; a newer run frame replaces it (the older is dropped).
     An event is "on time" at deadline L if some processed run frame in its window hits the object and the result is available by
     t_onset + L / fps. Reported: on-time miss (time definition) vs frame-index miss (v1 definition), dropped run frames, utilisation.
     This is a model with constant service times, not a live-stream measurement.
"""
import json
import math

import numpy as np
import pandas as pd

from p7_lib import CUES, FPS, FROZEN, MAIN, OUT, POST_HOC, cue_scores, jdump, load_split, periodic, refresh, stratum

import os
DET_MS = float(os.environ.get("TIMING_DET_MS", "99.2"))
DEN_MS = 94.61245000238705   # yolo26s_1024/GPU median, denominator of c (bench_c_real.json)
LS = (3, 5)
PREREG = [("hovering", "6-20"), ("hovering", ">20"), ("moving", "6-20")]


def cells_split():
    c = pd.read_csv(OUT.parent / "p3" / "cells_test.csv")
    out = {}
    for grp, d in c.groupby("group"):
        r = dict(n=int(len(d)), verdicts=d.verdict.value_counts().to_dict())
        if grp == "H2":
            vac = d.a_P_iso.apply(lambda x: not np.isfinite(float(x)) if pd.notna(x) else True) & (d.miss_G > d.eps)
            r.update(n_vacuous=int(vac.sum()), n_testable=int((~vac).sum()), vacuous_verdicts=d[vac].verdict.value_counts().to_dict(),
                     miss_G_range=[float(d.miss_G.min()), float(d.miss_G.max())])
        else:
            r.update(n_vacuous=0, n_testable=int(len(d)))
        plus = d[d.sign_pred == "+"]
        r["pred_gate_advantage"] = [dict(id=x.id, kpi=x.kpi, ego=x.ego, M_bin=x.M_bin, cue=x.cue, obs=float(x.obs_value), lo=float(x.lo), hi=float(x.hi),
                                         verdict=x.verdict) for x in plus.itertuples()]
        out[grp] = r
    return out


def _cue_ready(cue_ms, off, L):
    """cue runs on its own processor (CPU), serially in capture order: time at which frame f's cue decision is ready."""
    ready = np.empty(L)
    free = 0.0
    for f in range(L):
        t = f / FPS
        c = cue_ms[off + f] / 1000
        free = (max(t, free) + c) if c > 0 else t
        ready[f] = free if c > 0 else t
    return ready


def fifo(run, cue_ms, tl):
    """detector (one server, e.g. the iGPU) serves run frames FIFO, unbounded queue, nothing dropped."""
    fin = np.full(tl.G, np.inf)
    busy, det = 0.0, DET_MS / 1000
    for s in range(len(tl.seqs)):
        off, L = tl.off[s], tl.L[s]
        ready = _cue_ready(cue_ms, off, L)
        free = 0.0
        for f in np.flatnonzero(run[off:off + L]):
            free = max(ready[f], free) + det
            fin[off + f] = free
            busy += det
    return fin, 0, busy


def latest(run, cue_ms, tl):
    """detector with a 1-slot buffer: a run frame arriving while busy waits; a newer one replaces it (older dropped)."""
    fin = np.full(tl.G, np.inf)
    dropped, busy, det = 0, 0.0, DET_MS / 1000
    for s in range(len(tl.seqs)):
        off, L = tl.off[s], tl.L[s]
        ready = _cue_ready(cue_ms, off, L)
        free = 0.0
        pending = None
        for f in np.flatnonzero(run[off:off + L]):
            r = ready[f]
            if pending is not None and free <= r:      # start the waiting frame first
                free = max(free, ready[pending]) + det
                fin[off + pending] = free
                busy += det
                pending = None
            if free <= r and pending is None:
                free = r + det
                fin[off + f] = free
                busy += det
            else:
                if pending is not None:
                    dropped += 1
                pending = f
        if pending is not None:
            free = max(free, ready[pending]) + det
            fin[off + pending] = free
            busy += det
    return fin, dropped, busy


def timing():
    D = load_split("test")
    rows = []
    for eg in ("hovering", "moving"):
        tl, ev, es = stratum(D, eg)
        E = es[MAIN]
        t_on = np.array([(e.start - 1) / FPS for e in ev.itertuples()])
        dur = tl.G / FPS
        for cue in CUES:
            sc, _ = cue_scores(tl, cue, D["n_frames"])
            fire = sc >= FROZEN[cue]["theta"]
            cue_ms = np.full(tl.G, FROZEN[cue]["c"] * DEN_MS)
            runG = refresh(tl, 30) | fire[None, :]
            aG = float(runG.mean()) + FROZEN[cue]["c"]
            # matched periodic stride by bisection on activation (as v1)
            lo, hi = 1.0, 200.0
            for _ in range(40):
                S = 0.5 * (lo + hi)
                if periodic(tl, S).mean() > aG:
                    lo = S
                else:
                    hi = S
            runP = periodic(tl, 0.5 * (lo + hi))
            for pol, RUN, cms in (("gate", runG, cue_ms), ("periodic", runP, np.zeros(tl.G))):
                for disc, fn in (("fifo", fifo), ("latest", latest)):
                    acc = {L: dict(frame=[], time=[]) for L in LS}
                    drops, busy, nrun = 0, 0.0, 0
                    for p in range(RUN.shape[0]):
                        fin, dr, bz = fn(RUN[p], cms, tl)
                        drops += dr
                        busy += bz
                        nrun += int(RUN[p].sum())
                        ok_run = RUN[p][E.g]
                        ok_time = fin[E.g]
                        for L in LS:
                            fr_ok = ok_run & (E.rel <= L)
                            tm_ok = np.isfinite(ok_time) & (ok_time <= t_on[E.eid] + L / FPS + 1e-9) & (E.rel <= L + 30)
                            f_ev = np.zeros(E.n, bool)
                            t_ev = np.zeros(E.n, bool)
                            f_ev[np.unique(E.eid[fr_ok])] = True
                            t_ev[np.unique(E.eid[tm_ok])] = True
                            acc[L]["frame"].append(f_ev)
                            acc[L]["time"].append(t_ev)
                    for mb in sorted(ev.M_bin.unique()):
                        sel = (ev.M_bin == mb).values
                        if (eg, mb) not in PREREG:
                            continue
                        for L in LS:
                            mf = 1 - np.mean([x[sel].mean() for x in acc[L]["frame"]])
                            mt = 1 - np.mean([x[sel].mean() for x in acc[L]["time"]])
                            rows.append(dict(ego=eg, M_bin=mb, cue=cue, policy=pol, queue=disc, L=L, deadline_ms=1000 * L / FPS, cost=aG,
                                             miss_frame_index=mf, miss_result_time=mt, late_share=mt - mf, n_events=int(sel.sum()),
                                             dropped_share=drops / max(nrun + 0, 1), utilisation=busy / (RUN.shape[0] * dur)))
            print(eg, cue, flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "label", POST_HOC + "; constant service-time queue model, not a live-stream measurement")
    df.to_csv(OUT / ("v5_timing.csv" if DET_MS == 99.2 else f"v5_timing_s{DET_MS:g}ms.csv"), index=False)
    return df


if __name__ == "__main__":
    cs = cells_split()
    jdump(dict(label=POST_HOC, cells=cs), OUT / "v5_cells_split.json")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "pred_gate_advantage"} for k, v in cs.items()}, indent=1, default=str))
    print(json.dumps({k: v["pred_gate_advantage"] for k, v in cs.items()}, indent=1, default=str)[:2500])
    df = timing()
    pd.set_option("display.width", 250)
    print(df.groupby(["policy", "queue", "L"])[["miss_frame_index", "miss_result_time", "late_share", "dropped_share", "utilisation"]].mean().round(3))
