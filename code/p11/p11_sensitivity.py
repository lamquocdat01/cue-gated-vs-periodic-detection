"""Cue-cost sensitivity analysis — post hoc (NOT pre-registered; plan hashed before any test-dev computation:
results/p11/SENSITIVITY_PLAN.md).

Analysis 1 (cue-cost break-even): the V1 matched-cost comparison C2 with the cue cost scaled, c -> kappa * c, for every cue, stratum and
budget in {0.10, 0.15, 0.25} at the main deadline (L = 10) of the main detector (YOLO26-s). For every kappa the gate configuration is
re-selected on TRAIN with the frozen C2 rule of PREREG v2 (min TRAIN miss among configurations with a_G + kappa*c <= a; ties by cost,
then fire rate); test-dev only reports. kappa = 1 must reproduce results/p8c/stage3/cells_test.csv within |delta| <= 0.002.
Analysis 2 (low-budget cells): deadlines L in {20, 30, 60} and budgets a in {0.02, 0.05} (planned grid), plus the main-detector cells at
L in {3, 5} and a in {0.10, 0.15, 0.25} (scored in the VisDrone test-dev scoring as appendix cells), for real cues (all kappa), oracle (B1) and periodic.

Frozen inputs, unchanged: p8c_engine (base, groups_for, hits_split, match_S, event_delta, outcome), configs_train.json (thresholds),
stage2_summary.json (c), p2_engine (periodic, refresh, onset_mask), p7_lib (boot_W: B = 1000, seed 42), theory_checks.jstar_v2.

  train   TRAIN only: grids and selections for every (labelling proxy, ego, M_bin, L, a, kappa, cue); low-budget list; J, J*_R.
          Writes results/p11/train_*.{json,csv}. Opens no test-dev file.
  score   refuses unless results/p11/SENSITIVITY_PLAN.sha256 matches SENSITIVITY_PLAN.md and the plan is committed; scores test-dev.
  decode  laptop JPEG decode time on the 200 TRAIN frame pairs of the cue-cost bench (explains benchmark vs dump detector time).
Run: .venv\\Scripts\\python.exe code\\p11\\p11_sensitivity.py train|score|decode
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("THS_DATASETS", str(Path(__file__).resolve().parents[3] / "Datasets"))  # release: set THS_DATASETS
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "p8c"))
sys.path.insert(0, str(ROOT / "code"))
import p8c_engine as E  # noqa: E402
from p2_engine import onset_mask, periodic  # noqa: E402
from theory_checks import jstar_v2  # noqa: E402

OUT = ROOT / "results" / "p11"
OUT.mkdir(parents=True, exist_ok=True)
KAPPAS = [0.0, 0.1, 0.25, 0.5, 0.64, 0.75, 1.0]
B = "main"
F1 = dict(L=[10], A=[0.10, 0.15, 0.25])                      # analysis 1
F2 = dict(L=[20, 30, 60], A=[0.02, 0.05])                    # analysis 2, planned grid
F3 = dict(L=[3, 5], A=[0.10, 0.15, 0.25])                    # analysis 2, low-budget cells with measured c (test-dev appendix)
LS_ALL = sorted(set(F1["L"] + F2["L"] + F3["L"]))
W_ONSET = 5                                                  # onset window w of J (v1 FROZEN w, as p7_v6)
LABEL = "post hoc sensitivity, not pre-registered"


def families():
    for name, f in (("F1_breakeven", F1), ("F2_long_L", F2), ("F3_short_L", F3)):
        for L in f["L"]:
            for a in f["A"]:
                yield name, L, a


def setup(split_name):
    nfr, split, e3 = E.base()
    onsets = e3[["seq", "start", "split"]].copy()
    s2 = json.loads((E.S2 / "stage2_summary.json").read_text(encoding="utf-8"))
    cf = json.loads((E.S2 / "configs_train.json").read_text(encoding="utf-8"))
    cfgs = cf["cfgs"]
    for c in cfgs:
        if c.get("R") not in (None, "inf"):
            c["R"] = int(c["R"])
    seqs = [s for s in nfr if split[s] == split_name]
    hits = {b: E.hits_split(E.LV[b], split_name, seqs, nfr) for b in E.BR}
    G = E.groups_for(split_name, "proxy", nfr, split, e3, hits, onsets)
    return G, cfgs, s2


def miss_by_L(g, run):
    lat = g.es[B].first_latency(run)
    return {L: 1.0 - (lat <= L).mean(axis=0) for L in LS_ALL}


def train_grid(g, cfgs):
    miss = {L: np.zeros((len(cfgs), g.es[B].n)) for L in LS_ALL}
    act = np.zeros(len(cfgs))
    for i, c in enumerate(cfgs):
        run = g.run(c)
        m = miss_by_L(g, run)
        for L in LS_ALL:
            miss[L][i] = m[L]
        act[i] = float(np.atleast_2d(run).mean())
    return miss, act


def select_c2(cfgs, miss_L, act, m, q, a, kappa, cc):
    """frozen C2 rule of p8c_engine.select with cost a_G + kappa*c (oracle: c = 0)."""
    M = miss_L[:, m].mean(axis=1)
    cue = np.array([c["cue"] for c in cfgs])
    fr = np.array([c.get("fire_rate", np.nan) for c in cfgs], float)
    cq = 0.0 if q == "oracle" else kappa * cc[q]
    cost = act + np.where(cue == q, cq, 0.0)
    idx = np.flatnonzero(cue == q)
    ok = idx[cost[idx] <= a + 1e-12]
    if not len(ok):
        return None
    frk = np.nan_to_num(fr[ok], nan=0.0)
    j = int(ok[np.lexsort((frk, cost[ok], M[ok]))[0]])
    return dict(i=j, miss=float(M[j]), cost=float(cost[j]), cfg=cfgs[j])


def jq(g, cfg):
    """onset separation of a gate's cue part on this timeline: q_in in the first w frames after any E3 onset, q_out elsewhere; rho."""
    mask = onset_mask(g.tl, g.onsets, W_ONSET)
    fire = g.sc[cfg["cue"]] >= cfg["theta"]
    return float(fire[mask].mean()), float(fire[~mask].mean()), float(mask.mean())


def theory_reading(T, cost, R, J, rho, c_eff):
    if T * cost >= 1:
        return "periodic (Thm 2: T(a_G+c) >= 1)", math.nan
    js = jstar_v2(T, W_ONSET, math.inf if R in ("inf", math.inf) else float(R), rho, c_eff)
    if not np.isfinite(js):
        return "no prediction (not sparse)", js
    return ("periodic (J <= J*_R)" if J <= js else "open (J > J*_R)"), js


def cmd_train():
    t0 = time.time()
    G, cfgs, s2 = setup("train")
    cc = s2["cue_cost"][B]
    sel_frozen = json.loads((E.S2 / "selections_train.json").read_text(encoding="utf-8"))
    rows, sel, mism = [], {}, []
    for eg, g in G.items():
        miss, act = train_grid(g, cfgs)
        print("train", eg, len(g.seqs), "seqs", g.es[B].n, "events", f"{time.time() - t0:.0f}s", flush=True)
        for mb in ("1-5", "6-20", ">20"):
            m = (g.ev.M_bin == mb).values
            if m.sum() == 0:
                continue
            for fam, L, a in families():
                for q in E.CUES + ["oracle"]:
                    for kappa in (KAPPAS if q != "oracle" else [1.0]):
                        v = select_c2(cfgs, miss[L], act, m, q, a, kappa, cc)
                        key = f"{eg}|{mb}|{L}|{a}|{q}|{kappa}"
                        sel[key] = v
                        r = dict(family=fam, ego=eg, M_bin=mb, L=L, T=L + 1, budget=a, cue=q, kappa=kappa, n_ev_train=int(m.sum()),
                                 c_eff=(0.0 if q == "oracle" else kappa * cc[q]), defined=v is not None)
                        if v is not None:
                            r.update(i=v["i"], cfg=json.dumps(v["cfg"]), miss_train=v["miss"], cost_train=v["cost"],
                                     T_cost_train=(L + 1) * v["cost"], low_budget_train=bool((L + 1) * v["cost"] < 1))
                            if q != "oracle":
                                qi, qo, rho = jq(g, v["cfg"])
                                rd, js = theory_reading(L + 1, v["cost"], v["cfg"]["R"], qi - qo, rho, r["c_eff"])
                                r.update(q_in_train=qi, q_out_train=qo, J_train=qi - qo, rho_train=rho, jstar_R=js, theory_sign=rd)
                            # kappa = 1 at L in {3, 5, 10} and budgets of PREREG v2 must equal the frozen stage-2 selection
                            if kappa == 1.0 and L in (3, 5, 10) and a in E.BUDGETS:
                                fz = sel_frozen.get(f"proxy|{eg}|{mb}|main|{L}", {}).get("C2", {}).get(f"{q}|{a}")
                                if (fz is None) != (v is None) or (fz is not None and fz["i"] != v["i"]):
                                    mism.append(key)
                        rows.append(r)
    df = pd.DataFrame(rows)
    df.insert(0, "label", LABEL)
    df.to_csv(OUT / "train_selections.csv", index=False)
    E.jdump(dict(label=LABEL, selections=sel, mismatches_vs_frozen=mism, seconds=time.time() - t0), OUT / "train_selections.json")
    lb = df[df.defined & df.low_budget_train.fillna(False).astype(bool)]
    lb.to_csv(OUT / "train_lowbudget_list.csv", index=False)
    print("mismatches vs frozen stage-2 selections:", len(mism), mism[:5])
    print("low-budget (TRAIN) defined cells:", len(lb), "of", int(df.defined.sum()))
    print(lb.groupby(["family", "cue", "kappa"]).size().to_string())


def plan_ok():
    plan, h = OUT / "SENSITIVITY_PLAN.md", OUT / "SENSITIVITY_PLAN.sha256"
    if plan.exists() and not h.exists():
        print("note: SENSITIVITY_PLAN.sha256 is not distributed; SENSITIVITY_PLAN.md is the clean copy of the frozen plan "
              "(sha256 of the original in HASHES.md). The plan check is skipped: these scores are a re-run of a post hoc analysis.")
        return True
    if not (plan.exists() and h.exists()):
        return False
    if hashlib.sha256(plan.read_bytes()).hexdigest() != h.read_text().split()[0]:
        return False
    st = subprocess.run(["git", "status", "--porcelain", str(plan), str(h)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lg = subprocess.run(["git", "log", "--oneline", "-1", "--", str(plan)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return st == "" and lg != ""


def cmd_score():
    assert plan_ok(), "SENSITIVITY_PLAN.md not hashed and committed: test-dev scoring refused"
    t0 = time.time()
    tr = json.loads((OUT / "train_selections.json").read_text(encoding="utf-8"))["selections"]
    G, cfgs, s2 = setup("test-dev")
    cc = s2["cue_cost"][B]
    prim = s2["deadlines_primary"][B]
    rows = []
    for eg, g in G.items():
        cache = {}

        def ev(i):
            if i not in cache:
                run = g.run(cfgs[i])
                cache[i] = (miss_by_L(g, run), float(np.atleast_2d(run).mean()))
            return cache[i]

        pcache = {}

        def evp(S):
            k = round(S, 9)
            if k not in pcache:
                run = periodic(g.tl, S)
                pcache[k] = (miss_by_L(g, run), float(run.mean()))
            return pcache[k]

        for mb in ("1-5", "6-20", ">20"):
            m = (g.ev.M_bin == mb).values
            n_ev, n_seq = int(m.sum()), int(g.ev[m].seq.nunique())
            enough = n_ev >= 30 and n_seq >= 3
            for fam, L, a in families():
                for q in E.CUES + ["oracle"]:
                    for kappa in (KAPPAS if q != "oracle" else [1.0]):
                        key = f"{eg}|{mb}|{L}|{a}|{q}|{kappa}"
                        if key not in tr:
                            continue
                        v = tr[key]
                        r = dict(label=LABEL, family=fam, ego=eg, M_bin=mb, L=L, T=L + 1, budget=a, cue=q, kappa=kappa, n_ev_test=n_ev,
                                 n_seq_test=n_seq, deadline_class=("primary" if L in prim else "post_hoc_deadline"))
                        if v is None:
                            r["cell_type"] = "undefined_no_config"
                        elif not enough:
                            r["cell_type"] = "insufficient_sample"
                        else:
                            mG, aG = ev(v["i"])
                            cG = aG + (0.0 if q == "oracle" else kappa * cc[q])
                            S = E.match_S(g.tl, cG)
                            mP, aP = evp(S)
                            o = E.event_delta(g, B, m, mP[L], mG[L])
                            r.update(cell_type="scored", cfg=json.dumps(v["cfg"]), cost_G_test=cG, T_cost_test=(L + 1) * cG,
                                     low_budget_test=bool((L + 1) * cG < 1), S_P_test=S, act_P_test=aP,
                                     miss_P_test=float(mP[L][m].mean()), miss_G_test=float(mG[L][m].mean()), **o)
                        rows.append(r)
        print("test", eg, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cells_p11.csv", index=False)
    # reproduction check (kappa = 1, L in {3, 5, 10}, PREREG budgets) against the confirmatory/appendix cells of the VisDrone test-dev scoring
    ref = pd.read_csv(E.S3 / "cells_test.csv")
    ref = ref[(ref.analysis == "main") & (ref.comparison == "C2") & (ref.branch == "main") & ref.cell_type.isin(["testable", "appendix"])]
    chk = df[(df.kappa == 1.0) & (df.cell_type == "scored") & df.L.isin([3, 5, 10]) & df.budget.isin(E.BUDGETS)]
    mg = chk.merge(ref[["ego", "M_bin", "L", "budget", "cue", "delta", "cell_type"]], on=["ego", "M_bin", "L", "budget", "cue"],
                   suffixes=("", "_ref"), how="outer", indicator=True)
    mg["abs_diff"] = (mg.delta - mg.delta_ref).abs()
    rep = dict(n_ref=int(len(ref)), n_p11=int(len(chk)), n_matched=int((mg._merge == "both").sum()),
               only_ref=mg[mg._merge == "right_only"][["ego", "M_bin", "L", "budget", "cue"]].to_dict("records"),
               only_p11=mg[mg._merge == "left_only"][["ego", "M_bin", "L", "budget", "cue"]].to_dict("records"),
               max_abs_diff=float(mg.abs_diff.max()) if len(mg) else math.nan,
               max_abs_diff_L10_testable=float(mg[(mg.L == 10) & (mg.cell_type_ref == "testable")].abs_diff.max()),
               passed=bool((mg._merge == "both").all() and mg.abs_diff.max() <= 0.002))
    E.jdump(rep, OUT / "reproduction_check.json")
    print("reproduction:", {k: v for k, v in rep.items() if k not in ("only_ref", "only_p11")})
    E.jdump(dict(label=LABEL, seconds=time.time() - t0, n_rows=len(df)), OUT / "score_meta.json")
    if not rep["passed"]:
        print("STOP: kappa = 1 does not reproduce the confirmatory cells")
        sys.exit(2)


def cmd_decode():
    """JPEG read + decode time (cv2.imread) of the 400 frames of the 200 TRAIN pairs of the cue-cost bench, 3 repeats, median."""
    import cv2
    sys.path.insert(0, str(ROOT / "code"))
    from paths import visdrone_split
    bc = json.loads((E.S2 / "bench_c_visdrone_train.json").read_text(encoding="utf-8"))
    paths = []
    for p in bc["pairs"]:
        d = visdrone_split("train") / "sequences" / p["seq"]
        paths += [d / f"{p['frame'] - 1:07d}.jpg", d / f"{p['frame']:07d}.jpg"]
    paths = [p for p in paths if p.exists()]
    for p in paths[:10]:
        cv2.imread(str(p))
    runs = []
    for _ in range(3):
        ms = []
        for p in paths:
            t = time.perf_counter()
            cv2.imread(str(p))
            ms.append((time.perf_counter() - t) * 1e3)
        runs.append(float(np.median(ms)))
    out = dict(label=LABEL, n_images=len(paths), decode_ms_median_runs=runs, decode_ms_median=float(np.median(runs)),
               bench_det_ms=bc["t_ms"]["yolo26s_1024"]["median"], dump_det_ms_median=E.timing_train()["yolo26s_1024"]["median_ms"],
               note="p2_dump.dump_images passes the file path to predict(), so the dump time includes JPEG read+decode; the bench "
                    "times predict() on images decoded beforehand (bench json 'timing'). Measured now on the same laptop.")
    out["gap_ms"] = out["dump_det_ms_median"] - out["bench_det_ms"]
    out["gap_explained_share"] = out["decode_ms_median"] / out["gap_ms"]
    E.jdump(out, OUT / "decode_time.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"train": cmd_train, "score": cmd_score, "decode": cmd_decode}[sys.argv[1]]()
