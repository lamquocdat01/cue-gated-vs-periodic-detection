"""VisDrone engine for PREREG_28_v2 (+ Amendment 1): stage 2 (TRAIN only) and stage 3 (test-dev scoring).

Frozen v1 building blocks, imported unchanged: p2_engine (Timeline, EventSet, periodic, refresh, onset_mask), p2_match.match_seq,
p7_lib (boot_W, seq_mean_boot), p7_v4 (fit), p7_v5 (fifo / latest queue model).

  stage2   TRAIN: D2 timing (dump medians), D1 classes, cue costs c (bench), policy grids, floors, eps, selected configurations for
           C1 / C2 / B1 under the three labellings (proxy = main; orb = A1; pooled = A2), sigma_eff, recall-chain fit;
           writes results/p8c/stage2/* and results/p8b/stage2/{recall_params,timing}_visdrone_train.json (inputs of
           `p8b_prereg_v2.py predict --stage 2`). No test-dev file is opened.
  orb_test stage 3: image ego label (frozen v1 ORB code) on test-dev -> results/p8c/stage3/ego_orb_testdev.csv
  score    stage 3: TEST replay of the frozen stage-2 selections -> results/p8c/stage3/cells_*.csv, summary json
Run: .venv\\Scripts\\python.exe code\\p8c\\p8c_engine.py stage2|orb_test|score
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("THS_DATASETS", r"D:\Datasets")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("code", "code/p2", "code/p2/replay", "code/p7", "code/p3"):
    sys.path.insert(0, str(ROOT / p))
from paths import CUES_DIR, DUMPS_DIR  # noqa: E402
from p2_engine import EventSet, Timeline, onset_mask, periodic, phases_for, refresh  # noqa: E402
from p2_match import match_seq  # noqa: E402
from p7_lib import boot_W, seq_mean_boot  # noqa: E402

P0 = ROOT / "results" / "p8b" / "p0"
OUT = ROOT / "results" / "p8c"
S2 = OUT / "stage2"
S3 = OUT / "stage3"
CACHE = OUT / "cache"
for d in (S2, S3, CACHE):
    d.mkdir(parents=True, exist_ok=True)

W_BIRTH = 120
SCORE_MIN = 0.25
FPS = 30
DELTA = 0.05
B, SEED = 1000, 42
LV = {"main": "yolo26s_1024", "fast": "yolo26n_640"}
BR = ("main", "fast")
LS = (3, 5, 10)
BUDGETS = (0.10, 0.15, 0.25)
CUES = ["border_band", "orb_lite_diff", "raw_diff", "tiny_det"]
FIRE_RATES = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30]
R_SET = [15, 30, 60, math.inf]
ORACLE_K = (1, 2, 3, 5)
S_GRID = np.unique(np.r_[1.0, np.geomspace(1.0, 400.0, 300)])
FOUR_WHEEL = ["car", "van", "truck", "bus"]
LABELLINGS = ("proxy", "orb", "pooled")


def mbin(m):
    return pd.cut(m, [-np.inf, 5.5, 20.5, np.inf], labels=["1-5", "6-20", ">20"]).astype(str)


def jdump(obj, path):
    def conv(x):
        if isinstance(x, (np.floating, float)):
            return None if not math.isfinite(float(x)) else float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        return str(x)
    Path(path).write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


# ------------------------------------------------------------------ data
def base():
    fr = pd.read_parquet(P0 / "frames_visdrone.parquet")
    nfr = fr.groupby("seq").frame.max().astype(int).to_dict()
    split = fr.groupby("seq").split.first().to_dict()
    e3 = pd.read_parquet(P0 / "events_E3_visdrone.parquet")
    e3 = e3[(~e3.never_visible) & (e3.vis_def == "main")].copy()
    e3["in_window"] = (~e3.left_censored.astype(bool)) & (e3.start <= e3.seq.map(nfr) - W_BIRTH)
    e3["M_bin"] = mbin(e3.M_at_birth)
    return nfr, split, e3


def ego_labels(labelling):
    df = pd.read_csv(ROOT / "results" / "p8b" / "ego_visdrone.csv")
    if labelling == "proxy":
        return dict(zip(df.seq, df.ego))
    if labelling == "pooled":
        return {s: "all" for s in df.seq}
    m = {s: e for s, e in zip(df.seq, df.ego_orb) if isinstance(e, str)}
    p = S3 / "ego_orb_testdev.csv"
    if p.exists():
        t = pd.read_csv(p)
        m.update(dict(zip(t.seq, t.ego_orb)))
    return m


def hits_split(level, split, seqs, nfr):
    p = CACHE / f"hits_{level}_{split}.parquet"
    if p.exists():
        h = pd.read_parquet(p)
    else:
        rows = pd.read_parquet(P0 / "rows_visdrone.parquet", columns=["split", "seq", "frame", "tid", "x", "y", "w", "h", "group"])
        rows = rows[(rows.group == "VEHICLE") & (rows.split == split)]
        parts = []
        for s in sorted(seqs):
            d = pd.read_parquet(DUMPS_DIR / level / f"visdrone_{s}.parquet")
            g = rows[(rows.seq == s) & (rows.frame <= nfr[s])]
            m = match_seq(g, d[d.score >= SCORE_MIN])
            m["seq"] = s
            parts.append(m)
        h = pd.concat(parts, ignore_index=True)
        h.to_parquet(p, index=False)
    return {s: g[["tid", "frame"]].reset_index(drop=True) for s, g in h.groupby("seq")}


def cue_scores_seq(seq, nfr):
    t = pd.read_parquet(CUES_DIR / f"visdrone_{seq}.parquet")
    out = {}
    for c in CUES:
        u = t[(t.cue == c) & (t.frame <= nfr[seq])].sort_values("frame")
        assert u.frame.nunique() == nfr[seq], (c, seq, u.frame.nunique(), nfr[seq])
        out[c] = (u.frame.values, u.score.values, u.t_ms.values)
    return out


# ------------------------------------------------------------------ timing, costs
def timing_train():
    out = {}
    for b, lv in LV.items():
        m = json.loads((S2 / f"meta_train_{lv}.json").read_text(encoding="utf-8"))
        assert len(m["n_frames"]) >= 56, lv
        out[lv] = dict(median_ms=float(m["t_ms_median"]), n_seq=len(m["n_frames"]), n_frames=int(sum(m["n_frames"].values())),
                       source="median per-frame time of the VisDrone TRAIN dump (p2_dump, OpenVINO GPU, this machine)",
                       weights_sha256_ir=m["weights_sha256"])
    return out


def feasibility(s_ms, L, fps=FPS):
    sf = s_ms / 1000 * fps
    n_elig = int(math.floor(L - sf + 1e-12)) + 1 if L >= sf else 0
    a_max = min(1.0, 1 / sf)
    p_ub = min(1.0, n_elig * a_max)
    return dict(s_ms=s_ms, s_frames=sf, L=L, n_elig=n_elig, a_max=a_max, p_ub=p_ub, primary=bool(p_ub >= 1 - 1e-12))


def cue_costs(tm):
    """c per cue in units of each branch detector, v1 protocol (p2_bench_c_real): c = t_cue / t_det with both times from the same
    VisDrone TRAIN bench (decoded frames, median per run, median over the 3 runs). The D2 dump median is used only for s (deadlines)
    and for c_fast (PREREG v2 sec. 4, B2)."""
    bc = json.loads((S2 / "bench_c_visdrone_train.json").read_text(encoding="utf-8"))
    tcue = {c: bc["t_ms"][c]["median"] for c in CUES}
    key = {"main": "c_main", "fast": "c_fast"}
    return {b: {c: bc[key[b]][c]["c_median"] for c in CUES} for b in BR}, tcue, bc


# ------------------------------------------------------------------ policy grid on one timeline
def act_closed(tl, S, n_phase=20):
    """activation of periodic(tl, S) in closed form (same lattice and phases as p2_engine.periodic)."""
    ph = phases_for(S, n_phase)
    L = tl.L.astype(float)[None, :]
    cnt = np.ceil((L - ph[:, None] - 1e-9) / S)
    cnt = np.where(ph[:, None] < L, np.maximum(cnt, 0), 0)
    return float(cnt.sum(axis=1).mean() / tl.G)


def match_S(tl, a_target, tol=0.002, iters=60):
    """bisection on S as p2_engine.matched_periodic_S (v1 matched-cost rule), activation in closed form."""
    if a_target >= 1:
        return 1.0
    lo, hi = 1.0, max(2.0, 4.0 / max(a_target, 1e-4))
    S = 1.0 / a_target
    for _ in range(iters):
        a = act_closed(tl, S)
        if abs(a - a_target) < tol / 4:
            break
        if a > a_target:
            lo = S
        else:
            hi = S
        S = 0.5 * (lo + hi)
    return S


class Group:
    """one ego timeline of one split: events, EventSets per branch, cue scores, run-matrix factory."""

    def __init__(self, split, seqs, nfr, e3, hits, onsets_all, ev_filter=None):
        self.split, self.seqs = split, sorted(seqs)
        self.tl = Timeline({s: nfr[s] for s in self.seqs})
        ev = e3[e3.seq.isin(self.seqs) & e3.in_window]
        if ev_filter is not None:
            ev = ev[ev.category.isin(ev_filter)]
        self.ev = ev.reset_index(drop=True)
        self.es = {b: EventSet(self.ev, hits[b], self.tl) for b in BR}
        self.onsets = onsets_all[onsets_all.seq.isin(self.seqs)]
        self.sc = {c: np.zeros(self.tl.G) for c in CUES}
        for q in self.seqs:
            cs = cue_scores_seq(q, nfr)
            for c in CUES:
                f, s, _ = cs[c]
                self.sc[c][self.tl.g(q, f)] = s
        self.seq_frames = self.tl.L.astype(float)
        self.W = boot_W(len(self.seqs))

    def run(self, cfg):
        if cfg["policy"] == "periodic":
            return periodic(self.tl, cfg["S"])
        R = math.inf if cfg["R"] in ("inf", math.inf) else float(cfg["R"])
        if cfg["policy"] == "gate":
            return refresh(self.tl, R) | (self.sc[cfg["cue"]] >= cfg["theta"])[None, :]
        return refresh(self.tl, R) | onset_mask(self.tl, self.onsets, int(cfg["k"]))[None, :]

    def evaluate(self, run):
        """per-event miss for each branch and L (mean over phases), expected runs per sequence, activation."""
        out = {}
        for b in BR:
            lat = self.es[b].first_latency(run)
            for L in LS:
                out[(b, L)] = 1.0 - (lat <= L).mean(axis=0)
        runs_seq = np.add.reduceat(np.atleast_2d(run).mean(axis=0), self.tl.off)
        return out, runs_seq, float(np.atleast_2d(run).mean())


def config_list(thetas):
    cfg = [dict(policy="periodic", cue="periodic", S=float(S)) for S in S_GRID]
    for c in CUES:
        for fr, th in zip(FIRE_RATES, thetas[c]):
            for R in R_SET:
                cfg.append(dict(policy="gate", cue=c, theta=float(th), fire_rate=fr, R=("inf" if R == math.inf else int(R))))
    for k in ORACLE_K:
        for R in R_SET:
            cfg.append(dict(policy="oracle", cue="oracle", k=k, R=("inf" if R == math.inf else int(R))))
    return cfg


def grid(g, cfgs):
    miss = {(b, L): np.zeros((len(cfgs), g.es[b].n)) for b in BR for L in LS}
    act = np.zeros(len(cfgs))
    runs = np.zeros((len(cfgs), len(g.seqs)))
    for i, c in enumerate(cfgs):
        m, rs, a = g.evaluate(g.run(c))
        for k, v in m.items():
            miss[k][i] = v
        act[i], runs[i] = a, rs
    return dict(miss=miss, act=act, runs=runs)


def cost_vec(cfgs, act, cc_b):
    return np.array([a + (cc_b[c["cue"]] if c["policy"] == "gate" else 0.0) for c, a in zip(cfgs, act)])


# ------------------------------------------------------------------ selection (TRAIN)
def select(cfgs, gr, g, mb, b, L, cc_b):
    """floor, eps, C1 / C2 selections of one stratum (ego timeline g, event bin mb), branch b, deadline L."""
    m = (g.ev.M_bin == mb).values
    if m.sum() == 0:
        return None
    M = gr["miss"][(b, L)][:, m].mean(axis=1)
    cost = cost_vec(cfgs, gr["act"], cc_b)
    pol = np.array([c["policy"] for c in cfgs])
    cue = np.array([c["cue"] for c in cfgs])
    fr = np.array([c.get("fire_rate", np.nan) for c in cfgs], float)
    Sv = np.array([c.get("S", np.nan) for c in cfgs], float)
    i1 = int(np.flatnonzero((pol == "periodic") & (Sv == 1.0))[0])
    floor = float(M[i1])
    eps = floor + DELTA
    per = np.flatnonzero((pol == "periodic") & (M <= eps + 1e-12))
    iP = int(per[np.argmax(Sv[per])])
    sel = dict(n_ev=int(m.sum()), n_seq_ev=int(g.ev[m].seq.nunique()), floor=floor, eps=eps, iso_periodic=dict(i=iP, S=float(Sv[iP]),
               miss=float(M[iP]), cost=float(cost[iP])), C1={}, C2={})
    for q in CUES + ["oracle"]:
        idx = np.flatnonzero(cue == q)
        ok = idx[M[idx] <= eps + 1e-12]
        if len(ok):
            j = int(ok[np.lexsort((M[ok], cost[ok]))[0]])
            sel["C1"][q] = dict(i=j, miss=float(M[j]), cost=float(cost[j]), cfg=cfgs[j])
        else:
            sel["C1"][q] = None                                      # vacuous
        for a in BUDGETS:
            ok = idx[cost[idx] <= a + 1e-12]
            if len(ok):
                frk = np.nan_to_num(fr[ok], nan=0.0)
                j = int(ok[np.lexsort((frk, cost[ok], M[ok]))[0]])
                sel["C2"][f"{q}|{a}"] = dict(i=j, miss=float(M[j]), cost=float(cost[j]), cfg=cfgs[j])
            else:
                sel["C2"][f"{q}|{a}"] = None                          # undefined
    return sel


# ------------------------------------------------------------------ statistics
def outcome(point, bs):
    bs = bs[np.isfinite(bs)]
    lo95, hi95 = np.percentile(bs, [2.5, 97.5])
    lo90, hi90 = np.percentile(bs, [5, 95])
    se = float(np.std(bs, ddof=1))
    from scipy.stats import norm
    z = point / se if se > 0 else (math.inf if point > 0 else (-math.inf if point < 0 else 0.0))
    if lo95 > 0:
        v = "gate_better"
    elif hi95 < 0:
        v = "periodic_better"
    elif lo90 > -DELTA and hi90 < DELTA:
        v = "equivalent"
    else:
        v = "inconclusive"
    return dict(delta=float(point), lo95=float(lo95), hi95=float(hi95), lo90=float(lo90), hi90=float(hi90), se=se,
                p_gate=float(norm.sf(z)), p_periodic=float(norm.cdf(z)), verdict_raw=v, delta_min_confirmable=float(max(abs(lo90), abs(hi90))))


def event_delta(g, b, m, mP, mG):
    seq_idx = g.es[b].seq_idx[m]
    pt, bs = seq_mean_boot((mP - mG)[m], seq_idx, len(g.seqs), g.W)
    return outcome(pt, bs)


def arm_ci(g, b, m, mv):
    pt, bs = seq_mean_boot(mv[m], g.es[b].seq_idx[m], len(g.seqs), g.W)
    lo, hi = np.percentile(bs[np.isfinite(bs)], [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def holm(p, alpha=0.025):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    rej = np.zeros(n, bool)
    for r, i in enumerate(order):
        if p[i] <= alpha / (n - r):
            rej[i] = True
        else:
            break
    return rej


# ------------------------------------------------------------------ stage 2
def thetas_train(nfr, split):
    seqs = [s for s in nfr if split[s] == "train"]
    allsc = {c: [] for c in CUES}
    for q in seqs:
        cs = cue_scores_seq(q, nfr)
        for c in CUES:
            allsc[c].append(cs[c][1])
    return {c: [float(np.quantile(np.concatenate(allsc[c]), 1 - f)) for f in FIRE_RATES] for c in CUES}


def groups_for(split_name, labelling, nfr, split, e3, hits, onsets, ev_filter=None, exclude=()):
    ego = ego_labels(labelling)
    seqs = [s for s in nfr if split[s] == split_name and s not in exclude]
    missing = [s for s in seqs if s not in ego]
    assert not missing, f"no {labelling} label for {missing[:5]}"
    out = {}
    for eg in sorted({ego[s] for s in seqs}):
        out[eg] = Group(split_name, [s for s in seqs if ego[s] == eg], nfr, e3[e3.split == split_name], hits,
                        onsets[onsets.split == split_name], ev_filter)
    return out


def recall_rows(g, b, AMAX=40):
    """rows for p7_v4.fit: per birth-window event, hit indicator at onset ages 0..39 (-1 outside the KPI window)."""
    es = g.es[b]
    rows = []
    for i, e in enumerate(g.ev.itertuples(index=False)):
        n = min(int(e.D), AMAX)
        x = np.zeros(AMAX, np.int8) - 1
        x[:n] = 0
        rel = es.rel[es.eid == i]
        x[rel[rel < n]] = 1
        rows.append((e.ego if hasattr(e, "ego") else "", e.M_bin, e.seq, x))
    return rows


def cmd_stage2():
    t0 = time.time()
    nfr, split, e3 = base()
    onsets = e3[["seq", "start", "split"]].copy()          # every E3 VISIBLE-main onset (no window filter): oracle cue
    tm = timing_train()
    feas = []
    for b in BR:
        for L in LS:
            for f in (FPS, 25, 24):
                feas.append(dict(branch=b, detector=LV[b], fps=f, **feasibility(tm[LV[b]]["median_ms"], L, f)))
    feas = pd.DataFrame(feas)
    feas.to_csv(S2 / "deadlines_visdrone_train.csv", index=False)
    prim = {b: [L for L in LS if feas[(feas.branch == b) & (feas.L == L) & (feas.fps == FPS)].primary.iloc[0]] for b in BR}
    amax = {b: feasibility(tm[LV[b]]["median_ms"], 3)["a_max"] for b in BR}
    budgets_ok = {b: [a for a in BUDGETS if a <= amax[b] + 1e-12] for b in BR}
    cc, tcue, bc = cue_costs(tm)
    excluded_cues = {b: [c for c in CUES if cc[b][c] >= 1] for b in BR}
    c_fast = tm[LV["fast"]]["median_ms"] / tm[LV["main"]]["median_ms"]
    print("timing", {k: round(v["median_ms"], 2) for k, v in tm.items()}, "primary", prim, "a_max", amax, "c", cc, flush=True)
    seqs_tr = [s for s in nfr if split[s] == "train"]
    hits = {b: hits_split(LV[b], "train", seqs_tr, nfr) for b in BR}
    thetas = thetas_train(nfr, split)
    cfgs = config_list(thetas)
    selections, sig = {}, []
    recall_fit_rows = {b: [] for b in BR}
    for lab in LABELLINGS:
        G = groups_for("train", lab, nfr, split, e3, hits, onsets)
        for eg, g in G.items():
            g.ev["ego"] = eg
            gr = grid(g, cfgs)
            print(lab, eg, len(g.seqs), "seqs", len(g.ev), "events", f"{time.time() - t0:.0f}s", flush=True)
            if lab == "proxy":
                for b in BR:
                    recall_fit_rows[b] += recall_rows(g, b)
            for mb in ("1-5", "6-20", ">20"):
                for b in BR:
                    for L in LS:
                        s = select(cfgs, gr, g, mb, b, L, cc[b])
                        if s is None:
                            continue
                        selections[f"{lab}|{eg}|{mb}|{b}|{L}"] = s
                        # sigma_eff: in-sample TRAIN C2 deltas (A4.8), main analysis only
                        if lab == "proxy":
                            m = (g.ev.M_bin == mb).values
                            for key, v in s["C2"].items():
                                if v is None:
                                    continue
                                a_g = v["cost"]
                                S = match_S(g.tl, a_g)
                                mP, _, _ = g.evaluate(periodic(g.tl, S))
                                o = event_delta(g, b, m, mP[(b, L)], gr["miss"][(b, L)][v["i"]])
                                sig.append(dict(ego=eg, M_bin=mb, branch=b, L=L, cell=key, n=int(m.sum()), delta_train=o["delta"],
                                                sd_boot=o["se"], sigma_eff=o["se"] * math.sqrt(m.sum())))
    from p7_v4 import fit
    params = {LV[b]: fit(recall_fit_rows[b]) for b in BR}
    p8b_s2 = ROOT / "results" / "p8b" / "stage2"
    p8b_s2.mkdir(exist_ok=True)
    jdump(params, p8b_s2 / "recall_params_visdrone_train.json")
    jdump(tm, p8b_s2 / "timing_visdrone_train.json")
    sig = pd.DataFrame(sig)
    sig.to_csv(S2 / "sigma_eff_train.csv", index=False)
    test_strata = [("hovering", ">20"), ("moving", "6-20"), ("moving", ">20")]
    st = sig[[(e, m) in test_strata for e, m in zip(sig.ego, sig.M_bin)]]
    prior = json.loads((ROOT / "results" / "p8b" / "p0_visdrone.json").read_text(encoding="utf-8"))["power_prior_uavdt_post_hoc"]
    sig_used = max(float(st.sigma_eff.median()), prior["sigma_eff_median"])
    n_min = max(30, int(math.ceil(((1.644854 + 1.281552) * sig_used / DELTA) ** 2)))
    jdump(dict(cfgs=cfgs, thetas=thetas), S2 / "configs_train.json")
    jdump(selections, S2 / "selections_train.json")
    summ = dict(label="PREREG v2 stage 2 (VisDrone TRAIN only; no test-dev file opened)", timing=tm, c_fast=c_fast,
                deadlines_primary=prim, a_max=amax, budgets_sustainable=budgets_ok, cue_t_ms=tcue, cue_cost=cc,
                cues_excluded_c_ge_1=excluded_cues, bench_shapes=bc.get("shapes"),
                sigma_eff=dict(train_median=float(st.sigma_eff.median()), train_p75=float(st.sigma_eff.quantile(0.75)),
                               prior_uavdt=prior["sigma_eff_median"], used=sig_used, n_min=n_min, n_cells=int(len(st))),
                recall_fit={lv: dict(r_onset=p["r_onset"], r_frame_mean=p["r_frame_mean"], n_events=p["n_events"],
                                     kappa_1_3=p["kappa"][:3]) for lv, p in params.items()},
                seconds=time.time() - t0)
    jdump(summ, S2 / "stage2_summary.json")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("timing",)}, indent=1, default=str)[:3000])


# ------------------------------------------------------------------ stage 3
def cmd_orb_test():
    import cv2
    import p0_egomotion as eg
    sys.path.insert(0, str(ROOT / "code"))
    from paths import visdrone_split
    orb = cv2.ORB_create(nfeatures=2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    d = visdrone_split("test-dev")
    recs = []
    for p in sorted((d / "annotations").glob("*.txt")):
        imgs = sorted((d / "sequences" / p.stem).glob("*.jpg"))
        a = pd.read_csv(p, header=None).iloc[:, :6].values
        boxes = {}
        for fr, _, x, y, w, h in a:
            boxes.setdefault(int(fr), []).append((x, y, w, h))
        r = eg.process_seq("visdrone", p.stem, "test-dev", imgs, boxes, orb, bf)
        recs += r
        print(p.stem, len(r), flush=True)
    s = pd.DataFrame(recs)
    s.to_parquet(S3 / "egomotion_samples_testdev.parquet", index=False)
    thr = float(json.loads((ROOT / "results" / "p0" / "hover_threshold.json").read_text(encoding="utf-8"))["by_dataset"]["UAVDT"]["proposed_threshold_px"])
    seq = s.groupby("seq").agg(shift_px_median=("shift_px", "median"), W=("W", "first"), H_ok_rate=("H_ok", "mean")).reset_index()
    seq["shift_1024"] = seq.shift_px_median * 1024.0 / seq.W
    seq["ego_orb"] = np.where(seq.shift_1024 < thr, "hovering", "moving")
    prox = pd.read_csv(ROOT / "results" / "p8b" / "ego_visdrone.csv")[["seq", "ego", "proxy_px"]]
    seq = seq.merge(prox, on="seq", how="left")
    seq.to_csv(S3 / "ego_orb_testdev.csv", index=False)
    a = (seq.ego_orb == "moving").astype(int).values
    bb = (seq.ego == "moving").astype(int).values
    po = float(np.mean(a == bb))
    pe = sum(np.mean(a == c) * np.mean(bb == c) for c in (0, 1))
    jdump(dict(threshold_px_1024=thr, n=int(len(seq)), agreement_proxy_vs_orb=po, kappa=(po - pe) / (1 - pe) if pe < 1 else None,
               orb_counts=seq.ego_orb.value_counts().to_dict(), proxy_counts=seq.ego.value_counts().to_dict()), S3 / "ego_orb_testdev.json")
    print(seq.to_string())


def stage2_tag_exists():
    r = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", "prereg-28-v2-stage2"], capture_output=True, text=True)
    return r.stdout.strip() == "prereg-28-v2-stage2"


def queue_ontime(g, b, run, s_ms, L):
    """secondary KPI (A4.10): on-time miss under the post hoc queue model of p7_v5 (fifo, latest), periodic arm, no cue."""
    import p7_v5
    p7_v5.DET_MS = s_ms
    E = g.es[b]
    t_on = np.array([(e.start - 1) / FPS for e in g.ev.itertuples()])
    res = {}
    for disc, fn in (("fifo", p7_v5.fifo), ("latest", p7_v5.latest)):
        acc = []
        for p in range(run.shape[0]):
            fin, _, _ = fn(run[p], np.zeros(g.tl.G), g.tl)
            ok_time = fin[E.g]
            tm_ok = run[p][E.g] & np.isfinite(ok_time) & (ok_time <= t_on[E.eid] + L / FPS + 1e-9)
            t_ev = np.zeros(E.n, bool)
            t_ev[np.unique(E.eid[tm_ok])] = True
            acc.append(t_ev)
        res[disc] = 1.0 - np.mean(acc, axis=0)
    return res


def score_family(lab, nfr, split, e3, onsets, hits, cfgs, sel, s2, preds, ev_filter=None, exclude=(), tag=""):
    """TEST replay of the frozen TRAIN selections for one labelling -> cell rows."""
    G = groups_for("test-dev", lab, nfr, split, e3, hits, onsets, ev_filter, exclude)
    cc = s2["cue_cost"]
    prim = {b: s2["deadlines_primary"][b] for b in BR}
    bud = s2["budgets_sustainable"]
    c_fast = s2["c_fast"]
    rows, b2rows, h5rows = [], [], []
    for eg, g in G.items():
        cache = {}

        def ev_cfg(i):
            if i not in cache:
                c = cfgs[i]
                run = g.run(c)
                cache[i] = g.evaluate(run) + (run.shape[0],)
            return cache[i]

        for mb in ("1-5", "6-20", ">20"):
            m = (g.ev.M_bin == mb).values
            n_ev, n_seq = int(m.sum()), int(g.ev[m].seq.nunique())
            enough = n_ev >= 30 and n_seq >= 3
            for b in BR:
                for L in LS:
                    key = f"{lab}|{eg}|{mb}|{b}|{L}"
                    s = sel.get(key)
                    if s is None:
                        continue
                    dclass = "primary" if L in prim[b] else "appendix"
                    base_row = dict(analysis=tag or lab, ego=eg, M_bin=mb, branch=b, L=L, deadline_class=dclass, n_ev_test=n_ev,
                                    n_seq_test=n_seq, floor_train=s["floor"], eps=s["eps"])
                    # H5: periodic at the TRAIN iso stride
                    mI, rsI, aI, _ = ev_cfg(s["iso_periodic"]["i"])
                    mF, _, _, _ = ev_cfg(int(np.flatnonzero([c["policy"] == "periodic" and c["S"] == 1.0 for c in cfgs])[0]))
                    if n_ev:
                        h5rows.append(dict(base_row, S_iso_train=s["iso_periodic"]["S"], miss_iso_test=float(mI[(b, L)][m].mean()),
                                           floor_test=float(mF[(b, L)][m].mean()), attained=bool(mI[(b, L)][m].mean() <= s["eps"] + 1e-12),
                                           floor_shift=float(mF[(b, L)][m].mean() - s["floor"])))
                    for q in CUES + ["oracle"]:
                        excl = q != "oracle" and cc[b][q] >= 1
                        # C2
                        for a in BUDGETS:
                            v = s["C2"].get(f"{q}|{a}")
                            r = dict(base_row, comparison="C2", budget=a, cue=q, hyp=("H2" if q == "oracle" else "H1"))
                            if a not in bud[b]:
                                r.update(cell_type="dropped_not_sustainable")
                            elif excl:
                                r.update(cell_type="excluded_c_ge_1")
                            elif v is None:
                                r.update(cell_type="undefined_no_config")
                            elif not enough:
                                r.update(cell_type="insufficient_sample")
                            else:
                                mG, rsG, aG, _ = ev_cfg(v["i"])
                                cG = aG + (cc[b][q] if q != "oracle" else 0.0)
                                S = match_S(g.tl, cG)
                                mP, _, aP = g.evaluate(periodic(g.tl, S))
                                o = event_delta(g, b, m, mP[(b, L)], mG[(b, L)])
                                r.update(cell_type="testable" if dclass == "primary" else "appendix", cfg=json.dumps(v["cfg"]),
                                         miss_G_train=v["miss"], cost_G_train=v["cost"], cost_G_test=cG, S_P_test=S, act_P_test=aP,
                                         miss_P_test=float(mP[(b, L)][m].mean()), miss_G_test=float(mG[(b, L)][m].mean()), **o)
                            rows.append(r)
                        # C1
                        v = s["C1"].get(q)
                        r = dict(base_row, comparison="C1", budget=np.nan, cue=q, hyp=("B1_C1" if q == "oracle" else "H1"))
                        if excl:
                            r.update(cell_type="excluded_c_ge_1")
                        elif v is None:
                            r.update(cell_type="vacuous")
                        elif not enough:
                            r.update(cell_type="insufficient_sample")
                        else:
                            mG, rsG, aG, _ = ev_cfg(v["i"])
                            cGc = cc[b][q] if q != "oracle" else 0.0
                            w_fr = g.W @ g.seq_frames
                            pt = float((rsI.sum() - rsG.sum()) / g.tl.G - cGc)
                            bs = (g.W @ (rsI - rsG)) / w_fr - cGc
                            o = outcome(pt, bs)
                            r.update(cell_type="testable" if dclass == "primary" else "appendix", cfg=json.dumps(v["cfg"]),
                                     miss_G_train=v["miss"], cost_G_train=v["cost"], cost_G_test=aG + cGc, cost_P_test=aI,
                                     S_P_train=s["iso_periodic"]["S"], miss_P_test=float(mI[(b, L)][m].mean()),
                                     miss_G_test=float(mG[(b, L)][m].mean()), **o)
                        rows.append(r)
            # B2 (+ H4 arms, + on-time secondary KPI): main at a vs fast at a / c_fast
            if n_ev == 0:
                continue
            for a in BUDGETS:
                Sm, Sf = 1.0 / a, max(1.0, c_fast / a)
                runm, runf = periodic(g.tl, Sm), periodic(g.tl, Sf)
                mm, _, am = g.evaluate(runm)
                mf, _, af = g.evaluate(runf)
                for L in LS:
                    r = dict(analysis=tag or lab, ego=eg, M_bin=mb, L=L, budget=a, n_ev_test=n_ev, n_seq_test=n_seq, S_main=Sm,
                             S_fast=Sf, act_main=am, act_fast=af, main_deadline_class="primary" if L in prim["main"] else "appendix")
                    sus = a in bud["main"] and (a / c_fast) <= s2["a_max"]["fast"] + 1e-12
                    if L not in prim["fast"]:
                        r["cell_type"] = "appendix"
                    elif not sus:
                        r["cell_type"] = "dropped_not_sustainable"
                    elif not enough:
                        r["cell_type"] = "insufficient_sample"
                    else:
                        r["cell_type"] = "testable"
                    pm = arm_ci(g, "main", m, mm[("main", L)])
                    pf = arm_ci(g, "fast", m, mf[("fast", L)])
                    r.update(miss_main=pm[0], miss_main_lo=pm[1], miss_main_hi=pm[2], miss_fast=pf[0], miss_fast_lo=pf[1], miss_fast_hi=pf[2])
                    pt, bs = seq_mean_boot((mm[("main", L)] - mf[("fast", L)])[m], g.es["main"].seq_idx[m], len(g.seqs), g.W)
                    r.update(outcome(pt, bs))
                    for st, P in preds.items():
                        q = P[(P.ego == eg) & (P.M_bin == mb) & (P.L == L) & (np.isclose(P.budget, a))]
                        if len(q):
                            q = q.iloc[0]
                            r.update({f"pred_{st}_miss_P_main": q.miss_P_main, f"pred_{st}_miss_P_fast": q.miss_P_fast,
                                      f"pred_{st}_sign_cheap": q.sign_cheap, f"pred_{st}_sign_oracle": q.sign_oracle})
                    if tag == "main":
                        for arm, run, bb in (("main", runm, "main"), ("fast", runf, "fast")):
                            qo = queue_ontime(g, bb, run, s2["timing"][LV[bb]]["median_ms"], L)
                            r.update({f"ontime_{arm}_{k}": float(v[m].mean()) for k, v in qo.items()})
                    b2rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(b2rows), pd.DataFrame(h5rows)


def apply_holm(df):
    df = df.copy()
    df["gate_better_holm"] = False
    df["periodic_better_holm"] = False
    fam = (df.cell_type == "testable") & (df.hyp == "H1")
    if fam.sum():
        idx = df.index[fam]
        rg = holm(df.loc[idx, "p_gate"].values)
        rp = holm(df.loc[idx, "p_periodic"].values)
        df.loc[idx, "gate_better_holm"] = rg & (df.loc[idx, "verdict_raw"] == "gate_better").values
        df.loc[idx, "periodic_better_holm"] = rp & (df.loc[idx, "verdict_raw"] == "periodic_better").values
    df["holm_family_size"] = int(fam.sum())
    return df


def cmd_score():
    assert stage2_tag_exists(), "stage-2 tag missing: test-dev scoring refused"
    t0 = time.time()
    # optional output folder (the A3 run for the VisDrone results writes to results/p8c/stage3_a3 so the committed stage3 files stay untouched)
    OD = Path(sys.argv[2]) if len(sys.argv) > 2 else S3
    OD.mkdir(parents=True, exist_ok=True)
    nfr, split, e3 = base()
    onsets = e3[["seq", "start", "split"]].copy()
    s2 = json.loads((S2 / "stage2_summary.json").read_text(encoding="utf-8"))
    cf = json.loads((S2 / "configs_train.json").read_text(encoding="utf-8"))
    cfgs = cf["cfgs"]
    for c in cfgs:
        if c.get("R") not in (None, "inf"):
            c["R"] = int(c["R"])
    sel = json.loads((S2 / "selections_train.json").read_text(encoding="utf-8"))
    preds = {st: pd.read_csv(ROOT / "results" / "p8b" / f"predictions_v2_stage{st}.csv") for st in (1, 2)}
    seqs_te = [s for s in nfr if split[s] == "test-dev"]
    hits = {b: hits_split(LV[b], "test-dev", seqs_te, nfr) for b in BR}
    overlap = OD / "scene_overlap.json"
    flagged = []
    if overlap.exists():
        ov = json.loads(overlap.read_text(encoding="utf-8"))
        flagged = [r["seq"] for r in ov["rows"] if r.get("dataset") == "visdrone" and r.get("split") == "test-dev" and r.get("status") == "OK"
                   and (r.get("n_near", 0) > 0 or r.get("name_match"))]
    runs = [("proxy", None, (), "main"), ("orb", None, (), "A1_orb"), ("pooled", None, (), "A2_pooled"),
            ("proxy", FOUR_WHEEL, (), "sens_4wheel")]
    if overlap.exists():
        runs += [(lab, None, tuple(flagged), f"A3_excl_{lab}") for lab in LABELLINGS]
    allc, allb, allh = [], [], []
    for lab, evf, excl, tag in runs:
        c, b2, h5 = score_family(lab, nfr, split, e3, onsets, hits, cfgs, sel, s2, preds, evf, excl, tag)
        if tag == "sens_4wheel":
            c = c[(c.comparison == "C2")]
        c = apply_holm(c) if len(c) else c
        allc.append(c)
        allb.append(b2)
        allh.append(h5)
        print(tag, len(c), "cells", f"{time.time() - t0:.0f}s", flush=True)
    C = pd.concat(allc, ignore_index=True)
    B2 = pd.concat(allb, ignore_index=True)
    H5 = pd.concat(allh, ignore_index=True)
    C.to_csv(OD / "cells_test.csv", index=False)
    B2.to_csv(OD / "b2_test.csv", index=False)
    H5.to_csv(OD / "h5_test.csv", index=False)
    jdump(dict(flagged_overlap=flagged, overlap_available=overlap.exists(), seconds=time.time() - t0), OD / "score_meta.json")
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"stage2": cmd_stage2, "orb_test": cmd_orb_test, "score": cmd_score}[sys.argv[1]]()
