"""Pre-registration build: generates PREREG_28.md + prereg_cells.json FROM MEASUREMENTS (no hash/tag — the freeze is the author's decision).

Inputs
  results/p2/channel_train.json  (p2_estimate_channel.py; MUST have split == "train" — L8)
      { "split": "train", "simulated": bool, "dataset": "UAVDT", "lambda_per_frame": float, "rho_onset": {"1":..,"3":..,"5":..},
        "operating_points": [ {"cue": str, "theta": float|null, "w": int, "q_in": float, "q_out": float,
                               "q_b": {"all"|"hovering"|"moving": float}, "q_o": float|null, "c": float} , ... ],
        "r_levels": {"<detector level>": r, ...} }
  results/p2/bench_openvino.json (optional; only to record the source of c if an operating point has no c)
  results/p0_stats.json          (F_D: uses the TRAIN E3 events with birth window from results/p0/events_E3_uavdt.parquet)
Predictions (THEORY_28 §5–§6). Frames after the event's own window: default MEAN-FIELD (q_bg = ρ q_in + (1−ρ) q_out, because A7 showed
  that A-sparse is too conservative with long KPI windows); optional A-sparse (--mode asparse):
  matched cost: Δ_pred = mean_e[ miss_r(T_e, 1/(a_G + c)) − miss_G(T_e; w, R, q_in, q_out,eff(M), r) ]
      q_out,eff(M) = 1 − (1 − q_b)(1 − q_o)^M at the representative M of the bin (Lemma P3.1); no q_o → q_out measured directly
      predicted sign "+" if Δ_pred > MARGIN, otherwise "≤0"
  iso-KPI (latency): H2 — the onset gate is cheaper iff ρ1 + (1−ρ1) q_out,eff + c < (1−ε)/T   (r=1; r<1 recorded as "numeric")
Confirmatory cell: ≥ 30 events and ≥ 3 sequences (counted on TRAIN as a proxy; re-checked on TEST at scoring).
Rules of 28/09 (fixed BEFORE the real channel was available):
  B1 θ*: ONE threshold per cue, chosen on TRAIN: θ* = argmax_θ [q_in(θ) − q_out(θ)] at w = 5 (Youden of the onset channel),
     subject to a_G(θ*) = a_gate(ρ5, q_in, q_out, R = 30) + c ≤ 0.25; ties → smaller a_G  (theta_star()).
  B2 confirmatory family: main detector (main_level, default the highest r level) for matched cost + iso-KPI; H8 = pair (main, other level);
     R = 30 (gate ∨ refresh — main policy of the study plan); R = ∞ descriptive only; L_max ∈ {3,5,10}; ε ∈ {2 %, 5 %};
     M_bin × ego; a cell needs ≥ 30 events, ≥ 3 sequences. If > FAMILY_MAX (80), reduce by REDUCTION_ORDER (fixed order,
     based only on cell counts, not on results) until ≤ 80.
Run: python code/p2/p2_prereg_build.py [--channel PATH] [--out-md PATH] [--out-json PATH]
"""
import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from theory_checks import a_gate, lemma_miss, miss_gate  # noqa: E402

P0 = ROOT / "results" / "p0"
MARGIN = 0.005
M_REP = {"1-5": 3, "6-20": 13, ">20": 30}
KPIS = ["miss", 3, 5, 10, 30]
CONF_KPIS = {"3", "5", "10"}
ISO_EPS = [0.01, 0.02, 0.05]
CONF_EPS = {0.02, 0.05}
R_SET = [math.inf, 30]
W_BIRTH = 120
CONF_R = 30          # R of the confirmatory family (gate ∨ refresh); R = ∞ descriptive only
W_STAR = 5           # onset window used to choose θ* (B1)
A_MAX = 0.25         # constraint a_G(θ*) ≤ 0.25 (B1)
FAMILY_MAX = 80
M_BINS = ["1-5", "6-20", ">20"]
CUE_C_MAX = 1.0      # cost rule (before the freeze): a cue with c ≥ 1 (as expensive as the detector or more) is excluded — Thm G3: the gate cannot win
H8_DELTA = 0.05      # Q2: a low-recall level is valid when r_main − r_low ≥ 0.05 (score 0.25, TRAIN, point estimate, IoU 0.5)
H8_CANDIDATES = ["yolo26n_1024", "yolo26s_640", "yolo26n_640"]
H8_MAX_PAIRS = 2
REDUCTION_ORDER = [  # B2: applied in turn while the family > FAMILY_MAX; fixed order
    ("drop_eps5", "drop ε = 5 % (keep 2 %)"),
    ("drop_L10", "drop L_max = 10"),
    ("H8_pool_M", "H8 pools M_bin (H8 is about r, not about density)"),
    ("H8_L3", "H8 only L_max = 3"),
    ("H8_pool_ego", "H8 pools ego"),
    ("iso_L3", "iso-KPI only L_max = 3"),
    ("matched_L3", "matched cost only L_max = 3"),
]


def cell_id(dataset, m, kpi, M_bin, ego, rlevel, cue, w, R, theta=None):
    t = "" if theta is None else f"|th{theta:g}"
    return f"{dataset}|m{m:g}|{kpi}|M{M_bin}|{ego}|{rlevel}|{cue}{t}|w{w}|R{'inf' if R == math.inf else int(R)}"


def train_events(dataset="uavdt"):
    fr = pd.read_parquet(P0 / f"frames_{dataset}.parquet")
    last = fr.groupby("seq").frame.max()
    e3 = pd.read_parquet(P0 / f"events_E3_{dataset}.parquet")
    e3 = e3[(~e3.never_visible) & (e3.vis_def == "main") & (e3.split == "train")]
    e3 = e3[e3.start <= e3.seq.map(last) - W_BIRTH]
    e3["M_bin"] = pd.cut(e3.M_at_birth, [-np.inf, 5.5, 20.5, np.inf], labels=["1-5", "6-20", ">20"]).astype(str)
    ap = P0 / "audit_prebirth_train.json"  # only for the onset_alt sensitivity appendix (does NOT filter events)
    if ap.exists():
        a = pd.DataFrame(json.loads(ap.read_text(encoding="utf-8"))["events"])[["seq", "track_id", "shift"]]
        e3 = e3.merge(a, on=["seq", "track_id"], how="left")
        e3["D_alt"] = e3.D + e3["shift"].fillna(0).astype(int)
    return e3


MODE = "meanfield"  # "meanfield" (default) | "asparse" (conservative for the gate)


def predict_delta(D, kpi, w, R, q_in, q_out, c, rho, r, mode=None):
    """Frames after the event's own onset window: A-sparse → q_out; mean-field → inside another vehicle's window with probability ρ,
    i.e. q_bg = ρ q_in + (1 − ρ) q_out (correlation between frames ignored)."""
    mode = mode or MODE
    T = D if kpi == "miss" else np.minimum(D, kpi + 1)
    a = min(a_gate(rho, q_in, q_out, R) + c, 1.0)
    mP = np.mean(lemma_miss(T, 1.0 / a, r))
    q_bg = q_out if mode == "asparse" else rho * q_in + (1 - rho) * q_out
    mG = np.mean([miss_gate(int(t), w, R, q_in, q_bg, r) for t in T])
    return float(mP - mG), float(a), float(mP), float(mG)


def r_dagger(D, kpi, w, R, q_in, q_out, c, rho, mode=None, n_grid=401):
    """Q7: r† = argmax_r Δ_pred(r) on [0, 1] for the cell's configuration (same model as predict_delta: T_e = min(D, L+1) of the cell,
    a = a_G + c independent of r, mean-field/A-sparse background frames, refresh R). Grid of n_grid points + refinement with step 1e-4 around the peak.
    Remark G2′: Δ concave (R = ∞, T a < 1) ⇒ Δ non-increasing on [r†, 1]; H8 makes a prediction only when both recalls > r†."""
    mode = mode or MODE
    T = np.minimum(np.asarray(D), kpi + 1)
    u, cnt = np.unique(T, return_counts=True)
    wts = cnt / cnt.sum()
    a = min(a_gate(rho, q_in, q_out, R) + c, 1.0)
    q_bg = q_out if mode == "asparse" else rho * q_in + (1 - rho) * q_out

    def f(r):
        return float(np.sum(wts * (lemma_miss(u, 1.0 / a, r) - np.array([miss_gate(int(t), w, R, q_in, q_bg, r) for t in u]))))
    g = np.linspace(0, 1, n_grid)
    i = int(np.argmax([f(r) for r in g]))
    fine = np.arange(max(0.0, g[i] - 1 / (n_grid - 1)), min(1.0, g[i] + 1 / (n_grid - 1)) + 1e-12, 1e-4)
    return float(fine[int(np.argmax([f(r) for r in fine]))])


def s_star_bisect(T, r, eps, S_max=400.0, iters=40):
    """Largest real S with mean Lemma1(T, S, r) ≤ eps (monotonicity assumed); None if even S=1 does not meet it."""
    f = lambda S: float(np.mean(lemma_miss(T, S, r)))  # noqa: E731
    if f(1.0) > eps + 1e-12:
        return None
    if f(S_max) <= eps:
        return S_max
    lo, hi = 1.0, S_max
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) <= eps + 1e-12 else (lo, mid)
    return lo


def theta_star(rows, rho5, R=CONF_R, a_max=A_MAX):
    """B1: rows = grid points (theta, q_in, q_out, c) of ONE cue at w = W_STAR. θ* = argmax (q_in − q_out) subject to
    a_G = a_gate(ρ5, q_in, q_out, R) + c ≤ a_max; ties (to 1e-12) → smaller a_G. None if no point satisfies the constraint."""
    best = None
    for r in rows:
        a = a_gate(rho5, r["q_in"], r["q_out"], R) + (r.get("c") or 0.0)
        if a > a_max + 1e-12:
            continue
        key = (round(r["q_in"] - r["q_out"], 12), -a)
        if best is None or key > best[0]:
            best = (key, r, a)
    return None if best is None else dict(best[1], a_G_star=float(best[2]), J_star=float(best[0][0]))


def select_operating_points(channel):
    """One operating point per cue by theta_star over the channel's operating points with w = W_STAR. Returns (ops, log)."""
    rho5 = channel["rho_onset"][str(W_STAR)]
    by_cue = {}
    for op in channel["operating_points"]:
        if int(op["w"]) == W_STAR:
            by_cue.setdefault(op["cue"], []).append(op)
    ops, log = [], []
    for cue, rows in sorted(by_cue.items()):
        c = max((r.get("c") or 0.0) for r in rows)
        if c >= CUE_C_MAX:  # cost rule: excluded before θ* is chosen
            log.append(dict(cue=cue, n_candidates=len(rows), theta=None, q_in=None, q_out=None, a_G=None, J=None, c=c,
                            excluded=f"c = {c:.2f} ≥ {CUE_C_MAX:g} (cost rule, Thm G3)", J_unconstrained=None, binding=None))
            continue
        s = theta_star(rows, rho5)
        free = max(rows, key=lambda r: r["q_in"] - r["q_out"])  # Youden without the a_G constraint
        log.append(dict(cue=cue, n_candidates=len(rows), theta=None if s is None else s.get("theta"),
                        q_in=None if s is None else s["q_in"], q_out=None if s is None else s["q_out"],
                        a_G=None if s is None else s["a_G_star"], J=None if s is None else s["J_star"], c=c, excluded=None,
                        J_unconstrained=float(free["q_in"] - free["q_out"]),
                        binding=bool(s is None or free["theta"] != s["theta"])))
        if s is not None:
            ops.append(s)
    return ops, log


def h8_rule(r_levels, main, candidates=H8_CANDIDATES, delta=H8_DELTA, max_pairs=H8_MAX_PAIRS):
    """Q2 (fixed, PREREG §2): valid level = candidate with r_main − r ≥ delta. H8 pairs = (main, valid level), lowest r level
    first, at most max_pairs pairs. status: "pairs" | "none_valid" (H8 → descriptive) | "pending" (some candidates still lack r, no level valid yet)."""
    r0 = r_levels[main]
    gaps = {lv: float(r0 - r_levels[lv]) for lv in candidates if lv in r_levels}
    valid = sorted((lv for lv, g in gaps.items() if g >= delta - 1e-12), key=lambda lv: r_levels[lv])
    missing = [lv for lv in candidates if lv not in r_levels]
    pairs = [(main, lv) for lv in valid[:max_pairs]]
    status = "pairs" if pairs else ("pending" if missing else "none_valid")
    return dict(delta=delta, main=main, r_main=float(r0), gaps=gaps, valid=valid, missing=missing, pairs=[list(p) for p in pairs],
                status=status, max_pairs=max_pairs)


def _levels(channel):
    r_items = sorted(channel["r_levels"].items(), key=lambda kv: -kv[1])
    main = channel.get("main_level") or r_items[0][0]
    if "h8_pairs" in channel:  # hand-set pairs (only for the simulated / test channel)
        return r_items, main, [tuple(pr) for pr in channel["h8_pairs"]], None
    rule = h8_rule(channel["r_levels"], main)
    return r_items, main, [tuple(pr) for pr in rule["pairs"]], rule


def family_confirmatory(c, active):
    """Whether a cell belongs to the confirmatory family under the set of active reduction steps `active`."""
    if not c.get("eligible"):
        return False
    kind, L = c["comparison"], c.get("L")
    if "drop_eps5" in active and kind == "iso_kpi" and c.get("eps") == 0.05:
        return False
    if "drop_L10" in active and L == 10:
        return False
    if kind == "r_pair":
        want = "M+ego" if "H8_pool_ego" in active else "M" if "H8_pool_M" in active else None
        if c.get("pool") != want or ("H8_L3" in active and L != 3):
            return False
    elif c.get("pool") is not None:
        return False
    if "iso_L3" in active and kind == "iso_kpi" and L != 3:
        return False
    if "matched_L3" in active and kind == "matched_cost" and L != 3:
        return False
    return True


def apply_family_rules(cells, fmax=FAMILY_MAX, single_ego=False):
    """Apply REDUCTION_ORDER until the family is ≤ fmax; set the `confirmatory` flag. Returns the per-step log."""
    active = []
    log = [dict(step="start", n=sum(family_confirmatory(c, active) for c in cells))]
    for step, desc in REDUCTION_ORDER:
        if log[-1]["n"] <= fmax:
            break
        if step == "H8_pool_ego" and single_ego:
            continue
        active.append(step)
        log.append(dict(step=step, desc=desc, n=sum(family_confirmatory(c, active) for c in cells)))
    for c in cells:
        c["confirmatory"] = family_confirmatory(c, active)
    # Q7: AFTER the reduction — H8 cells with r_main or r_low ≤ r† (prediction "—") leave the confirmatory family; the reduction is not re-run
    drop = [c for c in cells if c["confirmatory"] and c.get("rdag_ok") is False]
    for c in drop:
        c["confirmatory"] = False
    log.append(dict(step="H8_rdagger", desc="drop H8 cells with r_main or r_low ≤ r† (Q7)", n=log[-1]["n"] - len(drop)))
    return dict(fmax=fmax, active=active, log=log, n_final=log[-1]["n"], over_limit=bool(log[-1]["n"] > fmax))


def is_confirmatory(kpi, n_ev, n_seq, eps=None):
    """Base condition (27/09): latency KPI Lmax ∈ {3,5,10}, ε ∈ {2%,5%} for iso-KPI, ≥ 30 events, ≥ 3 sequences.
    The final `confirmatory` flag is decided by apply_family_rules (adds R, detector level, reduction)."""
    ok_kpi = str(kpi) in CONF_KPIS and (eps is None or eps in CONF_EPS)
    return bool(ok_kpi and n_ev >= 30 and n_seq >= 3)


def build(channel, e3, dataset_label="UAVDT", m_list=(0.0,), ego_by_seq=None, select=True, fmax=FAMILY_MAX, info=None):
    """Generate all cells (confirmatory + descriptive). select=True: one θ* per cue by B1. ego_by_seq: {seq: ego} to count events by ego
    (absent → every ego class uses all events, recorded as ego_events_split=False). info (dict, optional) receives the θ*/reduction log."""
    assert channel.get("split") == "train", "L8: the channel must be estimated on TRAIN"
    rho = {int(k): v for k, v in channel["rho_onset"].items()}
    ops, sel_log = select_operating_points(channel) if select else (channel["operating_points"], [])
    r_items, main, pairs, h8 = _levels(channel)
    rmap = dict(r_items)
    pair_set = set(pairs)
    egos = sorted({k for op in ops for k in op["q_b"]})
    if len(egos) > 1 and "all" in egos:
        egos.remove("all")
    ego_by_seq = ego_by_seq or {}
    e3 = e3.copy()
    e3["ego"] = e3.seq.map(ego_by_seq).fillna("unknown") if ego_by_seq else "all"
    strata = [(eg, mb, None) for eg in egos for mb in M_BINS] + [(eg, "all", "M") for eg in egos]
    if len(egos) > 1:
        strata.append(("all", "all", "M+ego"))
    h8_levels = [(lv, rmap[lv]) for lv, _ in r_items if any(lv in pr for pr in pairs)]
    cells, rdag = [], {}
    for op in ops:
        w = int(op["w"])
        rho_w = rho.get(w)
        c = op.get("c", 0.0)
        for ego, mb, pool in strata:
            sub = e3 if (ego == "all" or not ego_by_seq) else e3[e3.ego == ego]
            if mb != "all":
                sub = sub[sub.M_bin == mb]
            D = sub.D.values
            n_ev, n_seq = int(len(D)), int(sub.seq.nunique())
            if n_ev == 0:
                continue
            q_b = op["q_b"].get(ego, op["q_b"].get("all", float(np.mean(list(op["q_b"].values())))))
            Mrep = M_REP[mb] if mb != "all" else (float(np.median(sub.M_at_birth)) if "M_at_birth" in sub else 13.0)
            q_out = op["q_out"] if op.get("q_o") is None else 1 - (1 - q_b) * (1 - op["q_o"]) ** Mrep
            enough = bool(n_ev >= 30 and n_seq >= 3)
            for m in m_list:
                for R in ([CONF_R] if pool else R_SET):
                    Rs = "inf" if R == math.inf else int(R)
                    base = dict(dataset=dataset_label, m=m, M_bin=mb, ego=ego, pool=pool, cue=op["cue"], theta=op.get("theta"), w=w, R=Rs,
                                q_in=op["q_in"], q_out_eff=q_out, c=c, n_events_train=n_ev, n_seq_train=n_seq, mode=MODE,
                                ego_events_split=bool(ego_by_seq))
                    dl = {}
                    for rlevel, r in (h8_levels if pool else r_items):
                        for kpi in (KPIS if not pool else (3, 5, 10)):
                            dlt, a, mP, mG = predict_delta(D, kpi, w, R, op["q_in"], q_out, c, rho_w, r)
                            dl[(rlevel, kpi)] = dlt
                            if pool:
                                continue
                            alt = {}
                            if "D_alt" in sub and str(kpi) in CONF_KPIS and R == CONF_R and rlevel == main:
                                # appendix: onset_alt = earliest frame b−5…b−1 with a matching detection → KPI window longer by `shift`
                                da, _, mPa, mGa = predict_delta(sub.D_alt.values, kpi, w, R, op["q_in"], q_out, c, rho_w, r)
                                alt = dict(delta_pred_onset_alt=da, miss_P_pred_onset_alt=mPa, miss_G_pred_onset_alt=mGa)
                            cells.append(dict(base, **alt, id=cell_id(dataset_label, m, kpi, mb, ego, rlevel, op["cue"], w, R, op.get("theta")),
                                              kpi=str(kpi), L=(kpi if kpi != "miss" else None), r_level=rlevel, r=r, a_cost=a,
                                              miss_P_pred=mP, miss_G_pred=mG, delta_pred=dlt,
                                              sign_pred=("+" if dlt > MARGIN else "<=0"), comparison="matched_cost",
                                              eligible=bool(is_confirmatory(kpi, n_ev, n_seq) and R == CONF_R and rlevel == main),
                                              hypothesis=("H1" if kpi == "miss" else "H3/H5" if str(kpi) in CONF_KPIS else "H3-desc")))
                        if pool:
                            continue
                        # iso-KPI (H2/H6): gate feasible (miss_G ≤ ε) and cheaper than periodic at the same ε
                        for Lm in (3, 5, 10, 30):
                            T = np.minimum(D, Lm + 1)
                            a_G = min(a_gate(rho_w, op["q_in"], q_out, R) + c, 1.0)
                            q_bg = q_out if MODE == "asparse" else rho_w * op["q_in"] + (1 - rho_w) * q_out
                            mG = float(np.mean([miss_gate(int(t), w, R, op["q_in"], q_bg, r) for t in T]))
                            for eps in ISO_EPS:
                                S = s_star_bisect(T, r, eps)
                                a_P = (1.0 / S) if S else math.inf
                                cheaper = bool(mG <= eps and a_G < a_P)
                                cells.append(dict(base, id=cell_id(dataset_label, m, f"iso_L{Lm}_eps{eps:g}", mb, ego, rlevel, op["cue"], w, R,
                                                                   op.get("theta")),
                                                  kpi=f"iso_L{Lm}", L=Lm, eps=eps, r_level=rlevel, r=r, a_cost=a_G, a_P_iso=a_P, miss_G_pred=mG,
                                                  sign_pred=("+" if cheaper else "<=0"), comparison="iso_kpi",
                                                  eligible=bool(is_confirmatory(Lm, n_ev, n_seq, eps) and R == CONF_R and rlevel == main),
                                                  hypothesis=("H6" if Lm == 30 else "H2" if eps in CONF_EPS else "H2-eps1-appendix")))
                    # H8: Δ(latency) increases as r decreases (Remark G2′) — pairs of detector levels (higher r level first)
                    lv = h8_levels if pool else r_items
                    for (hi_l, hi_r), (lo_l, lo_r) in [(lv[i], lv[j]) for i in range(len(lv)) for j in range(i + 1, len(lv))]:
                        in_fam = (hi_l, lo_l) in pair_set or (lo_l, hi_l) in pair_set
                        if pool and not in_fam:
                            continue
                        for kpi in (3, 5, 10):
                            d = dl[(lo_l, kpi)] - dl[(hi_l, kpi)]
                            rd = None
                            if in_fam and R == CONF_R:  # Q7: r† of the configuration (cue, θ*, stratum, L) — the condition of Remark G2′
                                key = (op["cue"], ego, mb, pool, kpi)
                                if key not in rdag:
                                    rdag[key] = r_dagger(D, kpi, w, R, op["q_in"], q_out, c, rho_w)
                                rd = rdag[key]
                            ok = None if rd is None else bool(hi_r > rd and lo_r > rd)
                            cells.append(dict(base, id=cell_id(dataset_label, m, f"H8_L{kpi}", mb, ego, f"{hi_l}>{lo_l}", op["cue"], w, R,
                                                               op.get("theta")),
                                              kpi=f"H8_L{kpi}", L=kpi, r_level=f"{hi_l}>{lo_l}", r_hi=hi_r, r_lo=lo_r, ddelta_pred=d,
                                              r_dagger=rd, rdag_ok=ok,
                                              sign_pred=("—" if ok is False else "+" if d > MARGIN else "<=0"), comparison="r_pair",
                                              eligible=bool(enough and in_fam and R == CONF_R), hypothesis="H8"))
    fam = apply_family_rules(cells, fmax, single_ego=len(egos) <= 1)
    if info is not None:
        info.update(theta_star=sel_log, family=fam, main_level=main, h8_pairs=[list(pr) for pr in pairs], h8_rule=h8, egos=egos,
                    ego_events_split=bool(ego_by_seq), conf_R=CONF_R, w_star=W_STAR, a_max=A_MAX)
    return cells


def write_md(cells, channel, path, info=None):
    info = info or {}
    df = pd.DataFrame(cells)
    conf = df[df.confirmatory]
    L = ["# PREREG_28 — generated automatically (NOT yet frozen)", "",
         f"*Generated by `code/p2/p2_prereg_build.py` — {dt.datetime.now():%Y-%m-%d %H:%M}. Channel: split={channel['split']}, "
         f"simulated={channel.get('simulated')}. NO hash/tag: the freeze (sha256 + git tag) is the author's decision, after the channel has been measured on real TRAIN data.*", "",
         f"Formulas: THEORY_28 §5–§6, background-frame mode = {MODE}. Family rules + θ* + rejection criteria: PREREG_28_DRAFT.md §2, §4 "
         "(decision of 01-10-2026: PREREG_28_DRAFT.md §Decision).", ""]
    if not channel.get("simulated"):
        L += real_sections(channel, info, df)
    if info.get("theta_star"):
        L += [f"## θ* (B1: argmax q_in − q_out at w = {info['w_star']}, a_G(R = {info['conf_R']}) ≤ {info['a_max']}; ties → smaller a_G)", "",
              "| cue | number of candidate θ | θ* | q_in | q_out | J | a_G | c | J unconstrained | a_G constraint binding | excluded |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda x, d=4: "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))  # noqa: E731
        for s in info["theta_star"]:
            bd = "—" if s.get("binding") is None else ("yes" if s["binding"] else "no")
            L.append(f"| {s['cue']} | {s['n_candidates']} | {f(s['theta'])} | {f(s['q_in'])} | {f(s['q_out'])} | {f(s['J'])} | {f(s['a_G'])} | "
                     f"{f(s.get('c'), 3)} | {f(s.get('J_unconstrained'))} | {bd} | {s.get('excluded') or '—'} |")
        L.append("")
    if info.get("family"):
        fam = info["family"]
        L += [f"## Confirmatory family: {fam['n_final']} cells (limit {fam['fmax']}{' — STILL OVER' if fam['over_limit'] else ''})", "",
              f"Main detector: {info['main_level']}; H8 pairs: {', '.join('>'.join(pr) for pr in info['h8_pairs']) or '— (' + ((info.get('h8_rule') or {}).get('status') or '') + ')'}; R = {info['conf_R']}; "
              f"ego: {', '.join(info['egos'])} (events split by ego: {'yes' if info['ego_events_split'] else 'NO — no ego labels yet'}).", "",
              "| step | description | cells after step |", "|---|---|---|"]
        for s in fam["log"]:
            L.append(f"| {s['step']} | {s.get('desc', '—')} | {s['n']} |")
        L.append("")
    L += [f"- Total cells (including descriptive): {len(df)}; confirmatory cells: {len(conf)}; predicted gate wins (+) in the family: {int((conf.sign_pred == '+').sum())}.",
          f"- By hypothesis (confirmatory cells): " + ", ".join(f"{h}: {int(n)}" for h, n in conf.groupby('hypothesis').size().items()), "",
          "| hypothesis | KPI | ε | M_bin | ego | detector | cue | prediction | predicted Δ | n events / sequences (TRAIN) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in conf.sort_values(["hypothesis", "cue", "ego", "M_bin", "kpi"]).itertuples(index=False):
        d = getattr(x, "delta_pred", None)
        d = x.ddelta_pred if x.comparison == "r_pair" else d
        dtxt = "—" if d is None or (isinstance(d, float) and math.isnan(d)) else f"{d:+.4f}"
        eps = getattr(x, "eps", None)
        etxt = "—" if eps is None or (isinstance(eps, float) and math.isnan(eps)) else f"{eps:g}"
        L.append(f"| {x.hypothesis} | {x.kpi} | {etxt} | {x.M_bin} | {x.ego} | {x.r_level} | {x.cue} | {x.sign_pred} | {dtxt} | "
                 f"{x.n_events_train} / {x.n_seq_train} |")
    L += ["", "Full list (including descriptive cells) + predicted Δ: prereg_cells.json (same results folder)."]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def _j(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pc(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %"


def real_sections(channel, info, df):
    """§0–§6 of the PREREG generated from json. No hand-typed number: every number comes from the channel / audit / hover / parse / recall / bench json."""
    meta = (_j(P0 / "parse_uavdt.json") or {}).get("seq_meta", {})
    au = _j(P0 / "audit_prebirth_train.json")
    hv = (_j(P0 / "hover_threshold.json") or {}).get("by_dataset", {}).get("UAVDT")
    rec = _j(ROOT / "results" / "p2" / "detector_recall_train.json") or {}
    bc = _j(ROOT / "results" / "p2" / "bench_real" / "bench_c_real.json")
    h8 = info.get("h8_rule")
    sm = rec.get("score_min_main")
    L = [f"## §0 Channel status: v{channel.get('version', 1)} — r at score ≥ {sm}; E3: {channel.get('e3_filter')}; "
         f"{channel.get('n_e3_train')} TRAIN E3 events (main VISIBLE, before the birth-window cut). "
         "Channel version v1 (score 0.05): results/p2/channel_train_score005.json (appendix).", ""]
    # §1
    L += ["## §1 Data (fixed rules, also applied to TEST when it is opened)", ""]
    if "M0207" in meta and "M0901" in meta:
        m7, m9 = meta["M0207"], meta["M0901"]
        L += [f"- M0207: {m7['n_img']} images but GT only up to frame {m7['gt_max_frame']} → only frames ≤ {m7['n_frames']} are used (last GT frame); "
              "frames outside the GT have no labels, they are not \"0 vehicles\".",
              f"- M0901: actual image {m9['W']} × {m9['H']} (max GT x+w {m9['gt_extent'][0]}) → border band computed with width {m9['W']}; "
              "every other sequence uses the size read from the image.",
              "- E3 = full premise-check definition (VISIBLE: occlusion ≠ 2 and out_of_view ≠ 2), **no event is excluded**; "
              "the pre-onset frame audit is descriptive only (§5).", ""]
    # §2
    others = [k for k in rec.get("r_levels_by_score", {}) if float(k) != sm]
    L += ["## §2 Fixed rules (before the freeze)", "",
          f"- **\"Detection\" score threshold**: main = {sm} (Ultralytics predict default, operating point); {', '.join(others)} = descriptive appendix. "
          "Cue tiny_det keeps its own θ* (a threshold on the cue's score, not the detector threshold)."]
    exc = [s for s in info.get("theta_star", []) if s.get("excluded")]
    L.append(f"- **Cost rule**: a cue with c ≥ {CUE_C_MAX:g} is excluded before θ* is chosen (Thm G3: c ≥ 1 ⇒ the gate cannot be cheaper than periodic). "
             + ("Excluded: " + "; ".join(f"{s['cue']} ({s['excluded']})" for s in exc) + "." if exc else "No cue was excluded."))
    L.append(f"- **\"Prediction\" column** (matched cost, H3/H5): \"+\" iff Δ_pred = miss_P − miss_G > δ_min, **δ_min = {MARGIN:g}** (absolute, "
             "in units of miss rate); otherwise \"≤0\". H8: \"+\" iff ΔΔ_pred = Δ_pred(low r) − Δ_pred(main r) > δ_min. "
             "Iso-KPI (H2): \"+\" iff miss_G ≤ ε and a_G < a_P(ε).")
    conf = df[df.confirmatory] if "confirmatory" in df else df.iloc[:0]
    for kind, col, lab in (("matched_cost", "delta_pred", "Δ_pred (H3/H5, confirmatory family)"),
                           ("r_pair", "ddelta_pred", "ΔΔ_pred (H8, all R = 30 cells including descriptive)")):
        sub = conf[conf.comparison == kind] if kind == "matched_cost" else df[(df.comparison == kind) & (df.R.astype(str) == str(CONF_R))]
        if len(sub):
            L.append(f"  - {lab}: largest {sub[col].max():+.4f}, smallest {sub[col].min():+.4f}; \"+\" cells: {int((sub.sign_pred == '+').sum())}/{len(sub)}.")
    if h8:
        L += [f"- **H8 (Q2)**: a low-recall level is valid when r_main − r_low ≥ {h8['delta']:g} (score {sm}, TRAIN, point estimate, IoU {rec.get('iou')}). "
              f"Candidates: {', '.join(H8_CANDIDATES)}. H8 pair = ({h8['main']}, the valid level with the lowest r), at most {h8['max_pairs']} pairs. "
              "No valid level → H8 leaves the confirmatory family (descriptive). No additional detector is trained.", "",
              "| level | r (main score) | 95 % CI | r_main − r | valid |", "|---|---|---|---|---|"]
        lv, key = rec.get("levels", {}), f"score>={sm}"
        for name in [h8["main"]] + H8_CANDIDATES:
            if name in lv:
                x, g = lv[name][key], h8["gaps"].get(name)
                ok = "main" if name == h8["main"] else ("yes" if name in h8["valid"] else "no")
                L.append(f"| {name} | {x['r']:.4f} | [{x['ci'][0]:.4f}; {x['ci'][1]:.4f}] | {'—' if g is None else f'{g:.4f}'} | {ok} |")
            else:
                L.append(f"| {name} | no dump yet | — | — | pending |")
        concl = {"pairs": f"pair(s) {', '.join('>'.join(p) for p in h8['pairs'])} enter the confirmatory family.",
                 "none_valid": "no valid level → H8 leaves the confirmatory family (descriptive only).",
                 "pending": f"no valid level yet; **H8 waits for {', '.join(h8['missing'])}** — rebuild when r is available."}[h8["status"]]
        L += ["", "**H8 conclusion:** " + concl, ""]
    rd = df[(df.comparison == "r_pair") & df.eligible & df.r_dagger.notna()] if "r_dagger" in df else df.iloc[:0]
    if len(rd):
        rd = rd[rd.pool.isna()] if rd.pool.isna().any() else rd
        n_bad = int((rd.rdag_ok == False).sum())  # noqa: E712
        L += [f"- **r† for H8 (Q7)**: r† = argmax_r Δ_pred(r) on [0, 1] for each configuration (cue, θ*, ego × M stratum, L), with the same "
              "prediction model as the cell (Remark G2′: Δ concave, Δ(0) = 0 ⇒ Δ non-increasing on [r†, 1]). An H8 cell is kept only when r_main > r† and r_low > r†; otherwise "
              "its prediction is \"—\" and it leaves the confirmatory family. r† = 0 means that Δ_pred(r) is non-increasing on all of [0, 1].",
              f"  - r_main = {rd.r_hi.iloc[0]:.3f}, r_low = {rd.r_lo.iloc[0]:.3f}; largest r† = {rd.r_dagger.max():.3f}; "
              f"H8 cells in violation: {n_bad}/{len(rd)} (H8 cells with sufficient sample size, including L = 10 already removed by the reduction).", "",
              "| cue | ego | M_bin | L | r† | r_main > r† and r_low > r† |", "|---|---|---|---|---|---|"]
        for x in rd.sort_values(["cue", "ego", "M_bin", "L"]).itertuples(index=False):
            L.append(f"| {x.cue} | {x.ego} | {x.M_bin} | {int(x.L)} | {x.r_dagger:.3f} | {'yes' if x.rdag_ok else '**no** → —'} |")
        L.append("")
    L += ["- **Three-level scoring rule (scoring rule of 01-10-2026, replaces DRAFT §4 \"Scoring\")** — 95 % CI = paired bootstrap by sequence, B = 1000, seed 42:",
          f"  - prediction \"+\": CORRECT iff CI_lower(Δ̂) > 0; WRONG iff CI_upper ≤ 0; otherwise INCONCLUSIVE.",
          f"  - prediction \"≤0\": CORRECT iff CI_upper < δ_min ({MARGIN:g}); WRONG iff CI_lower > δ_min; otherwise INCONCLUSIVE.",
          "  - H8: the same rule applied to ΔΔ̂. Iso-KPI (H2): CORRECT/WRONG by \"gate cheaper at equal KPI\"; INCONCLUSIVE when the CI of (a_G − a_P(ε)) contains 0.",
          "  - Rejection criteria (i): < 80 % of decided cells are correct; (ii) q_o* outside the predicted CI in ≥ 2/3 of the M groups; (iii) H8 wrong in ≥ 50 % of the decided H8 cells.",
          "  - **Power criterion P**: > 50 % of the confirmatory-family cells INCONCLUSIVE → conclusion of the paper = \"untestable\" (neither confirmed nor rejected); "
          "report the three-level shares by H2 / H3–H5 / H8. Holm for reporting only. Code: `code/p2/p2_prereg_score.py`.", ""]
    # §3
    if hv:
        gm, gp, thr = hv["gmm2"], hv["largest_gap"], hv["proposed_threshold_px"]
        eg = P0 / "egomotion_seq.parquet"
        L += ["## §3 Hovering threshold (ego-motion)", "",
              "- Variable: shift of the image centre through the homography between adjacent frames (ORB + RANSAC), **median per sequence**, px/frame; "
              "model on the **log10** of the variable. TRAIN sequences only.",
              f"- Main method: 2-component GMM (EM, seed 42) on log10 → threshold = point where the two (weighted) components are equal: "
              f"**{thr:.2f} px/frame**; modes {gm['mu_px'][0]:.3f} / {gm['mu_px'][1]:.3f} px, Ashman D = {gm['ashman_D']:.2f} (> 2 ⇒ bimodal) → "
              f"**{hv['n_hover_at_proposed']} hovering / {hv['n_seq'] - hv['n_hover_at_proposed']} moving** sequences.",
              f"- Also tried: largest gap between two consecutive values (≥ 3 sequences on each side): gap {gp['gap_log10']:.2f} log10 (< 0.3) at {gp['threshold_px']:.3f} px "
              f"({gp['n_below']}/{gp['n_above']} sequences) → **not bimodal by gap, not used**.",
              "- Threshold sensitivity ±25 % = descriptive appendix (not in the confirmatory family):"]
        if eg.exists():
            e = pd.read_parquet(eg)
            v = e[e.dataset == "UAVDT"].shift_px_median.values
            for fct in (0.75, 1.0, 1.25):
                L.append(f"  - threshold × {fct:g} = {thr * fct:.2f} px → {int((v < thr * fct).sum())} hovering / {int((v >= thr * fct).sum())} moving.")
        L.append("")
    # §4
    if bc:
        ss = [x for x in channel.get("det_ms_sessions", []) if x.get("det_ms")]
        den = bc["t_ms"]["yolo26s_1024/GPU"]
        L += ["## §4 Cue cost c", "",
              f"- c = t_cue / t_det, **numerator and denominator from the same measurement session** (bench_c_real.json: {bc['n_pairs']} real TRAIN frame pairs, {bc['n_seqs']} sequences, "
              f"{bc['repeats']} repeats, median): denominator yolo26s@1024 iGPU (Ultralytics predict) = **{den['median']:.1f} ms** "
              f"(runs: {', '.join(f'{x:.1f}' for x in den['runs'])} ms). OpenCV cues measured on **1 thread**; tiny_det = yolo26n@320 CPU."]
        if ss:
            L.append(f"- Range of the yolo26s@1024 iGPU denominator over {len(ss)} sessions: **{min(x['det_ms'] for x in ss):.1f}–{max(x['det_ms'] for x in ss):.1f} ms** ("
                     + "; ".join(f"{x['session']}: {x['det_ms']:.1f}" for x in ss) + "). Range reported only; c uses the session of its numerator.")
        L += ["- c by cue (median): " + "; ".join(f"{k.split('/')[0]} {v['c_median']:.3f}" for k, v in bc["c"].items()
                                                     if k.endswith("/1thr") or k == "tiny_det_yolo26n_320/CPU") + ".", ""]
    # §5
    if au:
        tm, ru = au["table_main"], au["rule"]
        L += ["## §5 Pre-onset frame audit — DESCRIPTIVE ONLY, NO event excluded (fixed rule, applied to TEST after the freeze)", "",
              f"- For each E3 event: b = onset frame (first VISIBLE frame); GT box of the track at frame b; dump {au['dump']} (score ≥ {ru['score_min']}) "
              f"at the {ru['k_pre']} frames b−{ru['k_pre']}…b−1; match = IoU ≥ {ru['iou_min']} with the GT box of frame b. b−{ru['k_pre']} < first frame → censored-start; "
              f"≤ {ru['k_late'] - 1}/{ru['k_pre']} matches → true-birth. With ≥ {ru['k_late']}/{ru['k_pre']} matches: "
              f"**partial-entry** = border and (box of frame b within ≤ {ru['edge_px']} px of the real image edge, or the track has GT in b−{ru['k_pre']}…b−1 with out_of_view = 2); "
              "**visibility-transition** = the track has GT in those frames with occlusion = 2 (or out_of_view = 2 when interior); "
              "**annotation-late** (TRUE late labelling) = no GT row of the track in those frames; otherwise → true-birth.",
              "- **No event is excluded** (decision of 01-10-2026). If TRUE annotation-late > 20 % of interior events on TRAIN → record a limitation in §6, still no exclusion.", "",
              "| TRAIN, main E3 VISIBLE | partial-entry | visibility-transition | annotation-late | true-birth | censored-start | n | % annotation-late |",
              "|---|---|---|---|---|---|---|---|"]
        for t in ("border", "interior", "all"):
            r = tm[t]
            L.append(f"| {t} | {r['partial-entry']} | {r['visibility-transition']} | {r['annotation-late']} | {r['true-birth']} | "
                     f"{r['censored-start']} | {r['n']} | {pc(r['share_annotation_late'])} |")
        t5 = au.get("table_edge5")
        if t5:
            L += ["", f"Edge-threshold sensitivity (descriptive only): partial-entry when within ≤ 5 px of the edge instead of ≤ {ru['edge_px']} px:", "",
                  "| TRAIN, edge ≤ 5 px | partial-entry | visibility-transition | annotation-late | true-birth | censored-start | n | % annotation-late |",
                  "|---|---|---|---|---|---|---|---|"]
            for t in ("border", "interior", "all"):
                r = t5[t]
                L.append(f"| {t} | {r['partial-entry']} | {r['visibility-transition']} | {r['annotation-late']} | {r['true-birth']} | "
                         f"{r['censored-start']} | {r['n']} | {pc(r['share_annotation_late'])} |")
        pl = au.get("placebo") or {}
        L += ["", f"- Placebo (same-size box placed at random in frame {pl.get('frame')}, seed {pl.get('seed')}): match {pc(pl.get('hit_rate'))} "
              f"({pl.get('n')} events) ⇒ the matches are real objects, not an effect of box density."]
        vc = au.get("visual_check")
        if vc:
            L.append(f"- Secondary check ({vc['kind']}): 5-class label agreement {vc['n_agree']}/{vc['n_evaluable']} = {pc(vc['agreement'])}; "
                     f"binary \"vehicle already seen before onset\" {vc['n_agree_binary']}/{vc['n_evaluable']} = {pc(vc['agreement_binary'])}. Disagreements: "
                     + ", ".join(f"{d['audit_id']} ({d['e3_type']}, automatic {d['label']} {d['n_match']:.0f}/{ru['k_pre']}, visual {d['visual']})"
                                 for d in vc["disagreements"])
                     + " — automatic labels not changed. Details: AUDIT_SHORT_E3.md.")
        L.append("")
    # §6
    ts = [s for s in info.get("theta_star", []) if not s.get("excluded") and s.get("theta") is not None]
    plus = conf[conf.sign_pred == "+"]
    L += ["## §6 What was known on TRAIN before the freeze (TRAIN observations — TEST NOT YET OPENED)", ""]
    if ts:
        L += [f"- Weak onset channel: J = q_in − q_out at θ* ≤ {max(s['J'] for s in ts):.3f} for every cue ("
              + ", ".join(f"{s['cue']} {s['J']:.3f}" for s in ts) + ").",
              f"- The constraint a_G ≤ {A_MAX:g} binds θ* (θ* ≠ unconstrained argmax J) for: "
              + (", ".join(f"{s['cue']} (a_G = {s['a_G']:.3f})" for s in ts if s.get("binding")) or "no cue") + "."]
    if len(plus):
        L.append(f"- A gate win (\"+\") is predicted only in {len(plus)}/{len(conf)} confirmatory-family cells: "
                 + "; ".join(sorted({f"{x.hypothesis} {x.cue} × {x.ego} × M {x.M_bin} × {x.kpi}" for x in plus.itertuples()})) + ".")
    else:
        L.append(f"- None of the {len(conf)} confirmatory-family cells predicts a gate win (\"+\").")
    if au and au.get("limitation_flag_gt_20pct_interior"):
        L.append(f"- **Data limitation (no event excluded)**: {pc(au['interior_share_annotation_late'])} of the interior E3 events (TRAIN) are TRUE annotation-late "
                 "(> 20 %): the detector already saw the vehicle in ≥ 3/5 frames before onset while the track had no GT row; border: "
                 f"{pc(au['table_main']['border']['share_annotation_late'])}. The GT onset of these events may be later than the moment the vehicle really appears "
                 "→ see the onset_alt appendix.")
    L += ["- **The version of the morning of 01-10-2026 (filtering annotation-late, removing 82 % of TRAIN E3) was WITHDRAWN because its audit rule was wrong** "
          "(it counted vehicles entering partly visible from the edge, and tracks that already had GT with occlusion/out_of_view = 2 — exactly the "
          "premise-check onset definition — as \"late labelling\"); **no number from that version is used**.",
          "- Everything above is a TRAIN observation used to build the predictions; TEST has not been opened.", ""]
    if "delta_pred_onset_alt" in conf:
        mc = conf[(conf.comparison == "matched_cost") & conf.delta_pred_onset_alt.notna()]
        if len(mc):
            sh = au.get("onset_alt", {}) if au else {}
            L += ["## Appendix — onset sensitivity (descriptive, not in the confirmatory family)", "",
                  f"onset_alt = earliest frame in b−5…b−1 with a matching detection (none → b). TRAIN: {sh.get('n_shifted')} events shifted earlier, "
                  f"by {sh.get('shift_mean', float('nan')):.2f} frames on average. Matched-cost predictions (H3/H5) in the confirmatory cells, GT onset vs onset_alt "
                  "(KPI window T = min(D + shift, L + 1)):", "",
                  "| cue | ego | M_bin | L | Δ_pred GT onset | Δ_pred onset_alt | change | prediction GT → alt |", "|---|---|---|---|---|---|---|---|"]
            for x in mc.sort_values(["cue", "ego", "M_bin", "L"]).itertuples(index=False):
                s_alt = "+" if x.delta_pred_onset_alt > MARGIN else "<=0"
                L.append(f"| {x.cue} | {x.ego} | {x.M_bin} | {int(x.L)} | {x.delta_pred:+.4f} | {x.delta_pred_onset_alt:+.4f} | "
                         f"{x.delta_pred_onset_alt - x.delta_pred:+.4f} | {x.sign_pred} → {s_alt} |")
            L.append("")
    return L


def ego_labels(dataset="uavdt"):
    """{seq: 'hovering'|'moving'} by the threshold PROPOSED FROM THE DISTRIBUTION (results/p0/hover_threshold.json, same rule as p2_estimate_channel);
    {} if absent / unimodal. An earlier version read the `ego` column of egomotion_seq.parquet (provisional threshold 1.0 px → 24/6 sequences) — wrong."""
    eg, ht = P0 / "egomotion_seq.parquet", P0 / "hover_threshold.json"
    if not eg.exists() or not ht.exists():
        return {}
    thr = json.loads(ht.read_text(encoding="utf-8")).get("by_dataset", {}).get(dataset.upper(), {}).get("proposed_threshold_px")
    if thr is None:
        return {}
    e = pd.read_parquet(eg)
    e = e[e.dataset.str.lower() == dataset] if "dataset" in e else e
    return dict(zip(e.seq, np.where(e.shift_px_median < thr, "hovering", "moving")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default=str(ROOT / "results" / "p2" / "channel_train.json"))
    ap.add_argument("--out-md", default=str(ROOT / "PREREG_28.md"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "p2" / "prereg_cells.json"))
    ap.add_argument("--mode", default="meanfield", choices=["meanfield", "asparse"])
    a = ap.parse_args()
    global MODE
    MODE = a.mode
    channel = json.loads(Path(a.channel).read_text(encoding="utf-8"))
    info = {}
    cells = build(channel, train_events(), ego_by_seq=ego_labels(), info=info)
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(dict(channel_source=a.channel, simulated=channel.get("simulated"), n=len(cells), info=info, cells=cells),
                                           indent=1, default=float), encoding="utf-8")
    write_md(cells, channel, a.out_md, info)
    print("cells", len(cells), "confirmatory", info["family"]["n_final"], "→", a.out_json, a.out_md)


if __name__ == "__main__":
    main()
