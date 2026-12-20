"""POST HOC analysis — V1 (Table I costs), V2 (cost–miss on the attainable range), V3 (threshold × refresh sweep), V5(i,ii).

All selections (thresholds, refresh, operating points, targets) use TRAIN only; TEST is only evaluated.
Matched cost on TEST: periodic per-event miss is linearly interpolated in cost between neighbouring strides of the
grid (= time-sharing between two periodic schedules), at the gate's realised TEST cost in the same ego timeline (as v1).
CI: bootstrap by sequence of the ego timeline, B = 1000, seed = 42 (p7_lib.boot_W). Win/loss = CI excludes 0.
Outputs (results/p7): v1_table1.csv, v2_cost_miss.csv, v2_isomiss.csv, v2_fig_<stratum>.png/pdf, v3_sweep.csv,
  v3_selected.csv, v5_counts.json.
"""
import json
import math

import numpy as np
import pandas as pd

from p7_lib import CACHE, CUES, FROZEN, LOW, MAIN, OUT, POST_HOC, boot_W, ci, cue_scores, jdump, load_split, onset_mask, stratum
from p2_engine import onset_frames  # noqa: E402

LEVELS = (MAIN, LOW)
LS = (3, 5)
STRATA = [("hovering", "1-5"), ("hovering", "6-20"), ("hovering", ">20"), ("moving", "1-5"), ("moving", "6-20"), ("moving", ">20")]
PREREG_STRATA = [("hovering", "6-20"), ("hovering", ">20"), ("moving", "6-20")]
MARGIN = 0.05            # attainable target: eps_TRAIN = floor_TRAIN + 0.05 (absolute), fixed before looking at TEST
BUDGETS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
A_MAX = 0.25             # v1 budget, reused for V3 selection


def load(split, eg):
    cfg = pd.read_parquet(CACHE / f"cfg_{split}_{eg}.parquet")
    ev = pd.read_parquet(CACHE / f"ev_{split}_{eg}.parquet")
    z = np.load(CACHE / f"arr_{split}_{eg}.npz")
    return cfg, ev, {k: z[k] for k in z.files}


class Strat:
    """one (split, ego) timeline; helper for per-stratum (M_bin) selections."""

    def __init__(self, split, eg):
        self.cfg, self.ev, self.z = load(split, eg)
        self.nseq = len(self.z["seqs"])
        self.W = boot_W(self.nseq)
        self.frames = self.z["seq_frames"]
        per = self.cfg[self.cfg.policy == "periodic"].sort_values("cost")
        self.per_idx = per.index.values
        self.per_cost = per.cost.values

    def sel(self, M_bin):
        return (self.ev.M_bin == M_bin).values

    def miss(self, lv, L):
        return self.z[f"miss_{lv}_{L}"]

    def periodic_at(self, lv, L, a):
        """per-event miss of periodic at cost a (time-sharing interpolation between grid strides)."""
        m = self.miss(lv, L)[self.per_idx]
        a = min(max(a, self.per_cost[0]), 1.0)
        j = np.searchsorted(self.per_cost, a)
        if j == 0:
            return m[0]
        if j >= len(self.per_cost):
            return m[-1]
        c0, c1 = self.per_cost[j - 1], self.per_cost[j]
        t = (a - c0) / (c1 - c0)
        return (1 - t) * m[j - 1] + t * m[j]

    def cost_boot(self, i):
        """(B,) bootstrap of the realised cost of config i (activation by sequence + c)."""
        act = self.z["act_seq"][i]
        return (self.W @ act) / (self.W @ self.frames) + self.cfg.c.values[i]

    def mean_boot(self, v, sel):
        sidx = self.z["seq_idx"][sel]
        s = np.bincount(sidx, weights=v[sel], minlength=self.nseq)
        n = np.bincount(sidx, minlength=self.nseq).astype(float)
        return float(s.sum() / max(n.sum(), 1e-12)), (self.W @ s) / np.maximum(self.W @ n, 1e-12)


def pooled_cost(split, mask_fn):
    """frames-weighted realised cost over both ego timelines for configs selected by mask_fn(cfg)."""
    tot, fr = 0.0, 0.0
    out = {}
    for eg in ("hovering", "moving"):
        cfg, _, z = load(split, eg)
        i = np.flatnonzero(mask_fn(cfg))[0]
        out[eg] = float(cfg.cost[i])
        tot += z["act_seq"][i].sum()
        fr += z["seq_frames"].sum()
        c = cfg.c[i]
    out["pooled"] = float(tot / fr + c)
    return out


# ------------------------------------------------------------------ V1
def v1():
    pc = json.loads((OUT.parents[1] / "results" / "p2" / "prereg_cells.json").read_text(encoding="utf-8"))
    rho5 = None
    ch = json.loads((OUT.parents[1] / "results" / "p2" / "channel_train.json").read_text(encoding="utf-8"))
    rho5 = ch["rho_onset"]["5"]
    from theory_checks import a_gate
    rows = []
    cells = [c for c in pc["cells"] if c["confirmatory"]]
    for cue in CUES:
        cl = next(c for c in cells if c["cue"] == cue)
        op = [o for o in ch["operating_points"] if o["cue"] == cue and int(o["w"]) == 5 and abs(o["theta"] - FROZEN[cue]["theta"]) < 1e-12][0]
        c = FROZEN[cue]["c"]
        ag_model = a_gate(rho5, op["q_in"], op["q_out"], 30)
        r = dict(cue=cue, theta=FROZEN[cue]["theta"], q_in_train=op["q_in"], q_out_train_pooled=op["q_out"], rho5=rho5, c=c,
                 a_gate_model_no_c=ag_model, table1_aG_column=ag_model + c, reviewer_sum_aG_plus_c=ag_model + 2 * c,
                 within_budget_at_selection=bool(ag_model + c <= 0.25 + 1e-12))
        for split in ("train", "test"):
            pcst = pooled_cost(split, lambda d, cue=cue: (d.policy == "gate") & (d.cue == cue) & d.v1 & (d.R == "30"))
            r.update({f"replay_{split}_{k}": v for k, v in pcst.items()})
        r["cell_a_cost_hov"] = next((c2["a_cost"] for c2 in cells if c2["cue"] == cue and c2["ego"] == "hovering"), None)
        r["cell_a_cost_mov"] = next((c2["a_cost"] for c2 in cells if c2["cue"] == cue and c2["ego"] == "moving"), None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v1_table1.csv", index=False)
    return df


# ------------------------------------------------------------------ V2
def v2():
    rows, iso = [], []
    S = {(sp, eg): Strat(sp, eg) for sp in ("train", "test") for eg in ("hovering", "moving")}
    for eg, mb in STRATA:
        tr, te = S[("train", eg)], S[("test", eg)]
        str_, ste = tr.sel(mb), te.sel(mb)
        ntr, nte = int(str_.sum()), int(ste.sum())
        for lv in LEVELS:
            for L in LS:
                # periodic curve (TEST, with CI) + TRAIN
                for sp, st, sl in (("train", tr, str_), ("test", te, ste)):
                    if sl.sum() == 0:
                        continue
                    m = st.miss(lv, L)
                    for i in st.per_idx:
                        pt, bs = st.mean_boot(m[i], sl)
                        lo, hi = ci(bs)
                        rows.append(dict(split=sp, ego=eg, M_bin=mb, level=lv, L=L, policy="periodic", cue="", R="", theta=np.nan,
                                         S=st.cfg.S[i], cost=st.cfg.cost[i], miss=pt, miss_lo=lo, miss_hi=hi, n_events=int(sl.sum()),
                                         n_seq=int(len(np.unique(st.z["seq_idx"][sl])))))
                if ntr == 0 or nte == 0:
                    continue
                mtr, mte = tr.miss(lv, L), te.miss(lv, L)
                floor_tr = float(mtr[tr.per_idx[-1]][str_].mean())
                floor_te, fbs = te.mean_boot(mte[te.per_idx[-1]], ste)
                eps = floor_tr + MARGIN
                # gate frontier per cue: TRAIN-selected config for each budget, evaluated on TEST
                for cue in CUES:
                    gi_tr = np.flatnonzero(((tr.cfg.policy == "gate") & (tr.cfg.cue == cue)).values)
                    for b in BUDGETS:
                        ok = gi_tr[tr.cfg.cost.values[gi_tr] <= b + 1e-12]
                        if not len(ok):
                            continue
                        k = ok[np.argmin(mtr[ok][:, str_].mean(axis=1))]
                        key = (tr.cfg.theta[k], tr.cfg.R[k])
                        kt = np.flatnonzero(((te.cfg.policy == "gate") & (te.cfg.cue == cue) & np.isclose(te.cfg.theta, key[0]) & (te.cfg.R == key[1])).values)[0]
                        aG = float(te.cfg.cost[kt])
                        mP = te.periodic_at(lv, L, aG)
                        mG = mte[kt]
                        sidx = te.z["seq_idx"][ste]
                        d = mP[ste] - mG[ste]
                        sP = np.bincount(sidx, weights=d, minlength=te.nseq)
                        nn = np.bincount(sidx, minlength=te.nseq).astype(float)
                        dbs = (te.W @ sP) / np.maximum(te.W @ nn, 1e-12)
                        gpt, gbs = te.mean_boot(mG, ste)
                        lo, hi = ci(gbs)
                        dlo, dhi = ci(dbs)
                        rows.append(dict(split="test", ego=eg, M_bin=mb, level=lv, L=L, policy="gate_trainsel", cue=cue, R=key[1], theta=key[0],
                                         budget_train=b, cost_train=float(tr.cfg.cost[k]), cost=aG, miss=gpt, miss_lo=lo, miss_hi=hi,
                                         miss_P_matched=float(mP[ste].mean()), delta=float(d.mean()), delta_lo=dlo, delta_hi=dhi,
                                         n_events=nte, n_seq=int(len(np.unique(sidx)))))
                # iso-miss at the TRAIN-set attainable target
                per_ok = [i for i in tr.per_idx if mtr[i][str_].mean() <= eps + 1e-12]
                ip = per_ok[int(np.argmin(tr.cfg.cost.values[per_ok]))]
                Sp = float(tr.cfg.S[ip])
                ipt = te.per_idx[np.argmin(np.abs(te.cfg.S.values[te.per_idx] - Sp))]
                base = dict(ego=eg, M_bin=mb, level=lv, L=L, floor_train=floor_tr, floor_test=floor_te, floor_test_ci=ci(fbs), eps_train=eps,
                            n_events_train=ntr, n_events_test=nte)
                pmiss, pbs = te.mean_boot(mte[ipt], ste)
                iso.append(dict(base, policy="periodic", cue="", S=Sp, theta=np.nan, R="", cost_train=float(tr.cfg.cost[ip]),
                                cost_test=float(te.cfg.cost[ipt]), miss_test=pmiss, miss_test_ci=ci(pbs), meets_eps_test=bool(pmiss <= eps),
                                aP_needed_test=np.nan, cost_saving=np.nan, cost_saving_ci=(np.nan, np.nan)))
                # TEST periodic curve under bootstrap (for a_P at the gate's TEST miss)
                per_m = mte[te.per_idx][:, ste]
                sidx = te.z["seq_idx"][ste]
                nn = np.bincount(sidx, minlength=te.nseq).astype(float)
                curve_bs = np.stack([(te.W @ np.bincount(sidx, weights=row, minlength=te.nseq)) / np.maximum(te.W @ nn, 1e-12) for row in per_m])  # nS × B
                curve_pt = per_m.mean(axis=1)
                act_bs = np.stack([te.cost_boot(i) for i in te.per_idx])  # nS × B
                for cue in CUES:
                    gi = np.flatnonzero(((tr.cfg.policy == "gate") & (tr.cfg.cue == cue)).values)
                    okg = [i for i in gi if mtr[i][str_].mean() <= eps + 1e-12]
                    if not okg:
                        iso.append(dict(base, policy="gate", cue=cue, S=np.nan, theta=np.nan, R="", cost_train=np.nan, cost_test=np.nan,
                                        miss_test=np.nan, miss_test_ci=(np.nan, np.nan), meets_eps_test=False, aP_needed_test=np.nan,
                                        cost_saving=np.nan, cost_saving_ci=(np.nan, np.nan), note="no gate config reaches eps on TRAIN"))
                        continue
                    k = okg[int(np.argmin(tr.cfg.cost.values[okg]))]
                    kt = np.flatnonzero(((te.cfg.policy == "gate") & (te.cfg.cue == cue) & np.isclose(te.cfg.theta, tr.cfg.theta[k]) & (te.cfg.R == tr.cfg.R[k])).values)[0]
                    gmiss, gbs = te.mean_boot(mte[kt], ste)
                    gcost_bs = te.cost_boot(kt)

                    def a_at(curve, act, mtarget):
                        # cheapest periodic cost with miss <= mtarget (curve sorted by increasing cost)
                        okc = np.flatnonzero(curve <= mtarget + 1e-12)
                        return act[okc[0]] if len(okc) else np.inf
                    aP_pt = a_at(curve_pt, te.per_cost, gmiss)
                    sav = np.array([a_at(curve_bs[:, b], act_bs[:, b], gbs[b]) - gcost_bs[b] for b in range(len(gbs))])
                    fin = np.where(np.isfinite(sav), sav, -9.0)
                    iso.append(dict(base, policy="gate", cue=cue, S=np.nan, theta=float(tr.cfg.theta[k]), R=tr.cfg.R[k],
                                    cost_train=float(tr.cfg.cost[k]), cost_test=float(te.cfg.cost[kt]), miss_test=gmiss, miss_test_ci=ci(gbs),
                                    meets_eps_test=bool(gmiss <= eps), aP_needed_test=float(aP_pt), cost_saving=float(aP_pt - te.cfg.cost[kt]),
                                    cost_saving_ci=ci(fin), note=""))
    cm = pd.DataFrame(rows)
    cm.insert(0, "label", POST_HOC)
    cm.to_csv(OUT / "v2_cost_miss.csv", index=False)
    isd = pd.DataFrame(iso)
    isd.insert(0, "label", POST_HOC)
    isd.to_csv(OUT / "v2_isomiss.csv", index=False)
    figs(cm)
    return cm, isd


def figs(cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"border_band": "#1f77b4", "orb_lite_diff": "#d62728", "raw_diff": "#2ca02c", "tiny_det": "#9467bd"}
    for eg, mb in STRATA:
        d = cm[(cm.ego == eg) & (cm.M_bin == mb) & (cm.level == MAIN)]
        if d[(d.split == "test")].empty:
            continue
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
        for ax, L in zip(axs, LS):
            p = d[(d.policy == "periodic") & (d.L == L)]
            for sp, ls in (("train", ":"), ("test", "-")):
                q = p[p.split == sp].sort_values("cost")
                ax.plot(q.cost, q.miss, ls, color="k", lw=1.2, label=f"periodic ({sp.upper()})")
                if sp == "test":
                    ax.fill_between(q.cost, q.miss_lo, q.miss_hi, color="k", alpha=0.12, lw=0)
            for cue, col in cols.items():
                g = d[(d.policy == "gate_trainsel") & (d.L == L) & (d.cue == cue)].sort_values("cost")
                ax.errorbar(g.cost, g.miss, yerr=[g.miss - g.miss_lo, g.miss_hi - g.miss], fmt="o-", ms=3, lw=0.8, color=col, capsize=1.5,
                            label=cue.replace("_", " "))
            ax.set_xscale("log")
            ax.set_xlim(0.03, 1.05)
            ax.set_ylim(0, 1)
            ax.set_xlabel("cost (detector-equivalents / frame)")
            ax.set_title(f"L = {L} frames", fontsize=9)
            ax.grid(alpha=0.3, lw=0.5)
        axs[0].set_ylabel("onset miss (TEST)")
        n = int(d[d.split == "test"].n_events.max())
        fig.suptitle(f"{eg}, M {mb} (TEST n = {n} events) — post hoc", fontsize=9)
        axs[1].legend(fontsize=6, loc="upper right")
        fig.tight_layout()
        tag = f"{eg}_{mb.replace('>', 'gt').replace('-', 'to')}"
        fig.savefig(OUT / f"v2_fig_{tag}.png", dpi=160)
        fig.savefig(OUT / f"v2_fig_{tag}.pdf")
        plt.close(fig)


# ------------------------------------------------------------------ V3
def train_qinout():
    """TRAIN onset separation per gate threshold: q_in = firing rate in [onset, onset+5), q_out outside (pooled TRAIN)."""
    Dtr = load_split("train")
    on = onset_frames("train")
    th = json.loads((CACHE / "thetas.json").read_text(encoding="utf-8"))
    out = {}
    for cue in CUES:
        ins, outs = [], []
        scs = []
        for eg in ("hovering", "moving"):
            tl, _, _ = stratum(Dtr, eg)
            sc, _ = cue_scores(tl, cue, Dtr["n_frames"])
            m = onset_mask(tl, on, 5)
            scs.append((sc, m))
        for t in th[cue]["theta"] + [th[cue]["theta_v1"]]:
            fi = np.concatenate([(sc >= t)[m] for sc, m in scs]).mean()
            fo = np.concatenate([(sc >= t)[~m] for sc, m in scs]).mean()
            out[(cue, round(t, 12))] = (float(fi), float(fo))
    return out


def v3():
    qio = train_qinout()
    S = {(sp, eg): Strat(sp, eg) for sp in ("train", "test") for eg in ("hovering", "moving")}
    rows, selrows = [], []
    for eg, mb in PREREG_STRATA:
        tr, te = S[("train", eg)], S[("test", eg)]
        str_, ste = tr.sel(mb), te.sel(mb)
        sidx = te.z["seq_idx"][ste]
        nn = np.bincount(sidx, minlength=te.nseq).astype(float)
        for lv in LEVELS:
            for L in LS:
                mtr, mte = tr.miss(lv, L), te.miss(lv, L)
                gi_te = np.flatnonzero((te.cfg.policy == "gate").values)
                res = {}
                for kt in gi_te:
                    aG = float(te.cfg.cost[kt])
                    mP = te.periodic_at(lv, L, aG)
                    d = mP[ste] - mte[kt][ste]
                    dbs = (te.W @ np.bincount(sidx, weights=d, minlength=te.nseq)) / np.maximum(te.W @ nn, 1e-12)
                    lo, hi = ci(dbs)
                    cue, th, R = te.cfg.cue[kt], float(te.cfg.theta[kt]), te.cfg.R[kt]
                    kr = np.flatnonzero(((tr.cfg.policy == "gate") & (tr.cfg.cue == cue) & np.isclose(tr.cfg.theta, th) & (tr.cfg.R == R)).values)[0]
                    qi, qo = qio[(cue, round(th, 12))]
                    r = dict(ego=eg, M_bin=mb, level=lv, L=L, cue=cue, theta=th, R=R, fire_rate_train=te.cfg.fire_rate[kt], v1_theta=bool(te.cfg.v1[kt]),
                             q_in_train=qi, q_out_train=qo, J_train=qi - qo, cost_train=float(tr.cfg.cost[kr]),
                             miss_G_train=float(mtr[kr][str_].mean()), cost_test=aG, miss_G_test=float(mte[kt][ste].mean()),
                             miss_P_test=float(mP[ste].mean()), delta=float(d.mean()), lo=lo, hi=hi,
                             outcome=("gate wins" if lo > 0 else "periodic wins" if hi < 0 else "tie"), n_events_test=int(ste.sum()))
                    rows.append(r)
                    res[kt] = r
                # TRAIN selections per cue (and per R, and R free): criterion A = max J_train at cost_train <= A_MAX (v1 rule, realised cost);
                # criterion B = min TRAIN onset miss at cost_train <= A_MAX
                for cue in CUES:
                    for Rsel in ("15", "30", "60", "inf", "any"):
                        cand = [r for r in res.values() if r["cue"] == cue and (Rsel == "any" or r["R"] == Rsel) and r["cost_train"] <= A_MAX + 1e-12]
                        if not cand:
                            selrows.append(dict(ego=eg, M_bin=mb, level=lv, L=L, cue=cue, R_sel=Rsel, criterion="A_maxJ", note="no config within budget"))
                            continue
                        for crit, key in (("A_maxJ", lambda r: (r["J_train"], -r["cost_train"])), ("B_minmiss", lambda r: (-r["miss_G_train"], -r["cost_train"]))):
                            b = max(cand, key=key)
                            selrows.append(dict(b, R_sel=Rsel, criterion=crit))
    sw = pd.DataFrame(rows)
    sw.insert(0, "label", POST_HOC)
    sw.to_csv(OUT / "v3_sweep.csv", index=False)
    sl = pd.DataFrame(selrows)
    sl.insert(0, "label", POST_HOC)
    sl.to_csv(OUT / "v3_selected.csv", index=False)
    return sw, sl


# ------------------------------------------------------------------ V5 (i, ii)
def v5_counts():
    out = {"label": POST_HOC, "strata": []}
    for eg, mb in STRATA:
        r = dict(ego=eg, M_bin=mb)
        for sp in ("train", "test"):
            ev = pd.read_parquet(CACHE / f"ev_{sp}_{eg}.parquet")
            e = ev[ev.M_bin == mb]
            r[f"n_events_{sp}"] = int(len(e))
            r[f"n_seq_{sp}"] = int(e.seq.nunique())
        r["in_confirmatory_family"] = (eg, mb) in PREREG_STRATA
        r["passes_size_rule_train"] = bool(r["n_events_train"] >= 30 and r["n_seq_train"] >= 3)
        out["strata"].append(r)
    cells = pd.read_csv(OUT.parent / "p3" / "cells_test.csv")
    out["cells_columns"] = list(cells.columns)
    return out


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["v1", "v2", "v3", "v5"]
    if "v1" in which:
        print(v1().T.to_string())
    if "v2" in which:
        cm, isd = v2()
        print(isd[["ego", "M_bin", "level", "L", "policy", "cue", "floor_train", "floor_test", "eps_train", "cost_test", "miss_test", "meets_eps_test", "cost_saving", "cost_saving_ci"]].to_string())
    if "v3" in which:
        sw, sl = v3()
        print(sw.groupby(["level", "L", "outcome"]).size().unstack(fill_value=0))
    if "v5" in which:
        o = v5_counts()
        jdump(o, OUT / "v5_counts.json")
        print(json.dumps(o, indent=1, default=str)[:3000])
