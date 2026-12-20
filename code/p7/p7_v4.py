"""V4 (POST HOC) — non-constant recall: onset-age recall r(a) and first-order temporal dependence kappa(g), fitted on TRAIN;
re-prediction of the 72 frozen cells and comparison of prediction error with the frozen constant-recall model on TEST.

Estimation (TRAIN, birth-window E3 events, detector run on every frame, score >= 0.25, IoU >= 0.5), per prereg stratum and pooled:
  r(a)        = P(hit at onset age a | event still inside its KPI window), a = 0 .. 39
  p(k)        = P(hit at age t+k | miss at age t), k = 1 .. 10 (pooled over t <= 29)
  kappa(g)    = P(miss at t+g | miss at t) / P(miss at t+g)      (dependence ratio; 1 = independent)
Recall-chain model (exact by enumerating run patterns in the window, T_e = min(D, L+1) <= 6):
  P(all looks at ages a_1 < ... < a_n miss) = (1 - r(a_1)) * prod_j min(1, (1 - r(a_j)) * kappa(a_j - a_{j-1}))
Prediction uses the TRAIN fit of the cell's own stratum (ego x M_bin).
Variants: const (frozen: r = cell r, kappa = 1) | age (r(a), kappa = 1) | dep (r const, kappa) | full (r(a), kappa).
Schedules are exactly those of the frozen predictions: periodic stride 1/a_cost with uniform phase; gate fires with q_in on the
first w' frames and q_bg = rho q_in + (1 - rho) q_out_eff afterwards (mean-field), OR refresh R with uniform phase.
Output: results/p7/v4_recall_model.csv (per cell), v4_recall_params.json, v4_summary.json.
"""
import itertools
import json
import math

import numpy as np
import pandas as pd

from p7_lib import CACHE, LOW, MAIN, OUT, POST_HOC, jdump

ROOT = OUT.parents[1]
STRATA = [("hovering", "6-20"), ("hovering", ">20"), ("moving", "6-20")]
AMAX = 40
KMAX = 10


def ages_hit(split, lv):
    h = pd.read_parquet(CACHE / f"hitrel_{split}.parquet")
    h = h[h.level == lv].copy()
    ev = pd.concat([pd.read_parquet(CACHE / f"ev_{split}_{eg}.parquet") for eg in ("hovering", "moving")])
    key = set(zip(ev.seq, ev.track_id))
    h = h[[k in key for k in zip(h.seq, h.track_id)]]
    rows = []
    for e in h.itertuples(index=False):
        n = min(int(e.D), AMAX)
        x = np.zeros(AMAX, np.int8) - 1   # -1 = outside window
        x[:n] = 0
        rel = [r for r in json.loads(e.rel) if r < n]
        x[rel] = 1
        rows.append((e.ego, e.M_bin, e.seq, x))
    return rows


def fit(rows):
    X = np.stack([r[3] for r in rows]) if rows else np.zeros((0, AMAX), np.int8)
    valid = X >= 0
    hit = X == 1
    r_a = np.where(valid.sum(0) > 0, hit.sum(0) / np.maximum(valid.sum(0), 1), np.nan)
    pk, kap, n_pairs = [], [], []
    for k in range(1, 31):
        a = X[:, : AMAX - k]
        b = X[:, k:]
        both = (a >= 0) & (b >= 0)
        both[:, 30:] = False
        miss_a = both & (a == 0)
        p_hit_after_miss = ((b == 1) & miss_a).sum() / max(miss_a.sum(), 1)
        p_miss_b = ((b == 0) & both).sum() / max(both.sum(), 1)
        p_miss_after_miss = 1 - p_hit_after_miss
        pk.append(float(p_hit_after_miss))
        kap.append(float(p_miss_after_miss / p_miss_b) if p_miss_b > 0 else 1.0)
        n_pairs.append(int(miss_a.sum()))
    # fill r(a) tail (sparse ages) with the last finite value
    r_a = pd.Series(r_a).ffill().fillna(np.nanmean(r_a)).values
    return dict(r_a=r_a.tolist(), p_hit_after_miss=pk, kappa=kap, n_miss_pairs=n_pairs, n_events=int(len(X)),
                r_frame_mean=float(hit.sum() / max(valid.sum(), 1)), r_onset=float(r_a[0]))


def chain_miss(ages, r_a, kappa):
    if len(ages) == 0:
        return 1.0
    p = 1 - r_a[ages[0]]
    for j in range(1, len(ages)):
        g = ages[j] - ages[j - 1]
        p *= min(1.0, (1 - r_a[ages[j]]) * kappa[min(g, len(kappa)) - 1])
    return p


_PAT = {}


def patterns(T):
    if T not in _PAT:
        _PAT[T] = np.array(list(itertools.product([0, 1], repeat=T)), bool)
    return _PAT[T]


def miss_table(T, r_a, kappa):
    P = patterns(T)
    return np.array([chain_miss(np.flatnonzero(p), r_a, kappa) for p in P])


def periodic_pattern_probs(T, a, n_phase=4000):
    """distribution over run patterns in a T-frame window for lattice stride S = 1/a, uniform phase."""
    S = 1.0 / min(a, 1.0)
    P = patterns(T)
    idx = {tuple(p): i for i, p in enumerate(P)}
    pr = np.zeros(len(P))
    ph = (np.arange(n_phase) + 0.5) / n_phase * S
    for phi in ph:
        k = np.arange(-1, int(math.ceil(T / S)) + 2)
        t = np.floor(phi + k * S + 1e-9).astype(int)
        t = t[(t >= 0) & (t < T)]
        p = np.zeros(T, bool)
        p[t] = True
        pr[idx[tuple(p)]] += 1
    return pr / n_phase


def gate_pattern_probs(T, w, R, q_in, q_bg):
    P = patterns(T)
    wp = min(w, T)
    q = np.r_[np.full(wp, q_in), np.full(T - wp, q_bg)]
    base = np.prod(np.where(P, q[None, :], 1 - q[None, :]), axis=1)
    if R == math.inf:
        return base
    R = int(R)
    out = np.zeros(len(P))
    for phi in range(R):
        ref = np.zeros(T, bool)
        ref[[t for t in range(T) if (t - phi) % R == 0]] = True
        # frames with refresh are run with prob. 1
        qq = np.where(ref, 1.0, q)
        out += np.prod(np.where(P, qq[None, :], 1 - qq[None, :]), axis=1)
    return out / R


def predict_cell(cell, Tlist, rho, params, variant):
    """predicted (miss_P, miss_G) averaged over the cell's TRAIN events (T_e list)."""
    lv = cell["r_level"]
    if variant == "const":
        r_a, kap = np.full(AMAX, cell["r"]), np.ones(30)
    else:
        p = params[lv]
        r_a = np.asarray(p["r_a"]) if variant in ("age", "full") else np.full(AMAX, cell["r"])
        kap = np.asarray(p["kappa"]) if variant in ("dep", "full") else np.ones(30)
    a = min(cell["a_cost"], 1.0)
    q_bg = rho * cell["q_in"] + (1 - rho) * cell["q_out_eff"]
    u, cnt = np.unique(Tlist, return_counts=True)
    mP = mG = 0.0
    for T, n in zip(u, cnt):
        mt = miss_table(int(T), r_a, kap)
        mP += n * float(periodic_pattern_probs(int(T), a) @ mt)
        mG += n * float(gate_pattern_probs(int(T), cell["w"], cell["R"] if cell["R"] != "inf" else math.inf, cell["q_in"], q_bg) @ mt)
    return mP / cnt.sum(), mG / cnt.sum()


def floor_pred(Tlist, r_a, kap):
    u, cnt = np.unique(Tlist, return_counts=True)
    return float(sum(n * miss_table(int(T), r_a, kap)[-1] for T, n in zip(u, cnt)) / cnt.sum())


def main():
    rho = json.loads((ROOT / "results" / "p2" / "channel_train.json").read_text(encoding="utf-8"))["rho_onset"]
    params, params_by_stratum = {}, {}
    for lv in (MAIN, LOW):
        rows = ages_hit("train", lv)
        params[lv] = fit(rows)
        for eg, mb in STRATA:
            params_by_stratum[f"{lv}|{eg}|{mb}"] = fit([r for r in rows if r[0] == eg and r[1] == mb])
        rows_te = ages_hit("test", lv)
        params_by_stratum[f"{lv}|TEST_pooled_descriptive"] = fit(rows_te)
    jdump(dict(label=POST_HOC, pooled_train=params, by_stratum=params_by_stratum), OUT / "v4_recall_params.json")
    cells = [c for c in json.loads((ROOT / "results" / "p2" / "prereg_cells.json").read_text(encoding="utf-8"))["cells"] if c["confirmatory"]]
    obs = pd.read_parquet(ROOT / "results" / "p3" / "replay_test_all.parquet")
    obs = obs[obs.confirmatory].set_index("id")
    evtr = pd.concat([pd.read_parquet(CACHE / f"ev_train_{eg}.parquet") for eg in ("hovering", "moving")])
    evte = pd.concat([pd.read_parquet(CACHE / f"ev_test_{eg}.parquet") for eg in ("hovering", "moving")])
    out = []
    pooled = params
    for c in cells:
        params = {lv: params_by_stratum[f"{lv}|{c['ego']}|{c['M_bin']}"] for lv in (MAIN, LOW)}   # stratum-specific TRAIN fit
        o = obs.loc[c["id"]]
        sub = evtr[(evtr.ego == c["ego"]) & (evtr.M_bin == c["M_bin"])]
        subte = evte[(evte.ego == c["ego"]) & (evte.M_bin == c["M_bin"])]
        rw = dict(id=c["id"], hypothesis=c["hypothesis"], comparison=c["comparison"], ego=c["ego"], M_bin=c["M_bin"], cue=c["cue"],
                  r_level=c["r_level"], kpi=c["kpi"], sign_pred_frozen=c["sign_pred"])
        if c["comparison"] == "matched_cost":
            L = int(c["kpi"])
            Tl = np.minimum(sub.D.values, L + 1)
            rw.update(obs_miss_P=o.miss_P, obs_miss_G=o.miss_G, obs_delta=o.delta, obs_lo=o.lo, obs_hi=o.hi,
                      frozen_miss_P=c["miss_P_pred"], frozen_miss_G=c["miss_G_pred"], frozen_delta=c["delta_pred"])
            for v in ("const", "age", "dep", "full"):
                mP, mG = predict_cell(c, Tl, rho[str(c["w"])], params, v)
                rw.update({f"{v}_miss_P": mP, f"{v}_miss_G": mG, f"{v}_delta": mP - mG})
        elif c["comparison"] == "r_pair":
            L = int(c["L"])
            Tl = np.minimum(sub.D.values, L + 1)
            hi_l, lo_l = c["r_level"].split(">")
            rw.update(obs_delta=o.delta, obs_lo=o.lo, obs_hi=o.hi, frozen_delta=c.get("ddelta_pred"))
            for v in ("const", "age", "dep", "full"):
                dd = []
                for lvl in (lo_l, hi_l):
                    from theory_checks import a_gate
                    cc = dict(c, r_level=lvl, r=(c["r_lo"] if lvl == lo_l else c["r_hi"]),
                              a_cost=a_gate(rho[str(c["w"])], c["q_in"], c["q_out_eff"], c["R"]) + c["c"])
                    mP, mG = predict_cell(cc, Tl, rho[str(c["w"])], params, v)
                    dd.append(mP - mG)
                rw[f"{v}_delta"] = dd[0] - dd[1]
        else:  # iso_kpi: attainability of eps via the floor (detector on every frame)
            L = int(c["L"])
            Tl = np.minimum(sub.D.values, L + 1)
            Tte = np.minimum(subte.D.values, L + 1)
            lv = c["r_level"]
            rw.update(eps=c["eps"], obs_floor_test=np.nan)
            for v in ("const", "age", "dep", "full"):
                r_a = np.full(AMAX, c["r"]) if v in ("const", "dep") else np.asarray(params[lv]["r_a"])
                kap = np.ones(30) if v in ("const", "age") else np.asarray(params[lv]["kappa"])
                rw[f"{v}_floor"] = floor_pred(Tl, r_a, kap)
                rw[f"{v}_eps_attainable"] = bool(rw[f"{v}_floor"] <= c["eps"])
        out.append(rw)
    df = pd.DataFrame(out)
    # observed TEST floors for iso cells (detector on every frame) from the post hoc policy grid
    cm = pd.read_csv(OUT / "v2_cost_miss.csv")
    fl = cm[(cm.split == "test") & (cm.policy == "periodic") & (cm.S == 1.0)]
    for i, r in df[df.comparison == "iso_kpi"].iterrows():
        L = int(r.kpi.replace("iso_L", "")) if isinstance(r.kpi, str) and r.kpi.startswith("iso_L") else None
        cid = next(c for c in cells if c["id"] == r.id)
        q = fl[(fl.ego == r.ego) & (fl.M_bin == r.M_bin) & (fl.level == r.r_level) & (fl.L == int(cid["L"]))]
        df.loc[i, "obs_floor_test"] = float(q.miss.iloc[0]) if len(q) else np.nan
    df.insert(0, "label", POST_HOC)
    df.to_csv(OUT / "v4_recall_model.csv", index=False)
    summ = {"label": POST_HOC}
    mc = df[df.comparison == "matched_cost"]
    for v in ("frozen", "const", "age", "dep", "full"):
        dcol = f"{v}_delta"
        s = dict(mae_delta=float((mc[dcol] - mc.obs_delta).abs().mean()),
                 sign_agree=float((np.sign(mc[dcol]) == np.sign(mc.obs_delta)).mean()),
                 n_pred_gate_win=int((mc[dcol] > 0).sum()))
        if f"{v}_miss_P" in mc:
            s.update(mae_miss_P=float((mc[f"{v}_miss_P"] - mc.obs_miss_P).abs().mean()), mae_miss_G=float((mc[f"{v}_miss_G"] - mc.obs_miss_G).abs().mean()))
        rp = df[df.comparison == "r_pair"]
        if f"{v}_delta" in rp:
            s.update(mae_ddelta_H8=float((rp[dcol] - rp.obs_delta).abs().mean()), sign_agree_H8=float((np.sign(rp[dcol]) == np.sign(rp.obs_delta)).mean()))
        iso = df[df.comparison == "iso_kpi"]
        if f"{v}_floor" in iso:
            s.update(mae_floor_iso=float((iso[f"{v}_floor"] - iso.obs_floor_test).abs().mean()),
                     n_eps_attainable_pred=int(iso[f"{v}_eps_attainable"].sum()), n_iso=int(len(iso)))
        summ[v] = s
    jdump(summ, OUT / "v4_summary.json")
    print(json.dumps(summ, indent=1, default=float))
    for lv in (MAIN, LOW):
        p = pooled[lv]
        print(lv, "r(a)[0:8]", np.round(p["r_a"][:8], 3), "mean", round(p["r_frame_mean"], 3))
        print("  p(hit|miss,k)", np.round(p["p_hit_after_miss"][:10], 3), " kappa", np.round(p["kappa"][:10], 2))


if __name__ == "__main__":
    main()
