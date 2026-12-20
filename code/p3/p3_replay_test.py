"""TEST scoring, step 1 (+ descriptive variants): replay UAVDT TEST on the REAL detector dumps + REAL cue traces at the
frozen θ* → observations for p2_prereg_score.

Frozen inputs (nothing is recomputed): results/p2/prereg_cells.json (sha256 checked against PREREG_28_FREEZE.md) — θ*, c,
cells, predictions. Engine: code/p2/replay (p2_engine, p2_match, p2_stats) — frozen, imported only.

Definition of the observations (per PREREG_28_DRAFT §1–§4 and the A7 replay of p2_sim_run, applied to real data):
  detector "detects" = dump box with score ≥ 0.25 (PREREG §2 Q1) matched one-to-one to a GT vehicle at IoU ≥ 0.5
    (p2_match.match_seq) — as r on TRAIN.
  frames: only frames inside the GT range (frames_uavdt.parquet); events: load_events(split)["E3"] (main VISIBLE,
    birth window W = 120).
  ego stratum (a SEQUENCE attribute, frozen threshold 0.61 px) → sub-timeline of the sequences of the stratum; M_bin (an
    EVENT attribute) → selects events within that timeline. Cost matched within the timeline of the ego stratum (cell
    predictions use stratum-specific cost: q_b by ego).
  gate:      run = (cue ≥ θ*) ∨ refresh(R = 30) (20 refresh phases); a_G = (#runs)/(#frames) + c (cue computed on
             every frame).
  periodic:  real-valued S matched to a_G (p2_engine.matched_periodic_S, |a_P − a_G| < 5e-4), averaged over 20 phases.
  miss_X,e(L) = 1 − P_phase(onset latency ≤ L);  Δ̂ = mean_e(miss_P − miss_G) (> 0: gate wins).
  H8:  ΔΔ̂ = Δ̂(low r) − Δ̂(main r) on the SAME events, SAME gate schedule; paired bootstrap CI of the per-event vectors.
  iso-KPI (H2): a_P(ε) = activation of the largest S with miss_P(L) ≤ ε (p2_engine.periodic_iso, point estimate);
       gate_cheaper = (miss_G ≤ ε) ∧ (a_G < a_P(ε)); CI(a_G − a_P(ε)) bootstrap over sequences on an S grid
       (300 geometric points 1…400).
  95 % CI = bootstrap over the sequences of the stratum timeline, B = 1000, seed 42 (p2_stats.boot_weights / paired_delta).
Sample-size rule at scoring (DRAFT §2 "re-checked on TEST when scoring"): a cell with < 30 events or < 3 sequences on
  TEST → observation recorded with CI = (−∞, +∞) ⇒ INCONCLUSIVE (the cell stays in the family; no cell added/removed).
  This rule was coded BEFORE computing Δ̂ on TEST.
Criterion (ii) (q_o* outside the predicted CI): prereg_cells.json has no predicted CI of q_o* for the real channel → no
  "boundary" is passed.
Outputs: results/p3/obs_test.json (confirmatory-family observations, p2_prereg_score format),
  results/p3/replay_test_all.parquet (every cell with a prediction, including descriptive cells), results/p3/replay_test_meta.json.
DESCRIPTIVE variants (part C, run after B, no effect on B; confirmatory cells only, iso point estimate only): --variant
  onset_alt  onset = onset_alt of the TEST audit (start − shift, D + shift; results/p0/audit_prebirth_test.json)
  roi5       events E3ROI5 (border ROI m = 5 %) instead of E3
  score005 / score050   detector "detects" at score ≥ 0.05 / 0.50 instead of 0.25
  → results/p3/replay_test_<variant>.parquet (obs_test.json not written).
Run: python code/p3/p3_replay_test.py [--split test|train] [--no-desc] [--variant main|onset_alt|roi5|score005|score050]
  --split train: only checks the cell construction (events/sequences per cell must equal the frozen n_events_train /
  n_seq_train); no observations written.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p2" / "replay"))
from paths import CUES_DIR, DUMPS_DIR  # noqa: E402
from p2_engine import (BIG, EventSet, Timeline, activation, gate_or_refresh, load_events, matched_periodic_S,  # noqa: E402
                       periodic, periodic_iso)
from p2_match import match_seq  # noqa: E402
from p2_stats import boot_weights, paired_delta  # noqa: E402

P0 = ROOT / "results" / "p0"
OUT = ROOT / "results" / "p3"
CELLS = ROOT / "results" / "p2" / "prereg_cells.json"
CELLS_SHA_FREEZE = "fb30790c2057755dfbc510e9001ef662a4ad3277b7934da2099a8fe41c8a087e"
# copy distributed with the public artifact: English notes, every key and value identical (see HASHES.md)
CELLS_SHA_DISTRIBUTED = "73cc2dc3cbab123db25d98ea9c0c7c7d6a6997a6f3fb8717c65b804b0e7bbf16"
SCORE_MIN = 0.25
MAIN, LOW = "yolo26s_1024", "yolo26n_640"
LMAX = (3, 5, 10, 30)
S_GRID = np.unique(np.geomspace(1.0, 400.0, 300))
INF_CI = (-math.inf, math.inf)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ego_map(split):
    thr = float(json.loads((P0 / "hover_threshold.json").read_text(encoding="utf-8"))["by_dataset"]["UAVDT"]["proposed_threshold_px"])
    if split == "train":
        e = pd.read_parquet(P0 / "egomotion_seq.parquet")
        e = e[e.dataset == "UAVDT"]
    else:
        e = pd.read_parquet(OUT / "egomotion_seq_test.parquet")
    return dict(zip(e.seq, np.where(e.shift_px_median < thr, "hovering", "moving"))), thr


def hits_level(level, rows, seqs, score_min=SCORE_MIN):
    """{seq: DataFrame(tid, frame)} — detection = dump box with score ≥ score_min (as in detector_recall / PREREG §2)."""
    out = {}
    for s in seqs:
        d = pd.read_parquet(DUMPS_DIR / level / f"uavdt_{s}.parquet")
        g = rows[rows.seq == s]
        out[s] = match_seq(g, d[d.score >= score_min])
    return out


def cue_fire(tl, cue, theta, n_frames):
    f = np.zeros(tl.G, bool)
    for s in tl.seqs:
        t = pd.read_parquet(CUES_DIR / f"uavdt_{s}.parquet")
        t = t[(t.cue == cue) & (t.frame <= n_frames[s])]
        if t.frame.nunique() != n_frames[s]:
            raise RuntimeError(f"cue trace {cue} {s}: {t.frame.nunique()} / {n_frames[s]} frames")
        f[tl.g(s, t.frame.values)] = t.score.values >= theta
    return f


def miss_from_lat(lat, L):
    return 1.0 - (lat <= L).mean(axis=0) if L != "miss" else 1.0 - (lat < BIG).mean(axis=0)


def seq_runs(tl, run):
    """expected number of run frames (phase average) per sequence → (n_seq,)"""
    return np.add.reduceat(np.atleast_2d(run).mean(axis=0), tl.off)


def iso_grid(tl, es, L):
    """S grid → (act_seq (nS × n_seq), miss_seq_sum (nS × n_seq)) for the a_P(ε) bootstrap."""
    nseq = len(tl.seqs)
    act = np.zeros((len(S_GRID), nseq))
    ms = np.zeros((len(S_GRID), nseq))
    for j, S in enumerate(S_GRID):
        run = periodic(tl, S)
        act[j] = seq_runs(tl, run)
        ms[j] = np.bincount(es.seq_idx, weights=miss_from_lat(es.first_latency(run), L), minlength=nseq)
    return act, ms


def boot_iso_diff(W, frames_seq, runsG_seq, c, act, ms, n_ev_seq, eps):
    """bootstrap (B,) of a_G − a_P(ε). a_P(ε) = activation at the largest grid S before the first violation (monotonicity assumed
    as in periodic_iso); S = 1 not met → a_P = ∞ (diff = −∞)."""
    fw = W @ frames_seq
    aG = (W @ runsG_seq) / fw + c
    miss = (ms @ W.T) / np.maximum(n_ev_seq @ W.T, 1e-12)        # nS × B
    aP_grid = (act @ W.T) / fw[None, :]                            # nS × B
    ok = miss <= eps + 1e-12
    first_bad = np.where(ok.all(axis=0), len(S_GRID), np.argmin(ok, axis=0))
    aP = np.where(first_bad > 0, aP_grid[np.maximum(first_bad - 1, 0), np.arange(W.shape[0])], np.inf)
    return aG - aP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--no-desc", action="store_true", help="confirmatory cells only")
    ap.add_argument("--variant", default="main", choices=["main", "onset_alt", "roi5", "score005", "score050"])
    a = ap.parse_args()
    var = a.variant
    score_min = {"score005": 0.05, "score050": 0.50}.get(var, SCORE_MIN)
    if var != "main":
        a.no_desc = True
    t0 = time.time()
    sha = sha256(CELLS)
    if sha == CELLS_SHA_DISTRIBUTED:
        print("note: results/p2/prereg_cells.json is the copy distributed with the artifact (notes in English, every key and value "
          "identical to the frozen original, sha256 " + CELLS_SHA_FREEZE + ", which is not distributed); "
          "the check against the frozen original is skipped")
    else:
        assert sha == CELLS_SHA_FREEZE, f"prereg_cells.json sha256 {sha} ≠ FREEZE"
    allcells = json.loads(CELLS.read_text(encoding="utf-8"))["cells"]
    conf = [c for c in allcells if c["confirmatory"]]
    assert len(conf) == 72, len(conf)
    split = a.split
    fr = pd.read_parquet(P0 / "frames_uavdt.parquet")
    fr = fr[fr.split == split]
    n_frames = fr.groupby("seq").frame.max().to_dict()
    ego, thr = ego_map(split)
    ev = load_events(split)
    E3 = (ev["E3ROI5"] if var == "roi5" else ev["E3"]).copy()
    if var == "onset_alt":
        au = pd.DataFrame(json.loads((P0 / f"audit_prebirth_{split}.json").read_text(encoding="utf-8"))["events"])[["seq", "track_id", "shift"]]
        E3 = E3.merge(au, on=["seq", "track_id"], how="left")
        sh = E3["shift"].fillna(0).astype(int)
        E3["start"], E3["D"] = E3.start - sh, E3.D + sh
    E3["ego"] = E3.seq.map(ego)
    # check the cell construction on TRAIN: events/sequences per stratum = frozen counts
    if split == "train":
        bad = []
        for c in allcells:
            if c.get("pool") is not None or c["M_bin"] == "all":
                continue
            sub = E3[(E3.ego == c["ego"]) & (E3.M_bin == c["M_bin"])]
            if (len(sub), sub.seq.nunique()) != (c["n_events_train"], c["n_seq_train"]):
                bad.append((c["id"], len(sub), sub.seq.nunique(), c["n_events_train"], c["n_seq_train"]))
        print("TRAIN check of events/sequences per cell:", "MATCH" if not bad else f"MISMATCH {len(bad)}", bad[:5])
        return
    rows = pd.read_parquet(P0 / "rows_uavdt.parquet", columns=["split", "seq", "frame", "tid", "x", "y", "w", "h", "group"])
    rows = rows[(rows.group == "VEHICLE") & (rows.split == split)]
    rows = rows[rows.frame <= rows.seq.map(n_frames)]
    levels = [MAIN, LOW]
    hits = {lv: hits_level(lv, rows, sorted(n_frames), score_min) for lv in levels}
    print(f"hits done {time.time() - t0:.0f}s", flush=True)
    # θ*, c per cue (from the frozen cells)
    cues = {}
    for c in conf:
        cues.setdefault(c["cue"], (c["theta"], c["c"], c["w"]))
    # ego strata: hovering, moving, all (pooled M+ego cells, descriptive)
    strata = {e: sorted(s for s in n_frames if ego.get(s) == e) for e in ("hovering", "moving")}
    strata["all"] = sorted(n_frames)
    need = conf if a.no_desc else [c for c in allcells if c.get("r_level") in (MAIN, f"{MAIN}>{LOW}") or c.get("r_level") == LOW]
    res_rows, obs = [], []
    conf_ids = {c["id"] for c in conf}
    iso_cache, iso_boot_cache = {}, {}
    for eg, seqs in strata.items():
        if not seqs:
            continue
        tl = Timeline({s: n_frames[s] for s in seqs})
        W = boot_weights(len(seqs))
        evs = E3[E3.seq.isin(seqs)].reset_index(drop=True)
        ES = {lv: EventSet(evs, hits[lv], tl) for lv in levels}
        frames_seq = tl.L.astype(float)
        for cue, (theta, c_cost, w) in sorted(cues.items()):
            fire = cue_fire(tl, cue, theta, n_frames)
            for R in (30, math.inf):
                Rs = "inf" if R == math.inf else 30
                runG = gate_or_refresh(fire, tl, R)
                aG = float(activation(runG).mean()) + c_cost
                S_m, aP = matched_periodic_S(tl, aG)
                runP = periodic(tl, S_m)
                runsG_seq = seq_runs(tl, runG)
                vec = {}
                for lv in levels:
                    latG, latP = ES[lv].first_latency(runG), ES[lv].first_latency(runP)
                    for L in ("miss",) + LMAX:
                        vec[(lv, L)] = (miss_from_lat(latP, L), miss_from_lat(latG, L))
                for cl in need:
                    if cl["cue"] != cue or str(cl["R"]) != str(Rs) or cl["ego"] != eg:
                        continue
                    if cl["pool"] == "M+ego" and eg != "all":
                        continue
                    sel = np.ones(len(evs), bool) if cl["M_bin"] == "all" else (evs.M_bin == cl["M_bin"]).values
                    n_ev, n_seq = int(sel.sum()), int(evs.seq[sel].nunique())
                    size_ok = bool(n_ev >= 30 and n_seq >= 3)
                    base = dict(id=cl["id"], confirmatory=cl["id"] in conf_ids, hypothesis=cl["hypothesis"], comparison=cl["comparison"],
                                kpi=cl["kpi"], ego=eg, M_bin=cl["M_bin"], cue=cue, R=str(Rs), r_level=cl["r_level"], sign_pred=cl["sign_pred"],
                                n_events_test=n_ev, n_seq_test=n_seq, size_rule_test=size_ok, a_G=aG, S_P=S_m, a_P=aP,
                                n_events_train=cl["n_events_train"], n_seq_train=cl["n_seq_train"])
                    if n_ev == 0:
                        res_rows.append(dict(base, note="0 TEST events"))
                        if base["confirmatory"]:
                            obs.append(dict(id=cl["id"], delta=float("nan"), lo=INF_CI[0], hi=INF_CI[1], p_boot=None, size_rule_test=False))
                        continue
                    sidx = ES[MAIN].seq_idx[sel]
                    if cl["comparison"] == "matched_cost":
                        L = cl["kpi"] if cl["kpi"] == "miss" else int(cl["kpi"])
                        mP, mG = vec[(cl["r_level"], L)]
                        d = paired_delta(mP[sel], mG[sel], sidx, len(seqs), W)
                        rec = dict(base, delta=d["delta"], lo=d["lo"], hi=d["hi"], p_boot=d["p_boot"], miss_P=float(mP[sel].mean()),
                                   miss_G=float(mG[sel].mean()), pred=cl.get("delta_pred"))
                    elif cl["comparison"] == "r_pair":
                        hi_l, lo_l = cl["r_level"].split(">")
                        L = int(cl["L"])
                        if (hi_l, L) not in vec or (lo_l, L) not in vec:
                            continue
                        dlo = vec[(lo_l, L)][0] - vec[(lo_l, L)][1]
                        dhi = vec[(hi_l, L)][0] - vec[(hi_l, L)][1]
                        d = paired_delta(dlo[sel], dhi[sel], sidx, len(seqs), W)
                        rec = dict(base, delta=d["delta"], lo=d["lo"], hi=d["hi"], p_boot=d["p_boot"], delta_lo_level=float(dlo[sel].mean()),
                                   delta_hi_level=float(dhi[sel].mean()), pred=cl.get("ddelta_pred"))
                    else:  # iso_kpi
                        L, eps = int(cl["L"]), float(cl["eps"])
                        lv = cl["r_level"]
                        mG = vec[(lv, L)][1]
                        key = (eg, cl["M_bin"], lv, L, eps)
                        if key not in iso_cache:
                            es_sel = EventSet(evs[sel], hits[lv], tl)
                            S_iso, aP_iso, v = periodic_iso(tl, es_sel, eps, "lat", L)
                            iso_cache[key] = (S_iso, (aP_iso if aP_iso is not None else math.inf), v)
                        S_iso, aP_iso, _ = iso_cache[key]
                        mGs = float(mG[sel].mean())
                        met = bool(mGs <= eps + 1e-12)
                        cheaper = bool(met and aG < aP_iso)
                        rec = dict(base, eps=eps, miss_G=mGs, gate_meets=met, a_P_iso=aP_iso, S_P_iso=S_iso, gate_cheaper=cheaper,
                                   diff=aG - aP_iso, pred_a_G=cl.get("a_cost"), pred_a_P_iso=cl.get("a_P_iso"))
                        if base["confirmatory"] and var == "main":
                            gk = (eg, cl["M_bin"], lv, L)
                            if gk not in iso_boot_cache:
                                es_sel = EventSet(evs[sel], hits[lv], tl)
                                iso_boot_cache[gk] = iso_grid(tl, es_sel, L) + (np.bincount(es_sel.seq_idx, minlength=len(seqs)).astype(float),)
                            act, ms, nev = iso_boot_cache[gk]
                            bd = boot_iso_diff(W, frames_seq, runsG_seq, c_cost, act, ms, nev, eps)
                            fin = np.where(np.isfinite(bd), bd, -1e9)
                            rec.update(diff_lo=float(np.percentile(fin, 2.5)), diff_hi=float(np.percentile(fin, 97.5)),
                                       share_aP_inf_boot=float(np.isinf(bd).mean()))
                    res_rows.append(rec)
                    if base["confirmatory"] and var == "main":
                        if rec["comparison"] == "iso_kpi":
                            o = dict(id=cl["id"], gate_cheaper=rec["gate_cheaper"], diff=rec["diff"], diff_lo=rec["diff_lo"], diff_hi=rec["diff_hi"])
                            if not size_ok:
                                o.update(diff_lo=INF_CI[0], diff_hi=INF_CI[1])
                        else:
                            o = dict(id=cl["id"], delta=rec["delta"], lo=rec["lo"], hi=rec["hi"], p_boot=rec["p_boot"])
                            if not size_ok:
                                o.update(lo=INF_CI[0], hi=INF_CI[1])
                        o["size_rule_test"] = size_ok
                        obs.append(o)
                print(f"{eg} {cue} R={Rs}: a_G={aG:.4f} S_P={S_m:.2f} t={time.time() - t0:.0f}s", flush=True)
    if var != "main":
        df = pd.DataFrame(res_rows).assign(variant=var, score_min=score_min)
        df.to_parquet(OUT / f"replay_test_{var}.parquet", index=False)
        print(f"wrote replay_test_{var}.parquet {len(df)} cells, {time.time() - t0:.0f}s")
        return
    got = {o["id"] for o in obs}
    missing = sorted(conf_ids - got)
    assert not missing, f"missing observations for {len(missing)} confirmatory cells: {missing[:3]}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "obs_test.json").write_text(json.dumps(dict(obs=obs, boundary=None,
                                                       boundary_note="no frozen predicted CI of q_o* for the real channel in prereg_cells.json → criterion (ii) not evaluated"),
                                                  indent=1, default=float), encoding="utf-8")
    df = pd.DataFrame(res_rows)
    df.to_parquet(OUT / "replay_test_all.parquet", index=False)
    meta = dict(split=split, cells_sha256=sha, n_conf=len(conf), n_obs_conf=len(obs), n_rows=len(df), score_min=SCORE_MIN,
                levels=levels, hover_threshold_px=thr, ego_counts=pd.Series(ego).value_counts().to_dict(),
                n_E3_birth_window=int(len(E3)), cues={k: dict(theta=v[0], c=v[1], w=v[2]) for k, v in cues.items()},
                s_grid=dict(n=len(S_GRID), lo=1.0, hi=400.0), seconds=time.time() - t0)
    (OUT / "replay_test_meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    print(json.dumps(meta, indent=1, default=float))


if __name__ == "__main__":
    main()
