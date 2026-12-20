"""VisDrone stage 1, part 1 — premise check for VisDrone2019-VID from ANNOTATIONS ONLY (no detector; test-dev pixels never decoded).

Subcommands (run in order):
  parse   frozen premise-check parser/event code (code/p0_parse.py, code/p0_events.py) redirected to results/p8b/p0/.
          Image size: JPEG header only (PIL lazy open, no pixel decoding) -- also for test-dev.
  orb     image-based ego-motion (frozen p0_egomotion.process_seq) on TRAIN and VAL images only (test-dev is skipped
          before any file is opened).
  ego     annotation-only ego proxy for every sequence (VisDrone all splits; UAVDT train+test for an external check),
          threshold calibrated on VisDrone TRAIN against the ORB labels, checked on VAL.
  counts  strata (ego x M_bin) x split: sequences, onset events (E3, birth window W=120, as v1), event duration, fps;
          power analysis for the TOST (delta = 0.05) -> results/p8b/p0_visdrone.json
Run: .venv\\Scripts\\python.exe code\\p8b\\p8b_p0_visdrone.py parse|orb|ego|counts
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("THS_DATASETS", r"D:\Datasets")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
OUT = ROOT / "results" / "p8b" / "p0"
OUT.mkdir(parents=True, exist_ok=True)
P0_V1 = ROOT / "results" / "p0"
W_BIRTH = 120            # frozen v1 birth window (p2_engine.W_BIRTH)
SEED = 42
FPS_NOMINAL = 30         # VisDrone-VID ships image sequences without per-clip frame rate; nominal value, see report
SPLITS = ("train", "val", "test-dev")


def header_size(img_dir):
    """(W, H) from the JPEG header of the first frame (PIL lazy open: no pixel decoding), and the number of frames."""
    from PIL import Image
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png")) if img_dir.exists() else []
    if not imgs:
        return None, 0
    with Image.open(imgs[0]) as im:
        return (int(im.size[0]), int(im.size[1])), len(imgs)


def cmd_parse():
    import p0_events
    import p0_parse
    p0_parse.OUT = OUT
    p0_parse.image_size = header_size
    info = p0_parse.parse_visdrone()
    p0_events.OUT = OUT
    p0_events.events_for("visdrone")
    return info


def cmd_orb():
    import cv2
    import p0_egomotion as eg
    orb = cv2.ORB_create(nfeatures=2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    recs = []
    for sp in ("train", "val"):                      # test-dev excluded here, before any image path is listed
        from paths import visdrone_split
        d = visdrone_split(sp)
        for p in sorted((d / "annotations").glob("*.txt")):
            imgs = sorted((d / "sequences" / p.stem).glob("*.jpg"))
            a = pd.read_csv(p, header=None).iloc[:, :6].values
            boxes = {}
            for fr, _, x, y, w, h in a:
                boxes.setdefault(int(fr), []).append((x, y, w, h))
            r = eg.process_seq("visdrone", p.stem, sp, imgs, boxes, orb, bf)
            recs += r
            print(sp, p.stem, len(r), flush=True)
    s = pd.DataFrame(recs)
    s.to_parquet(OUT / "egomotion_samples_visdrone_trainval.parquet", index=False)
    seq = s.groupby(["dataset", "split", "seq"]).agg(n_pairs=("frame", "size"), H_ok_rate=("H_ok", "mean"),
                                                      shift_px_median=("shift_px", "median"), W=("W", "first"), H=("H", "first")).reset_index()
    seq.to_parquet(OUT / "egomotion_seq_visdrone_trainval.parquet", index=False)
    print(seq.describe())


def ann_proxy(rows, width, min_obj=5, q=0.25):
    """Per sequence: MEAN over consecutive frame pairs of the q-quantile of |centre displacement| of objects present in both
    frames (all annotated classes, >= min_obj objects), rescaled to a 1024-px-wide frame (x 1024 / W; UAVDT frames are 1024 wide,
    so the unit equals the v1 UAVDT unit). Static objects dominate the lower quantile when the camera hovers."""
    rows = rows.sort_values(["seq", "tid", "frame"])
    cx = rows.x.values + rows.w.values / 2
    cy = rows.y.values + rows.h.values / 2
    same = (rows.seq.values[1:] == rows.seq.values[:-1]) & (rows.tid.values[1:] == rows.tid.values[:-1]) & (np.diff(rows.frame.values) == 1)
    d = pd.DataFrame(dict(seq=rows.seq.values[1:][same], frame=rows.frame.values[1:][same],
                          disp=np.hypot(np.diff(cx), np.diff(cy))[same]))
    d["disp"] *= 1024.0 / d.seq.map(width).astype(float)
    per = d.groupby(["seq", "frame"]).disp.agg(["size", lambda x: float(np.quantile(x, q))])
    per.columns = ["n", "qdisp"]
    per = per[per.n >= min_obj].reset_index()
    return per.groupby("seq").agg(proxy_px=("qdisp", "mean"), n_pairs_proxy=("qdisp", "size")).reset_index()


def balanced_agreement(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    acc = [np.mean(y_pred[y_true == c] == c) for c in (0, 1) if (y_true == c).any()]
    return float(np.mean(acc))


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in (0, 1))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def cmd_ego():
    from scipy.stats import spearmanr
    import p0b_hover_threshold as hv
    parse = json.loads((OUT / "parse_visdrone.json").read_text(encoding="utf-8"))
    width = {k: v["W"] for k, v in parse["seq_meta"].items()}
    rows = pd.read_parquet(OUT / "rows_visdrone.parquet", columns=["split", "seq", "frame", "tid", "x", "y", "w", "h"])
    prox = ann_proxy(rows, width)
    prox["split"] = prox.seq.map(rows.drop_duplicates("seq").set_index("seq").split)
    orb = pd.read_parquet(OUT / "egomotion_seq_visdrone_trainval.parquet")[["seq", "shift_px_median", "H_ok_rate", "W"]]
    orb["shift_1024"] = orb.shift_px_median * 1024.0 / orb.W
    df = prox.merge(orb, on="seq", how="left")
    # (1) reference label: ORB shift rescaled to 1024 px width, frozen v1 UAVDT threshold (UAVDT frames are 1024 wide)
    v1_thr = float(json.loads((P0_V1 / "hover_threshold.json").read_text(encoding="utf-8"))["by_dataset"]["UAVDT"]["proposed_threshold_px"])
    tr = df[df.split == "train"].dropna(subset=["shift_1024"])
    x = np.log10(np.maximum(tr.shift_1024.values, 1e-3))
    g, gap = hv.gmm2(x), hv.largest_gap(x)          # sensitivity only: VisDrone's own two-mode cut
    df["ego_orb"] = np.where(df.shift_1024.isna(), None, np.where(df.shift_1024 < v1_thr, "hovering", "moving"))
    # (2) proxy threshold: maximises balanced agreement with the ORB label on TRAIN (midpoints of sorted TRAIN proxies)
    yt = (tr.shift_1024.values >= v1_thr).astype(int)
    pv = np.unique(tr.proxy_px.values)
    cand = (pv[1:] + pv[:-1]) / 2
    scores = np.array([balanced_agreement(yt, (tr.proxy_px.values >= c).astype(int)) for c in cand])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    proxy_thr = float(np.median(cand[best]))
    df["ego"] = np.where(df.proxy_px < proxy_thr, "hovering", "moving")
    chk = {}
    for sp in ("train", "val"):
        d = df[(df.split == sp) & df.ego_orb.notna()]
        a, b = (d.ego_orb == "moving").astype(int).values, (d.ego == "moving").astype(int).values
        chk[sp] = dict(n=int(len(d)), n_orb_hovering=int((a == 0).sum()), agreement=float(np.mean(a == b)), balanced=balanced_agreement(a, b),
                       kappa=cohen_kappa(a, b), spearman_proxy_vs_orb=float(spearmanr(d.proxy_px, d.shift_1024).statistic),
                       disagree=d[a != b][["seq", "proxy_px", "shift_1024"]].to_dict("records"))
    # (3) external check on UAVDT (post hoc data, read-only): proxy vs frozen v1 ORB shift
    ur = pd.read_parquet(P0_V1 / "rows_uavdt.parquet", columns=["split", "seq", "frame", "tid", "x", "y", "w", "h"])
    up = ann_proxy(ur, {s: 1024 for s in ur.seq.unique()})
    uo = pd.concat([pd.read_parquet(P0_V1 / "egomotion_seq.parquet")[["seq", "shift_px_median"]],
                    pd.read_parquet(ROOT / "results" / "p3" / "egomotion_seq_test.parquet")[["seq", "shift_px_median"]]])
    u = up.merge(uo, on="seq")
    ua = (u.shift_px_median >= v1_thr).astype(int).values
    ub = (u.proxy_px.values >= proxy_thr).astype(int)
    chk["uavdt_post_hoc"] = dict(n=int(len(u)), spearman_proxy_vs_orb=float(spearmanr(u.proxy_px, u.shift_px_median).statistic),
                                 agreement_at_visdrone_proxy_thr=float(np.mean(ua == ub)), balanced=balanced_agreement(ua, ub), kappa=cohen_kappa(ua, ub))
    df.to_csv(OUT.parent / "ego_visdrone.csv", index=False)
    res = dict(orb_reference=dict(method="frozen v1 ORB shift (p0_egomotion.process_seq), rescaled to 1024 px width; frozen v1 UAVDT threshold",
                                  threshold_px_1024=v1_thr, sensitivity_visdrone_gmm=g, sensitivity_visdrone_largest_gap=gap),
               proxy=dict(definition="mean over frame pairs of the 25th percentile of |centre displacement| of objects present in both frames "
                                     "(>= 5 objects), rescaled to 1024 px width", threshold_px_1024=proxy_thr, n_train_candidates_tied=int(len(best)),
                          best_balanced_train=float(scores.max())),
               check=chk, n_by_split_ego={f"{a}|{b}": int(v) for (a, b), v in df.groupby(["split", "ego"]).size().items()})
    (OUT.parent / "ego_visdrone.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str)[:4000])


def mbin(m):
    return pd.cut(m, [-np.inf, 5.5, 20.5, np.inf], labels=["1-5", "6-20", ">20"]).astype(str)


def events_table(group_filter=None):
    fr = pd.read_parquet(OUT / "frames_visdrone.parquet")
    last = fr.groupby("seq").frame.max()
    e3 = pd.read_parquet(OUT / "events_E3_visdrone.parquet")
    e3 = e3[(~e3.never_visible) & (e3.vis_def == "main")].copy()
    if group_filter is not None:
        e3 = e3[e3.category.isin(group_filter)]
    e3["seq_last"] = e3.seq.map(last)
    e3["birth_window"] = (~e3.left_censored.astype(bool)) & (e3.start <= e3.seq_last - W_BIRTH)
    e3["M_bin"] = mbin(e3.M_at_birth)
    ego = pd.read_csv(OUT.parent / "ego_visdrone.csv").set_index("seq").ego
    e3["ego"] = e3.seq.map(ego)
    return e3, fr


def power_prior():
    """sigma_eff of the per-event paired difference from the UAVDT post hoc sweep (TEST CI half-width x sqrt(n) / 1.96),
    used only to PLAN; the frozen rule recomputes it on VisDrone TRAIN after GO."""
    s = pd.read_csv(ROOT / "results" / "p7" / "v3_sweep.csv")
    s = s[(s.level == "yolo26s_1024") & s.lo.notna() & s.hi.notna() & (s.n_events_test >= 30)]
    sig = np.sqrt(s.n_events_test) * (s.hi - s.lo) / (2 * 1.959964)
    return dict(n_rows=int(len(s)), sigma_eff_median=float(sig.median()), sigma_eff_p75=float(sig.quantile(0.75)),
                sigma_eff_p90=float(sig.quantile(0.9)))


def n_required(sigma, delta=0.05, z_a=1.644854, z_b2=1.281552):
    """TOST, true difference 0, alpha = 0.05 per side (90 % CI), power 0.80: n = ((z_{1-a} + z_{1-b/2}) sigma / delta)^2."""
    return int(np.ceil(((z_a + z_b2) * sigma / delta) ** 2))


def cmd_counts():
    pr = power_prior()
    n_med, n_p75 = max(30, n_required(pr["sigma_eff_median"])), max(30, n_required(pr["sigma_eff_p75"]))
    out = dict(label="VisDrone2019-VID premise check, annotation only (no detector run; test-dev pixels not decoded)",
               fps_nominal=FPS_NOMINAL, W_birth=W_BIRTH, power_prior_uavdt_post_hoc=pr,
               n_min_events=dict(sigma_median=n_med, sigma_p75=n_p75, n_min_seq=3,
                                 rule="TOST delta=0.05, 90 % CI, power 0.80, true diff 0; n_min = max(30, ceil(((1.645+1.282) sigma_eff / 0.05)^2))"))
    parse = json.loads((OUT / "parse_visdrone.json").read_text(encoding="utf-8"))
    out["parse"] = {k: v for k, v in parse.items() if k != "seq_meta"}
    for name, filt in (("main_VEHICLE_p0", None), ("sens_4wheel", ["car", "van", "truck", "bus"])):
        e3, fr = events_table(filt)
        nfr = fr.groupby("seq").frame.max()
        ego = pd.read_csv(OUT.parent / "ego_visdrone.csv").set_index("seq").ego
        tab = []
        for sp in SPLITS + ("val+test-dev",):
            spl = ("val", "test-dev") if sp == "val+test-dev" else (sp,)
            for eg in ("hovering", "moving"):
                seqs = [s for s in nfr.index if ego.get(s) == eg and parse["seq_meta"][s]["split"] in spl]
                for mb in ("1-5", "6-20", ">20"):
                    d = e3[e3.split.isin(spl) & (e3.ego == eg) & (e3.M_bin == mb) & e3.birth_window]
                    dall = e3[e3.split.isin(spl) & (e3.ego == eg) & (e3.M_bin == mb)]
                    tab.append(dict(split=sp, ego=eg, M_bin=mb, n_seq_ego=len(seqs), n_frames_ego=int(nfr[seqs].sum()) if seqs else 0,
                                    n_seq_with_events=int(d.seq.nunique()), n_events=int(len(d)), n_events_no_window=int(len(dall)),
                                    D_median=float(d.D.median()) if len(d) else None,
                                    D_p10=float(d.D.quantile(0.1)) if len(d) else None, D_p90=float(d.D.quantile(0.9)) if len(d) else None,
                                    share_D_le_5=float((d.D <= 5).mean()) if len(d) else None,
                                    delta_min_tost=float((1.644854 + 1.281552) * pr["sigma_eff_median"] / np.sqrt(len(d))) if len(d) else None,
                                    enough_med=bool(len(d) >= n_med and d.seq.nunique() >= 3),
                                    enough_p75=bool(len(d) >= n_p75 and d.seq.nunique() >= 3)))
        t = pd.DataFrame(tab)
        t.to_csv(OUT.parent / f"p0_strata_{name}.csv", index=False)
        out[name] = tab
    (OUT.parent / "p0_visdrone.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(pr, n_med, n_p75)
    print(pd.read_csv(OUT.parent / "p0_strata_main_VEHICLE_p0.csv").drop(columns=["D_p10", "D_p90"]).to_string())


if __name__ == "__main__":
    {"parse": cmd_parse, "orb": cmd_orb, "ego": cmd_ego, "counts": cmd_counts}[sys.argv[1]]()
