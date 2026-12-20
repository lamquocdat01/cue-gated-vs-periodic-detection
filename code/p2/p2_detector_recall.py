"""Per-frame recall r of each detector level on UAVDT TRAIN (L8) → results/p2/detector_recall_train.json.

r = P(a VISIBLE ground-truth vehicle box (main definition of the premise check: occlusion ≠ 2 and out_of_view ≠ 2) in frame f is matched with ≥ 1 detection)
  matching: p2_match (IoU ≥ 0.5, one-to-one, greedy) over EVERY vehicle GT box; detection = every dumped box with
  score ≥ score_min.
  Author decision (01-10-2026): MAIN score_min = 0.25 (Ultralytics predict default = operating point);
  0.05 (= conf_min of the dump) and 0.50 = descriptive appendix. Earlier version with 0.05 as main:
  detector_recall_train_score005.json.
  Only frames within the GT range (M0207: 1–571). 95 % CI: bootstrap over sequences B = 1000, seed = 42 (L4).
r_levels format for p2_estimate_channel / p2_prereg_build: {"yolo26s_1024": r, ...} (main score_min).
Default --dumps: every level in LEVELS whose TRAIN sequences are all dumped (missing levels are listed under "missing").
Run: python code/p2/p2_detector_recall.py [--dumps yolo26s_1024 ...] [--score-min 0.25 0.05 0.5]   (first value = main)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "replay"))
sys.path.insert(0, str(ROOT / "code"))
from p2_match import match_seq  # noqa: E402
from paths import DUMPS_DIR  # noqa: E402

P0 = ROOT / "results" / "p0"
OUT = ROOT / "results" / "p2" / "detector_recall_train.json"
B, SEED = 1000, 42
SCORE_MAIN = 0.25
SCORES = [SCORE_MAIN, 0.05, 0.5]
LEVELS = ["yolo26s_1024", "yolo26n_1024", "yolo26s_640", "yolo26n_640"]


def recall_by_seq(gt, dets, split, score_min):
    """gt: {seq: DataFrame frame,tid,x,y,w,h,visible}; dets: {seq: dump DataFrame} → DataFrame seq, n_vis, n_hit."""
    assert split == "train", f"L8: TRAIN only (got split={split!r})"
    rows = []
    for s, g in gt.items():
        d = dets[s]
        h = match_seq(g, d[d.score >= score_min])
        vis = g[g.visible][["tid", "frame"]]
        n_hit = len(vis.merge(h.drop_duplicates(), on=["tid", "frame"]))
        rows.append(dict(seq=s, n_vis=len(vis), n_hit=n_hit))
    return pd.DataFrame(rows)


def pooled_ci(df, B_=B, seed=SEED):
    """pooled r = Σhit / Σvis; CI by bootstrap over sequences."""
    rng = np.random.default_rng(seed)
    v, h = df.n_vis.values, df.n_hit.values
    bs = []
    for _ in range(B_):
        i = rng.integers(0, len(df), len(df))
        bs.append(h[i].sum() / max(v[i].sum(), 1))
    return float(h.sum() / v.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="+", default=None)
    ap.add_argument("--score-min", type=float, nargs="+", default=SCORES)
    a = ap.parse_args()
    split = "train"
    meta = json.loads((P0 / "parse_uavdt.json").read_text(encoding="utf-8"))["seq_meta"]
    seqs = sorted(s for s, m in meta.items() if m["split"] == split)
    dumps = a.dumps or [n for n in LEVELS if all((DUMPS_DIR / n / f"uavdt_{s}.parquet").exists() for s in seqs)]
    rows = pd.read_parquet(P0 / "rows_uavdt.parquet", columns=["seq", "frame", "tid", "x", "y", "w", "h", "visible"])
    gt = {s: g for s, g in rows[rows.seq.isin(seqs)].groupby("seq")}
    gt = {s: g[g.frame <= meta[s]["n_frames"]] for s, g in gt.items()}
    out = dict(split=split, definition=__doc__.split(chr(10))[2].strip(), iou=0.5, B=B, seed=SEED, levels={}, r_levels={},
               r_levels_by_score={}, missing=[n for n in LEVELS if n not in dumps])
    for name in dumps:
        dets = {s: pd.read_parquet(DUMPS_DIR / name / f"uavdt_{s}.parquet") for s in seqs}
        lv = {}
        for sm in a.score_min:
            df = recall_by_seq(gt, dets, split, sm)
            r, ci = pooled_ci(df)
            lv[f"score>={sm}"] = dict(r=r, ci=ci, n_vis=int(df.n_vis.sum()), n_seq=len(df),
                                      r_seq_median=float((df.n_hit / df.n_vis).median()))
            out["r_levels_by_score"].setdefault(f"{sm:g}", {})[name] = r
            print(f"{name} score>={sm}: r = {r:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)
        out["levels"][name] = lv
        out["r_levels"][name] = lv[f"score>={a.score_min[0]}"]["r"]
    out["score_min_main"] = a.score_min[0]
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT, "missing:", out["missing"])


if __name__ == "__main__":
    main()
