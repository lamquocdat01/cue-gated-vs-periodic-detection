"""POST HOC analysis — shared loaders for the post hoc analyses. Nothing here is confirmatory.

Reuses the frozen replay engine (code/p2/replay) and the TEST replay helpers (code/p3/p3_replay_test.py) read-only.
Builds, for one split, per ego timeline (hovering / moving):
  - E3 onset events (birth window, VISIBLE main), hit tables for the main (yolo26s_1024) and low (yolo26n_640) detectors
  - raw per-frame cue scores for the four eligible cues
Everything else (curves, sweeps, recall model) is computed by the V-scripts from these objects.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("THS_DATASETS", str(Path(__file__).resolve().parents[3] / "Datasets"))  # release: set THS_DATASETS
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p2" / "replay"))
sys.path.insert(0, str(ROOT / "code" / "p3"))
from paths import CUES_DIR  # noqa: E402
from p2_engine import BIG, EventSet, Timeline, load_events, onset_mask, periodic, refresh  # noqa: E402
from p3_replay_test import ego_map, hits_level  # noqa: E402

P0 = ROOT / "results" / "p0"
OUT = ROOT / "results" / "p7"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache"
CACHE.mkdir(exist_ok=True)
MAIN, LOW = "yolo26s_1024", "yolo26n_640"
CUES = ["border_band", "orb_lite_diff", "raw_diff", "tiny_det"]
FROZEN = json.loads((ROOT / "results" / "p3" / "replay_test_meta.json").read_text(encoding="utf-8"))["cues"]
FPS = 30
B, SEED = 1000, 42
POST_HOC = "POST HOC (analysis after the UAVDT TEST split was opened; not a confirmatory test)"


def load_split(split):
    fr = pd.read_parquet(P0 / "frames_uavdt.parquet")
    fr = fr[fr.split == split]
    n_frames = fr.groupby("seq").frame.max().to_dict()
    ego, thr = ego_map(split)
    E3 = load_events(split)["E3"].copy()
    E3["ego"] = E3.seq.map(ego)
    rows = pd.read_parquet(P0 / "rows_uavdt.parquet", columns=["split", "seq", "frame", "tid", "x", "y", "w", "h", "group"])
    rows = rows[(rows.group == "VEHICLE") & (rows.split == split)]
    rows = rows[rows.frame <= rows.seq.map(n_frames)]
    hits = {lv: hits_level(lv, rows, sorted(n_frames)) for lv in (MAIN, LOW)}
    return dict(split=split, n_frames=n_frames, ego=ego, E3=E3, hits=hits)


def cue_scores(tl, cue, n_frames):
    s = np.zeros(tl.G)
    t_ms = np.zeros(tl.G)
    for q in tl.seqs:
        t = pd.read_parquet(CUES_DIR / f"uavdt_{q}.parquet")
        t = t[(t.cue == cue) & (t.frame <= n_frames[q])].sort_values("frame")
        assert t.frame.nunique() == n_frames[q], (cue, q)
        s[tl.g(q, t.frame.values)] = t.score.values
        t_ms[tl.g(q, t.frame.values)] = t.t_ms.values
    return s, t_ms


def stratum(D, eg):
    """timeline + EventSets of one ego stratum."""
    seqs = sorted(s for s in D["n_frames"] if D["ego"].get(s) == eg)
    tl = Timeline({s: D["n_frames"][s] for s in seqs})
    ev = D["E3"][D["E3"].seq.isin(seqs)].reset_index(drop=True)
    es = {lv: EventSet(ev, D["hits"][lv], tl) for lv in (MAIN, LOW)}
    return tl, ev, es


def miss_vec(lat, L):
    """per-event miss probability averaged over phases; L = 'miss' → never detected inside the KPI window."""
    return 1.0 - ((lat < BIG) if L == "miss" else (lat <= L)).mean(axis=0)


def boot_W(n_seq, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seq, size=(B, n_seq))
    W = np.zeros((B, n_seq))
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n_seq)
    return W


def seq_mean_boot(values, seq_idx, n_seq, W):
    """point mean and (B,) bootstrap means by sequence (ratio estimator, same as p2_stats)."""
    s = np.bincount(seq_idx, weights=values, minlength=n_seq)
    n = np.bincount(seq_idx, minlength=n_seq).astype(float)
    return float(s.sum() / max(n.sum(), 1e-12)), (W @ s) / np.maximum(W @ n, 1e-12)


def ci(bs):
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(lo), float(hi)


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda x: None if (isinstance(x, float) and not math.isfinite(x)) else float(x)
                                     if isinstance(x, (np.floating, np.integer)) else str(x)), encoding="utf-8")
