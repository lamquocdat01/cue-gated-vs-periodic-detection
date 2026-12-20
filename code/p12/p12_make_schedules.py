"""Board energy measurement — activation schedules for the Orin energy replay (descriptive, measured after the confirmatory tests).

Sequences: every VisDrone2019-VID test-dev sequence whose proxy ego label is "moving" (10 sequences), in name order. The frozen
operating point is the stage-2 TRAIN C2 selection of the cell (proxy | moving | >20 | main | L = 10) at budget a = 0.25, the only
budget at which all four cues have a testable V1 cell (results/p8c/stage3/cells_test.csv). Thresholds and R are read from
results/p8c/stage2/selections_train.json (hash-frozen in PREREG_28_v2_STAGE2_FREEZE.md); nothing is re-selected.

  gate_<cue>     fire[f] = (score_cue[f] >= theta) or (local_f % R == 0)       (zero refresh phase; p2_engine.refresh)
  periodic_<cue> fire[f] = f in {floor(k*S)} on each sequence (zero phase; p2_engine.periodic), S = 1 / (a_G + c_main[cue]),
                 a_G = activation of gate_<cue> on these sequences, c_main = the bench cue cost used by the paper (matched cost)
  det_all        detector on every frame;  cue_<cue> cue on every frame, no detector;  idle  neither.

Writes results/p12/schedules.json (per-frame 0/1 strings, frame list, sha256 of the inputs). Run: python code/p12/p12_make_schedules.py

Amendment 1 (ENERGY_PLAN_AMENDMENT_1.md): --ram-gb G keeps, of every sequence, the first floor(f * n_s) frames, with the one
fraction f = G / (raw bytes of all frames) for all sequences, so the decoded frames fit in the board's memory; gate decisions are
the same per-frame decisions restricted to these frames, and a_G, S and the periodic schedule are recomputed on them.
Writes results/p12/schedules_a1.json.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("THS_DATASETS", str(Path(__file__).resolve().parents[3] / "Datasets"))  # release: set THS_DATASETS
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from paths import CUES_DIR, visdrone_split  # noqa: E402

CUES = ["raw_diff", "border_band", "orb_lite_diff", "tiny_det"]
CELL = "proxy|moving|>20|main|10"
BUDGET = 0.25
OUT = ROOT / "results" / "p12"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ram_gb = float(sys.argv[sys.argv.index("--ram-gb") + 1]) if "--ram-gb" in sys.argv else None
    ego = pd.read_csv(ROOT / "results" / "p8b" / "ego_visdrone.csv")
    fr = pd.read_parquet(ROOT / "results" / "p8b" / "p0" / "frames_visdrone.parquet")
    split = fr.groupby("seq").split.first()
    nfr = fr.groupby("seq").frame.max().astype(int)
    seqs = sorted(s for s in ego[ego.ego == "moving"].seq if split.get(s) == "test-dev")
    sel_p = ROOT / "results" / "p8c" / "stage2" / "selections_train.json"
    s2_p = ROOT / "results" / "p8c" / "stage2" / "stage2_summary.json"
    sel = json.loads(sel_p.read_text(encoding="utf-8"))[CELL]["C2"]
    cmain = json.loads(s2_p.read_text(encoding="utf-8"))["cue_cost"]["main"]
    frames, starts = [], []
    for s in seqs:
        files = sorted(os.listdir(visdrone_split("test-dev") / "sequences" / s))
        assert len(files) == nfr[s], (s, len(files), nfr[s])
        starts.append(len(frames))
        frames += [f"{s}/{f}" for f in files]
    N = len(frames)
    local = np.concatenate([np.arange(nfr[s]) for s in seqs])
    keep, m_s, frac, nbytes = np.ones(N, bool), {s: int(nfr[s]) for s in seqs}, 1.0, {}
    if ram_gb:
        import cv2
        for s, st in zip(seqs, starts):
            nbytes[s] = int(cv2.imread(str(visdrone_split("test-dev") / "sequences" / frames[st])).nbytes)
        frac = ram_gb * 1e9 / sum(nbytes[s] * nfr[s] for s in seqs)
        m_s = {s: int(math.floor(frac * nfr[s])) for s in seqs}
        keep = np.concatenate([np.arange(nfr[s]) < m_s[s] for s in seqs])
    sched, meta = {}, {}
    for c in CUES:
        cfg = sel[f"{c}|{BUDGET}"]["cfg"]
        sc = []
        for s in seqs:
            t = pd.read_parquet(CUES_DIR / f"visdrone_{s}.parquet")
            u = t[t.cue == c].sort_values("frame")
            assert u.frame.tolist() == list(range(1, nfr[s] + 1)), (c, s)
            sc.append(u.score.values)
        sc = np.concatenate(sc)
        R = math.inf if cfg["R"] in ("inf", math.inf) else int(cfg["R"])
        g = (sc >= cfg["theta"]) | ((local % R == 0) if R != math.inf else False)
        g = g[keep]
        aG = float(g.mean())
        cost = aG + cmain[c]
        S = 1.0 / cost
        p = np.zeros(int(keep.sum()), bool)
        for s, st in zip(seqs, np.cumsum([0] + [m_s[s] for s in seqs])[:-1]):
            L = m_s[s]
            k = np.arange(int(math.ceil(L / S)) + 1)
            tt = np.floor(k * S + 1e-9).astype(int)
            p[st + tt[tt < L]] = True
        sched[f"gate_{c}"] = "".join("1" if x else "0" for x in g)
        sched[f"periodic_{c}"] = "".join("1" if x else "0" for x in p)
        meta[c] = dict(theta=cfg["theta"], R=cfg["R"], fire_rate_train=cfg["fire_rate"], a_gate=aG, c_main_bench=cmain[c],
                       matched_cost=cost, S=S, a_periodic=float(p.mean()), train_cost=sel[f"{c}|{BUDGET}"]["cost"])
    starts = [int(x) for x in np.cumsum([0] + [m_s[s] for s in seqs])[:-1]]
    frames = [f for f, k in zip(frames, keep) if k]
    N = len(frames)
    out = dict(cell=CELL, budget=BUDGET, seqs=seqs, n_frames=N, seq_starts=starts, frames=frames, schedules=sched, meta=meta,
               subset=dict(ram_gb=ram_gb, fraction=frac, frames_per_seq=m_s, bytes_per_frame=nbytes,
                           raw_gb=sum(nbytes.get(s, 0) * m_s[s] for s in seqs) / 1e9) if ram_gb else None,
               inputs={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in (sel_p, s2_p)},
               cue_trace_sha256={s: sha(CUES_DIR / f"visdrone_{s}.parquet") for s in seqs})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("schedules_a1.json" if ram_gb else "schedules.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(N, "frames,", len(seqs), "seqs")
    for c, m in meta.items():
        print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})


if __name__ == "__main__":
    main()
