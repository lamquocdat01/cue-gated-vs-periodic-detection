"""VisDrone stage 2 — cue cost c on 200 VisDrone TRAIN frame pairs with the v1 protocol (code/p2/p2_bench_c_real.py, seed 42).

Reuses the v1 functions (sample_pairs, time_pairs, summarize, ratios) unchanged; only the frame source (VisDrone TRAIN, sequence list
from the stage-1 parse) and the detector set differ: denominators yolo26s@1024 GPU (main) and yolo26n@640 GPU (fast), the two branches
of PREREG v2. Cues: border_band, orb_lite_diff, raw_diff (cv2 1 thread = main number, as v1) and tiny_det yolo26n@320 (CPU, as the
v1 cue trace). Run after the dump queue (never two detector workers at once).
Run: .venv\\Scripts\\python.exe code\\p8c\\p8c_bench_c.py [--n 200] [--repeats 3]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("THS_DATASETS", r"D:\Datasets")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p2"))
import p2_frames  # noqa: E402

p2_frames.P0 = ROOT / "results" / "p8b" / "p0"
import cv2  # noqa: E402
from p2_bench_c_real import machine_state, ratios, sample_pairs, summarize, time_pairs  # noqa: E402
from p2_cues import TinyDet, border_band, orb_lite_diff, raw_diff  # noqa: E402
from p2_dump import OVDetector  # noqa: E402
from paths import MODELS_DIR, TINY_IR  # noqa: E402

OUT = ROOT / "results" / "p8c" / "stage2" / "bench_c_visdrone_train.json"
CV_CUES = {"raw_diff": raw_diff, "orb_lite_diff": orb_lite_diff, "border_band": border_band}
DETS = [("yolo26s", 1024), ("yolo26n", 640)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    split = "train"
    sf = {s: p2_frames.frame_paths("visdrone", s, sp) for s, sp in p2_frames.seqs_by_split("visdrone").items() if sp == split}
    pairs_meta = sample_pairs(sf, a.n, split)
    pairs = [(cv2.imread(str(p0)), cv2.imread(str(p1))) for _, _, p0, p1 in pairs_meta]
    print(f"{len(pairs)} TRAIN pairs from {len({m[0] for m in pairs_meta})} sequences", flush=True)
    tiny = TinyDet(TINY_IR, 320, "CPU")
    dets = {f"{d}_{s}": OVDetector(MODELS_DIR / f"{d}_visdrone_1024" / "export" / f"{d}_visdrone_1024_openvino_{s}", s, "GPU")
            for d, s in DETS}

    def timed(f):
        def g(prev, cur):
            t = time.perf_counter()
            f(prev, cur)
            return (time.perf_counter() - t) * 1e3
        return g

    runs, states = [], []
    thr0 = cv2.getNumThreads()
    for r in range(a.repeats):
        states.append(machine_state())
        m = {}
        cv2.setNumThreads(1)
        for name, fn in CV_CUES.items():
            m[name] = time_pairs(timed(fn), pairs, a.warmup)
        cv2.setNumThreads(thr0)
        m["tiny_det"] = time_pairs(timed(tiny), pairs, a.warmup)
        for name, det in dets.items():
            m[name] = time_pairs(timed(lambda p, c, det=det: det(c)), pairs, a.warmup)
        runs.append(m)
        print(r, json.dumps({k: round(v, 2) for k, v in m.items()}), flush=True)
    out = dict(split=split, n_pairs=len(pairs), seed=42, repeats=a.repeats, warmup=a.warmup,
               shapes=sorted({str(p[1].shape) for p in pairs}),
               timing="perf_counter around the call on decoded images (no JPEG read), as v1 p2_bench_c_real",
               machine_state=states, t_ms=summarize(runs),
               c_main=ratios(runs, "yolo26s_1024"), c_fast=ratios(runs, "yolo26n_640"),
               pairs=[dict(seq=s, frame=f) for s, f, _, _ in pairs_meta])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: round(v["c_median"], 4) for k, v in out["c_main"].items()}))


if __name__ == "__main__":
    main()
