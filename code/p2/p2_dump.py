"""Detector dump (OpenVINO IR via Ultralytics) on EVERY frame of every sequence → format A1.

paths.DUMPS_DIR/<name>/<dataset>_<seq>.parquet (frame, x, y, w, h, score, cls) + meta.json (t_ms median, sha256 weights).
Planned combinations: yolo26{s,n} × {640, 960, 1280} (paths.MODELS_DIR/<model>_visdrone_1024/export/...).
Resumes per sequence (skips sequences that already have a file).
Stores boxes with score ≥ --conf-min (default 0.05) so that the threshold can still be chosen later; no extra NMS
(YOLO26 is end-to-end).
While running, prints the estimated remaining time (median t_ms × remaining frames); before running, prints the estimate
from bench_openvino.json if present.
Run: python code/p2/p2_dump.py --model-dir <IR dir> --name yolo26s_640 --imgsz 640 [--device CPU|GPU] [--dataset uavdt]
     [--split train]
   or: python code/p2/p2_dump.py --detector yolo26s --imgsz 1024 --split train --device GPU --max-workers 1 --min-free-ram-gb 6
   (--detector → paths.MODELS_DIR/<det>_visdrone_1024/export/<det>_visdrone_1024_openvino_<imgsz>,
   --name defaults to <det>_<imgsz>).
Machine rule: one worker; before each sequence, check free RAM ≥ --min-free-ram-gb, otherwise stop (exit 4); re-run to resume.
Split test/all is locked until the PREREG freeze (--allow-test to unlock).
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "replay"))
from p2_dump_schema import DUMPS, write_dump, write_meta  # noqa: E402
from p2_frames import frame_paths, seqs_by_split  # noqa: E402
from p2_cues import ov_model_path  # noqa: E402


def sha256_dir(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file() and p.suffix in (".bin", ".xml", ".onnx", ".pt"):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


class OVDetector:
    def __init__(self, model_dir, imgsz, device="CPU", conf_min=0.05):
        from ultralytics import YOLO
        self.model = YOLO(str(ov_model_path(model_dir)), task="detect")  # alias junction if the Kaggle name is *_openvino_<s>
        self.imgsz, self.device, self.conf = imgsz, f"intel:{device.lower()}", conf_min

    def __call__(self, img):
        t = time.perf_counter()
        r = self.model.predict(img, imgsz=self.imgsz, device=self.device, conf=self.conf, verbose=False)[0]
        ms = (time.perf_counter() - t) * 1e3
        b = r.boxes
        if len(b) == 0:
            return pd.DataFrame(dict(x=[], y=[], w=[], h=[], score=[], cls=np.array([], int))), ms
        xyxy = b.xyxy.cpu().numpy()
        return pd.DataFrame(dict(x=xyxy[:, 0], y=xyxy[:, 1], w=xyxy[:, 2] - xyxy[:, 0], h=xyxy[:, 3] - xyxy[:, 1],
                                 score=b.conf.cpu().numpy(), cls=b.cls.cpu().numpy().astype(int))), ms


def dump_images(det, paths):
    """Run the detector on a list of images (frames 1..n) → (dump DataFrame, list of t_ms)."""
    parts, times = [], []
    for f, p in enumerate(paths, start=1):
        d, ms = det(str(p))
        d.insert(0, "frame", f)
        parts.append(d)
        times.append(ms)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["frame", "x", "y", "w", "h", "score", "cls"])
    return df, times


def drop_degenerate(df):
    """Drop degenerate boxes (w ≤ 0 or h ≤ 0 — e.g. yolo26n@1024 on M1202, box clipped at the edge) → (clean df, n dropped)."""
    bad = (df.w <= 0) | (df.h <= 0)
    return df[~bad].reset_index(drop=True), int(bad.sum())


def bench_estimate(name, device):
    p = ROOT / "results" / "p2" / "bench_openvino.json"
    if not p.exists():
        return None
    txt = p.read_text(encoding="utf-8")
    return f"(see {p.name} for ms/frame of {name} on {device})" if txt else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None, help="IR directory; leave empty when using --detector")
    ap.add_argument("--detector", default=None, help="e.g. yolo26s → Kaggle export in paths.MODELS_DIR")
    ap.add_argument("--name", default=None, help="default <detector>_<imgsz>")
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    ap.add_argument("--dataset", default="uavdt")
    ap.add_argument("--split", default="train", choices=["train", "test", "val", "test-dev", "all"])
    ap.add_argument("--conf-min", type=float, default=0.05)
    ap.add_argument("--max-workers", type=int, default=1, help="only 1 (one detector worker per machine)")
    ap.add_argument("--min-free-ram-gb", type=float, default=6.0)
    ap.add_argument("--allow-test", action="store_true", help="unlock split test/all (only after the PREREG freeze)")
    a = ap.parse_args()
    if a.max_workers != 1:
        sys.exit("--max-workers must be 1 (never run 2 detector workers at the same time)")
    if a.split in ("test", "all") and not a.allow_test:
        sys.exit(f"split={a.split} is locked until the PREREG freeze (--allow-test to unlock)")
    if a.model_dir is None:
        if a.detector is None:
            sys.exit("--model-dir or --detector required")
        sys.path.insert(0, str(ROOT / "code"))
        from paths import model_dir
        a.model_dir = model_dir(f"{a.detector}_visdrone_1024") / "export" / f"{a.detector}_visdrone_1024_openvino_{a.imgsz}"
    if a.name is None:
        a.name = f"{a.detector or Path(a.model_dir).name}_{a.imgsz}"
    if not Path(a.model_dir).exists():
        sys.exit(f"IR not found: {a.model_dir}")
    det = OVDetector(a.model_dir, a.imgsz, a.device, a.conf_min)
    outdir = DUMPS / a.name
    seqs = {s: sp for s, sp in seqs_by_split(a.dataset).items() if a.split == "all" or sp == a.split}
    todo = [(s, sp) for s, sp in sorted(seqs.items()) if not (outdir / f"{a.dataset}_{s}.parquet").exists()]
    n_left = sum(len(frame_paths(a.dataset, s, sp)) for s, sp in todo)
    print(f"{len(todo)} sequences, {n_left} frames left", bench_estimate(a.name, a.device) or "")
    meta_p = outdir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else dict(
        detector=Path(a.model_dir).name, imgsz=a.imgsz, weights_sha256=sha256_dir(a.model_dir), simulated=False, t_ms_median=None,
        n_frames={}, created=dt.datetime.now().isoformat(timespec="seconds"),
        params=dict(device=a.device, conf_min=a.conf_min, model_dir=str(a.model_dir), dataset=a.dataset), t_ms_all_median_by_seq={})
    all_ms = []
    import psutil
    for i, (s, sp) in enumerate(todo):
        free_gb = psutil.virtual_memory().available / 2**30
        if free_gb < a.min_free_ram_gb:
            print(f"STOP: free RAM {free_gb:.1f} GB < {a.min_free_ram_gb} GB before sequence {s}; re-run to resume", flush=True)
            sys.exit(4)
        paths = frame_paths(a.dataset, s, sp)
        if not paths:
            print("frames missing", s)
            continue
        df, ms = dump_images(det, paths)
        df, n_bad = drop_degenerate(df)
        meta.setdefault("n_degenerate_dropped", {})[s] = n_bad
        if n_bad:
            print(f"  {s}: dropped {n_bad} degenerate boxes (w/h ≤ 0)", flush=True)
        write_dump(outdir, a.dataset, s, df, len(paths))
        meta["n_frames"][s] = len(paths)
        meta.setdefault("t_ms_all_median_by_seq", {})[s] = float(np.median(ms))
        all_ms += ms
        meta["t_ms_median"] = float(np.median(all_ms))
        write_meta(outdir, meta)
        n_left -= len(paths)
        print(f"[{i + 1}/{len(todo)}] {s}: {len(df)} box, {np.median(ms):.1f} ms/frame, left ≈ {n_left * np.median(all_ms) / 3.6e6:.2f} h", flush=True)


if __name__ == "__main__":
    main()
