"""Data paths of the project — ONE single place for all of them.

Raw datasets, frames, weights and large dumps live outside the code repository: THS_DATASETS (default $THS_DATASETS).
  UAVDT_DIR    annotations/UAV-benchmark-MOTD_v1.0, annotations/UAVDT_attr, frames/UAV-benchmark-M, _zips/
  VISDRONE_DIR train/, val/, test-dev/ (each split: sequences/, annotations/), _zips/
  MODELS_DIR   yolo26s_visdrone_1024/ (export/ = Kaggle v2, official), yolo26s_visdrone_1024_v1_nms/ (v1, with NMS — not used),
               yolo26n_visdrone_1024/ (export/ = Kaggle v3; export_local/…_openvino_320 = tiny cue IR, exported locally),
               p2_bench/ (temporary COCO IR, benchmark without --real only), p2_test/ (COCO, unit tests only)
  DERIVED_DIR  dumps/<detector>_<imgsz>/<dataset>_<seq>.parquet, cues/, frames_cache/, hits/, audit_short/
Small results (< 200 MB) stay in ROOT/results. Run `python code/paths.py` to print the path table.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("THS_DATASETS", str(ROOT.parent / "Datasets")))  # release: set THS_DATASETS

UAVDT_DIR = DATASETS / "UAVDT"
UAVDT_GT = UAVDT_DIR / "annotations" / "UAV-benchmark-MOTD_v1.0"
UAVDT_ATTR = UAVDT_DIR / "annotations" / "UAVDT_attr"
UAVDT_FRAMES = UAVDT_DIR / "frames" / "UAV-benchmark-M"
UAVDT_ZIPS = UAVDT_DIR / "_zips"

VISDRONE_DIR = DATASETS / "VisDrone2019-VID"
VISDRONE_ZIPS = VISDRONE_DIR / "_zips"

MODELS_DIR = DATASETS / "_models" / "28"
BENCH_DIR = MODELS_DIR / "p2_bench"
TEST_MODELS_DIR = MODELS_DIR / "p2_test"
TINY_IR = MODELS_DIR / "yolo26n_visdrone_1024" / "export_local" / "yolo26n_visdrone_1024_openvino_320"  # cue tiny_det

DERIVED_DIR = DATASETS / "_derived" / "28"
DUMPS_DIR = DERIVED_DIR / "dumps"
CUES_DIR = DERIVED_DIR / "cues"
FRAMES_CACHE = DERIVED_DIR / "frames_cache"
HITS_DIR = DERIVED_DIR / "hits"
AUDIT_SHORT_DIR = DERIVED_DIR / "audit_short"

FIXTURES = ROOT / "tests" / "fixtures"


def visdrone_split(split):
    """Directory of one VisDrone-VID split (contains sequences/, annotations/).
    Standard: VISDRONE_DIR/<split>; the original name inside the zip, VISDRONE_DIR/VisDrone2019-VID-<split>, is also accepted."""
    d = VISDRONE_DIR / split
    alt = VISDRONE_DIR / f"VisDrone2019-VID-{split}"
    return alt if not d.exists() and alt.exists() else d


def model_dir(name):
    """Weights/export directory of one model (e.g. yolo26s_visdrone_1024)."""
    return MODELS_DIR / name


def ensure_layout():
    """Create the missing top-level directories (data subdirectories are not created)."""
    for d in (UAVDT_DIR / "annotations", UAVDT_DIR / "frames", UAVDT_ZIPS, VISDRONE_ZIPS, MODELS_DIR,
              DUMPS_DIR, CUES_DIR, FRAMES_CACHE, HITS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def describe():
    rows = [("THS_DATASETS", DATASETS), ("UAVDT_GT", UAVDT_GT), ("UAVDT_ATTR", UAVDT_ATTR), ("UAVDT_FRAMES", UAVDT_FRAMES),
            ("UAVDT_ZIPS", UAVDT_ZIPS), ("VISDRONE_DIR", VISDRONE_DIR)]
    rows += [(f"VISDRONE[{s}]", visdrone_split(s)) for s in ("train", "val", "test-dev")]
    rows += [("VISDRONE_ZIPS", VISDRONE_ZIPS), ("MODELS_DIR", MODELS_DIR), ("BENCH_DIR", BENCH_DIR), ("TEST_MODELS_DIR", TEST_MODELS_DIR),
             ("TINY_IR", TINY_IR), ("DUMPS_DIR", DUMPS_DIR), ("CUES_DIR", CUES_DIR), ("FRAMES_CACHE", FRAMES_CACHE), ("HITS_DIR", HITS_DIR),
             ("AUDIT_SHORT_DIR", AUDIT_SHORT_DIR), ("FIXTURES", FIXTURES)]
    w = max(len(k) for k, _ in rows)
    for k, p in rows:
        print(f"{k:<{w}}  {'OK ' if p.exists() else '-- '} {p}")
    return rows


if __name__ == "__main__":
    import sys
    if "--ensure" in sys.argv:
        ensure_layout()
    describe()
