"""A3 — scene overlap VisDrone-DET train vs VID test-dev with the frozen v1 script (code/p2/p2_scene_overlap.py, unchanged).

Only the output path (results/p8c/stage3/scene_overlap.json) and the probe set (VisDrone test-dev sequences, stage-1 parse) differ.
Threshold: p2_scene_overlap.MAX_HAMMING (= 6, v1). Refused before the stage-2 tag exists (reads test-dev pixels).
Run: .venv\\Scripts\\python.exe code\\p8c\\p8c_scene_overlap.py --det-train <VisDrone2019-DET-train/images>
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("THS_DATASETS", r"D:\Datasets")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p2"))
import p2_frames  # noqa: E402

p2_frames.P0 = ROOT / "results" / "p8b" / "p0"
import p2_scene_overlap as so  # noqa: E402
from p8c_run import stage2_tag_exists  # noqa: E402

OUT = ROOT / "results" / "p8c" / "stage3" / "scene_overlap.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-train", required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not stage2_tag_exists():
        sys.exit("refused: tag prereg-28-v2-stage2 does not exist yet")
    probes = [("visdrone", s, sp) for s, sp in p2_frames.seqs_by_split("visdrone").items() if sp == "test-dev"]
    out = so.run(a.det_train, probes, so.MAX_HAMMING)
    o = Path(a.out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
