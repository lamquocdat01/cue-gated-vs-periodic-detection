"""Run the frozen v1 dump / cue-trace code on VisDrone2019-VID (PREREG_28_v2 sec. 8).

Only change versus v1: the sequence list comes from the stage-1 VisDrone premise-check parse (results/p8b/p0/parse_visdrone.json) instead of
the empty v1 results/p0/parse_visdrone.json (VisDrone was absent in v1). Outputs go to $THS_DATASETS/_derived/28/{dumps,cues}.
Guard: split test-dev is refused until the local tag `prereg-28-v2-stage2` exists (stage-2 freeze before any test-dev pixel).
Run: .venv\\Scripts\\python.exe code\\p8c\\p8c_run.py dump  --detector yolo26s --imgsz 1024 --split train --device GPU --dataset visdrone
     .venv\\Scripts\\python.exe code\\p8c\\p8c_run.py cues  --dataset visdrone --split train --cues border_band,orb_lite_diff,raw_diff,tiny_det
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("THS_DATASETS", r"D:\Datasets")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p2"))
import p2_frames  # noqa: E402

p2_frames.P0 = ROOT / "results" / "p8b" / "p0"


def stage2_tag_exists():
    r = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", "prereg-28-v2-stage2"], capture_output=True, text=True)
    return r.stdout.strip() == "prereg-28-v2-stage2"


def main():
    cmd, rest = sys.argv[1], sys.argv[2:]
    split = rest[rest.index("--split") + 1] if "--split" in rest else "train"
    if split in ("test-dev", "all") and not stage2_tag_exists():
        sys.exit("test-dev refused: tag prereg-28-v2-stage2 does not exist yet")
    sys.argv = [cmd] + rest
    if cmd == "dump":
        import p2_dump
        if split == "test-dev" and "--allow-test" not in sys.argv:
            pass  # p2_dump locks only 'test'/'all'; test-dev is guarded above
        p2_dump.main()
    elif cmd == "cues":
        import p2_cue_trace
        p2_cue_trace.main()
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
