"""Shared utilities: frame image paths per dataset/sequence + list of sequences per split (from the premise-check results)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from paths import UAVDT_FRAMES, visdrone_split  # noqa: E402

P0 = ROOT / "results" / "p0"


def frame_paths(dataset, seq, split=None):
    """List of images in frame order (frame 1 = element 0). Empty if frames are not available."""
    if dataset == "uavdt":
        d = UAVDT_FRAMES / seq
    else:
        d = visdrone_split(split) / "sequences" / seq
    return sorted(p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".png")) if d.exists() else []


def seqs_by_split(dataset):
    """{seq: split} from parse_<ds>.json (premise check)."""
    p = P0 / f"parse_{dataset}.json"
    if not p.exists():
        return {}
    meta = json.loads(p.read_text(encoding="utf-8")).get("seq_meta", {})
    return {s: m["split"] for s, m in meta.items()}
