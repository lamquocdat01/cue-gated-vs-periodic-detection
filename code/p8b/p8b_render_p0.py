"""VisDrone stage 1 — render the premise-check sample-size table (PREREG_28_v2 sec. 9) from results/p8b/p0_visdrone.json. Prints markdown."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "p8b"


def main():
    j = json.loads((R / "p0_visdrone.json").read_text(encoding="utf-8"))
    t = pd.DataFrame(j["main_VEHICLE_p0"])
    s4 = pd.DataFrame(j["sens_4wheel"]).set_index(["split", "ego", "M_bin"]).n_events
    piv = []
    for (eg, mb), d in t.groupby(["ego", "M_bin"], sort=False):
        d = d.set_index("split")
        cell = lambda sp: f"{d.loc[sp, 'n_events']} / {d.loc[sp, 'n_seq_with_events']}"
        piv.append(f"| {eg} | {mb} | {cell('train')} | {cell('val')} | {cell('test-dev')} | {cell('val+test-dev')} | "
                   f"{s4.loc[('test-dev', eg, mb)]} | {d.loc['test-dev', 'D_median'] if d.loc['test-dev', 'n_events'] else '—'} | "
                   f"{'yes' if d.loc['test-dev', 'n_events'] >= 30 and d.loc['test-dev', 'n_seq_with_events'] >= 3 else 'no'} |")
    seqs = t[t.M_bin == "1-5"].set_index(["split", "ego"])[["n_seq_ego", "n_frames_ego"]]
    print("| ego | M_bin | TRAIN ev / seq | VAL | TEST (test-dev) | VAL+TEST | TEST 4-wheel ev | TEST median D | TEST >= 30 ev & >= 3 seq |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(piv))
    print()
    print("Sequences / frames per ego stratum:", {f"{a}|{b}": f"{r.n_seq_ego} seq / {r.n_frames_ego} fr" for (a, b), r in seqs.iterrows()})
    print("n_min (TOST):", j["n_min_events"], "prior sigma:", j["power_prior_uavdt_post_hoc"])


if __name__ == "__main__":
    main()
