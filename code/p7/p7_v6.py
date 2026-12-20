"""V6 (POST HOC theory) — screening threshold with finite refresh R and onset-age recall (theory_checks.jstar_v2) vs the v1
threshold J* = Tc/(w' - T rho) (R = inf, constant recall), over the evaluated deadlines and the v1 operating points.
r(a): TRAIN fit per prereg stratum (results/p7/v4_recall_params.json). Output: results/p7/v6_jstar.csv.
"""
import json
import math
import sys

import numpy as np
import pandas as pd

from p7_lib import CUES, FROZEN, MAIN, OUT, POST_HOC, ROOT

sys.path.insert(0, str(ROOT / "code"))
from theory_checks import a_gate, jstar_v2  # noqa: E402

STRATA = [("hovering", "6-20"), ("hovering", ">20"), ("moving", "6-20")]


def main():
    rho = json.loads((ROOT / "results" / "p2" / "channel_train.json").read_text(encoding="utf-8"))["rho_onset"]
    par = json.loads((OUT / "v4_recall_params.json").read_text(encoding="utf-8"))["by_stratum"]
    v1 = pd.read_csv(OUT / "v1_table1.csv").set_index("cue")
    rows = []
    w = 5
    for eg, mb in STRATA:
        r_a = np.asarray(par[f"{MAIN}|{eg}|{mb}"]["r_a"])
        for L in (3, 5, 10):
            T = L + 1
            for cue in CUES:
                c = FROZEN[cue]["c"]
                J = v1.loc[cue, "q_in_train"] - v1.loc[cue, "q_out_train_pooled"]
                a = v1.loc[cue, "table1_aG_column"]
                for R in (15, 30, 60, math.inf):
                    j1 = jstar_v2(T, w, math.inf, rho["5"], c)
                    j2 = jstar_v2(T, w, R, rho["5"], c, r_a)
                    j2c = jstar_v2(T, w, R, rho["5"], c)
                    rows.append(dict(ego=eg, M_bin=mb, L=L, T=T, R=("inf" if R == math.inf else R), cue=cue, c=c, J_train=J, a_total=a,
                                     low_budget_ok=bool(T * a <= 1), sparse_ok=bool(min(w, T) > T * rho["5"]),
                                     jstar_v1=j1, jstar_v2_refresh=j2c, jstar_v2_refresh_age=j2, rel_err_v1=(j1 - j2) / j2 if np.isfinite(j2) else np.nan,
                                     screen_v1_rejects=bool(J <= j1), screen_v2_rejects=bool(J <= j2)))
    df = pd.DataFrame(rows)
    df.insert(0, "label", POST_HOC)
    df.to_csv(OUT / "v6_jstar.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[df.R.astype(str) == "30"].round(4).to_string())
    print("rel. error of v1 J* vs v2 (R=30): min/max", df[df.R.astype(str) == "30"].rel_err_v1.min(), df[df.R.astype(str) == "30"].rel_err_v1.max())


if __name__ == "__main__":
    main()
