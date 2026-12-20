"""Cue-cost sensitivity analysis — macros and tables of the manuscript from results/p11 (post hoc sensitivity, not pre-registered).

Writes paper/v4/numbers_p11.tex (macros \\NumP...), tables/tab_p11_main.tex (main text) and
tables/tab_p11_s_kappa.tex, tables/tab_p11_s_low.tex (supplement). Every number in these files is a macro.
Run: .venv\\Scripts\\python.exe code\\p11\\p11_numbers.py [--out <dir>]
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "p11"
V2 = ROOT / "paper" / "v4"
if "--out" in __import__("sys").argv:                      # optional: --out <folder> (tables/ created there)
    V2 = Path(__import__("sys").argv[__import__("sys").argv.index("--out") + 1]).resolve()
(V2 / "tables").mkdir(parents=True, exist_ok=True)
CUES = ["raw_diff", "border_band", "orb_lite_diff", "tiny_det"]
CN = {"raw_diff": "raw difference", "border_band": "border band", "orb_lite_diff": "ORB-lite", "tiny_det": "tiny detector"}
CT = {"raw_diff": "Raw", "border_band": "Border", "orb_lite_diff": "Orb", "tiny_det": "Tiny", "oracle": "Oracle"}
KT = {0.0: "Zero", 0.1: "Tenth", 0.25: "Quarter", 0.5: "Half", 0.64: "Dump", 0.75: "ThreeQ", 1.0: "One"}
ST = {("hovering", ">20"): "HovDense", ("moving", "6-20"): "MovSix", ("moving", ">20"): "MovDense"}
BT = {0.10: "Low", 0.15: "Mid", 0.25: "High", 0.02: "Tiny", 0.05: "Small"}
TCUE = {"raw_diff": 6.70, "border_band": 7.07, "orb_lite_diff": 13.55, "tiny_det": 11.15}   # frozen bench t_cue (ms), read below
M = {}
SLAB = {"HovDense": "hov.\\ \\NumStratOverTwenty", "MovSix": "mov.\\ \\NumStratSixTwenty", "MovDense": "mov.\\ \\NumStratOverTwenty"}


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def add(k, v):
    assert k.isalpha(), k
    M["NumP" + k] = v


def verdict_counts(s):
    v = s.verdict_raw
    return dict(n=len(s), per=int((v == "periodic_better").sum()), gate=int((v == "gate_better").sum()),
                nr=int(v.isin(["inconclusive", "equivalent"]).sum()))


def main():
    d = pd.read_csv(R / "cells_p11.csv")
    rep = json.loads((R / "reproduction_check.json").read_text(encoding="utf-8"))
    dec = json.loads((R / "decode_time.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "results" / "p8c" / "stage2" / "stage2_summary.json").read_text(encoding="utf-8"))
    for c in CUES:
        TCUE[c] = s2["cue_t_ms"][c]
    sc = d[d.cell_type == "scored"]
    real = sc[sc.cue != "oracle"]
    # general
    add("ReproN", str(rep["n_matched"]))
    add("KappaDump", f2(0.64))
    add("KappaGridN", str(sorted(d.kappa.unique()).__len__()))
    add("DecodeMs", f"{dec['decode_ms_median']:.1f}")
    add("GapMs", f"{dec['gap_ms']:.1f}")
    add("GapShare", f"{100 * dec['gap_explained_share']:.0f}")
    add("UnexplMs", f"{dec['gap_ms'] - dec['decode_ms_median']:.1f}")
    # F1 (L = 10)
    f1 = real[real.family == "F1_breakeven"]
    for k, kt in KT.items():
        c = verdict_counts(f1[f1.kappa == k])
        for a, b in c.items():
            add(f"FOne{kt}{a.capitalize()}", str(b))
    allgate = int((real.verdict_raw == "gate_better").sum())
    add("GateWinsAll", str(allgate))
    add("RealScoredAll", str(len(real)))
    # break-even per cue x stratum x budget (largest kappa with hi95 >= 0)
    be_rows = []
    for (eg, mb), stg in ST.items():
        for a in (0.10, 0.15, 0.25):
            for c in CUES:
                x = f1[(f1.ego == eg) & (f1.M_bin == mb) & (f1.budget == a) & (f1.cue == c)].sort_values("kappa")
                ok = x[x.hi95 >= 0]
                win = x[x.lo95 > 0]
                be_rows.append(dict(ego=eg, M_bin=mb, budget=a, cue=c, kappa_ci=(float(ok.kappa.max()) if len(ok) else np.nan),
                                    kappa_win=(float(win.kappa.max()) if len(win) else np.nan), n_kappa=len(x)))
    be = pd.DataFrame(be_rows)
    be.to_csv(R / "breakeven.csv", index=False)
    lim = be[be.n_kappa > 0]
    add("SignalLimitedN", str(int(lim.kappa_ci.isna().sum())))
    add("BreakCellsN", str(len(lim)))
    add("BreakReachN", str(int(lim.kappa_ci.notna().sum())))
    kmax = lim.kappa_ci.max()
    top = lim[lim.kappa_ci == kmax].iloc[0]
    add("KappaCIMax", f2(kmax))
    add("KappaCIMaxMs", f"{kmax * TCUE[top.cue]:.1f}")
    add("KappaCIMaxCue", CN[top.cue])
    # oracle at L = 10
    o1 = sc[(sc.family == "F1_breakeven") & (sc.cue == "oracle")]
    oc = verdict_counts(o1)
    add("OrcOneGate", str(oc["gate"]))
    add("OrcOneN", str(oc["n"]))
    # F3 / F2 low-budget (test T(a_G + kappa c) < 1)
    for fam, ft in (("F3_short_L", "Three"), ("F2_long_L", "Two")):
        x = real[(real.family == fam) & (real.low_budget_test == True)]  # noqa: E712
        for k, kt in KT.items():
            c = verdict_counts(x[x.kappa == k])
            for a, b in c.items():
                add(f"F{ft}Low{kt}{a.capitalize()}", str(b))
        o = sc[(sc.family == fam) & (sc.cue == "oracle") & (sc.low_budget_test == True)]  # noqa: E712
        oc = verdict_counts(o)
        add(f"F{ft}OrcLowGate", str(oc["gate"]))
        add(f"F{ft}OrcLowN", str(oc["n"]))
    # theory agreement in F3 kappa = 1 low-budget cells (TRAIN reading of the same selection)
    tr = pd.read_csv(R / "train_selections.csv")
    key = ["family", "ego", "M_bin", "L", "budget", "cue", "kappa"]
    x = real[(real.family == "F3_short_L") & (real.kappa == 1.0) & (real.low_budget_test == True)].merge(  # noqa: E712
        tr[key + ["theory_sign", "J_train", "jstar_R"]], on=key, how="left")
    agree = int(((x.theory_sign.str.startswith("periodic")) & (x.verdict_raw == "periodic_better")).sum())
    add("TheoryAgree", str(agree))
    add("TheoryN", str(len(x)))
    add("JMax", f2(x.J_train.max()))
    add("JstarMin", f2(x.jstar_R.min()))
    add("JstarMax", f2(x.jstar_R.max()))
    tcost = real[(real.family == "F3_short_L") & (real.kappa == 1.0) & (real.low_budget_test == True)].T_cost_test  # noqa: E712
    add("TCostMin", f2(tcost.min()))
    add("TCostMax", f2(tcost.max()))
    # F2 at kappa = 1: defined cells
    f2k1 = d[(d.family == "F2_long_L") & (d.kappa == 1.0) & (d.cue != "oracle")]
    add("FTwoOneUndefined", str(int((f2k1.cell_type == "undefined_no_config").sum())))
    add("FTwoOneN", str(len(f2k1)))
    write_tables(f1, be, real, sc)
    lines = ["% GENERATED by code/p11/p11_numbers.py from results/p11 -- post hoc sensitivity, not pre-registered -- do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    (V2 / "numbers_p11.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(M), "macros")
    for k in sorted(M):
        print(k, M[k])


def write_tables(f1, be, real, sc):
    # main table: verdict counts by kappa, L = 10 cells and low-budget cells at L in {3, 5}
    rows = []
    for k, kt in KT.items():
        if k not in (0.0, 0.25, 0.64, 1.0):
            continue
        lab = {0.0: r"$0$ (free cue)", 0.25: r"\NumPKappaQuarter", 0.64: r"\NumPKappaDump{} (dump time base)", 1.0: r"$1$ (frozen $c$)"}[k]
        rows.append(f"{lab} & \\NumPFOne{kt}N & \\NumPFOne{kt}Per & \\NumPFOne{kt}Nr & \\NumPFOne{kt}Gate & "
                    f"\\NumPFThreeLow{kt}N & \\NumPFThreeLow{kt}Per & \\NumPFThreeLow{kt}Nr & \\NumPFThreeLow{kt}Gate \\\\")
    add("KappaQuarter", f2(0.25))
    t = [r"% GENERATED by code/p11/p11_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Post hoc sensitivity, not pre-registered (VisDrone test-dev, YOLO26-s, matched cost). Cue cost scaled to $\kappa c$; "
         r"each gate re-selected on TRAIN with the frozen rule for every $\kappa$. Counts of cue~$\times$~stratum~$\times$~budget cells by "
         r"verdict: per.\ = periodic better, n.r.\ = not resolved (unadjusted interval contains zero), gate = gate better. Low budget: "
         r"$T(a_G+\kappa c)<1$ on test-dev at $\Lmax\in\{\NumLmaxLThree,\NumLmaxLFive\}$.}",
         r"\label{tab:p11}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
         r"& \multicolumn{4}{c}{$\Lmax=\NumXLTen$ (all cells)} & \multicolumn{4}{c}{low budget, $\Lmax\in\{\NumLmaxLThree,\NumLmaxLFive\}$} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
         r"$\kappa$ & cells & per. & n.r. & gate & cells & per. & n.r. & gate \\", r"\midrule"] + rows + [
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V2 / "tables" / "tab_p11_main.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    # supplement: delta by kappa per cell at L = 10
    ks = sorted(KT)
    body = []
    for (eg, mb), stg in ST.items():
        for a in (0.10, 0.15, 0.25):
            for c in CUES:
                x = f1[(f1.ego == eg) & (f1.M_bin == mb) & (f1.budget == a) & (f1.cue == c)].set_index("kappa")
                cells = []
                for k in ks:
                    if k in x.index:
                        r = x.loc[k]
                        nm = f"Cell{stg}{BT[a]}{CT[c]}{KT[k]}"
                        add(nm, f2(r.delta))
                        mark = r"$^{*}$" if r.hi95 >= 0 else ""
                        cells.append(f"\\NumP{nm}{mark}")
                    else:
                        cells.append("--")
                b = be[(be.ego == eg) & (be.M_bin == mb) & (be.budget == a) & (be.cue == c)].iloc[0]
                if np.isfinite(b.kappa_ci):
                    nm = f"Be{stg}{BT[a]}{CT[c]}"
                    add(nm, f2(b.kappa_ci))
                    bec = f"\\NumP{nm}"
                else:
                    bec = "signal-limited"
                slab = SLAB[stg]
                blab = "\\NumXBudget" + {0.10: "Low", 0.15: "Mid", 0.25: "High"}[a]
                body.append(slab + " & " + blab + " & " + CN[c] + " & " + " & ".join(cells) + " & " + bec + " \\\\")
    for k, kt in KT.items():
        add(f"K{kt}", f2(k))
    hdr = " & ".join(f"\\NumPK{KT[k]}" for k in ks)
    t = [r"% GENERATED by code/p11/p11_numbers.py -- do not edit",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{Post hoc, not pre-registered: $\hat\Delta$ (miss of periodic minus miss of the gate; negative favours periodic) on "
         r"VisDrone test-dev, YOLO26-s, $\Lmax=\NumXLTen$, matched cost with cue cost $\kappa c$; the gate is re-selected on TRAIN for "
         r"each $\kappa$ (frozen rule). $^{*}$: the \NumCIPct{} interval contains zero. --: no gate configuration within the budget at "
         r"this $\kappa$. Last column: largest $\kappa$ of the grid at which the interval reaches zero; signal-limited: the interval "
         r"stays below zero even for a free cue. No cell favours a gate at any $\kappa$.}",
         r"\label{tab:sp11kappa}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lll" + "r" * len(ks) + r"l@{}}", r"\toprule",
         r"stratum & budget & cue & " + hdr + r" & $\kappa$ at zero \\", r"\midrule"] + body + [
         r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (V2 / "tables" / "tab_p11_s_kappa.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
    # supplement: low-budget cells, F2 and F3, counts by kappa (cues) + oracle
    body = []
    for fam, ft, lab in (("F3_short_L", "Three", r"$\Lmax\in\{\NumLmaxLThree,\NumLmaxLFive\}$, $a\in\{\NumXBudgetLow,\NumXBudgetMid,\NumXBudgetHigh\}$"),
                         ("F2_long_L", "Two", r"$\Lmax\in\{\NumPLTwenty,\NumPLThirty,\NumPLSixty\}$, $a\in\{\NumPBTiny,\NumPBSmall\}$")):
        body.append(r"\multicolumn{5}{@{}l}{" + lab + r"} \\")
        for k, kt in KT.items():
            body.append(f"\\quad $\\kappa=\\NumPK{kt}$ & \\NumPF{ft}Low{kt}N & \\NumPF{ft}Low{kt}Per & \\NumPF{ft}Low{kt}Nr & \\NumPF{ft}Low{kt}Gate \\\\")
        body.append(f"\\quad oracle & \\NumPF{ft}OrcLowN & -- & -- & \\NumPF{ft}OrcLowGate \\\\")
    add("LTwenty", "20")
    add("LThirty", "30")
    add("LSixty", "60")
    add("BTiny", "0.02")
    add("BSmall", "0.05")
    t = [r"% GENERATED by code/p11/p11_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Post hoc, not pre-registered: low-budget cells ($T(a_G+\kappa c)<1$ on test-dev), YOLO26-s, real cues re-selected on "
         r"TRAIN for each $\kappa$; counts by verdict (per.\ = periodic better, n.r.\ = not resolved, gate = gate better). At "
         r"$\Lmax\ge\NumPLTwenty$ no cue fits the budgets at $\kappa=1$ (\NumPFTwoOneUndefined{} of \NumPFTwoOneN{} cells undefined).}",
         r"\label{tab:sp11low}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"& cells & per. & n.r. & gate \\", r"\midrule"] + body + [
         r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V2 / "tables" / "tab_p11_s_low.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
