"""Generate paper/v2/numbers_v2.tex, the v2 tables (paper/v2/tables/) and the cost–miss figure (paper/v2/figures/)
from the post hoc result files (results/p7) and the v2 theory checks (results/p8). v1 numbers stay in paper/numbers.tex.
Every macro is \\NumV<Name>; names are letters only. Never edit numbers_v2.tex by hand.
Run: .venv/Scripts/python.exe code/p8/p8_numbers.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "p2"))
from p2_numbers import Macros, fmt_dec, fmt_int, fmt_pct  # noqa: E402

P7 = ROOT / "results" / "p7"
P8 = ROOT / "results" / "p8"
V2 = ROOT / "paper" / "v2"
(V2 / "tables").mkdir(parents=True, exist_ok=True)
(V2 / "figures").mkdir(parents=True, exist_ok=True)
MAIN = "yolo26s_1024"
CUEK = {"border_band": "Border", "orb_lite_diff": "OrbLite", "raw_diff": "Raw", "tiny_det": "Tiny"}
CUEN = {"border_band": "border band", "orb_lite_diff": "ORB-lite diff.", "raw_diff": "raw diff.", "tiny_det": "tiny det."}
STR = [("hovering", "6-20", "HovSixToTwenty", "hov.\\ \\NumStratSixTwenty"), ("hovering", ">20", "HovOverTwenty", "hov.\\ \\NumStratOverTwenty"),
       ("moving", "6-20", "MovSixToTwenty", "mov.\\ \\NumStratSixTwenty")]
LW = {3: "Three", 5: "Five"}


def d3(x):
    return fmt_dec(float(x), 3)


def main():
    M = Macros()
    # ------------------------------------------------------------- V1 Table I
    M.sec("V1 Table I cost accounting (post hoc check)")
    t1 = pd.read_csv(P7 / "v1_table1.csv").set_index("cue")
    for cue, k in CUEK.items():
        r = t1.loc[cue]
        M.add(f"VOne{k}AGate", d3(r.a_gate_model_no_c))
        M.add(f"VOne{k}Sel", d3(r.table1_aG_column))
        M.add(f"VOne{k}Double", d3(r.reviewer_sum_aG_plus_c))
        M.add(f"VOne{k}TrainPooled", d3(r.replay_train_pooled))
        M.add(f"VOne{k}TestHov", d3(r.replay_test_hovering))
        M.add(f"VOne{k}TestMov", d3(r.replay_test_moving))
        M.add(f"VOne{k}TrainHov", d3(r.replay_train_hovering))
        M.add(f"VOne{k}TrainMov", d3(r.replay_train_moving))
    diff = float((t1.table1_aG_column - t1.replay_train_pooled).abs().max())
    M.add("VOneSelReplayMaxDiff", "$<10^{-4}$" if diff < 1e-4 else fmt_dec(diff, 5))
    M.add("VOneTestMaxStratumCost", d3(max(t1.replay_test_hovering.max(), t1.replay_test_moving.max())))
    # ------------------------------------------------------------- V5 counts and cell tiers
    M.sec("V5 counts (sparse strata) and tiers of the 72 cells")
    cnt = pd.DataFrame(json.loads((P7 / "v5_counts.json").read_text(encoding="utf-8"))["strata"])
    for eg, mb, k in (("hovering", "1-5", "HovOneFive"), ("moving", "1-5", "MovOneFive"), ("moving", ">20", "MovOverTwenty")):
        r = cnt[(cnt.ego == eg) & (cnt.M_bin == mb)].iloc[0]
        for sp in ("train", "test"):
            M.add(f"VCnt{k}{sp.capitalize()}Ev", fmt_int(r[f"n_events_{sp}"]))
            M.add(f"VCnt{k}{sp.capitalize()}Seq", fmt_int(r[f"n_seq_{sp}"]))
    cs = json.loads((P7 / "v5_cells_split.json").read_text(encoding="utf-8"))["cells"]
    M.add("VHTwoVacuous", fmt_int(cs["H2"]["n_vacuous"]))
    nt = cs["H3-H5"]["n_testable"] + cs["H8"]["n_testable"]
    vc = {k: cs["H3-H5"]["verdicts"].get(k, 0) + cs["H8"]["verdicts"].get(k, 0) for k in ("correct", "wrong", "inconclusive")}
    M.add("VTestable", fmt_int(nt))
    M.add("VTestableCorrect", fmt_int(vc["correct"]))
    M.add("VTestableWrong", fmt_int(vc["wrong"]))
    M.add("VTestableInconcl", fmt_int(vc["inconclusive"]))
    M.add("VTestableShareCorrect", fmt_pct(vc["correct"] / (vc["correct"] + vc["wrong"])))
    M.add("VHTwoMissGMin", fmt_pct(cs["H2"]["miss_G_range"][0]))
    M.add("VHTwoMissGMax", fmt_pct(cs["H2"]["miss_G_range"][1]))
    M.add("VGateAdvPredN", fmt_int(len(cs["H3-H5"]["pred_gate_advantage"])))
    # ------------------------------------------------------------- V2 attainable targets / iso-miss
    M.sec("V2 cost-miss on the attainable range (post hoc)")
    iso = pd.read_csv(P7 / "v2_isomiss.csv")
    M.add("VMargin", fmt_pct(0.05, 0))
    rows_tab = []
    per_meet = 0
    for eg, mb, k, lab in STR:
        for L in (3, 5):
            d = iso[(iso.ego == eg) & (iso.M_bin == mb) & (iso.level == MAIN) & (iso.L == L)]
            p = d[d.policy == "periodic"].iloc[0]
            g = d[d.policy == "gate"]
            n_reach = int(g.cost_train.notna().sum())
            nm = f"V{k}L{LW[L]}"
            M.add(nm + "FloorTrain", fmt_pct(p.floor_train))
            M.add(nm + "FloorTest", fmt_pct(p.floor_test))
            M.add(nm + "Eps", fmt_pct(p.eps_train))
            M.add(nm + "PerCost", d3(p.cost_train))
            M.add(nm + "PerMissTest", fmt_pct(p.miss_test))
            M.add(nm + "GateReach", fmt_int(n_reach))
            per_meet += int(bool(p.meets_eps_test))
            rows_tab.append((lab, L, nm, bool(p.meets_eps_test)))
    gall = iso[(iso.policy == "gate") & iso.M_bin.isin(["6-20", ">20"]) & ~((iso.ego == "moving") & (iso.M_bin == ">20"))]
    M.add("VGateReachEpsN", fmt_int(int(gall.cost_train.notna().sum())))
    M.add("VGateReachEpsTotal", fmt_int(len(gall)))
    M.add("VPerMeetsTestN", fmt_int(per_meet))
    M.add("VPerMeetsTestTotal", fmt_int(len(rows_tab)))
    pc = gall.merge(iso[iso.policy == "periodic"][["ego", "M_bin", "level", "L", "cost_train"]], on=["ego", "M_bin", "level", "L"], suffixes=("", "_per"))
    pm = iso[(iso.policy == "periodic") & (iso.level == MAIN) & iso.M_bin.isin(["6-20", ">20"]) & ~((iso.ego == "moving") & (iso.M_bin == ">20"))]
    M.add("VPerCostMin", d3(pm.cost_train.min()))
    M.add("VPerCostMax", d3(pm.cost_train.max()))
    lines = [r"% GENERATED by code/p8/p8_numbers.py -- do not edit",
             r"\begin{table}[t]", r"\centering",
             r"\caption{Post hoc: attainable latency-miss targets (UAVDT, main detector). The target is fixed on TRAIN as the floor (detector on every frame) plus \NumVMargin. Periodic: cheapest TRAIN stride meeting the target, evaluated on TEST. Gate: number of the four cues for which any of the \NumVSweepConfigsPerCue{} TRAIN configurations ($\theta\times R$) meets the target on TRAIN.}",
             r"\label{tab:isomiss}", r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r"stratum & $\Lmax$ & \multicolumn{2}{c}{floor} & target & \multicolumn{2}{c}{periodic} & meets & gates \\", r" & & TR & TE & & cost & miss TE & TE & reach. \\", r"\midrule"]
    for lab, L, nm, meets in rows_tab:
        lines.append(f"{lab} & \\NumLmaxL{LW[L]} & \\{('Num' + nm)}FloorTrain & \\{('Num' + nm)}FloorTest & \\{('Num' + nm)}Eps & \\{('Num' + nm)}PerCost & \\{('Num' + nm)}PerMissTest & {'yes' if meets else 'no'} & \\{('Num' + nm)}GateReach \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V2 / "tables" / "tab_v2_isomiss.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # ------------------------------------------------------------- V3 sweep
    M.sec("V3 threshold x refresh sweep (post hoc)")
    sw = pd.read_csv(P7 / "v3_sweep.csv")
    th = json.loads((P7 / "cache" / "thetas.json").read_text(encoding="utf-8"))
    M.add("VSweepThetaN", fmt_int(len(th["border_band"]["theta"]) + 1))
    M.add("VSweepRN", fmt_int(sw.R.nunique()))
    M.add("VSweepConfigsPerCue", fmt_int((len(th["border_band"]["theta"]) + 1) * sw.R.nunique()))
    M.add("VSweepFireMin", fmt_pct(min(th["border_band"]["fire_rate"]), 0))
    M.add("VSweepFireMax", fmt_pct(max(th["border_band"]["fire_rate"]), 0))
    oc = sw.outcome.value_counts()
    M.add("VSweepN", fmt_int(len(sw)))
    M.add("VSweepGateWins", fmt_int(oc.get("gate wins", 0)))
    M.add("VSweepPerWins", fmt_int(oc.get("periodic wins", 0)))
    M.add("VSweepTies", fmt_int(oc.get("tie", 0)))
    M.add("VSweepMaxDelta", fmt_dec(sw.delta.max(), 3))
    sm = sw[sw.level == MAIN]
    M.add("VSweepMainN", fmt_int(len(sm)))
    M.add("VSweepMainTies", fmt_int(int((sm.outcome == "tie").sum())))
    M.add("VSweepMainMedianDelta", fmt_dec(sm.delta.median(), 3))
    sel = pd.read_csv(P7 / "v3_selected.csv")
    sel = sel[sel.outcome.notna()]
    so = sel.outcome.value_counts()
    M.add("VSelN", fmt_int(len(sel)))
    M.add("VSelGateWins", fmt_int(so.get("gate wins", 0)))
    M.add("VSelPerWins", fmt_int(so.get("periodic wins", 0)))
    M.add("VSelTies", fmt_int(so.get("tie", 0)))
    M.add("VSelBudget", fmt_dec(0.25, 2))
    cm = pd.read_csv(P7 / "v2_cost_miss.csv")
    fr = cm[(cm.policy == "gate_trainsel") & cm.M_bin.isin(["6-20", ">20"]) & ~((cm.ego == "moving") & (cm.M_bin == ">20"))]
    fo = np.where(fr.delta_lo > 0, "g", np.where(fr.delta_hi < 0, "p", "t"))
    M.add("VFrontN", fmt_int(len(fr)))
    M.add("VFrontGateWins", fmt_int(int((fo == "g").sum())))
    M.add("VFrontTies", fmt_int(int((fo == "t").sum())))
    M.add("VFrontBudgetMin", fmt_dec(0.05, 2))
    M.add("VFrontBudgetMax", fmt_dec(0.50, 2))
    # ------------------------------------------------------------- V4 recall model
    M.sec("V4 recall model (post hoc)")
    par = json.loads((P7 / "v4_recall_params.json").read_text(encoding="utf-8"))["by_stratum"]
    for eg, mb, k, lab in STR:
        p = par[f"{MAIN}|{eg}|{mb}"]
        M.add(f"VRec{k}N", fmt_int(p["n_events"]))
        M.add(f"VRec{k}RZero", d3(p["r_onset"]))
        M.add(f"VRec{k}RBar", d3(p["r_frame_mean"]))
        M.add(f"VRec{k}PHitMiss", d3(p["p_hit_after_miss"][0]))
        M.add(f"VRec{k}KappaOne", fmt_dec(p["kappa"][0], 1))
        M.add(f"VRec{k}KappaTen", fmt_dec(p["kappa"][9], 1))
    pt = par[f"{MAIN}|TEST_pooled_descriptive"]
    M.add("VRecTestRZero", d3(pt["r_onset"]))
    M.add("VRecTestRBar", d3(pt["r_frame_mean"]))
    M.add("VRecTestPHitMiss", d3(pt["p_hit_after_miss"][0]))
    M.add("VRecTestKappaOne", fmt_dec(pt["kappa"][0], 1))
    kap1 = [par[f"{MAIN}|{eg}|{mb}"]["kappa"][0] for eg, mb, _, _ in STR]
    M.add("VRecKappaMin", fmt_dec(min(kap1), 1))
    M.add("VRecKappaMax", fmt_dec(max(kap1), 1))
    phm = [par[f"{MAIN}|{eg}|{mb}"]["p_hit_after_miss"][0] for eg, mb, _, _ in STR]
    rz = [par[f"{MAIN}|{eg}|{mb}"]["r_onset"] for eg, mb, _, _ in STR]
    M.add("VRecPHitMissMin", d3(min(phm)))
    M.add("VRecPHitMissMax", d3(max(phm)))
    M.add("VRecRZeroMin", d3(min(rz)))
    M.add("VRecRZeroMax", d3(max(rz)))
    s4 = json.loads((P7 / "v4_summary.json").read_text(encoding="utf-8"))
    for v, k in (("frozen", "Frozen"), ("age", "Age"), ("dep", "Dep"), ("full", "Full")):
        s = s4[v]
        M.add(f"VMod{k}MaeD", d3(s["mae_delta"]))
        M.add(f"VMod{k}MaeP", d3(s["mae_miss_P"]))
        M.add(f"VMod{k}MaeG", d3(s["mae_miss_G"]))
        M.add(f"VMod{k}MaeDD", d3(s["mae_ddelta_H8"]))
        M.add(f"VMod{k}Sign", fmt_pct(s["sign_agree"]))
        M.add(f"VMod{k}GateWinPred", fmt_int(s["n_pred_gate_win"]))
        sv = s4["const"] if v == "frozen" else s
        M.add(f"VMod{k}MaeFloor", d3(sv["mae_floor_iso"]))
        M.add(f"VMod{k}EpsUnattain", fmt_int(sv["n_iso"] - sv["n_eps_attainable_pred"]))
    M.add("VModNIso", fmt_int(s4["full"]["n_iso"]))
    M.add("VModNMatched", fmt_int(24))
    lines = [r"% GENERATED by code/p8/p8_numbers.py -- do not edit", r"\begin{table}[t]", r"\centering",
             r"\caption{Post hoc recall model. Top: TRAIN estimates for the main detector (onset recall $r(0)$, mean recall over the window $\bar r$, $p_{h|m}=P(\text{hit at }t{+}1\mid\text{miss at }t)$, dependence ratio $\kappa(g)$). Bottom: mean absolute error of the predictions for the \NumVModNMatched{} matched-cost cells, the H8 cells and the floors of the \NumVModNIso{} iso-KPI cells on TEST, and the number of iso-KPI cells in which the \NumFzEpsMain{} target is predicted unattainable.}",
             r"\label{tab:recall}", r"\scriptsize", r"\setlength{\tabcolsep}{2.0pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"stratum & $n$ & $r(0)$ & $\bar r$ & $p_{h|m}$ & $\kappa(1)$ & $\kappa(10)$ \\", r"\midrule"]
    for eg, mb, k, lab in STR:
        lines.append(f"{lab} & \\NumVRec{k}N & \\NumVRec{k}RZero & \\NumVRec{k}RBar & \\NumVRec{k}PHitMiss & \\NumVRec{k}KappaOne & \\NumVRec{k}KappaTen \\\\")
    lines += [r"\midrule", r"MAE of: & $\Delta$ & $\miss_P$ & $\miss_G$ & $\Delta\Delta$ & floor & unatt. \\", r"\midrule"]
    for k, lab in (("Frozen", "const.\\ $r$"), ("Age", "$r(a)$"), ("Dep", "$\\kappa(g)$"), ("Full", "$r(a)$, $\\kappa(g)$")):
        lines.append(f"{lab} & \\NumVMod{k}MaeD & \\NumVMod{k}MaeP & \\NumVMod{k}MaeG & \\NumVMod{k}MaeDD & \\NumVMod{k}MaeFloor & \\NumVMod{k}EpsUnattain \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V2 / "tables" / "tab_v2_recall.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # ------------------------------------------------------------- V5 timing model
    M.sec("V5 timing model (post hoc, model)")
    tm = {}
    for tag, f in (("", "v5_timing.csv"), ("Fast", "v5_timing_s80.1ms.csv"), ("Faster", "v5_timing_s64.9ms.csv")):
        t = pd.read_csv(P7 / f)
        t = t[t.queue == "latest"].groupby(["policy", "L"])[["miss_frame_index", "miss_result_time", "dropped_share", "utilisation"]].mean()
        tm[tag] = t
        for pol, pk in (("gate", "Gate"), ("periodic", "Per")):
            for L in (3, 5):
                r = t.loc[(pol, L)]
                M.add(f"VTim{tag}{pk}L{LW[L]}Frame", fmt_pct(r.miss_frame_index))
                M.add(f"VTim{tag}{pk}L{LW[L]}Time", fmt_pct(r.miss_result_time))
            M.add(f"VTim{tag}{pk}Drop", fmt_pct(t.loc[(pol, 3)].dropped_share))
            M.add(f"VTim{tag}{pk}Util", fmt_pct(t.loc[(pol, 3)].utilisation))
    import re as _re
    v1n = (ROOT / "paper" / "numbers.tex").read_text(encoding="utf-8")
    det_ms = float(_re.search(r"\\newcommand\{\\NumTestDumpMsMain\}\{([0-9.]+)\}", v1n).group(1))  # TEST dump mean = TIMING_DET_MS default
    alt = sorted((float(_re.search(r"_s([0-9.]+)ms", f.name).group(1)) for f in P7.glob("v5_timing_s*ms.csv")), reverse=True)
    fps = 30.0  # UAVDT capture rate (paper macro NumUAVDTFps)
    M.add("VTimDetMs", fmt_dec(det_ms, 1))
    M.add("VTimDetMsFast", fmt_dec(alt[0], 1))
    M.add("VTimDetMsFaster", fmt_dec(alt[1], 1))
    M.add("VTimDeadlineThree", fmt_int(round(3 / fps * 1000)))
    M.add("VTimDeadlineFive", fmt_int(round(5 / fps * 1000)))
    M.add("VTimMaxRealTimeAct", fmt_dec(1000 / fps / det_ms, 2))  # largest activation a single server sustains in real time
    bench = json.loads((ROOT / "results" / "p2" / "bench_real" / "bench_c_real.json").read_text(encoding="utf-8"))
    M.add("VBenchDetMs", fmt_dec(float(bench["t_ms"][bench["denominator"]]["median"]), 1))  # denominator of the cue cost c
    lines = [r"% GENERATED by code/p8/p8_numbers.py -- do not edit", r"\begin{table}[t]", r"\centering",
             r"\caption{Post hoc timing model on UAVDT TEST (frozen operating points, averaged over the four cues and three strata). Detector \NumVTimDetMs{} ms per run on one server with a one-frame buffer (newer run frames replace a waiting one); cue on a separate processor. ``Frame'': latency counted in captured frames (definition of the replay); ``result'': the detection must be available by the deadline (\NumVTimDeadlineThree{} and \NumVTimDeadlineFive{} ms). A model with constant service time, not a live-stream measurement.}",
             r"\label{tab:timing}", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"policy & \multicolumn{2}{c}{$\Lmax=\NumLmaxLThree$ miss} & \multicolumn{2}{c}{$\Lmax=\NumLmaxLFive$ miss} & dropped & busy \\",
             r" & frame & result & frame & result & runs & share \\", r"\midrule"]
    for pk, lab in (("Gate", "gate $\\vee$ refresh"), ("Per", "periodic")):
        lines.append(f"{lab} & \\NumVTim{pk}LThreeFrame & \\NumVTim{pk}LThreeTime & \\NumVTim{pk}LFiveFrame & \\NumVTim{pk}LFiveTime & \\NumVTim{pk}Drop & \\NumVTim{pk}Util \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V2 / "tables" / "tab_v2_timing.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # ------------------------------------------------------------- V6 screening with refresh
    M.sec("V6 screening with finite refresh (post hoc theory)")
    v6 = pd.read_csv(P7 / "v6_jstar.csv")
    v30 = v6[v6.R.astype(float) == 30.0]
    M.add("VJsRelErrMin", fmt_pct(-v30.rel_err_v1.max()))
    M.add("VJsRelErrMax", fmt_pct(-v30.rel_err_v1.min()))
    M.add("VJsCells", fmt_int(len(v30)))
    M.add("VJsVerdictChanged", fmt_int(int((v30.screen_v1_rejects != v30.screen_v2_rejects).sum())))
    M.add("VJsR", fmt_int(30))
    M.add("VJsLowBudgetN", fmt_int(int(v30.low_budget_ok.astype(str).str.lower().eq("true").sum())))
    M.add("VJsSparseN", fmt_int(int(v30.sparse_ok.astype(str).str.lower().eq("true").sum())))
    cells = pd.read_csv(ROOT / "results" / "p3" / "cells_test.csv")
    M.add("VHolmN", fmt_int(int(cells.p_holm.notna().sum())))
    rr = cells[(cells.hypothesis == "H3/H5") & (cells.cue == "raw_diff") & (cells.ego == "hovering") & (cells.M_bin == "6-20") & (cells.kpi.astype(str) == "3")]
    M.add("VRawHovLThreeHiFine", fmt_dec(float(rr.hi.iloc[0]), 4))
    h8 = cells[cells.hypothesis == "H8"]
    M.add("VHEightObsPosN", fmt_int(int((h8.obs_value > 0).sum())))
    M.add("VHEightPredNoneN", fmt_int(int((h8.sign_pred != "+").sum())))
    tc = json.loads((P8 / "theory_checks_v2.json").read_text(encoding="utf-8"))
    M.add("VThChecks", fmt_int(tc["n_checks"]))
    M.add("VThChecksPassed", fmt_int(sum(c["passed"] for c in tc["checks"])))
    # ------------------------------------------------------------- frozen-table v2 (Table I with both costs)
    lines = [r"% GENERATED by code/p8/p8_numbers.py -- do not edit", r"\begin{table*}[t]", r"\centering",
             r"\caption{Frozen operating points (UAVDT TRAIN, \NumFzTrainSeq{} sequences) and their cost. $\theta^*$ maximises $J=q_{in}-q_{out}$ at $w=\NumFzW$ subject to a total cost $a_G+c\le\NumFzAMax$, where $a_G$ is the detector activation of gate $\vee$ refresh ($R=\NumFzR$) from Proposition~\ref{prop:g1} with the pooled TRAIN channel and $c$ the cue cost. ``Sel.'': total cost $a_G+c$ used at selection; ``replay'': realised cost $a_G+c$ when the frozen schedule is replayed, pooled over TRAIN and per ego stratum on TEST. Pre-registered (tag \NumFzTag); replay costs post hoc.}",
             r"\label{tab:frozen}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
             r"cue & $\theta^*$ & $q_{in}$ & $q_{out}$ & $J$ & $c$ & $a_G$ & sel. & \multicolumn{3}{c}{replay $a_G{+}c$} \\",
             r"\cmidrule(l){9-11}", r" & & & & & & & $a_G{+}c$ & TRAIN & TEST hov. & TEST mov. \\", r"\midrule"]
    fz = {"border_band": "Border", "orb_lite_diff": "OrbLite", "raw_diff": "Raw", "tiny_det": "Tiny"}
    for cue, k in CUEK.items():
        f = fz[cue]
        lines.append(f"{CUEN[cue]} & \\NumFzCue{f}Theta & \\NumFzCue{f}QIn & \\NumFzCue{f}QOut & \\NumFzCue{f}J & \\NumFzCue{f}C & \\NumVOne{k}AGate & \\NumVOne{k}Sel & \\NumVOne{k}TrainPooled & \\NumVOne{k}TestHov & \\NumVOne{k}TestMov \\\\")
    lines += [r"ORB diff.\ (full) & \multicolumn{4}{c}{excluded: $c\ge 1$ (Thm.~\ref{thm:g3})} & \NumFzCueEgoCompC{} & \multicolumn{5}{c}{--} \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (V2 / "tables" / "tab_v2_frozen.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = M.render("% GENERATED by code/p8/p8_numbers.py from results/p7 and results/p8 (post hoc) -- do not edit")
    (V2 / "numbers_v2.tex").write_text(out, encoding="utf-8")
    print(f"numbers_v2.tex: {len(M.items)} macros")
    figure(cm)


def figure(cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"border_band": "#1f77b4", "orb_lite_diff": "#d62728", "raw_diff": "#2ca02c", "tiny_det": "#9467bd"}
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.3), sharex=True, sharey=True)
    for j, (eg, mb, k, lab) in enumerate(STR):
        for i, L in enumerate((3, 5)):
            ax = axs[i, j]
            d = cm[(cm.ego == eg) & (cm.M_bin == mb) & (cm.level == MAIN) & (cm.L == L)]
            for sp, ls, lw in (("train", ":", 1.0), ("test", "-", 1.3)):
                q = d[(d.policy == "periodic") & (d.split == sp)].sort_values("cost")
                ax.plot(q.cost, q.miss, ls, color="k", lw=lw, label=f"periodic {sp.upper()}")
                if sp == "test":
                    ax.fill_between(q.cost, q.miss_lo, q.miss_hi, color="k", alpha=0.12, lw=0)
            for cue, col in cols.items():
                g = d[(d.policy == "gate_trainsel") & (d.cue == cue)].sort_values("cost")
                ax.errorbar(g.cost, g.miss, yerr=[g.miss - g.miss_lo, g.miss_hi - g.miss], fmt="o-", ms=2.5, lw=0.7, color=col, capsize=1.2,
                            elinewidth=0.6, label=CUEN[cue])
            ax.set_xscale("log")
            ax.set_xlim(0.035, 1.05)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3, lw=0.4)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f"{eg}, M {mb}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"onset miss, L = {L}", fontsize=8)
            if i == 1:
                ax.set_xlabel("cost (detector-equivalents per frame)", fontsize=7)
    axs[0, 2].legend(fontsize=5.5, loc="lower left")
    fig.tight_layout(pad=0.4)
    fig.savefig(ROOT / "paper" / "v2" / "figures" / "fig_v2_costmiss.pdf")
    fig.savefig(ROOT / "paper" / "v2" / "figures" / "fig_v2_costmiss.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
