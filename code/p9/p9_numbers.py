"""Generate paper/v3/numbers_v3.tex and the VisDrone tables of manuscript v3 (paper/v3/tables/tab_v3_*.tex)
from the pre-registered VisDrone results (PREREG v2 + v2.1): results/p8c/stage2 (second-stage freeze), results/p8c/stage3 (test-dev
scoring), results/p8c/stage3_a3 (A3 scene overlap), results/p8b (stage-1/2 predictions, premise-check parse). Nothing is recomputed: every
value is read from those files (counts, verdicts, intervals) and only formatted here.
Macros are \\NumX<Name> (letters only). Never edit numbers_v3.tex by hand.
Run: .venv/Scripts/python.exe code/p9/p9_numbers.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "p2"))
from p2_numbers import Macros, fmt_dec, fmt_int, fmt_pct  # noqa: E402

S2 = ROOT / "results" / "p8c" / "stage2"
S3 = ROOT / "results" / "p8c" / "stage3"
A3 = ROOT / "results" / "p8c" / "stage3_a3"
P8B = ROOT / "results" / "p8b"
V3 = ROOT / "paper" / "v3"
(V3 / "tables").mkdir(parents=True, exist_ok=True)

STRATA = [("hovering", "6-20", "HovSixToTwenty", "hov.\\ \\NumStratSixTwenty"), ("hovering", ">20", "HovOverTwenty", "hov.\\ \\NumStratOverTwenty"),
          ("moving", "6-20", "MovSixToTwenty", "mov.\\ \\NumStratSixTwenty"), ("moving", ">20", "MovOverTwenty", "mov.\\ \\NumStratOverTwenty")]
POOLED = [("all", "6-20", "AllSixToTwenty", "all \\NumStratSixTwenty"), ("all", ">20", "AllOverTwenty", "all \\NumStratOverTwenty")]
CUEN = {"border_band": "border band", "orb_lite_diff": "ORB-lite diff.", "raw_diff": "raw diff.", "tiny_det": "tiny det."}
BUD = {0.10: "Low", 0.15: "Mid", 0.25: "High"}
LW = {3: "Three", 5: "Five", 10: "Ten"}
VERD = {"gate_better": "gate", "periodic_better": "periodic", "equivalent": "equiv.", "inconclusive": "inconcl."}
VERD_B2 = {"gate_better": "fast", "periodic_better": "main", "equivalent": "equiv.", "inconclusive": "inconcl."}


def d2(x):
    return fmt_dec(float(x), 2)


def d3(x):
    return fmt_dec(float(x), 3)


def sgn3(x):
    x = float(x)
    return ("$+$" if x > 0 else ("$-$" if x < 0 else "")) + fmt_dec(abs(x), 3)


def ci3(lo, hi):
    return f"[{sgn3(lo)}, {sgn3(hi)}]"


SK = {("hovering", "6-20"): "HovSix", ("hovering", ">20"): "HovDense", ("moving", "6-20"): "MovSix", ("moving", ">20"): "MovDense"}
CK = {"border_band": "Border", "orb_lite_diff": "OrbLite", "raw_diff": "Raw", "tiny_det": "Tiny"}
BREF = {0.10: "\\NumXBudgetLow", 0.15: "\\NumXBudgetMid", 0.25: "\\NumXBudgetHigh"}
LREF = {3: "\\NumLmaxLThree", 5: "\\NumLmaxLFive", 10: "\\NumXLTen"}


def bref(a):
    return BREF[min(BREF, key=lambda k: abs(k - a))]


def V(M, name, value):
    """register a table-cell macro and return its reference"""
    M.add(name, value)
    return "\\Num" + name + "{}"


def wide(L):
    """full text width (table*), footnotesize, no scaling"""
    L = [r"\begin{table*}[t]" if x == r"\begin{table}[t]" else (r"\end{table*}" if x == r"\end{table}" else x) for x in L]
    return [r"\footnotesize" if x == r"\scriptsize" else x for x in L]


def fit_width(L):
    """scale the tabular to the column width (\\resizebox arguments are skipped by the number checker)"""
    i = next(k for k, x in enumerate(L) if x.startswith(r"\begin{tabular}"))
    j = next(k for k, x in enumerate(L) if x.startswith(r"\end{tabular}"))
    L[i] = r"\resizebox{\columnwidth}{!}{" + L[i]
    L[j] = L[j] + "}"
    return L


def h3_refuted(df, st):
    """PREREG v2 H3: refuted per cell if the observed 95 % CI excludes the predicted side."""
    n = 0
    for _, r in df.iterrows():
        s = r[f"pred_{st}_sign_cheap"]
        if s == "+":
            n += r.hi95 < 0
        elif s == "-":
            n += r.lo95 > 0
        else:
            n += (r.lo95 > 0) or (r.hi95 < 0)
    return int(n)


def h4(df, st):
    em = (df.miss_main - df[f"pred_{st}_miss_P_main"]).abs()
    ef = (df.miss_fast - df[f"pred_{st}_miss_P_fast"]).abs()
    cm = (df.miss_main_lo <= df[f"pred_{st}_miss_P_main"]) & (df[f"pred_{st}_miss_P_main"] <= df.miss_main_hi)
    cf = (df.miss_fast_lo <= df[f"pred_{st}_miss_P_fast"]) & (df[f"pred_{st}_miss_P_fast"] <= df.miss_fast_hi)
    return float(pd.concat([em, ef]).mean()), float(pd.concat([cm, cf]).mean()), float(em.mean()), float(ef.mean())


def main():
    M = Macros()
    s2 = json.loads((S2 / "stage2_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((S2 / "bench_c_visdrone_train.json").read_text(encoding="utf-8"))
    C = pd.read_csv(S3 / "cells_test.csv")
    B = pd.read_csv(S3 / "b2_test.csv")
    H = pd.read_csv(S3 / "h5_test.csv")
    CA = pd.read_csv(A3 / "cells_test.csv")
    BA = pd.read_csv(A3 / "b2_test.csv")
    HA = pd.read_csv(A3 / "h5_test.csv")
    ov = json.loads((A3 / "scene_overlap.json").read_text(encoding="utf-8"))
    orb = json.loads((S3 / "ego_orb_testdev.json").read_text(encoding="utf-8"))
    fr = pd.read_parquet(P8B / "p0" / "frames_visdrone.parquet")
    p1 = pd.read_csv(P8B / "predictions_v2_stage1.csv")
    p2 = pd.read_csv(P8B / "predictions_v2_stage2.csv")
    prior = pd.read_csv(P8B / "deadlines_prior_uavdt.csv")
    dl = pd.read_csv(S2 / "deadlines_visdrone_train.csv")

    # ------------------------------------------------------------------ data and design
    M.sec("X0 VisDrone data, design constants (PREREG v2)")
    nseq = fr.groupby("split").seq.nunique()
    nfr = fr.groupby("split").size()
    M.add("XSeqTrain", fmt_int(nseq["train"]))
    M.add("XSeqVal", fmt_int(nseq["val"]))
    M.add("XSeqTest", fmt_int(nseq["test-dev"]))
    M.add("XFramesTest", fmt_int(nfr["test-dev"]))
    M.add("XEvTrain", fmt_int(s2["recall_fit"]["yolo26s_1024"]["n_events"]))
    main = C[C.analysis == "main"]
    ev = main.drop_duplicates(["ego", "M_bin"])[["ego", "M_bin", "n_ev_test", "n_seq_test"]]
    M.add("XEvTest", fmt_int(ev.n_ev_test.sum()))
    M.add("XEvTestOneFive", fmt_int(ev[ev.M_bin == "1-5"].n_ev_test.sum()))
    for eg, mb, k, _ in STRATA:
        r = ev[(ev.ego == eg) & (ev.M_bin == mb)].iloc[0]
        M.add(f"X{k}Ev", fmt_int(r.n_ev_test))
        M.add(f"X{k}Seq", fmt_int(r.n_seq_test))
    M.add("XMinEv", "30")
    M.add("XMinSeq", "3")
    M.add("XDelta", "0.05")
    M.add("XMargin", "0.05")
    M.add("XAlpha", "0.025")
    M.add("XFps", "30")
    M.add("XLTen", "10")
    M.add("XLTenMs", fmt_int(1000 * 10 / 30))
    for a, k in BUD.items():
        M.add(f"XBudget{k}", d2(a))
    M.add("XTagStageOne", "\\texttt{prereg-28-v2}")
    M.add("XTagAmend", "\\texttt{prereg-28-v2.1}")
    M.add("XTagStageTwo", "\\texttt{prereg-28-v2-stage2}")
    M.add("XDateStageOne", "12~December~2026")
    M.add("XDateStageTwo", "13~December~2026")
    M.add("XRegFile", "\\texttt{PREREG\\_28\\_v2.md}")
    M.add("XAmendFile", "\\texttt{PREREG\\_28\\_v2\\_AMENDMENT\\_1.md}")
    M.add("XFreezeFile", "\\texttt{PREREG\\_28\\_v2\\_STAGE2\\_FREEZE.md}")
    M.add("XResultsFile", "\\texttt{RESULTS\\_28\\_V2.md}")
    M.add("XRegSha", "\\texttt{6a9d0f40}")
    M.add("XAmendSha", "\\texttt{942cc783}")
    M.add("XHoverThr", d2(orb["threshold_px_1024"]))
    M.add("XOrbAgree", fmt_int(round(orb["agreement_proxy_vs_orb"] * orb["n"])))
    M.add("XOrbN", fmt_int(orb["n"]))
    M.add("XOrbKappa", d2(orb["kappa"]))
    M.add("XFireRates", "9")
    # ------------------------------------------------------------------ stage 2 (TRAIN)
    M.sec("X1 second-stage freeze (VisDrone TRAIN)")
    tm = s2["timing"]
    sm = tm["yolo26s_1024"]["median_ms"]
    sf = tm["yolo26n_640"]["median_ms"]
    M.add("XSMainMs", fmt_dec(sm, 1))
    M.add("XSFastMs", fmt_dec(sf, 1))
    M.add("XSMainPriorMs", fmt_dec(float(prior[prior.detector == "yolo26s_1024"].s_ms.iloc[0]), 1))
    M.add("XSMainFrames", d2(sm * 30 / 1000))
    M.add("XAMaxMain", d2(s2["a_max"]["main"]))
    M.add("XCFast", d2(s2["c_fast"]))
    M.add("XBenchMainMs", fmt_dec(bench["t_ms"]["yolo26s_1024"]["median"], 1))
    M.add("XBenchFastMs", fmt_dec(bench["t_ms"]["yolo26n_640"]["median"], 1))
    M.add("XBenchPairs", fmt_int(bench["n_pairs"]))
    cm = s2["cue_cost"]["main"]
    cfb = s2["cue_cost"]["fast"]
    M.add("XCMainMin", d2(min(cm.values())))
    M.add("XCMainMax", d2(max(cm.values())))
    M.add("XCFastBranchMin", d2(min(cfb.values())))
    M.add("XCFastBranchMax", d2(max(cfb.values())))
    for cue, k in (("raw_diff", "Raw"), ("border_band", "Border"), ("tiny_det", "Tiny"), ("orb_lite_diff", "OrbLite")):
        M.add(f"XC{k}Main", d2(cm[cue]))
        M.add(f"XC{k}Fast", d2(cfb[cue]))
        M.add(f"XT{k}Ms", fmt_dec(s2["cue_t_ms"][cue], 1))
    rf = s2["recall_fit"]
    M.add("XROnsetMain", d3(rf["yolo26s_1024"]["r_onset"]))
    M.add("XROnsetFast", d3(rf["yolo26n_640"]["r_onset"]))
    M.add("XKappaMain", d2(rf["yolo26s_1024"]["kappa_1_3"][0]))
    M.add("XKappaFast", d2(rf["yolo26n_640"]["kappa_1_3"][0]))
    d30 = dl[dl.fps == 30]
    l5m = dl[(dl.branch == "main") & (dl.L == 5)]
    M.add("XLFiveMainPrimaryFpsList", " and ".join(str(int(f)) for f in sorted(l5m[l5m.primary].fps.unique())))
    assert set(d30[(d30.branch == "main") & d30.primary].L) == {10}
    # stage-2 oracle prediction signs
    o2 = p2.sign_oracle.value_counts()
    M.add("XPredOraclePlus", fmt_int(o2.get("+", 0)))
    M.add("XPredRows", fmt_int(len(p2)))
    # ------------------------------------------------------------------ cell types
    M.sec("X2 cell types (main analysis)")
    ct = main.cell_type.value_counts()
    for k, nm in (("testable", "Testable"), ("appendix", "Appendix"), ("insufficient_sample", "Insufficient"), ("vacuous", "Vacuous"),
                  ("undefined_no_config", "Undefined")):
        M.add(f"XCells{nm}", fmt_int(ct.get(k, 0)))
    M.add("XCellsAll", fmt_int(len(main)))
    # ------------------------------------------------------------------ H1
    M.sec("X3 H1 real cue gates vs periodic")

    def h1_counts(df, tag):
        t = df[(df.analysis == tag) & (df.hyp == "H1") & (df.cell_type == "testable")]
        return dict(n=len(t), gate=int((t.verdict_raw == "gate_better").sum()), gate_holm=int(t.gate_better_holm.sum()),
                    per=int((t.verdict_raw == "periodic_better").sum()), per_holm=int(t.periodic_better_holm.sum()),
                    dmin=float(t.delta.min()), dmax=float(t.delta.max()), t=t)

    H1 = {}
    for tag, k, src in (("main", "Proxy", C), ("A1_orb", "Orb", C), ("A2_pooled", "Pooled", C), ("sens_4wheel", "FourWheel", C),
                        ("A3_excl_proxy", "ExclProxy", CA), ("A3_excl_orb", "ExclOrb", CA), ("A3_excl_pooled", "ExclPooled", CA)):
        h = h1_counts(src, tag)
        H1[k] = h
        M.add(f"XHOne{k}N", fmt_int(h["n"]))
        M.add(f"XHOne{k}Gate", fmt_int(h["gate"]))
        M.add(f"XHOne{k}GateHolm", fmt_int(h["gate_holm"]))
        M.add(f"XHOne{k}Per", fmt_int(h["per"]))
        M.add(f"XHOne{k}PerHolm", fmt_int(h["per_holm"]))
    t = H1["Proxy"]["t"]
    M.add("XHOneDeltaWorst", sgn3(t.delta.min()))
    M.add("XHOneDeltaBest", sgn3(t.delta.max()))
    M.add("XHOneDeltaMinConfMin", d3(t.delta_min_confirmable.min()))
    M.add("XHOneMissGMin", d3(t.miss_G_test.min()))
    M.add("XHOneMissPMax", d3(t.miss_P_test.max()))
    h1all = main[main.hyp == "H1"]
    M.add("XHOneCOneVacuous", fmt_int(((h1all.comparison == "C1") & (h1all.cell_type == "vacuous")).sum()))
    M.add("XHOneCOneAll", fmt_int((h1all.comparison == "C1").sum()))
    fu = h1all[(h1all.branch == "fast") & (h1all.comparison == "C2")]
    M.add("XHOneFastUndefined", fmt_int((fu.cell_type == "undefined_no_config").sum()))
    M.add("XHOneFastAll", fmt_int(len(fu)))
    # R2-v3 S1/S6: V1 regime and strata
    h1t = h1all[(h1all.cell_type == "testable")]
    M.add("XKpiWindowT", fmt_int(10 + 1))
    M.add("XTaMin", f"{(10 + 1) * h1t.budget.min():.1f}")
    M.add("XVOneDenseN", fmt_int((h1t.M_bin == ">20").sum()))
    M.add("XVOneDensePer", fmt_int(h1t[h1t.M_bin == ">20"].periodic_better_holm.sum()))
    mm = h1t[(h1t.ego == "moving") & (h1t.M_bin == "6-20")]
    M.add("XVOneMidN", fmt_int(len(mm)))
    M.add("XVOneMidPer", fmt_int(mm.periodic_better_holm.sum()))
    M.add("XVOneMissOneN", fmt_int((h1t.miss_G_test >= 0.999).sum()))
    M.add("XHolmFamily", fmt_int(int(h1t.holm_family_size.iloc[0])))
    # ------------------------------------------------------------------ H2 / oracle
    M.sec("X4 H2 oracle gate (positive control)")
    o = main[(main.hyp == "H2") & (main.cell_type == "testable")]
    om = o[o.branch == "main"].copy()
    om["pred2"] = [p2[(p2.ego == r.ego) & (p2.M_bin == r.M_bin) & (p2.L == r.L) & np.isclose(p2.budget, r.budget)].sign_oracle.iloc[0]
                   for _, r in om.iterrows()]
    M.add("XHTwoMainN", fmt_int(len(om)))
    M.add("XHTwoMainPredPlus", fmt_int((om.pred2 == "+").sum()))
    dense = om[om.M_bin == ">20"]
    M.add("XHTwoDenseN", fmt_int(len(dense)))
    M.add("XHTwoDenseGate", fmt_int((dense.verdict_raw == "gate_better").sum()))
    M.add("XHTwoDenseDeltaMin", d3(dense.delta.min()))
    M.add("XHTwoDenseDeltaMax", d3(dense.delta.max()))
    m620 = om[(om.ego == "moving") & (om.M_bin == "6-20")]
    M.add("XHTwoMovSixN", fmt_int(len(m620)))
    M.add("XHTwoMovSixGate", fmt_int((m620.verdict_raw == "gate_better").sum()))
    M.add("XHTwoMovSixPer", fmt_int((m620.verdict_raw == "periodic_better").sum()))
    M.add("XHTwoMovSixEq", fmt_int((m620.verdict_raw == "equivalent").sum()))
    M.add("XHTwoDensePredNotPlus", fmt_int((dense.pred2 != "+").sum()))
    of = o[o.branch == "fast"]
    M.add("XHTwoFastN", fmt_int(len(of)))
    M.add("XHTwoFastGate", fmt_int((of.verdict_raw == "gate_better").sum()))
    c1 = main[(main.hyp == "B1_C1") & (main.cell_type == "testable")]
    M.add("XBOneCOneN", fmt_int(len(c1)))
    M.add("XBOneCOneGate", fmt_int((c1.verdict_raw == "gate_better").sum()))
    M.add("XBOneCOneSaveMin", d2(c1.delta.min()))
    M.add("XBOneCOneSaveMax", d2(c1.delta.max()))
    # R2-v3 S3: oracle by branch and deadline (descriptive; CI-based, no Holm)
    M.add("XOrcMainN", fmt_int(len(om)))
    M.add("XOrcMainWin", fmt_int((om.lo95 > 0).sum()))
    M.add("XOrcMainWorse", fmt_int((om.hi95 < 0).sum()))
    ofs = of[of.L.isin([3, 5])]
    M.add("XOrcShortN", fmt_int(len(ofs)))
    M.add("XOrcShortWin", fmt_int((ofs.lo95 > 0).sum()))
    oft = of[of.L == 10]
    M.add("XOrcFastTenN", fmt_int(len(oft)))
    M.add("XOrcFastTenWin", fmt_int((oft.lo95 > 0).sum()))
    oftm = oft[(oft.ego == "moving") & (oft.M_bin == "6-20")]
    M.add("XOrcFastTenMovSixWin", fmt_int((oftm.lo95 > 0).sum()))
    dh = dense[np.isclose(dense.budget, 0.25)]
    M.add("XOrcHighDeltaMin", d3(dh.delta.min()))
    M.add("XOrcHighDeltaMax", d3(dh.delta.max()))
    M.add("XOrcHighLoMin", d3(dh.lo95.min()))
    M.add("XOrcHighLoMax", d3(dh.lo95.max()))
    c1m = c1[(c1.branch == "main") & (c1.ego == "moving") & (c1.M_bin == "6-20")].iloc[0]
    M.add("XOrcIsoMovSixMain", d3(c1m.delta))
    M.add("XOrcIsoMovSixMainCI", ci3(c1m.lo95, c1m.hi95))
    M.add("XOrcIsoWin", fmt_int((c1.lo95 > 0).sum()))
    for tag, k, src in (("A1_orb", "Orb", C), ("A2_pooled", "Pooled", C), ("A3_excl_proxy", "ExclProxy", CA)):
        q = src[(src.analysis == tag) & (src.hyp == "H2") & (src.cell_type == "testable") & (src.branch == "main")]
        M.add(f"XHTwo{k}DenseGate", fmt_int(((q.M_bin == ">20") & (q.verdict_raw == "gate_better")).sum()))
        M.add(f"XHTwo{k}DenseN", fmt_int((q.M_bin == ">20").sum()))
    # ------------------------------------------------------------------ H3 / B2
    M.sec("X5 H3 cheaper detector run more often (B2)")
    b = B[(B.analysis == "main") & (B.cell_type == "testable")]
    M.add("XHThreeN", fmt_int(len(b)))
    M.add("XHThreeFast", fmt_int((b.verdict_raw == "gate_better").sum()))
    M.add("XHThreeMain", fmt_int((b.verdict_raw == "periodic_better").sum()))
    M.add("XHThreeInconcl", fmt_int((b.verdict_raw == "inconclusive").sum()))
    M.add("XHThreeRefOne", fmt_int(h3_refuted(b, 1)))
    M.add("XHThreeRefTwo", fmt_int(h3_refuted(b, 2)))
    M.add("XHThreePredPlus", fmt_int((b.pred_2_sign_cheap == "+").sum()))
    fb = b[b.verdict_raw == "gate_better"]
    M.add("XHThreeFastDeltaMin", d3(fb.delta.min()))
    M.add("XHThreeFastDeltaMax", d3(fb.delta.max()))
    M.add("XHThreeFastLs", " and ".join(str(int(L)) for L in sorted(fb.L.unique())))
    bo = B[(B.analysis == "A1_orb") & (B.cell_type == "testable")]
    M.add("XHThreeOrbN", fmt_int(len(bo)))
    M.add("XHThreeOrbRefTwo", fmt_int(h3_refuted(bo, 2)))
    b10 = b[b.L == 10]
    M.add("XHThreeTenN", fmt_int(len(b10)))
    M.add("XHThreeTenFast", fmt_int((b10.verdict_raw == "gate_better").sum()))
    M.add("XHThreeTenMainPt", fmt_int((b10.delta < 0).sum()))
    bs = b[b.L < 10]
    M.add("XHThreeShortN", fmt_int(len(bs)))
    M.add("XHThreeShortFast", fmt_int((bs.verdict_raw == "gate_better").sum()))
    boh = bo[(bo.ego == "hovering") & (bo.M_bin == "6-20")]
    M.add("XHThreeOrbHovSixN", fmt_int(len(boh)))
    M.add("XHThreeOrbHovSixRef", fmt_int(h3_refuted(boh, 2)))
    M.add("XHThreeOrbTenMain", fmt_int(((bo.L == 10) & (bo.verdict_raw == "periodic_better")).sum()))
    # on-time (queue model), periodic arms
    l3 = b[b.L == 3]
    M.add("XOnTimeMainLThreeMin", d2(l3.ontime_main_fifo.min()))
    l10 = b[(b.L == 10) & np.isclose(b.budget, 0.25)]
    M.add("XOnTimeMainLTenHighMin", d2(l10.ontime_main_fifo.min()))
    M.add("XOnTimeMainLTenHighMax", d2(l10.ontime_main_fifo.max()))
    M.add("XOnTimeFastLTenHighMin", d2(l10.ontime_fast_fifo.min()))
    M.add("XOnTimeFastLTenHighMax", d2(l10.ontime_fast_fifo.max()))
    M.add("XOnTimeFastExcessMax", d3((b.ontime_fast_fifo - b.miss_fast).max()))
    # ------------------------------------------------------------------ H4
    M.sec("X6 H4 recall-chain model")
    for st, k in ((1, "One"), (2, "Two")):
        mae, cov, maem, maef = h4(b, st)
        M.add(f"XHFourMae{k}", d3(mae))
        M.add(f"XHFourCov{k}", fmt_pct(cov, 0))
        M.add(f"XHFourMaeMain{k}", d3(maem))
        M.add(f"XHFourMaeFast{k}", d3(maef))
    M.add("XHFourN", fmt_int(2 * len(b)))
    M.add("XHFourMaeMax", "0.05")
    M.add("XHFourCovMin", "50\\%")
    mae_o, cov_o, _, _ = h4(bo, 2)
    M.add("XHFourMaeTwoOrb", d3(mae_o))
    # ------------------------------------------------------------------ H5
    M.sec("X7 H5 attainability")
    hm = H[H.analysis == "main"]
    hf = hm[(hm.branch == "fast") & (hm.deadline_class == "primary")]
    hp = hm[(hm.branch == "main") & (hm.deadline_class == "primary")]
    M.add("XHFiveFastN", fmt_int(len(hf)))
    M.add("XHFiveFastAtt", fmt_int(hf.attained.sum()))
    M.add("XHFiveMainN", fmt_int(len(hp)))
    M.add("XHFiveMainAtt", fmt_int(hp.attained.sum()))
    tst = lambda q: q[(q.n_ev_test >= 30) & (q.n_seq_test >= 3)]
    M.add("XHFiveFastTestN", fmt_int(len(tst(hf))))
    M.add("XHFiveFastTestAtt", fmt_int(tst(hf).attained.sum()))
    M.add("XHFiveMainTestN", fmt_int(len(tst(hp))))
    M.add("XHFiveMainTestAtt", fmt_int(tst(hp).attained.sum()))
    hd = hp[(hp.ego == "hovering") & (hp.M_bin == ">20")].iloc[0]
    M.add("XHFiveHovDenseFloorTrain", d3(hd.floor_train))
    M.add("XHFiveHovDenseFloorTest", d3(hd.floor_test))
    # ------------------------------------------------------------------ A3
    M.sec("X8 A3 scene overlap")
    fl = [r for r in ov["rows"] if r.get("n_near", 0) > 0 or r.get("name_match")]
    M.add("XOverlapFlagged", fmt_int(len(fl)))
    M.add("XOverlapN", fmt_int(ov["n_test_seq"]))
    M.add("XOverlapDetImages", fmt_int(ov["n_det_images"]))
    M.add("XOverlapMaxHamming", fmt_int(ov["max_hamming"]))
    M.add("XOverlapMinHammingFlagged", fmt_int(min(r["min_hamming"] for r in fl)))
    ha = HA[HA.analysis == "A3_excl_proxy"]
    M.add("XHFiveExclFastAtt", fmt_int(ha[(ha.branch == "fast") & (ha.deadline_class == "primary")].attained.sum()))
    ba = BA[(BA.analysis == "A3_excl_proxy") & (BA.cell_type == "testable")]
    M.add("XHThreeExclRefTwo", fmt_int(h3_refuted(ba, 2)))
    M.add("XHFourExclMaeTwo", d3(h4(ba, 2)[0]))

    M.add("XCINinety", "90\\%")
    tm = bench["t_ms"]
    for key, k in (("raw_diff", "Raw"), ("border_band", "Border"), ("tiny_det", "Tiny"), ("orb_lite_diff", "OrbLite")):
        M.add(f"XCueMs{k}", f"{tm[key]['median']:.1f}")
    ws = sorted(int(x.strip("()").split(",")[1]) for x in bench["shapes"])
    M.add("XFrameWMin", fmt_int(ws[0]))
    M.add("XFrameWMax", fmt_int(ws[-1]))
    M.add("XUAVDTWidth", "1024")
    eg = json.loads((P8B / "ego_visdrone.json").read_text(encoding="utf-8"))
    M.add("XProxyQuantile", "25th")
    M.add("XProxyMinObj", "5")
    M.add("XProxyThr", f"{eg['proxy']['threshold_px_1024']:.3f}")
    M.add("XProxyTrainAgree", f"{eg['check']['train']['agreement']:.2f}")
    M.add("XProxyTrainKappa", f"{eg['check']['train']['kappa']:.2f}")
    M.add("XProxyRefWidth", "1024")
    M.add("XCFastBench", d2(tm["yolo26n_640"]["median"] / tm["yolo26s_1024"]["median"]))
    # ================================================================== tables (every cell value is a macro)
    M.sec("X9 table cells (generated)")
    tab_hyp(H1)
    tab_strata(M, main, B, p2)
    tab_s_h1(M, H1["Proxy"]["t"])
    tab_s_b2(M, b)
    tab_s_h5(M, hm)
    tab_s_orc(M, main)
    out = M.render("% GENERATED by code/p9/p9_numbers.py from results/p8c and results/p8b (VisDrone, PREREG v2 + v2.1) -- do not edit")
    (V3 / "numbers_v3.tex").write_text(out, encoding="utf-8")
    print(f"numbers_v3.tex: {len(M.items)} macros; tables written to {V3 / 'tables'}")


def tab_hyp(H1):
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{VisDrone2019-VID test-dev, second pre-registration (second-stage freeze \NumXTagStageTwo). Outcome of each hypothesis under the main (annotation-proxy) ego labels, the image-based (ORB) labels, ego pooled, and after removing the \NumXOverlapFlagged{} test-dev sequences that share a frame with the detector's training images. V1 counts: testable cells / gate better after Holm / periodic better after Holm.}",
         r"\label{tab:vdhyp}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}p{17mm}p{25mm}cccc@{}}", r"\toprule",
         r"hypothesis & criterion & proxy ego & ORB ego & pooled & w/o overlap \\", r"\midrule"]

    def h1cell(k):
        return f"\\NumXHOne{k}N/\\NumXHOne{k}GateHolm/\\NumXHOne{k}PerHolm"
    L.append(r"V1 real cues vs periodic & refuted if any cell gate better after Holm & " + " & ".join(h1cell(k) for k in ("Proxy", "Orb", "Pooled", "ExclProxy")) + r" \\")
    L.append(r"V2 oracle (positive control) & refuted if a ``$+$'' cell is not gate better & \multicolumn{4}{c}{not testable: \NumXHTwoMainPredPlus{} testable cells predicted ``$+$''} \\")
    L.append(r" & descriptive only: \NumStratOverTwenty{} cells, oracle better & \NumXHTwoDenseGate/\NumXHTwoDenseN & \NumXHTwoOrbDenseGate/\NumXHTwoOrbDenseN & \NumXHTwoPooledDenseGate/\NumXHTwoPooledDenseN & \NumXHTwoExclProxyDenseGate/\NumXHTwoExclProxyDenseN \\")
    L.append(r"V3 cheaper detector, denser & refuted cells (CI excludes predicted side) & \NumXHThreeRefTwo/\NumXHThreeN & \NumXHThreeOrbRefTwo/\NumXHThreeOrbN & -- & \NumXHThreeExclRefTwo/\NumXHThreeN \\")
    L.append(r"V4 recall-chain model & MAE $\le$ \NumXHFourMaeMax{} and coverage $\ge$ \NumXHFourCovMin & MAE \NumXHFourMaeTwo{} (not met) & MAE \NumXHFourMaeTwoOrb & -- & MAE \NumXHFourExclMaeTwo \\")
    L.append(r"V5 attainability & target reached on TEST (fast; main) & \NumXHFiveFastAtt/\NumXHFiveFastN; \NumXHFiveMainAtt/\NumXHFiveMainN & -- & -- & \NumXHFiveExclFastAtt/\NumXHFiveFastN; -- \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    L = fit_width(L)
    (V3 / "tables" / "tab_v3_hyp.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def tab_strata(M, main, B, p2):
    """main text: per stratum at the main primary deadline (main detector) and the fast detector at the shortest deadline."""
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{VisDrone2019-VID test-dev, pre-registered, by stratum (annotation-proxy ego). $\hat\Delta$: miss of the comparator minus miss of the alternative at equal test cost (positive: the alternative misses fewer onsets), with \NumCIPct{} sequence-bootstrap interval. Real cues: range of $\hat\Delta$ (gate versus periodic) over the testable cue~$\times$~budget cells at the main detector's primary deadline $\Lmax=\NumXLTen$, and the number of cells with periodic better after Holm. Oracle: onset-indicator gate (positive control, descriptive, no Holm correction) versus periodic at budgets \NumXBudgetLow, \NumXBudgetMid{} and \NumXBudgetHigh, YOLO26-s, $\Lmax=\NumXLTen$. Cheaper detector: periodic YOLO26-n at activation $a/c_{fast}$ versus periodic YOLO26-s at $a=\NumXBudgetLow$, $\Lmax=\NumLmaxLThree$ ($c_{fast}=\NumXCFast$), the most favourable setting for YOLO26-n; at $\Lmax=\NumXLTen$ no cell favours it (Supplementary Section~S6).}",
         r"\label{tab:vdstrata}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r"stratum & events / seq. & real cues $\hat\Delta$ & per.\ better & oracle, \NumXBudgetLow & oracle, \NumXBudgetMid & oracle, \NumXBudgetHigh & cheaper detector \\", r"\midrule"]
    for eg, mb, k, lab in STRATA:
        sk = SK[(eg, mb)]
        h1 = main[(main.hyp == "H1") & (main.cell_type == "testable") & (main.ego == eg) & (main.M_bin == mb)]
        if not len(h1):
            L.append(f"{lab} & \\NumX{k}Ev{{}} / \\NumX{k}Seq & \\multicolumn{{6}}{{c}}{{insufficient sample (fewer than \\NumXMinEv{{}} events or \\NumXMinSeq{{}} sequences)}} \\\\")
            continue
        o = main[(main.hyp == "H2") & (main.cell_type == "testable") & (main.ego == eg) & (main.M_bin == mb) & (main.branch == "main")]
        oc = []
        for a in (0.10, 0.15, 0.25):
            r = o[np.isclose(o.budget, a)].iloc[0]
            bk = BUD[a]
            oc.append(V(M, f"XTabS{sk}Or{bk}", sgn3(r.delta)) + " " + V(M, f"XTabS{sk}Or{bk}CI", ci3(r.lo95, r.hi95)))
        cb = B[(B.analysis == "main") & (B.cell_type == "testable") & (B.ego == eg) & (B.M_bin == mb) & (B.L == 3) & np.isclose(B.budget, 0.10)].iloc[0]
        row = [lab, f"\\NumX{k}Ev{{}} / \\NumX{k}Seq",
               V(M, f"XTabS{sk}CueMin", sgn3(h1.delta.min())) + " to " + V(M, f"XTabS{sk}CueMax", sgn3(h1.delta.max())),
               V(M, f"XTabS{sk}CuePer", fmt_int(h1.periodic_better_holm.sum())) + "/" + V(M, f"XTabS{sk}CueN", fmt_int(len(h1)))] + oc + \
              [V(M, f"XTabS{sk}Cheap", sgn3(cb.delta)) + " " + V(M, f"XTabS{sk}CheapCI", ci3(cb.lo95, cb.hi95))]
        L.append(" & ".join(row) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (V3 / "tables" / "tab_v3_strata.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def tab_s_h1(M, t):
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{All testable V1 cells, VisDrone test-dev (main detector, $\Lmax=\NumXLTen$, matched cost; annotation-proxy ego). $\hat\Delta=\overline{\miss}_P-\overline{\miss}_G$ (positive: gate better) with \NumCIPct{} interval; $\delta_{conf}$: smallest equivalence margin the cell could confirm (largest absolute limit of the \NumXCINinety{} interval); Holm: periodic better after Holm.}",
         r"\label{tab:sh1}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r"stratum & cue & $a$ & miss$_G$ & miss$_P$ & $\hat\Delta$ & CI & $\delta_{conf}$ & Holm \\", r"\midrule"]
    lab = {(eg, mb): lb for eg, mb, _, lb in STRATA}
    for _, r in t.sort_values(["ego", "M_bin", "budget", "cue"]).iterrows():
        n = f"XTabHOne{SK[(r.ego, r.M_bin)]}{CK[r.cue]}{BUD[min(BUD, key=lambda k: abs(k - r.budget))]}"
        L.append(" & ".join([lab[(r.ego, r.M_bin)], CUEN[r.cue], bref(r.budget), V(M, n + "MissG", d3(r.miss_G_test)), V(M, n + "MissP", d3(r.miss_P_test)),
                             V(M, n + "Delta", sgn3(r.delta)), V(M, n + "CI", ci3(r.lo95, r.hi95)), V(M, n + "Conf", d3(r.delta_min_confirmable)),
                             "yes" if r.periodic_better_holm else "no"]) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    L = wide(L)
    (V3 / "tables" / "tab_v3_s_h1.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def tab_s_b2(M, b):
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{Baseline B2 (V3; the periodic miss values are also the targets of the V4 predictions), VisDrone test-dev: periodic YOLO26-s at budget $a$ (main) versus periodic YOLO26-n at $a/c_{fast}$ (fast), annotation-proxy ego. Miss at $\Lmax$ (frame index); main-detector values at $\Lmax<\NumXLTen$ are optimistic references (not real-time feasible). $\hat\Delta=$ miss$_{main}-$miss$_{fast}$ with \NumCIPct{} interval. Pred.: second-stage sign. On-time: miss under the queue model (main / fast).}",
         r"\label{tab:sb2}", r"\scriptsize", r"\setlength{\tabcolsep}{1.4pt}", r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
         r"stratum & $\Lmax$ & $a$ & main & fast & $\hat\Delta$ & CI & verdict & pred. & on-time \\", r"\midrule"]
    lab = {(eg, mb): lb for eg, mb, _, lb in STRATA}
    for _, r in b.sort_values(["ego", "M_bin", "L", "budget"]).iterrows():
        pr = {"+": "$+$", "-": "$-$", "~0": "$\\sim$0"}.get(r.pred_2_sign_cheap, "--")
        n = f"XTabBTwo{SK[(r.ego, r.M_bin)]}L{LW[int(r.L)]}{BUD[min(BUD, key=lambda k: abs(k - r.budget))]}"
        L.append(" & ".join([lab[(r.ego, r.M_bin)], LREF[int(r.L)], bref(r.budget), V(M, n + "Main", d3(r.miss_main)), V(M, n + "Fast", d3(r.miss_fast)),
                             V(M, n + "Delta", sgn3(r.delta)), V(M, n + "CI", ci3(r.lo95, r.hi95)), VERD_B2[r.verdict_raw], pr,
                             V(M, n + "OnMain", d3(r.ontime_main_fifo)) + "/" + V(M, n + "OnFast", d3(r.ontime_fast_fifo))]) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    L = wide(L)
    (V3 / "tables" / "tab_v3_s_b2.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def tab_s_h5(M, hm):
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table}[t]", r"\centering",
         r"\caption{V5, VisDrone: floors (detector on every frame) on TRAIN and test-dev, target $\varepsilon=$ TRAIN floor $+$ \NumXMargin, and the test-dev miss of the periodic stride chosen on TRAIN to meet it (annotation-proxy ego). Hovering \NumStratSixTwenty{} has one test-dev sequence and carries no weight.}",
         r"\label{tab:sh5}", r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"stratum & detector & $\Lmax$ & class & floor TR & floor TE & $\varepsilon$ & miss TE (met) \\", r"\midrule"]
    lab = {(eg, mb): lb for eg, mb, _, lb in STRATA}
    for _, r in hm.sort_values(["ego", "M_bin", "branch", "L"]).iterrows():
        det = "YOLO26-s" if r.branch == "main" else "YOLO26-n"
        n = f"XTabHFive{SK[(r.ego, r.M_bin)]}{'Main' if r.branch == 'main' else 'Fast'}L{LW[int(r.L)]}"
        L.append(" & ".join([lab[(r.ego, r.M_bin)], det, LREF[int(r.L)], (r.deadline_class if r.n_seq_test >= 3 and r.n_ev_test >= 30 else "not scored"), V(M, n + "FloorTr", d3(r.floor_train)),
                             V(M, n + "FloorTe", d3(r.floor_test)), V(M, n + "Eps", d3(r.eps)),
                             V(M, n + "Miss", d3(r.miss_iso_test)) + f" ({'yes' if r.attained else 'no'})"]) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (V3 / "tables" / "tab_v3_s_h5.tex").write_text("\n".join(L) + "\n", encoding="utf-8")



def tab_s_orc(M, main):
    """R2-v3 S3: every testable oracle (B1) cell, matched cost (C2) and iso-miss (C1); descriptive."""
    L = [r"% GENERATED by code/p9/p9_numbers.py -- do not edit",
         r"\begin{table*}[t]", r"\centering",
         r"\caption{Oracle gate (baseline B1, positive control), VisDrone test-dev, all testable cells (annotation-proxy ego); descriptive, V2 had no testable cell. Matched cost: $\hat\Delta=$ miss$_P-$miss$_{oracle}$ (positive: oracle better) with \NumCIPct{} interval at budgets $a$. Iso-miss: test cost of the periodic schedule minus that of the oracle at the target (positive: oracle cheaper). YOLO26-s values at $\Lmax<\NumXLTen$ are not reported (appendix deadlines).}",
         r"\label{tab:sorc}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"stratum & detector & $\Lmax$ & $a=\NumXBudgetLow$ & $a=\NumXBudgetMid$ & $a=\NumXBudgetHigh$ & iso-miss saving \\", r"\midrule"]
    lab = {(eg, mb): lb for eg, mb, _, lb in STRATA}
    t = main[(main.hyp.isin(["H2", "B1_C1"])) & (main.cell_type == "testable")]
    for (eg, mb, br, Lv), g in t.groupby(["ego", "M_bin", "branch", "L"], sort=True):
        n = f"XTabOrc{SK[(eg, mb)]}{'Main' if br == 'main' else 'Fast'}L{LW[int(Lv)]}"
        cells = []
        for a in (0.10, 0.15, 0.25):
            r = g[(g.hyp == "H2") & np.isclose(g.budget, a)]
            if len(r):
                r = r.iloc[0]
                cells.append(V(M, n + BUD[a], sgn3(r.delta)) + " " + V(M, n + BUD[a] + "CI", ci3(r.lo95, r.hi95)))
            else:
                cells.append("--")
        r = g[g.hyp == "B1_C1"]
        iso = (V(M, n + "Iso", sgn3(r.iloc[0].delta)) + " " + V(M, n + "IsoCI", ci3(r.iloc[0].lo95, r.iloc[0].hi95))) if len(r) else "--"
        L.append(" & ".join([lab[(eg, mb)], "YOLO26-s" if br == "main" else "YOLO26-n", LREF[int(Lv)]] + cells + [iso]) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (V3 / "tables" / "tab_v3_s_orc.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
