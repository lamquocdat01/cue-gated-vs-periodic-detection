"""TEST scoring, step 2: score the confirmatory family on TEST with the FROZEN scorer (code/p2/p2_prereg_score.score) and write the report.

Inputs: results/p2/prereg_cells.json (sha256 = FREEZE), results/p3/obs_test.json (p3_replay_test.py), results/p3/replay_test_all.parquet.
Outputs: results/p3/score_test.json, results/p3/cells_test.csv, RESULTS_28.md (tables + criterion wording only, no interpretation).
Run: python code/p3/p3_score_report.py
"""
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code" / "p2"))
from p2_prereg_score import DELTA_MIN, PASS_SHARE, POWER_MAX_INCONCLUSIVE, group, score  # noqa: E402

CELLS = ROOT / "results" / "p2" / "prereg_cells.json"
CELLS_SHA_FREEZE = "fb30790c2057755dfbc510e9001ef662a4ad3277b7934da2099a8fe41c8a087e"
# copy distributed with the public artifact: English notes, every key and value identical (see HASHES.md)
CELLS_SHA_DISTRIBUTED = "73cc2dc3cbab123db25d98ea9c0c7c7d6a6997a6f3fb8717c65b804b0e7bbf16"
OUT = ROOT / "results" / "p3"
VERDICT_WORDS = {"confirmed": "confirmed", "rejected": "refuted", "untestable": "not testable"}
VI = {"correct": "CORRECT", "wrong": "WRONG", "inconclusive": "INCONCLUSIVE"}
# criterion wording — PREREG_28_DRAFT.md §4 (scoring rule of 01-10-2026)
CRIT_TEXT = {
    "P": "If more than 50 % of the confirmatory cells are INCONCLUSIVE, the paper's conclusion is \"not testable with these data\" "
         "(neither confirmed nor rejected).",
    "i": "fewer than 80 % of the confirmatory cells that are DECIDED (correct or wrong) are correct",
    "ii": "the observed iso-KPI boundary q_o* (THEORY Thm P3-iii; density cue) lies outside its predicted bootstrap CI in ≥ 2/3 of the density groups",
    "iii": "the sign of H8 (\"Δ(latency) increases as recall decreases\") is wrong in ≥ 50 % of detector pairs "
           "(evaluated on decided H8 cells)",
}


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def f4(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, float) and (math.isinf(x) or abs(x) >= 1e8):  # −1e9 = encoding of −∞ in the H2 bootstrap (a_P(ε) = ∞)
        return "+∞" if x > 0 else "−∞"
    return f"{x:+.4f}"


def pct(x):
    return "—" if x is None else f"{100 * x:.1f} %"


def main():
    sha = hashlib.sha256(CELLS.read_bytes()).hexdigest()
    if sha == CELLS_SHA_DISTRIBUTED:
        print("note: results/p2/prereg_cells.json is the copy distributed with the artifact (notes in English, every key and value "
          "identical to the frozen original, sha256 " + CELLS_SHA_FREEZE + ", which is not distributed); "
          "the check against the frozen original is skipped")
    else:
        assert sha == CELLS_SHA_FREEZE, sha
    cells = json.loads(CELLS.read_text(encoding="utf-8"))["cells"]
    conf = {c["id"]: c for c in cells if c["confirmatory"]}
    ob = json.loads((OUT / "obs_test.json").read_text(encoding="utf-8"))
    res = score(cells, ob["obs"], ob.get("boundary"))
    assert res["family_size"] == 72 and res["n_scored"] == 72 and res["n_missing"] == 0, (res["family_size"], res["n_scored"])
    rep = pd.read_parquet(OUT / "replay_test_all.parquet").set_index("id")
    obs_by = {o["id"]: o for o in ob["obs"]}
    rows = []
    for r in res["rows"]:
        c, x, o = conf[r["id"]], rep.loc[r["id"]], obs_by[r["id"]]
        iso = c["comparison"] == "iso_kpi"
        rows.append(dict(id=r["id"], group=group(c["hypothesis"]), hypothesis=c["hypothesis"], comparison=c["comparison"], kpi=c["kpi"],
                         eps=c.get("eps"), ego=c["ego"], M_bin=c["M_bin"], cue=c["cue"], r_level=c["r_level"], sign_pred=c["sign_pred"],
                         pred_value=(c.get("ddelta_pred") if c["comparison"] == "r_pair" else c.get("delta_pred")),
                         pred_a_G=c.get("a_cost") if iso else None, pred_a_P_iso=c.get("a_P_iso") if iso else None,
                         obs_value=(x["diff"] if iso else x["delta"]), lo=(o.get("diff_lo") if iso else o["lo"]),
                         hi=(o.get("diff_hi") if iso else o["hi"]), obs_sign=r["obs"], gate_cheaper=(x.get("gate_cheaper") if iso else None),
                         miss_G=x.get("miss_G"), a_G=x["a_G"], a_P_matched=x["a_P"], a_P_iso=(x.get("a_P_iso") if iso else None),
                         verdict=r["verdict"], verdict_vi=VI[r["verdict"]], p_boot=r.get("p_boot"), p_holm=r.get("p_holm"),
                         sig_holm=r.get("sig_holm"), n_events_test=int(x["n_events_test"]), n_seq_test=int(x["n_seq_test"]),
                         size_rule_test=bool(x["size_rule_test"]), n_events_train=int(c["n_events_train"]), n_seq_train=int(c["n_seq_train"])))
    df = pd.DataFrame(rows).sort_values(["group", "cue", "ego", "M_bin", "kpi"])
    df.to_csv(OUT / "cells_test.csv", index=False, encoding="utf-8")
    plus = df[df.sign_pred == "+"]
    res.update(cells_sha256=sha, freeze_tag=git("describe", "--tags", "--abbrev=0"), head=git("rev-parse", "HEAD"),
               generated=dt.datetime.now().isoformat(timespec="seconds"), verdict_words=VERDICT_WORDS[res["verdict"]],
               criterion_ii_note=ob.get("boundary_note"), criteria_text=CRIT_TEXT, delta_min=DELTA_MIN,
               n_size_rule_fail=int((~df.size_rule_test).sum()),
               plus_cells=dict(n=int(len(plus)), **{v: int((plus.verdict == v).sum()) for v in ("correct", "wrong", "inconclusive")}),
               by_group_counts={g: {v: int((d.verdict == v).sum()) for v in ("correct", "wrong", "inconclusive")} | {"n": int(len(d))}
                                for g, d in df.groupby("group")})
    (OUT / "score_test.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    write_md(df, res)
    print({k: v for k, v in res.items() if k not in ("rows", "criteria_text")})


def write_md(df, res):
    cr = res["criteria"]
    L = ["# RESULTS_28 — UAVDT TEST, frozen confirmatory family (generated automatically)", "",
         f"*Generated by `code/p3/p3_score_report.py` — {res['generated']}. PREREG: tag `{res['freeze_tag']}`; prereg_cells.json sha256 "
         f"`{res['cells_sha256']}` (= FREEZE). Observations: `code/p3/p3_replay_test.py` → results/p3/obs_test.json. Scoring: `code/p2/p2_prereg_score.py` "
         "(frozen). This file contains no interpretation beyond the criterion wording.*", "",
         "## Three-way summary", "",
         "| group | n | CORRECT | WRONG | INCONCLUSIVE |", "|---|---|---|---|---|"]
    for g, d in res["by_group_counts"].items():
        L.append(f"| {g} | {d['n']} | {d['correct']} | {d['wrong']} | {d['inconclusive']} |")
    tw = res["three_way"]
    L.append(f"| **total** | {tw['n']} | {round(tw['correct'] * tw['n'])} | {round(tw['wrong'] * tw['n'])} | {round(tw['inconclusive'] * tw['n'])} |")
    p = res["plus_cells"]
    L += ["", f"- Cells predicted \"+\": {p['n']} — CORRECT {p['correct']}, WRONG {p['wrong']}, INCONCLUSIVE {p['inconclusive']}.",
          f"- Cells failing the sample-size rule on TEST (≥ 30 events, ≥ 3 sequences) → INCONCLUSIVE: {res['n_size_rule_fail']}.",
          f"- Holm (reported only): {res['n_sig_holm']} cells significant after correction.", "",
          "## Criteria (wording of PREREG_28_DRAFT §4)", "",
          "| criterion | wording | TEST value | condition met |", "|---|---|---|---|",
          f"| P | {CRIT_TEXT['P']} | INCONCLUSIVE {pct(cr['P_share_inconclusive'])} | {'yes' if cr['P_untestable'] else 'no'} |",
          f"| 1 | {CRIT_TEXT['i']} | CORRECT / decided = {pct(cr['i_share_correct_of_decided'])} ({res['n_decided']} decided cells) | "
          f"{'yes' if cr['i_reject'] else 'no'} |",
          f"| 2 | {CRIT_TEXT['ii']} | not evaluated: {res['criterion_ii_note']} | — |",
          f"| 3 | {CRIT_TEXT['iii']} | WRONG / decided H8 = {pct(cr['iii_H8_share_wrong_of_decided'])} | {'yes' if cr['iii_reject'] else 'no'} |",
          "", f"**Conclusion (by the criterion wording): {res['verdict_words']}.**", "",
          "## Table of the 72 cells", "",
          "Δ̂ = miss_P − miss_G at matched cost (> 0: gate wins); H8: ΔΔ̂ = Δ̂(yolo26n_640) − Δ̂(yolo26s_1024); H2 (iso-KPI): a_G − a_P(ε). "
          "95 % CI: paired bootstrap over sequences, B = 1000, seed 42.", "",
          "| group | KPI | ε | ego | M_bin | cue | prediction | predicted value | observed | 95 % CI | gate cheaper (H2) | result | n events / sequences TEST |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in df.itertuples(index=False):
        eps = "—" if x.eps is None or (isinstance(x.eps, float) and math.isnan(x.eps)) else f"{x.eps:g}"
        gc = "—" if x.gate_cheaper is None or (isinstance(x.gate_cheaper, float) and math.isnan(x.gate_cheaper)) else ("yes" if x.gate_cheaper else "no")
        pv = f4(x.pred_value) if x.comparison != "iso_kpi" else f"a_G {x.pred_a_G:.3f} / a_P {x.pred_a_P_iso:.3f}"
        L.append(f"| {x.group} | {x.kpi} | {eps} | {x.ego} | {x.M_bin} | {x.cue} | {x.sign_pred} | {pv} | {f4(x.obs_value)} | "
                 f"[{f4(x.lo)}; {f4(x.hi)}] | {gc} | {x.verdict_vi} | {x.n_events_test} / {x.n_seq_test} |")
    L += ["", "Details: results/p3/cells_test.csv, results/p3/score_test.json."]
    (ROOT / "RESULTS_28.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
