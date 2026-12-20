"""Board energy measurement — analysis of the Orin energy campaign (plan: results/p12/ENERGY_PLAN.md; descriptive, after the confirmatory tests).

Reads results/p12/raw/campaign_<stamp>_*.json (copied from the board, sha256 checked against the board's SHA256SUMS), writes
results/p12/energy_summary.json, results/p12/energy_table.csv and paper/v4/numbers_energy.tex (macros \\NumE...).
Run: .venv\\Scripts\\python.exe code\\p12\\p12_energy_analyze.py [stamp]
"""
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "p12" / "raw"
OUT = ROOT / "results" / "p12"
TEX = ROOT / "paper" / "v4" / "numbers_energy.tex"
if "--out" in sys.argv:                                     # optional: --out <folder>
    TEX = Path(sys.argv[sys.argv.index("--out") + 1]).resolve() / "numbers_energy.tex"
    del sys.argv[sys.argv.index("--out"):sys.argv.index("--out") + 2]
TEX.parent.mkdir(parents=True, exist_ok=True)
CUES = ["raw_diff", "border_band", "orb_lite_diff", "tiny_det"]
TAG = {"raw_diff": "Raw", "border_band": "Border", "orb_lite_diff": "Orb", "tiny_det": "Tiny"}
NBOOT, SEED = 10000, 42


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, math.nan, math.nan, math.nan
    se = float(x.std(ddof=1) / math.sqrt(n))
    h = stats.t.ppf(0.975, n - 1) * se
    return m, m - h, m + h, se


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    h = stats.t.ppf(0.975, df) * se
    return float(d), float(d - h), float(d + h), float(df)


def main():
    stamps = sorted({Path(p).name.split("_")[1] + "_" + Path(p).name.split("_")[2] for p in glob.glob(str(RAW / "campaign_*_rest.json"))})
    stamp = sys.argv[1] if len(sys.argv) > 1 else stamps[-1]
    sums = RAW / f"SHA256SUMS_campaign_{stamp}.txt"
    bad = []
    for line in sums.read_text().splitlines():
        h, name = line.split()
        if sha(RAW / name) != h:
            bad.append(name)
    assert not bad, f"sha256 mismatch: {bad}"
    rest = json.loads((RAW / f"campaign_{stamp}_rest.json").read_text())
    runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RAW / f"campaign_{stamp}_[0-9][0-9]_*.json")))]
    valid = [r for r in runs if r["energy"] and r["sampler_errors"] <= 0.01 * r["energy"]["n_samples"] and r["energy"]["sample_hz"] >= 10]
    invalid = [f"{r['cfg']} r{r['rep']}" for r in runs if r not in valid]
    by = {}
    for r in valid:
        by.setdefault(r["cfg"], []).append(r)
    V = 600.0

    def E(r):
        return r["energy"]["VDD_IN"]["E_J"]

    def W(r):
        return r["wall_s"]

    tot = {c: [E(r) / r["video_s"] for r in rs] for c, rs in by.items()}            # J per second of video
    P_idle = [E(r) / W(r) for r in by["idle"]]
    Pi = float(np.mean(P_idle))
    e_det = [(E(r) - Pi * W(r)) / r["n_det"] for r in by["det_all"]]
    e_cue = {c: [(E(r) - Pi * W(r)) / r["n_cue"] for r in by[f"cue_{c}"]] for c in CUES}
    t_det = float(np.median([r["det_ms"]["median"] for r in by["det_all"]]))
    t_cue = {c: float(np.median([r["cue_ms"]["median"] for r in by[f"cue_{c}"]])) for c in CUES}
    sched_name = rest.get("schedules", "schedules.json")          # amendment 1: schedules_a1.json, recorded by the harness
    sched = json.loads((OUT / sched_name).read_text(encoding="utf-8"))
    assert rest.get("schedules_sha256") in (None, sha(OUT / sched_name)), "schedule file differs from the one the board used"
    rng = np.random.default_rng(SEED)

    def draw(x):
        m, _, _, se = tci(x)
        return rng.normal(m, se if np.isfinite(se) else 0.0, NBOOT)

    bPi, bdet = draw(P_idle), draw(e_det)
    bcue = {c: draw(e_cue[c]) for c in CUES}
    rows, summ = [], {}
    for pol in ["periodic", "gate"]:
        for c in CUES:
            cfg = f"{pol}_{c}"
            rs = by.get(cfg, [])
            if not rs:
                continue
            ndet = float(np.mean([r["n_det"] for r in rs]))
            ncue = float(np.mean([r["n_cue"] for r in rs]))
            wall = float(np.mean([W(r) for r in rs]))
            comp = dict(idle=bPi * wall / V, det=bdet * ndet / V, cue=(bcue[c] * ncue / V) if pol == "gate" else np.zeros(NBOOT))
            m, lo, hi, se = tci(tot[cfg])
            row = dict(cfg=cfg, policy=pol, cue_id=c, n=len(rs), total=m, total_lo=lo, total_hi=hi, n_det=ndet, n_cue=ncue, wall_s=wall,
                       act=ndet / 18000.0, lag_frac=float(np.mean([r["lag_frac"] for r in rs])),
                       tj_max=float(max(r["thermal"]["tj_max"] for r in rs)))
            for k, b in comp.items():
                row[k], row[k + "_lo"], row[k + "_hi"] = float(np.mean(b)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
            row["residual"] = row["total"] - row["idle"] - row["det"] - row["cue"]
            rows.append(row)
    for c in CUES:
        g, p = tot.get(f"gate_{c}"), tot.get(f"periodic_{c}")
        if g and p:
            d, lo, hi, df = welch(g, p)
            per = next(r for r in rows if r["cfg"] == f"periodic_{c}")
            above = per["total"] - per["idle"]
            v = "gate_less" if hi < 0 else ("gate_more" if lo > 0 else "not_resolved")
            summ[c] = dict(delta=d, lo=lo, hi=hi, df=df, pct_total=100 * d / per["total"], pct_above_idle=100 * d / above if above else math.nan,
                           verdict=v, kappa_orin=t_cue[c] / t_det, kappa_E=float(np.mean(e_cue[c]) / np.mean(e_det)),
                           kappa_star=(t_cue[c] / t_det) / sched["meta"][c]["c_main_bench"], c_bench=sched["meta"][c]["c_main_bench"],
                           # derived, post hoc (plan Sec. 4 reports e_cue/e_det): the energy ratio placed on the cue-cost sensitivity sweep
                           kappa_E_star=float(np.mean(e_cue[c]) / np.mean(e_det)) / sched["meta"][c]["c_main_bench"])
    cfg_tot = {c: tci(v) for c, v in tot.items()}
    out = dict(label="descriptive, measured after the confirmatory tests", stamp=stamp, schedules=sched_name, ram=rest.get("ram", False), n_runs=len(runs), n_valid=len(valid),
               invalid=invalid, rest=rest["rest"], info=rest["info"], P_idle_W=tci(P_idle), e_det_J=tci(e_det),
               e_cue_J={c: tci(v) for c, v in e_cue.items()}, t_det_ms=t_det, t_cue_ms=t_cue, totals={c: v for c, v in cfg_tot.items()},
               rows=rows, gate_vs_periodic=summ,
               det_all_wall_s=float(np.mean([W(r) for r in by["det_all"]])), det_all_lag=float(np.mean([r["lag_frac"] for r in by["det_all"]])),
               sample_hz=float(np.mean([r["energy"]["sample_hz"] for r in valid])),
               update_hz=float(np.mean([r["energy"]["update_hz_VDD_IN"] for r in valid])),
               tj_max_all=float(max(r["thermal"]["tj_max"] for r in valid)),
               gpu_mhz_det_all=float(np.mean([r["thermal"]["gpu_mhz_mean"] for r in by["det_all"]])),
               minutes=min(W(r) for r in valid) / 60.0, repeats=min(len(v) for v in by.values()),
               n_cfg=len(by), wall_paced=[float(min(W(r) for r in valid if r["cfg"] != "det_all")), float(max(W(r) for r in valid if r["cfg"] != "det_all"))],
               residual_max=float(max(abs(r["residual"]) for r in rows)))
    (OUT / "energy_summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    import csv
    with open(OUT / "energy_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_tex(out)
    print(json.dumps({k: out[k] for k in ("n_runs", "n_valid", "invalid", "P_idle_W", "e_det_J", "t_det_ms", "t_cue_ms")}, indent=1, default=float))
    for c, s in summ.items():
        print(c, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def write_tex(o):
    M = {}
    info = o["info"]
    M["NumEDevice"] = "Jetson Orin Nano Super developer kit (8 GB)"
    pm = info["nvpmodel"].replace("NV Power Mode:", "").split()
    M["NumEPowerMode"] = (pm[0] if pm else "15W") + r"~(as found)"
    M["NumEINAHz"] = f"{o['sample_hz']:.0f}"
    M["NumEMinutes"] = f"{math.floor(o['minutes']):d}"
    M["NumERepeats"] = f"{o['repeats']:d}"
    M["NumEPIdle"] = f2(o["P_idle_W"][0])
    M["NumEPRest"] = f2(o["rest"]["VDD_IN"]["P_mean_W"])
    M["NumEDetMs"] = f"{o['t_det_ms']:.1f}"
    M["NumEDetmJ"] = f"{1000 * o['e_det_J'][0]:.0f}"
    M["NumEDetAllLag"] = f"{100 * o['det_all_lag']:.0f}"
    M["NumETjMax"] = f"{o['tj_max_all']:.0f}"
    names = {"Per": None}
    for r in o["rows"]:
        t = TAG[r["cue_id"]]
        if r["policy"] == "gate":
            M[f"NumE{t}Cue"], M[f"NumE{t}Det"], M[f"NumE{t}Idle"] = f3(r["cue"]), f3(r["det"]), f2(r["idle"])
            M[f"NumE{t}Tot"] = f"{r['total']:.3f}"
        else:
            M[f"NumEPer{t}Det"], M[f"NumEPer{t}Idle"], M[f"NumEPer{t}Tot"] = f3(r["det"]), f2(r["idle"]), f"{r['total']:.3f}"
    for c, s in o["gate_vs_periodic"].items():
        t = TAG[c]
        M[f"NumE{t}Delta"] = f"{s['delta']:+.3f}".replace("+", "+")
        M[f"NumE{t}DeltaLo"] = f"{s['lo']:.3f}"
        M[f"NumE{t}DeltaHi"] = f"{s['hi']:.3f}"
        M[f"NumE{t}DeltaPct"] = f"{s['pct_total']:+.1f}"
        M[f"NumE{t}KappaOrin"] = f3(s["kappa_orin"])
        M[f"NumE{t}KappaStar"] = f2(s["kappa_star"])
        M[f"NumE{t}CueMs"] = f"{o['t_cue_ms'][c]:.1f}"
        M[f"NumE{t}KappaE"] = f3(s["kappa_E"])
        M[f"NumE{t}PctAbove"] = f"{s['pct_above_idle']:+.0f}"
    G = list(o["gate_vs_periodic"].values())
    for c, s in o["gate_vs_periodic"].items():
        M[f"NumE{TAG[c]}KappaEStar"] = f2(s["kappa_E_star"])
        M[f"NumE{TAG[c]}CBench"] = f3(s["c_bench"])
    M["NumEDeltaPctAbsMin"] = f"{min(abs(s['pct_total']) for s in G):.1f}"
    M["NumEDeltaPctAbsMax"] = f"{max(abs(s['pct_total']) for s in G):.1f}"
    M["NumEPctAboveAbsMin"] = f"{min(abs(s['pct_above_idle']) for s in G):.0f}"
    M["NumEPctAboveAbsMax"] = f"{max(abs(s['pct_above_idle']) for s in G):.0f}"
    M["NumEKappaStarMin"], M["NumEKappaStarMax"] = f2(min(s["kappa_star"] for s in G)), f2(max(s["kappa_star"] for s in G))
    M["NumEKappaEStarMin"], M["NumEKappaEStarMax"] = f2(min(s["kappa_E_star"] for s in G)), f2(max(s["kappa_E_star"] for s in G))
    M["NumEKappaOrinMin"], M["NumEKappaOrinMax"] = f3(min(s["kappa_orin"] for s in G)), f3(max(s["kappa_orin"] for s in G))
    M["NumEKappaEMin"], M["NumEKappaEMax"] = f3(min(s["kappa_E"] for s in G)), f3(max(s["kappa_E"] for s in G))
    M["NumENCfg"], M["NumENRuns"] = str(o["n_cfg"]), str(o["n_valid"])
    M["NumEWallPacedMin"], M["NumEWallPacedMax"] = f"{o['wall_paced'][0]:.1f}", f"{o['wall_paced'][1]:.1f}"
    M["NumEResidMax"] = f2(o["residual_max"])
    M["NumEPeriodicTotMin"] = f"{min(r['total'] for r in o['rows'] if r['policy'] == 'periodic'):.2f}"
    M["NumEPeriodicTotMax"] = f"{max(r['total'] for r in o['rows'] if r['policy'] == 'periodic'):.2f}"
    vs = [s["verdict"] for s in o["gate_vs_periodic"].values()]
    M["NumEGateLessN"], M["NumEGateMoreN"], M["NumENotResolvedN"] = (str(vs.count(v)) for v in ("gate_less", "gate_more", "not_resolved"))
    M["NumEDetAllMin"] = f"{o['det_all_wall_s'] / 60:.0f}"
    sd = json.loads((OUT / o["schedules"]).read_text(encoding="utf-8"))   # workload of the replay (Section S8)
    M["NumESubsetPct"] = f"{100 * sd['subset']['fraction']:.1f}" if sd.get("subset") else "100"
    M["NumESubsetGB"] = f"{sd['subset']['raw_gb']:.1f}" if sd.get("subset") else ""
    M["NumENSeq"], M["NumENFrames"] = str(len(sd["seqs"])), str(sd["n_frames"])
    M["NumECellBudget"], M["NumECellL"] = f"{sd['budget']:.2f}", sd["cell"].split("|")[4]
    M["NumECellDensity"] = sd["cell"].split("|")[2].replace(">", "more than ")
    M["NumEWarmS"], M["NumEDetPx"], M["NumETinyPx"], M["NumECoolC"] = "60", "1024", "320", "63"
    for c in CUES:
        m = sd["meta"][c]
        M[f"NumE{TAG[c]}AG"], M[f"NumE{TAG[c]}APer"] = f"{m['a_gate']:.3f}", f"{m['a_periodic']:.3f}"
    exc = [sd["meta"][c]["a_periodic"] - sd["meta"][c]["a_gate"] - sd["meta"][c]["c_main_bench"] for c in CUES]
    M["NumEStrideExcessMax"] = f"{max(exc):.3f}"                      # periodic fraction above a_G + c (per-sequence stride)
    del names
    lines = ["% generated by code/p12/p12_energy_analyze.py from results/p12/energy_summary.json -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
