"""Theory checks: numerical checks of THEORY_28.md by closed-form formulas + Monte Carlo (seed=42).

Each check records: name, statement (THEORY_28 §), sample size, largest deviation in units of σ (z), PASS/FAIL (|z| ≤ 3
for MC; error ≤ 1e-12 for identities). Output: results/p1/theory_checks.json.
Illustration numbers (ρ_onset, UAVDT median M) are read from results/p0_stats.json if present.
Run: python code/theory_checks.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p1"
OUT.mkdir(parents=True, exist_ok=True)
STATS = ROOT / "results" / "p0_stats.json"
SEED = 42
rng = np.random.default_rng(SEED)
CHECKS = []


def record(name, section, n, max_z=None, max_err=None, passed=None, zlist=None, **extra):
    if zlist is not None:
        # family of comparisons: besides max |z| (3σ criterion per comparison) also record the pooled χ²(k) test and the
        # expected number of 3σ exceedances
        from scipy.stats import chi2
        z = np.asarray([x for x in zlist if np.isfinite(x)])
        extra.update(n_comparisons=len(zlist), n_exceed_3sigma=int(np.sum(np.asarray(zlist) > 3)),
                     expected_exceed_3sigma_if_true=float(len(zlist) * 0.0026998),
                     chi2_sum_z2=float(np.sum(z ** 2)), chi2_p=float(chi2.sf(np.sum(z ** 2), len(z))) if len(z) else None,
                     n_nonfinite=int(len(zlist) - len(z)))
        max_z = float(max(zlist))
    if passed is None:
        passed = (max_z is None or max_z <= 3.0) and (max_err is None or max_err <= 1e-12)
    CHECKS.append(dict(name=name, section=section, n=n, max_z=max_z, max_err=max_err, passed=bool(passed), **extra))
    print(f"[{'PASS' if passed else 'FAIL'}] {section} {name} n={n} max_z={max_z} max_err={max_err}",
          {k: v for k, v in extra.items() if k.startswith(("n_comp", "n_exceed", "expected", "chi2_p"))})


def z_bin(ind, p):
    """z for an indicator variable with the binomial SE at the theoretical probability p (avoids sample σ = 0 when p ≈ 0 or 1)."""
    n = len(ind)
    m = float(np.mean(ind))
    se = math.sqrt(max(p * (1 - p), 0.0) / n)
    if se < 1e-12:
        return 0.0 if abs(m - p) < 1e-9 else float("inf")
    # p very close to 0/1: a deviation below the resolution 1/n does not count as a deviation
    return max(0.0, abs(m - p) - 0.5 / n) / se


def z_of(sample, want):
    m = float(np.mean(sample))
    se = float(np.std(sample, ddof=1) / math.sqrt(len(sample)))
    if se < 1e-12:  # constant sample (deterministic case): compare directly, with rounding tolerance
        return 0.0 if abs(m - want) < 1e-9 else float("inf")
    return abs(m - want) / se


# ======================================================================= §2 Lemma 1
def lemma_miss(D, S, r):
    """miss_r(D,S) = (1−r)^n (1 − f r), n = ⌊D/S⌋, f = frac(D/S). D, S real > 0."""
    x = np.asarray(D, float) / S
    n = np.floor(x + 1e-12)
    f = np.clip(x - n, 0.0, 1.0)
    q = 1.0 - r
    return np.where(n == 0, 1.0 - f * r, (q ** n) * (1.0 - f * r))


def looks_discrete(D, S, phase):
    """Periodic schedule with real stride S ≥ 1 on discrete frames: looks at frames ⌈φ + kS⌉, φ ~ U[0,S).
    The event occupies frames {0,…,D−1}. Returns the number of looks that fall inside the event."""
    # k runs from k_min such that ⌈φ+kS⌉ ≥ 0 until > D−1
    kmax = int(np.ceil((D + 1) / S)) + 2
    k = np.arange(-2, kmax)
    t = np.ceil(phase[:, None] + k[None, :] * S - 1e-12)
    return ((t >= 0) & (t <= D - 1)).sum(axis=1)


def check_lemma1():
    n_mc = 100_000
    cases = [(1, 5), (3, 10), (7, 5), (12, 10), (25, 12), (8, 8), (13, 3), (2, 240), (5, 2.5), (9, 3.7), (4, 1.6), (30, 7.25)]
    zs = []
    for D, S in cases:
        ph = rng.uniform(0, S, n_mc)
        N = looks_discrete(D, S, ph)
        n0, f = math.floor(D / S), D / S - math.floor(D / S)
        # law of N: P(N = n0+1) = f, P(N = n0) = 1 − f, no other value
        support_ok = bool(np.all((N == n0) | (N == n0 + 1)))
        zs.append(z_of((N == n0 + 1).astype(float), f))
        for r in (0.5, 0.8, 1.0):
            zs.append(z_of((1 - r) ** N, float(lemma_miss(D, S, r))))
        if not support_ok:
            zs.append(float("inf"))
    record("N = ⌊D/S⌋ + Bernoulli(frac(D/S)); miss_r = (1−r)^n(1−fr) (integer and real S)", "§2 Lemma 1", n_mc * len(cases), zlist=zs)
    # r=1 ⇒ (1 − D/S)_+ exactly
    D = np.arange(1, 301)
    err = max(float(np.max(np.abs(lemma_miss(D, S, 1.0) - np.clip(1 - D / S, 0, None)))) for S in (1, 2, 3, 5, 7.5, 10, 50, 120, 240))
    record("r=1 ⇒ miss = (1 − D/S)_+", "§2 Lemma 1(ii)", 300 * 9, max_err=err)
    # monotone non-increasing in D (continuous at D = nS)
    worst = 0.0
    for S in (1, 2, 3, 5, 10, 25.5, 120):
        for r in (0.3, 0.5, 0.8, 1.0):
            v = lemma_miss(np.linspace(0.01, 400, 40001), S, r)
            worst = max(worst, float(np.max(np.diff(v))))
    record("miss_r(D,S) is non-increasing in D", "§2 Lemma 2", 7 * 4 * 40001, max_err=max(worst, 0.0), passed=worst <= 1e-12)


def check_censoring():
    """Birth window: exact for r=1; upper bound for r<1; KM approximate. Simulates UAVDT-like data."""
    W, L = 120, 1200
    reps = 400
    diff_r1, gap_r05, km_z = [], [], []
    truth_r05, km_r05 = [], []
    S = 50
    for _ in range(reps):
        nb = rng.poisson(0.04 * L)
        b = rng.integers(0, L, nb)
        # mixture: 8% short tail (1–7), the rest geometric with mean 250
        short = rng.random(nb) < 0.08
        D = np.where(short, rng.integers(1, 8, nb), 1 + rng.geometric(1 / 250, nb))
        end = np.minimum(b + D - 1, L - 1)
        Dobs = end - b + 1
        cens = b + D - 1 > L - 1
        win = b <= L - 1 - W
        if win.sum() == 0:
            continue
        # r=1: window estimate on D_obs = estimate on the true D (per event)
        diff_r1.append(float(np.max(np.abs(lemma_miss(Dobs[win], S, 1.0) - lemma_miss(D[win], S, 1.0)))))
        gap_r05.append(float(np.mean(lemma_miss(Dobs[win], S, 0.5)) - np.mean(lemma_miss(D[win], S, 0.5))))
    record("r=1: birth-window estimate (D_obs) = true D for every S ≤ W", "§2 Cor. 1", reps, max_err=max(diff_r1))
    record("r<1: birth-window estimate is an upper bound (bias ≥ 0)", "§2 Cor. 1(ii)", reps, max_err=0.0, passed=min(gap_r05) >= -1e-12,
           min_gap=min(gap_r05), mean_gap=float(np.mean(gap_r05)))


# ======================================================================= §3 Theorem P1, kinematic + latency
def check_P1():
    """Point vehicle moving straight through a footprint of length L with v ≤ v_max; periodic detector τ = S/F on camera
    frames at F fps.
    Statement: f_det = F/S ≥ n·v_max/L ⇒ N ≥ n for EVERY phase ⇒ miss ≤ (1−r)^n ≤ ε. Independent of F."""
    theta, h, vmax, eps = math.radians(60), 100.0, 25.0, 0.01
    L = 2 * h * math.tan(theta / 2)
    res = {}
    min_ok = True
    zs = []
    for r in (0.5, 0.8, 0.95):
        n = math.ceil(math.log(eps) / math.log(1 - r))
        fdet_req = n * vmax / L
        for F in (10.0, 15.0, 30.0, 60.0, 120.0):
            S = math.floor(F / fdet_req)  # largest integer stride that guarantees F/S ≥ f_det_req
            if S < 1:
                continue
            m = 20_000
            v = rng.uniform(0.2 * vmax, vmax, m)
            t0 = rng.uniform(0, 1000, m)  # time of entering the footprint (seconds), arbitrary phase
            phase = rng.integers(0, S, m)
            # camera frames t_j = j/F; detector at j ≡ phase (mod S); vehicle visible in [t0, t0 + L/v)
            j0 = np.ceil(t0 * F - 1e-9).astype(np.int64)
            j1 = np.ceil((t0 + L / v) * F - 1e-9).astype(np.int64) - 1
            first = j0 + ((phase - j0) % S)
            N = np.where(first <= j1, (j1 - first) // S + 1, 0)
            min_ok &= bool(N.min() >= n)
            hit = rng.random((m, int(N.max()))) < r
            valid = np.arange(int(N.max()))[None, :] < N[:, None]
            missed = ~(hit & valid).any(axis=1)
            res[f"r{r}|F{F:g}"] = dict(n=n, S=S, f_det=F / S, f_det_req=fdet_req, N_min=int(N.min()), miss_mc=float(missed.mean()))
            # miss ≤ ε: one-sided check — MC does not exceed ε by more than 3σ
            se = math.sqrt(max(eps * (1 - eps), 1e-12) / m)
            zs.append(max(0.0, (missed.mean() - eps) / se))
    record("f_det ≥ n·v_max/L ⇒ N_min ≥ n (every phase) and miss ≤ ε, for F ∈ {10,…,120} fps", "§3 Thm P1", 15 * 20_000,
           max_z=max(zs), passed=min_ok and max(zs) <= 3, detail=res, L_m=L)
    # latency variant: P(L ≤ Lmax) = 1 − miss_r(min(D, Lmax+1), S); = 1 if r=1, S ≤ Lmax+1, D ≥ S
    zs, exact_one = [], True
    n_mc = 50_000
    for D in (2, 4, 7, 12, 40):
        for S in (1, 2, 3, 4, 6, 11, 20):
            for Lm in (3, 5, 10):
                for r in (1.0, 0.8, 0.5):
                    ph = rng.integers(0, S, n_mc)
                    # looks at offsets ph + kS (k ≥ 0) inside the event; L = offset of the first success
                    kmax = D // S + 2
                    offs = ph[:, None] + S * np.arange(kmax)[None, :]
                    inev = offs <= D - 1
                    succ = inev & (rng.random(offs.shape) < r)
                    Lfirst = np.where(succ.any(axis=1), np.where(succ, offs, 10 ** 9).min(axis=1), 10 ** 9)
                    ok = (Lfirst <= Lm).astype(float)
                    want = 1.0 - float(lemma_miss(min(D, Lm + 1), S, r))
                    zs.append(z_bin(ok, want))
                    if r == 1.0 and S <= Lm + 1 and D >= S:
                        exact_one &= bool(ok.min() == 1.0) and abs(want - 1.0) < 1e-12
    record("P(L ≤ Lmax) = 1 − miss_r(min(D,Lmax+1),S); =1 when r=1, S ≤ Lmax+1, D ≥ S", "§3 Cor. P1-lat", 5 * 7 * 3 * 3 * n_mc,
           zlist=zs, passed=max(zs) <= 3 and exact_one, exact_one_r1=exact_one)


# ======================================================================= §4 Theorem P2, optimal altitude
def check_P2():
    out = {}
    # log-logistic example in the pixel size s(h) = kappa/h: r = r_max / (1 + (s0/s)^β)
    kappa, s0, rmax = 1500.0, 12.0, 0.9  # 30 px at 50 m
    h = np.linspace(1, 2000, 400_000)
    for beta in (0.8, 1.0, 1.5, 3.0):
        r = rmax / (1 + (s0 * h / kappa) ** beta)
        g = -np.log(1 - r)
        psi = h * g
        i = int(np.argmax(psi))
        interior = 0 < i < len(h) - 1 and psi[-1] < psi[i] * 0.999
        rec = dict(beta=beta, argmax_h=float(h[i]), interior=bool(interior), psi_end_over_max=float(psi[-1] / psi[i]))
        if beta > 1:
            # exact FOC: d ln g / d ln h = −1 at h*
            dlng = np.gradient(np.log(g), np.log(h))
            j = int(np.argmin(np.abs(dlng[1000:-1000] + 1))) + 1000
            rec.update(foc_h=float(h[j]), approx_h_small_r=float(kappa / s0 * (beta - 1) ** (-1 / beta)))
        out[f"loglogistic_beta{beta}"] = rec
    ok_ll = (out["loglogistic_beta1.5"]["interior"] and out["loglogistic_beta3.0"]["interior"]
             and not out["loglogistic_beta0.8"]["interior"]
             and abs(out["loglogistic_beta3.0"]["foc_h"] - out["loglogistic_beta3.0"]["argmax_h"]) / out["loglogistic_beta3.0"]["argmax_h"] < 0.01)
    # logistic in s with a floor r0 > 0 as s → 0: no finite global minimum (counterexample)
    w = 3.0
    r = rmax / (1 + np.exp(-((kappa / h) - s0) / w))
    psi = h * -np.log(1 - r)
    out["logistic_floor"] = dict(r_floor=float(rmax / (1 + math.exp(s0 / w))), psi_increasing_tail=bool(np.all(np.diff(psi[-1000:]) > 0)),
                                 local_max_h=float(h[int(np.argmax(psi[: len(h) // 4]))]),
                                 psi_local_max=float(psi[: len(h) // 4].max()), psi_at_2000=float(psi[-1]))
    ok_floor = out["logistic_floor"]["psi_increasing_tail"]
    # integer version: f(h) ∝ ⌈ln ε / ln(1−r(h))⌉ / h has a minimum (lower semicontinuous, → ∞ at both ends)
    eps = 0.01
    beta = 3.0
    r = rmax / (1 + (s0 * h / kappa) ** beta)
    nint = np.ceil(np.log(eps) / np.log(1 - r) - 1e-12)
    f = nint / h
    k = int(np.argmin(f))
    out["integer_n"] = dict(argmin_h=float(h[k]), n_at_min=int(nint[k]), f_min=float(f[k]), f_ends=[float(f[0]), float(f[-1])])
    ok_int = 0 < k < len(h) - 1
    record("Thm P2: β>1 ⇒ interior h*, FOC d ln g/d ln h = −1; β ≤ 1 or floor r0>0 ⇒ no finite h*", "§4 Thm P2 + counterexample",
           len(h), max_err=0.0, passed=ok_ll and ok_floor and ok_int, detail=out)
    return out


# ======================================================================= §5 gate channel
def a_gate(rho, q_in, q_out, R):
    fR = 0.0 if R == math.inf else 1.0 / R
    return fR + (1 - fR) * (rho * q_in + (1 - rho) * q_out)


_PH = {}


def _phase_counts(T, w, R):
    """With uniform-phase refresh of period R: number of refreshes in the first w' frames (n_in) and in the rest (n_out),
    per phase."""
    key = (T, w, R)
    if key not in _PH:
        wp = min(w, T)
        ph = np.arange(int(R))[:, None]
        t = np.arange(T)[None, :]
        ref = (t - ph) % int(R) == 0
        _PH[key] = (ref[:, :wp].sum(axis=1), ref[:, wp:].sum(axis=1))
    return _PH[key]


def miss_gate(T, w, R, q_in, q_out, r):
    """Miss of gate+refresh over a KPI window of T frames; the first w' = min(w,T) frames are the onset window (q_in),
    the rest q_out (assumption A-sparse); uniform-phase refresh with period R (R=inf: no refresh).
    q_in may be an array (vectorised)."""
    wp = min(w, T)
    q_in = np.asarray(q_in, float)
    if R == math.inf:
        return (1 - r * q_in) ** wp * (1 - r * q_out) ** (T - wp)
    n_in, n_out = _phase_counts(T, w, R)
    v = ((1 - r) ** (n_in + n_out))[None, :] * (1 - r * q_in[..., None]) ** (wp - n_in)[None, :]         * ((1 - r * q_out) ** (T - wp - n_out))[None, :]
    out = v.mean(axis=-1)
    return out if out.shape != (1,) or np.ndim(q_in) else float(out[0])


def delta(T, w, R, q_in, q_out, rho, r, c=0.0):
    """Δ = miss_periodic(same cost a_G + c) − miss_gate. q_in may be an array."""
    q_in = np.asarray(q_in, float)
    a = np.minimum(a_gate(rho, q_in, q_out, R) + c, 1.0)
    mp = lemma_miss(T, 1.0 / a, r)
    res = mp - miss_gate(T, w, R, q_in, q_out, r)
    return float(res) if np.ndim(res) == 0 or (np.ndim(q_in) == 0) else res


def check_gate():
    # (1) activation: simulate a frame sequence with Poisson events, window w, Bernoulli gate, uniform-phase refresh
    zs = []
    for (lam, w, R, qi, qo) in [(0.04, 5, 30, 0.6, 0.02), (0.02, 3, 10, 0.9, 0.1), (0.08, 10, math.inf, 0.3, 0.05), (0.04, 5, 5, 0.5, 0.2)]:
        Lf, reps = 20_000, 30
        acts, rho_hat = [], []
        for _ in range(reps):
            I = np.zeros(Lf, bool)
            for b in np.flatnonzero(rng.random(Lf) < lam):
                I[b:b + w] = True
            G = rng.random(Lf) < np.where(I, qi, qo)
            ref = np.zeros(Lf, bool)
            if R != math.inf:
                ref[int(rng.integers(0, R))::int(R)] = True
            run = G | ref
            acts.append(run.mean())
            rho_hat.append(I.mean())
        # compare with the formula using the empirical ρ of each repetition
        want = np.array([a_gate(rh, qi, qo, R) for rh in rho_hat])
        zs.append(z_of(np.array(acts) - want, 0.0))
    record("a_G = 1/R + (1−1/R)[ρ q_in + (1−ρ) q_out]", "§5 Prop. G1", 4 * 30 * 20_000, zlist=zs)
    # (2) gate miss (single event) MC vs formula, r ∈ {1, 0.8, 0.5}
    zs = []
    n_mc = 60_000
    for (T, w, R, qi, qo) in [(4, 3, 10, 0.5, 0.05), (6, 5, 30, 0.8, 0.02), (11, 5, math.inf, 0.3, 0.1), (6, 6, 4, 0.2, 0.3), (31, 5, 20, 0.7, 0.01)]:
        for r in (1.0, 0.8, 0.5):
            wp = min(w, T)
            ph = rng.integers(0, int(R), n_mc) if R != math.inf else None
            t = np.arange(T)[None, :]
            ref = ((t - ph[:, None]) % int(R) == 0) if R != math.inf else np.zeros((n_mc, T), bool)
            q = np.where(t < wp, qi, qo)
            run = ref | (rng.random((n_mc, T)) < q)
            succ = run & (rng.random((n_mc, T)) < r)
            missed = (~succ.any(axis=1)).astype(float)
            zs.append(z_of(missed, miss_gate(T, w, R, qi, qo, r)))
    record("miss_G (gate ∨ refresh, A-ind, A-sparse) matches MC", "§5 Prop. G2", 15 * n_mc, zlist=zs)
    # (3) benefit–cost identity (r=1): Δ = G − C − T c when T(a_G + c) ≤ 1 and T ≤ R
    err = 0.0
    n = 0
    for _ in range(20_000):
        T = int(rng.integers(1, 40))
        w = int(rng.integers(1, T + 1))
        R = int(rng.integers(T, 200))
        qi, qo, rho, c = rng.random(), rng.random() * 0.2, rng.random() * 0.5, rng.random() * 0.02
        a = a_gate(rho, qi, qo, R)
        if T * (a + c) > 1:
            continue
        G = (1 - T / R) * (1 - (1 - qi) ** w * (1 - qo) ** (T - w))
        C = T * (1 - 1 / R) * (rho * qi + (1 - rho) * qo)
        err = max(err, abs(delta(T, w, R, qi, qo, rho, 1.0, c) - (G - C - T * c)))
        n += 1
    record("Δ = G − C − T·c (r=1)", "§5 Thm G3", n, max_err=err, passed=err <= 1e-10)
    # (4) the winning set in q_in is an interval; necessary condition q_out < (κ − cR/(R−1))/(1−ρ) (r=1)
    viol, nonint, n = 0, 0, 0
    for _ in range(3000):
        T = int(rng.integers(2, 32))
        w = int(rng.integers(1, T + 1))
        R = int(rng.integers(T + 1, 300)) if rng.random() < 0.8 else math.inf
        qo, rho, c = rng.random() ** 2, rng.random() * 0.6, rng.random() * 0.03 * (rng.random() < 0.5)
        qs = np.linspace(0, 1, 201)
        d = np.atleast_1d(delta(T, w, R, qs, qo, rho, 1.0, c))
        win = d > 1e-12
        if win.any():
            idx = np.flatnonzero(win)
            if not np.all(win[idx[0]:idx[-1] + 1]):
                nonint += 1
            kap = (1 - T / R) / (T * (1 - 1 / R)) if R != math.inf else 1 / T
            cR = c * (R / (R - 1) if R != math.inf else 1.0)
            if not ((1 - rho) * qo + cR < kap):
                viol += 1
        n += 1
    record("r=1: the winning q_in set is an interval; every winning configuration satisfies the necessary condition (N-G)", "§5 Cor. G4", n, max_err=0.0,
           passed=viol == 0 and nonint == 0, n_nonconvex=nonint, n_violate_necessary=viol)
    # (5) full-chain simulation (A-sparse dropped): the predicted sign of Δ matches the MC sign in a clear-win and a
    # clear-loss configuration
    res = {}
    zs = []
    for name, (lam, w, T, R, qi, qo) in {"win": (0.01, 3, 4, 60, 0.9, 0.005), "lose": (0.04, 5, 6, 30, 0.6, 0.15)}.items():
        Lf, reps = 30_000, 20
        dm = []
        for _ in range(reps):
            births = np.flatnonzero(rng.random(Lf - T) < lam)
            I = np.zeros(Lf, bool)
            for b in births:
                I[b:b + w] = True
            G = rng.random(Lf) < np.where(I, qi, qo)
            ref = np.zeros(Lf, bool)
            ref[int(rng.integers(0, R))::R] = True
            run = G | ref
            a = run.mean()
            S = 1.0 / a
            ph = rng.uniform(0, S)
            per = np.zeros(Lf, bool)
            per[np.unique(np.ceil(ph + S * np.arange(int(Lf / S) + 2)).astype(int).clip(0, Lf - 1))] = True
            mg = np.mean([not run[b:b + T].any() for b in births])
            mpp = np.mean([not per[b:b + T].any() for b in births])
            dm.append(mpp - mg)
        rho_hat = lam * w  # sparse approximation used for the prediction
        pred = delta(T, w, R, qi, qo, rho_hat, 1.0)
        res[name] = dict(delta_mc=float(np.mean(dm)), delta_se=float(np.std(dm, ddof=1) / math.sqrt(reps)), delta_pred_sparse=float(pred))
    sign_ok = res["win"]["delta_mc"] > 0 and res["lose"]["delta_mc"] < 0 and res["win"]["delta_pred_sparse"] > 0 and res["lose"]["delta_pred_sparse"] < 0
    record("Full chain (no A-sparse): sign of Δ matches the prediction", "§5 full-chain check", 2 * 20 * 30_000, max_err=0.0, passed=sign_ok, detail=res)


# ======================================================================= §5 Cor. G5 iso-KPI (r=1, ideal onset gate w=1, R=∞)
def check_isoKPI():
    """Reach latency-miss ≤ ε for events with D ≥ T: periodic needs a_P = (1−ε)/T; the onset gate (q_in=1 in the first frame)
    reaches miss 0 at cost a_G + c = ρ1 + (1−ρ1) q_out + c. Full-chain simulation."""
    res, zs = {}, []
    for (lam, T, qo, eps) in [(0.04, 4, 0.05, 0.05), (0.02, 11, 0.02, 0.01), (0.04, 6, 0.10, 0.02)]:
        Lf, reps = 40_000, 20
        a_g, m_g, a_p_list, m_p = [], [], [], []
        for _ in range(reps):
            births = np.flatnonzero(rng.random(Lf - T) < lam)
            I1 = np.zeros(Lf, bool)
            I1[births] = True
            run = I1 | (rng.random(Lf) < qo)
            a_g.append(run.mean())
            m_g.append(np.mean([not run[b:b + T].any() for b in births]))
            rho1 = I1.mean()
            # periodic with a_P = (1−ε)/T, uniform phase, real stride
            S = T / (1 - eps)
            ph = rng.uniform(0, S)
            per = np.zeros(Lf, bool)
            per[np.ceil(ph + S * np.arange(int(Lf / S) + 2)).astype(int).clip(0, Lf - 1)] = True
            m_p.append(np.mean([not per[b:b + T].any() for b in births]))
            a_p_list.append(rho1 + (1 - rho1) * qo)
        zs.append(z_of(np.array(a_g) - np.array(a_p_list), 0.0))
        zs.append(z_of(np.array(m_p), eps))
        res[f"lam{lam}|T{T}|qo{qo}|eps{eps}"] = dict(a_gate_mc=float(np.mean(a_g)), a_gate_formula=float(np.mean(a_p_list)),
                                                      miss_gate_mc=float(np.mean(m_g)), a_periodic=(1 - eps) / T, miss_periodic_mc=float(np.mean(m_p)))
    ok0 = all(v["miss_gate_mc"] == 0.0 for v in res.values())
    record("iso-KPI: periodic needs a=(1−ε)/T; ideal onset gate: a=ρ1+(1−ρ1)q_out, miss=0", "§5 Cor. G5", 3 * 20 * 40_000,
           zlist=zs, passed=max(zs) <= 3 and ok0, detail=res)


# ======================================================================= §5 Remark G2' (multi-look, r < 1)
def r_dagger(T, w, q_in, q_out, a):
    """Peak of Δ(r) = (1 − T a r) − (1 − r q_in)^{w'} (1 − r q_out)^{T−w'} on [0,1] (region T a < 1). Found numerically (fine grid)."""
    wp = min(w, T)
    r = np.linspace(0, 1, 100_001)
    d = (1 - T * a * r) - (1 - r * q_in) ** wp * (1 - r * q_out) ** (T - wp)
    return float(r[int(np.argmax(d))]), d


def check_multilook():
    """(1) MC: Δ(r) from the formula matches a single-event simulation (uniform-phase periodic lattice + Bernoulli gate);
    (2) Δ(r) concave, Δ(0)=0 (grid); (3) q_out = 0, w' = T: closed-form r† = (1 − (a/q_in)^{1/(T−1)})/q_in;
    (4) counterexample to the unconditional claim: r < r† ⇒ Δ decreases as r decreases."""
    zs, conc_ok, closed_err, n_cfg, below, cond_ok = [], True, 0.0, 0, 0, True
    n_mc = 40_000
    for (T, w, q_in, q_out, a) in [(4, 3, 1.0, 0.0, 0.09), (6, 5, 0.8, 0.02, 0.1), (4, 4, 0.5, 0.0, 0.05), (11, 10, 1.0, 0.01, 0.06), (6, 6, 1.0, 0.0, 0.12)]:
        assert T * a < 1
        S = 1 / a
        for r in (1.0, 0.8, 0.5, 0.3):
            ph = rng.uniform(0, S, n_mc)
            nP = looks_discrete(T, S, ph)
            mP = (rng.random((n_mc, int(nP.max()) + 1)) < r)
            detP = (mP[:, :] & (np.arange(mP.shape[1])[None, :] < nP[:, None])).any(axis=1)
            wp = min(w, T)
            q = np.r_[np.full(wp, q_in), np.full(T - wp, q_out)]
            detG = ((rng.random((n_mc, T)) < q[None, :]) & (rng.random((n_mc, T)) < r)).any(axis=1)
            want = (1 - T * a * r) - (1 - r * q_in) ** wp * (1 - r * q_out) ** (T - wp)
            zs.append(z_of(detG.astype(float) - detP.astype(float), want))
        rd, d = r_dagger(T, w, q_in, q_out, a)
        conc_ok &= bool(np.all(np.diff(d, 2) <= 1e-12) and abs(d[0]) < 1e-15)
        if q_out == 0 and min(w, T) == T:
            closed = min(1.0, (1 - (a / q_in) ** (1 / (T - 1))) / q_in)
            closed_err = max(closed_err, abs(closed - rd))
        # condition r† < 1 ⇔ Δ'(1) < 0 ⇔ T a > −miss_G'(1)
        wp = min(w, T)
        dmG1 = -((1 - q_in) ** wp * (1 - q_out) ** (T - wp)) * (wp * q_in / max(1 - q_in, 1e-300) + (T - wp) * q_out / (1 - q_out))             if q_in < 1 else (-(T - wp) * 0.0 if wp >= 2 else -(1 - q_out) ** (T - 1))
        cond = T * a > -dmG1
        cond_ok &= (cond == (rd < 1 - 1e-4))
        below += int(0.05 < rd < 1 - 1e-4)   # interior peak: below r† Δ decreases as r decreases → not unconditional
        n_cfg += 1
    record("Remark G2': Δ(r) matches MC; Δ concave, Δ(0)=0; closed-form r† (capped at 1) when q_out=0,w'=T; condition r†<1 ⇔ Ta > −miss_G'(1)", "§5 Remark G2'",
           n_mc * len(zs), zlist=zs, passed=max(zs) <= 3 and conc_ok and closed_err < 1e-4 and cond_ok,
           concave_ok=conc_ok, r_dagger_closed_max_err=closed_err, r_dagger_condition_ok=cond_ok,
           n_cfg=n_cfg, n_cfg_with_interior_peak=below,
           note="configuration q_in=0.5 (T=4, a=0.05) has r†=1: Δ decreases as r decreases on all of [0,1] → the Remark holds only conditionally")


def M_iso(T, eps, lam, q_b, q_o, c=0.0):
    """Largest M (continuous) for which the ideal onset gate is still cheaper than periodic at the same latency-miss ε (r=1)."""
    Q = ((1 - eps) / T - lam - c) / (1 - lam)
    if Q <= q_b:
        return 0.0
    if Q >= 1:
        return math.inf
    return math.log((1 - q_b) / (1 - Q)) / (-math.log(1 - q_o))


def illustrate_iso():
    if not STATS.exists():
        return None
    st = json.loads(STATS.read_text(encoding="utf-8"))
    try:
        lam = st["p0b"]["rho_onset"]["UAVDT"]["m0.00|w3"]["lambda_per_frame"]
        M_med = st["E0"]["UAVDT"]["main"]["M_median"]
    except KeyError:
        return None
    rows = []
    for Lm in (3, 5, 10, 30):
        T = Lm + 1
        for eps in (0.05, 0.01):
            for c in (0.0, 0.02, 0.05):
                Q = ((1 - eps) / T - lam - c) / (1 - lam)
                for q_b in (0.0, 0.05):
                    for q_o in (0.005, 0.01, 0.02):
                        mi = M_iso(T, eps, lam, q_b, q_o, c)
                        rows.append(dict(Lmax=Lm, T=T, eps=eps, c=c, lam=lam, a_periodic=(1 - eps) / T, q_out_max=Q,
                                         q_b=q_b, q_o=q_o, M_iso=(None if mi == math.inf else mi),
                                         gate_cheaper_at_M_median=bool(mi > M_med)))
    return dict(lambda_per_frame=lam, M_median=M_med, table=rows)


# ======================================================================= §6 Theorem P3
def q_out_eff(q_b, q_o, M):
    return 1 - (1 - q_b) * (1 - q_o) ** M


def can_win(T, w, R, rho, qo, r=1.0, c=0.0):
    qs = np.linspace(0, 1, 401)
    d = np.atleast_1d(delta(T, w, R, qs, qo, rho, r, c))
    return bool(d.max() > 1e-12), float(qs[int(np.argmax(d))]), float(d.max())


def M_star(T, w, R, rho, q_b, q_o, r=1.0, c=0.0, Mmax=400):
    """M* = smallest M such that no gate wins for any M' ≥ M (scan up to Mmax; checked against the necessary bound)."""
    wins = [can_win(T, w, R, rho, q_out_eff(q_b, q_o, M), r, c)[0] for M in range(Mmax + 1)]
    last = max([i for i, x in enumerate(wins) if x], default=-1)
    return last + 1


def M_nec(T, R, rho, q_b, q_o, c=0.0):
    """Upper bound from the necessary condition (N-G), r=1: q_out,eff ≥ (κ − cR/(R−1))/(1−ρ) ⇒ no win."""
    kap = (1 - T / R) / (T * (1 - 1 / R)) if R != math.inf else 1 / T
    cR = c * (R / (R - 1) if R != math.inf else 1.0)
    qmax = (kap - cR) / (1 - rho)
    if qmax <= q_b:
        return 0.0
    if qmax >= 1:
        return math.inf
    return math.log((1 - q_b) / (1 - qmax)) / (-math.log(1 - q_o))


def check_P3():
    # (1) q_out,eff MC
    zs = []
    for q_b, q_o, M in [(0.0, 0.01, 14), (0.05, 0.02, 7), (0.2, 0.005, 37), (0.0, 0.05, 3)]:
        n = 200_000
        fire = (rng.random(n) < q_b) | (rng.binomial(M, q_o, n) > 0)
        zs.append(z_of(fire.astype(float), q_out_eff(q_b, q_o, M)))
    record("q_out,eff = 1 − (1−q_b)(1−q_o)^M", "§6 Lemma P3.1", 4 * 200_000, zlist=zs)
    # (2) M* ≤ M_nec and for M ≥ ⌈M_nec⌉ no gate wins (r=1)
    ok, n = True, 0
    for T, w, R in [(4, 3, 60), (6, 5, 30), (11, 5, math.inf)]:
        for rho in (0.05, 0.10, 0.16):
            for q_b in (0.0, 0.05):
                for q_o in (0.005, 0.02, 0.05):
                    ms = M_star(T, w, R, rho, q_b, q_o, Mmax=120)
                    mn = M_nec(T, R, rho, q_b, q_o)
                    ok &= (ms <= math.ceil(mn) if mn != math.inf else True)
                    n += 1
    record("M* ≤ M_nec (closed-form bound) — r=1", "§6 Thm P3(i)", n, max_err=0.0, passed=ok)
    # (3) moving camera without compensation: q_b → 1 ⇒ no win; with cue cost c: no win when (1−ρ)q_out + cR/(R−1) ≥ κ
    no_win = all(not can_win(T, w, R, rho, q_out_eff(0.999, 0.01, 0))[0] for T, w, R in [(4, 3, 60), (6, 5, 30)] for rho in (0.05, 0.16))
    c_kill = all(not can_win(6, 5, 30, 0.10, 0.0, 1.0, c)[0] for c in (0.2, 0.3))
    record("q_b→1 ⇒ no gate wins; large enough cue cost c ⇒ no win", "§6 Thm P3(ii)", 6, max_err=0.0, passed=no_win and c_kill)


def illustrate_P3():
    """Numerical illustration: ρ_onset(w) from A5 (UAVDT), UAVDT median M; q_b, q_o are ILLUSTRATIVE values
    (the real values were measured on TRAIN before the freeze)."""
    if not STATS.exists():
        return None
    st = json.loads(STATS.read_text(encoding="utf-8"))
    try:
        rho = {w: st["p0b"]["rho_onset"]["UAVDT"][f"m0.00|w{w}"]["pooled"] for w in (3, 5, 10)}
        M_med = st["E0"]["UAVDT"]["main"]["M_median"]
    except KeyError:
        return None
    rows = []
    for Lm, w in ((3, 3), (5, 5), (10, 10)):
        T = Lm + 1
        for R in (math.inf, 60, 30):
            for q_b in (0.0, 0.05, 0.2):
                for q_o in (0.005, 0.01, 0.02, 0.05):
                    ms = M_star(T, w, R, rho[w], q_b, q_o, Mmax=200)
                    mn = M_nec(T, R, rho[w], q_b, q_o)
                    win_med = can_win(T, w, R, rho[w], q_out_eff(q_b, q_o, int(M_med)))
                    rows.append(dict(Lmax=Lm, T=T, w=w, R=("inf" if R == math.inf else R), rho=rho[w], q_b=q_b, q_o=q_o,
                                     M_star=ms, M_nec=(None if mn == math.inf else mn), M_median=M_med,
                                     gate_can_win_at_M_median=win_med[0], best_q_in=win_med[1], best_delta=win_med[2]))
    # q_in* at a few cells (fixed q_out), r=1 and r=0.8
    thr = []
    for Lm, w in ((3, 3), (5, 5)):
        T = Lm + 1
        for R in (math.inf, 30):
            for qo in (0.0, 0.01, 0.03, 0.05):
                for r in (1.0, 0.8):
                    qs = np.linspace(0, 1, 1001)
                    d = np.atleast_1d(delta(T, w, R, qs, qo, rho[w], r))
                    win = d > 1e-12
                    thr.append(dict(Lmax=Lm, w=w, R=("inf" if R == math.inf else R), q_out=qo, r=r, rho=rho[w],
                                    q_in_star=(float(qs[np.argmax(win)]) if win.any() else None),
                                    q_in_upper=(float(qs[len(qs) - 1 - np.argmax(win[::-1])]) if win.any() else None),
                                    max_delta=float(d.max())))
    return dict(rho_onset=rho, M_median=M_med, M_star_table=rows, q_in_star_table=thr,
                note="q_b, q_o, c are illustrative values; the real values were measured on TRAIN before the PREREG freeze")


# ======================================================================= v2 (post hoc theory, added after review)
# Notation: onset-age recall profile r(a), a = 0..T-1 (age 0 = onset frame); rbar_T = mean_{a<T} r(a); rbar_in = mean_{a<w'} r(a).
# Detector outcomes at successive ages may be dependent (any joint law with these marginals); the cue and the refresh phase are
# independent of the detector outcome (A-gate).

def rbar(r_a, n):
    return float(np.mean(np.asarray(r_a, float)[:n]))


def miss_P_age(T, a, r_a):
    """Prop. V2-A: periodic stride S = 1/a >= T with uniform phase puts at most one look in the window, at a uniform age;
    miss_P = 1 - T a rbar_T, for ANY dependence between looks (a single look)."""
    return 1.0 - T * a * rbar(r_a, T)


def jstar_v2(T, w, R, rho, c, r_a=None):
    """Prop. V2-B screening threshold: Delta <= (1-1/R) J (w' rbar_in - T rho rbar_T) - T c rbar_T, hence
    J <= J*_v2 := T c rbar_T / ((1-1/R)(w' rbar_in - T rho rbar_T)) implies Delta <= 0.
    Requires T(a_G + c) <= 1 (low budget) and w' rbar_in > T rho rbar_T (sparse events). r_a=None: constant recall.
    R = inf and constant recall give the v1 value J* = T c / (w' - T rho)."""
    wp = min(w, T)
    if r_a is None:
        r_in = r_T = 1.0
    else:
        r_in, r_T = rbar(r_a, wp), rbar(r_a, T)
    fR = 0.0 if R == math.inf else 1.0 / R
    den = (1 - fR) * (wp * r_in - T * rho * r_T)
    return T * c * r_T / den if den > 0 else math.inf


def bound_v2(T, w, R, q_in, q_out, rho, c, r_a):
    wp = min(w, T)
    fR = 0.0 if R == math.inf else 1.0 / R
    return (1 - fR) * (q_in - q_out) * (wp * rbar(r_a, wp) - T * rho * rbar(r_a, T)) - T * c * rbar(r_a, T)


def dependent_hits(n, r_a, phi, rng_):
    """(n × T) detector outcomes with exact marginals r(a) and AR(1) Gaussian-copula dependence phi in [0,1)."""
    from scipy.stats import norm
    T = len(r_a)
    z = np.empty((n, T))
    z[:, 0] = rng_.standard_normal(n)
    for t in range(1, T):
        z[:, t] = phi * z[:, t - 1] + math.sqrt(1 - phi ** 2) * rng_.standard_normal(n)
    return norm.cdf(z) < np.asarray(r_a)[None, :]


def mc_delta_v2(T, w, R, q_in, q_out, rho, c, r_a, phi, n, rng_):
    """MC of Delta = miss_P - miss_G for one event window (A-sparse gate, uniform refresh phase, periodic at a_G + c)."""
    wp = min(w, T)
    a = a_gate(rho, q_in, q_out, R) + c
    hitsP = dependent_hits(n, r_a, phi, rng_)
    hitsG = dependent_hits(n, r_a, phi, rng_)
    # periodic: S = 1/a >= T, uniform phase in [0, S) → one look at age floor(U) if U < T
    U = rng_.uniform(0, 1.0 / a, n)
    look = U < T
    age = np.minimum(np.floor(U).astype(int), T - 1)
    detP = look & hitsP[np.arange(n), age]
    t = np.arange(T)[None, :]
    q = np.where(t < wp, q_in, q_out)
    run = rng_.random((n, T)) < q
    if R != math.inf:
        ph = rng_.integers(0, int(R), n)[:, None]
        run |= (t - ph) % int(R) == 0
    detG = (run & hitsG).any(axis=1)
    d = (~detP).astype(float) - (~detG).astype(float)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))


def check_v2():
    rv = np.random.default_rng(SEED)
    # (A) periodic miss under age profile + dependence
    zs = []
    for (T, a, phi) in [(4, 0.2, 0.0), (4, 0.25, 0.8), (6, 0.1, 0.5), (6, 1 / 6, 0.9), (3, 0.3, 0.7)]:
        r_a = np.sort(rv.uniform(0.4, 0.99, T))
        n = 200_000
        hits = dependent_hits(n, r_a, phi, rv)
        U = rv.uniform(0, 1 / a, n)
        age = np.minimum(np.floor(U).astype(int), T - 1)
        miss = ~((U < T) & hits[np.arange(n), age])
        zs.append(z_of(miss.astype(float), miss_P_age(T, a, r_a)))
    record("V2-A: miss_P = 1 − T a r̄_T (T a ≤ 1, any dependence)", "v2 Prop. A", 5 * 200_000, zlist=zs)
    # (B) screening bound with finite refresh, age profile and dependence; J ≤ J*_v2 ⇒ Δ ≤ 0
    zs, n_scr, n_cfg = [], 0, 0
    worst_scr = -1.0
    while n_cfg < 60:
        T = int(rv.integers(2, 9))
        w = int(rv.integers(1, T + 1))
        R = [math.inf, 5, 15, 30, 60][int(rv.integers(0, 5))]
        q_out, rho, c = rv.uniform(0, 0.15), rv.uniform(0, 0.25), rv.uniform(0, 0.05)
        q_in = rv.uniform(q_out, 1)
        r_a = np.sort(rv.uniform(0.3, 1.0, T))
        a = a_gate(rho, q_in, q_out, R) + c
        if T * a > 1 or min(w, T) * rbar(r_a, min(w, T)) <= T * rho * rbar(r_a, T):
            continue
        n_cfg += 1
        phi = rv.uniform(0, 0.95)
        d, se = mc_delta_v2(T, w, R, q_in, q_out, rho, c, r_a, phi, 80_000, rv)
        b = bound_v2(T, w, R, q_in, q_out, rho, c, r_a)
        zs.append(max(0.0, d - b) / max(se, 1e-9))
        if q_in - q_out <= jstar_v2(T, w, R, rho, c, r_a):
            n_scr += 1
            worst_scr = max(worst_scr, (d - 0.0) / max(se, 1e-9))
    record("V2-B: Δ ≤ (1−1/R)J(w′r̄_in − Tρ r̄_T) − T c r̄_T (finite R, age profile, dependence)", "v2 Prop. B", n_cfg * 80_000, zlist=zs,
           n_screened=n_scr, worst_z_screened_positive=worst_scr)
    # (C) reductions: R = ∞, constant recall → v1 J*; chain model with κ = 1, constant r → Lemma 1
    err = 0.0
    for T in range(1, 12):
        for w in range(1, T + 1):
            for rho in (0.0, 0.05, 0.145):
                for c in (0.0, 0.02, 0.1):
                    if min(w, T) > T * rho:
                        err = max(err, abs(jstar_v2(T, w, math.inf, rho, c) - T * c / (min(w, T) - T * rho)))
                        err = max(err, abs(jstar_v2(T, w, math.inf, rho, c, np.full(T, 0.7)) - T * c / (min(w, T) - T * rho)))
    record("V2-C: R = ∞ and constant r reduce J*_v2 to the v1 J* = Tc/(w′ − Tρ)", "v2 Cor.", 11 * 11 * 9, max_err=err)
    err = 0.0
    for T in range(1, 9):
        for S in (1, 2, 3, 4, 5):
            for r in (0.3, 0.8, 0.944):
                # integer stride S, all phases: number of looks n or n+1; chain with κ=1 gives (1-r)^looks
                m = np.mean([(1 - r) ** len(range(ph, T, S)) for ph in range(S)])
                err = max(err, abs(m - float(lemma_miss(T, S, r))))
    record("V2-D: chain model with κ ≡ 1 and r(a) ≡ r reduces to Lemma 1", "v2 Prop. C", 8 * 5 * 3, max_err=err)


def v2_main():
    check_v2()
    out = dict(seed=SEED, all_passed=all(c["passed"] for c in CHECKS), n_checks=len(CHECKS), checks=CHECKS)
    o = ROOT / "results" / "p8"
    o.mkdir(parents=True, exist_ok=True)
    (o / "theory_checks_v2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("ALL PASSED" if out["all_passed"] else "SOME FAILED", len(CHECKS))


if __name__ == "__main__":
    import sys as _sys
    if "--v2" in _sys.argv:
        v2_main()
        raise SystemExit(0)
    check_lemma1()
    check_censoring()
    check_P1()
    p2 = check_P2()
    check_gate()
    check_isoKPI()
    check_multilook()
    check_P3()
    ill = illustrate_P3()
    iso = illustrate_iso()
    out = dict(seed=SEED, all_passed=all(c["passed"] for c in CHECKS), n_checks=len(CHECKS), checks=CHECKS, P2_example=p2, P3_illustration=ill, isoKPI_illustration=iso)
    (OUT / "theory_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("ALL PASSED" if out["all_passed"] else "SOME FAILED", len(CHECKS))
