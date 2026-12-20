"""Tests of the post hoc theory (THEORY_28_V2.md): Prop. A (periodic miss under age-specific recall and any dependence),
Prop. B (screening bound with finite refresh), reductions to the v1 statements, and the recall-chain model of code/p7/p7_v4.py.
Exact checks use enumeration over refresh phases and cue patterns with independent looks (a special case of 'any dependence');
the dependent case is checked by Monte Carlo in theory_checks.py --v2.
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "p7"))
from theory_checks import a_gate, bound_v2, jstar_v2, lemma_miss, miss_gate, miss_P_age  # noqa: E402


def exact_gate_miss_age(T, w, R, q_in, q_out, r_a):
    """exact miss of gate OR refresh with independent looks and age-specific recall."""
    wp = min(w, T)
    q = np.r_[np.full(wp, q_in), np.full(T - wp, q_out)]
    phases = [None] if R == math.inf else range(int(R))
    tot = 0.0
    for ph in phases:
        ref = np.zeros(T, bool) if ph is None else np.array([(t - ph) % int(R) == 0 for t in range(T)])
        p_run = np.where(ref, 1.0, q)
        tot += float(np.prod(1 - p_run * np.asarray(r_a)))
    return tot / len(phases)


def test_prop_a_constant_recall_matches_lemma1():
    for T in range(1, 9):
        for a in (0.05, 0.1, 1 / T):
            if T * a > 1 + 1e-12:
                continue
            assert abs(miss_P_age(T, a, np.full(T, 0.8)) - float(lemma_miss(T, 1 / a, 0.8))) < 1e-12


def test_prop_b_bound_exact_independent_looks():
    rng = np.random.default_rng(11)
    n = 0
    for _ in range(4000):
        T = int(rng.integers(2, 9))
        w = int(rng.integers(1, T + 1))
        R = [math.inf, 4, 10, 30][int(rng.integers(0, 4))]
        q_out, rho, c = rng.uniform(0, 0.2), rng.uniform(0, 0.3), rng.uniform(0, 0.06)
        q_in = rng.uniform(q_out, 1)
        r_a = np.sort(rng.uniform(0.2, 1, T))
        a = a_gate(rho, q_in, q_out, R) + c
        if T * a > 1:
            continue
        n += 1
        d = miss_P_age(T, a, r_a) - exact_gate_miss_age(T, w, R, q_in, q_out, r_a)
        assert d <= bound_v2(T, w, R, q_in, q_out, rho, c, r_a) + 1e-12
    assert n > 500


def test_screen_implies_no_gate_win():
    rng = np.random.default_rng(12)
    hit = 0
    for _ in range(6000):
        T = int(rng.integers(2, 9))
        w = int(rng.integers(1, T + 1))
        R = [math.inf, 10, 30][int(rng.integers(0, 3))]
        q_out, rho, c = rng.uniform(0, 0.1), rng.uniform(0, 0.2), rng.uniform(0.005, 0.06)
        r_a = np.sort(rng.uniform(0.3, 1, T))
        js = jstar_v2(T, w, R, rho, c, r_a)
        if not np.isfinite(js):
            continue
        q_in = q_out + rng.uniform(0, 1) * min(js, 1 - q_out)
        a = a_gate(rho, q_in, q_out, R) + c
        if T * a > 1:
            continue
        hit += 1
        assert miss_P_age(T, a, r_a) - exact_gate_miss_age(T, w, R, q_in, q_out, r_a) <= 1e-12
    assert hit > 300


def test_reduction_to_v1_jstar():
    for T in range(1, 10):
        for w in range(1, 10):
            wp = min(w, T)
            for rho in (0.0, 0.1):
                if wp <= T * rho:
                    continue
                for c in (0.01, 0.1):
                    assert abs(jstar_v2(T, w, math.inf, rho, c) - T * c / (wp - T * rho)) < 1e-12
                    assert abs(jstar_v2(T, w, 30, rho, c) - 30 / 29 * T * c / (wp - T * rho)) < 1e-12


def test_v1_bound_is_special_case():
    # R = inf, constant recall: bound_v2 = r [J (w' - T rho) - T c]  (paper eq. jstar)
    for T, w, q_in, q_out, rho, c, r in [(4, 5, 0.3, 0.05, 0.1, 0.02, 0.9), (6, 3, 0.6, 0.1, 0.05, 0.0, 0.5)]:
        wp = min(w, T)
        want = r * ((q_in - q_out) * (wp - T * rho) - T * c)
        assert abs(bound_v2(T, w, math.inf, q_in, q_out, rho, c, np.full(T, r)) - want) < 1e-12


def test_chain_model_reduces_to_gate_formula():
    from p7_v4 import gate_pattern_probs, miss_table
    for T, w, R, qi, qo, r in [(4, 5, 30, 0.3, 0.05, 0.9), (6, 5, 30, 0.1, 0.03, 0.944), (6, 3, math.inf, 0.5, 0.1, 0.7)]:
        mt = miss_table(T, np.full(40, r), np.ones(30))
        got = float(gate_pattern_probs(T, w, R, qi, qo) @ mt)
        assert abs(got - float(miss_gate(T, w, R, qi, qo, r))) < 1e-12


def test_chain_model_dependence_raises_floor():
    from p7_v4 import miss_table
    r = np.full(40, 0.88)
    indep = miss_table(4, r, np.ones(30))[-1]
    dep = miss_table(4, r, np.full(30, 6.0))[-1]
    assert abs(indep - 0.12 ** 4) < 1e-12
    assert dep > 100 * indep
