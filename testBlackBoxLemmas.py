#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Numerical checks of the geometric lemmas behind Theorem 4 (Appendix F) and
the trap search of Sec. IV(e) of
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape".
=====================================================================
Canonical instance: linear self-convolution, amplitude profile A.

B1  Wrap lattice (Lemma F.3): for random non-affine integer vectors n,
    the gauge-quotient norm d_G(2 pi n) = min_{a,b} max_i |2 pi n_i - a - b i|
    is >= pi/2, with equality attained by the staircase n_i = ceil(i/2),
    whose image 2 pi n = affine - (pi/2)(-1)^i is the pi/2-comb.
    d_G is computed exactly as a Chebyshev (minimax) affine fit, by LP.
B2  Barrier on the tube boundary (Lemma F.4(b)): points with d_G = pi/4
    (random directions in the quotient, rescaled) satisfy G >= lambda_r/8.
B3  Star shape (Lemma F.4(c)): along rays from 0 inside T_1 the gap is
    nondecreasing.
B4  Improvability (Lemma F.6): at small normalized steps the success
    probability of an isotropic mutation tends to 1/2 at every sampled
    point of T_1 \ {0}.
B5  Trap search (Sec. IV(e)): L-BFGS from i.i.d. uniform phases on
    [-pi, pi]^N; PASS if every run reaches G < 1e-6 Y(0).

Usage:  python3 testBlackBoxLemmas.py [B1 B2 B3 B4 B5]
@author: Ofer M. Shir (Tel-Hai University)
"""
import sys
import time
import numpy as np
from scipy.optimize import linprog, minimize

from assess1p1ESconvergence import SHGGap


def d_gauge(x):
    """Gauge-quotient l_inf norm min_{a,b} max_i |x_i - a - b i| (LP)."""
    N = len(x)
    i = np.arange(N, dtype=float)
    # variables (a, b, t); minimize t s.t. +-(x - a - b i) <= t
    A_ub = np.vstack([np.column_stack([-np.ones(N), -i, -np.ones(N)]),
                      np.column_stack([np.ones(N), i, -np.ones(N)])])
    b_ub = np.concatenate([-x, x])
    res = linprog([0, 0, 1], A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)] * 3, method="highs")
    return res.fun


def grad(qs, d):
    g = qs.A * np.exp(1j * d)
    F = np.convolve(g, g)
    c = np.correlate(F, g, mode="full")[len(g) - 1:2 * len(g) - 1]
    return 4 * np.imag(g * np.conj(c))


def project(qs, d):
    return d - qs.gauge @ (qs.gauge.T @ d)


def B1(N=12, trials=3000, seed=11):
    rng = np.random.default_rng(seed)
    worst = np.inf
    for _ in range(trials):
        n = rng.integers(-2, 3, N)
        if np.all(np.diff(n, 2) == 0):
            continue                                   # affine: lattice 0
        worst = min(worst, d_gauge(2 * np.pi * n))
    stair = d_gauge(2 * np.pi * np.ceil(np.arange(N) / 2))   # 0,1,1,2,2,...
    for _ in range(trials):                            # perturbed staircases
        n = np.ceil(np.arange(N) / 2) + rng.integers(-1, 2, N) * (
            rng.random(N) < 0.1)
        if np.all(np.diff(n, 2) == 0):
            continue
        worst = min(worst, d_gauge(2 * np.pi * n))
    ok = worst >= np.pi / 2 - 1e-9 and abs(stair - np.pi / 2) < 1e-9
    print(f"  B1 N={N}: min d_G(2 pi n) over non-affine n = {worst:.6f} "
          f"(bound pi/2 = {np.pi / 2:.6f}); staircase ceil(i/2) attains "
          f"{stair:.6f}  {'PASS' if ok else 'FAIL'}")
    return ok


def B2(Ns=(10, 32, 64), draws=2000, seed=12):
    ok = True
    rng = np.random.default_rng(seed)
    for N in Ns:
        qs = SHGGap(N)
        ratios = []
        for _ in range(draws):
            u = project(qs, rng.standard_normal(N))
            x = u * (np.pi / 4) / d_gauge(u)            # d_G(x) = pi/4
            ratios.append(qs.gap(x) / (qs.lamr / 8))
        ratios = np.array(ratios)
        ok &= ratios.min() >= 1 - 1e-9
        print(f"  B2 N={N}: min G/(lambda_r/8) on d_G = pi/4 over {draws} "
              f"draws = {ratios.min():.3f}  "
              f"{'PASS' if ratios.min() >= 1 - 1e-9 else 'FAIL'}")
    return ok


def B3(Ns=(10, 32, 64), rays=300, steps=200, seed=13):
    ok = True
    rng = np.random.default_rng(seed)
    for N in Ns:
        qs = SHGGap(N)
        worst = 0.0
        for _ in range(rays):
            u = project(qs, rng.standard_normal(N))
            x = u * (np.pi / 4) / d_gauge(u)            # boundary of T_1
            vals = np.array([qs.gap(t * x)
                             for t in np.linspace(0, 1, steps)])
            worst = min(worst, np.diff(vals).min() / qs.Y0)
        good = worst >= -1e-12
        ok &= good
        print(f"  B3 N={N}: most negative increment of G along rays in "
              f"T_1 = {worst:.2e} Y0  {'PASS' if good else 'FAIL'}")
    return ok


def B4(N=32, points=50, probes=4000, seed=14):
    rng = np.random.default_rng(seed)
    qs = SHGGap(N)
    worst = {}
    for s in (1e-1, 1e-2, 1e-3):
        mins = []
        for _ in range(points):
            u = project(qs, rng.standard_normal(N))
            x = u * rng.uniform(0.05, 0.99) * (np.pi / 4) / d_gauge(u)
            rho = qs.rho(x)
            g0 = qs.gap(x)
            Z = rng.standard_normal((probes, N))
            succ = np.mean([qs.gap(x + s * rho * z) < g0 for z in Z])
            mins.append(succ)
        worst[s] = min(mins)
        print(f"  B4 N={N}: sigma = {s:g} * ||P x||: min success prob "
              f"over {points} points = {worst[s]:.3f}")
    ok = worst[1e-3] > 0.45
    print(f"  B4 overall (-> 1/2 as sigma -> 0): {'PASS' if ok else 'FAIL'}")
    return ok


def B5(seed=7):
    rng = np.random.default_rng(seed)
    cases = [(N, None, s) for N, s in ((8, 400), (12, 400), (16, 300),
                                       (24, 200), (32, 200), (64, 100),
                                       (80, 100), (160, 50))]
    for N in (32, 64):
        x = np.linspace(-1, 1, N)
        cases.append((N, np.exp(-x ** 2 / (2 * 0.4 ** 2)), 100))
        cases.append((N, np.random.default_rng(N).uniform(0.3, 1.0, N), 100))
    total, fails = 0, 0
    for N, A, starts in cases:
        qs = SHGGap(N, A)
        worst = 0.0
        for _ in range(starts):
            d0 = rng.uniform(-np.pi, np.pi, N)
            res = minimize(lambda x: qs.gap(x) / qs.Y0, d0,
                           jac=lambda x: grad(qs, x) / qs.Y0,
                           method="L-BFGS-B",
                           options=dict(maxiter=50000, gtol=1e-13,
                                        ftol=1e-16))
            G = qs.gap(res.x) / qs.Y0
            worst = max(worst, G)
            fails += G >= 1e-6
        total += starts
        prof = "top-hat" if A is None else "variant"
        print(f"  B5 N={N:3d} ({prof}): {starts} starts, max final "
              f"G/Y0 = {worst:.1e}")
    print(f"  B5 overall: {total - fails}/{total} reached the optimum "
          f"lattice  {'PASS' if fails == 0 else 'FAIL'}")
    return fails == 0


if __name__ == "__main__":
    todo = [a.upper() for a in sys.argv[1:]] or ["B1", "B2", "B3", "B4", "B5"]
    table = {"B1": B1, "B2": B2, "B3": B3, "B4": B4, "B5": B5}
    for name in todo:
        print(f"[{name}]")
        t0 = time.time()
        table[name]()
        print(f"  done in {time.time() - t0:.1f}s")
