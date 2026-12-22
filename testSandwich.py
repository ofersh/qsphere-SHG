#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Numerical assessment of the sin^2 sandwich (Corollary 4) -- Table III
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape" 
=====================================================================
Two INDEPENDENT computations of the SHG yield gap:

  DIRECT : E_i = A_i exp(i delta_i);  E2 = E * E (self-convolution);
           Y(delta) = sum_s |E2[s]|^2 ;  G = Y(0) - Y(delta).

  SIN^2  : G(delta) = 2 * sum_s sum_{(i,j),(p,q) on shell s}
                      A_i A_j A_p A_q * sin^2( l ),
           l = (delta_i + delta_j - delta_p - delta_q)/2
           (ordered pairs i+j = p+q = s).

Quadratic tangent:  Q(delta) = 2 * sum w * l^2  ( = (1/2) d^T H d ).

Weight convention: `w` below is alpha_i alpha_p = A_i A_j A_p A_q,
i.e. HALF the manuscript's w_k = 2 A_i A_j A_p A_q; the factor 4 in
hessian_analytic() compensates, so the assembled H equals the
manuscript's H = sum_k 2 w_k a_k a_k^T (eq. QH).

Scope: T1 sweeps sizes and all three amplitude profiles; T2-T6 run at
the single size D with one profile each.  T4 draws from the RAW inf-ball
||delta||_inf <= pi/4 (g = 0 certifies membership), a subset of T(1).

Tests
-----
T1  Identity           : |G_direct - G_sin2| at machine precision,
                         unrestricted delta in [-pi, pi]^N, several N
                         and amplitude profiles (top-hat/Gauss/random).
T2  Gauge kernel       : constant + linear phases leave G at 0 exactly;
                         torus wrinkle: the alternating comb
                         (pi/2)(-1)^i IS gauge (slope-pi linear phase).
T3  Hessian consistency: finite-difference Hessian of the DIRECT gap
                         at 0 vs the analytic H = sum 4 w a a^T
                         (= sum_k 2 w_k a_k a_k^T, see convention);
                         kernel = {constant, linear} (rank = N - 2).
T4  Sandwich on T_1    : (4/pi^2) Q <= G <= Q for ||delta||_inf <= pi/4,
                         zero tolerance for violations; empirical
                         min/max of G/Q reported.
T5  Sharpness          : the quarter-wave alternating comb
                         (pi/4)(-1)^i attains G/Q = 4/pi^2 EXACTLY
                         (every contributing l sits at +-pi/2);
                         G/Q -> 1 as delta -> 0.
T6  Beyond the region  : amplitude ramp t * dhat; the certified bound
                         holds for t <= pi/4 and the pointwise Jordan
                         condition max|l| <= pi/2 marks the true onset
                         of violation. Figure exported.

Usage:  python3 testSandwich.py [D]       (default D = 160; Table III
        reports the worst case over D in {32, 64, 80, 160})
Output: PASS/FAIL log to stdout; T6_sandwich_ramp.png.

@author: Ofer M. Shir (Tel-Hai University)
"""

import numpy as np

RNG_SEED = 20260708
LOWER = 4.0 / np.pi ** 2
D = 160 #number of pixels when set globally

# ---------------------------------------------------------------------
# The two independent evaluators
# ---------------------------------------------------------------------
def yield_direct(A, delta):
    """SHG yield from the physical definition: self-convolution power."""
    E = A * np.exp(1j * delta)
    E2 = np.convolve(E, E)               # E2[s] = sum_{i+j=s} E_i E_j
    return float(np.sum(np.abs(E2) ** 2))


def gap_direct(A, delta):
    return yield_direct(A, np.zeros_like(delta)) - yield_direct(A, delta)


def _shells(N):
    """Index lists per shell s = i + j."""
    return [np.arange(max(0, s - N + 1), min(s, N - 1) + 1)
            for s in range(2 * N - 1)]


def gap_and_Q_sin2(A, delta, shells=None):
    """Shell sin^2 representation of the gap, and the quadratic tangent
    Q, computed in one pass. Ordered pairs; diagonal terms vanish."""
    N = len(A)
    shells = shells or _shells(N)
    G, Q, lmax = 0.0, 0.0, 0.0
    for s, I in enumerate(shells):
        a = A[I] * A[s - I]                       # alpha_i = A_i A_{s-i}
        v = delta[I] + delta[s - I]               # v_i = d_i + d_{s-i}
        L = 0.5 * (v[:, None] - v[None, :])       # l for ordered pairs
        W = a[:, None] * a[None, :]
        G += 2.0 * float(np.sum(W * np.sin(L) ** 2))
        Q += 2.0 * float(np.sum(W * L ** 2))
        if L.size:
            lmax = max(lmax, float(np.abs(L).max()))
    return G, Q, lmax


def hessian_analytic(A):
    """H = grad^2 G(0) = sum over ordered shell pairs of 4 w a a^T,
    a = (e_i + e_j - e_p - e_q)/2, assembled densely."""
    N = len(A)
    H = np.zeros((N, N))
    for s, I in enumerate(_shells(N)):
        a = A[I] * A[s - I]
        m = len(I)
        # accumulate sum_{i,p} 4 * a_i a_p * u_{ip} u_{ip}^T with
        # u = (e_{I_i} + e_{s-I_i} - e_{I_p} - e_{s-I_p}) / 2
        for ii in range(m):
            for pp in range(m):
                w = a[ii] * a[pp]
                if w == 0.0 or ii == pp:
                    continue
                u = np.zeros(N)
                u[I[ii]] += .5
                u[s - I[ii]] += .5
                u[I[pp]] -= .5
                u[s - I[pp]] -= .5
                H += 4.0 * w * np.outer(u, u)
    return H


def hessian_fd(A, h=1e-4):
    """Finite-difference Hessian of the DIRECT gap at delta = 0."""
    N = len(A)
    H = np.zeros((N, N))
    for i in range(N):
        for j in range(i, N):
            d = np.zeros(N)
            d[i] += h
            d[j] += h
            fpp = gap_direct(A, d)
            d[j] -= 2 * h
            fpm = gap_direct(A, d)
            d[i] -= 2 * h
            fmm = gap_direct(A, d)
            d[j] += 2 * h
            fmp = gap_direct(A, d)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return H


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------
def profiles(N, rng):
    idx = np.arange(N)
    return {
        "top-hat":  np.ones(N),
        "gaussian": np.exp(-0.5 * ((idx - (N - 1) / 2) / (N / 5)) ** 2),
        "random":   rng.uniform(0.1, 1.0, N),
    }


def T1_identity(rng):
    worst = 0.0
    for N in (8, 16, 24, 64, 80):
        shells = _shells(N)
        for name, A in profiles(N, rng).items():
            scale = yield_direct(A, np.zeros(N))
            for _ in range(200):
                d = rng.uniform(-np.pi, np.pi, N)
                g1 = gap_direct(A, d)
                g2, _, _ = gap_and_Q_sin2(A, d, shells)
                worst = max(worst, abs(g1 - g2) / scale)
    ok = worst < 1e-12
    print(f"T1 identity          : {'PASS' if ok else 'FAIL'}  "
          f"(worst relative deviation {worst:.2e})")
    return ok


def T2_gauge(rng):
    N = D
    A = profiles(N, rng)["gaussian"]
    idx = np.arange(N)
    worst = 0.0
    for _ in range(50):
        d = rng.uniform(-1, 1, N)
        g0 = gap_direct(A, d)
        c, lam = rng.uniform(-np.pi, np.pi, 2)
        worst = max(worst, abs(gap_direct(A, d + c + lam * idx) - g0))
    comb = (np.pi / 2) * (-1.0) ** idx           # = pi/2 + pi*idx on torus
    g_comb = abs(gap_direct(A, comb))
    ok = worst < 1e-9 and g_comb < 1e-9
    print(f"T2 gauge kernel      : {'PASS' if ok else 'FAIL'}  "
          f"(affine drift {worst:.2e}; pi/2-comb gap {g_comb:.2e})")
    return ok


def T3_hessian(rng):
    N = D
    A = profiles(N, rng)["random"]
    Ha, Hf = hessian_analytic(A), hessian_fd(A)
    rel = np.linalg.norm(Ha - Hf) / np.linalg.norm(Ha)
    ev = np.linalg.eigvalsh(Ha)
    rank = int(np.sum(ev > 1e-9 * ev.max()))
    ok = rel < 1e-5 and rank == N - 2
    print(f"T3 Hessian           : {'PASS' if ok else 'FAIL'}  "
          f"(FD relative error {rel:.2e}; rank {rank} = N-2 with "
          f"kernel = {{const, linear}})")
    return ok


def T4_sandwich(rng, trials=4000):
    N = D
    shells = _shells(N)
    A = profiles(N, rng)["gaussian"]
    rmin, rmax, viol = np.inf, -np.inf, 0
    for _ in range(trials):
        d = rng.uniform(-np.pi / 4, np.pi / 4, N)
        g, q, _ = gap_and_Q_sin2(A, d, shells)
        if q < 1e-14:
            continue
        r = g / q
        rmin, rmax = min(rmin, r), max(rmax, r)
        if r < LOWER - 1e-12 or r > 1.0 + 1e-12:
            viol += 1
    ok = viol == 0
    print(f"T4 sandwich on T_1   : {'PASS' if ok else 'FAIL'}  "
          f"({viol} violations / {trials}; G/Q in "
          f"[{rmin:.6f}, {rmax:.6f}] vs [4/pi^2, 1] = "
          f"[{LOWER:.6f}, 1])")
    return ok


def T5_sharpness(rng):
    N = D
    shells = _shells(N)
    A = profiles(N, rng)["random"]
    idx = np.arange(N)
    comb = (np.pi / 4) * (-1.0) ** idx           # quarter-wave comb
    g, q, _ = gap_and_Q_sin2(A, comb, shells)
    dev_low = abs(g / q - LOWER)
    d0 = rng.uniform(-1, 1, N) * 1e-4            # near the optimum
    g0, q0, _ = gap_and_Q_sin2(A, d0, shells)
    dev_hi = abs(g0 / q0 - 1.0)
    ok = dev_low < 1e-12 and dev_hi < 1e-6
    print(f"T5 sharpness         : {'PASS' if ok else 'FAIL'}  "
          f"(pi/4-comb: G/Q - 4/pi^2 = {dev_low:.2e}; "
          f"near 0: 1 - G/Q = {dev_hi:.2e})")
    return ok


def T6_ramp(rng, fname="T6_sandwich_ramp.png"):
    """Ramp t * dhat past the certified region; the pointwise Jordan
    condition max|l| <= pi/2 marks the true onset of violation."""
    N = D
    shells = _shells(N)
    A = profiles(N, rng)["gaussian"]
    dhat = rng.uniform(-1, 1, N)
    dhat /= np.abs(dhat).max()                   # ||dhat||_inf = 1
    ts = np.linspace(0.01, np.pi, 240)
    ratio, lmaxs = [], []
    for t in ts:
        g, q, lm = gap_and_Q_sin2(A, t * dhat, shells)
        ratio.append(g / q)
        lmaxs.append(lm)
    ratio, lmaxs = np.array(ratio), np.array(lmaxs)
    inside = ts <= np.pi / 4
    ok_inside = bool(np.all(ratio[inside] >= LOWER - 1e-12))
    jordan = lmaxs <= np.pi / 2 + 1e-12
    ok_jordan = bool(np.all(ratio[jordan] >= LOWER - 1e-12))
    violated_beyond = bool(np.any(ratio[~jordan] < LOWER))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(ts, ratio, "k-", lw=1.5, label=r"$G/Q$ along $t\,\hat\delta$")
    ax.axhline(LOWER, color="g", ls="--", label=r"$4/\pi^2$")
    ax.axhline(1.0, color="b", ls=":", label=r"$1$")
    ax.axvline(np.pi / 4, color="r", ls=":",
               label=r"certified: $t=\pi/4$")
    t_j = ts[jordan][-1] if jordan.any() else np.nan
    ax.axvline(t_j, color="orange", ls="-.",
               label=r"Jordan onset: $\max_k|\ell_k|=\pi/2$")
    ax.set_xlabel(r"amplitude $t$  ($\|\hat\delta\|_\infty=1$)")
    ax.set_ylabel(r"$G(t\hat\delta)\,/\,Q(t\hat\delta)$")
    ax.legend(fontsize=8)
    ax.set_title("Jordan sandwich: inside, at, and beyond the region")
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)

    ok = ok_inside and ok_jordan and violated_beyond
    print(f"T6 ramp              : {'PASS' if ok else 'FAIL'}  "
          f"(holds on t <= pi/4: {ok_inside}; holds while "
          f"max|l| <= pi/2: {ok_jordan}; violated beyond: "
          f"{violated_beyond})  -> {fname}")
    return ok


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:              # optional size override
        D = int(sys.argv[1])
    rng = np.random.default_rng(RNG_SEED)
    results = [T1_identity(rng), T2_gauge(rng), T3_hessian(rng),
               T4_sandwich(rng), T5_sharpness(rng), T6_ramp(rng)]
    print("-" * 60)
    print(f"{sum(results)}/{len(results)} tests passed.")
