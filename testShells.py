#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Four-point shell structure of the discrete SHG -- Table II
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape"
===============================================
Verifies numerically that the SHG yield admits the exact interference
representation on modular four-point shells.

    f_SHG(phi) = n * sum_{j+k = l+m (mod n)}  A_j A_k A_l A_m cos(Theta),
    Theta      = phi_j + phi_k - phi_l - phi_m,
    gap(phi)   = f* - f_SHG(phi) = 2n * sum w sin^2(Theta/2),   f* = n*sum w.

Tests
-----
T1  Representation identity: DFT evaluation == shell-sum evaluation (machine eps).
T2  Gauge structure: constant phase and integer-slope linear phase are exact
    symmetries; real-slope linear phase shows a periodic ripple (period 2*pi/n)
    carried by the modular wraparound quadruples.
T3  Hessian at the optimum: H = n * sum_q w_q g_q g_q^T (g_q = signed incidence
    vector), verified against second differences; eigen-decomposition gives the
    Debye-Waller spectrum (saved to dw_eigs_n{n}.npy for the ELA script).
T4  Random-phase sea level: closed pairing form vs Monte-Carlo
    (reproduces GECCO'07 Fig. 3 plateau).
T5  Gaussian smoothing: exact Debye-Waller closed form
        E[gap(sigma*N)] = n * sum_q w_q (1 - exp(-sigma^2 ||g_q||^2 / 2))
    vs Monte-Carlo (replicates GECCO'07 Fig. 6, with theory overlay).

Runtime: seconds at n = 80.
Usage:   python3 testShells.py [n]   (default n = 160; Table II reports
         the worst case over n in {32, 64, 80, 160})

@author: Ofer M. Shir (Tel-Hai University)
"""

import sys
import time
import numpy as np

D = 160 #number of pixels when set globally

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def spectrum(n, width_frac=0.15):
    """Gaussian spectral amplitude A(omega) sampled on n bins."""
    l = np.arange(n)
    s = width_frac * n
    return np.exp(-0.5 * ((l - n / 2) / s) ** 2)

def shg_dft(phi, A):
    """f_SHG via DFT: sum_t |E_t|^4 with E_t = sum_l A_l e^{i phi_l} e^{2 pi i t l / n}."""
    n = len(A)
    E = n * np.fft.ifft(A * np.exp(1j * phi))
    return float(np.sum(np.abs(E) ** 4))

def quadruples(n):
    """All (j,k,l,m) with j+k = l+m (mod n), enumerated once via free (j,k,l)."""
    j, k, l = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    j, k, l = j.ravel(), k.ravel(), l.ravel()
    m = (j + k - l) % n
    return j, k, l, m

def shell_weights(A, quads):
    j, k, l, m = quads
    return A[j] * A[k] * A[l] * A[m]

def shg_shell(phi, A, quads, w=None):
    """f_SHG via the explicit four-point shell sum."""
    j, k, l, m = quads
    if w is None:
        w = shell_weights(A, quads)
    theta = phi[j] + phi[k] - phi[l] - phi[m]
    return float(len(A) * np.sum(w * np.cos(theta)))

def gap_dft(phi, A, f_star):
    return f_star - shg_dft(phi, A)

def make_gap(n, A=None, gauge_fix=True):
    """Vectorized yield-gap callable for external scripts.
    gauge_fix=True pins phi_0 = 0, so the input dimension is n-1."""
    if A is None:
        A = spectrum(n)
    f_star = shg_dft(np.zeros(n), A)
    def gap(X):
        X = np.atleast_2d(X)
        out = np.empty(X.shape[0])
        for r, x in enumerate(X):
            phi = np.concatenate(([0.0], x)) if gauge_fix else x
            out[r] = f_star - shg_dft(phi, A)
        return out
    return gap

# ----------------------------------------------------------------------------
# Shell-derived structural objects
# ----------------------------------------------------------------------------
def incidence_norms_sq(quads):
    """||g_q||^2 per quadruple, handling index coincidences:
       ||g||^2 = 4 + 2([j=k]+[l=m]) - 2([j=l]+[j=m]+[k=l]+[k=m]).
       (Indicators cast to float: numpy `+` on bool arrays is logical OR.)"""
    j, k, l, m = quads
    f = np.float64
    return (4.0
            + 2.0 * ((j == k).astype(f) + (l == m))
            - 2.0 * ((j == l).astype(f) + (j == m) + (k == l) + (k == m)))

def hessian(n, A, quads, w=None):
    """H = n * sum_q w_q g_q g_q^T  (Hessian of the gap at phi = 0)."""
    j, k, l, m = quads
    if w is None:
        w = shell_weights(A, quads)
    idx = [j, k, l, m]
    sgn = [+1.0, +1.0, -1.0, -1.0]
    H = np.zeros((n, n))
    for a in range(4):
        for b in range(4):
            np.add.at(H, (idx[a], idx[b]), sgn[a] * sgn[b] * w)
    return n * H

def wraparound_mask(quads, n):
    """Quadruples with j+k-l-m = +-n (the modular/aliasing shells)."""
    j, k, l, m = quads
    return (j + k - l - m) != 0

# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
def run(n=D, seed=20260707, verbose=True):
    rng = np.random.default_rng(seed)
    A = spectrum(n)
    quads = quadruples(n)
    w = shell_weights(A, quads)
    f_star = shg_dft(np.zeros(n), A)
    report = {}

    # ---- T1: representation identity ---------------------------------------
    errs = []
    for _ in range(5):
        phi = rng.uniform(0, 2 * np.pi, n)
        errs.append(abs(shg_dft(phi, A) - shg_shell(phi, A, quads, w)) / f_star)
    report["T1 max rel err (DFT vs shell)"] = max(errs)
    assert max(errs) < 1e-10, "T1 FAILED: shell representation != DFT"

    # ---- T2: gauge structure ------------------------------------------------
    c = rng.uniform(0, 2 * np.pi)
    g_const = abs(gap_dft(np.full(n, c), A, f_star)) / f_star
    q = int(rng.integers(1, n))
    g_intlin = abs(gap_dft(2 * np.pi * q * np.arange(n) / n, A, f_star)) / f_star
    report["T2 gap at constant phase / f*"] = g_const
    report["T2 gap at integer-slope linear / f*"] = g_intlin
    assert g_const < 1e-10 and g_intlin < 1e-10, "T2 FAILED: exact gauges broken"

    # real-slope scan: ripple with period 2*pi/n, weight = wraparound shells
    bs = np.linspace(0.0, 2 * (2 * np.pi / n), 201)
    ripple = np.array([gap_dft(b * np.arange(n), A, f_star) for b in bs]) / f_star
    # closed form for the ripple: only wraparound quads contribute, Theta = -+ b*n
    wa = wraparound_mask(quads, n)
    ripple_theory = 2 * n * np.sum(w[wa]) * np.sin(bs * n / 2) ** 2 / f_star
    report["T2 ripple amplitude (max, numeric)"] = float(ripple.max())
    report["T2 ripple amplitude (max, theory)"] = float(ripple_theory.max())
    report["T2 ripple period check (gap at b=2pi/n)"] = float(
        abs(gap_dft((2 * np.pi / n) * np.arange(n), A, f_star)) / f_star)

    # ---- T3: Hessian & DW spectrum -------------------------------------------
    t0 = time.time()
    H = hessian(n, A, quads, w)
    # verify quadratic form against second differences of the DFT gap
    eps, errs = 1e-4, []
    for _ in range(5):
        v = rng.standard_normal(n)
        num = (gap_dft(eps * v, A, f_star) + gap_dft(-eps * v, A, f_star)) / eps ** 2
        errs.append(abs(num - v @ H @ v) / (abs(v @ H @ v) + 1e-30))
    report["T3 Hessian rel err (vs 2nd differences)"] = max(errs)
    assert max(errs) < 1e-4, "T3 FAILED: shell Hessian != numeric Hessian"

    eigs = np.linalg.eigvalsh(H)                     # ascending
    report["T3 smallest eigenvalue (exact zero mode)"] = float(eigs[0])
    report["T3 2nd smallest (lifted linear mode)"] = float(eigs[1])
    report["T3 largest eigenvalue"] = float(eigs[-1])
    nz = eigs[eigs > 1e-8 * eigs[-1]]
    report["T3 effective kappa_DW (nonzero modes)"] = float(nz[-1] / nz[0])
    report["T3 zero modes (tol 1e-8*max)"] = int(np.sum(eigs <= 1e-8 * eigs[-1]))
    # NOTE: this is the CIRCULAR (mod-n) model, in which the delay mode is
    # lifted (see "T3 2nd smallest") and only the constant phase is an exact
    # zero mode.  The linear model used by the other drivers has the full
    # two-dimensional gauge, hence rank = n - 2.
    np.save(f"dw_eigs_n{n}.npy", eigs[::-1] / 2.0)   # ELA convention: lambda = eig/2
    report["T3 saved"] = f"dw_eigs_n{n}.npy  (descending, lambda = eig/2)"
    report["T3 time (s)"] = round(time.time() - t0, 2)

    # ---- T4: random-phase sea level ------------------------------------------
    A2, A4 = np.sum(A ** 2), np.sum(A ** 4)
    Ef_theory = n * (2 * A2 ** 2 - A4)               # pairing closed form
    mc = np.array([shg_dft(rng.uniform(0, 2 * np.pi, n), A) for _ in range(2000)])
    report["T4 E[f]/f* (theory)"] = float(Ef_theory / f_star)
    report["T4 E[f]/f* (Monte-Carlo)"] = float(mc.mean() / f_star)
    report["T4 MC std of f/f*"] = float(mc.std() / f_star)

    # ---- T5: Gaussian smoothing (Fig. 6 replication + DW closed form) --------
    gsq = incidence_norms_sq(quads)
    sigmas = np.concatenate([np.linspace(0, 0.2, 21), np.linspace(0.25, 2.0, 15)])
    theory = np.array([n * np.sum(w * (1 - np.exp(-s ** 2 * gsq / 2)))
                       for s in sigmas]) / f_star
    mc_curve = np.empty_like(sigmas)
    for i, s in enumerate(sigmas):
        vals = [gap_dft(s * rng.standard_normal(n), A, f_star) for _ in range(100)]
        mc_curve[i] = np.mean(vals) / f_star
    report["T5 max |MC - theory| over sigma grid"] = float(
        np.max(np.abs(mc_curve - theory)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(sigmas, mc_curve, "k.", label="Monte-Carlo (100/pt)")
        ax[0].plot(sigmas, theory, "r-", lw=1.5, label="DW closed form")
        ax[0].set_xlabel(r"$\sigma$"); ax[0].set_ylabel(r"$\Delta(\sigma)/f^*$")
        ax[0].legend(); ax[0].set_title(f"Smoothed gap, n={n} (cf. GECCO'07 Fig. 6)")
        ax[1].plot(bs, ripple, "k-", label="numeric")
        ax[1].plot(bs, ripple_theory, "r--", label="wraparound closed form")
        ax[1].set_xlabel("linear-phase slope b"); ax[1].set_ylabel(r"gap$/f^*$")
        ax[1].legend(); ax[1].set_title("Lifted time-shift gauge (period $2\\pi/n$)")
        fig.tight_layout(); fig.savefig(f"shell_tests_n{n}.png", dpi=200)
        report["figure"] = f"shell_tests_n{n}.png"
    except Exception as e:
        report["figure"] = f"skipped ({type(e).__name__})"

    if verbose:
        width = max(len(k) for k in report)
        print(f"\n=== SHG four-point shell tests, n = {n} ===")
        for k, v in report.items():
            print(f"  {k:<{width}} : {v}")
        print("  ALL ASSERTIONS PASSED")
    return report

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else D
    run(n)
