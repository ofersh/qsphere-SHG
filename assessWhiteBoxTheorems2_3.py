#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Numerical validation of Theorems 2+3 (white box)
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape"
    -- Table IV (W1, W2, W4; W3 single-trajectory version, see below)
=====================================================================
Landscape: dispersion-free SHG yield gap on a D-pixel top-hat spectrum,
assembled in the weighted sin^2 class form
    G(d) = sum_k w_k sin^2(<a_k, d>),
which is a sum of nonnegative terms (no cancellation floor, unlike the
convolution form): the gradient-descent experiments run down to ~1e-24.

Theory under test
-----------------
Theorem 2 (structure):
    (a) convex on T_{1/2} = {||P d||_inf <= pi/8}; the convexity radius
        is EXACT: along the comb u = ((-1)^i),
        d^2/dc^2 G(cu) = C cos(4c),  C = u^T H u > 0;
    (b) PL on T_theta, theta < 1 (secant form, Lemma C.4 / Cor. D.1):
            ||grad G||^2 >= (1 + cos(theta*pi)) lambda_r G,
        i.e.  ||grad G||^2 >= lambda_r G  on T_{1/2}  (tested in W2);
        strong convexity mod gauge on T_theta, theta < 1/2, with
        modulus cos(theta*pi) lambda_r;
    (c) sharpness at the quarter-wave boundary: the comb at c = pi/4
        is a critical point of the SHG instance with positive gap
        (all active arguments sit at +-pi/2 simultaneously;
        Proposition G.1), so PL cannot extend to T_1 (W4).
Theorem 3 (gradient descent), theta = 1/2:
    eta = 1/lambda_1, ||P d0||_2 <= pi/8  ==>  the ball ||P d||_2 <= pi/8
    is invariant, and per step
        G(d^{t+1})       <= (1 - 1/(2 kappa_r))      G(d^t),
        ||P d^{t+1}||_2  <= (1 - 2/(pi kappa_r)) ||P d^t||_2;
    iterates converge to a single point of the gauge orbit, gauge
    coordinates frozen.

Experiments
-----------
W1  Convexity region: min eig of the Hessian sampled on the boundary of
    T_theta over a theta-grid, plus the comb curvature identity
    C cos(4c) overlaid on finite differences.
    PASS: PSD for theta <= 1/2 (tolerance), comb zero-crossing at pi/8.
W2  PL + strong convexity: sampled ratios ||grad G||^2/G on T_{1/2} vs
    the bound lambda_r; min eig of (Hess - cos(pi/4) H) on the
    active space over T_{1/4}.  PASS: zero violations.
W3  GD linear convergence (Theorem 3, verbatim hypotheses, start on the
    sphere ||P d0||_2 = pi/8): per-step gap ratio <= 1 - 1/(2 kappa_r)
    and distance ratio <= 1 - 2/(pi kappa_r) at EVERY step; invariant
    ||P d^t||_2 <= pi/8; gauge coordinates frozen to machine
    precision; ln G vs t with the guaranteed envelope.  PASS: all four
    (the envelope is plotted, not a pass criterion).  One trajectory
    per size; the 33-start sweep reported in Table IV is
    checks/t_w3.py (independent implementation).
W4  Instance-level sharpness: PL ratio along the comb,
    ||grad G(cu)||^2 / G(cu) = 2 cos^2(2c) * ||H u||^2/(u^T H u),
    decaying to 0 at c = pi/4, where grad G = 0 with G > 0.
    PASS: analytic overlay matches; critical point verified.

Usage:   python3 assessWhiteBoxTheorems2_3.py W1 W2 W3 W4   (default: all)
         optional sizes for W1/W2/W4 (default N_DEFAULT), e.g.
         python3 assessWhiteBoxTheorems2_3.py W1 W2 W4 32 64 80 160
         (Table IV; N = 160 takes hours for W1/W2)
Outputs: one PNG + one CSV per experiment and size (suffix _D{N}).

Conventions: weights follow the manuscript exactly -- Kw[k] = w_k =
2 A_i A_{s-i} A_p A_{s-p} and H = sum_k 2 w_k a_k a_k^T (eq. QH).
Region sampling projects the gauge out first, then scales to
||d||_inf = theta pi/4 (a membership certificate for T(theta)).

@author: Ofer M. Shir (Tel-Hai University)
"""

import sys
import time
import numpy as np

RNG_SEED = 20260710


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

N_DEFAULT = 80                   # default number of pixels; Table IV
                                 # reports W1/W2/W4 at N in {32,64,80,160}
                                 # (pass sizes on the command line; 160 is
                                 # reachable but slow)

# ---------------------------------------------------------------------
# Landscape in class form (top-hat amplitudes)
# ---------------------------------------------------------------------
class SHGClassForm:
    def __init__(self, D):
        self.D = D
        A = np.ones(D)
        rows_a, rows_w = [], []
        for s in range(2 * D - 1):
            I = np.arange(max(0, s - D + 1), min(s, D - 1) + 1)
            al = A[I] * A[s - I]
            for ii, i in enumerate(I):
                for pp, p in enumerate(I):
                    if i == p:
                        continue
                    a = np.zeros(D)
                    a[i] += .5
                    a[s - i] += .5
                    a[p] -= .5
                    a[s - p] -= .5
                    rows_a.append(a)
                    rows_w.append(2 * al[ii] * al[pp])
        self.Ka = np.array(rows_a)
        self.Kw = np.array(rows_w)
        self.H = (self.Ka.T * (2 * self.Kw)) @ self.Ka
        ev, U = np.linalg.eigh(self.H)
        act = ev > 1e-9 * ev.max()
        self.lam1, self.lamr = ev[act].max(), ev[act].min()
        self.kappa = self.lam1 / self.lamr
        self.r = int(act.sum())
        self.P = U[:, act] @ U[:, act].T          # projector onto N^perp
        g1 = np.ones(D) / np.sqrt(D)
        g2 = np.arange(D, dtype=float)
        g2 -= (g2 @ g1) * g1
        g2 /= np.linalg.norm(g2)
        self.gauge = np.column_stack([g1, g2])

    def G(self, d):
        return float(np.sum(self.Kw * np.sin(self.Ka @ d) ** 2))

    def grad(self, d): # analytic gradient of the class form
        return self.Ka.T @ (self.Kw * np.sin(2 * (self.Ka @ d)))

    def hess(self, d): # analytic Hessian of the class form
        return (self.Ka.T * (2 * self.Kw * np.cos(2 * (self.Ka @ d)))) \
            @ self.Ka

    def sample_region(self, rng, theta, boundary=True):
        """Random point of T_theta (boundary of the inf-ball if asked),
        gauge component removed."""
        d = rng.uniform(-1, 1, self.D)
        d -= self.gauge @ (self.gauge.T @ d)
        scale = theta * np.pi / 4
        d *= (scale / np.abs(d).max()) if boundary else \
             (scale * rng.uniform(0, 1) / np.abs(d).max())
        return d


# ---------------------------------------------------------------------
# W1: convexity region + comb curvature identity
# ---------------------------------------------------------------------
def W1(D=N_DEFAULT, samples=300, seed=1):
    qs = SHGClassForm(D)
    rng = np.random.default_rng(RNG_SEED + seed)
    thetas = np.linspace(0.1, 1.0, 10)
    mins = []
    for th in thetas:
        m = min(np.linalg.eigvalsh(qs.hess(
            qs.sample_region(rng, th))).min() for _ in range(samples))
        u = (-1.0) ** np.arange(D)
        mc = np.linalg.eigvalsh(qs.hess((th * np.pi / 4) * u)).min()
        mins.append(min(m, mc))
    mins = np.array(mins)
    ok_psd = bool(np.all(mins[thetas <= 0.5 + 1e-12] > -1e-8 * qs.lam1))
    # comb identity
    u = (-1.0) ** np.arange(D)
    C = float(u @ qs.H @ u)
    cs = np.linspace(0.02, 0.75, 120)
    h = 1e-4
    g2_fd = np.array([(qs.G((c + h) * u) - 2 * qs.G(c * u)
                       + qs.G((c - h) * u)) / h ** 2 for c in cs])
    dev = float(np.abs(g2_fd - C * np.cos(4 * cs)).max()
                / np.abs(C))
    ok_comb = dev < 1e-5

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2))
    ax[0].plot(thetas, mins / qs.lam1, "ko-", ms=4)
    ax[0].axvline(0.5, color="r", ls="--", label=r"$\theta=1/2$")
    ax[0].axhline(0, color="gray", lw=0.6)
    ax[0].set_xlabel(r"$\theta$")
    ax[0].set_ylabel(r"$\min\;\lambda(\nabla^2 G)\,/\,\lambda_1$"
                     " on $\\partial\\mathcal{T}_\\theta$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("convexity region")
    ax[1].plot(cs, g2_fd, "k-", lw=1.2, label="finite differences")
    ax[1].plot(cs, C * np.cos(4 * cs), "r--", lw=1,
               label=r"$C\cos(4c)$")
    ax[1].axvline(np.pi / 8, color="g", ls=":", label=r"$c=\pi/8$")
    ax[1].set_xlabel(r"comb amplitude $c$")
    ax[1].set_ylabel(r"$\frac{d^2}{dc^2}G(c\,u)$")
    ax[1].legend(fontsize=8)
    ax[1].set_title("comb curvature identity")
    fig.tight_layout()
    fig.savefig(f"W1_convexity_region_D{D}.png", dpi=200)
    plt.close(fig)
    np.savetxt(f"W1_convexity_region_D{D}.csv",
               np.column_stack([thetas, mins]),
               header="theta,min_eig", delimiter=",", comments="")
    print(f"  W1 D={D}: PSD on theta<=1/2: "
          f"{'PASS' if ok_psd else 'FAIL'}; comb identity max rel dev "
          f"{dev:.2e}: {'PASS' if ok_comb else 'FAIL'}")
    return ok_psd and ok_comb


# ---------------------------------------------------------------------
# W2: PL inequality + strong convexity
# ---------------------------------------------------------------------
def W2(D=N_DEFAULT, samples=4000, seed=2):
    qs = SHGClassForm(D)
    rng = np.random.default_rng(RNG_SEED + seed)
    bound = qs.lamr                  # (1 + cos(pi/2)) lambda_r, Cor. D.1
    ratios = []
    viol = 0
    for _ in range(samples):
        d = qs.sample_region(rng, 0.5, boundary=False)
        g = qs.G(d)
        if g < 1e-14 * qs.lam1:      # relative to the instance scale
            continue
        rt = float(qs.grad(d) @ qs.grad(d)) / g
        ratios.append(rt)
        if rt < bound - 1e-9:
            viol += 1
    ratios = np.array(ratios)
    # strong convexity at theta = 1/4
    sc_bound = np.cos(np.pi / 4) * qs.lamr
    sc_min = np.inf
    evH, UH = np.linalg.eigh(qs.H)
    V = UH[:, evH > 1e-9 * evH.max()]          # active-space basis (D x r)
    for _ in range(samples // 8):
        d = qs.sample_region(rng, 0.25, boundary=False)
        M = V.T @ (qs.hess(d) - np.cos(np.pi / 4) * qs.H) @ V
        sc_min = min(sc_min, float(np.linalg.eigvalsh(M).min()))
    ok = viol == 0 and sc_min > -1e-8 * qs.lam1
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist(np.log10(ratios), bins=60, color="0.7")
    ax.axvline(np.log10(bound), color="r", ls="--",
               label=rf"bound $\lambda_r$ = {bound:.3f}")
    ax.set_xlabel(r"$\log_{10}(\|\nabla G\|^2/G)$ on "
                  r"$\mathcal{T}_{1/2}$")
    ax.set_ylabel("count")
    ax.legend(fontsize=8)
    ax.set_title(f"PL inequality, D={D}: min ratio "
                 f"{ratios.min():.3f} vs bound {bound:.3f}")
    fig.tight_layout()
    fig.savefig(f"W2_PL_D{D}.png", dpi=200)
    plt.close(fig)
    np.savetxt(f"W2_PL_D{D}.csv", ratios, header="pl_ratio",
               delimiter=",", comments="")
    print(f"  W2 D={D}: PL violations {viol}/{len(ratios)} "
          f"(min ratio {ratios.min():.3f} vs bound {bound:.3f}); "
          f"SC margin at theta=1/4: {sc_min:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")
    print(f"     min ratio / lambda_r = {ratios.min() / qs.lamr:.4f}; "
          f"SC margin / lambda_r = {sc_min / qs.lamr:.3f}")
    return ok


# ---------------------------------------------------------------------
# W3: gradient descent -- Theorem 3
# ---------------------------------------------------------------------
def W3(Ds=(12, 16, 24, 64, 80), gap_floor=1e-24, seed=3):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    all_ok = True
    rows = []
    for D in Ds:
        qs = SHGClassForm(D)
        rng = np.random.default_rng(RNG_SEED + seed + D)
        rate = 1 - 1 / (2 * qs.kappa)               # gap, Theorem 3
        rate_d = 1 - 2 / (np.pi * qs.kappa)         # distance, Theorem 3
        radius = np.pi / 8                          # start ball / invariant
        # initialization: on the Theorem-3 sphere ||P d0||_2 = pi/8, plus
        # a gauge offset to exhibit the frozen gauge coordinates
        d = rng.standard_normal(D)
        d = qs.P @ d
        d *= radius / np.linalg.norm(d)
        gauge0 = qs.gauge @ np.array([0.3, -0.2])
        d = d + gauge0
        g0 = qs.G(d)
        t_max = int(np.log(g0 / (gap_floor * g0 + 1e-300))
                    / -np.log(rate)) + 200
        Gs, worst, inv_ok = [g0], 0.0, True
        worst_d, rho_prev = 0.0, np.linalg.norm(qs.P @ d)
        #The primary loop
        for t in range(t_max):
            d = d - qs.grad(d) / qs.lam1
            g = qs.G(d)
            Gs.append(g)
            worst = max(worst, g / Gs[-2]) if Gs[-2] > 0 else worst
            rho = np.linalg.norm(qs.P @ d)
            if rho > radius + 1e-12:
                inv_ok = False
            if rho_prev > 1e-8 * radius:            # skip roundoff-dominated steps
                worst_d = max(worst_d, rho / rho_prev)
            rho_prev = rho
            if g < gap_floor * g0:
                break
        Gs = np.array(Gs)
        gauge_drift = float(np.abs(
            qs.gauge.T @ d - qs.gauge.T @ gauge0).max())
        ok = (worst <= rate + 1e-12) and (worst_d <= rate_d + 1e-12) \
            and inv_ok and gauge_drift < 1e-10
        all_ok &= ok
        rows.append((D, qs.r, qs.kappa, worst, rate, worst_d, rate_d,
                     gauge_drift))
        (ln,) = ax.plot(np.arange(len(Gs)), np.log(Gs), lw=1.2,
                        label=f"D={D} ($\\kappa_r$={qs.kappa:.1f})")
        tt = np.arange(len(Gs))
        ax.plot(tt, np.log(Gs[0]) + tt * np.log(rate), "--",
                color=ln.get_color(), lw=0.9)
        print(f"  W3 D={D:3d} (r={qs.r}, kappa_r={qs.kappa:.2f}): "
              f"worst step ratio {worst:.6f} <= bound {rate:.6f}; "
              f"worst distance ratio {worst_d:.6f} <= {rate_d:.6f}; "
              f"invariant {'ok' if inv_ok else 'VIOLATED'}; gauge "
              f"drift {gauge_drift:.1e}  {'PASS' if ok else 'FAIL'}")
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel(r"$\ln G(\delta^t)$")
    ax.set_title(r"GD, $\eta=1/\lambda_1$: guaranteed envelope "
                 r"$(1-1/(2\kappa_r))^t$ (dashed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("W3_gd_convergence.png", dpi=200)
    plt.close(fig)
    np.savetxt("W3_gd_convergence.csv", np.array(rows),
               header="D,r,kappa_r,worst_step_ratio,bound,"
                      "worst_distance_ratio,distance_bound,gauge_drift",
               delimiter=",", comments="")
    print(f"  W3 overall: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


# ---------------------------------------------------------------------
# W4: instance-level sharpness along the comb
# ---------------------------------------------------------------------
def W4(D=N_DEFAULT, seed=4):
    qs = SHGClassForm(D)
    u = (-1.0) ** np.arange(D)
    Hu = qs.H @ u
    const = float(Hu @ Hu) / float(u @ qs.H @ u)
    cs = np.linspace(0.02, np.pi / 4, 150)
    meas = []
    for c in cs:
        d = c * u
        g = qs.G(d)
        meas.append(float(qs.grad(d) @ qs.grad(d)) / g)
    meas = np.array(meas)
    # grad G(cu) = sin(4c) Hu/4;  G(cu) = sin^2(2c) u^T H u / 8
    pred = 2 * np.cos(2 * cs) ** 2 * const
    dev = float(np.abs(meas - pred).max() / pred.max())
    dstar = (np.pi / 4) * u
    gnorm, gval = np.linalg.norm(qs.grad(dstar)), qs.G(dstar)
    ok = dev < 1e-8 and gnorm < 1e-9 and gval > 0
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(cs, meas, "k-", lw=1.4, label="measured")
    ax.plot(cs, pred, "r--", lw=1,
            label=r"$2\cos^2(2c)\,\|Hu\|^2/(u^{\top}Hu)$")
    ax.axhline(qs.lamr, color="g", ls=":",
               label=r"PL bound on $\mathcal{T}_{1/2}$")
    ax.axvline(np.pi / 8, color="g", lw=0.6)
    ax.axvline(np.pi / 4, color="b", lw=0.6)
    ax.set_xlabel(r"comb amplitude $c$")
    ax.set_ylabel(r"$\|\nabla G\|^2 / G$")
    ax.set_title(f"PL ratio along the comb, D={D}: critical point at "
                 r"$c=\pi/4$ with $G>0$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"W4_comb_sharpness_D{D}.png", dpi=200)
    plt.close(fig)
    np.savetxt(f"W4_comb_sharpness_D{D}.csv",
               np.column_stack([cs, meas, pred]),
               header="c,pl_ratio_measured,pl_ratio_analytic",
               delimiter=",", comments="")
    print(f"  W4 D={D}: analytic overlay max rel dev {dev:.2e}; at "
          f"c=pi/4: ||grad|| = {gnorm:.2e}, G = {gval:.3f} > 0  "
          f"{'PASS' if ok else 'FAIL'}")
    print(f"     relative ||grad|| / sqrt(lambda_r G) = "
          f"{gnorm / np.sqrt(qs.lamr * gval):.1e}")
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    sizes = [int(a) for a in args if a.isdigit()] or [N_DEFAULT]
    todo = [a.upper() for a in args if not a.isdigit()] \
        or ["W1", "W2", "W3", "W4"]
    table = {"W1": W1, "W2": W2, "W3": W3, "W4": W4}
    for name in todo:
        if name not in table:
            print(f"unknown experiment '{name}' "
                  f"(choose from {list(table)})")
            continue
        for D in (sizes if name != "W3" else [None]):  # W3 sweeps its own sizes
            print(f"[{name}]" + (f" D={D}" if D else ""))
            t0 = time.time()
            table[name]() if D is None else table[name](D=D)
            print(f"  done in {time.time() - t0:.1f}s")
