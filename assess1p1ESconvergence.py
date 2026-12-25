#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Numerical corroboration of Theorem 4 and Proposition 1 (black-box):
    the (1+1)-ES with the per-step 1/5th success rule on the SHG control
    landscape -- Tables V and VI of
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape" 
===========================================================================
Landscape: dispersion-free SHG yield gap G on an N-pixel top-hat spectrum,
evaluated by linear self-convolution (the canonical instance), O(N^2) per
call; gauge = affine phases, rank r = N - 2.

Algorithm (es1p1.es_run_step): elitist (1+1)-ES, isotropic Gaussian
mutation in R^N, per-step success rule sigma <- sigma * a_up on success,
sigma <- sigma * a_down on failure, a_up = e^0.1, a_down = e^-0.025
(p_tgt = 1/5) -- exactly the algorithm of Theorem 4.

Three objectives are run with IDENTICAL seeds and algorithm:
    G  the exact SHG yield gap,
    Q  its quadratic tangent Q(d) = d^T H d / 2 (H = Hessian at the TL),
    S  the isotropic Sphere reference (tr H / 2r) ||P d||^2.
Proposition 1 predicts G ~ Q in the terminal regime (the ES "sees" the
quadratic tangent); Q vs S isolates the effect of Hessian anisotropy.

Rates are fitted on ln f over the CERTIFIED window
    b_cert >= f >= 1e-9 * Y0,     b_cert = (lambda_r / 128) p_tgt^(2/r),
i.e., entirely inside the sublevel set on which Theorem 4 applies (the
barrier c_star is larger than b_cert for these instances; see E0).

Sphere reference constants (classical, r -> infinity): at success
probability 1/5 the normalized progress rate is psi*_{1/5} = 0.1879133,
so the Sphere's log-rate of f ~ rho^2 is 2 psi*_{1/5} / r.  This is a
REFERENCE, not a bound: Theorem 4's rate constant is not explicit.

Experiments
-----------
E0  Instance constants: lambda_1, lambda_r, kappa_r, certified level
    b_cert, and upper brackets on the barrier c_star (comb C/8 and the
    single-pixel half-wrap min_j G(pi e_j)).
E1  Terminal log-rates of G, Q, S at N in {32, 64, 80, 160}, 10 seeds;
    reports mean [min, max], ratio G/Q, v r / (2 psi*_{1/5}), and the
    smallest coefficient of determination R^2 of the linear fits.
E2  Rank sweep N in {10, ..., 80}: normalized velocity for G, Q, S.
E3  Step-size balance: stationary success rate vs the balance identity
    p = p_tgt - (v/2) / ln(a_up/a_down), and the normalized step
    sigma r / rho, where v is the measured log-rate of G.
E4  Gauge coordinates: martingale with increments ~ sigma_t, independent
    of selection (Lemma F.1); total displacement stays finite.
E5  Proposition 1 directly: along ES trajectories on G, the probability
    that G and Q disagree on accepting the SAME candidate, binned by the
    gap level G/Y0; it must vanish as G -> 0 (predicted ~ rho^2 ~ G).

Usage:   python3 assess1p1ESconvergence.py [E0 E1 E2 E3 E4 E5]
Outputs: one CSV (+ PNG where applicable) per experiment.

@author: Ofer M. Shir (Tel-Hai University)
"""

import sys
import time
import numpy as np

from es1p1 import es_run_step, p_target, A_UP, A_DOWN

PSI_15 = 0.1879133              # sphere progress rate at success prob. 1/5
SEEDS = 10


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------
# Landscape: SHG yield gap on D pixels (top hat by default)
# ---------------------------------------------------------------------
class SHGGap:
    def __init__(self, D, A=None):
        self.D = D
        self.A = np.ones(D) if A is None else np.asarray(A, float)
        self.Y0 = self._Y(np.zeros(D))
        self.r = D - 2                            # rank of H (contiguous)
        g1 = np.ones(D) / np.sqrt(D)              # orthonormal gauge basis
        g2 = np.arange(D, dtype=float)
        g2 -= (g2 @ g1) * g1
        g2 /= np.linalg.norm(g2)
        self.gauge = np.column_stack([g1, g2])
        self.H = self._hessian()
        w = np.sort(np.linalg.eigvalsh(self.H))[::-1]
        self.lam1, self.lamr = w[0], w[self.r - 1]
        self.kappa = self.lam1 / self.lamr
        self.h_sphere = np.trace(self.H) / self.r

    def _Y(self, d):                              # canonical: linear conv.
        E = self.A * np.exp(1j * d)
        E2 = np.convolve(E, E)
        return float(np.sum(np.abs(E2) ** 2))

    def _hessian(self):
        """H = grad^2 G(0) = -8 C + 4 Re Z + 4 diag(rowsum Re Z), with
        C_mn = A_m A_n R(m-n) (autocorrelation R) and Z_mn = A_m A_n F_{m+n},
        F = A * A (Proposition H.2 at delta = 0)."""
        A, D = self.A, self.D
        F = np.convolve(A, A)
        R = np.correlate(A, A, mode="full")       # R[k + D - 1] = R(k)
        m = np.arange(D)
        C = np.outer(A, A) * R[(m[:, None] - m[None, :]) + D - 1]
        Z = np.outer(A, A) * F[m[:, None] + m[None, :]]
        return -8 * C + 4 * Z + 4 * np.diag(Z.sum(axis=1))

    def gap(self, d):
        return self.Y0 - self._Y(d)

    def quad(self, d):
        return 0.5 * float(d @ self.H @ d)

    def sphere(self, d):
        return 0.5 * self.h_sphere * self.rho(d) ** 2

    def rho(self, d):
        """Distance to the optimum mod gauge, ||P d||_2."""
        return float(np.linalg.norm(d - self.gauge @ (self.gauge.T @ d)))

    def affine_coeffs(self, d):
        c = self.gauge.T @ d
        return float(c[0]), float(c[1])

    def b_cert(self, ptgt):
        return self.lamr / 128.0 * ptgt ** (2.0 / self.r)


def window_fit(t, lnf, hi, lo):
    """Least-squares line of ln f over the window lo <= ln f <= hi;
    returns (slope, R^2), R^2 the coefficient of determination."""
    mask = (lnf <= hi) & (lnf >= lo)
    if mask.sum() < 20:
        return np.nan, np.nan
    x, y = t[mask], lnf[mask]
    s, c = np.polyfit(x, y, 1)
    ss_res = float(np.sum((y - (s * x + c)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return s, 1.0 - ss_res / ss_tot


def window_slope(t, lnf, hi, lo):
    """Slope of ln f over the window lo <= ln f <= hi (least squares)."""
    return window_fit(t, lnf, hi, lo)[0]


def run_rate(qs, which, seed, iters_per_r=150):
    f = {"G": qs.gap, "Q": qs.quad, "S": qs.sphere}[which]
    iters = iters_per_r * qs.r
    tr = es_run_step(qs, iters, f=f, seed=seed,
                     record_every=max(1, iters // 20000))
    lnf = np.log(np.maximum(tr["G"], 1e-300))
    hi = np.log(qs.b_cert(tr["p_tgt"]))
    lo = np.log(1e-9 * qs.Y0)
    s, tr["r2"] = window_fit(tr["t"], lnf, hi, lo)
    return -s, tr


# ---------------------------------------------------------------------
# E0: instance constants
# ---------------------------------------------------------------------
def E0(Ds=(10, 32, 64, 80, 160)):
    ptgt = p_target()
    rows = []
    for D in Ds:
        qs = SHGGap(D)
        u = (-1.0) ** np.arange(D)
        comb = qs.gap(np.pi / 4 * u)
        half = min(qs.gap(np.pi * np.eye(D)[j]) for j in range(D))
        b = qs.b_cert(ptgt)
        rows.append((D, qs.r, qs.lam1, qs.lamr, qs.kappa, b, b / qs.Y0,
                     half, half / qs.Y0, comb, comb / qs.Y0))
        print(f"  E0 N={D:3d} r={qs.r:3d} lam1={qs.lam1:.4g} "
              f"lamr={qs.lamr:.4g} kappa_r={qs.kappa:.3f}  b_cert={b:.4g} "
              f"({b / qs.Y0:.2e} Y0)  c*<= {half:.4g} ({half / qs.Y0:.2e} Y0,"
              f" half-wrap)  comb C/8={comb:.4g}")
    np.savetxt("ES0_constants.csv", np.array(rows), delimiter=",",
               comments="", header="N,r,lam1,lamr,kappa_r,b_cert,b_rel,"
               "halfwrap,halfwrap_rel,comb,comb_rel")
    return rows


# ---------------------------------------------------------------------
# E1: terminal log-rates, G vs Q vs S
# ---------------------------------------------------------------------
def E1(Ds=(32, 64, 80, 160), seeds=SEEDS, seed0=1):
    rows = []
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for D in Ds:
        qs = SHGGap(D)
        res, r2 = {}, {}
        for which in ("G", "Q", "S"):
            vs, r2s = [], []
            for k in range(seeds):
                v, tr = run_rate(qs, which, seed0 + 100 * D + k)
                vs.append(v)
                r2s.append(tr["r2"])
                if which == "G" and k == 0:
                    ax.semilogy(tr["t"], np.maximum(tr["G"], 1e-300) / qs.Y0,
                                lw=1.0, label=f"N={D}")
            res[which] = np.array(vs)
            r2[which] = np.array(r2s)
        ref = 2 * PSI_15 / qs.r
        g, q, s = res["G"], res["Q"], res["S"]
        rows.append((D, qs.r, qs.kappa, g.mean(), g.min(), g.max(),
                     q.mean(), q.min(), q.max(), s.mean(), s.min(), s.max(),
                     ref, g.mean() / q.mean(), g.mean() / ref,
                     r2["G"].min(), r2["Q"].min(), r2["S"].min()))
        print(f"  E1 N={D:3d} r={qs.r:3d}: rate G = {g.mean():.3e} "
              f"[{g.min():.3e},{g.max():.3e}]  Q = {q.mean():.3e} "
              f"[{q.min():.3e},{q.max():.3e}]  S = {s.mean():.3e}  "
              f"G/Q = {g.mean() / q.mean():.3f}  "
              f"v r/2psi = {g.mean() / ref:.3f}  "
              f"min R^2 (G/Q/S) = {r2['G'].min():.4f}/{r2['Q'].min():.4f}/"
              f"{r2['S'].min():.4f}")
        ax.axhline(qs.b_cert(p_target()) / qs.Y0, color="0.6", lw=0.6,
                   ls=":")
    ax.axhline(1e-9, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("iterations $t$")
    ax.set_ylabel(r"$G_t / Y(0)$")
    ax.set_title("(1+1)-ES, per-step 1/5th rule; dotted: certified fit "
                 "window")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("ES1_convergence.png", dpi=200)
    plt.close(fig)
    np.savetxt("ES1_rates.csv", np.array(rows), delimiter=",", comments="",
               header="N,r,kappa_r,G_mean,G_min,G_max,Q_mean,Q_min,Q_max,"
               "S_mean,S_min,S_max,sphere_ref,G_over_Q,G_over_ref,"
               "R2min_G,R2min_Q,R2min_S")
    arr = np.array(rows)
    print(f"  E1 min R^2 over all {len(Ds) * seeds} fits on G: "
          f"{arr[:, 15].min():.4f}  (Q: {arr[:, 16].min():.4f}, "
          f"S: {arr[:, 17].min():.4f})")
    return rows


# ---------------------------------------------------------------------
# E2: rank sweep of the normalized velocity
# ---------------------------------------------------------------------
def E2(Ds=(10, 14, 20, 28, 40, 56, 80), seeds=5, seed0=2):
    rows = []
    for D in Ds:
        qs = SHGGap(D)
        ref = 2 * PSI_15 / qs.r
        out = []
        for which in ("G", "Q", "S"):
            vs = [run_rate(qs, which, seed0 + 100 * D + k)[0]
                  for k in range(seeds)]
            out.append(np.nanmean(vs) / ref)
        rows.append((D, qs.r, qs.kappa, *out))
        print(f"  E2 N={D:3d} r={qs.r:3d} kappa_r={qs.kappa:.3f}: "
              f"v r/2psi  G {out[0]:.3f}  Q {out[1]:.3f}  S {out[2]:.3f}")
    plt = _plt()
    arr = np.array(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for j, lab, mk in ((3, "SHG gap $G$", "ko-"),
                       (4, "quadratic tangent $Q$", "bs--"),
                       (5, "isotropic Sphere", "g^:")):
        ax.plot(arr[:, 1], arr[:, j], mk, ms=4, label=lab)
    ax.axhline(1.0, color="0.5", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("rank $r$")
    ax.set_ylabel(r"$v\,r/(2\psi^{*}_{1/5})$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("ES2_rank_sweep.png", dpi=200)
    plt.close(fig)
    np.savetxt("ES2_rank_sweep.csv", arr, delimiter=",", comments="",
               header="N,r,kappa_r,vnorm_G,vnorm_Q,vnorm_S")
    return rows


# ---------------------------------------------------------------------
# E3: step-size balance in the certified window
# ---------------------------------------------------------------------
def E3(Ds=(32, 64, 80, 160), seeds=SEEDS, seed0=3):
    rows = []
    lg = np.log(A_UP / A_DOWN)
    ptgt = p_target()
    for D in Ds:
        qs = SHGGap(D)
        ps, ss, preds = [], [], []
        for k in range(seeds):
            iters = 150 * qs.r
            tr = es_run_step(qs, iters, seed=seed0 + 100 * D + k,
                             record_every=1)
            lnf = np.log(np.maximum(tr["G"], 1e-300))
            hi, lo = np.log(qs.b_cert(ptgt)), np.log(1e-9 * qs.Y0)
            m = (lnf <= hi) & (lnf >= lo)
            v = -window_slope(tr["t"], lnf, hi, lo)
            ps.append(tr["succ"][m].mean())
            ss.append(np.mean(tr["sigma"][m] * qs.r / tr["rho"][m]))
            preds.append(ptgt - 0.5 * v / lg)
        rows.append((D, qs.r, np.mean(ps), np.mean(preds), np.mean(ss)))
        print(f"  E3 N={D:3d}: success rate {np.mean(ps):.4f} vs balance "
              f"identity {np.mean(preds):.4f};  sigma r/rho = "
              f"{np.mean(ss):.3f}")
    np.savetxt("ES3_balance.csv", np.array(rows), delimiter=",", comments="",
               header="N,r,success_rate,balance_pred,sigma_norm")
    return rows


# ---------------------------------------------------------------------
# E4: gauge coordinates -- neutral martingale, finite displacement
# ---------------------------------------------------------------------
def E4(D=160, seed=4):
    qs = SHGGap(D)
    iters = 150 * qs.r
    tr = es_run_step(qs, iters, seed=seed, record_every=1)
    a, b = tr["a"], tr["b"]
    n = len(a)
    half = n // 2
    d1 = np.hypot(a[half] - a[0], b[half] - b[0])
    d2 = np.hypot(a[-1] - a[half], b[-1] - b[half])
    s2 = float(np.sum(tr["sigma"] ** 2))
    print(f"  E4 N={D}: final G/Y0 = {tr['G'][-1] / qs.Y0:.2e}; gauge "
          f"displacement first half {d1:.3f}, second half {d2:.2e}; "
          f"sum sigma_t^2 = {s2:.3e}")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
    ax[0].semilogy(tr["t"], np.maximum(tr["G"], 1e-300) / qs.Y0, "k-", lw=1)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel(r"$G_t/Y(0)$")
    ax[1].plot(tr["t"], a, lw=0.9, label=r"constant mode $a_t$")
    ax[1].plot(tr["t"], b, lw=0.9, label=r"delay mode $b_t$")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("gauge coordinates")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("ES4_gauge_walk.png", dpi=200)
    plt.close(fig)
    np.savetxt("ES4_gauge_walk.csv",
               np.column_stack([tr["t"], tr["G"], a, b]),
               header="t,G,gauge_a,gauge_b", delimiter=",", comments="")
    return d1, d2


# ---------------------------------------------------------------------
# E5: acceptance mismatch G vs Q along the trajectory (Proposition 1)
# ---------------------------------------------------------------------
def E5(Ds=(32, 160), seeds=SEEDS, seed0=5, probes=20):
    """At every iteration of an ES run on G, draw `probes` extra candidates
    from the current (y, sigma) and count disagreements between the G- and
    Q-acceptance tests; bin the mismatch frequency by log10(G/Y0)."""
    edges = np.arange(-12, 0.5, 1.0)
    rows = []
    for D in Ds:
        qs = SHGGap(D)
        cnt = np.zeros(len(edges) - 1)
        mis = np.zeros(len(edges) - 1)
        for k in range(seeds):
            rng = np.random.default_rng(10_000 + seed0 + 100 * D + k)
            tr = es_run_step(qs, 150 * qs.r, seed=seed0 + 100 * D + k,
                             record_every=1, gap_floor_rel=1e-12)
            # re-simulate: states are (d_t, sigma_t) along the G-trajectory;
            # reconstruct d_t from a second pass with identical seed
            from es1p1 import RNG_SEED, _init
            r2 = np.random.default_rng(RNG_SEED + seed0 + 100 * D + k)
            d, sigma = _init(qs, r2, None)
            g = qs.gap(d)
            for t in range(len(tr["t"])):
                lg = np.log10(max(g, 1e-300) / qs.Y0)
                j = np.searchsorted(edges, lg) - 1
                if 0 <= j < len(cnt):
                    qd = qs.quad(d)
                    Z = sigma * rng.standard_normal((probes, D))
                    for z in Z:
                        c = d + z
                        mis[j] += (qs.gap(c) <= g) != (qs.quad(c) <= qd)
                    cnt[j] += probes
                cand = d + sigma * r2.standard_normal(D)
                gc = qs.gap(cand)
                if gc <= g:
                    d, g = cand, gc
                    sigma *= A_UP
                else:
                    sigma *= A_DOWN
        rate = np.where(cnt > 0, mis / np.maximum(cnt, 1), np.nan)
        for j in range(len(cnt)):
            if cnt[j] > 0:
                rows.append((D, edges[j], edges[j + 1], cnt[j], mis[j],
                             rate[j]))
                print(f"  E5 N={D:3d} G/Y0 in [1e{edges[j]:+.0f},"
                      f"1e{edges[j + 1]:+.0f}): mismatch "
                      f"{rate[j]:.2e}  ({int(mis[j])}/{int(cnt[j])})")
    np.savetxt("ES5_mismatch.csv", np.array(rows), delimiter=",",
               comments="", header="N,log10G_lo,log10G_hi,probes,"
               "mismatches,rate")
    return rows


if __name__ == "__main__":
    todo = [a.upper() for a in sys.argv[1:]] or ["E0", "E1", "E2", "E3",
                                                 "E4", "E5"]
    table = {"E0": E0, "E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": E5}
    for name in todo:
        if name not in table:
            print(f"unknown experiment '{name}' (choose from {list(table)})")
            continue
        print(f"[{name}]")
        t0 = time.time()
        table[name]()
        print(f"  done in {time.time() - t0:.1f}s")
