#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A realistic SHG simulator with laboratory parametric setup
(reference forward model; not used for the tables of
O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape"):

  * FFT origin handled as ifftshift -> fft -> fftshift (field itself is
    correct, not only |field|);
  * frequency grid built with np.linspace (no floating-point off-by-one);
  * pixel masks vectorized via np.searchsorted on half-open bins,
    x in (w_i - dw/2, w_i + dw/2], identical tiling to SHG.m's pixel();
  * NOISE and GLASS retained as explicit constructor flags (default off).

Two phase-application modes, flipped by the Boolean ``pixelized``:

  pixelized=True    piecewise-constant phase over the n shaper pixels
                    (staircase; the experimental reality).
  pixelized=False   "theoretical": the n phase samples are interpolated by
                    a cubic spline (not-a-knot) evaluated on the fine grid.
                    The spline map is *linear* in phi and reproduces affine
                    phases exactly, so the continuum gauge survives intact.

In both modes the amplitude is the same hard-apertured Gaussian
A(w) = Ax(w) exp(-w^2 / 2 D^2), Ax = indicator of the shaper span; the flag
therefore isolates the *phase*-pixelization effect.  Note the aperture is
not academic: the shaper span is ~ +/- 2.12 D, so the Gaussian is clipped
at ~10.5% of peak amplitude.  Under the legacy resolution law
dlambda = (128/n) * 0.219 nm the shaped span n*dw is independent of n, so
instances with different n share the same fine grid, amplitude, and J*.

Yield conventions
-----------------
raw yield    J(phi)   = sum_w |E2(w)|^2, E2 = discrete autoconvolution of
                        E = A exp(i phase) on the fine grid (support-sliced,
                        FFT-based, exact -- no wraparound: the window is 40x
                        the shaped span);
time route   sum_t |e(t)|^4 = numpoints * J(phi)  (exact DFT identity,
                        verified in test 1; this is the SHG.m route);
normalized   shg(phi) = J(phi) / J(0)  in [0, 1].

Test driver (run as a script)
------------------------------
  (1) Parseval / route equivalence (time-domain |e|^4 vs frequency-domain
      autoconvolution), both modes;
  (2) fine-grid sin^2 identity: brute-force pairwise shell sums vs the
      closed per-shell form m_w^2 - |E2(w)|^2, plus total gap vs the
      independent time-domain route;
  (3) gauge: affine phase exact in theoretical mode; pixelized staircase
      shows an O(slope^2 dw^2) deficit (ratio-4 check under slope doubling);
  (4) shaper discretization error: pixelized vs theoretical vs continuum
      reference as n grows (16..128) at fixed shaped bandwidth;
  (5) exact pixel-space Hessian of the gap (shell binning) vs finite
      differences; kernel structure: constant mode exact in both, linear
      mode only in the theoretical variant;
  (6) sandwich (4/pi^2) G_quad <= G <= G_quad on ||delta||_inf <= pi/4
      (mod constant gauge), plus far-field saturation.
@author: Ofer M. Shir (Tel-Hai University)
"""

import numpy as np
from scipy.interpolate import CubicSpline

rng = np.random.default_rng(7)


# ===================================================================== #
#  simulator                                                            #
# ===================================================================== #

class SHGSimulator:
    """Physical-units SHG shaper model (legacy SHG.m, cleaned up)."""

    C_NM_FS = 299.8  # speed of light, nm/fs

    def __init__(self, n=64, numpoints=2 ** 15, lambda0=795.0, bw=11.0,
                 dlambda=None, pixelized=True, window_factor=40.0,
                 noise=0.0, glass=0.0, seed=None):
        assert n % 2 == 0, "even pixel count expected (legacy layout)"
        self.n = int(n)
        self.numpoints = int(numpoints)
        self.pixelized = bool(pixelized)
        self.noise = float(noise)      # variance of per-pixel phase noise
        self.glass = float(glass)      # coefficient of quadratic (chirp) term
        self.rng = np.random.default_rng(seed)

        c = self.C_NM_FS
        if dlambda is None:
            dlambda = (128.0 / n) * 0.219            # legacy shaper law, nm/px
        self.dw = 2.0 * np.pi * c * dlambda / lambda0 ** 2   # rad/fs per pixel
        self.Dsig = np.pi * c * bw / (np.sqrt(np.log(2.0)) * lambda0 ** 2)
        self.window_span = window_factor * n * self.dw            # window, rad/fs
        self.omega = np.linspace(-self.window_span / 2, self.window_span / 2,
                                 self.numpoints)
        assert self.omega.size == self.numpoints
        self.wstep = self.omega[1] - self.omega[0]

        # pixel centers and half-open bins, x in (c_i - dw/2, c_i + dw/2]
        k = np.arange(1 - n // 2, n // 2 + 1)
        self.pomega = self.dw * (k - 0.5)
        edges = self.dw * (np.arange(n + 1) - n / 2)
        pidx = np.searchsorted(edges, self.omega, side="left") - 1
        inside = (self.omega > edges[0]) & (self.omega <= edges[-1])

        A = np.where(inside, np.exp(-self.omega ** 2 /
                                    (2.0 * self.Dsig ** 2)), 0.0)
        A /= A.max()
        self.A_full = A
        sup = np.flatnonzero(inside)                 # contiguous by design
        self.s0, self.s1 = int(sup[0]), int(sup[-1]) + 1
        self.A = A[self.s0:self.s1]                  # support amplitude
        self.osup = self.omega[self.s0:self.s1]      # support frequencies
        self.pidx = pidx[self.s0:self.s1]            # pixel id per support pt
        self.L = self.A.size

        self.Jstar = self._yield_raw_det(np.zeros(self.n))

    # ------------------------- phase & fields ------------------------- #
    def _phase_sup(self, phi, add_noise=True):
        """Fine-grid phase on the support slice, from n pixel values."""
        phi = np.asarray(phi, float).ravel()
        assert phi.size == self.n
        if self.glass:
            phi = phi + self.glass * self.pomega ** 2
        if add_noise and self.noise > 0.0:
            phi = phi + np.sqrt(self.noise) * self.rng.standard_normal(self.n)
        if self.pixelized:
            return phi[self.pidx]
        return CubicSpline(self.pomega, phi, bc_type="not-a-knot")(self.osup)

    def field_freq(self, phi, add_noise=True):
        """E(w) on the support slice."""
        return self.A * np.exp(1j * self._phase_sup(phi, add_noise))

    def field_time(self, phi, add_noise=True):
        """e(t) on the full grid (SHG.m route, FFT origin fixed)."""
        Ew = np.zeros(self.numpoints, complex)
        Ew[self.s0:self.s1] = self.field_freq(phi, add_noise)
        return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(Ew)))

    @property
    def times(self):
        """Physical time axis (fs) matching field_time()."""
        return 2.0 * np.pi * np.fft.fftshift(
            np.fft.fftfreq(self.numpoints, d=self.wstep))

    @staticmethod
    def _autoconv(E):
        """Exact linear autoconvolution via zero-padded FFT."""
        Lc = 2 * E.size - 1
        nfft = 1 << int(np.ceil(np.log2(Lc)))
        F = np.fft.fft(E, nfft)
        return np.fft.ifft(F * F)[:Lc]

    # ----------------------------- yields ----------------------------- #
    def _yield_raw_det(self, phi):
        """Deterministic raw yield (noise suppressed; internal/tests)."""
        E2 = self._autoconv(self.field_freq(phi, add_noise=False))
        return float(np.sum(np.abs(E2) ** 2))

    def yield_raw(self, phi):
        """J(phi) = sum_w |E2(w)|^2 (frequency route, canonical)."""
        E2 = self._autoconv(self.field_freq(phi))
        return float(np.sum(np.abs(E2) ** 2))

    def yield_time(self, phi):
        """sum_t |e(t)|^4 (time route; equals numpoints * yield_raw)."""
        e = self.field_time(phi)
        return float(np.sum(np.abs(e) ** 4))

    def shg(self, phi):
        """Normalized yield in [0, 1]."""
        return self.yield_raw(phi) / self.Jstar

    def yield_exact_phase(self, phi_func):
        """Continuum reference: phase function applied exactly on the grid."""
        E = self.A * np.exp(1j * phi_func(self.osup))
        return float(np.sum(np.abs(self._autoconv(E)) ** 2))

    # ------------------ shells & pixel-space Hessian ------------------ #
    def shell_masses(self):
        """m_w = sum_a A_a A_{w-a} over fine shells (autoconv of A >= 0)."""
        return np.real(self._autoconv(self.A.astype(complex)))

    def hessG_pixel(self):
        """
        Exact n x n quadratic form M of the yield gap, G ~ (1/2) d^T M d,
        at phi = 0 in *pixel coordinates* (pixelized mode).  Per fine shell
        w, atom a carries mass mu = A_a A_{w-a} and vector
        v_a = e_{p(a)} + e_{p(w-a)}; summing (V_a - V_b) outer products over
        atom pairs gives, per shell, 2 m S1 - 2 s s^T with
        m = sum mu,  S1 = sum mu v v^T = 2 diag(t) + nu + nu^T,  s = 2 t,
        t_j = sum_{p(a)=j} mu,  nu_{jk} = sum_{p(a)=j, p(w-a)=k} mu.
        """
        assert self.pixelized, "pixel-space Hessian is for pixelized mode"
        n, L, A, P = self.n, self.L, self.A, self.pidx
        M = np.zeros((n, n))
        for w in range(2 * L - 1):
            lo, hi = max(0, w - (L - 1)), min(L - 1, w)
            a = np.arange(lo, hi + 1)
            mu = A[a] * A[w - a]
            j, k = P[a], P[w - a]
            t = np.bincount(j, weights=mu, minlength=n)
            nu = np.bincount(j * n + k, weights=mu,
                             minlength=n * n).reshape(n, n)
            m = mu.sum()
            S1 = 2.0 * np.diag(t) + nu + nu.T
            s = 2.0 * t
            M += 2.0 * m * S1 - 2.0 * np.outer(s, s)
        return M


# ===================================================================== #
#  helpers                                                              #
# ===================================================================== #

def fd_hessian_gap(sim, h=1e-4):
    """Finite-difference Hessian of G(phi) = J* - J(phi) at phi = 0."""
    n = sim.n
    G = lambda p: sim.Jstar - sim._yield_raw_det(p)
    H = np.zeros((n, n))
    for j in range(n):
        ej = np.zeros(n)
        ej[j] = h
        H[j, j] = (G(2 * ej) + G(-2 * ej)) / (4 * h * h)     # G(0) = 0 exactly
        for kk in range(j + 1, n):
            ek = np.zeros(n)
            ek[kk] = h
            v = (G(ej + ek) - G(ej - ek) - G(-ej + ek) + G(-ej - ek)) \
                / (4 * h * h)
            H[j, kk] = H[kk, j] = v
    return H


def relerr(X, Y):
    return np.max(np.abs(X - Y)) / np.max(np.abs(Y))


def hdr(s):
    print("\n=== " + s + " ===")


# ===================================================================== #
#  (1) Parseval / route equivalence                                     #
# ===================================================================== #

def test_parseval(sims):
    hdr("(1) route equivalence: sum_t |e|^4 = numpoints * sum_w |E2|^2")
    for sim, tag in sims:
        print(f"  [{tag}]  shg(0) = {sim.shg(np.zeros(sim.n)):.15f}")
        for scale, lab in [(0.05, "small"), (1.0, "O(1)"), (10.0, "large")]:
            phi = scale * rng.standard_normal(sim.n)
            Jf = sim.yield_raw(phi)
            Jt = sim.yield_time(phi)
            err = abs(Jt - sim.numpoints * Jf) / (sim.numpoints * Jf)
            print(f"    {lab:6s}: J_freq = {Jf: .10e}   "
                  f"J_time/numpoints = {Jt / sim.numpoints: .10e}   "
                  f"rel.err = {err:.2e}")


# ===================================================================== #
#  (2) fine-grid sin^2 identity                                         #
# ===================================================================== #

def test_identity(sims, n_shells=24):
    hdr("(2) fine-grid sin^2 identity (per-shell brute force vs closed form)")
    for sim, tag in sims:
        phi = rng.standard_normal(sim.n)
        ph = sim._phase_sup(phi, add_noise=False)
        A, L = sim.A, sim.L
        m = sim.shell_masses()
        E2 = sim._autoconv(sim.field_freq(phi, add_noise=False))
        Gw_closed = m ** 2 - np.abs(E2) ** 2

        # total gap, independently via the time-domain route
        G_time = (sim.yield_time(np.zeros(sim.n)) - sim.yield_time(phi)) \
            / sim.numpoints
        err_tot = abs(Gw_closed.sum() - G_time) / abs(G_time)

        # brute-force pairwise sin^2 sums on a mass-weighted shell sample,
        # against the closed form m_w^2 - |sum_a mu e^{i Psi}|^2 evaluated
        # directly from the same (mu, Psi) arrays (no FFT noise floor)
        big = np.flatnonzero(m > 1e-9 * m.max())
        sample = big[np.linspace(0, big.size - 1, n_shells).astype(int)]
        worst = 0.0
        for w in sample:
            lo, hi = max(0, w - (L - 1)), min(L - 1, w)
            a = np.arange(lo, hi + 1)
            mu = A[a] * A[w - a]
            Psi = ph[a] + ph[w - a]
            Dl = Psi[:, None] - Psi[None, :]
            Gp = 2.0 * np.sum(np.outer(mu, mu) * np.sin(Dl / 2) ** 2)
            Gc = mu.sum() ** 2 - abs(np.sum(mu * np.exp(1j * Psi))) ** 2
            worst = max(worst, abs(Gp - Gc) / max(abs(Gc), 1e-300))
        print(f"  [{tag}]  total gap: closed-form vs time route rel.err = "
              f"{err_tot:.2e}")
        print(f"           worst per-shell rel.err over {n_shells} sampled "
              f"shells = {worst:.2e}")


# ===================================================================== #
#  (3) gauge                                                            #
# ===================================================================== #

def test_gauge(sim_th, sim_px):
    hdr("(3) gauge: affine phase phi = c0 + s * omega")
    c0 = 0.7
    s = 0.2 / sim_px.dw                    # 0.2 rad phase step per pixel
    for sim, tag in [(sim_th, "theoretical"), (sim_px, "pixelized  ")]:
        g_const = 1.0 - sim.shg(c0 * np.ones(sim.n))
        g_aff = 1.0 - sim.shg(c0 + s * sim.pomega)
        print(f"  [{tag}]  constant: 1 - shg = {g_const: .3e}   "
              f"affine: 1 - shg = {g_aff: .3e}")
    g1 = 1.0 - sim_px.shg(c0 + s * sim_px.pomega)
    g2 = 1.0 - sim_px.shg(c0 + 2 * s * sim_px.pomega)
    print(f"  pixelized staircase deficit under slope doubling: "
          f"gap(2s)/gap(s) = {g2 / g1:.4f}  (quadratic => ~4)")
    print("  => continuum gauge exact in theoretical mode; pixelization "
          "breaks the linear\n     gauge by O(s^2 dw^2) -- a real shaper "
          "resolution effect, not a bug.")


# ===================================================================== #
#  (4) shaper discretization error vs n                                 #
# ===================================================================== #

def test_discretization(ns=(16, 32, 64, 128)):
    hdr("(4) pixelized vs theoretical vs continuum, fixed shaped bandwidth")
    ref = SHGSimulator(n=ns[0], pixelized=True)
    W = ref.n * ref.dw                     # shaped span, identical for all n

    def phi_func(w):
        return 1.3 * np.sin(2 * np.pi * 1.5 * w / W) \
            + 0.7 * np.cos(2 * np.pi * 2.5 * w / W + 0.4)

    J_cont = ref.yield_exact_phase(phi_func) / ref.Jstar
    print(f"  continuum reference: J/J* = {J_cont:.12f}")
    print(f"  {'n':>5s} {'J_pix/J*':>16s} {'J_theo/J*':>16s} "
          f"{'|err_pix|':>12s} {'|err_theo|':>12s}")
    for n in ns:
        s_px = SHGSimulator(n=n, pixelized=True)
        s_th = SHGSimulator(n=n, pixelized=False)
        assert abs(s_px.Jstar / ref.Jstar - 1) < 1e-12   # shared grid & A
        phi = phi_func(s_px.pomega)
        jp = s_px.shg(phi)
        jt = s_th.shg(phi)
        print(f"  {n:5d} {jp:16.12f} {jt:16.12f} "
              f"{abs(jp - J_cont):12.3e} {abs(jt - J_cont):12.3e}")
    print("  => pixelized error ~ 1/n^2 (staircase), spline error decays "
          "much faster.")


# ===================================================================== #
#  (5) pixel-space Hessian & kernel structure                           #
# ===================================================================== #

def test_hessian(n=32):
    hdr(f"(5) pixel-space Hessian of the gap at phi* = 0 (n = {n})")
    sim = SHGSimulator(n=n, pixelized=True)
    M = sim.hessG_pixel()
    H_fd = fd_hessian_gap(sim)
    print(f"  analytic shell-binned M vs FD Hessian:  rel.err = "
          f"{relerr(H_fd, M):.2e}")
    ev = np.linalg.eigvalsh(M)
    one = np.ones(n) / np.sqrt(n)
    lin = sim.pomega - sim.pomega.mean()
    lin /= np.linalg.norm(lin)
    print(f"  M PSD? min eig / max eig = {ev[0] / ev[-1]:.3e}")
    print(f"  smallest 4 eigenvalues of M (pixelized): {ev[:4]}")
    print(f"  Rayleigh quotients / max eig:  constant = "
          f"{(one @ M @ one) / ev[-1]:.3e}   linear = "
          f"{(lin @ M @ lin) / ev[-1]:.3e}")

    sim_th = SHGSimulator(n=n, pixelized=False)
    H_th = fd_hessian_gap(sim_th)
    ev_t, U = np.linalg.eigh(H_th)
    K = U[:, :2]
    proj = np.linalg.norm(K.T @ np.column_stack([one, lin]))
    print(f"  smallest 4 eigenvalues (theoretical, FD): {ev_t[:4]}")
    print(f"  ||projection of (const, linear) onto 2-dim numerical kernel|| "
          f"= {proj:.6f}  (max 1.414)")
    print("  => pixelized: 1-dim kernel (constant only); theoretical: the "
          "affine 2-dim\n     kernel of the continuum model survives the "
          "spline map.")


# ===================================================================== #
#  (6) sandwich                                                         #
# ===================================================================== #

def test_sandwich(sim, n_points=500):
    hdr("(6) sandwich checks, pixelized physical model")
    n = sim.n
    M = sim.hessG_pixel()
    one = np.ones(n) / np.sqrt(n)
    viol_up = viol_lo = 0
    for _ in range(n_points):
        d = rng.standard_normal(n)
        d -= (d @ one) * one                            # mod constant gauge
        d *= (np.pi / 4) / np.max(np.abs(d)) * rng.uniform(0.05, 1.0)
        G = sim.Jstar - sim._yield_raw_det(d)
        Gq = 0.5 * d @ M @ d
        if G > Gq * (1 + 1e-9):
            viol_up += 1
        if G < (4 / np.pi ** 2) * Gq * (1 - 1e-9):
            viol_lo += 1
    print(f"  on {n_points} random points with ||delta||_inf <= pi/4 "
          f"(mod constant gauge):")
    print(f"    violations of  G <= G_quad          : {viol_up}")
    print(f"    violations of  G >= (4/pi^2) G_quad : {viol_lo}")

    d = 40.0 * rng.standard_normal(n)
    m = sim.shell_masses()
    print(f"  far field: G = {sim.Jstar - sim._yield_raw_det(d):.4e}  <=  "
          f"sum_w m_w^2 = {np.sum(m ** 2):.4e}   while G_quad = "
          f"{0.5 * d @ M @ d:.4e}")


# ===================================================================== #

if __name__ == "__main__":
    sim_px = SHGSimulator(n=64, pixelized=True)
    sim_th = SHGSimulator(n=64, pixelized=False)

    print("physical SHG simulator")
    print(f"  n = {sim_px.n} pixels, numpoints = {sim_px.numpoints}, "
          f"support = {sim_px.L} fine points "
          f"({sim_px.L / sim_px.n:.1f} per pixel)")
    print(f"  dw = {sim_px.dw:.6e} rad/fs, D = {sim_px.Dsig:.6e} rad/fs, "
          f"aperture half-span = {sim_px.n * sim_px.dw / 2 / sim_px.Dsig:.3f}"
          f" D  (edge amplitude {np.exp(-(sim_px.n * sim_px.dw / 2) ** 2 / (2 * sim_px.Dsig ** 2)):.3f})")
    print(f"  J* (raw, pixelized) = {sim_px.Jstar:.10e}")

    both = [(sim_px, "pixelized  "), (sim_th, "theoretical")]
    test_parseval(both)
    test_identity(both)
    test_gauge(sim_th, sim_px)
    test_discretization()
    test_hessian(n=32)
    test_sandwich(sim_px)
