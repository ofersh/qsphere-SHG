#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hessian cross-check (Remark H.2, Appendix H)
    O. M. Shir, "Local geometry and linear convergence on the
    second-harmonic-generation control landscape".
Confirms on a Gaussian-amplitude instance that (i) the sin^2
representation reproduces the direct gap, (ii) the finite-difference
Hessian of the yield matches the analytic SHG Hessian of the cited
prior work, and (iii) the sin^2 quadratic form equals its negative,
H = -H_SHG.

Scope: implements the GENERAL analytic form (Eq. 2 of the cited work),
not the Gaussian-specialized closed form (their Eq. 3); the
sum/difference pairing in Eq. 3 is not tested here.

@author: Ofer M. Shir (Tel-Hai University)
"""

import numpy as np
rng = np.random.default_rng(7)

# ---------------- discrete SHG model (unit grid spacing) ----------------
D = 161#21                      # pixels
idx = np.arange(D)          # pixel indices 0..D-1
x = idx - (D - 1) / 2       # centered frequency grid, unit spacing
FWHM = 6.0
A = np.exp(-2 * np.log(2) * (x**2) / FWHM**2)   # Gaussian amplitude

def J_yield(phi): #The fourth power of the control field by equals Parseval the convolution of the pulse 
    """J = sum_w |E2(w)|^2, E2(w) = sum_{a} E_a E_{w-a} (discrete autoconvolution)."""
    E = A * np.exp(1j * phi)
    E2 = np.convolve(E, E)          # length 2D-1, w = a + b (index sum)
    return np.sum(np.abs(E2)**2)

Jstar = J_yield(np.zeros(D))

# ---------------- (1) exact sin^2 identity ----------------
def gap_sin2(phi):
    G = 0.0
    for w in range(2 * D - 1):                      # w = a + b index sum
        a_lo, a_hi = max(0, w - (D - 1)), min(D - 1, w)
        a = np.arange(a_lo, a_hi + 1)
        mu = A[a] * A[w - a]                        # mu_w(a) >= 0
        Psi = phi[a] + phi[w - a]                   # Psi_w(a)
        Dl = Psi[:, None] - Psi[None, :]            # Delta_w(a,b)
        G += 2.0 * np.sum(np.outer(mu, mu) * np.sin(Dl / 2)**2)
    return G

print("=== (1) exact trigonometric representation ===")
for scale, tag in [(0.05, "small"), (1.0, "O(1)"), (10.0, "large/random")]:
    phi = scale * rng.standard_normal(D)
    g_direct = Jstar - J_yield(phi)
    g_trig = gap_sin2(phi)
    print(f"  {tag:13s}: J*-J = {g_direct: .12e}   sin^2 = {g_trig: .12e}   "
          f"rel.err = {abs(g_direct - g_trig)/max(abs(g_direct),1e-300):.2e}")

# gauge test: does affine phase leave J invariant?
phi_aff = 0.7 + 0.3 * x
print(f"  gauge (affine): J*-J = {Jstar - J_yield(phi_aff): .3e}  (should be ~0)")

# ---------------- (2) Hessians ----------------
# (2a) finite-difference Hessian of J at phi = 0
h = 1e-4
H_num = np.zeros((D, D))
for j in range(D):
    for k in range(j, D):
        ej, ek = np.zeros(D), np.zeros(D)
        ej[j] = h; ek[k] = h
        if j == k:
            H_num[j, j] = (J_yield(2*ej) - 2*Jstar + J_yield(-2*ej)) / (4*h*h)
        else:
            v = (J_yield(ej+ek) - J_yield(ej-ek) - J_yield(-ej+ek) + J_yield(-ej-ek)) / (4*h*h)
            H_num[j, k] = H_num[k, j] = v

# (2b) analytic SHG Hessian:
#      discretized, unit spacing,
#      delta(w'-w'') -> Kronecker
H_R = np.zeros((D, D))
# term 1: -4 A_j delta_jk  sum_{w,z} A_z A_{w-j} A_{w-z}
t1 = np.zeros(D)
for j in range(D):
    s = 0.0
    for w in range(2 * D - 1):
        if 0 <= w - j <= D - 1:
            z_lo, z_hi = max(0, w - (D - 1)), min(D - 1, w)
            z = np.arange(z_lo, z_hi + 1)
            s += A[w - j] * np.sum(A[z] * A[w - z])
    t1[j] = -4.0 * A[j] * s
H_R += np.diag(t1)
# terms 2,3
for j in range(D):
    for k in range(D):
        s2 = 0.0   # sum_w A_w A_{j+k-w}
        s3 = 0.0   # sum_w A_{w-j} A_{w-k}
        for w in range(2 * D - 1):
            if 0 <= w <= D - 1 and 0 <= j + k - w <= D - 1:
                s2 += A[w] * A[j + k - w]
            if 0 <= w - j <= D - 1 and 0 <= w - k <= D - 1:
                s3 += A[w - j] * A[w - k]
        H_R[j, k] += -4.0 * A[j] * A[k] * s2 + 8.0 * A[j] * A[k] * s3

# (2c) quadratic term of the sin^2 expansion: Hess G = sum_w sum_{a,b} mu mu v v^T,
#      v = e_a + e_{w-a} - e_b - e_{w-b}  (should equal -H_R = -Hess J)
M = np.zeros((D, D))
for w in range(2 * D - 1):
    a_lo, a_hi = max(0, w - (D - 1)), min(D - 1, w)
    aa = np.arange(a_lo, a_hi + 1)
    mu = A[aa] * A[w - aa]
    # build v-vectors for this shell
    V = np.zeros((len(aa), D))
    for i, a in enumerate(aa):
        V[i, a] += 1.0
        V[i, w - a] += 1.0
    # sum_{a,b} mu_a mu_b (V_a - V_b)(V_a - V_b)^T
    #   = 2 m (sum mu_a V_a V_a^T) - 2 (sum mu V)(sum mu V)^T,  m = sum mu
    m = mu.sum()
    S1 = (V * mu[:, None]).T @ V           # sum mu_a V_a V_a^T
    s = mu @ V                             # sum mu_a V_a
    M += 2*m*S1 - 2*np.outer(s, s)

def relerr(X, Y):
    return np.max(np.abs(X - Y)) / np.max(np.abs(Y))

print("\n=== (2) Hessian bookkeeping at phi* = 0 ===")
print(f"  max|H_num|                = {np.max(np.abs(H_num)):.6e}")
print(f"  FD Hessian vs H_R (cited analytical form):   rel.err = {relerr(H_num, H_R):.2e}")
print(f"  sin^2 quadratic (Hess G)  vs -H_R:  rel.err = {relerr(M, -H_R):.2e}")
print(f"  H_R negative semidefinite? max eig = {np.linalg.eigvalsh(H_R).max():.3e}")

# kernel of M: affine phases
ev, U = np.linalg.eigh(M)
print(f"\n  smallest 4 eigenvalues of Hess G: {ev[:4]}")
one = np.ones(D)/np.sqrt(D); lin = x/np.linalg.norm(x)
K = U[:, :2]   # numerical kernel basis (two ~zero modes expected)
proj = np.linalg.norm(K.T @ np.column_stack([one, lin]))
print(f"  ||projection of (const, linear) onto 2-dim numerical kernel|| = {proj:.6f}  (max 1.414)")

# global domination + Jordan sandwich empirical check on trust region
NSandwich=1000
print("\n=== (3) sandwich tests ===")
viol_up, viol_lo = 0, 0
for _ in range(NSandwich):
    d = rng.standard_normal(D)
    d -= d @ one * one; d -= (d @ lin) * lin          # detrend gauge
    d *= (np.pi/4) / np.max(np.abs(d)) * rng.uniform(0.05, 1.0)  # ||d||_inf <= pi/4
    G = gap_sin2(d); Gq = 0.5 * d @ M @ d
    if G > Gq * (1 + 1e-9): viol_up += 1
    if G < (4/np.pi**2) * Gq * (1 - 1e-9): viol_lo += 1
print(f"  on {NSandwich} random points with ||delta||_inf <= pi/4 (mod gauge):")
print(f"    violations of  G <= G_quad          : {viol_up}")
print(f"    violations of  G >= (4/pi^2) G_quad : {viol_lo}")

# saturation vs unbounded quadratic.
# NOTE: the bound printed below is the WEAK one, G <= 2 Y(0); Cor 3 gives
# the tighter G <= 2 (Y(0) - Y_inc), which this line does not exercise.
d = 40.0 * rng.standard_normal(D)
print(f"  far field: G = {gap_sin2(d):.4e}  <=  2*total mass = "
      f"{2*sum((A[max(0,w-(D-1)):min(D-1,w)+1]*A[w-np.arange(max(0,w-(D-1)),min(D-1,w)+1)]).sum()**2 for w in range(2*D-1)):.4e}"
      f"   while G_quad = {0.5*d@M@d:.4e}")
