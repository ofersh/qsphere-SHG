# Check script for: O. M. Shir, "Local geometry and linear convergence on the
# second-harmonic-generation control landscape".
# Written with Claude (Anthropic) during the revision; reviewed and re-run by
# the author.  Run from this folder:  python3 t_w3.py
# Reported in: Table IV, row W3 (33 starts per size, N in {12,...,80})
"""W3 re-run for the revised Theorem 3 (theta = 1/2): top-hat N in {12,...,80}."""
import numpy as np
from qs import QS
rng = np.random.default_rng(31)
th = 0.5; s = np.sin(th*np.pi)/(th*np.pi)
viol_G = viol_d = 0; worstG = worstd = 0; drift = 0; kaps = []; nsteps = 0; worst_obs=0
for N in [12, 16, 24, 32, 48, 64, 80]:
    q = QS(np.ones(N)); kaps.append(q.kap)
    rG = 1 - (1+np.cos(th*np.pi))/(2*q.kap); rd = 1 - s/q.kap
    ev, U = np.linalg.eigh(q.H); nz = np.where(ev > 1e-9*ev.max())[0]
    starts = [rng.standard_normal(N) for _ in range(20)] + [rng.choice([-1., 1.], N) for _ in range(10)] \
             + [(-1.)**np.arange(N), U[:, nz[0]], U[:, nz[-1]]]
    for k, d0 in enumerate(starts):
        pd = q.P @ d0; d = pd*(th*np.pi/4/np.linalg.norm(pd))      # ||P d0||_2 = pi/8, zero gauge part
        G0 = q.G(d)
        while True:
            Gt, nt = q.G(d), np.linalg.norm(d)
            if Gt <= 1e-24*G0: break
            d = d - q.grad(d)/q.lam1; d = q.P @ d   # P is a no-op up to roundoff
            G1, n1 = q.G(d), np.linalg.norm(d); nsteps += 1
            worstG = max(worstG, G1/Gt/rG); worstd = max(worstd, n1/nt/rd); worst_obs=max(worst_obs,G1/Gt)
            viol_G += G1 > rG*Gt*(1+1e-12); viol_d += n1 > rd*nt*(1+1e-12)
        # gauge freezing with an O(1) gauge component, 60 steps
        gvec = (np.eye(N)-q.P) @ rng.standard_normal(N)
        e = pd*(th*np.pi/4/np.linalg.norm(pd)) + gvec
        for _ in range(60): e = e - q.grad(e)/q.lam1
        drift = max(drift, np.linalg.norm((np.eye(N)-q.P)@e - gvec))
print(f"kappa_r range {min(kaps):.3f}-{max(kaps):.3f}; steps checked {nsteps}")
print(f"G-ratio violations of 1-1/(2kappa_r): {viol_G}; max (ratio/bound) {worstG:.4f}; worst observed G ratio {worst_obs:.3f}")
print(f"distance violations of 1-2/(pi kappa_r): {viol_d}; max (ratio/bound) {worstd:.4f}")
print(f"gauge drift: {drift:.1e}")
