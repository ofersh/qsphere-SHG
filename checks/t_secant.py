# Check script for: O. M. Shir, "Local geometry and linear convergence on the
# second-harmonic-generation control landscape".
# Written with Claude (Anthropic) during the revision; reviewed and re-run by
# the author.  Run from this folder:  python3 t_secant.py
# Reported in: Lemma C.4, Cor. D.1, Theorem 3 (secant identity, Loewner bounds, PL, GD factors)
"""Checks for the secant-form rewrite of Theorems 2-3 (and its consequences)."""
import numpy as np
from qs import QS, amplitude

rng = np.random.default_rng(20261218)
TH = [0.05, 0.25, 0.5, 0.75, 0.9, 0.99]
instances = []
for kind, Ns in [("tophat", [6, 8, 16, 32]), ("gauss", [8, 16, 32]), ("random", [6, 8, 16, 32])]:
    for N in Ns:
        reps = 3 if kind == "random" else 1
        for _ in range(reps):
            instances.append((kind, N, amplitude(kind, N, rng)))
# partial support window: zeros outside W
instances.append(("window", 10, np.array([0, 0, .7, 1, .9, 1, .8, .6, 0, 0.])))

worst = dict(identity=0, grad_secant=0, lo=np.inf, hi=np.inf, pl=np.inf, quad=np.inf,
             gd_dist=-np.inf, gd_G=-np.inf, gauge=0)


def points(q, theta, n):
    """Random directions scaled so that max_k |l_k| = theta*pi/2 (the hypothesis the proofs use;
    it contains T_theta). Plus extreme directions: comb, lambda_r and lambda_1 eigenvectors."""
    out = []
    dirs = [rng.standard_normal(q.N) for _ in range(n)]
    dirs += [rng.choice([-1., 1.], q.N) for _ in range(n // 4)]
    dirs.append((-1.) ** np.arange(q.N))
    ev, U = np.linalg.eigh(q.H)
    nz = np.where(ev > 1e-9 * ev.max())[0]
    dirs += [U[:, nz[0]], U[:, nz[-1]]]
    for d in dirs:
        d = q.P @ d
        m = np.abs(q.a @ d).max()
        if m < 1e-12:
            continue
        for u in (1.0, rng.uniform(0.1, 1.0)):
            out.append(d * (u * theta * np.pi / 2 / m))
    return out


for kind, N, A in instances:
    q = QS(A)
    for _ in range(5):                       # exact representation and secant identity anywhere
        d = rng.uniform(-np.pi, np.pi, N) * 2
        worst["identity"] = max(worst["identity"], abs(q.G(d) - q.Gdirect(d)) / q.Y0)
        worst["grad_secant"] = max(worst["grad_secant"],
                                   np.linalg.norm(q.grad(d) - q.Hsec(d) @ d) / (1 + np.linalg.norm(q.grad(d))))
    for th in TH:
        s = np.sin(th * np.pi) / (th * np.pi)
        for d in points(q, th, 40):
            Hd = q.Hsec(d)
            # Loewner bounds s*H <= H_d <= H  (min eigenvalues of the differences, relative to lambda_1)
            worst["lo"] = min(worst["lo"], np.linalg.eigvalsh(Hd - s * q.H).min() / q.lam1)
            worst["hi"] = min(worst["hi"], np.linalg.eigvalsh(q.H - Hd).min() / q.lam1)
            G = q.G(d)
            if G > 1e-14 * q.Y0:
                g2 = np.sum(q.grad(d) ** 2)
                worst["pl"] = min(worst["pl"], g2 / ((1 + np.cos(th * np.pi)) * q.lamr * G))
                worst["quad"] = min(worst["quad"], (d @ Hd @ d) / (th * np.pi / np.tan(th * np.pi / 2) * G))
        # Gradient descent from the l2 ball ||P d0|| = theta*pi/4 (boundary of the hypothesis)
        rho_d = 1 - s / q.kap
        rho_G = 1 - (1 + np.cos(th * np.pi)) / (2 * q.kap)
        ev, U = np.linalg.eigh(q.H)
        nz = np.where(ev > 1e-9 * ev.max())[0]
        starts = [rng.standard_normal(N) for _ in range(6)] + [(-1.) ** np.arange(N), U[:, nz[0]], U[:, nz[-1]]]
        for d0 in starts:
            pd = q.P @ d0
            d = pd * (th * np.pi / 4 / np.linalg.norm(pd)) + (np.eye(N) - q.P) @ rng.standard_normal(N)
            gauge0 = (np.eye(N) - q.P) @ d
            for t in range(400):
                G0, n0 = q.G(d), np.linalg.norm(q.P @ d)
                if G0 < 1e-26 * q.Y0:
                    break
                d = d - q.grad(d) / q.lam1
                G1, n1 = q.G(d), np.linalg.norm(q.P @ d)
                if n1 > 1e-8:  # below this, roundoff from the O(1) gauge component dominates
                    worst["gd_dist"] = max(worst["gd_dist"], n1 / n0 / rho_d)
                if G1 > 1e-16 * q.Y0:
                    worst["gd_G"] = max(worst["gd_G"], G1 / G0 / rho_G)
            worst["gauge"] = max(worst["gauge"], np.linalg.norm((np.eye(N) - q.P) @ d - gauge0))
    print(f"{kind:7s} N={N:3d} r={q.r:3d} kappa_r={q.kap:7.3f}")

print()
print("max |G_shell - G_direct|/Y0                :", f"{worst['identity']:.2e}")
print("max |grad - H_d d| (rel)                   :", f"{worst['grad_secant']:.2e}")
print("min eig(H_d - s_theta H)/lambda_1  (>= 0?) :", f"{worst['lo']:.2e}")
print("min eig(H - H_d)/lambda_1          (>= 0?) :", f"{worst['hi']:.2e}")
print("min ||grad||^2 / ((1+cos)lam_r G)  (>= 1?) :", f"{worst['pl']:.6f}")
print("min d'H_d d / (th pi cot(th pi/2) G) (>=1?):", f"{worst['quad']:.6f}")
print("max per-step ||Pd+||/||Pd|| / rho_d (<=1?) :", f"{worst['gd_dist']:.6f}")
print("max per-step G+/G / rho_G          (<=1?)  :", f"{worst['gd_G']:.6f}")
print("max gauge drift under GD                   :", f"{worst['gauge']:.2e}")
