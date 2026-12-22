# Check script for: O. M. Shir, "Local geometry and linear convergence on the
# second-harmonic-generation control landscape".
# Written with Claude (Anthropic) during the revision; reviewed and re-run by
# the author.  Run from this folder:  python3 qs.py
# Reported in: helper module (sin^2 class form, secant Hessian) imported by the t_*.py scripts
"""Independent implementation of the SHG yield gap in the weighted sin^2 form."""
import numpy as np


def yield_Y(A, d):
    g = A * np.exp(1j * d)
    F = np.convolve(g, g)          # F_s = sum_i g_i g_{s-i}
    return float(np.sum(np.abs(F) ** 2))


def shell_terms(A):
    """Return (a_k, w_k) over ordered pairs (s,i,p) with w_k>0 and a_k != 0."""
    N = len(A)
    rows, ws = [], []
    for s in range(2 * N - 1):
        S = [i for i in range(N) if 0 <= s - i <= N - 1]
        for i in S:
            for p in S:
                a = np.zeros(N)
                a[i] += .5; a[s - i] += .5; a[p] -= .5; a[s - p] -= .5
                w = 2 * A[i] * A[s - i] * A[p] * A[s - p]
                if w > 0 and np.any(a != 0):
                    rows.append(a); ws.append(w)
    return np.array(rows), np.array(ws)


class QS:
    def __init__(self, A):
        self.A = np.asarray(A, float)
        self.N = len(A)
        self.a, self.w = shell_terms(self.A)
        self.H = self.a.T @ (2 * self.w[:, None] * self.a)
        ev, U = np.linalg.eigh(self.H)
        tol = 1e-9 * ev.max()
        nz = ev > tol
        self.r = int(nz.sum())
        self.lam1 = ev[nz].max(); self.lamr = ev[nz].min()
        self.kap = self.lam1 / self.lamr
        Ur = U[:, nz]
        self.P = Ur @ Ur.T
        self.Y0 = yield_Y(self.A, np.zeros(self.N))

    def G(self, d):
        return float(np.sum(self.w * np.sin(self.a @ d) ** 2))

    def Gdirect(self, d):
        return self.Y0 - yield_Y(self.A, d)

    def grad(self, d):
        return (self.w * np.sin(2 * (self.a @ d))) @ self.a

    def Hsec(self, d):
        l = self.a @ d
        c = 2 * self.w * np.sinc(2 * l / np.pi)   # np.sinc(x)=sin(pi x)/(pi x)
        return self.a.T @ (c[:, None] * self.a)

    def Q(self, d):
        return 0.5 * d @ self.H @ d


def amplitude(kind, N, rng):
    if kind == "tophat":
        return np.ones(N)
    if kind == "gauss":
        x = np.linspace(-2, 2, N)
        return np.exp(-x ** 2)
    if kind == "random":
        return rng.uniform(0.2, 1.0, N)
    raise ValueError(kind)
