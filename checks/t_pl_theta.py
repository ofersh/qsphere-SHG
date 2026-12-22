# Check script for: O. M. Shir, "Local geometry and linear convergence on the
# second-harmonic-generation control landscape".
# Written with Claude (Anthropic) during the revision; reviewed and re-run by
# the author.  Run from this folder:  python3 t_pl_theta.py
# Reported in: Cor. D.1 (PL constant (1+cos theta pi) lambda_r vs the earlier constant)
"""Minimum of ||grad G||^2 / (lambda_r G) at theta in {0.05, 0.5, 0.9}, adversarial and random directions."""
import numpy as np
from qs import QS, amplitude
rng=np.random.default_rng(7)
for kind,N in [("tophat",16),("random",16),("gauss",16)]:
    q=QS(amplitude(kind,N,rng)); ev,U=np.linalg.eigh(q.H); nz=np.where(ev>1e-9*ev.max())[0]
    for th in [0.05,0.5,0.9]:
        best=np.inf; old=8*np.sin(th*np.pi)**2/(th**2*np.pi**4)
        for d in [U[:,nz[0]],U[:,nz[-1]],(-1.)**np.arange(N)]+[rng.standard_normal(N) for _ in range(300)]:
            d=q.P@d; m=np.abs(q.a@d).max()
            if m<1e-12: continue
            d=d*(th*np.pi/2/m); G=q.G(d)
            best=min(best,np.sum(q.grad(d)**2)/(q.lamr*G))
        print(f"{kind:6s} th={th:4.2f}  min ||grad||^2/(lam_r G) = {best:.9f}   new bound {1+np.cos(th*np.pi):.6f}   v1 bound {old:.6f}")
