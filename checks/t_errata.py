# Check script for: O. M. Shir, "Local geometry and linear convergence on the
# second-harmonic-generation control landscape".
# Written with Claude (Anthropic) during the revision; reviewed and re-run by
# the author.  Run from this folder:  python3 t_errata.py
# Reported in: Eq. (H.9) lag R(n-m), and Lemma F.4(a) half-wrap clause |W| >= 4
"""Errata checks: (1) Eq. (H.9) with R(n-m); (2) half-wrap witness for |W| = 3, 4, 5."""
import numpy as np, itertools
from scipy.optimize import linprog
from qs import QS, amplitude
rng=np.random.default_rng(3)
# (1) Eq. (H.9): C_mn = sum_s alpha_m alpha_n cos(v_m - v_n) vs Re[g_m conj(g_n) R(n-m)] and R(m-n)
N=9; A=rng.uniform(.3,1,N); d=rng.uniform(-np.pi,np.pi,N); g=A*np.exp(1j*d)
def R(t): return sum(g[u+t]*np.conj(g[u]) for u in range(N) if 0<=u+t<N)
eN=eF=0
for m in range(N):
    for n in range(N):
        C=sum(A[m]*A[s-m]*A[n]*A[s-n]*np.cos((d[m]+d[s-m])-(d[n]+d[s-n])) for s in range(max(m,n),min(m,n)+N))
        eN=max(eN,abs(C-np.real(g[m]*np.conj(g[n])*R(n-m)))); eF=max(eF,abs(C-np.real(g[m]*np.conj(g[n])*R(m-n))))
print(f"(H.9) max error with R(n-m): {eN:.1e}   with R(m-n) as printed: {eF:.2e}")
# (2) half-wrap witness
def dist_Z(q,x,W):
    """dist(x, 2piZ^N + gauge) in l_inf, gauge = affine on W (+ free coords outside W); small wrap search."""
    best=np.inf; N=len(x)
    for nvec in itertools.product([-1,0,1],repeat=len(W)):
        y=x.copy(); y[W]-=2*np.pi*np.array(nvec)
        # Chebyshev fit of y on W by a+b*i: minimize t s.t. |y_i-a-b i|<=t
        c=[0,0,1]; Aub=[];bub=[]
        for i in W:
            Aub.append([-1,-i,-1]); bub.append(-y[i]); Aub.append([1,i,-1]); bub.append(y[i])
        res=linprog(c,A_ub=Aub,b_ub=bub,bounds=[(None,None)]*3)
        best=min(best,res.fun)
    return best
for L in [3,4,5]:
    A=np.zeros(L+2); A[1:L+1]=1.0; W=list(range(1,L+1)); q=QS(A)
    for j in W:
        x=np.zeros(L+2); x[j]=np.pi
        print(f"|W|={L} j={j-1}: G(pi e_j)/Y0={q.G(x)/q.Y0:.4f}  dist(pi e_j, Z)/(pi/4)={dist_Z(q,x,W)/(np.pi/4):.3f}")
