"""(1+1)-ES on the SHG yield gap with the per-step success rule.

es_run_step  -- the per-step success-based rule analysed in Theorem 4
                (Kern et al. 2004; Akimoto, Auger, Glasmachers & Morinaga,
                SIOPT 2022, Algorithm 1 with Sigma = I):
                    success (f(cand) <= f(parent)):  sigma <- sigma * a_up
                    failure:                          sigma <- sigma * a_down
                with target success probability
                    p_tgt = ln(1/a_down) / ln(a_up/a_down).
                Defaults a_up = e^0.1, a_down = e^-0.025 (p_tgt = 1/5), the
                values used in the figures of Akimoto et al. (2022).

The runner takes an optional objective `f` (default: qs.gap), so the same
algorithm and seeds can be run on the exact gap G, its quadratic tangent Q,
or the isotropic Sphere reference (see assess1p1ESconvergence.py).

Returns dict of traces: t, G (objective value), sigma, rho = ||P d||_2,
succ, gauge coordinates (a, b), plus the controller constants actually
used, so downstream predictors can never desync from the algorithm.
Terminates once the objective falls below gap_floor_rel * Y0: below
~1e-12 * Y0 the direct gap G = Y0 - Y loses significance to cancellation.

@author: Ofer M. Shir (Tel-Hai University)
"""

import numpy as np

RNG_SEED = 0
SIGMA_STAR = 1.224          # sphere-optimal normalized step (sigma*_opt)
A_UP = np.exp(0.1)          # per-step rule: increase factor on success
A_DOWN = np.exp(-0.025)     # per-step rule: decrease factor on failure


def p_target(a_up=A_UP, a_down=A_DOWN):
    """Target success probability of the per-step success rule."""
    return np.log(1.0 / a_down) / np.log(a_up / a_down)


def _init(qs, rng, sigma0):
    """Random direction mod gauge, scaled onto the boundary of T_{1/2}
    (||P d||_inf = pi/8), with sigma0 defaulting to the sphere-optimal
    normalized step."""
    N, r = qs.D, qs.r
    d = rng.uniform(-1, 1, N)
    d -= qs.gauge @ (qs.gauge.T @ d)
    d *= (np.pi / 8) / np.abs(d).max()
    sigma = sigma0 if sigma0 is not None else SIGMA_STAR * qs.rho(d) / r
    return d, sigma


def _record(T, qs, t, g, sigma, d, succ):
    a, b = qs.affine_coeffs(d)
    for k, v in (("t", t), ("G", g), ("sigma", sigma), ("rho", qs.rho(d)),
                 ("succ", float(succ)), ("a", a), ("b", b)):
        T[k].append(v)


def es_run_step(qs, iters, f=None, sigma0=None, a_up=A_UP, a_down=A_DOWN,
                seed=0, record_every=1, gap_floor_rel=1e-11):
    """(1+1)-ES with the per-step success rule (Theorem 4)."""
    f = qs.gap if f is None else f
    rng = np.random.default_rng(RNG_SEED + seed)
    N = qs.D
    gtol = gap_floor_rel * qs.Y0
    d, sigma = _init(qs, rng, sigma0)
    g = f(d)
    T = {k: [] for k in ("t", "G", "sigma", "rho", "succ", "a", "b")}
    for t in range(iters):
        cand = d + sigma * rng.standard_normal(N)
        gc = f(cand)
        succ = gc <= g
        if succ:
            d, g = cand, gc
            sigma *= a_up
        else:
            sigma *= a_down
        if t % record_every == 0:
            _record(T, qs, t, g, sigma, d, succ)
        if g < gtol:                               # numerical floor reached
            break
    out = {k: np.array(v) for k, v in T.items()}
    out["a_up"], out["a_down"] = a_up, a_down
    out["p_tgt"] = p_target(a_up, a_down)
    return out

