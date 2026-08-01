"""
The admissible policy class and its closed-form growth / breach frontier.

WHY THE POLICY CLASS IS NOT AN ASSUMPTION
-----------------------------------------
Requiring that the CONTINUOUS part of wealth never breach a floor F = (1-d_i)M
pins the policy down: admissibility forces the risky exposure to vanish at least
linearly at F, and among all such policies the growth-maximal one is exactly the
Grossman-Zhou rule against F (Grossman-Zhou 1993; Cvitanic-Karatzas 1995).  So
the only remaining decision is the single number d_i -- the INTERNAL drawdown
budget, which need not equal the mandate budget d.

Capital calls are the one channel that can still breach the mandate.  When a call
lands the state below the mandate floor the mandate is breached and the office
re-bases the high-water mark to the post-call value (z -> 1): this is the
observed institutional response, and it makes the controlled process
regenerative, hence ergodic.

CLOSED-FORM FRONTIER (for d_i <= d, so that the diffusion alone never breaches)
------------------------------------------------------------------------------
    growth          g(d_i) = d_i * g_Kelly
    breach hazard   h(d_i) = lambda * (1 - (d - c)/d_i),      d_i >= d - c
                           = 0                                otherwise

eliminating d_i,

    g(h) = (d - c) * g_Kelly / (1 - h/lambda)

so that at h -> 0 the attainable growth is (d-c)*g_Kelly, i.e. the commitment
programme costs exactly the fraction c/d of drawdown-constrained growth.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from .model import Params
except ImportError:
    from model import Params
try:
    from .solver import Grid, build_generator, stationary
except ImportError:
    from solver import Grid, build_generator, stationary


def regen_chain(p: Params, d_int: float, n_per_call: int = 120):
    """
    Markov chain for the GZ(d_int) rule with mandate re-basing.

    Domain z in (1-d_int, 1].  A call moves z -> z-c; if that lands below the
    MANDATE floor alpha = 1-d it is a breach and the state regenerates at z = 1.
    (If d_int < d the diffusion alone can never breach, so calls are the only
    channel -- which is the whole point.)
    """
    q = Params(**{**p.__dict__})
    q.z_min = 1.0 - d_int
    q.lam = 0.0                      # jumps are added explicitly below
    q.lam_slope = 0.0
    grid = Grid(q, n_per_call, staggered=True)
    z = grid.z
    pi = np.clip(p.pi_kelly * (z - (1.0 - d_int)) / z, 0.0, p.pi_max)

    A0 = build_generator(grid, pi)                    # diffusion only
    n = grid.size
    lam = p.lam_of(z)
    zpost = z - p.c
    breach = zpost < p.alpha - 1e-12
    tgt = np.where(breach, n - 1, np.maximum(np.arange(n) - grid.K, 0))
    J = sp.coo_matrix((lam, (np.arange(n), tgt)), shape=(n, n))
    A = (A0 + J - sp.diags(lam)).tocsr()
    return grid, pi, A, lam, breach


def regen_metrics(p: Params, d_int: float, n_per_call: int = 120):
    grid, pi, A, lam, breach = regen_chain(p, d_int, n_per_call)
    n = grid.size
    B = A.T.tolil(); B[0, :] = 1.0
    rhs = np.zeros(n); rhs[0] = 1.0
    pr = np.maximum(spla.spsolve(B.tocsc(), rhs), 0.0)
    pr = pr / pr.sum()
    growth = float((pr * (pi * p.theta - 0.5 * pi ** 2 * p.sigma ** 2)).sum())
    return dict(d_int=d_int,
                growth=growth,
                growth_analytic=d_int * p.g_kelly,
                breach_rate=float((pr * lam * breach).sum()),
                breach_analytic=p.lam * max(0.0, 1.0 - (p.d - p.c) / d_int),
                E_D=float((pr * (1.0 - grid.z)).sum()),
                mean_pi=float((pr * pi).sum()),
                p_stat=pr, z=grid.z, pi=pi)


def frontier_analytic(p: Params, h):
    """g(h) = (d-c)*g_Kelly / (1 - h/lambda)."""
    h = np.asarray(h, dtype=float)
    out = (p.d - p.c) * p.g_kelly / (1.0 - h / p.lam)
    return np.minimum(out, p.d * p.g_kelly)


# ---------------------------------------------------------------- Monte Carlo
def simulate(p: Params, d_int: float, n_paths=20000, years=50.0, dt=1 / 2520,
             seed=0):
    """Independent path-wise check of growth rate, breach rate and E[D]."""
    rng = np.random.default_rng(seed)
    n_steps = int(years / dt)
    z = np.ones(n_paths)
    logX = np.zeros(n_paths)
    n_breach = np.zeros(n_paths)
    sum_D = np.zeros(n_paths)
    a_int = 1.0 - d_int
    sq = np.sqrt(dt)
    call_p = 1.0 - np.exp(-p.lam * dt)
    for _ in range(n_steps):
        pi = np.clip(p.pi_kelly * (z - a_int) / z, 0.0, p.pi_max)
        dW = rng.standard_normal(n_paths) * sq
        logX += (pi * p.theta - 0.5 * pi ** 2 * p.sigma ** 2) * dt + pi * p.sigma * dW
        z = z * np.exp((pi * p.theta - 0.5 * pi ** 2 * p.sigma ** 2) * dt
                       + pi * p.sigma * dW)
        z = np.minimum(z, 1.0)                      # reflect at the running max
        z = np.maximum(z, a_int + 1e-12)
        hit = rng.random(n_paths) < call_p
        if hit.any():
            zn = z[hit] - p.c
            br = zn < p.alpha - 1e-12
            n_breach[hit] += br
            zn = np.where(br, 1.0, np.maximum(zn, a_int + 1e-12))
            z[hit] = zn
        sum_D += (1.0 - z) * dt
    return dict(growth=float(np.mean(logX) / years),
                growth_se=float(np.std(logX / years) / np.sqrt(n_paths)),
                breach_rate=float(np.mean(n_breach) / years),
                breach_se=float(np.std(n_breach / years) / np.sqrt(n_paths)),
                E_D=float(np.mean(sum_D) / years))
