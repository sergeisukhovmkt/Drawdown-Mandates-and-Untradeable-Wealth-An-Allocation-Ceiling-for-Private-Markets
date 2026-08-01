"""
Finite-difference machinery for the ergodic control problem with a Poisson
liability overlay.

Everything is built from ONE object: a genuine Markov-chain generator matrix A
(rows sum to zero) on a uniform grid in z.  The same A is used

  * forward, to solve the ergodic HJB   A u + f = g * 1,   u(1) = 0
  * adjoint, to solve for the stationary density   A^T p = 0

so growth rates, breach rates and time-in-breach are all mutually consistent.

Grid: z_i = z_min + i*dz, i = 0..N, with dz chosen so that c / dz is an integer
K.  A capital call therefore maps grid point i to grid point i-K exactly -- no
interpolation error in the non-local term.

Boundaries:
  z = 1      reflecting (running maximum ratchets up)
  z = z_min  reflecting (artificial; stationary mass there is reported and must
             be negligible for the result to be meaningful)
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from .model import Params
except ImportError:
    from model import Params


class Grid:
    def __init__(self, p: Params, n_per_call: int = 60, staggered: bool = False):
        """staggered=True places nodes at z_min + (i+1/2)*dz, so that no node
        sits exactly on a degenerate barrier where pi vanishes (which would make
        the discrete chain absorbing).  Used for the hard-barrier GZ baseline."""
        self.p = p
        K = int(n_per_call)
        dz = p.c / K
        self.staggered = staggered
        if staggered:
            n_int = int(round((1.0 - p.z_min) / dz)) - 1
            self.z = p.z_min + dz * (np.arange(n_int + 1) + 0.5)
        else:
            n_int = int(round((1.0 - p.z_min) / dz))
            self.z = p.z_min + dz * np.arange(n_int + 1)
            self.z[-1] = 1.0
        self.dz = dz
        self.K = K
        self.N = n_int                      # indices 0..N
        self.jump_idx = np.maximum(np.arange(n_int + 1) - K, 0)
        self.z_post = self.z[self.jump_idx]
        self.lam = p.lam_of(self.z)
        self.below = self.z < p.alpha - 1e-12
        self.exceed = np.maximum(p.alpha - self.z, 0.0)      # (D - d)^+

    @property
    def size(self):
        return self.N + 1


def build_generator(grid: Grid, pi: np.ndarray):
    """Markov generator for the controlled z-process under feedback pi(z)."""
    p, dz, n = grid.p, grid.dz, grid.size
    z = grid.z
    b = z * pi * p.theta                      # drift  (>= 0 since pi >= 0)
    v = (z * pi * p.sigma) ** 2               # local variance

    up = b / dz + 0.5 * v / dz ** 2
    dn = 0.5 * v / dz ** 2

    # reflecting boundaries: forbid leaving the domain, fold the coefficient back
    up_b = up.copy()
    dn_b = dn.copy()
    up_b[-1] = 0.0                 # z = 1: reflecting (the peak ratchets up)
    dn_b[0] = 0.0                  # z = z_min: reflecting (no move below the domain)
    if p.R_reset > 0.0:
        up_b[0] = 0.0              # restructuring replaces ordinary diffusion here
    # else: z_min behaves as a plain reflecting boundary, matching the
    # classical Grossman-Zhou domain (this is the R_reset = 0 default case)

    rows, cols, vals = [], [], []
    idx = np.arange(n)

    rows.append(idx[:-1]); cols.append(idx[:-1] + 1); vals.append(up_b[:-1])
    rows.append(idx[1:]);  cols.append(idx[1:] - 1);  vals.append(dn_b[1:])
    diag = -(up_b + dn_b)

    # non-local jump term (capital calls)
    lam = grid.lam.copy()
    lam[0] = 0.0
    rows.append(idx); cols.append(grid.jump_idx); vals.append(lam)
    diag = diag - lam

    # forced restructuring at z_min: reset to a fresh high-water mark
    R = p.R_reset
    rows.append(np.array([0])); cols.append(np.array([n - 1])); vals.append(np.array([R]))
    diag[0] -= R

    rows.append(idx); cols.append(idx); vals.append(diag)

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()
    return A


def running_reward(grid: Grid, pi: np.ndarray):
    p = grid.p
    f = pi * p.theta - 0.5 * pi ** 2 * p.sigma ** 2
    f[0] = -p.Lam_ruin * p.R_reset      # cost of the forced restructuring
    if p.count_transfer:
        f = f + grid.lam * np.log(grid.z_post / grid.z)
    if p.kappa != 0.0:
        f = f - p.kappa * grid.exceed
    return f


def solve_ergodic(grid: Grid, pi: np.ndarray):
    """Solve A u + f = g*1 with normalisation u(z=1) = 0.  Returns (u, g)."""
    n = grid.size
    A = build_generator(grid, pi)
    f = running_reward(grid, pi)

    # unknowns [u_0 .. u_N, g]
    top = sp.hstack([A, -np.ones((n, 1))]).tocsr()
    bottom = sp.csr_matrix(
        (np.array([1.0]), (np.array([0]), np.array([n - 1]))), shape=(1, n + 1)
    )
    M = sp.vstack([top, bottom]).tocsc()
    rhs = np.concatenate([-f, [0.0]])
    sol = spla.spsolve(M, rhs)
    return sol[:n], sol[n]


def bellman_maximise(grid: Grid, u: np.ndarray, n_pi: int = 801):
    """
    Node-wise maximisation of  f(pi) + (A^pi u)  over pi in [0, pi_max],
    performed directly on the discretised operator (guarantees monotone policy
    improvement rather than relying on noisy finite-difference derivatives).
    """
    p, dz = grid.p, grid.dz
    z = grid.z
    n = grid.size
    pis = np.linspace(p.pi_floor, p.pi_max, n_pi)[None, :]

    up_nb = np.roll(u, -1); up_nb[-1] = u[-1]      # reflecting at z = 1
    dn_nb = np.roll(u, 1);  dn_nb[0] = u[0]        # reflecting at z_min
    du_up = (up_nb - u)[:, None]
    du_dn = (dn_nb - u)[:, None]

    b = (z[:, None] * pis) * p.theta
    v = (z[:, None] * pis * p.sigma) ** 2
    coef_up = b / dz + 0.5 * v / dz ** 2
    coef_dn = 0.5 * v / dz ** 2
    coef_up[-1, :] = 0.0
    coef_up[0, :] = 0.0
    coef_dn[0, :] = 0.0

    reward = pis * p.theta - 0.5 * pis ** 2 * p.sigma ** 2
    Q = reward + coef_up * du_up + coef_dn * du_dn      # kappa term is pi-free
    j = np.argmax(Q, axis=1)
    return pis[0, j]


def solve_optimal(p: Params, n_per_call: int = 60, n_pi: int = 801,
                  max_iter: int = 400, tol: float = 1e-12, verbose: bool = False,
                  staggered: bool = False):
    """Howard policy iteration for the ergodic HJB."""
    grid = Grid(p, n_per_call, staggered)
    # start from a strictly positive, ergodic policy (a degenerate start would
    # make the chain reducible and the ergodic system singular)
    pi = np.full(grid.size, min(0.3, p.pi_max))
    g_prev = -np.inf
    for it in range(max_iter):
        u, g = solve_ergodic(grid, pi)
        pi_new = bellman_maximise(grid, u, n_pi)
        change = np.max(np.abs(pi_new - pi))
        pi = pi_new
        if verbose:
            print(f"  iter {it:3d}  g={g:.10f}  |dpi|={change:.2e}")
        if change < 1e-10 or abs(g - g_prev) < tol:
            g_prev = g
            break
        g_prev = g
    u, g = solve_ergodic(grid, pi)
    return dict(grid=grid, pi=pi, u=u, g=g, iters=it + 1)


# ----------------------------------------------------------------------------
# Stationary law and mandate diagnostics
# ----------------------------------------------------------------------------

def stationary(grid: Grid, pi: np.ndarray):
    """Stationary probability vector of the controlled chain (sums to 1)."""
    A = build_generator(grid, pi).T.tolil()
    n = grid.size
    A[0, :] = 1.0                      # replace one balance equation by mass 1
    rhs = np.zeros(n)
    rhs[0] = 1.0
    pvec = spla.spsolve(A.tocsc(), rhs)
    pvec = np.maximum(np.asarray(pvec).ravel(), 0.0)
    s = pvec.sum()
    return pvec / s if s > 0 else pvec


def diagnostics(grid: Grid, pi: np.ndarray, u=None, g=None):
    """All mandate diagnostics, computed from the stationary law of the SAME
    generator used for the ergodic solve (so J and sum(p*f) must agree)."""
    p = grid.p
    pr = stationary(grid, pi)
    breach_zone = (grid.z >= p.alpha - 1e-12) & (grid.z - p.c < p.alpha - 1e-12)
    rw = pi * p.theta - 0.5 * pi ** 2 * p.sigma ** 2
    rw[0] = 0.0
    gross = float((pr * rw).sum()) - float(pr[0] * p.R_reset) * p.Lam_ruin
    if p.count_transfer:
        gross += float((pr * grid.lam * np.log(grid.z_post / grid.z)).sum())
    tib = float(pr[grid.below].sum())
    return dict(
        p_stationary=pr,
        growth_gross=gross,
        objective=g,
        residual=None if g is None else float(
            g - (gross - p.kappa * float((pr * grid.exceed).sum()))),
        time_in_breach=tib,
        exceedance=float((pr * grid.exceed).sum()),
        breach_rate=float((pr * grid.lam * breach_zone).sum()),
        mass_at_floor=float(pr[:max(1, grid.K)].sum()),
        mean_pi=float((pr * pi).sum()),
        restructure_rate=float(pr[0] * p.R_reset),
        pi_at_peak=float(pi[-1]),
        E_D=float((pr * (1.0 - grid.z)).sum()),
    )


def evaluate_policy(p: Params, pi_fn, n_per_call: int = 60, staggered: bool = False):
    """Growth rate and mandate diagnostics for an arbitrary feedback rule."""
    grid = Grid(p, n_per_call, staggered)
    pi = np.clip(np.asarray(pi_fn(grid.z), dtype=float), 0.0, p.pi_max)
    u, g = solve_ergodic(grid, pi)
    out = diagnostics(grid, pi, u, g)
    out.update(grid=grid, pi=pi, u=u, g=g)
    return out


def mean_time_to_breach(p: Params, pi_fn, n_per_call: int = 60):
    """
    Expected time until the mandate is first breached by a capital call, for a
    policy operating on the hard-barrier domain [alpha, 1], averaged over the
    jump-free stationary law of that policy.  Returns (E[tau], hazard = 1/E[tau]).
    """
    q = Params(**{**p.__dict__})
    q.z_min = p.alpha
    grid = Grid(q, n_per_call, staggered=True)
    z = grid.z
    pi = np.clip(np.asarray(pi_fn(z), dtype=float), 0.0, p.pi_max)

    # generator WITHOUT jumps, reflecting at both ends (state-constrained domain)
    q0 = Params(**{**q.__dict__}); q0.lam = 0.0; q0.lam_slope = 0.0
    g0 = Grid(q0, n_per_call, staggered=True)
    A0 = build_generator(g0, pi)

    survive = (z - p.c) >= p.alpha - 1e-12
    n = grid.size
    tgt = np.maximum(np.arange(n) - grid.K, 0)
    lam = grid.lam
    J = sp.coo_matrix((lam * survive, (np.arange(n), tgt)), shape=(n, n))
    A = (A0 + J - sp.diags(lam)).tocsc()
    tau = spla.spsolve(A, -np.ones(n))

    nu = stationary(g0, pi)
    Etau = float((nu * tau).sum())
    return Etau, 1.0 / Etau
