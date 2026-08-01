"""
FULL TWO-DIMENSIONAL PROBLEM
===========================

State  (w, x):   w = log(M/W) >= 0  (drawdown, reflected at 0)
                 x = X/W in (0,1)   (liquid share)

Control u = x*pi*sigma in [0, u_max(x)],  u_max(x) = x*pi_max*sigma.
Write  v = v(x) = (1-x)*sigma_Y.

Diffusion (derived in the notes, both lines verified against the u=0 special
case where X is pure cash):

    noise(dw) = -( u dB + v dB_Y )
    noise(dx) =  (1-x) u dB - x v dB_Y

    a_ww = u^2 + 2 rho u v + v^2                       (= Sigma^2)
    a_xx = (1-x)^2 u^2 - 2 rho x (1-x) u v + x^2 v^2
    a_wx = -[ (1-x) u^2 + rho u v (1-2x) - x v^2 ]

    b_w  = -( u S + v S_Y - Sigma^2/2 )
    b_x  =  u S (1-x) - x v S_Y + delta(w) (1-x) + x Sigma^2 - u^2 - rho u v

Capital calls: rate lambda, and since a call withdraws c*M while W = M e^{-w},

    x  ->  x - c e^{w},        w unchanged.

Distributions: delta(w) = delta0 * exp(-m * w)   (procyclical for m > 0).

NUMERICAL SCHEME
----------------
Kushner-Dupuis locally consistent Markov chain.  The cross term is carried by
diagonal transitions, which requires the discrete diagonal-dominance conditions

    A_ww >= |A_wx|   and   A_xx >= |A_wx|,
    A_ww = a_ww/h_w^2,  A_xx = a_xx/h_x^2,  A_wx = a_wx/(h_w h_x).

Because Cauchy-Schwarz gives a_ww a_xx >= a_wx^2, these CAN always be met by
choosing the grid aspect ratio h_x/h_w = sqrt(a_xx/a_ww) -- but that ratio is
state- and control-dependent, so a single grid cannot satisfy it everywhere.
Where it fails we truncate |a_wx| to the largest admissible value and REPORT the
truncation, so the induced error is measured rather than hidden.

Everything is assembled as a genuine Markov generator (rows sum to zero), so the
same object gives the ergodic HJB (forward) and the stationary law (adjoint),
and the two must agree -- that identity is the main internal check.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from .model2 import P2
except ImportError:
    from model2 import P2


# ---------------------------------------------------------------------------
def coefficients(w, x, u, p: P2, m_procyc=0.0):
    """Drifts and diffusion coefficients at (w, x) under control u."""
    v = (1.0 - x) * p.sigma_Y
    S2 = u ** 2 + 2.0 * p.rho * u * v + v ** 2
    g = u * p.S + v * p.S_Y - 0.5 * S2
    delta = p.delta0 * np.exp(-m_procyc * w)

    b_w = -g
    b_x = (u * p.S * (1.0 - x) - x * v * p.S_Y + delta * (1.0 - x)
           + x * S2 - u ** 2 - p.rho * u * v)

    a_ww = S2
    a_xx = ((1.0 - x) ** 2 * u ** 2
            - 2.0 * p.rho * x * (1.0 - x) * u * v + x ** 2 * v ** 2)
    a_wx = -((1.0 - x) * u ** 2 + p.rho * u * v * (1.0 - 2.0 * x) - x * v ** 2)
    return b_w, b_x, a_ww, a_xx, a_wx, g


class Grid2:
    def __init__(self, w_max, nw, x_lo, x_hi, nx):
        self.w = np.linspace(0.0, w_max, nw)
        self.x = np.linspace(x_lo, x_hi, nx)
        self.hw = self.w[1] - self.w[0]
        self.hx = self.x[1] - self.x[0]
        self.nw, self.nx = nw, nx
        self.n = nw * nx
        self.W, self.X = np.meshgrid(self.w, self.x, indexing="ij")
        self.Wf = self.W.ravel()
        self.Xf = self.X.ravel()

    def idx(self, i, j):
        return i * self.nx + j


def _clip_pairs(i, j, nw, nx):
    """Reflecting: a move that would leave the box is replaced by staying."""
    return np.clip(i, 0, nw - 1), np.clip(j, 0, nx - 1)


def build_generator2(gr: Grid2, u, p: P2, m_procyc=0.0, with_jumps=True,
                     freeze_x=False, report=False):
    """Kushner-Dupuis generator. Returns (A, diagnostics)."""
    nw, nx, hw, hx = gr.nw, gr.nx, gr.hw, gr.hx
    w, x = gr.Wf, gr.Xf
    b_w, b_x, a_ww, a_xx, a_wx, _ = coefficients(w, x, u, p, m_procyc)
    if freeze_x:
        b_x = np.zeros_like(b_x)
        a_xx = np.zeros_like(a_xx)
        a_wx = np.zeros_like(a_wx)

    A_ww = a_ww / hw ** 2
    A_xx = a_xx / hx ** 2
    A_wx = a_wx / (hw * hx)

    cap = np.minimum(A_ww, A_xx)
    over = np.abs(A_wx) > cap
    trunc = np.zeros_like(A_wx)
    if over.any():
        trunc[over] = np.abs(A_wx[over]) - cap[over]
        A_wx = np.sign(A_wx) * np.minimum(np.abs(A_wx), cap)

    half = 0.5 * np.abs(A_wx)
    r_wp = 0.5 * (A_ww - np.abs(A_wx)) + np.maximum(b_w, 0.0) / hw
    r_wm = 0.5 * (A_ww - np.abs(A_wx)) + np.maximum(-b_w, 0.0) / hw
    r_xp = 0.5 * (A_xx - np.abs(A_wx)) + np.maximum(b_x, 0.0) / hx
    r_xm = 0.5 * (A_xx - np.abs(A_wx)) + np.maximum(-b_x, 0.0) / hx
    pos = A_wx >= 0

    ii, jj = np.divmod(np.arange(gr.n), nx)
    rows, cols, vals = [], [], []

    def add(di, dj, rate):
        keep = rate > 0
        if not keep.any():
            return
        i2, j2 = _clip_pairs(ii[keep] + di, jj[keep] + dj, nw, nx)
        rows.append(np.arange(gr.n)[keep])
        cols.append(i2 * nx + j2)
        vals.append(rate[keep])

    add(+1, 0, r_wp); add(-1, 0, r_wm)
    add(0, +1, r_xp); add(0, -1, r_xm)
    add(+1, +1, np.where(pos, half, 0.0)); add(-1, -1, np.where(pos, half, 0.0))
    add(+1, -1, np.where(~pos, half, 0.0)); add(-1, +1, np.where(~pos, half, 0.0))

    total = r_wp + r_wm + r_xp + r_xm + 2.0 * half

    if with_jumps:
        jump = p.c * np.exp(w)
        jt = np.clip(np.round((x - jump - gr.x[0]) / hx).astype(int), 0, nx - 1)
        rows.append(np.arange(gr.n)); cols.append(ii * nx + jt)
        vals.append(np.full(gr.n, p.lam))
        total = total + p.lam

    rows.append(np.arange(gr.n)); cols.append(np.arange(gr.n)); vals.append(-total)
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(gr.n, gr.n)).tocsr()
    diag = dict(
        min_rate=float(min(r_wp.min(), r_wm.min(), r_xp.min(), r_xm.min())),
        frac_truncated=float(over.mean()),
        max_rel_trunc=float((trunc / np.maximum(np.abs(a_wx) / (hw * hx), 1e-300)).max())
        if over.any() else 0.0,
        mean_corr=float(np.mean(np.abs(a_wx) / np.sqrt(np.maximum(a_ww * a_xx, 1e-300)))),
    )
    return (A, diag) if report else A


def solve_ergodic2(gr: Grid2, u, p: P2, f, m_procyc=0.0, **kw):
    A = build_generator2(gr, u, p, m_procyc, **kw)
    n = gr.n
    M = sp.vstack([sp.hstack([A, -np.ones((n, 1))]).tocsr(),
                   sp.csr_matrix((np.array([1.0]), (np.array([0]), np.array([0]))),
                                 shape=(1, n + 1))]).tocsc()
    sol = spla.spsolve(M, np.concatenate([-f, [0.0]]))
    return sol[:n], sol[n]


def stationary2(gr: Grid2, u, p: P2, m_procyc=0.0, **kw):
    A = build_generator2(gr, u, p, m_procyc, **kw).T.tolil()
    n = gr.n
    A[0, :] = 1.0
    rhs = np.zeros(n); rhs[0] = 1.0
    pr = np.maximum(spla.spsolve(A.tocsc(), rhs), 0.0)
    return pr / pr.sum()


def solve_optimal2(p: P2, theta, w_max=None, nw=241, x_lo=0.45, x_hi=0.995,
                   nx=161, n_u=41, m_procyc=0.0, objective="depth",
                   iters=60, verbose=False, **kw):
    """
    Howard iteration for
        min_u { L^u V } + f(w) = lambda,
    f = (w-theta)^+ (depth) or 1{w>theta} (frequency).
    """
    if w_max is None:
        w_max = theta + 2.5
    gr = Grid2(w_max, nw, x_lo, x_hi, nx)
    u_cap = gr.Xf * p.pi_max * p.sigma
    frac = np.linspace(0.0, 1.0, n_u)
    f = (np.maximum(gr.Wf - theta, 0.0) if objective == "depth"
         else (gr.Wf > theta).astype(float))

    u = np.zeros(gr.n)
    lam_prev = np.inf
    for it in range(iters):
        V, lam = solve_ergodic2(gr, u, p, f, m_procyc, **kw)
        Vg = V.reshape(nw, nx)
        best = np.full(gr.n, np.inf)
        u_new = np.zeros(gr.n)
        for fr in frac:
            uu = fr * u_cap
            A = build_generator2(gr, uu, p, m_procyc, **kw)
            q = A @ V
            better = q < best - 1e-15
            best = np.where(better, q, best)
            u_new = np.where(better, uu, u_new)
        chg = float(np.max(np.abs(u_new - u)))
        u = u_new
        if verbose:
            print(f"   it {it:3d}  lam={lam:.8f}  |du|={chg:.2e}")
        if chg < 1e-12 or abs(lam - lam_prev) < 1e-14:
            break
        lam_prev = lam
    V, lam = solve_ergodic2(gr, u, p, f, m_procyc, **kw)
    pr = stationary2(gr, u, p, m_procyc, **kw)
    _, diag = build_generator2(gr, u, p, m_procyc, report=True, **kw)
    return dict(grid=gr, u=u, V=V, lam=lam, p_stat=pr, diag=diag,
                consistency=float(lam - (pr * f).sum()),
                P_breach=float(pr[gr.Wf > theta].sum()),
                E_depth=float((pr * np.maximum(gr.Wf - theta, 0.0)).sum()),
                mean_x=float((pr * gr.Xf).sum()),
                edge_mass_x=float(pr[(gr.Xf <= gr.x[1]) | (gr.Xf >= gr.x[-2])].sum()),
                edge_mass_w=float(pr[gr.Wf >= gr.w[-2]].sum()))
