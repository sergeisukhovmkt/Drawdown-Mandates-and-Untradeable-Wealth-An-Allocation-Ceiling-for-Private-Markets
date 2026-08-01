"""
MONOTONE WIDE-STENCIL SCHEME FOR THE COUPLED PROBLEM
====================================================

Why the obvious scheme fails
----------------------------
In (w, x) the diffusion of the coupled system is NEARLY DEGENERATE: at u = 0 the
liquid book is pure cash, so both the total portfolio and the liquid share are
driven by the single Brownian motion of the private sleeve and

        corr(dw, dx) = 1     exactly.

A Kushner-Dupuis chain then needs A_ww = A_xx exactly, i.e. a grid aspect ratio
h_x/h_w = x, which varies across the state space.  Measured on a 241 x 161 grid:
80% of nodes violate diagonal dominance, with up to 78% of the cross-covariance
truncated.  The scheme is unusable, and this is structural, not a mesh artefact.

The coordinate that fixes it
----------------------------
Use xi = log x.  Since dx = x dw in the degenerate component, d(xi) = dw there,
so the degenerate noise points along the direction (1, 1) -- the grid diagonal --
for EVERY x.  With h_xi = h_w it is represented exactly, with zero truncation
(verified: a_ww = a_xixi = |a_w,xi| identically at u = 0).

What remains
------------
Splitting dB_Y = rho dB + sqrt(1-rho^2) dB' gives two noise vectors

    c1 = ( -(u + rho v),  ((1-x)/x) u - rho v )      (the dB component)
    c2 = -v sqrt(1-rho^2) * ( 1, 1 )                 (the dB' component)

c2 is exactly diagonal.  c1 rotates from the diagonal (at u = 0) to nearly
horizontal (at u = u_max), so it needs a WIDE STENCIL.  We decompose the target
diffusion matrix, in grid units, as a NON-NEGATIVE combination of outer products
of integer grid directions,

    A  =  sum_k  beta_k  d_k d_k^T ,   beta_k >= 0,  d_k in D,

solved by non-negative least squares.  Non-negativity makes the resulting chain
monotone by construction; the NNLS residual is reported so the consistency error
is measured rather than assumed.

The decomposition depends only on (x, u) -- not on w -- so it is precomputed on a
table and looked up, which is what makes this affordable.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import nnls

try:
    from .model2 import P2
except ImportError:
    from model2 import P2


# integer grid directions, primitive, up to sign
DIRECTIONS = np.array([
    (1, 0), (0, 1), (1, 1), (1, -1),
    (2, 1), (1, 2), (2, -1), (1, -2),
    (3, 1), (1, 3), (3, -1), (1, -3),
    (3, 2), (2, 3), (3, -2), (2, -3),
], dtype=int)


def _design_matrix():
    """Columns are (d1^2, d2^2, d1*d2) for each direction."""
    d = DIRECTIONS.astype(float)
    return np.vstack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 0] * d[:, 1]]).T  # (K,3)


_DESIGN = _design_matrix()


def diffusion_xi(x, u, p: P2):
    """Diffusion matrix in (w, xi = log x) coordinates."""
    v = (1.0 - x) * p.sigma_Y
    s = np.sqrt(max(1.0 - p.rho ** 2, 0.0))
    q = (1.0 - x) / x * u
    c1 = np.array([-(u + p.rho * v), q - p.rho * v])
    c2 = -v * s * np.array([1.0, 1.0])
    A = np.outer(c1, c1) + np.outer(c2, c2)
    return A


def antidiffusion(A, b_w, b_xi, h):
    """
    First-order upwinding of the drift injects numerical diffusion of size
    |b| h / 2 along each axis.  Subtract it from the physical diffusion BEFORE
    decomposing, so the scheme is second-order accurate in the drift while the
    stencil weights stay non-negative.  A PSD safeguard keeps the corrected
    matrix a valid covariance: we subtract only as much as the smallest
    eigenvalue allows.
    """
    corr = np.diag([abs(b_w) * h / 2.0, abs(b_xi) * h / 2.0])
    Ac = A - corr
    ev = np.linalg.eigvalsh(Ac)
    if ev.min() >= 0:
        return Ac, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):                       # largest admissible fraction
        mid = 0.5 * (lo + hi)
        if np.linalg.eigvalsh(A - mid * corr).min() >= 0:
            lo = mid
        else:
            hi = mid
    return A - lo * corr, lo


def decompose(A, h):
    """
    A (2x2 PSD, physical units) -> non-negative weights on DIRECTIONS such that
    sum_k beta_k d_k d_k^T  approximates  A / h^2  (square grid, h_w = h_xi = h).
    Returns (beta, relative residual).
    """
    target = np.array([A[0, 0], A[1, 1], A[0, 1]]) / h ** 2
    # weight the cross entry twice: the Frobenius norm counts it twice
    Wt = np.array([1.0, 1.0, np.sqrt(2.0)])
    beta, res = nnls(_DESIGN.T * Wt[:, None], target * Wt)
    scale = np.linalg.norm(target * Wt)
    return beta, float(res / scale) if scale > 0 else 0.0


def build_table(xs, fracs, p: P2, h, ws=None, m_procyc=0.0, anti=True):
    """Stencil weights on an (x, u-fraction[, w]) table."""
    K = len(DIRECTIONS)
    ws = np.array([0.0]) if ws is None else np.asarray(ws)
    B = np.zeros((len(ws), len(xs), len(fracs), K))
    R = np.zeros((len(ws), len(xs), len(fracs)))
    F = np.ones((len(ws), len(xs), len(fracs)))
    for iw, wv in enumerate(ws):
        for i, x in enumerate(xs):
            umax = x * p.pi_max * p.sigma
            for j, fr in enumerate(fracs):
                u = fr * umax
                A = diffusion_xi(x, u, p)
                if anti:
                    bw, bxi = drifts_xi(wv, x, u, p, m_procyc)
                    A, F[iw, i, j] = antidiffusion(A, bw, bxi, h)
                B[iw, i, j], R[iw, i, j] = decompose(A, h)
    return B, R, F


# ---------------------------------------------------------------------------
def drifts_xi(w, x, u, p: P2, m_procyc=0.0):
    """Drifts of (w, xi) -- xi drift includes the Ito correction from x -> log x."""
    v = (1.0 - x) * p.sigma_Y
    S2 = u ** 2 + 2.0 * p.rho * u * v + v ** 2
    g = u * p.S + v * p.S_Y - 0.5 * S2
    delta = p.delta0 * np.exp(-m_procyc * w)
    b_x = (u * p.S * (1.0 - x) - x * v * p.S_Y + delta * (1.0 - x)
           + x * S2 - u ** 2 - p.rho * u * v)
    a_xx = ((1.0 - x) ** 2 * u ** 2
            - 2.0 * p.rho * x * (1.0 - x) * u * v + x ** 2 * v ** 2)
    b_xi = b_x / x - 0.5 * a_xx / x ** 2
    return -g, b_xi


class GridXi:
    def __init__(self, w_max, x_lo, x_hi, h):
        self.w = np.arange(0.0, w_max + 0.5 * h, h)
        self.xi = np.arange(np.log(x_lo), np.log(x_hi) + 0.5 * h, h)
        self.h = h
        self.nw, self.nx = len(self.w), len(self.xi)
        self.n = self.nw * self.nx
        W, XI = np.meshgrid(self.w, self.xi, indexing="ij")
        self.Wf, self.XIf = W.ravel(), XI.ravel()
        self.Xf = np.exp(self.XIf)
        self.ii, self.jj = np.divmod(np.arange(self.n), self.nx)


def build_generator_xi(gr: GridXi, ufrac, p: P2, table, xs, fracs,
                       m_procyc=0.0, with_jumps=True):
    """Monotone generator; ufrac in [0,1] per node (u = ufrac * u_max(x))."""
    h, nw, nx, n = gr.h, gr.nw, gr.nx, gr.n
    x, w = gr.Xf, gr.Wf
    u = ufrac * x * p.pi_max * p.sigma
    b_w, b_xi = drifts_xi(w, x, u, p, m_procyc)

    nxt, nuf = len(xs), len(fracs)
    ix = np.clip(np.round((x - xs[0]) / (xs[-1] - xs[0]) * (nxt - 1)).astype(int), 0, nxt - 1)
    jf = np.clip(np.round(ufrac * (nuf - 1)).astype(int), 0, nuf - 1)
    iw = np.clip(np.round(gr.Wf / (gr.w[-1] / max(table.shape[0]-1,1))).astype(int),
                 0, table.shape[0]-1) if table.shape[0] > 1 else np.zeros(n, dtype=int)
    beta = table[iw, ix, jf]

    rows, cols, vals = [], [], []
    total = np.zeros(n)

    def add(di, dj, rate):
        keep = rate > 0
        if not keep.any():
            return
        i2 = np.clip(gr.ii[keep] + di, 0, nw - 1)
        j2 = np.clip(gr.jj[keep] + dj, 0, nx - 1)
        rows.append(np.arange(n)[keep]); cols.append(i2 * nx + j2)
        vals.append(rate[keep])

    for k, (dw_, dx_) in enumerate(DIRECTIONS):
        r = 0.5 * beta[:, k]
        add(int(dw_), int(dx_), r)
        add(-int(dw_), -int(dx_), r)
        total += beta[:, k]

    add(1, 0, np.maximum(b_w, 0.0) / h);  total += np.maximum(b_w, 0.0) / h
    add(-1, 0, np.maximum(-b_w, 0.0) / h); total += np.maximum(-b_w, 0.0) / h
    add(0, 1, np.maximum(b_xi, 0.0) / h);  total += np.maximum(b_xi, 0.0) / h
    add(0, -1, np.maximum(-b_xi, 0.0) / h); total += np.maximum(-b_xi, 0.0) / h

    if with_jumps:
        # A call moves xi by -log(x/(x - c e^w)), typically SMALLER than h, so a
        # nearest-node rule would round it to zero and silently delete the calls.
        # Split the rate between the two bracketing nodes: this reproduces the
        # landing point exactly and keeps all rates non-negative (monotone).
        xnew = np.maximum(x - p.c * np.exp(w), np.exp(gr.xi[0]))
        t = (np.log(xnew) - gr.xi[0]) / h
        t = np.clip(t, 0.0, nx - 1.0)
        j0 = np.floor(t).astype(int); fr_ = t - j0
        j1 = np.minimum(j0 + 1, nx - 1)
        rows.append(np.arange(n)); cols.append(gr.ii * nx + j0)
        vals.append(p.lam * (1.0 - fr_))
        rows.append(np.arange(n)); cols.append(gr.ii * nx + j1)
        vals.append(p.lam * fr_)
        total += p.lam

    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(-total)
    return sp.coo_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def _ergodic(A, f):
    n = A.shape[0]
    M = sp.vstack([sp.hstack([A, -np.ones((n, 1))]).tocsr(),
                   sp.csr_matrix((np.array([1.0]), (np.array([0]), np.array([0]))),
                                 shape=(1, n + 1))]).tocsc()
    s = spla.spsolve(M, np.concatenate([-f, [0.0]]))
    return s[:n], s[n]


def _stationary(A):
    n = A.shape[0]
    B = A.T.tolil(); B[0, :] = 1.0
    rhs = np.zeros(n); rhs[0] = 1.0
    pr = np.maximum(spla.spsolve(B.tocsc(), rhs), 0.0)
    return pr / pr.sum()


def solve2d(p: P2, theta, h=0.02, w_max=None, x_lo=0.45, x_hi=0.995,
            n_u=21, n_xtab=61, m_procyc=0.0, objective="depth", iters=40,
            with_jumps=True, verbose=False):
    if w_max is None:
        w_max = theta + 1.6
    gr = GridXi(w_max, x_lo, x_hi, h)
    xs = np.linspace(x_lo, x_hi, n_xtab)
    fracs = np.linspace(0.0, 1.0, n_u)
    ws_tab = np.linspace(0.0, gr.w[-1], 9)
    table, resid, _ = build_table(xs, fracs, p, h, ws_tab, m_procyc)

    f = (np.maximum(gr.Wf - theta, 0.0) if objective == "depth"
         else (gr.Wf > theta).astype(float))
    uf = np.zeros(gr.n)
    lam_prev = np.inf
    for it in range(iters):
        A = build_generator_xi(gr, uf, p, table, xs, fracs, m_procyc, with_jumps)
        V, lam = _ergodic(A, f)
        best = np.full(gr.n, np.inf); uf_new = np.zeros(gr.n)
        for fr in fracs:
            Ak = build_generator_xi(gr, np.full(gr.n, fr), p, table, xs, fracs,
                                    m_procyc, with_jumps)
            q = Ak @ V
            better = q < best - 1e-15
            best = np.where(better, q, best); uf_new = np.where(better, fr, uf_new)
        chg = float(np.max(np.abs(uf_new - uf))); uf = uf_new
        if verbose:
            print(f"   it {it:3d} lam={lam:.8f} |du|={chg:.2e}")
        if chg < 1e-12 or abs(lam - lam_prev) < 1e-14:
            break
        lam_prev = lam
    A = build_generator_xi(gr, uf, p, table, xs, fracs, m_procyc, with_jumps)
    V, lam = _ergodic(A, f)
    pr = _stationary(A)
    return dict(grid=gr, ufrac=uf, lam=lam, p_stat=pr,
                nnls_resid_max=float(resid.max()), nnls_resid_mean=float(resid.mean()),
                consistency=float(lam - (pr * f).sum()),
                P_breach=float(pr[gr.Wf > theta].sum()),
                E_depth=float((pr * np.maximum(gr.Wf - theta, 0.0)).sum()),
                mean_x=float((pr * gr.Xf).sum()),
                edge_x=float(pr[(gr.XIf <= gr.xi[1]) | (gr.XIf >= gr.xi[-2])].sum()),
                edge_w=float(pr[gr.Wf >= gr.w[-2]].sum()))
