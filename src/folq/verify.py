"""
Is eta* a genuine ceiling, or only a bound on the tail DECAY RATE?

Setting.  w = log(M/W) >= 0, reflected at 0.  Under an adapted control
u_t in [0, u_max],

    dw = -g(u) dt - Sigma(u) dZ + dL,
    g(u) = uS + vS_Y - (1/2)Sigma^2(u),   Sigma^2(u) = u^2 + 2 rho u v + v^2.

For a CONSTANT u the stationary law is Exp(eta(u)) with eta = 2g/Sigma^2, so
P(D>d) = exp(-eta*theta), theta = -log(1-d), minimised by u = argmax eta.

The open question is whether a STATE-DEPENDENT feedback can do better.  It might:
the stationary density is p(w) proportional to Sigma^{-2}(w) exp(-int_0^w eta),
so raising volatility above the threshold lowers the density there (the process
crosses fast regions quickly) even though it lowers eta.  The two effects pull
in opposite directions and only the true optimum settles it.

So we solve the ergodic control problem directly:

    min_u { -g(u) V'(w) + (1/2) Sigma^2(u) V''(w) } + 1{w > theta} = lambda,
    V'(0) = 0,   V'(W_max) = 0,

whose value lambda is EXACTLY the minimum attainable stationary breach
probability over all Markov feedbacks.  Compare lambda against exp(-eta* theta).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from .model2 import P2, growth, variance, u_star
except ImportError:
    from model2 import P2, growth, variance, u_star


class WGrid:
    def __init__(self, w_max, n):
        self.w = np.linspace(0.0, w_max, n)
        self.dw = self.w[1] - self.w[0]
        self.n = n


def gen_and_reward(gr: WGrid, u, v, p: P2, theta, drain=0.0):
    g = u * p.S + v * p.S_Y - 0.5 * variance(u, v, p.rho) - drain
    S2 = variance(u, v, p.rho)
    b = -g                                   # drift of w
    dw, n = gr.dw, gr.n
    up = np.maximum(b, 0.0) / dw + 0.5 * S2 / dw ** 2
    dn = np.maximum(-b, 0.0) / dw + 0.5 * S2 / dw ** 2
    up[-1] = 0.0
    dn[0] = 0.0
    idx = np.arange(n)
    rows = [idx[:-1], idx[1:], idx]
    cols = [idx[:-1] + 1, idx[1:] - 1, idx]
    vals = [up[:-1], dn[1:], -(up + dn)]
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    f = (gr.w > theta).astype(float)
    return A, f


def solve_ergodic_w(gr: WGrid, u, v, p: P2, theta, drain=0.0):
    A, f = gen_and_reward(gr, u, v, p, theta, drain)
    n = gr.n
    M = sp.vstack([sp.hstack([A, -np.ones((n, 1))]).tocsr(),
                   sp.csr_matrix((np.array([1.0]), (np.array([0]), np.array([0]))),
                                 shape=(1, n + 1))]).tocsc()
    sol = spla.spsolve(M, np.concatenate([-f, [0.0]]))
    return sol[:n], sol[n]


def minimise_breach(p: P2, v, theta, u_max, w_max=None, n=6001, n_u=601,
                    drain=0.0, iters=300):
    """Ergodic control: minimum attainable stationary P(w > theta)."""
    us = np.linspace(0.0, u_max, n_u)
    eta_grid = 2.0 * (us * p.S + v * p.S_Y - 0.5 * variance(us, v, p.rho)
                      - drain) / variance(us, v, p.rho)
    e_star = float(np.max(eta_grid))
    if w_max is None:
        w_max = theta + 25.0 / max(e_star, 0.2)
    gr = WGrid(w_max, n)
    u = np.full(gr.n, float(us[int(np.argmax(eta_grid))]))
    lam_prev = np.inf
    for it in range(iters):
        V, lam = solve_ergodic_w(gr, u, v, p, theta, drain)
        Vp = np.roll(V, -1); Vp[-1] = V[-1]
        Vm = np.roll(V, 1);  Vm[0] = V[0]
        dU = (Vp - V)[:, None]
        dD = (Vm - V)[:, None]
        gg = us[None, :] * p.S + v * p.S_Y - 0.5 * variance(us, v, p.rho)[None, :] - drain
        S2 = variance(us, v, p.rho)[None, :]
        b = -gg
        up = np.maximum(b, 0.0) / gr.dw + 0.5 * S2 / gr.dw ** 2
        dn = np.maximum(-b, 0.0) / gr.dw + 0.5 * S2 / gr.dw ** 2
        up = np.repeat(up, gr.n, axis=0) if up.shape[0] == 1 else up
        dn = np.repeat(dn, gr.n, axis=0) if dn.shape[0] == 1 else dn
        up = up.copy(); dn = dn.copy()
        up[-1, :] = 0.0
        dn[0, :] = 0.0
        Q = up * dU + dn * dD                      # reward is control-free
        u_new = us[np.argmin(Q, axis=1)]
        if np.max(np.abs(u_new - u)) < 1e-12 or abs(lam - lam_prev) < 1e-15:
            u = u_new
            break
        u, lam_prev = u_new, lam
    V, lam = solve_ergodic_w(gr, u, v, p, theta, drain)
    return dict(lam=lam, u=u, w=gr.w, V=V, eta_star=e_star,
                const_bound=float(np.exp(-e_star * theta)), iters=it + 1)


def sandwich_constants(p: P2, v, u_max, drain=0.0, n_u=20001):
    """Explicit constant in  P(w>theta) >= C exp(-eta* theta)."""
    us = np.linspace(0.0, u_max, n_u)
    S2 = variance(us, v, p.rho)
    g = us * p.S + v * p.S_Y - 0.5 * S2 - drain
    et = 2.0 * g / S2
    return dict(eta_star=float(et.max()), eta_min=float(et.min()),
                S2_min=float(S2.min()), S2_max=float(S2.max()),
                C=float((S2.min() / S2.max()) * (et.min() / et.max()))
                if et.min() > 0 else np.nan)
