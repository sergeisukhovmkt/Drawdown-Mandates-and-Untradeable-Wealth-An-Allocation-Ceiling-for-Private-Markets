"""
TWO-DIMENSIONAL FORMULATION
===========================

Total wealth  W = X + Y :
    X  liquid, controllable, risky weight pi in [0, pi_max]  (no shorting)
    Y  private markets, UNTRADEABLE, its own return, receives capital calls

    dX = X*pi*(theta dt + sigma dB) + delta(z)*Y dt - dL
    dY = Y*(theta_Y dt + sigma_Y dB_Y) - delta(z)*Y dt + dL
    dW = X*pi*(theta dt + sigma dB) + Y*(theta_Y dt + sigma_Y dB_Y)

dL CANCELS in dW: a capital call is a transfer, not a loss.  This removes the
accounting objection entirely -- nothing below depends on how the high-water
mark treats contributions.

State reduction.  With  z = W/M  (M = running max of W) and  x = X/W:

    dz/z  = mu dt + Sigma dZ,   z reflected at 1,  mandate  z >= alpha = 1-d
    x  ->  x - c/z              at each call (z is untouched)

    mu     = x*pi*theta + (1-x)*theta_Y
    Sigma^2 = (x pi sigma)^2 + 2 rho (x pi sigma)((1-x) sigma_Y) + ((1-x) sigma_Y)^2

REPARAMETRISATION (this is what makes everything closed form)
------------------------------------------------------------
    u = x*pi*sigma          controllable volatility contribution, u in [0, u_max]
    v = (1-x)*sigma_Y       UNCONTROLLABLE volatility contribution
    S = theta/sigma,  S_Y = theta_Y/sigma_Y                    (Sharpe ratios)

    growth   g(u) = u S + v S_Y - (1/2)(u^2 + 2 rho u v + v^2)
    variance Sigma^2(u) = u^2 + 2 rho u v + v^2   >=  v^2       for rho >= 0

The volatility floor v > 0 is the whole story: no admissible control can drive
the diffusion coefficient to zero at the mandate floor, so the Grossman-Zhou
guarantee fails -- not because of jumps, but because part of the book cannot be
sold.

DRAWDOWN EXPONENT
-----------------
For a constant (u, v), log(M/W) is a reflected Brownian motion with drift -g and
variance Sigma^2, hence Exp(eta) with

    eta = 2 g / Sigma^2 = 2 (u S + v S_Y) / Sigma^2(u) - 1

and EXACTLY

    P(D > d) = (1 - d)^eta .

Maximising eta over u >= 0 gives the safest attainable configuration:

    u* = v (Delta - S_Y)/S,        Delta = sqrt(S^2 - 2 rho S S_Y + S_Y^2)

so eta is bounded above by eta*(v) < infinity for every v > 0.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class P2:
    theta: float = 0.05        # liquid risky sleeve, excess drift
    sigma: float = 0.16
    theta_Y: float = 0.075     # private markets, TRUE excess drift
    sigma_Y: float = 0.25      # private markets, TRUE volatility (unsmoothed)
    rho: float = 0.50          # correlation of the two sleeves
    d: float = 0.15            # mandate drawdown budget
    pi_max: float = 1.0        # no leverage, no shorting
    a_smooth: float = 0.60     # Geltner appraisal-smoothing coefficient
    delta0: float = 0.15       # distribution yield on NAV (per year)
    lam: float = 2.0           # capital-call intensity
    c: float = 0.015           # call size as a fraction of PEAK TOTAL wealth
    m_procyc: float = 0.0      # distribution procyclicality: delta(z) = delta0 z^m

    @property
    def S(self):
        return self.theta / self.sigma

    @property
    def S_Y(self):
        return self.theta_Y / self.sigma_Y

    @property
    def sigma_Y_obs(self):
        """Volatility of the SMOOTHED (appraisal-based) series: Geltner AR(1)."""
        a = self.a_smooth
        return self.sigma_Y * np.sqrt((1.0 - a) / (1.0 + a))

    def v_of(self, x, observed=False):
        s = self.sigma_Y_obs if observed else self.sigma_Y
        return (1.0 - np.asarray(x, dtype=float)) * s

    def u_max(self, x):
        return np.asarray(x, dtype=float) * self.pi_max * self.sigma


# ---------------------------------------------------------------------------
def variance(u, v, rho):
    return u ** 2 + 2.0 * rho * u * v + v ** 2


def growth(u, v, p: P2):
    return u * p.S + v * p.S_Y - 0.5 * variance(u, v, p.rho)


def eta(u, v, p: P2):
    """Drawdown exponent: P(D > d) = (1-d)^eta for a constant policy."""
    Sig2 = variance(u, v, p.rho)
    return np.where(Sig2 > 0, 2.0 * growth(u, v, p) / np.maximum(Sig2, 1e-300),
                    np.inf)


def u_star(v, p: P2):
    """Argmax of eta over u (unconstrained), then clipped to [0, u_max]."""
    Delta = np.sqrt(p.S ** 2 - 2.0 * p.rho * p.S * p.S_Y + p.S_Y ** 2)
    return v * (Delta - p.S_Y) / p.S


def eta_star(x, p: P2, observed=False):
    """Maximum attainable drawdown exponent at liquid share x."""
    v = p.v_of(x, observed)
    u = np.clip(u_star(v, p), 0.0, p.u_max(x))
    return eta(u, v, p), u, v


def breach_prob(x, p: P2, observed=False, d=None):
    dd = p.d if d is None else d
    e, u, v = eta_star(x, p, observed)
    return (1.0 - dd) ** np.maximum(e, 0.0), e, u, v


def kelly_fraction_for_exponent(target_eta):
    """Pure liquid book: eta = 2/f - 1, so f = 2/(1+eta)."""
    return 2.0 / (1.0 + np.asarray(target_eta, dtype=float))


# ---------------------------------------------------------------------------
# x-dynamics: calls out, distributions in
# ---------------------------------------------------------------------------
def x_drift(x, z, p: P2):
    """
    Deterministic part of dx from transfers only (returns are handled by the
    diffusion): distributions delta(z)*(1-x) in, calls lambda*c/z out.
    """
    x = np.asarray(x, dtype=float)
    delta = p.delta0 * np.asarray(z, dtype=float) ** p.m_procyc
    return delta * (1.0 - x) - p.lam * p.c / np.asarray(z, dtype=float)


def x_equilibrium(z, p: P2):
    delta = p.delta0 * np.asarray(z, dtype=float) ** p.m_procyc
    return 1.0 - (p.lam * p.c / np.asarray(z, dtype=float)) / delta


# ---------------------------------------------------------------------------
# Exact stationary law for an arbitrary feedback u(w), w = log(M/W)
# ---------------------------------------------------------------------------
def stationary_w(u_fn, v, p: P2, w_max=6.0, n=200001):
    """
    Zero-flux stationary density of the reflected process:
        p(w)  proportional to  Sigma^{-2}(w) * exp(-int_0^w eta(s) ds)
    so the local exponential decay rate is exactly eta(u(w)).
    """
    w = np.linspace(0.0, w_max, n)
    u = np.asarray(u_fn(w), dtype=float)
    Sig2 = variance(u, v, p.rho)
    et = 2.0 * growth(u, v, p) / Sig2
    I = np.concatenate([[0.0], np.cumsum(0.5 * (et[1:] + et[:-1]) * np.diff(w))])
    dens = np.exp(-I) / Sig2
    dens /= np.trapezoid(dens, w)
    return w, dens
