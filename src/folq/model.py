"""
Drawdown-constrained growth-optimal control of a liquid portfolio subject to
exogenous capital calls (Poisson liability overlay).

All quantities are expressed in units of the riskless asset (numeraire = money
market account), so r = 0 without loss of generality; the drawdown floor then
grows at the riskless rate exactly as in Grossman-Zhou (1993).

State variables
---------------
    X_t : liquid wealth (deflated)
    M_t = max_{s<=t} X_s : running peak
    z_t = X_t / M_t in (0, 1]
    D_t = 1 - z_t : drawdown

Mandate: D_t <= d, i.e. z_t >= alpha := 1 - d.

Dynamics (between calls):
    dX = X * pi * (theta dt + sigma dW)
    dz = z * pi * (theta dt + sigma dW)          for z < 1
    z reflected downward at z = 1

Capital calls: Poisson(lambda(z)); each call withdraws c * M (a FIXED fraction of
the PEAK liquid book, since commitments are sized at the high-water mark), hence

    z -> z - c            (constant shift in z)
    proportional severity beta(z) = c / z = c / (1 - D)   (grows as you drop)

This "severity channel" is mechanical arithmetic, not a behavioural assumption:
the dollar call is fixed while the liquid book shrinks.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Params:
    theta: float = 0.05       # excess drift of the risky sleeve
    sigma: float = 0.16       # vol of the risky sleeve
    d: float = 0.15           # mandate drawdown budget
    c: float = 0.015          # call size as fraction of PEAK liquid wealth
    lam: float = 2.0          # base call intensity (per year)
    lam_slope: float = 0.0    # intensity channel: lam(z) = lam*(1 + slope*(1-z)/d)
    kappa: float = 0.0        # price of mandate exceedance (Lagrange multiplier)
    # Penalty rate = kappa * (D - d)^+ .  Its stationary mean is E[(D-d)^+],
    # the expected mandate exceedance -- a Chekhlov-Uryasev style drawdown
    # deviation measure.  A DEPTH-weighted (not flat) penalty is essential:
    # a flat indicator makes deep states costless relative to shallow ones and
    # lets the optimiser ride the artificial lower boundary.
    pi_max: float = 1.5       # leverage cap
    pi_floor: float = 1e-3    # tiny lower bound on risk, keeps the chain irreducible
    z_min: float = 0.65       # distressed-restructuring level (D_ruin = 1 - z_min)
    Lam_ruin: float = 0.0     # log-wealth cost of a forced restructuring at z_min
                              # (e.g. -log(0.8) = 0.2231 for a 20% haircut on a
                              # secondary sale). Set together with R_reset > 0 to
                              # turn the mechanism on; both default OFF so that
                              # z_min is a plain reflecting (no-cost) boundary,
                              # matching the classical Grossman-Zhou domain.
    R_reset: float = 0.0      # rate of the (near-instantaneous) reset z_min -> 1;
                              # 0 disables restructuring entirely (pure reflection)
    count_transfer: bool = False  # treat a call as a loss of wealth (True) or a
                                  # transfer into the illiquid book (False)

    @property
    def alpha(self) -> float:
        return 1.0 - self.d

    @property
    def pi_kelly(self) -> float:
        return self.theta / self.sigma ** 2

    @property
    def g_kelly(self) -> float:
        return self.theta ** 2 / (2.0 * self.sigma ** 2)

    def lam_of(self, z):
        z = np.asarray(z, dtype=float)
        return self.lam * (1.0 + self.lam_slope * (1.0 - z) / self.d)


# ----------------------------------------------------------------------------
# Closed-form ergodic Grossman-Zhou baseline (no calls)
# ----------------------------------------------------------------------------
# Ergodic HJB on z in (alpha, 1], reward = drift of log X,  u'(1) = 0:
#
#   max_pi { pi*theta - .5*pi^2*sigma^2 + z*pi*theta*u' + .5*z^2*pi^2*sigma^2*u'' } = g
#
# Solution:
#   pi*(z) = pi_kelly * (z - alpha) / z          [ = pi_kelly*(d-D)/(1-D) ]
#   u(z)   = -log z + d*log((z-alpha)/d)
#   g      = d * g_kelly
#
# Under pi*, s := z - alpha is a geometric Brownian motion reflected at s = d,
# so w := log(d/s) is a reflected BM with drift -g_kelly and variance
# theta^2/sigma^2, giving w ~ Exp(1) EXACTLY, for every (theta, sigma, d).

def gz_policy(z, p: Params, d_internal=None):
    """Grossman-Zhou feedback rule against an internal floor 1 - d_internal."""
    dd = p.d if d_internal is None else d_internal
    a = 1.0 - dd
    z = np.asarray(z, dtype=float)
    return np.clip(p.pi_kelly * (z - a) / z, 0.0, p.pi_max)


def gz_value(z, p: Params):
    z = np.asarray(z, dtype=float)
    return -np.log(z) + p.d * np.log((z - p.alpha) / p.d)


def gz_growth(p: Params, d_internal=None):
    dd = p.d if d_internal is None else d_internal
    return dd * p.g_kelly


def gz_stationary_cdf_D(x, p: Params, d_internal=None):
    """P(D <= x) under the GZ rule: D = dd*(1-exp(-w)), w ~ Exp(1)."""
    dd = p.d if d_internal is None else d_internal
    x = np.asarray(x, dtype=float)
    out = np.where(x >= dd, 1.0, 1.0 - (1.0 - x / dd))
    return np.clip(out, 0.0, 1.0)


def first_breach_hazard_gz(p: Params, d_internal=None):
    """
    Leading-order (small-lambda) mandate-breach hazard under the GZ rule.

    A call breaches the mandate iff it lands the state below alpha, i.e. iff
    D > d - c at the arrival instant.  Under the jump-free stationary law
    D = dd*(1 - exp(-w)) with w ~ Exp(1):

        P(D > d - c) = 1 - (d - c)/dd          (0 if dd <= d - c)

    hence hazard = lambda * (1 - (d-c)/dd).  With dd = d this is exactly

        lambda * c / d

    -- independent of theta and sigma.
    """
    dd = p.d if d_internal is None else d_internal
    return p.lam * max(0.0, 1.0 - (p.d - p.c) / dd)


def internal_budget_for_hazard(p: Params, eps: float):
    """
    Internal GZ budget d_int that delivers a target first-breach hazard eps.
        d_int = (d - c) / (1 - eps/lambda)
    """
    if eps >= p.lam:
        return p.d
    return (p.d - p.c) / (1.0 - eps / p.lam)
