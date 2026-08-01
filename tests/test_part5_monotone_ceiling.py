"""
Test for the Part V theorem: every drawdown-monotone feedback satisfies
P(D>d) >= (1-d)^eta*, with equality only at the constant control u*, while a
non-monotone (bang-bang) feedback can beat it. This wraps the same quadrature
used in scripts/proof_check.py at lower resolution for speed.
"""

import numpy as np
import pytest

from folq.model2 import P2, variance, growth


def _tail_prob(u_fn, v, p, theta, w_max, n):
    W = np.linspace(0.0, w_max, n)
    umax = 0.75 * p.pi_max * p.sigma
    u = np.clip(u_fn(W), 0.0, umax)
    S2 = variance(u, v, p.rho)
    eta = 2 * growth(u, v, p) / S2
    I = np.concatenate([[0.0], np.cumsum(0.5 * (eta[1:] + eta[:-1]) * np.diff(W))])
    E = np.exp(-I)
    dens = E / S2
    dens = dens / np.trapezoid(dens, W)
    return float(np.trapezoid(dens[W > theta], W[W > theta]))


@pytest.fixture(scope="module")
def setup():
    p = P2()
    theta = -np.log(1 - p.d)
    v = 0.0625
    umax = 0.75 * p.pi_max * p.sigma
    u_grid = np.linspace(0.0, umax, 20001)
    eta_grid = 2 * growth(u_grid, v, p) / variance(u_grid, v, p.rho)
    eta_star = float(eta_grid.max())
    u_star = float(u_grid[int(np.argmax(eta_grid))])
    ceiling = float(np.exp(-eta_star * theta))
    w_max = 60.0 / eta_star
    return dict(p=p, theta=theta, v=v, umax=umax, eta_star=eta_star,
               u_star=u_star, ceiling=ceiling, w_max=w_max)


def test_monotone_rules_do_not_beat_the_ceiling(setup):
    p, theta, v = setup["p"], setup["theta"], setup["v"]
    umax, ceiling, w_max = setup["umax"], setup["ceiling"], setup["w_max"]

    monotone_rules = {
        "linear decay": lambda w: umax * np.clip(1 - w / theta, 0, 1),
        "exponential decay": lambda w: umax * np.exp(-3 * w),
        "step down at floor": lambda w: np.where(w < theta, umax, 0.0),
        "constant u_max": lambda w: np.full_like(w, umax),
    }
    for name, fn in monotone_rules.items():
        Pb = _tail_prob(fn, v, p, theta, w_max, 120001)
        assert Pb >= ceiling - 1e-3, f"{name} violated the monotone ceiling"


def test_constant_u_star_attains_equality(setup):
    p, theta, v = setup["p"], setup["theta"], setup["v"]
    ceiling, w_max, u_star = setup["ceiling"], setup["w_max"], setup["u_star"]

    Pb = _tail_prob(lambda w: np.full_like(w, u_star), v, p, theta, w_max, 200001)
    assert Pb == pytest.approx(ceiling, rel=1e-3)


def test_nonmonotone_bangbang_beats_the_ceiling(setup):
    """The Part III counterexample: this is NOT bound by the monotone theorem."""
    p, theta, v = setup["p"], setup["theta"], setup["v"]
    umax, ceiling, w_max = setup["umax"], setup["ceiling"], setup["w_max"]

    bang_bang = lambda w: np.where(w < theta, 0.0, umax)
    Pb = _tail_prob(bang_bang, v, p, theta, w_max, 200001)
    assert Pb < ceiling, "bang-bang should beat the monotone-class ceiling"
