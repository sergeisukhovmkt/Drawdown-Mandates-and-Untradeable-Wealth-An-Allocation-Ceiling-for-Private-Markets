"""Fast tests for the Part II (2-D, frozen-x) closed forms."""

import numpy as np
import pytest

from folq.model2 import P2, eta, growth, variance, u_star


def test_pure_liquid_book_recovers_fractional_kelly_exponent():
    """v = 0: eta = 2/f - 1 for a fractional-Kelly liquid-only book."""
    p = P2()
    for f in [1.0, 0.5, 0.25, 0.10]:
        e = eta(f * p.S, 0.0, p)
        assert e == pytest.approx(2.0 / f - 1.0, rel=1e-9)


def test_full_kelly_gives_uniform_stationary_law():
    """At f = 1 (full Kelly, v = 0), eta = 1, i.e. z ~ U(0,1)."""
    p = P2()
    assert eta(p.S, 0.0, p) == pytest.approx(1.0, rel=1e-9)


def test_eta_star_ceiling_is_attained_at_u_star():
    """u* = argmax eta(u); a coarse grid search must not beat it."""
    p = P2()
    v = 0.0625
    u_grid = np.linspace(0.0, 0.75 * p.pi_max * p.sigma, 20001)
    eta_grid = eta(u_grid, v, p)
    eta_star_numeric = float(eta_grid.max())

    u_analytic = float(np.clip(u_star(v, p), 0.0, 0.75 * p.pi_max * p.sigma))
    eta_star_analytic = float(eta(u_analytic, v, p))

    assert eta_star_analytic == pytest.approx(eta_star_numeric, rel=1e-3)


def test_allocation_ceiling_formula_matches_grid_search():
    """(1-x)_max computed via the closed form must match a numerical grid check."""
    p = P2()
    d, eps = 0.15, 0.05
    eta_req = np.log(eps) / np.log(1 - d)

    ws = np.linspace(0.01, 0.5, 5000)
    for w in ws:
        v = w * p.sigma_Y
        u_grid = np.linspace(0.0, (1 - w) * p.pi_max * p.sigma, 4001)
        eta_max = float(eta(u_grid, v, p).max())
        if eta_max < eta_req:
            w_max_numeric = w
            break
    else:
        w_max_numeric = ws[-1]

    A, _ = (lambda pp: (
        2 * (max(0.0, (np.sqrt(pp.S ** 2 - 2 * pp.rho * pp.S * pp.S_Y + pp.S_Y ** 2)
                       - pp.S_Y) / pp.S) * pp.S + pp.S_Y)
          / (max(0.0, (np.sqrt(pp.S ** 2 - 2 * pp.rho * pp.S * pp.S_Y + pp.S_Y ** 2)
                       - pp.S_Y) / pp.S) ** 2
             + 2 * pp.rho * max(0.0, (np.sqrt(pp.S ** 2 - 2 * pp.rho * pp.S * pp.S_Y
                                              + pp.S_Y ** 2) - pp.S_Y) / pp.S) + 1.0),
        None,
    ))(p)
    w_max_formula = A / (p.sigma_Y * (1.0 + eta_req))

    assert w_max_formula == pytest.approx(w_max_numeric, rel=0.02)
