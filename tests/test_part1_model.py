"""
Fast tests for the Part I (1-D) model.

These are deliberately cheap (coarse grids) so the suite runs in seconds; the
full-resolution numbers quoted in the paper are produced by
scripts/validate_part1.py and scripts/run_part1_experiments.py, which are not
run on every `pytest` invocation because they take minutes.
"""

import numpy as np
import pytest

from folq.model import Params, gz_growth
from folq.solver import solve_optimal, diagnostics, Grid, stationary


def test_unconstrained_limit_matches_kelly():
    """No mandate, no calls: solver must reproduce pi = pi_Kelly, g = g_Kelly.

    z_min = 0.5 here is a plain reflecting boundary (R_reset defaults to 0, i.e.
    restructuring is OFF) -- this is the classical Grossman-Zhou domain with no
    mandate at all, so the optimum is flat at pi_Kelly except for small
    discretisation error right at the artificial boundary.
    """
    p = Params(lam=0.0, kappa=0.0, pi_max=5.0, c=0.015, z_min=0.5)
    assert p.R_reset == 0.0          # sanity: restructuring is off by default
    r = solve_optimal(p, n_per_call=30, n_pi=5001)
    d = diagnostics(r["grid"], r["pi"], g=r["g"])
    assert r["pi"] == pytest.approx(p.pi_kelly, rel=3e-3)
    assert d["growth_gross"] == pytest.approx(p.g_kelly, rel=1e-3)
    assert d["residual"] == pytest.approx(0.0, abs=1e-8)


def test_gz_stationary_law_is_uniform():
    """Under the closed-form GZ rule (no calls), z - alpha ~ U(0, d) exactly."""
    p = Params(lam=0.0, c=0.015, d=0.15, pi_max=9.0)
    p.z_min = p.alpha
    grid = Grid(p, 80, staggered=True)
    pi = np.clip(p.pi_kelly * (grid.z - p.alpha) / grid.z, 0.0, p.pi_max)
    pr = stationary(grid, pi)
    s = grid.z - p.alpha
    E_s = float((pr * s).sum())
    Var_s = float((pr * s ** 2).sum()) - E_s ** 2
    assert E_s == pytest.approx(p.d / 2, rel=0.03)
    assert Var_s == pytest.approx(p.d ** 2 / 12, rel=0.05)


def test_penalisation_continuation_recovers_gz():
    """As the exceedance penalty kappa grows, the penalised solve -> the GZ growth rate.

    The scheme is first-order, so at this (deliberately coarse, for speed) mesh
    the residual gap is ~1.3%, matching the convergence table in the paper
    (2.3% at n_per_call=30, 1.4% at 60, 0.85% at 120, 0.59% at 240).
    """
    p = Params(lam=0.0, kappa=1e4, pi_max=5.0, c=0.015, z_min=0.5)
    r = solve_optimal(p, n_per_call=60, n_pi=1201)
    d = diagnostics(r["grid"], r["pi"], g=r["g"])
    assert d["growth_gross"] == pytest.approx(gz_growth(p), rel=0.02)
