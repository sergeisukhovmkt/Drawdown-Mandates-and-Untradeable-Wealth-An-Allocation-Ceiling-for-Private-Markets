"""
folq -- Drawdown-constrained growth under a capital-call overlay.

See paper/foundation.pdf for the full derivation. Submodules:

    model      Part I:   parameters + closed-form Grossman-Zhou baseline
    solver     Part I:   Markov-generator FD scheme, Howard policy iteration
    frontier   Part I:   admissible policy class, closed-form frontier, Monte Carlo
    model2     Part II:  two-sleeve reparametrisation, eta*(v) ceiling
    verify     Part III: ergodic-control verification of the ceiling
    hjb2d      Part IV:  naive (w,x) scheme (reference only -- see its docstring)
    wide2d     Part IV:  monotone wide-stencil scheme in (w, log x)
"""

from .model import Params, gz_policy, gz_value, gz_growth, first_breach_hazard_gz
from .model2 import P2, eta, growth, variance, u_star

__all__ = [
    "Params", "gz_policy", "gz_value", "gz_growth", "first_breach_hazard_gz",
    "P2", "eta", "growth", "variance", "u_star",
]
