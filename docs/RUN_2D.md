# Running the coupled 2-D solver (Part IV)

`src/folq/wide2d.py` is the monotone wide-stencil scheme for the full coupled
`(w, x)` problem. It is correct and monotone — the forward/adjoint identity
holds to machine precision, and the non-negative-least-squares stencil
decomposition has a measured consistency error of 0.7% worst case, 0.02% mean
(see `foundation.pdf`, Part IV). What it does **not** yet do is converge to the
right answer: it currently sits about 1.5x above the true value, falling with
mesh refinement, for reasons explained below.

`src/folq/hjb2d.py` is kept in the package for reference — its docstring and
Part IV of the paper explain in detail why the naive `(w, x)` Markov-chain
scheme it implements is unusable (the diffusion is nearly rank-one, so 80% of
grid nodes violate diagonal dominance). Do not use it for production runs;
`wide2d.py` is the one that works.

## Quickstart

```python
import numpy as np
from folq.model2 import P2
from folq.wide2d import solve2d

p = P2(theta_Y=0.075, sigma_Y=0.25, rho=0.5, pi_max=1.0,
       c=0.005, lam=2.0, delta0=0.15)
theta = -np.log(1 - p.d)

for h in [0.010, 0.0075, 0.005, 0.0035]:
    r = solve2d(p, theta, h=h, x_lo=0.25, x_hi=0.999,
                n_u=21, n_xtab=61, iters=40, objective="depth")
    print(h, r['grid'].n, r['lam'], r['E_depth'], r['mean_x'],
          'edge_x', r['edge_x'], 'consistency', r['consistency'])
```

## What to check on every run

- `consistency` must be ~1e-15: it compares the ergodic value against the
  stationary law of the same generator. If it is not, something is wrong.
- `edge_x`, `edge_w` are stationary mass at the truncation boundaries. Keep
  both below ~1e-3; widen `x_lo` / `w_max` if not.
- The `nnls_resid_max` / `nnls_resid_mean` fields on the returned dict are the
  discretisation consistency error of the stencil decomposition itself
  (expect ~7e-3 / ~2e-4, per Part IV of the paper).

## Cost

`n = nw * nx` grows like `1/h^2`. At `h = 0.005`, `n` is about 85k; each
Howard iteration is one sparse solve plus `n_u` matrix-vector products. Expect
a few minutes per `h` on a workstation. Use
`scipy.sparse.linalg.splu` with a reused factorisation if you want it faster —
the generator's sparsity pattern does not change across Howard iterations
except through the control, so a fresh LU per iteration is wasteful.

## The known remaining bias, and how to fix it properly

Compare against the Monte Carlo reference in the docstring of
`src/folq/wide2d.py` and in Part IV of the paper. The PDE currently sits
~1.5x above Monte Carlo. The cause is first-order upwinding of the drift,
which adds numerical diffusion of size `|b| h / 2`. `antidiffusion()` in
`wide2d.py` removes it where the diffusion has full rank, but at `u = 0` the
diffusion matrix is *exactly* rank one, so the positive-semidefiniteness
safeguard blocks the correction entirely there — and `u = 0` is exactly the
region that matters most (near the mandate floor, where the optimal control
sends the liquid weight to zero).

Two ways forward, in increasing order of effort and correctness:

1. **Richardson extrapolation.** Refine to `h ~ 0.002` and extrapolate in `h`.
   The scheme is first order, so two or three meshes should suffice to
   estimate the `h -> 0` limit. Cheapest option; gives an estimate, not a
   convergent solve.
2. **Semi-Lagrangian drift step (recommended).** Replace the upwind
   discretisation of the drift with a semi-Lagrangian step: at each node,
   follow the characteristic `x - b(x, u) dt` backward and interpolate the
   value function at the foot of the characteristic (bilinear or higher-order
   interpolation on the `(w, xi)` grid), rather than differencing along grid
   axes. This has no transverse numerical diffusion in the degenerate
   direction and stays monotone for any `h`, at the cost of an interpolation
   step per node per Howard iteration. This is a different scheme family from
   `wide2d.py` (the diffusion/NNLS machinery can be reused as-is; only the
   drift discretisation changes) and is the piece of work Part IV of the
   paper flags as unfinished.

## Ground truth

The coupled Monte Carlo used for validation in Part II and Part IV is not
currently packaged as a standalone script — it lives inline in the paper's
derivation notes. If you implement the semi-Lagrangian fix, the fastest way to
confirm correctness is to reproduce that simulation: simulate `X`, `Y`
directly (correlated GBM sleeves, Poisson capital calls of size `c * M`,
proportional distributions `delta(z) * Y`), track `D_t = 1 - W_t/M_t`, and
compare `E[(D-d)^+]` and `P(D>d)` against the PDE output at matching
parameters. Part II's version of this check (frozen-`x`) is reproduced in
`scripts/validate_part2.py`; extending it to the coupled case is a short step
from there.
