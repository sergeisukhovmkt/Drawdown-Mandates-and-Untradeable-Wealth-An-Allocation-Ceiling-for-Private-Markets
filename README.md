# Drawdown Mandates and Untradeable Wealth: An Allocation Ceiling for Private Markets

Python package: `folq` (drawdown-constrained growth under a capital-call overlay).

Mathematical and computational foundation for a family-office portfolio model:
what happens to a Grossman–Zhou drawdown mandate when part of the book is
untradeable private-market capital that makes stochastic demands on the liquid
sleeve.

This is the companion repository to

> Sukhov, S. (2026). *Drawdown Mandates and Untradeable Wealth: An Allocation
> Ceiling for Private Markets.* Working paper, under review.
> SSRN: [10.2139/ssrn.7255538](https://doi.org/10.2139/ssrn.7255538)

The manuscript is [`paper/manuscript.pdf`](paper/manuscript.pdf)
([source](paper/manuscript.tex)). It leads with the two-sleeve (total-wealth)
formulation, since a capital call cancels in total wealth and the paper's
results therefore do not depend on any high-water-mark accounting convention.

[`paper/supplementary/foundation.pdf`](paper/supplementary/foundation.pdf) is a
longer set of working notes (24 pp.) covering the same material in the order it
was derived, including the one-dimensional (NAV-based) reduction as a
standalone development, additional validation, and the record of the attempt
at the fully coupled two-dimensional HJB solve. The manuscript is
self-contained; the supplementary notes are for readers who want the full
derivation history.

This repository is the code that produces every number and figure in both
documents.

## Headline results

- A capital call is arithmetic, not a modelling choice: a fixed-dollar call
  against a shrinking book is a growing *proportional* shock. Under the
  Grossman–Zhou rule this gives an exact, parameter-free breach hazard
  `h = λc/d`, independent of the manager's Sharpe ratio.
- Tightening the internal drawdown budget below the mandate does not reduce
  breach risk — it creates an absorbing, zero-growth trap (**Part I**).
- Recast as total wealth `W = X_liquid + Y_illiquid`, a capital call is a pure
  transfer and the accounting objection disappears. What remains is that `Y`
  cannot be de-risked: the mandate is breached almost surely for any policy
  (**Part II**, Theorem: loss of controllability).
- The maximum private-markets share consistent with a given breach tolerance
  is `(1-x)_max = A / (σ_Y (1 + log ε / log(1-d)))`. At realistic parameters
  this is **12.4%** — family offices hold 27–30%.
- Appraisal smoothing (Geltner AR(1), coefficient `a`) inflates the *perceived*
  ceiling by exactly `(1+a)/(1-a)` — a factor of 4 at `a = 0.6`, which is close
  to the numerical gap between the true and observed ceilings.
- The naive "take more risk once you've breached the mandate" policy beats the
  monotone-policy ceiling — a real bang-bang counterexample found and
  quantified by directly solving the ergodic control problem (**Part III**).
- **Proved** (Part V): among drawdown-*monotone* feedbacks — the class every
  real investment policy statement belongs to — the constant control is the
  unique minimiser of breach probability, via a two-step monotone-likelihood-
  ratio argument.
- The full two-dimensional coupled HJB is attempted in **Part IV**: the
  coupled diffusion turns out to be exactly rank-one at zero liquid risk
  (correlation 1), which is itself a new structural result and explains why
  the one-dimensional reduction is accurate. A monotone wide-stencil scheme is
  built and validated, but full convergence is not achieved (see
  [`docs/RUN_2D.md`](docs/RUN_2D.md) for the known remaining bias and how to
  push further).

## Repository layout

```
src/folq/            the package
  model.py           Part I: parameters + closed-form Grossman-Zhou baseline
  solver.py          Part I: Markov-generator FD scheme, Howard policy iteration
  frontier.py         Part I: admissible policy class, closed-form frontier, Monte Carlo
  model2.py          Part II: two-sleeve reparametrisation (u, v), eta*(v) ceiling
  verify.py          Part III: ergodic control verification of the ceiling
  hjb2d.py           Part IV: naive (w,x) Markov-chain scheme (kept for reference —
                     see its docstring for why it fails)
  wide2d.py          Part IV: monotone wide-stencil scheme in (w, log x)

scripts/             reproduction scripts (see below)
tests/               fast pytest suite (seconds, not minutes)
paper/               manuscript.tex, manuscript.pdf (the submission), figures/,
                     supplementary/ (foundation.tex/.pdf -- working notes)
results/             CSV output of every experiment cited in the paper
docs/RUN_2D.md       how to push the Part IV solver further
```

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .              # installs folq in editable mode
# or, without installing the package:
pip install -r requirements.txt
```

Requires Python ≥ 3.10, NumPy, SciPy, pandas; matplotlib only for the figure
scripts.

## Quickstart

```python
import numpy as np
from folq.model import Params, gz_growth
from folq.solver import solve_optimal, diagnostics

# Grossman-Zhou baseline, no capital calls
p = Params(theta=0.05, sigma=0.16, d=0.15, lam=0.0, pi_max=5.0, z_min=0.5)
r = solve_optimal(p, n_per_call=30, n_pi=5001)
print(diagnostics(r["grid"], r["pi"], g=r["g"])["growth_gross"], gz_growth(p))
```

```python
# Part II: the allocation ceiling
from folq.model2 import P2

p2 = P2(theta_Y=0.075, sigma_Y=0.25, rho=0.5, d=0.15)
# see scripts/run_part2_experiments.py for the full ceiling / wedge calculation
```

## Reproducing the paper

```bash
cd scripts

# Part I: closed-form vs numerical validation (unconstrained limit, GZ
# stationary law, penalisation continuation)
python3 validate_part1.py

# Part I: hazard, conservatism trap, feasibility (Omega), recovery frontier
python3 run_part1_experiments.py          # writes results/E2*.csv .. E5*.csv
python3 make_figures_part1.py             # writes paper/figures/fig1-3*.png

# Part II: closed-form validation (eta = 2/f - 1, ceiling vs Monte Carlo)
python3 validate_part2.py

# Part II: allocation ceiling, smoothing wedge, procyclicality
python3 run_part2_experiments.py          # writes results/E6*.csv .. E9*.csv
python3 make_figures_part2.py             # writes paper/figures/fig4_2d.png

# Part III: verification that the ceiling is exact on the monotone class,
# and that a bang-bang policy beats it off that class
python3 proof_check.py
```

Each `run_*` / `validate_*` script prints its own comparison against the
closed-form or independently-computed numbers as it goes — there is no hidden
state; every reported figure in the paper traces back to one of these scripts.

### Fast tests

```bash
pytest tests/ -q     # ~5 seconds, coarse grids, checks the core invariants
```

The full-resolution numbers quoted in the paper come from the `scripts/`
above, not from the test suite — the tests are a cheap regression check, not a
replacement for the reproduction scripts.

### Part IV (the unfinished piece)

```bash
python3 -c "
import numpy as np
from folq.model2 import P2
from folq.wide2d import solve2d

p = P2(theta_Y=0.075, sigma_Y=0.25, rho=0.5, pi_max=1.0, c=0.005, lam=2.0, delta0=0.15)
theta = -np.log(1 - p.d)
r = solve2d(p, theta, h=0.01, x_lo=0.25, x_hi=0.999, n_u=21, n_xtab=61, iters=40)
print(r['lam'], r['E_depth'], r['mean_x'], r['consistency'])
"
```

See [`docs/RUN_2D.md`](docs/RUN_2D.md) for what this does and does not
currently get right, and for the recommended semi-Lagrangian fix.

## A note on the `Params.R_reset` / `Params.Lam_ruin` mechanism

`solver.py` supports an optional forced-restructuring mechanism at an
artificial distressed floor (`z_min`): if `R_reset > 0`, hitting `z_min`
resets the state to a fresh peak at a log-wealth cost `Lam_ruin`. This is used
in the Part I §6 recovery-rule experiment (Table 5 / `E5_recovery.csv`) and is
**off by default** (`R_reset = 0.0`), in which case `z_min` is a plain
reflecting boundary — the classical Grossman–Zhou domain. If you set
`z_min` away from the mandate floor for your own experiments, decide
explicitly whether you want restructuring active; the package default will
not silently turn it on.

## Citing

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
