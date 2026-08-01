import numpy as np, pandas as pd, json
import scipy.sparse as sp, scipy.sparse.linalg as spla
from folq.model import Params, gz_policy
from folq.solver import Grid, build_generator, evaluate_policy, diagnostics, \
    stationary, mean_time_to_breach

OUT = "../results"
A = dict(theta=0.05, sigma=0.16, d=0.15, c=0.015, lam=2.0, pi_max=1.5,
         z_min=0.65, Lam_ruin=0.2231, R_reset=1e5, pi_floor=0.0)
         # z_min = 0.65 is a distressed-restructuring level: hitting it forces a
         # reset to a fresh peak at a haircut cost Lam_ruin. R_reset must be > 0
         # to activate this mechanism -- the package default is OFF (z_min is a
         # plain reflecting boundary), so it is set explicitly here.
B = dict(A, theta=0.08, c=0.005)                              # feasible calibration

# ---- E2: breach hazard under GZ, numeric vs lambda*c/d -----------------------
e2 = []
for lam in [0.05, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0]:
    for c in [0.005, 0.010, 0.015, 0.030]:
        p = Params(**{**A, "lam": lam, "c": c})
        Et, hz = mean_time_to_breach(p, lambda z: gz_policy(z, p), n_per_call=240)
        e2.append(dict(lam=lam, c=c, drain_pct=100 * lam * c, E_tau_yr=Et,
                       hazard=hz, hazard_LO=lam * c / p.d, ratio=hz / (lam * c / p.d),
                       P5y=1 - np.exp(-hz * 5), P10y=1 - np.exp(-hz * 10)))
E2 = pd.DataFrame(e2); E2.to_csv(f"{OUT}/E2_hazard.csv", index=False)

# ---- E3: the conservatism trap ----------------------------------------------
# GZ against an internal floor 1-d_int (d_int < d).  A call landing in
# [alpha, 1-d_int) puts the state below the internal floor where pi = 0: the
# wealth is frozen and every subsequent call ratchets it down.  Compute the
# expected time to absorption from the stationary start.
def trap_time(p: Params, d_int, n_per_call=240):
    q = Params(**{**p.__dict__}); q.z_min = 1.0 - d_int; q.lam = 0.0; q.lam_slope = 0.0
    g = Grid(q, n_per_call, staggered=True)
    pi = np.clip(p.pi_kelly * (g.z - (1 - d_int)) / g.z, 0.0, p.pi_max)
    A0 = build_generator(g, pi); n = g.size
    lam = p.lam_of(g.z)
    surv = (g.z - p.c) >= (1 - d_int)              # stays inside the GZ domain
    tgt = np.maximum(np.arange(n) - g.K, 0)
    J = sp.coo_matrix((lam * surv, (np.arange(n), tgt)), shape=(n, n))
    M = (A0 + J - sp.diags(lam)).tocsc()
    tau = spla.spsolve(M, -np.ones(n))
    nu = stationary(g, pi)
    return float((nu * tau).sum())

e3 = []
for d_int in [0.05, 0.08, 0.10, 0.12, 0.135, 0.145, 0.1499]:
    p = Params(**A)
    e3.append(dict(d_int=d_int, trap_window=max(0.0, p.d - d_int),
                   E_time_to_trap_yr=trap_time(p, d_int),
                   growth_if_no_trap=d_int * p.g_kelly,
                   breach_hazard=p.lam * max(0.0, 1 - (p.d - p.c) / d_int)))
E3 = pd.DataFrame(e3); E3.to_csv(f"{OUT}/E3_trap.csv", index=False)

# ---- E4: feasibility / required Sharpe ---------------------------------------
e4 = []
for d in [0.10, 0.15, 0.20, 0.25, 0.30]:
    for drain in [0.005, 0.01, 0.02, 0.03, 0.05]:
        e4.append(dict(d=d, annual_drain=drain, S_required=np.sqrt(2 * drain / d),
                       max_drain_at_S030=d * 0.30 ** 2 / 2,
                       max_drain_at_S050=d * 0.50 ** 2 / 2))
E4 = pd.DataFrame(e4); E4.to_csv(f"{OUT}/E4_feasibility.csv", index=False)

# numerical confirmation: net growth changes sign at lambda*c = d*S^2/2
e4b = []
p = Params(**A)
crit = p.d * p.g_kelly / p.lam
for c in np.round(np.linspace(0.2, 2.4, 12) * crit, 6):
    q = Params(**{**A, "c": float(c)})
    rule = lambda z, qq=q: np.where(
        z >= qq.alpha, np.clip(qq.pi_kelly * (z - qq.alpha) / np.maximum(z, 1e-9),
                               0, qq.pi_max), 0.30)
    r = evaluate_policy(q, rule, n_per_call=60)
    dd = diagnostics(r['grid'], r['pi'], g=r['g'])
    e4b.append(dict(c=float(c), drain=float(q.lam * c), drain_over_crit=float(c / crit),
                    net_growth=dd['growth_gross'], breach=dd['breach_rate'],
                    restr=dd['restructure_rate'], t_breach=dd['time_in_breach']))
E4B = pd.DataFrame(e4b); E4B.to_csv(f"{OUT}/E4b_signchange.csv", index=False)

# ---- E5: recovery rule on the FEASIBLE calibration ---------------------------
e5 = []
pb = Params(**B)
for prec in np.round(np.linspace(0.0, 1.2, 25), 4):
    rule = lambda z, q=prec: np.where(
        z >= pb.alpha, np.clip(pb.pi_kelly * (z - pb.alpha) / np.maximum(z, 1e-9),
                               0, pb.pi_max), q)
    r = evaluate_policy(pb, rule, n_per_call=60)
    dd = diagnostics(r['grid'], r['pi'], g=r['g'])
    e5.append(dict(pi_rec=float(prec), growth=dd['growth_gross'],
                   breach=dd['breach_rate'], restr=dd['restructure_rate'],
                   t_breach=dd['time_in_breach'], E_D=dd['E_D']))
E5 = pd.DataFrame(e5); E5.to_csv(f"{OUT}/E5_recovery.csv", index=False)

print("E2 (hazard):"); print(E2[E2.c.isin([0.005,0.015,0.030])].to_string(index=False)); print()
print("E3 (conservatism trap):"); print(E3.to_string(index=False)); print()
print("E4b (feasibility sign change), critical c =", round(crit,6)); print(E4B.to_string(index=False)); print()
print("E5 (recovery rule, feasible calibration B):"); print(E5.to_string(index=False))
