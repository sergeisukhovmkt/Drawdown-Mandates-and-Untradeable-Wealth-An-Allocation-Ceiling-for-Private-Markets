import numpy as np
from folq.model import Params, gz_growth, gz_policy, first_breach_hazard_gz
from folq.solver import Grid, solve_optimal, stationary, diagnostics, mean_time_to_breach

print("=== T1: penalisation continuation (lambda=0): kappa -> inf must recover GZ ===")
print(f"{'kappa':>9} {'g_gross':>11} {'d*gK':>11} {'rel err':>9} {'P(D>d)':>9} {'max|dpi|':>10} {'resid':>9}")
for kap in [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]:
    p = Params(lam=0.0, kappa=kap, pi_max=5.0, c=0.015, z_min=0.5)
    r = solve_optimal(p, n_per_call=30, n_pi=3001)
    dg = diagnostics(r['grid'], r['pi'], g=r['g'])
    z = r['grid'].z
    pi_e = np.clip(p.pi_kelly*(z-p.alpha)/z, 0, p.pi_max)
    m = (z > p.alpha + 0.02)
    print(f"{kap:>9.0f} {dg['growth_gross']:>11.7f} {gz_growth(p):>11.7f} "
          f"{abs(dg['growth_gross']-gz_growth(p))/gz_growth(p):>9.3e} "
          f"{dg['time_in_breach']:>9.2e} {np.max(np.abs(r['pi'][m]-pi_e[m])):>10.3e} {dg['residual']:>9.1e}")

print("\n=== T3: first-breach hazard under naive GZ -> lambda*c/d as lambda->0 ===")
print(f"{'lambda':>8}{'E[tau] yr':>11}{'hazard':>10}{'lam*c/d':>10}{'ratio':>8}")
for lam in [0.02, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0]:
    p = Params(lam=lam, kappa=0.0, c=0.015, d=0.15, pi_max=5.0)
    Et, hz = mean_time_to_breach(p, lambda z: gz_policy(z, p), n_per_call=30)
    print(f"{lam:>8.2f}{Et:>11.2f}{hz:>10.5f}{lam*p.c/p.d:>10.5f}{hz/(lam*p.c/p.d):>8.4f}")

print("\n=== T3b: hazard is independent of theta, sigma (skill does not buy safety) ===")
for (th,sg) in [(0.03,0.10),(0.05,0.16),(0.08,0.20),(0.12,0.30)]:
    p = Params(theta=th, sigma=sg, lam=0.1, c=0.015, d=0.15, pi_max=9.0)
    Et, hz = mean_time_to_breach(p, lambda z: gz_policy(z, p), n_per_call=30)
    print(f"  theta={th:<5} sigma={sg:<5} pi_K={p.pi_kelly:6.2f}  hazard={hz:.6f}  lam*c/d={p.lam*p.c/p.d:.6f}")
