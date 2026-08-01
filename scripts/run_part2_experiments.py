import numpy as np, pandas as pd
from folq.model2 import (P2, eta, growth, variance, u_star, stationary_w,
                         x_equilibrium)

OUT = "../results"


def A_coef(p: P2, S_Y=None, rho=None):
    """eta*(v) = A/v - 1 exactly, with A = 2(kS+S_Y)/(k^2+2 rho k+1),
       k = max(0, (Delta - S_Y)/S), Delta = sqrt(S^2 - 2 rho S S_Y + S_Y^2)."""
    S = p.S
    SY = p.S_Y if S_Y is None else S_Y
    rr = p.rho if rho is None else rho
    Delta = np.sqrt(S ** 2 - 2 * rr * S * SY + SY ** 2)
    k = np.maximum(0.0, (Delta - SY) / S)
    return 2 * (k * S + SY) / (k ** 2 + 2 * rr * k + 1.0), k


def eta_req(eps, d):
    return np.log(eps) / np.log(1 - d)


def max_illiquid_share(p: P2, eps, d=None, sig_Y=None, S_Y=None, rho=None):
    dd = p.d if d is None else d
    sy = p.sigma_Y if sig_Y is None else sig_Y
    A, _ = A_coef(p, S_Y=S_Y, rho=rho)
    return A / (sy * (1.0 + eta_req(eps, dd)))


p = P2()
A_true, k_true = A_coef(p)
A_obs, k_obs = A_coef(p, S_Y=p.theta_Y / p.sigma_Y_obs)

print(f"true : sigma_Y={p.sigma_Y:.3f}  S_Y={p.S_Y:.3f}  A={A_true:.5f}  k={k_true:.5f}")
print(f"obs  : sigma_Y={p.sigma_Y_obs:.3f}  S_Y={p.theta_Y/p.sigma_Y_obs:.3f}  "
      f"A={A_obs:.5f}  k={k_obs:.5f}\n")

# ---- E6: eta*, breach probability and growth vs private-markets share --------
e6 = []
for w in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:      # w = 1 - x
    for tag, sy, sY in [("true", p.sigma_Y, p.S_Y),
                        ("as reported", p.sigma_Y_obs, p.theta_Y / p.sigma_Y_obs)]:
        A, k = A_coef(p, S_Y=sY)
        v = w * sy
        e = A / v - 1.0
        u = k * v
        e6.append(dict(pm_share=w, view=tag, sigma_Y=sy, v=v, eta=e,
                       P_breach=(1 - p.d) ** e, u_opt=u,
                       pi_liquid=u / max(1 - w, 1e-9) / p.sigma,
                       growth=growth(u, v, P2(**{**p.__dict__,
                                                "theta_Y": sY * sy,
                                                "sigma_Y": sy}))))
E6 = pd.DataFrame(e6)
E6.to_csv(f"{OUT}/E6_eta_star.csv", index=False)

# ---- E7: the allocation ceiling --------------------------------------------
e7 = []
for d in [0.10, 0.15, 0.20, 0.25]:
    for eps in [0.01, 0.05, 0.10, 0.20]:
        e7.append(dict(d=d, eps=eps, eta_req=eta_req(eps, d),
                       wmax_true=max_illiquid_share(p, eps, d),
                       wmax_reported=max_illiquid_share(
                           p, eps, d, sig_Y=p.sigma_Y_obs,
                           S_Y=p.theta_Y / p.sigma_Y_obs)))
E7 = pd.DataFrame(e7)
E7["overstatement"] = E7.wmax_reported / E7.wmax_true
E7.to_csv(f"{OUT}/E7_allocation_ceiling.csv", index=False)

# ---- E8: sensitivity of the ceiling ------------------------------------------
e8 = []
for sy in [0.15, 0.20, 0.25, 0.30]:
    for rho in [0.0, 0.3, 0.5, 0.7]:
        SY = p.theta_Y / sy
        e8.append(dict(sigma_Y=sy, rho=rho, S_Y=SY,
                       wmax_5pct=max_illiquid_share(p, 0.05, sig_Y=sy,
                                                    S_Y=SY, rho=rho)))
E8 = pd.DataFrame(e8)
E8.to_csv(f"{OUT}/E8_sensitivity.csv", index=False)

# ---- E9: procyclicality of the liquid share ---------------------------------
e9 = []
for m in [0.0, 3.0, 6.0]:
    q = P2(**{**p.__dict__, "m_procyc": m})
    for D in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        z = 1 - D
        w_eq = 1.0 - x_equilibrium(z, q)
        A, _ = A_coef(q)
        e9.append(dict(m=m, D=D, pm_share_eq=w_eq,
                       eta=A / (w_eq * q.sigma_Y) - 1,
                       P_breach=(1 - q.d) ** (A / (w_eq * q.sigma_Y) - 1)))
E9 = pd.DataFrame(e9)
E9.to_csv(f"{OUT}/E9_procyclicality.csv", index=False)

print("E6 (drawdown exponent and breach probability):")
print(E6[["pm_share", "view", "eta", "P_breach", "pi_liquid", "growth"]]
      .to_string(index=False, float_format=lambda x: f"{x:8.4f}"))
print("\nE7 (maximum private-markets share):")
print(E7.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))
print("\nE8 (sensitivity of the 5% ceiling):")
print(E8.pivot(index="sigma_Y", columns="rho", values="wmax_5pct")
      .to_string(float_format=lambda x: f"{x:7.4f}"))
print("\nE9 (procyclical squeeze):")
print(E9.pivot(index="D", columns="m", values="P_breach")
      .to_string(float_format=lambda x: f"{x:7.4f}"))
