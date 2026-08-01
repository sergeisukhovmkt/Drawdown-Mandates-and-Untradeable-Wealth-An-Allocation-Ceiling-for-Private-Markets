import numpy as np
from folq.model2 import P2, eta, growth, variance, u_star, stationary_w
p=P2()
print("=== V1: pure liquid book (v=0) reproduces eta = 2/f - 1 ===")
for f in [1.0,0.5,0.25,0.10]:
    e=eta(f*p.S,0.0,p)
    print(f"  f={f:5.2f}  eta={e:8.4f}  2/f-1={2/f-1:8.4f}  P(D>15%)={(1-p.d)**e:7.4f}")
print("\n=== V2: Monte Carlo check of P(D>d) = (1-d)^eta ===")
rng=np.random.default_rng(3); thr=-np.log(1-p.d)
for (uu,vv) in [(0.05,0.0),(0.05,0.0625),(0.0,0.0625),(0.10,0.10)]:
    e=eta(uu,vv,p); g=growth(uu,vv,p); sd=np.sqrt(variance(uu,vv,p.rho))
    n,ns,dt=6000,20000,1/252
    lw=np.zeros(n); mx=np.zeros(n); cnt=0.0; sq=np.sqrt(dt)
    for _ in range(ns):
        lw+=g*dt+sd*rng.standard_normal(n)*sq
        np.maximum(mx,lw,out=mx)
        cnt+=np.count_nonzero((mx-lw)>thr)
    print(f"  u={uu:.3f} v={vv:.4f}  eta={e:7.4f}  theory={(1-p.d)**e:7.4f}  MC={cnt/(n*ns):7.4f}")
print("\n=== V3: eta* is a ceiling: no feedback u(w) beats (1-d)^eta* ===")
v=0.0625; umax=0.75*p.pi_max*p.sigma; us=float(np.clip(u_star(v,p),0,umax))
e_star=float(eta(us,v,p)); thr=-np.log(1-p.d)
print(f"  v={v}  u*={us:.5f}  eta*={e_star:.4f}  ceiling P(D>15%)={(1-p.d)**e_star:.4f}")
for name,fn in {
 "constant u*":              lambda w: np.full_like(w,us),
 "GZ-like (u->0 at floor)":  lambda w: np.clip(umax*(1-w/thr),0,umax),
 "u = 0 everywhere":         lambda w: np.zeros_like(w),
 "u = u_max everywhere":     lambda w: np.full_like(w,umax),
 "risk-on when deep":        lambda w: np.clip(umax*w/thr,0,umax),
 "two-step (low then zero)":  lambda w: np.where(w<thr/2,us,0.0),
}.items():
    w,dens=stationary_w(fn,v,p); Pb=float(np.trapezoid(dens[w>thr],w[w>thr]))
    print(f"  {name:26s} P(D>15%)={Pb:7.4f}")
