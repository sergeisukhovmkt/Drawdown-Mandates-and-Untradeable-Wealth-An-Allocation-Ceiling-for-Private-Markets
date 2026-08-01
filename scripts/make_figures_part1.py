import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from folq.model import Params
from folq.solver import Grid, stationary, evaluate_policy, diagnostics
plt.rcParams.update({"font.size":9,"figure.dpi":150,"axes.grid":True,"grid.alpha":.3})
OUT_DATA="../results"; OUT="../paper/figures"
A=dict(theta=0.05,sigma=0.16,d=0.15,c=0.015,lam=2.0,pi_max=1.5,z_min=0.65,Lam_ruin=0.2231,pi_floor=0.0)
p=Params(**A)

# Fig 1: policies
fig,ax=plt.subplots(1,2,figsize=(8,3.1))
D=np.linspace(0,0.34,600); z=1-D
gz=np.clip(p.pi_kelly*(z-p.alpha)/z,0,None)
for pr,ls,lab in [(0.0,'--','no recovery ($\\pi_{rec}=0$)'),(0.293,'-','DDR-R, $\\pi_{rec}=\\pi_K d$')]:
    ax[0].plot(D*100,np.where(z>=p.alpha,gz,pr),ls,lw=1.6,label=lab)
ax[0].axvline(p.d*100,color='k',lw=.8,ls=':'); ax[0].text(15.3,.45,'mandate $d$',fontsize=7)
ax[0].set_xlabel('drawdown $D$ (%)'); ax[0].set_ylabel('risky weight $\\pi$')
ax[0].set_title('Feedback rules'); ax[0].legend(fontsize=7)
g=Grid(Params(**{**A,'lam':0.0}),120,staggered=True)
g2=Grid(Params(**{**A,'lam':0.0,'z_min':p.alpha}),120,staggered=True)
pi=np.clip(p.pi_kelly*(g2.z-p.alpha)/g2.z,0,p.pi_max); pr=stationary(g2,pi)
ax[1].plot((1-g2.z)*100,pr/g2.dz,lw=1.4,label='numerical')
ax[1].axhline(1/p.d,color='C3',ls='--',lw=1.2,label='exact: $U(0,d)$, density $1/d$')
ax[1].set_xlabel('drawdown $D$ (%)'); ax[1].set_ylabel('stationary density')
ax[1].set_title('GZ stationary law (no calls)'); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_policy_stationary.png"); plt.close()

# Fig 2: hazard + trap
E2=pd.read_csv(f"{OUT_DATA}/E2_hazard.csv"); E3=pd.read_csv(f"{OUT_DATA}/E3_trap.csv")
fig,ax=plt.subplots(1,2,figsize=(8,3.1))
for c,m in zip([0.005,0.015,0.030],['o','s','^']):
    s=E2[E2.c==c]
    ax[0].plot(s.drain_pct,s.hazard,m+'-',ms=3.5,lw=1.2,label=f'exact, $c$={c*100:.1f}%')
    ax[0].plot(s.drain_pct,s.hazard_LO,':',lw=1.0,color=ax[0].lines[-1].get_color())
ax[0].set_xlabel('commitment drain $\\lambda c$ (% of peak / yr)')
ax[0].set_ylabel('mandate-breach hazard (1/yr)')
ax[0].set_title('Breach hazard: exact vs $\\lambda c/d$ (dotted)'); ax[0].legend(fontsize=7)
ax[1].plot(E3.d_int*100,E3.E_time_to_trap_yr,'o-',ms=4,lw=1.4)
ax[1].axvline(p.d*100,color='k',ls=':',lw=.8); ax[1].text(15.05,2.0,'$d_i=d$',fontsize=7)
ax[1].set_xlabel('internal drawdown budget $d_i$ (%)')
ax[1].set_ylabel('E[years to absorption]')
ax[1].set_title('The conservatism trap'); plt.tight_layout()
plt.savefig(f"{OUT}/fig2_hazard_trap.png"); plt.close()

# Fig 3: recovery frontier + Omega
E5=pd.read_csv(f"{OUT_DATA}/E5_recovery.csv"); E4c=pd.read_csv(f"{OUT_DATA}/E4c_omega.csv")
fig,ax=plt.subplots(1,2,figsize=(8,3.1))
ax[0].plot(E5.t_breach*100,E5.growth*100,'-',lw=1.5)
sel=E5[E5.pi_rec.isin([0.0,0.15,0.25,0.5,1.0])]
ax[0].plot(sel.t_breach*100,sel.growth*100,'o',ms=4,color='C3')
for _,r in sel.iterrows():
    ax[0].annotate(f"{r.pi_rec:.2f}",(r.t_breach*100,r.growth*100),fontsize=6.5,
                   xytext=(3,-6),textcoords='offset points')
ax[0].set_xlabel('time in breach of mandate (%)'); ax[0].set_ylabel('net growth (%/yr)')
ax[0].set_title('Recovery frontier (labels = $\\pi_{rec}$)')
ax[1].plot(E4c.Omega,E4c.net_growth_star*100,'o-',ms=4,lw=1.4)
ax[1].axhline(0,color='k',lw=.8); ax[1].axvline(3.1,color='C3',ls='--',lw=1.0)
ax[1].text(3.2,.25,'$\\Omega^*\\approx3.1$',fontsize=7,color='C3')
ax[1].set_xlabel('$\\Omega = 2\\lambda c/(dS^2)$'); ax[1].set_ylabel('best net growth (%/yr)')
ax[1].set_title('Sustainability of the commitment programme')
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_frontier_omega.png"); plt.close()
print("figures written")
