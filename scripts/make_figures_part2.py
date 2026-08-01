import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from folq.model2 import P2, x_equilibrium
from run_part2_experiments import A_coef, eta_req, max_illiquid_share
plt.rcParams.update({"font.size":9,"figure.dpi":150,"axes.grid":True,"grid.alpha":.3})
OUT_DATA="../results"; OUT="../paper/figures"; p=P2()
A_t,_=A_coef(p); A_o,_=A_coef(p,S_Y=p.theta_Y/p.sigma_Y_obs)
w=np.linspace(0.02,0.45,400)
Pt=(1-p.d)**np.maximum(A_t/(w*p.sigma_Y)-1,0)
Po=(1-p.d)**np.maximum(A_o/(w*p.sigma_Y_obs)-1,0)

fig,ax=plt.subplots(1,3,figsize=(11.5,3.2))
ax[0].semilogy(w*100,Pt,lw=1.8,label='true $\\sigma_Y$')
ax[0].semilogy(w*100,Po,lw=1.8,ls='--',label='as reported (smoothed)')
ax[0].axhline(0.05,color='k',lw=.8,ls=':'); ax[0].text(3,0.058,'5% tolerance',fontsize=7)
ax[0].axvspan(27,30,color='C3',alpha=.15); ax[0].text(24.5,2e-4,'observed\n27-30%',fontsize=7,color='C3')
ax[0].set_xlabel('private-markets share $1-x$ (%)'); ax[0].set_ylabel('min attainable $P(D>d)$')
ax[0].set_title('Best achievable breach probability, $d=15\\%$'); ax[0].legend(fontsize=7)

for d,ls in [(0.10,':'),(0.15,'-'),(0.20,'--')]:
    eps=np.logspace(np.log10(0.005),np.log10(0.3),200)
    ax[1].plot(eps*100,max_illiquid_share(p,eps,d)*100,ls,lw=1.6,color='C0',
               label=f'true, $d$={d*100:.0f}%')
    ax[1].plot(eps*100,max_illiquid_share(p,eps,d,sig_Y=p.sigma_Y_obs,
               S_Y=p.theta_Y/p.sigma_Y_obs)*100,ls,lw=1.6,color='C1')
ax[1].set_xscale('log'); ax[1].set_xlabel('breach tolerance $\\varepsilon$ (%)')
ax[1].set_ylabel('max private-markets share (%)')
ax[1].set_title('Allocation ceiling (blue true, orange reported)'); ax[1].legend(fontsize=7)

for m,ls in [(0.0,'-'),(3.0,'--'),(6.0,':')]:
    q=P2(**{**p.__dict__,"m_procyc":m}); A,_=A_coef(q)
    D=np.linspace(0,0.30,200); z=1-D
    weq=np.clip(1-x_equilibrium(z,q),1e-6,1.0)
    et=A/(weq*q.sigma_Y)-1
    ax[2].plot(D*100,np.clip((1-q.d)**np.maximum(et,0),0,1),ls,lw=1.6,
               label=f'$m$={m:.0f}')
ax[2].set_xlabel('prevailing drawdown $D$ (%)'); ax[2].set_ylabel('$P(D>d)$ at equilibrium share')
ax[2].set_title('Procyclical squeeze of the liquid share'); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_2d.png"); plt.close()
print("ok")
