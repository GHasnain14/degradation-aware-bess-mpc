import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import k_cal, k_hT, k_lT
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
T = np.linspace(0, 50, 201); TK = T + 273.15
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cols = ['#9ecae1', '#4292c6', '#08519c']
for s, c in zip([0.1, 0.5, 0.9], cols):
    ax[0].plot(T, 100 * k_cal(TK, s) * np.sqrt(8760), color=c, lw=2, label=f'SOC {int(s*100)}%')
ax[0].set_xlabel('Cell temperature (°C)'); ax[0].set_ylabel('Calendar capacity loss after 1 year (%)')
ax[0].set_title('(a) Calendar ageing: warmer and fuller is worse', loc='left', fontsize=10)
ax[0].legend(frameon=False); ax[0].grid(alpha=0.3)
res = {}
for cr, c in zip([0.25, 0.5, 1.0], cols):
    I = 3.0 * cr
    q = 100 * (k_hT(TK) * np.sqrt(6000) + k_lT(TK, I) * np.sqrt(3000))
    res[cr] = (T[np.argmin(q)], q.min())
    ax[1].plot(T, q, color=c, lw=2, label=f'charge {cr}C (min at {T[np.argmin(q)]:.0f} °C)')
ax[1].set_xlabel('Cell temperature (°C)'); ax[1].set_ylabel('Cycle capacity loss after 1000 EFC (%)')
ax[1].set_title('(b) Cycle ageing: an optimum temperature exists', loc='left', fontsize=10)
ax[1].set_ylim(0, 12); ax[1].legend(frameon=False); ax[1].grid(alpha=0.3)
fig.text(0.01, -0.02, 'Computed from the Schimpe et al. (2018) model [6]; fresh cell, constant conditions.', fontsize=8, color='gray')
fig.tight_layout(); fig.savefig('fig/fig2_ageing_maps.png', dpi=200, bbox_inches='tight')
print(res)
for s in [0.1,0.5,0.9]:
    print(s, [round(100*k_cal(t+273.15,s)*np.sqrt(8760),2) for t in [15,25,35,45]])
for cr in [0.25,0.5,1.0]:
    I=3*cr; print(cr,[round(100*(k_hT(t+273.15)*np.sqrt(6000)+k_lT(t+273.15,I)*np.sqrt(3000)),2) for t in [5,15,25,35,45]])
