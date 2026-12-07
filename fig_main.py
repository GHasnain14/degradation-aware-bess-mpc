import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import project_lifetime
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
ctrls = ['RB', 'EMPC', 'CC', 'DAP', 'DA']
names = {'RB': 'RB', 'EMPC': 'EMPC', 'CC': 'CC-MPC', 'DAP': 'DAP-MPC', 'DA': 'DA-MPC'}
R = {(c, cl): pickle.load(open(f'out/main_{c}_{cl}.pkl', 'rb')) for c in ctrls for cl in ['hot', 'temperate']}
# ---- table
print('| Controller | Climate | Capacity loss (%) | HVAC energy (MWh) | Grid cost (k$) | Ageing cost (k$) | Total (k$) | Energy above limit (kWh) | Max hourly excess (kW) | Mean T (°C) | Mean SOC (%) | EFC | Loss after 10 y (%) |')
for cl in ['hot', 'temperate']:
    for c in ctrls:
        r = R[(c, cl)]; pl = project_lifetime(r)
        mx = r['rec']['viol'].max()
        print(f"| {names[c]} | {cl} | {r['dloss']*100:.2f} | {r['hvac_kWh']/1e3:.2f} | {r['grid_cost']/1e3:.1f} | {r['deg_cost']/1e3:.1f} | {r['total_cost']/1e3:.1f} | {r['viol_kWh']:.0f} | {mx:.1f} | {r['Tmean']:.1f} | {r['socmean']*100:.0f} | {r['fec']:.0f} | {pl['loss10']*100:.1f} |")
# ---- fig 3: loss breakdown + HVAC
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
mech = [('cal', 'Calendar', '#08519c'), ('hT', 'Cycle, high-T', '#6baed6'), ('lT', 'Cycle, low-T (plating)', '#fd8d3c')]
x = np.arange(len(ctrls)); w = 0.38
for j, cl in enumerate(['hot', 'temperate']):
    bottom = np.zeros(len(ctrls))
    for key, lab, col in mech:
        v = np.array([R[(c, cl)]['dQ'][key] * 100 + (R[(c, cl)]['dQ']['lTh'] * 100 if key == 'lT' else 0) for c in ctrls])
        ax[0].bar(x + (j - 0.5) * w, v, w * 0.92, bottom=bottom, color=col, alpha=1.0 if cl == 'hot' else 0.55,
                  label=lab if j == 0 else None, edgecolor='white', lw=0.5)
        bottom += v
    for xi, b in zip(x, bottom):
        ax[0].text(xi + (j - 0.5) * w, b + 0.06, f'{b:.2f}', ha='center', fontsize=7.5)
ax[0].set_xticks(x); ax[0].set_xticklabels([names[c] for c in ctrls])
ax[0].set_ylabel('Capacity loss in one year (%)')
ax[0].set_title('(a) Ageing by mechanism (left bar hot, right bar temperate)', loc='left', fontsize=9.5)
ax[0].legend(frameon=False, fontsize=8); ax[0].grid(axis='y', alpha=0.3)
for j, cl in enumerate(['hot', 'temperate']):
    v = [R[(c, cl)]['hvac_kWh'] / 1e3 for c in ctrls]
    ax[1].bar(x + (j - 0.5) * w, v, w * 0.92, color='#636363' if cl == 'hot' else '#bdbdbd', label=cl.capitalize() + ' climate')
    for xi, vv in zip(x, v):
        ax[1].text(xi + (j - 0.5) * w, vv + 0.15, f'{vv:.1f}', ha='center', fontsize=7.5)
ax[1].set_xticks(x); ax[1].set_xticklabels([names[c] for c in ctrls])
ax[1].set_ylabel('HVAC electricity in one year (MWh)')
ax[1].set_title('(b) DA-MPC spends more HVAC energy, not less', loc='left', fontsize=9.5)
ax[1].legend(frameon=False, fontsize=8); ax[1].grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig('fig/fig3_annual.png', dpi=200, bbox_inches='tight')
# ---- fig 4: 3-day summer trace (hot), EMPC vs DA
d0 = 196 * 24; d1 = d0 + 72
hrs = np.arange(72)
fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
for c, col, ls in [('EMPC', '#969696', '-'), ('DA', '#08519c', '-')]:
    rec = R[(c, 'hot')]['rec']
    ax[0].plot(hrs, rec['soc'][d0:d1] * 100, color=col, lw=2, label=names[c])
    ax[1].plot(hrs, rec['T'][d0:d1], color=col, lw=2, label=names[c])
    ax[2].plot(hrs, rec['hvac'][d0:d1], color=col, lw=2, label=names[c])
    ax[3].plot(hrs, rec['grid'][d0:d1], color=col, lw=2, label=names[c])
ax[1].plot(hrs, R[('DA', 'hot')]['rec']['Tamb'][d0:d1], color='#e6550d', lw=1, ls='--', label='Ambient')
ax[3].plot(hrs, R[('DA', 'hot')]['rec']['netload'][d0:d1], color='#e6550d', lw=1, ls='--', label='Net load (no battery)')
ax[3].axhline(620, color='k', lw=1, ls=':'); ax[3].text(1, 640, 'Grid limit 620 kW', fontsize=8)
pr = R[('DA', 'hot')]['rec']['price'][d0:d1]
for a in ax:
    for i in range(72):
        if pr[i] >= 0.28: a.axvspan(i, i + 1, color='#fee6ce', lw=0)
ax[0].set_ylabel('SOC (%)'); ax[1].set_ylabel('Temperature (°C)'); ax[2].set_ylabel('HVAC power (kW)'); ax[3].set_ylabel('Grid import (kW)')
ax[3].set_xlabel('Hour (3 summer days, hot climate; shaded = peak price)')
for a in ax: a.grid(alpha=0.3); a.legend(frameon=False, fontsize=8, loc='upper right', ncol=3)
ax[0].set_title('DA-MPC rests at low SOC, charges before the evening peak, and pauses cooling during peak-price hours', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig('fig/fig4_trace.png', dpi=200, bbox_inches='tight')
