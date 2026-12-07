import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
res = pickle.load(open('out/mc.pkl', 'rb'))
ctrls = ['EMPC', 'DA', 'DA-R']; names = {'EMPC': 'EMPC', 'DA': 'DA-MPC', 'DA-R': 'DA-R'}
groups = ['forecast', 'params', 'combined']; gl = {'forecast': 'Forecast errors', 'params': 'Parameter mismatch', 'combined': 'Combined'}
def get(g, c, key):
    return np.array([r[key] for r in sorted([r for r in res if r['group'] == g and r['ctrl'] == c], key=lambda r: r['sample'])])
nom = {c: [r for r in res if r['group'] == 'nominal' and r['ctrl'] == c][0] for c in ctrls}
metrics = [('dloss', 'Capacity loss in 28 days (%)', 100), ('hvac_kWh', 'HVAC energy (kWh)', 1), ('viol_kWh', 'Energy above grid limit (kWh)', 1), ('Tmax', 'Max battery temperature (°C)', 1)]
cols = {'EMPC': '#969696', 'DA': '#08519c', 'DA-R': '#6baed6'}
fig, ax = plt.subplots(1, 4, figsize=(13, 3.8))
print('| Group | Controller | Loss % mean [min-max] | HVAC kWh | Viol kWh mean [max] | Viol hours>1kW mean | Max hourly excess kW | Tmax max | total cost k$ |')
for m, (key, lab, sc) in enumerate(metrics):
    pos = 0
    for gi, g in enumerate(groups):
        for ci, c in enumerate(ctrls):
            v = get(g, c, key) * sc
            bp = ax[m].boxplot(v, positions=[gi * 4 + ci], widths=0.7, patch_artist=True, showfliers=True)
            for b in bp['boxes']: b.set_facecolor(cols[c]); b.set_edgecolor('k')
            for med in bp['medians']: med.set_color('k')
    for ci, c in enumerate(ctrls):
        ax[m].axhline(nom[c][key] * sc, color=cols[c], ls=':', lw=1)
    ax[m].set_xticks([1, 5, 9]); ax[m].set_xticklabels([gl[g] for g in groups], rotation=15, fontsize=8)
    ax[m].set_title(lab, fontsize=9.5, loc='left'); ax[m].grid(axis='y', alpha=0.3)
ax[2].axhline(0, color='k', lw=0.5)
handles = [plt.Rectangle((0, 0), 1, 1, fc=cols[c], ec='k') for c in ctrls]
fig.legend(handles, [names[c] for c in ctrls], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.text(0.01, -0.04, 'Hot climate, 28 summer days, 12 samples per group (same samples for each controller). Dotted lines: no uncertainty.', fontsize=8, color='gray')
fig.tight_layout(); fig.savefig('fig/fig5_mc.png', dpi=200, bbox_inches='tight')
for g in ['nominal'] + groups:
    for c in ctrls:
        rs = [r for r in res if r['group'] == g and r['ctrl'] == c]
        L = np.array([r['dloss'] for r in rs]) * 100; H = np.array([r['hvac_kWh'] for r in rs]); V = np.array([r['viol_kWh'] for r in rs])
        VH = np.array([r['viol_hours'] for r in rs]); T = np.array([r['Tmax'] for r in rs]); TC = np.array([r['total_cost'] for r in rs]) / 1e3
        h35 = np.array([r['h_above35'] for r in rs])
        print(f'| {g} | {names[c]} | {L.mean():.3f} [{L.min():.3f}-{L.max():.3f}] | {H.mean():.0f} [{H.min():.0f}-{H.max():.0f}] | {V.mean():.1f} [{V.max():.1f}] | {VH.mean():.1f} [{VH.max()}] | - | {T.max():.1f} (h>35 max {h35.max()}) | {TC.mean():.2f} [{TC.min():.2f}-{TC.max():.2f}] |')
