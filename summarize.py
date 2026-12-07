import pickle, glob, numpy as np, sys
from run import project_lifetime
rows=[]
for f in sorted(glob.glob('out/main_*.pkl')):
    r=pickle.load(open(f,'rb'))
    tag=f.split('main_')[1].rsplit('_',1)[0]
    life=project_lifetime(r)
    rows.append((r['climate'],tag,r['dloss']*100,{k:v*100 for k,v in r['dQ'].items()},r['hvac_kWh'],r['grid_cost'],r['deg_cost'],r['total_cost'],r['viol_kWh'],r['viol_hours'],r['Tmean'],r['Tmax'],r['h_above35'],r['socmean'],r['fec'],life,r['runtime']/8760))
for x in rows:
    print(f"{x[0]:9s} {x[1]:10s} loss={x[2]:.3f}% cal={x[3]['cal']:.3f} hT={x[3]['hT']:.3f} lT={x[3]['lT']:.3f} lTh={x[3]['lTh']:.4f} hvac={x[4]:.0f} grid=${x[5]:.0f} deg=${x[6]:.0f} tot=${x[7]:.0f} viol={x[8]:.1f}kWh/{x[9]}h Tmean={x[10]:.1f} Tmax={x[11]:.1f} h>35={x[12]} soc={x[13]:.2f} EFC={x[14]:.0f} life={x[15]['life']:.1f}y loss10={x[15]['loss10']*100:.1f}% t/step={x[16]*1000:.0f}ms")
pickle.dump(rows,open('out/summary.pkl','wb'))
