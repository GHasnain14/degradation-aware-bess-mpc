import warnings, pickle, numpy as np
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from run import simulate
from model import SYS

START, DAYS, NS = 180, 28, 12
FC = dict(Tamb=2.0, load=60.0, G=0.25)

def sample(i):
    rng = np.random.default_rng(1000 + i)
    pp = dict(UA=SYS['UA'] * rng.uniform(0.75, 1.25), C_th=SYS['C_th'] * rng.uniform(0.85, 1.15),
              R_cell_ref=SYS['R_cell_ref'] * rng.uniform(0.8, 1.3), cop_scale=rng.uniform(0.85, 1.15),
              alpha_sol=SYS['alpha_sol'] * rng.uniform(0.7, 1.3))
    ds = dict(cal=rng.uniform(0.8, 1.2), cyc=rng.uniform(0.8, 1.2), Ea_cal=rng.uniform(0.85, 1.15))
    return pp, ds

def job(a):
    group, ctrl, i = a
    pp, ds = sample(i)
    kw = dict(days=DAYS, start_day=START, seed=500 + i)
    if group in ('forecast', 'combined'):
        kw['fc_err'] = FC
    if group in ('params', 'combined'):
        kw['plant_params'] = pp; kw['deg_scale'] = ds
    if group == 'nominal':
        pass
    r = simulate(ctrl, 'hot', **kw)
    r.pop('rec', None)
    r.update(group=group, sample=i, pp=pp, ds=ds)
    return r

if __name__ == '__main__':
    jobs = [('nominal', c, 0) for c in ['EMPC', 'DA', 'DA-R']]
    for g in ['forecast', 'params', 'combined']:
        for i in range(NS):
            for c in ['EMPC', 'DA', 'DA-R']:
                jobs.append((g, c, i))
    res = []
    with Pool(2) as p:
        for k, r in enumerate(p.imap_unordered(job, jobs)):
            res.append(r)
            if k % 10 == 0:
                print(k, len(jobs), flush=True)
                pickle.dump(res, open('out/mc.pkl', 'wb'))
    pickle.dump(res, open('out/mc.pkl', 'wb'))
    print('done')
