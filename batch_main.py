import warnings, pickle, sys
warnings.filterwarnings('ignore')
from multiprocessing import Pool
from run import simulate

def job(args):
    ctrl, climate, kw, tag = args
    r = simulate(ctrl, climate, 365, keep_log=True, mpc_kwargs=kw)
    with open(f'out/main_{tag}_{climate}.pkl', 'wb') as fh:
        pickle.dump(r, fh)
    return tag, climate, r['runtime']

if __name__ == '__main__':
    import os
    jobs = []
    for clim in ['hot', 'temperate']:
        for c in ['DA', 'DAP', 'EMPC', 'CC', 'RB']:
            if not os.path.exists(f'out/main_{c}_{clim}.pkl') or c in ('DA', 'DAP'):
                jobs.append((c, clim, None, c))
    jobs += [('DA', 'hot', {'Tmin': 18.0}, 'DA_Tmin18'), ('DA', 'hot', {'Tmin': 21.0}, 'DA_Tmin21')]
    with Pool(2) as p:
        for out in p.imap_unordered(job, jobs):
            print(out, flush=True)
