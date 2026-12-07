"""Closed-loop simulation of the BESS with different controllers."""
import numpy as np, time, json, pickle, sys
from model import Plant, SYS, k_cal, k_hT, k_lT, k_lTh, sqrt_step
from profiles import make_profiles, P_LIM, P_EXPORT
from controllers import MPC, RuleBased

N_H = 24


def window(arr, k, n):
    idx = (np.arange(k, k + n)) % len(arr)
    return arr[idx]


def simulate(ctrl, climate='hot', days=365, start_day=0, fc_err=None, plant_params=None,
             deg_scale=None, seed=0, keep_log=False, verbose=False, mpc_kwargs=None):
    prof = make_profiles(climate, seed=1)
    H0 = start_day * 24
    H = days * 24
    rng = np.random.default_rng(seed)
    T0 = float(np.clip(prof['Tamb'][H0], 15, 30))
    plant = Plant(soc0=0.5, T0=T0, params=plant_params, deg_scale=deg_scale)
    if ctrl in ('EMPC', 'CC', 'DAP', 'DA', 'DA-R'):
        kw = dict(mpc_kwargs or {})
        if ctrl == 'DA-R':
            kw.setdefault('T_margin', 2.0); kw.setdefault('grid_margin', 30.0)
        mpc = MPC(mode='DA' if ctrl in ('DA', 'DA-R') else ctrl, N=N_H, **kw)
    else:
        rb = RuleBased()
    rec = {k: np.zeros(H) for k in ['pc', 'pd', 'qc', 'qh', 'T', 'Tmax', 'soc', 'grid', 'hvac',
                                    'Tamb', 'cost', 'viol', 'soh', 'price', 'netload']}
    dQ = dict(cal=0.0, hT=0.0, lT=0.0, lTh=0.0)
    t0 = time.time()
    # persistent forecast-error processes (AR(1) along the horizon), re-drawn every hour
    for i in range(H):
        k = H0 + i
        truth = dict(netload=window(prof['load'] - prof['pv'], k, N_H),
                     price=window(prof['price'], k, N_H),
                     Tamb=window(prof['Tamb'], k, N_H), G=window(prof['G'], k, N_H))
        f = dict(truth)
        if fc_err:
            lead = np.sqrt(np.arange(1, N_H + 1) / N_H)
            f['Tamb'] = truth['Tamb'] + fc_err.get('Tamb', 0) * lead * rng.standard_normal() \
                + 0.5 * fc_err.get('Tamb', 0) * lead * rng.standard_normal(N_H)
            f['netload'] = truth['netload'] + fc_err.get('load', 0) * lead * rng.standard_normal(N_H)
            f['G'] = np.clip(truth['G'] * (1 + fc_err.get('G', 0) * lead * rng.standard_normal()), 0, 1.1)
        ageing = dict(Qcal=plant.Qcal, QhT=plant.QhT, QlT=plant.QlT, soh=plant.soh())
        if ctrl == 'RB':
            pc, pd = rb.act(k, prof, plant.soc, plant.soh()); qc = qh = None
        else:
            pc, pd, qc, qh = mpc.solve(f, plant.soc, plant.T, ageing)
        out = plant.step(pc, pd, qc, qh, prof['Tamb'][k], prof['G'][k])
        for key in ('cal', 'hT', 'lT', 'lTh'):
            dQ[key] += out['dQ' + key]
        net = prof['load'][k] - prof['pv'][k] + out['E_ch_ac'] - out['E_dis_ac'] + out['E_hvac'] + SYS['P_aux']
        cost = prof['price'][k] * max(net, 0) - P_EXPORT * max(-net, 0)
        rec['pc'][i] = out['E_ch_ac']; rec['pd'][i] = out['E_dis_ac']
        rec['qc'][i] = qc if qc is not None else np.nan
        rec['qh'][i] = qh if qh is not None else np.nan
        rec['T'][i] = plant.T; rec['Tmax'][i] = out['Tmax']; rec['soc'][i] = plant.soc
        rec['grid'][i] = net; rec['hvac'][i] = out['E_hvac']; rec['Tamb'][i] = prof['Tamb'][k]
        rec['cost'][i] = cost; rec['viol'][i] = max(net - P_LIM, 0); rec['soh'][i] = plant.soh()
        rec['price'][i] = prof['price'][k]; rec['netload'][i] = prof['load'][k] - prof['pv'][k]
        if verbose and i % 500 == 0:
            print(ctrl, climate, i, round(time.time() - t0, 1), 's', 'T', round(plant.T, 1), 'soc', round(plant.soc, 2),
                  'loss', round(plant.loss() * 100, 3), flush=True)
    res = dict(ctrl=ctrl, climate=climate, days=days, start_day=start_day,
               grid_cost=rec['cost'].sum(), viol_kWh=rec['viol'].sum(), viol_hours=int((rec['viol'] > 1).sum()),
               hvac_kWh=rec['hvac'].sum(), dloss=plant.loss() - plant.Q0, dQ=dQ,
               Tmean=rec['T'].mean(), Tmax=rec['Tmax'].max(), h_above35=int((rec['Tmax'] > 35).sum()),
               socmean=rec['soc'].mean(), fec=(rec['pd'].sum() + rec['pc'].sum()) / 2 / SYS['E_nom'],
               runtime=time.time() - t0)
    res['deg_cost'] = res['dloss'] * 1.5e6
    res['total_cost'] = res['grid_cost'] + res['deg_cost']
    if keep_log:
        res['rec'] = rec
        res['log'] = np.array(plant.log, dtype=np.float32)
        res['plant_end'] = dict(Qcal=plant.Qcal, QhT=plant.QhT, QlT=plant.QlT, QlTh=plant.QlTh)
    return res


def project_lifetime(res, eol=0.20, max_years=40, horizon=10):
    """Repeat the simulated annual stress profile until total loss reaches eol."""
    log = res['log'].astype(float)
    h = 1.0 / 12
    Qc, Qh, Ql, Qlh = (res['plant_end'][k] for k in ('Qcal', 'QhT', 'QlT', 'QlTh'))
    TK = log[:, 0] + 273.15; S = log[:, 1]; I = log[:, 2]
    kc = k_cal(TK, np.clip(S, 0, 1)); kh = k_hT(TK)
    Ich = np.clip(-I, 0, None)
    kl = k_lT(TK, Ich)
    klh = np.array([k_lTh(t, i, s) for t, i, s in zip(TK, Ich, S)])
    # effective (stress-averaged) sqrt-law coefficients over one year
    tv = len(log) * h
    keff_c = np.sqrt(np.sum(kc ** 2 * h) / tv)
    Ah = np.abs(I) * h; keff_h = np.sqrt(np.sum(kh ** 2 * Ah) / max(Ah.sum(), 1e-9))
    Ahc = Ich * h; keff_l = np.sqrt(np.sum(kl ** 2 * Ahc) / max(Ahc.sum(), 1e-9))
    lin = np.sum(klh * Ahc)
    year = 1.0 + res['days'] / 365.0 * 0  # already one simulated year
    yrs = 1.0
    loss10 = None
    q0 = res['plant_end']
    tot = Qc + Qh + Ql + Qlh
    life = None
    while yrs < max_years:
        prev = tot
        Qc = sqrt_step(Qc, keff_c, tv); Qh = sqrt_step(Qh, keff_h, Ah.sum())
        Ql = sqrt_step(Ql, keff_l, Ahc.sum()); Qlh += lin
        yrs += 1.0
        tot = Qc + Qh + Ql + Qlh
        if yrs == horizon:
            loss10 = tot
        if life is None and tot >= eol:
            life = yrs - 1 + (eol - prev) / (tot - prev)
        if life is not None and loss10 is not None:
            break
    return dict(life=life if life is not None else float('inf'), loss10=loss10)


if __name__ == '__main__':
    ctrl, climate, days = sys.argv[1], sys.argv[2], int(sys.argv[3])
    r = simulate(ctrl, climate, days, keep_log=True, verbose=True)
    with open(f'out/main_{ctrl}_{climate}.pkl', 'wb') as fh:
        pickle.dump(r, fh)
    print({k: v for k, v in r.items() if k not in ('rec', 'log')})
