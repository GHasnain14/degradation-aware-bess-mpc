"""Controllers: rule-based (RB), economic MPC (EMPC), cycle-cost MPC (CC-MPC)
and the proposed degradation-aware, thermal-coordinated MPC (DA-MPC)."""
import numpy as np
import cvxpy as cp
from model import (SYS, DEG, RG, TREF, k_cal, k_hT, k_lT, cop_cool, r_cell, ocv_cell)
from profiles import P_LIM, P_EXPORT

W_CAP = 300.0 * SYS['E_nom'] / 0.20   # $ per unit (fraction) capacity loss (300 $/kWh, EOL at 20 % loss)
C_CYC = 300.0 * SYS['E_nom'] / (2 * SYS['E_nom'] * 6000)  # $/kWh throughput (6000-cycle rating)
ETA = SYS['eta_pcs'] * 0.985          # one-way efficiency used inside the MPC (PCS x battery)
V_NOM = 3.25

# ----- convex surrogates of the ageing model (fitted once) -----
_T = np.linspace(10, 45, 71)
_bT = np.polyfit(_T - 25.0, np.log(k_cal(_T + 273.15, 0.5) ** 2 / k_cal(TREF, 0.5) ** 2), 1)
B_T = _bT[0]                          # 1/K, slope of ln(k_cal^2) w.r.t. temperature
_S = np.linspace(0.05, 0.95, 91)
_g = (k_cal(TREF, _S) / k_cal(TREF, 0.5)) ** 2
G_COEF = np.polyfit(_S, _g, 2)          # quadratic fit (kept for reference only)


def _convex_pwl_fit():
    """Least-squares convex fit of g(S)=k_cal(S)^2/k_cal(0.5)^2 on [0,1]; returns PWL segments."""
    S = np.linspace(0.0, 1.0, 41)
    g = (k_cal(TREF, S) / k_cal(TREF, 0.5)) ** 2
    f = cp.Variable(len(S))
    w = np.where((S >= 0.05) & (S <= 0.95), 1.0, 0.2)
    cp.Problem(cp.Minimize(cp.sum(cp.multiply(w, cp.square(f - g)))), [cp.diff(f, 2) >= 0]).solve(solver=cp.CLARABEL)
    idx = list(range(0, 41, 4))
    Sb, fb = S[idx], f.value[idx]
    return [((fb[j + 1] - fb[j]) / (Sb[j + 1] - Sb[j]), fb[j] - (fb[j + 1] - fb[j]) / (Sb[j + 1] - Sb[j]) * Sb[j])
            for j in range(len(idx) - 1)]


G_PWL = _convex_pwl_fit()               # convex piecewise-linear g(S), 10 segments
GAMMA = 2 * DEG['beta_lT'] / DEG['C0']  # 1/A
# piecewise-linear interpolant of I*exp(GAMMA*(I-Iref)) on I in [0, 1.6] A (convex)
_I = np.linspace(0, 1.6, 7)
_h = _I * np.exp(GAMMA * (_I - DEG['I_ref']))
PWL = [((_h[j + 1] - _h[j]) / (_I[j + 1] - _I[j]), _h[j] - (_h[j + 1] - _h[j]) / (_I[j + 1] - _I[j]) * _I[j])
       for j in range(len(_I) - 1)]


def g_of(S):
    """Exact normalised squared calendar stress factor vs SOC at 25 C."""
    return (k_cal(TREF, np.clip(S, 0, 1)) / k_cal(TREF, 0.5)) ** 2


def g_pwl_epi(soc_var, n):
    y = cp.Variable(n)
    return y, [y >= m * soc_var + c0 for (m, c0) in G_PWL]


def thermostat(T, Tc=25.0, Th=15.0, k=10.0):
    qc = float(np.clip(k * (T - Tc), 0, SYS['Qc_max']))
    qh = float(np.clip(k * (Th - T), 0, SYS['Qh_max']))
    return qc, qh


class MPC:
    """Convex receding-horizon controller. mode in {'EMPC','CC','DA'}."""

    def __init__(self, mode='DA', N=24, Tmax=35.0, Tmin=15.0, grid_margin=0.0, T_margin=0.0):
        self.mode, self.N = mode, N
        n = N
        p = SYS
        self.dt = 1.0
        # parameters
        self.netload = cp.Parameter(n)
        self.price = cp.Parameter(n, nonneg=True)
        self.Tsa = cp.Parameter(n)
        self.icop = cp.Parameter(n, nonneg=True)
        self.aheat = cp.Parameter(n, nonneg=True)
        self.wH = cp.Parameter(n, nonneg=True)
        self.wL = cp.Parameter(n, nonneg=True)
        self.gbar = cp.Parameter(n, nonneg=True)
        self.hbar = cp.Parameter(n, nonneg=True)
        self.soc0 = cp.Parameter()
        self.T0 = cp.Parameter()
        self.invE = cp.Parameter(nonneg=True)
        self.plim = cp.Parameter()
        # variables
        pc = cp.Variable(n, nonneg=True); pd = cp.Variable(n, nonneg=True)
        gi = cp.Variable(n, nonneg=True); ge = cp.Variable(n, nonneg=True)
        s = cp.Variable(n, nonneg=True)
        soc = cp.Variable(n + 1)
        cons = [soc[0] == self.soc0, pc <= p['P_max'], pd <= p['P_max'],
                soc[1:] == soc[:-1] + self.invE * (ETA * pc - pd / ETA) * self.dt,
                soc[1:] >= p['soc_min'], soc[1:] <= p['soc_max'],
                gi <= self.plim + s, ge <= 2000]
        cost = (cp.sum(cp.multiply(self.price, gi)) - P_EXPORT * cp.sum(ge) + 5.0 * cp.sum(s)
                + 1e-4 * cp.sum(pc + pd))
        # terminal value of stored energy (avoid end-of-horizon emptying)
        cost += -0.08 * ETA * soc[n] / self.invE
        if mode == 'DA':
            qc = cp.Variable(n, nonneg=True); qh = cp.Variable(n, nonneg=True)
            T = cp.Variable(n + 1)
            sT = cp.Variable(n, nonneg=True)
            z = cp.Variable(n, nonneg=True)
            cons += [qc <= p['Qc_max'], qh <= p['Qh_max'], T[0] == self.T0,
                     T[1:] == T[:-1] + 3600 * self.dt / p['C_th'] * (
                         cp.multiply(self.aheat, pc + pd) + p['Q_aux']
                         + p['UA'] * (self.Tsa - T[:-1]) - qc + qh),
                     T[1:] <= Tmax - T_margin + sT, T[1:] >= Tmin - sT,
                     gi - ge == self.netload + pc - pd + cp.multiply(self.icop, qc)
                     + qh / p['COP_h'] + p['P_aux'] + p['P_fan'] * 0.5]
            # low-temperature (lithium plating) term: convex PWL of charge current
            Ich = pc * ETA * 1000.0 / (SYS['N_cells'] * V_NOM)
            for (m, c0) in PWL:
                cons += [z >= m * Ich + c0]
            y, ycons = g_pwl_epi(soc[1:], n)
            cons += ycons
            cal = (cp.multiply(self.gbar, cp.exp(B_T * (T[1:] - 25.0)))
                   + cp.multiply(self.hbar, y))
            cost += (cp.sum(cal) + cp.sum(cp.multiply(self.wH, pc + pd))
                     + cp.sum(cp.multiply(self.wL, z)) + 50.0 * cp.sum(sT))
            self.qc, self.qh, self.T = qc, qh, T
        else:
            # thermal management by thermostat (not modelled); HVAC load taken as forecast constant
            cons += [gi - ge == self.netload + pc - pd + p['P_aux'] + 2.0]
            if mode == 'CC':
                cost += C_CYC * cp.sum(pc + pd)
            if mode == 'DAP':   # degradation-aware power scheduling, thermostat cooling (ablation)
                z = cp.Variable(n, nonneg=True)
                Ich = pc * ETA * 1000.0 / (SYS['N_cells'] * V_NOM)
                for (m, c0) in PWL:
                    cons += [z >= m * Ich + c0]
                y, ycons = g_pwl_epi(soc[1:], n)
                cons += ycons
                cost += (cp.sum(cp.multiply(self.hbar, y))
                         + cp.sum(cp.multiply(self.wH, pc + pd)) + cp.sum(cp.multiply(self.wL, z)))
        self.pc, self.pd, self.soc, self.gi = pc, pd, soc, gi
        self.prob = cp.Problem(cp.Minimize(cost), cons)
        self.prev = None
        self.grid_margin = grid_margin

    def solve(self, f, soc0, T0, ageing):
        """f: dict of forecasts (arrays length N): netload, price, Tamb, G.
        ageing: dict Qcal,QhT,QlT,soh."""
        n = self.N
        p = SYS
        self.netload.value = f['netload']
        self.price.value = f['price']
        self.soc0.value = soc0
        self.T0.value = T0
        self.invE.value = 1.0 / (p['E_nom'] * ageing['soh'])
        self.plim.value = P_LIM - self.grid_margin
        Tsa = f['Tamb'] + p['alpha_sol'] * f['G']
        self.Tsa.value = Tsa
        self.icop.value = 1.0 / cop_cool(f['Tamb'])
        # linearisation trajectory from previous solution (shifted)
        if self.prev is not None:
            Pbar = np.r_[self.prev['P'][1:], self.prev['P'][-1]]
            Tbar = np.r_[self.prev['T'][2:], self.prev['T'][-1], self.prev['T'][-1]][:n]
            Sbar = np.r_[self.prev['S'][2:], self.prev['S'][-1], self.prev['S'][-1]][:n]
        else:
            Pbar = np.full(n, 0.4 * p['P_max']); Tbar = np.full(n, T0); Sbar = np.full(n, soc0)
        Tbar = np.clip(Tbar, 0, 50)
        # Joule-heat coefficient (kW heat per kW throughput), secant at Pbar
        Ibar = np.maximum(Pbar, 50.0) * 1000.0 / (SYS['N_cells'] * V_NOM)
        self.aheat.value = r_cell(Tbar) * Ibar * SYS['N_cells'] / (V_NOM * SYS['N_cells'])
        if self.mode == 'DAP':
            Tbar = np.full(n, 25.0)     # thermostat set-point assumed
        if self.mode in ('DA', 'DAP'):
            TK = Tbar + 273.15
            Qcal = max(ageing['Qcal'], 1e-4)
            k2ref = k_cal(TREF, 0.5) ** 2
            # marginal calendar loss per hour: k^2/(2Q); surrogate k^2 = k2ref*exp(B_T dT)*g(S)
            c = W_CAP * k2ref / (2 * Qcal) * self.dt
            self.gbar.value = c * np.maximum(g_of(Sbar), 1e-3)
            self.hbar.value = c * np.exp(B_T * (Tbar - 25.0))
            AhkW = 1000.0 / (SYS['N_cells'] * V_NOM) * self.dt   # cell Ah per kW over one step
            self.wH.value = W_CAP * k_hT(TK) ** 2 / (2 * max(ageing['QhT'], 1e-4)) * AhkW
            # low-T: dQ = kL(T,I)^2/(2Q) * I*dt; z ~ I*exp(GAMMA (I-Iref))
            kL2_noI = (DEG['k_lT_ref'] * np.exp(DEG['Ea_lT'] / RG * (1 / TK - 1 / TREF))) ** 2
            self.wL.value = W_CAP * kL2_noI / (2 * max(ageing['QlT'], 1e-4)) * self.dt
        else:
            for prm in (self.gbar, self.hbar, self.wH, self.wL):
                prm.value = np.zeros(n)
        try:
            self.prob.solve(solver=cp.CLARABEL, warm_start=True)
        except Exception:
            self.prob.solve(solver=cp.SCS)
        if self.pc.value is None:
            return 0.0, 0.0, None, None
        pc, pd = float(self.pc.value[0]), float(self.pd.value[0])
        P = self.pc.value + self.pd.value
        Tpred = self.T.value if self.mode == 'DA' else np.full(n + 1, T0)
        self.prev = dict(P=P, T=Tpred, S=self.soc.value)
        if self.mode == 'DA':
            return pc, pd, float(self.qc.value[0]), float(self.qh.value[0])
        return pc, pd, None, None


class RuleBased:
    """Conventional rule-based EMS: PV self-consumption, peak shaving, TOU arbitrage."""

    def act(self, k, prof, soc, soh):
        p = SYS
        h = prof['hour'][k]
        cap = p['E_nom'] * soh
        net = prof['load'][k] - prof['pv'][k] + p['P_aux'] + 3.0
        pc = pd = 0.0
        if net > P_LIM:
            pd = min(p['P_max'], net - P_LIM)
        elif net < 0:
            pc = min(p['P_max'], -net)
        elif prof['price'][k] >= 0.28 and soc > 0.2:
            pd = min(p['P_max'], net, (soc - 0.2) * cap)
        elif (h >= 22 or h < 6) and soc < 0.90:
            hours_left = (6 - h) % 24 if h < 6 else (24 - h) + 6
            need = (0.90 - soc) * cap / ETA
            pc = min(p['P_max'], need / max(hours_left, 1), max(0.0, P_LIM - net))
        return pc, pd
