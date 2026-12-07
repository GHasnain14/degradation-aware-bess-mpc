"""Electro-thermal and degradation model of a containerised LFP BESS.

Degradation model: Schimpe et al., J. Electrochem. Soc. 165(2) A181-A193 (2018),
parameters for the Sony/Murata US26650FTC1 LFP/graphite cell (3 Ah, 3.2 V).
Capacity loss is a fraction of nominal capacity; time in hours; throughput in Ah per cell.
"""
import numpy as np

RG = 8.314
F = 96485.0
TREF = 298.15

# ---------------- Degradation parameters (Schimpe et al. 2018) ----------------
DEG = dict(
    k_cal_ref=3.694e-4, Ea_cal=20592.0, alpha=0.384, k0=0.142, Ua_ref=0.123,
    xa0=8.5e-3, xa100=0.78,
    k_hT_ref=1.46e-4, Ea_hT=32699.0,
    k_lT_ref=4.01e-4, Ea_lT=55546.0, beta_lT=2.64, I_ref=3.0,
    k_lTh_ref=2.03e-6, Ea_lTh=2.3e5, beta_lTh=7.8, soc_ref_h=0.82,
    C0=3.0,
)


def anode_ocp(soc):
    """Graphite anode OCP (Safari & Delacourt fit, as used by Schimpe et al. 2018)."""
    x = DEG['xa0'] + np.asarray(soc) * (DEG['xa100'] - DEG['xa0'])
    return (0.6379 + 0.5416 * np.exp(-305.5309 * x)
            + 0.044 * np.tanh(-(x - 0.1958) / 0.1088)
            - 0.1978 * np.tanh((x - 1.0571) / 0.0854)
            - 0.6875 * np.tanh((x + 0.0117) / 0.0529)
            - 0.0175 * np.tanh((x - 0.5692) / 0.0875))


def k_cal(TK, soc):
    d = DEG
    fT = np.exp(-d['Ea_cal'] / RG * (1.0 / TK - 1.0 / TREF))
    fS = np.exp(d['alpha'] * F * (d['Ua_ref'] - anode_ocp(soc)) / (RG * TREF)) + d['k0']
    return d['k_cal_ref'] * fT * fS


def k_hT(TK):
    d = DEG
    return d['k_hT_ref'] * np.exp(-d['Ea_hT'] / RG * (1.0 / TK - 1.0 / TREF))


def k_lT(TK, Ich):
    d = DEG
    return (d['k_lT_ref'] * np.exp(d['Ea_lT'] / RG * (1.0 / TK - 1.0 / TREF))
            * np.exp(d['beta_lT'] * (Ich - d['I_ref']) / d['C0']))


def k_lTh(TK, Ich, soc):
    d = DEG
    on = 1.0 if soc > d['soc_ref_h'] else 0.0
    return (d['k_lTh_ref'] * np.exp(d['Ea_lTh'] / RG * (1.0 / TK - 1.0 / TREF))
            * np.exp(d['beta_lTh'] * (Ich - d['I_ref']) / d['C0']) * on)


def sqrt_step(Q, k, dx):
    """Advance a sqrt-law loss Q = k*sqrt(x) by dx with stress-varying k (virtual-x method)."""
    if k <= 0 or dx <= 0:
        return Q
    xv = (Q / k) ** 2
    return k * np.sqrt(xv + dx)


# ---------------- System parameters ----------------
SYS = dict(
    E_nom=1000.0,          # kWh
    P_max=500.0,           # kW (0.5C)
    V_cell=3.2, C_cell=3.0,
    R_cell_ref=0.025,      # ohm per cell at 25 C (incl. interconnects; assumption)
    Ea_R=20000.0,          # J/mol, Arrhenius temperature dependence of resistance (assumption)
    eta_pcs=0.975,         # one-way power conversion efficiency
    soc_min=0.05, soc_max=0.95,
    C_th=11.0e3,           # kJ/K lumped heat capacity of cells + racks + air
    UA=120.0e-3,           # kW/K envelope conductance incl. infiltration
    alpha_sol=12.0,        # K, sol-air temperature rise per 1 kW/m2 irradiance
    Q_aux=1.0,             # kW constant internal heat from BMS/electronics/fans
    P_aux=1.0,             # kW auxiliary electric load (same as heat)
    Qc_max=25.0,           # kW thermal, HVAC cooling capacity
    Qh_max=15.0,           # kW thermal, heating capacity
    COP_h=2.5,             # heat-pump heating COP
    P_fan=0.4,             # kW HVAC fan power whenever HVAC is active (plant only)
    T_safe_hi=40.0, T_safe_lo=5.0,
)
SYS['N_cells'] = SYS['E_nom'] * 1000.0 / (SYS['V_cell'] * SYS['C_cell'])


def cop_cool(Tamb):
    """Cooling COP of the container air conditioner vs ambient temperature (assumption)."""
    return np.clip(3.2 + 0.10 * (35.0 - np.asarray(Tamb)), 2.0, 6.0)


def ocv_cell(soc):
    soc = np.clip(soc, 0.0, 1.0)
    return 3.25 + 0.10 * soc - 0.20 * np.exp(-25 * soc) + 0.10 * np.exp(-25 * (1 - soc))


def r_cell(TC):
    return SYS['R_cell_ref'] * np.exp(SYS['Ea_R'] / RG * (1.0 / (TC + 273.15) - 1.0 / TREF))


def cell_current(P_dc_kW, soc, TC):
    """Cell current (A, + discharge) for DC battery power P (kW, + discharge)."""
    n = SYS['N_cells']
    p = P_dc_kW * 1000.0 / n
    V = ocv_cell(soc)
    R = r_cell(TC)
    disc = V * V - 4 * R * p
    disc = max(disc, 0.0)
    return (V - np.sqrt(disc)) / (2 * R)


class Plant:
    """High-fidelity plant integrated with a 5-minute sub-step."""

    def __init__(self, soc0=0.5, T0=25.0, pre_hours=720.0, params=None, deg_scale=None):
        self.p = dict(SYS)
        if params:
            self.p.update(params)
        self.deg_scale = deg_scale or {}
        self.soc = soc0
        self.T = T0
        # pre-ageing: 30 days at 25 C / 50 % SOC, 30 FEC at 25 C and 0.5C
        self.Qcal = k_cal(TREF, 0.5) * np.sqrt(pre_hours)
        self.QhT = k_hT(TREF) * np.sqrt(2 * 3.0 * 30)
        self.QlT = k_lT(TREF, 1.5) * np.sqrt(3.0 * 30)
        self.QlTh = 0.0
        self.Q0 = self.loss()
        self.Tset_c, self.Tset_h = 25.0, 15.0
        self.log = []   # sub-step log of (T, soc, I) for lifetime projection

    def loss(self):
        return self.Qcal + self.QhT + self.QlT + self.QlTh

    def soh(self):
        return 1.0 - self.loss()

    def step(self, P_ch, P_dis, Qc, Qh, Tamb, G, dt_h=1.0, nsub=12):
        """Apply hourly set-points. P_ch/P_dis are AC-side kW. Returns energy flows (kWh)."""
        p = self.p
        h = dt_h / nsub
        out = dict(E_hvac=0.0, E_batt_loss=0.0, E_ch=0.0, E_dis=0.0, Qcal=0, QhT=0, QlT=0,
                   Tmax=-99, Tmin=99, E_ch_ac=0.0, E_dis_ac=0.0, safety=0)
        q0 = (self.Qcal, self.QhT, self.QlT, self.QlTh)
        for _ in range(nsub):
            cap = p['E_nom'] * self.soh()
            Pdc = P_dis / p['eta_pcs'] - P_ch * p['eta_pcs']  # + discharge (DC side)
            # energy limits
            if Pdc > 0:
                Pdc = min(Pdc, max(0.0, (self.soc - p['soc_min']) * cap / h))
            else:
                Pdc = max(Pdc, -max(0.0, (p['soc_max'] - self.soc) * cap / h))
            I = cell_current(Pdc, self.soc, self.T)
            R = r_cell(self.T)
            q_joule = I * I * R * p['N_cells'] / 1000.0  # kW
            E_int = (ocv_cell(self.soc) * I) * p['N_cells'] / 1000.0  # kW chemical
            # safety layer
            if Qc is None:   # conventional thermostat (proportional, 25 C cooling / 15 C heating)
                qc = float(np.clip(10.0 * (self.T - self.Tset_c), 0, p['Qc_max']))
                qh = float(np.clip(10.0 * (self.Tset_h - self.T), 0, p['Qh_max']))
            else:
                qc, qh = Qc, Qh
            if self.T > p['T_safe_hi']:
                qc = p['Qc_max']; out['safety'] += 1
            if self.T < p['T_safe_lo']:
                qh = p['Qh_max']; out['safety'] += 1
            Tsa = Tamb + p['alpha_sol'] * G
            dT = (q_joule + p['Q_aux'] + p['UA'] * (Tsa - self.T) - qc + qh) / p['C_th'] * 3600 * h
            # ageing over sub-step
            TK = self.T + 273.15
            s = self.deg_scale
            fEa = np.exp(-(s.get('Ea_cal', 1.0) - 1.0) * DEG['Ea_cal'] / RG * (1.0 / TK - 1.0 / TREF))
            self.Qcal = sqrt_step(self.Qcal, k_cal(TK, self.soc) * s.get('cal', 1.0) * fEa, h)
            Ah = abs(I) * h
            self.QhT = sqrt_step(self.QhT, k_hT(TK) * s.get('cyc', 1.0), Ah)
            if I < 0:
                Ich = -I
                self.QlT = sqrt_step(self.QlT, k_lT(TK, Ich) * s.get('cyc', 1.0), Ich * h)
                self.QlTh += k_lTh(TK, Ich, self.soc) * Ich * h
            self.log.append((self.T, self.soc, I))
            # states
            self.soc = self.soc - E_int * h / cap
            self.T = self.T + dT
            out['Tmax'] = max(out['Tmax'], self.T)
            out['Tmin'] = min(out['Tmin'], self.T)
            cop = cop_cool(Tamb) * p.get('cop_scale', 1.0)
            P_hvac = qc / cop + qh / p['COP_h'] + (p['P_fan'] if (qc > 0 or qh > 0) else 0.0)
            out['E_hvac'] += P_hvac * h
            out['E_batt_loss'] += q_joule * h
            # actual AC power realised
            if Pdc >= 0:
                out['E_dis_ac'] += Pdc * p['eta_pcs'] * h
            else:
                out['E_ch_ac'] += -Pdc / p['eta_pcs'] * h
        out['dQcal'] = self.Qcal - q0[0]
        out['dQhT'] = self.QhT - q0[1]
        out['dQlT'] = self.QlT - q0[2]
        out['dQlTh'] = self.QlTh - q0[3]
        return out
