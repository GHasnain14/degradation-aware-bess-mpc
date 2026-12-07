# Degradation-Aware MPC for Lithium-Ion Battery Energy Storage

Simulation code for the paper **"Degradation-Aware Model Predictive Control for Lithium-Ion Battery Energy Storage Systems: Coordinated Optimization of Battery Power, Thermal Management and Lifetime"** (draft, Dec 2026).

A 1 MWh / 500 kW LFP battery container sits behind the meter of a commercial site with 600 kWp of PV, a time-of-use tariff and a 620 kW grid import limit. Normally the energy management system (EMS) schedules the battery and a separate thermostat runs the cooling. Neither knows how temperature and state of charge (SOC) drive ageing. This project builds one convex MPC (**DA-MPC**) that decides battery power and HVAC cooling/heating together, using a temperature- and SOC-dependent ageing model.

> **Status:** research draft. Everything is simulation with synthetic inputs and several assumed thermal parameters. No field or hardware data.

## Main results (one simulated year, perfect forecasts)

| Controller | Climate | Capacity loss (%) | HVAC (MWh) | Total cost (k$) |
|---|---|---|---|---|
| RB (rule-based) | Hot | 4.87 | 7.46 | 515.8 |
| EMPC (economic MPC) | Hot | 4.36 | 7.62 | 494.0 |
| DAP-MPC (ageing-aware, thermostat cooling) | Hot | 1.12 | 7.44 | 474.3 |
| **DA-MPC (proposed)** | Hot | 1.14 | 10.41 | **465.8** |
| RB | Temperate | 4.25 | 1.80 | 461.9 |
| EMPC | Temperate | 3.91 | 1.88 | 442.1 |
| DAP-MPC | Temperate | 0.84 | 1.94 | 426.2 |
| **DA-MPC (proposed)** | Temperate | 1.18 | 5.91 | **419.1** |

Total cost = grid cost + ageing cost ($15,000 per percentage point of capacity lost).

What the results say:

- DA-MPC cuts capacity loss by **70-74 %** against EMPC and lowers total cost by **5.2-5.7 %**.
- **Most of the ageing benefit comes from keeping the battery near-empty when idle** (low resting SOC), not from cooling. DAP-MPC gets almost the same ageing reduction with a plain thermostat.
- Coordinating the HVAC adds a further **1.7-1.8 %** cost saving by moving cooling out of peak-price hours. It does **not** save cooling energy: HVAC use rises 37 % (hot) to about 3x (temperate), because cooling is cheaper than the ageing it prevents. Raising the lower temperature bound to 18-21 C removes most of that penalty at almost no ageing cost.
- Monte Carlo tests (forecast errors, +/-15-30 % plant-model mismatch) never changed the controller ranking. The weak point is the grid limit: ageing-aware control keeps little energy in reserve, so load forecast errors cause limit violations. A 30 kW constraint back-off (DA-R) removes about 87 % of them for a 0.4 % cost increase.

## How it works

- **Plant** (`model.py`): equivalent-circuit electrical model, one-node lumped container thermal model with an ambient-dependent HVAC efficiency, and the Schimpe et al. (2018) semi-empirical LFP ageing model (calendar, high-temperature cycle, low-temperature plating). Plant step is 5 minutes.
- **Controllers** (`controllers.py`): rule-based, EMPC, cycle-cost MPC (CC), DAP-MPC (ageing-aware power scheduling, thermostat cooling) and DA-MPC. Non-convex ageing terms are replaced by fitted convex surrogates and re-linearised every hour. Each hourly problem is a small conic program solved with CVXPY + Clarabel (about 30 ms per step according to the paper).
- **Inputs** (`profiles.py`): synthetic hourly load, PV, ambient temperature and tariff for a `hot` and a `temperate` climate. Fixed seeds, fully reproducible.

## Repository layout

| File | Purpose |
|---|---|
| `model.py` | Electro-thermal plant and ageing model, system parameters |
| `controllers.py` | RB, EMPC, CC, DAP and DA controllers |
| `profiles.py` | Synthetic input profiles for the two climates |
| `run.py` | Closed-loop simulation (`simulate`) and lifetime projection |
| `batch_main.py` | Runs the annual comparison for all controllers and both climates |
| `batch_mc.py` | Runs the Monte Carlo robustness study (28 summer days, 12 samples per group) |
| `summarize.py` | Prints the annual results table from the saved runs |
| `fig_model.py`, `fig_main.py`, `fig_mc.py` | Make Figures 2, 3-4 and 5 |
| `fig/` | Figures from the paper |

## Install

Python 3.10+ (not tested on every version).

```bash
pip install numpy scipy matplotlib cvxpy
```

## Reproduce the results

Run from the repository root. Results are written to `out/` (created below).

```bash
mkdir -p out

python batch_main.py     # annual runs, both climates (uses 2 processes)
python summarize.py      # prints the results table
python batch_mc.py       # Monte Carlo robustness study
python fig_model.py      # Fig. 2  (no simulation output needed)
python fig_main.py       # Figs. 3 and 4
python fig_mc.py         # Fig. 5
```

Single run: `python run.py <controller> <climate> <days>`, for example `python run.py DA hot 365`.
Controllers: `RB`, `EMPC`, `CC`, `DAP`, `DA`, `DA-R`. Climates: `hot`, `temperate`.

Each annual run is 8,760 MPC solves, so expect minutes per run, not seconds.

## Known limitations

- Simulation only, with synthetic inputs. Results depend on the tariff spread and the assumed battery cost ($300/kWh, end of life at 20 % loss).
- Thermal and HVAC parameters (`C_th`, `UA`, COP, fan power, cell resistance) are assumptions, not measurements.
- The controller's ageing surrogates come from the same model as the plant, so the mismatch study only partly tests a wrong ageing model.
- The ageing model is from one cell type, is validated above 80 % remaining capacity, and has no knee or resistance growth. The very long projected lives for DA-MPC are an artefact of extrapolating the square-root law and should not be used.
- The robustness study covers one 28-day summer window. Do not scale it to annual figures.

## Citation

Paper under preparation. Citation details will be added here.

```
Authors: Ghulam Hasnain
Title:   Degradation-Aware Model Predictive Control for Lithium-Ion Battery
         Energy Storage Systems: Coordinated Optimization of Battery Power,
         Thermal Management and Lifetime
Year:    2026 (draft)
```

The ageing model is from: M. Schimpe et al., "Comprehensive modeling of temperature-dependent degradation mechanisms in lithium iron phosphate batteries," J. Electrochem. Soc. 165(2), A181-A193 (2018).


## License

MIT License

Copyright (c) 2026 GHULAM HASNAIN

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
