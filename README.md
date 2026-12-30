# hen-fouling-optimizer

Coupled 5-exchanger (`E1`–`E5`) crude-preheat fouling twin, hidden thermal fouling resistance $R_f(t)$ estimator, and multi-period `Pyomo` + `HiGHS` MILP cleaning-cycle scheduler.

## Process Topology and Governing Equations

Crude oil (`120 kg/s`, `cp = 2400 J/(kg·K)`) enters `E1` at `120 °C` and flows in series across five TEMA E shell-and-tube exchangers (`E1 -> E2 -> E3 -> E4 -> E5`) upstream of a fired furnace targeting `250 °C`. Hot streams include a cross-stage recycle (`E4` heavy-diesel outlet feeds `E2` hot inlet):

- `E1`: Kerosene product (`205 °C`)
- `E2`: Heavy diesel / AGO return (coupled from `E4` hot outlet)
- `E3`: HVGO pumparound (`275 °C`)
- `E4`: Heavy diesel / AGO feed (`310 °C`, feeds `E2`)
- `E5`: Vacuum residue (`355 °C`)

### 1. Coupled Network Energy Balance (`hen_network.py`)
Each unit applies `1/U_i = 1/U_clean,i + R_f,i` and calls `ht.hx.effectiveness_from_NTU(..., subtype="S&T", n_shell_tube=n_shells)` from the `ht` library (with `ht.LMTD` and `ht.hx.F_LMTD_Fakheri` cross-checks). Because fixed-`U` effectiveness relations are linear in stream temperatures, the entire coupled network—including the `E4 -> E2` recycle loop—solves simultaneously via a `10 × 10` linear system to machine precision (`< 1e-14` relative error). Bypassed exchangers during cleaning windows drop duty strictly to zero (`T_h_out = T_h_in`, `T_c_out = T_c_in`), transferring the lost heat load directly to the fired furnace.

### 2. Ebert–Panchal Fouling Kinetics and Hydraulics
Fouling resistance advances by RK4 integration of the Ebert–Panchal (1995) threshold fouling rate, bounded above by the Kern–Seaton (1959) asymptotic ceiling `R_f_asym`:

$$\frac{dR_f}{dt} = \max\left(0,\; \alpha\,\mathrm{Re}^{-0.66}\,\mathrm{Pr}^{-0.33}\exp\left(-\frac{E_f}{R\,T_{\mathrm{film}}}\right) - \gamma\,\tau_w\right)$$

Tube-side deposit thickness `delta_f = k_foul * R_f` constricts the effective inner diameter `d_eff = d_i - 2 * delta_f`, increasing Petukhov Darcy friction drop and pumping electricity cost. Crude viscosity follows an Andrade correlation `mu(T) = mu_ref * exp(B_mu * (1/T - 1/T_ref))`.

### 3. Hidden `R_f(t)` State Recovery (`rf_estimator.py`)
From noisy plant temperature logs (`sigma_T = 0.5 K`), the package benchmarks:
1. Naive instantaneous LMTD inversion (`Q_meas / (A * F * LMTD)`).
2. Errors-in-variables Extended Kalman Filter (EKF) and Rauch–Tung–Striebel (RTS) local-linear trend smoother over state `[R_f, dR_f/dt]`.

Measurement covariance accounts explicitly for inlet-sensor correlation in `y = [T_h_in - T_h_out, T_c_out - T_c_in]`. Continuous fouling segments split at cleaning resets (explicit `cleaned` flag or automatic step-drop detection), with physical non-negativity and monotonic projection between cleans.

### 4. Cleaning-Cycle MILP (`milp_scheduler.py`)
The 52-week scheduler formulates cleaning-age progression using continuous state variables `u[i, t]` (uncleaned since `t = 0`) and `y[i, t, a]` (age `a` weeks since last clean), driven solely by binary cleaning switches `z[i, t]`. Operating cost lookup tables are calibrated from the exact nonlinear 5-HEX network around a reference fouling state `R_f_ref` (two sequential re-centering passes) and solved globally with `Pyomo` + `appsi_highs` subject to:
- Crew limit: `sum_i z[i, t] <= 1` simultaneous cleaning per week.
- Minimum cycle gap: `6` weeks between consecutive cleanings of the same unit.
- Reset and bypass logic: cleaning resets `R_f -> R_f_resid` and bypasses the unit for `2` days (`2/7` week), incurring exact incremental furnace fuel, CO₂ penalty, cleaning fee, and fixed switching margin loss.

Every schedule is re-simulated on the exact nonlinear 5-HEX model; reported costs and savings come strictly from exact nonlinear evaluation, alongside the audited linearization gap.

## Verified Benchmark Results

All quantities below reproduce from `configs/crude_5hex_train.yaml` and `benchmarks/run_benchmarks.py` (`results/benchmark_summary.json`).

- **Clean operating point:** `T_preheat_out = 236.52 °C`, `Q_preheat = 33.56 MW`, `Q_furnace = 3.88 MW`
- **Energy balance residuals:** `1.04e-15` (max per-unit), `6.66e-16` (network-wide)
- **Sensor noise recovery (`sigma_T = 0.5 K`, `seed = 42`, `synthetic-disturbance`):**
  - Naive instantaneous LMTD mean rel. RMSE: `11.83%` (`E1: 28.1%`, `E2: 9.2%`, `E3: 8.7%`, `E4: 7.0%`, `E5: 6.3%`)
  - Causal EKF mean rel. RMSE: `3.62%`
  - RTS smoother mean rel. RMSE: **`1.89%`** (`E1: 4.2%`, `E2: 1.5%`, `E3: 1.5%`, `E4: 1.6%`, `E5: 0.7%`)
- **Exact nonlinear 52-week cost comparison (`fuel = $10.5/GJ`, `CO₂ = $55/t`, `eta = 0.85`):**

| Policy | Cleans | Fuel ($M/yr) | CO₂ Penalty ($M/yr) | Pumping ($k/yr) | Cleaning + Downtime ($k/yr) | Total Cost ($M/yr) | CO₂ (kt/yr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No-Clean | 0 | 4.492 | 1.320 | 41.8 | 0.0 | **5.854** | 24.00 |
| Calendar-20w | 12 | 3.038 | 0.893 | 36.8 | 399.0 | **4.366** | 16.23 |
| Calendar-13w | 18 | 2.753 | 0.809 | 35.9 | 600.0 | **4.198** | 14.71 |
| **HiGHS MILP** (`optimal`, 1.64% gap) | **17** | **2.590** | **0.761** | **35.7** | **588.0** | **3.975** | **13.84** |

HiGHS MILP saves **`$1.879M/yr` (`32.1%`, `10.16 kt CO₂/yr`)** over No-Clean and **`$222.8k/yr` (`5.3%`, `0.87 kt CO₂/yr`)** over Calendar-13w with one fewer cleaning shutdown, concentrating cleans on hotter fast-fouling units: `E1: [28]`, `E2: [13, 26, 39]`, `E3: [14, 27, 40]`, `E4: [11, 21, 31, 42]`, `E5: [8, 15, 22, 30, 38, 46]`.

## Figures

![Hidden R_f(t) recovery](results/figures/fig1_rf_recovery.png)
![Staggered cleaning Gantt and furnace duty](results/figures/fig2_gantt_cleaning_schedule.png)
![Exact nonlinear annual cost ablation](results/figures/fig3_cost_ablation.png)
![Sensitivity of MILP net savings](results/figures/fig4_sensitivity_fouling.png)

## Relation to Earlier Work

This repository extends two earlier heat-transfer tools with distinct scope:
- **`hx-bell-delaware-fouling`**: steady-state Bell–Delaware hydraulic/thermal sweep of a single shell-and-tube exchanger; no multi-unit network coupling, state estimation, or scheduling optimization.
- **`pinch-hen-textile-retrofit`**: static Pinch problem-table algorithm (PTA) and grand composite curve (GCC) utility targeting; no dynamic fouling ODEs, noisy sensor recovery, or maintenance scheduling.
- **`hen-fouling-optimizer`** (this repo): dynamic coupled 5-HEX preheat network twin with Ebert–Panchal kinetics, EKF/RTS hidden `R_f(t)` estimation, and multi-period `Pyomo` + `HiGHS` cleaning optimization audited by exact nonlinear re-simulation.

## Data Provenance

Every parameter, dataset, and figure carries an explicit provenance class:
- `literature-parameter` (`[PARAMETER_ASSUMPTION]`): Ebert–Panchal functional form (Ebert & Panchal, 1995), Kern–Seaton asymptotic ceiling (Kern & Seaton, 1959), and IPCC/EPA natural-gas CO₂ factor (`0.0561 t_CO2/GJ`). Specific preheat train areas, `U_clean`, deposit constants, and unit costs in `configs/crude_5hex_train.yaml` are representative refinery assumptions, not measurements from a specific commercial unit.
- `synthetic-disturbance`: daily benchmark temperature logs generated with fixed RNG seed (`seed=42`, `sigma_T=0.5 K`). These are synthetic test signals, not external plant measurements.
- `public-external-data`: supported through `load_operating_log_csv(path)` for external Kaggle-style CSV logs with columns `day, hex_id, m_hot, m_cold, T_h_in, T_h_out, T_c_in, T_c_out`.
- `mechanistic`: steady-state energy balances, RK4 fouling trajectories, and cost ablations.

## Model Scope and Limitations

- Bulk crude `cp`, density, and thermal conductivity are treated as constant across the preheat train; only viscosity varies with temperature via an Andrade fit.
- Shell-side fouling is neglected; fouling is modeled on the tube (crude) side only.
- Exchanger rating uses the TEMA E `1-2n` `ht.hx.effectiveness_from_NTU` correlation rather than full Bell–Delaware baffle-leakage and bypass geometry.
- Fuel gas price, carbon price, crude throughput, and feed temperatures are deterministic over the 52-week horizon.
- The MILP objective uses a separable additive decomposition centered at `R_f_ref` (`1.64%` gap against the exact nonlinear solve on the nominal case). Re-simulation validates every reported cost on the coupled nonlinear network.

## Quickstart

```bash
pip install -e ".[dev]"

# Recover R_f(t) from synthetic noisy logs (or supply --csv path/to/log.csv)
hen-fouling-opt estimate --sigma-T 0.5 --seed 42

# Solve 52-week cleaning schedule and compare against baselines
hen-fouling-opt optimize --calendar-weeks 13 --out-json results/opt_summary.json

# Reproduce tests, lint, benchmark summary, and figures
ruff check src tests benchmarks
pytest -v --cov=hen_fouling
python benchmarks/run_benchmarks.py
```

## References

- Ebert, W., & Panchal, C. B. (1995). Analysis of Exxon crude-oil-slip stream coking data. *Fouling Mitigation of Industrial Heat-Exchange Equipment*, Engineering Foundation Conference, San Luis Obispo, CA.
- Kern, D. Q., & Seaton, R. E. (1959). A theoretical analysis of thermal surface fouling. *British Chemical Engineering*, 4(5), 258–262.
- Bell, C., & Contributors. `ht`: Heat transfer component of Chemical Engineering Design Library (ChEDL).
