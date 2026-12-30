"""Multi-period Pyomo + appsi_highs MILP cleaning-cycle scheduler.

Formulates the 52-week cleaning problem as a tight discrete cleaning-age network
MILP (continuous age-state variables ``y[i, t, a]`` and ``u[i, t]`` driven solely
by binary cleaning switches ``z[i, t]``) using piecewise-linearized furnace heat
loss curves ``Q_loss,i(R_f,i(a))`` calibrated against the exact nonlinear 5-HEX
network. Every solution is re-simulated on the exact nonlinear model so reported
savings represent true coupled network economics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo

from hen_fouling.hen_network import (
    SECONDS_PER_WEEK,
    ScheduleSimulation,
    integrate_fouling,
    simulate_schedule,
    solve_network,
)
from hen_fouling.params import TrainConfig


@dataclass(frozen=True)
class OptimizationResult:
    """MILP solver status, linearization audit, and exact nonlinear re-simulation."""

    termination_condition: str
    milp_predicted_cost_usd: float
    exact_sim: ScheduleSimulation
    linearization_gap_pct: float
    solver_time_s: float
    n_passes: int


def make_noclean_schedule(config: TrainConfig) -> np.ndarray:
    """Return zero cleaning matrix (run-to-end baseline)."""
    return np.zeros((len(config.exchangers), config.economics.horizon_weeks), dtype=int)


def make_calendar_schedule(config: TrainConfig, interval_weeks: int = 16) -> np.ndarray:
    """Construct a staggered fixed-interval calendar cleaning schedule obeying crew limit.

    Assigns initial offsets across exchangers so at most ``max_simultaneous_cleans``
    units are offline in any single week whenever ``interval_weeks >= N``.
    """
    n = len(config.exchangers)
    T = config.economics.horizon_weeks
    z = np.zeros((n, T), dtype=int)
    if interval_weeks < 1:
        raise ValueError("interval_weeks must be >= 1.")

    stride = max(1, interval_weeks // max(1, n))
    for i in range(n):
        t = max(2, interval_weeks - (n - 1 - i) * stride)
        while t < T - 2:
            while t < T - 2 and int(z[:, t].sum()) >= config.economics.max_simultaneous_cleans:
                t += 1
            if t < T - 2:
                z[i, t] = 1
            t += interval_weeks
    return z


def _calibrate_age_cost_tables(
    config: TrainConfig,
    R_f_ref: np.ndarray,
    R_f_init: np.ndarray,
    fouling_scale: float,
    fuel_price: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate weekly incremental operating cost tables for uncleaned and post-clean ages.

    Returns ``(cost_unclean[i, t], cost_clean_age[i, a], base_weekly_cost_sum)``.
    Each table entry evaluates the exact nonlinear 5-HEX network with unit ``i`` swept
    along its Ebert-Panchal trajectory while coupled neighbors sit at ``R_f_ref``.
    """
    n = len(config.exchangers)
    T = config.economics.horizon_weeks
    econ = config.economics

    gj_per_MW_week = 1e-3 * SECONDS_PER_WEEK / econ.furnace_efficiency
    usd_per_MW_week = gj_per_MW_week * (
        fuel_price + econ.co2_ef_t_per_gj * econ.carbon_price_usd_per_t
    )
    usd_per_kW_week = (SECONDS_PER_WEEK / 3600.0) * econ.elec_price_usd_per_kwh

    cost_unclean = np.zeros((n, T), dtype=float)
    cost_clean_age = np.zeros((n, T), dtype=float)

    # Center separable decomposition at R_f_ref so error vanishes at the nominal operating state
    st_ref = solve_network(config, R_f_ref, fouling_scale=fouling_scale)
    q_ref_MW = st_ref.Q_furnace_W * 1e-6
    p_ref_kW = st_ref.P_pump_total_W * 1e-3
    base_total_cost = T * (q_ref_MW * usd_per_MW_week + p_ref_kW * usd_per_kW_week)

    for i, spec in enumerate(config.exchangers):
        f_down = min(1.0, spec.downtime_days / 7.0)
        rf_probe = R_f_ref.copy()

        # 1) Uncleaned age trajectory starting from R_f_init[i]
        rf_u = float(R_f_init[i])
        for t in range(T):
            rf_probe[i] = rf_u
            st_s = solve_network(config, rf_probe, fouling_scale=fouling_scale)
            rf_next = float(
                integrate_fouling(
                    config,
                    rf_probe,
                    SECONDS_PER_WEEK,
                    fouling_scale=fouling_scale,
                    n_substeps=3,
                )[i]
            )
            rf_probe[i] = rf_next
            st_e = solve_network(config, rf_probe, fouling_scale=fouling_scale)
            q_mid = 0.5 * (st_s.Q_furnace_W + st_e.Q_furnace_W) * 1e-6
            p_mid = 0.5 * (st_s.P_pump_total_W + st_e.P_pump_total_W) * 1e-3
            cost_unclean[i, t] = (q_mid - q_ref_MW) * usd_per_MW_week + (
                p_mid - p_ref_kW
            ) * usd_per_kW_week
            rf_u = rf_next

        # 2) Post-clean age trajectory (a = 0 includes bypass fraction f_down)
        rf_c = spec.fouling.R_f_resid
        for a in range(T):
            t_on_s = (1.0 - f_down) * SECONDS_PER_WEEK if a == 0 else SECONDS_PER_WEEK
            rf_probe[i] = rf_c
            st_s = solve_network(config, rf_probe, fouling_scale=fouling_scale)
            rf_next = float(
                integrate_fouling(
                    config,
                    rf_probe,
                    t_on_s,
                    fouling_scale=fouling_scale,
                    n_substeps=3,
                )[i]
            )
            rf_probe[i] = rf_next
            st_e = solve_network(config, rf_probe, fouling_scale=fouling_scale)
            q_on = 0.5 * (st_s.Q_furnace_W + st_e.Q_furnace_W) * 1e-6
            p_on = 0.5 * (st_s.P_pump_total_W + st_e.P_pump_total_W) * 1e-3

            if a == 0 and f_down > 0.0:
                rf_probe[i] = spec.fouling.R_f_resid
                st_byp = solve_network(
                    config,
                    rf_probe,
                    bypassed=frozenset([spec.hex_id]),
                    fouling_scale=fouling_scale,
                )
                q_avg = (1.0 - f_down) * q_on + f_down * st_byp.Q_furnace_W * 1e-6
                p_avg = (1.0 - f_down) * p_on + f_down * st_byp.P_pump_total_W * 1e-3
            else:
                q_avg = q_on
                p_avg = p_on

            cost_clean_age[i, a] = (q_avg - q_ref_MW) * usd_per_MW_week + (
                p_avg - p_ref_kW
            ) * usd_per_kW_week
            rf_c = rf_next

    return cost_unclean, cost_clean_age, float(base_total_cost)


def _solve_single_age_milp(
    config: TrainConfig,
    cost_unclean: np.ndarray,
    cost_clean_age: np.ndarray,
    base_cost: float,
    clean_cost_scale: float,
    time_limit_s: float = 30.0,
) -> tuple[np.ndarray, float, str, float]:
    """Build and solve the tight discrete cleaning-age MILP via Pyomo + appsi_highs."""
    n = len(config.exchangers)
    T = config.economics.horizon_weeks
    econ = config.economics

    event_cost = np.array(
        [
            e.cleaning_cost_usd * clean_cost_scale + econ.downtime_fixed_usd_per_event
            for e in config.exchangers
        ],
        dtype=float,
    )

    # Index sets: reachable (i, t, a) with 0 <= a <= t < T
    yta_idx = [(i, t, a) for i in range(n) for t in range(T) for a in range(t + 1)]
    yta_prev_idx = [(i, t, a) for i in range(n) for t in range(1, T) for a in range(1, t + 1)]

    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(0, n - 1)
    m.T = pyo.RangeSet(0, T - 1)
    m.YTA = pyo.Set(initialize=yta_idx, dimen=3)
    m.YTA_PREV = pyo.Set(initialize=yta_prev_idx, dimen=3)

    # Only z[i, t] is binary; u and y are uniquely forced integral by flow conservation
    m.z = pyo.Var(m.I, m.T, domain=pyo.Binary)
    m.u = pyo.Var(m.I, m.T, domain=pyo.NonNegativeReals, bounds=(0.0, 1.0))
    m.y = pyo.Var(m.YTA, domain=pyo.NonNegativeReals, bounds=(0.0, 1.0))

    # Cleaning trigger links z[i, t] == y[i, t, 0]
    m.c_clean_link = pyo.Constraint(
        m.I, m.T, rule=lambda mod, i, t: mod.y[i, t, 0] == mod.z[i, t]
    )

    # Uncleaned path transitions
    m.c_u_init = pyo.Constraint(
        m.I, rule=lambda mod, i: mod.u[i, 0] == 1.0 - mod.z[i, 0]
    )
    m.c_u_step = pyo.Constraint(
        m.I,
        pyo.RangeSet(1, T - 1),
        rule=lambda mod, i, t: mod.u[i, t] <= mod.u[i, t - 1],
    )
    m.c_u_off = pyo.Constraint(
        m.I,
        pyo.RangeSet(1, T - 1),
        rule=lambda mod, i, t: mod.u[i, t] <= 1.0 - mod.z[i, t],
    )

    # Post-clean age progression (a >= 1 uniquely follows a - 1 if not cleaned at t)
    m.c_y_step = pyo.Constraint(
        m.YTA_PREV,
        rule=lambda mod, i, t, a: mod.y[i, t, a] <= mod.y[i, t - 1, a - 1],
    )
    m.c_y_off = pyo.Constraint(
        m.YTA_PREV,
        rule=lambda mod, i, t, a: mod.y[i, t, a] <= 1.0 - mod.z[i, t],
    )

    # Simplex: every exchanger occupies exactly one state in every week
    m.c_simplex = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda mod, i, t: mod.u[i, t] + sum(mod.y[i, t, a] for a in range(t + 1)) == 1.0,
    )

    # Maintenance crew capacity: at most max_simultaneous_cleans units offline per week
    m.c_crew = pyo.Constraint(
        m.T,
        rule=lambda mod, t: sum(mod.z[i, t] for i in mod.I) <= econ.max_simultaneous_cleans,
    )

    # Minimum cycle gap between consecutive cleanings of the same exchanger
    gap = econ.min_cycle_gap_weeks
    m.c_gap = pyo.Constraint(
        m.I,
        m.T,
        rule=lambda mod, i, t: sum(mod.z[i, s] for s in range(t, min(T, t + gap))) <= 1.0,
    )

    def _obj(mod: pyo.ConcreteModel) -> pyo.Expression:
        u_term = sum(float(cost_unclean[i, t]) * mod.u[i, t] for i in mod.I for t in mod.T)
        y_term = sum(float(cost_clean_age[i, a]) * mod.y[i, t, a] for i, t, a in mod.YTA)
        c_term = sum(float(event_cost[i]) * mod.z[i, t] for i in mod.I for t in mod.T)
        return base_cost + u_term + y_term + c_term

    m.obj = pyo.Objective(rule=_obj, sense=pyo.minimize)

    solver = pyo.SolverFactory("appsi_highs")
    solver.config.load_solution = False
    solver.options["time_limit"] = time_limit_s
    solver.options["mip_rel_gap"] = 1e-4

    t0 = time.perf_counter()
    res = solver.solve(m, tee=False)
    elapsed = time.perf_counter() - t0
    term = str(res.solver.termination_condition)
    if term.lower() not in {"optimal", "maxtimelimit", "feasible"}:
        raise RuntimeError(f"HiGHS returned no usable solution (termination={term}).")
    solver.load_vars()

    z_sol = np.zeros((n, T), dtype=int)
    for i in range(n):
        for t in range(T):
            val = pyo.value(m.z[i, t])
            z_sol[i, t] = 1 if (val is not None and val > 0.5) else 0
    obj_val = float(pyo.value(m.obj))
    return z_sol, obj_val, term, elapsed


def optimize_cleaning_schedule(
    config: TrainConfig,
    R_f_init: np.ndarray | None = None,
    n_passes: int = 2,
    fouling_scale: float = 1.0,
    fuel_price_override: float | None = None,
    clean_cost_scale: float = 1.0,
    time_limit_s: float = 30.0,
) -> OptimizationResult:
    """Solve sequential age-state MILP with Pyomo + appsi_highs and re-simulate nonlinearly."""
    econ = config.economics
    fuel_price = econ.fuel_price_usd_per_gj if fuel_price_override is None else fuel_price_override
    rf0 = (
        np.array([e.fouling.R_f_resid for e in config.exchangers], dtype=float)
        if R_f_init is None
        else np.asarray(R_f_init, dtype=float).copy()
    )

    noclean = simulate_schedule(
        config,
        make_noclean_schedule(config),
        name="No-Clean",
        R_f_init=rf0,
        fouling_scale=fouling_scale,
        fuel_price_override=fuel_price,
        clean_cost_scale=clean_cost_scale,
    )
    rf_ref = 0.5 * (rf0 + np.mean(noclean.R_f_end, axis=1))

    best_result: OptimizationResult | None = None
    total_time = 0.0

    for p in range(max(1, n_passes)):
        cost_u, cost_c, base_cost = _calibrate_age_cost_tables(
            config=config,
            R_f_ref=rf_ref,
            R_f_init=rf0,
            fouling_scale=fouling_scale,
            fuel_price=fuel_price,
        )
        z_sol, pred_cost, term, elapsed = _solve_single_age_milp(
            config=config,
            cost_unclean=cost_u,
            cost_clean_age=cost_c,
            base_cost=base_cost,
            clean_cost_scale=clean_cost_scale,
            time_limit_s=time_limit_s,
        )
        total_time += elapsed

        exact_sim = simulate_schedule(
            config,
            z_sol,
            name="HiGHS MILP",
            R_f_init=rf0,
            fouling_scale=fouling_scale,
            fuel_price_override=fuel_price,
            clean_cost_scale=clean_cost_scale,
        )
        gap_pct = 100.0 * abs(pred_cost - exact_sim.total_cost_usd) / max(
            exact_sim.total_cost_usd, 1.0
        )
        cand = OptimizationResult(
            termination_condition=term,
            milp_predicted_cost_usd=pred_cost,
            exact_sim=exact_sim,
            linearization_gap_pct=gap_pct,
            solver_time_s=total_time,
            n_passes=p + 1,
        )
        if best_result is None or exact_sim.total_cost_usd < best_result.exact_sim.total_cost_usd:
            best_result = cand

        # Re-center coupled neighbor fouling resistance for the next calibration pass
        rf_ref = np.mean(0.5 * (exact_sim.R_f_start + exact_sim.R_f_end), axis=1)

    assert best_result is not None
    return best_result
