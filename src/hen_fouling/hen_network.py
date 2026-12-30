"""Coupled 5-HEX crude-preheat network solver, Ebert-Panchal kinetics, and log I/O.

Heat-transfer effectiveness and LMTD evaluations delegate to the ``ht`` library
(Bell-calibrated TEMA E 1-2n shell-and-tube effectiveness via ``ht.hx.effectiveness_from_NTU``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ht
import ht.hx
import numpy as np
import pandas as pd

from hen_fouling.params import R_GAS, ExchangerSpec, TrainConfig

SECONDS_PER_DAY: float = 86400.0
SECONDS_PER_WEEK: float = 7.0 * SECONDS_PER_DAY
REQUIRED_LOG_COLUMNS: tuple[str, ...] = (
    "day",
    "hex_id",
    "m_hot",
    "m_cold",
    "T_h_in",
    "T_h_out",
    "T_c_in",
    "T_c_out",
)


@dataclass(frozen=True)
class ExchangerState:
    """Steady-state thermal and hydraulic output for a single heat exchanger."""

    hex_id: str
    bypassed: bool
    R_f: float  # m^2*K/W
    U: float  # W/(m^2*K)
    NTU: float
    Cr: float
    effectiveness: float
    T_h_in_C: float
    T_h_out_C: float
    T_c_in_C: float
    T_c_out_C: float
    Q_hot_W: float
    Q_cold_W: float
    LMTD_K: float
    F_corr: float
    Re_tube: float
    Pr_tube: float
    tau_w_Pa: float
    T_film_K: float
    dP_tube_Pa: float
    P_pump_W: float
    dRf_dt_s: float  # m^2*K/(W*s)


@dataclass(frozen=True)
class NetworkState:
    """Coupled steady-state snapshot across all exchangers and the fired furnace."""

    units: tuple[ExchangerState, ...]
    T_preheat_out_C: float
    Q_preheat_total_W: float
    Q_furnace_W: float
    P_pump_total_W: float
    max_unit_eb_rel_err: float
    network_eb_rel_err: float

    @property
    def R_f_vector(self) -> np.ndarray:
        return np.array([u.R_f for u in self.units], dtype=float)

    @property
    def Q_vector_W(self) -> np.ndarray:
        return np.array([u.Q_cold_W for u in self.units], dtype=float)


@dataclass(frozen=True)
class ScheduleSimulation:
    """Full exact nonlinear multi-week simulation for a given cleaning schedule."""

    name: str
    clean_matrix: np.ndarray  # shape (N, T), binary 0/1
    R_f_start: np.ndarray  # shape (N, T), R_f at start of each week (post-reset if cleaned)
    R_f_end: np.ndarray  # shape (N, T), R_f at end of each week
    Q_furnace_MW: np.ndarray  # shape (T,), time-weighted weekly average furnace duty
    Q_furnace_online_MW: np.ndarray  # shape (T,), furnace duty during normal run portion
    T_preheat_out_C: np.ndarray  # shape (T,), time-weighted weekly average preheat exit temp
    P_pump_kW: np.ndarray  # shape (T,), total tube-side pumping power
    fuel_cost_usd: float
    co2_cost_usd: float
    pumping_cost_usd: float
    cleaning_cost_usd: float
    downtime_fixed_usd: float
    bypass_fuel_co2_usd: float  # incremental fuel+CO2 already embedded inside fuel+co2 totals
    total_co2_tonnes: float
    n_cleans: int
    total_cost_usd: float  # fuel + co2 + pumping + cleaning + downtime_fixed


def _exchanger_effectiveness(
    spec: ExchangerSpec,
    R_f: float,
    m_cold: float,
    cp_cold: float,
    bypassed: bool,
) -> tuple[float, float, float, float]:
    """Return ``(U, NTU, Cr, eps)`` using ``ht.hx.effectiveness_from_NTU``."""
    if bypassed:
        return 0.0, 0.0, 0.0, 0.0
    U = 1.0 / (1.0 / spec.U_clean + max(0.0, R_f))
    C_min = float(ht.hx.calc_Cmin(spec.m_hot, m_cold, spec.cp_hot, cp_cold))
    Cr = float(ht.hx.calc_Cr(spec.m_hot, m_cold, spec.cp_hot, cp_cold))
    NTU = float(ht.hx.NTU_from_UA(U * spec.area_m2, C_min))
    eps = float(ht.hx.effectiveness_from_NTU(NTU, Cr, subtype="S&T", n_shell_tube=spec.n_shells))
    return U, NTU, Cr, eps


def _tube_hydraulics_and_kinetics(
    config: TrainConfig,
    spec: ExchangerSpec,
    R_f: float,
    T_c_bulk_K: float,
    Q_W: float,
    bypassed: bool,
    fouling_scale: float = 1.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute (Re, Pr, tau_w, T_film_K, dP_tube_Pa, P_pump_W, dRf_dt_s)."""
    if bypassed:
        return 0.0, 0.0, 0.0, T_c_bulk_K, 0.0, 0.0, 0.0

    crude = config.crude
    foul = spec.fouling
    delta_f = foul.k_foul * max(0.0, R_f)
    r_clean = 0.5 * spec.d_inner_m
    r_eff = max(0.5 * r_clean, r_clean - delta_f)
    d_eff = 2.0 * r_eff
    ratio = r_clean / r_eff

    A_flow = spec.flow_area_per_pass_m2 / (ratio ** 2)
    velocity = crude.mass_flow / (crude.density * A_flow)
    mu = crude.viscosity(T_c_bulk_K)
    Re = crude.density * velocity * d_eff / mu
    Pr = crude.cp * mu / crude.thermal_conductivity

    # Petukhov smooth-tube Darcy friction factor for turbulent flow (Re > 2300)
    if Re > 2300.0:
        f_darcy = (0.790 * math.log(Re) - 1.64) ** (-2)
    else:
        f_darcy = 64.0 / max(Re, 1.0)
    tau_w = (f_darcy / 8.0) * crude.density * (velocity ** 2)

    # Pressure-drop scaling relative to clean design point (accounts for constriction & viscosity)
    Re_clean = (
        crude.density
        * (crude.mass_flow / (crude.density * spec.flow_area_per_pass_m2))
        * spec.d_inner_m
        / crude.viscosity(crude.T_mu_ref_K)
    )
    f_clean = (0.790 * math.log(Re_clean) - 1.64) ** (-2)
    dP_tube = spec.dP_clean_Pa * (f_darcy / f_clean) * (ratio ** 5)
    P_pump = (crude.mass_flow / crude.density) * dP_tube / config.economics.pump_efficiency

    # Deposit-surface temperature from heat flux and tube-side convective resistance
    q_flux = Q_W / spec.area_m2
    h_eff = spec.h_cold_clean * (ratio ** 1.6)
    T_surface_K = T_c_bulk_K + q_flux / h_eff
    T_film_K = T_c_bulk_K + 0.55 * (T_surface_K - T_c_bulk_K)

    # Ebert-Panchal (1995) threshold fouling rate (deposition minus shear removal)
    dep = fouling_scale * foul.alpha * (Re ** (-0.66)) * (Pr ** (-0.33)) * math.exp(
        -foul.E_f / (R_GAS * T_film_K)
    )
    rem = foul.gamma * tau_w
    dRf_dt = max(0.0, dep - rem)
    return Re, Pr, tau_w, T_film_K, dP_tube, P_pump, dRf_dt


def solve_network(
    config: TrainConfig,
    R_f: np.ndarray | list[float],
    bypassed: set[str] | frozenset[str] = frozenset(),
    fouling_scale: float = 1.0,
) -> NetworkState:
    """Solve the coupled 5-HEX steady-state epsilon-NTU energy balance simultaneously.

    Variables are ``[T_h_out_0..N-1, T_c_out_0..N-1]``. Even with hot-side recycle
    coupling (e.g., E4 hot outlet feeding E2 hot inlet), the fixed-``U`` epsilon-NTU
    network is an exact linear system solved directly via ``np.linalg.solve``.
    """
    n = len(config.exchangers)
    R_f_arr = np.asarray(R_f, dtype=float)
    if R_f_arr.shape != (n,):
        raise ValueError(f"Expected R_f shape ({n},), got {R_f_arr.shape}.")

    C_cold = config.crude.C_cold
    A_mat = np.zeros((2 * n, 2 * n), dtype=float)
    b_vec = np.zeros(2 * n, dtype=float)

    params_cache: list[tuple[float, float, float, float, bool]] = []
    for i, spec in enumerate(config.exchangers):
        is_byp = spec.hex_id in bypassed
        U, NTU, Cr, eps = _exchanger_effectiveness(
            spec, float(R_f_arr[i]), config.crude.mass_flow, config.crude.cp, is_byp
        )
        params_cache.append((U, NTU, Cr, eps, is_byp))

        C_hot = spec.C_hot
        C_min = min(C_hot, C_cold)
        ah = eps * C_min / C_hot  # fraction of (T_h_in - T_c_in) dropped on hot side
        ac = eps * C_min / C_cold  # fraction of (T_h_in - T_c_in) gained on cold side

        row_h = i
        row_c = n + i

        # Hot outlet equation: T_h_out[i] - (1 - ah)*T_h_in[i] - ah*T_c_in[i] = 0
        A_mat[row_h, i] += 1.0
        if spec.hot_upstream_id is not None:
            j_h = config.index_of(spec.hot_upstream_id)
            A_mat[row_h, j_h] -= 1.0 - ah
        else:
            b_vec[row_h] += (1.0 - ah) * float(spec.T_h_in_C)

        if spec.cold_upstream_id is not None:
            j_c = config.index_of(spec.cold_upstream_id)
            A_mat[row_h, n + j_c] -= ah
        else:
            b_vec[row_h] += ah * config.crude.T_in_C

        # Cold outlet equation: T_c_out[i] - ac*T_h_in[i] - (1 - ac)*T_c_in[i] = 0
        A_mat[row_c, n + i] += 1.0
        if spec.hot_upstream_id is not None:
            j_h = config.index_of(spec.hot_upstream_id)
            A_mat[row_c, j_h] -= ac
        else:
            b_vec[row_c] += ac * float(spec.T_h_in_C)

        if spec.cold_upstream_id is not None:
            j_c = config.index_of(spec.cold_upstream_id)
            A_mat[row_c, n + j_c] -= 1.0 - ac
        else:
            b_vec[row_c] += (1.0 - ac) * config.crude.T_in_C

    sol = np.linalg.solve(A_mat, b_vec)
    T_h_out = sol[:n]
    T_c_out = sol[n:]

    units: list[ExchangerState] = []
    max_unit_err = 0.0
    total_Q_hot = 0.0
    total_Q_cold = 0.0
    total_P_pump = 0.0

    for i, spec in enumerate(config.exchangers):
        U, NTU, Cr, eps, is_byp = params_cache[i]
        T_h_in = (
            float(T_h_out[config.index_of(spec.hot_upstream_id)])
            if spec.hot_upstream_id is not None
            else float(spec.T_h_in_C)
        )
        T_c_in = (
            float(T_c_out[config.index_of(spec.cold_upstream_id)])
            if spec.cold_upstream_id is not None
            else config.crude.T_in_C
        )
        tho = float(T_h_out[i])
        tco = float(T_c_out[i])
        Q_hot = spec.C_hot * (T_h_in - tho)
        Q_cold = C_cold * (tco - T_c_in)

        if is_byp or Q_cold <= 1e-9:
            lmtd = 0.0
            f_corr = 1.0
        else:
            lmtd = float(ht.LMTD(T_h_in, tho, T_c_in, tco, counterflow=True))
            f_corr = float(ht.hx.F_LMTD_Fakheri(T_h_in, tho, T_c_in, tco, shells=spec.n_shells))

        T_c_bulk_K = 273.15 + 0.5 * (T_c_in + tco)
        Re, Pr, tau_w, T_film_K, dP_tube, P_pump, dRf_dt = _tube_hydraulics_and_kinetics(
            config=config,
            spec=spec,
            R_f=float(R_f_arr[i]),
            T_c_bulk_K=T_c_bulk_K,
            Q_W=Q_cold,
            bypassed=is_byp,
            fouling_scale=fouling_scale,
        )

        denom = max(abs(Q_hot), abs(Q_cold), C_cold)
        unit_err = abs(Q_hot - Q_cold) / denom
        max_unit_err = max(max_unit_err, unit_err)
        total_Q_hot += Q_hot
        total_Q_cold += Q_cold
        total_P_pump += P_pump

        units.append(
            ExchangerState(
                hex_id=spec.hex_id,
                bypassed=is_byp,
                R_f=0.0 if is_byp else float(R_f_arr[i]),
                U=U,
                NTU=NTU,
                Cr=Cr,
                effectiveness=eps,
                T_h_in_C=T_h_in,
                T_h_out_C=tho,
                T_c_in_C=T_c_in,
                T_c_out_C=tco,
                Q_hot_W=Q_hot,
                Q_cold_W=Q_cold,
                LMTD_K=lmtd,
                F_corr=f_corr,
                Re_tube=Re,
                Pr_tube=Pr,
                tau_w_Pa=tau_w,
                T_film_K=T_film_K,
                dP_tube_Pa=dP_tube,
                P_pump_W=P_pump,
                dRf_dt_s=dRf_dt,
            )
        )

    # Identify final crude exit (unit not feeding another unit's cold_upstream_id)
    cold_parents = {e.cold_upstream_id for e in config.exchangers if e.cold_upstream_id is not None}
    exit_indices = [i for i, e in enumerate(config.exchangers) if e.hex_id not in cold_parents]
    if len(exit_indices) != 1:
        raise ValueError("Expected a single crude-side terminal exchanger.")
    T_preheat_out_C = float(T_c_out[exit_indices[0]])
    Q_furnace_W = C_cold * max(0.0, config.crude.T_target_C - T_preheat_out_C)

    # Overall crude-side balance: Q_preheat_total + Q_furnace == C_cold * (T_target - T_in)
    Q_req_W = C_cold * (config.crude.T_target_C - config.crude.T_in_C)
    net_err = max(
        abs(total_Q_hot - total_Q_cold) / max(total_Q_hot, 1.0),
        abs((total_Q_cold + Q_furnace_W) - Q_req_W) / max(Q_req_W, 1.0),
    )

    return NetworkState(
        units=tuple(units),
        T_preheat_out_C=T_preheat_out_C,
        Q_preheat_total_W=total_Q_cold,
        Q_furnace_W=Q_furnace_W,
        P_pump_total_W=total_P_pump,
        max_unit_eb_rel_err=max_unit_err,
        network_eb_rel_err=net_err,
    )


def kern_seaton_reference(spec: ExchangerSpec, weeks: np.ndarray) -> np.ndarray:
    """Kern-Seaton (1959) asymptotic fouling curve R_f*(1 - exp(-t / tau_KS))."""
    foul = spec.fouling
    return foul.R_f_resid + (foul.R_f_asym - foul.R_f_resid) * (
        1.0 - np.exp(-np.asarray(weeks, dtype=float) / foul.tau_ks_weeks)
    )


def integrate_fouling(
    config: TrainConfig,
    R_f_start: np.ndarray,
    duration_s: float,
    bypassed: set[str] | frozenset[str] = frozenset(),
    fouling_scale: float = 1.0,
    n_substeps: int = 7,
) -> np.ndarray:
    """Advance ``R_f`` over ``duration_s`` using RK4 integration of Ebert-Panchal kinetics.

    Enforces the Kern-Seaton asymptotic ceiling ``R_f <= R_f_asym`` and freezes
    bypassed units during offline cleaning windows.
    """
    rf = np.asarray(R_f_start, dtype=float).copy()
    caps = np.array([e.fouling.R_f_asym for e in config.exchangers], dtype=float)
    byp_mask = np.array([e.hex_id in bypassed for e in config.exchangers], dtype=bool)
    dt = duration_s / max(1, n_substeps)

    def _rhs(state_rf: np.ndarray) -> np.ndarray:
        net = solve_network(config, state_rf, bypassed=bypassed, fouling_scale=fouling_scale)
        rates = np.array([u.dRf_dt_s for u in net.units], dtype=float)
        rates[byp_mask] = 0.0
        at_cap = state_rf >= caps
        rates[at_cap] = 0.0
        return rates

    for _ in range(max(1, n_substeps)):
        k1 = _rhs(rf)
        k2 = _rhs(np.minimum(caps, rf + 0.5 * dt * k1))
        k3 = _rhs(np.minimum(caps, rf + 0.5 * dt * k2))
        k4 = _rhs(np.minimum(caps, rf + dt * k3))
        rf = np.minimum(caps, rf + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    return rf


def simulate_schedule(
    config: TrainConfig,
    clean_matrix: np.ndarray,
    name: str = "schedule",
    R_f_init: np.ndarray | None = None,
    fouling_scale: float = 1.0,
    fuel_price_override: float | None = None,
    clean_cost_scale: float = 1.0,
) -> ScheduleSimulation:
    """Run exact nonlinear 5-HEX multi-week simulation for a binary cleaning matrix (N, T)."""
    n = len(config.exchangers)
    T = config.economics.horizon_weeks
    z = np.asarray(clean_matrix, dtype=int)
    if z.shape != (n, T):
        raise ValueError(f"Expected clean_matrix shape ({n}, {T}), got {z.shape}.")

    econ = config.economics
    fuel_price = econ.fuel_price_usd_per_gj if fuel_price_override is None else fuel_price_override
    rf = (
        np.array([e.fouling.R_f_resid for e in config.exchangers], dtype=float)
        if R_f_init is None
        else np.asarray(R_f_init, dtype=float).copy()
    )

    R_f_start = np.zeros((n, T), dtype=float)
    R_f_end = np.zeros((n, T), dtype=float)
    Q_furn_MW = np.zeros(T, dtype=float)
    Q_furn_online_MW = np.zeros(T, dtype=float)
    T_out_C = np.zeros(T, dtype=float)
    P_pump_kW = np.zeros(T, dtype=float)

    fuel_cost = 0.0
    co2_cost = 0.0
    pump_cost = 0.0
    clean_cost = 0.0
    downtime_fixed = 0.0
    bypass_incremental_fuel_co2 = 0.0
    total_co2_t = 0.0
    n_cleans = 0

    gj_cost_per_W_s = 1e-9 / econ.furnace_efficiency
    co2_t_per_W_s = gj_cost_per_W_s * econ.co2_ef_t_per_gj
    fuel_usd_per_W_s = gj_cost_per_W_s * fuel_price
    co2_usd_per_W_s = co2_t_per_W_s * econ.carbon_price_usd_per_t
    elec_usd_per_W_s = econ.elec_price_usd_per_kwh / 3.6e6

    for t in range(T):
        cleaned_idx = [i for i in range(n) if z[i, t] == 1]
        bypassed_ids = frozenset(config.exchangers[i].hex_id for i in cleaned_idx)
        for i in cleaned_idx:
            rf[i] = config.exchangers[i].fouling.R_f_resid
            clean_cost += config.exchangers[i].cleaning_cost_usd * clean_cost_scale
            downtime_fixed += econ.downtime_fixed_usd_per_event
            n_cleans += 1

        R_f_start[:, t] = rf
        if cleaned_idx:
            down_days = max(config.exchangers[i].downtime_days for i in cleaned_idx)
            f_down = min(1.0, down_days / 7.0)
        else:
            f_down = 0.0
        t_down_s = f_down * SECONDS_PER_WEEK
        t_on_s = (1.0 - f_down) * SECONDS_PER_WEEK

        # Online portion: midpoint-accurate thermal integration
        st_start = solve_network(config, rf, fouling_scale=fouling_scale)
        rf_next = integrate_fouling(
            config, rf, t_on_s, bypassed=frozenset(), fouling_scale=fouling_scale, n_substeps=5
        )
        st_end = solve_network(config, rf_next, fouling_scale=fouling_scale)
        Q_on_W = 0.5 * (st_start.Q_furnace_W + st_end.Q_furnace_W)
        T_on_C = 0.5 * (st_start.T_preheat_out_C + st_end.T_preheat_out_C)
        P_on_W = 0.5 * (st_start.P_pump_total_W + st_end.P_pump_total_W)

        if f_down > 0.0:
            st_byp = solve_network(config, rf, bypassed=bypassed_ids, fouling_scale=fouling_scale)
            Q_byp_W = st_byp.Q_furnace_W
            T_byp_C = st_byp.T_preheat_out_C
            P_byp_W = st_byp.P_pump_total_W
            bypass_incremental_fuel_co2 += (
                max(0.0, Q_byp_W - Q_on_W) * t_down_s * (fuel_usd_per_W_s + co2_usd_per_W_s)
            )
        else:
            Q_byp_W = 0.0
            T_byp_C = 0.0
            P_byp_W = 0.0

        Q_avg_W = (1.0 - f_down) * Q_on_W + f_down * Q_byp_W
        T_avg_C = (1.0 - f_down) * T_on_C + f_down * T_byp_C
        P_avg_W = (1.0 - f_down) * P_on_W + f_down * P_byp_W

        Q_furn_MW[t] = Q_avg_W * 1e-6
        Q_furn_online_MW[t] = Q_on_W * 1e-6
        T_out_C[t] = T_avg_C
        P_pump_kW[t] = P_avg_W * 1e-3

        fuel_cost += Q_avg_W * SECONDS_PER_WEEK * fuel_usd_per_W_s
        co2_cost += Q_avg_W * SECONDS_PER_WEEK * co2_usd_per_W_s
        total_co2_t += Q_avg_W * SECONDS_PER_WEEK * co2_t_per_W_s
        pump_cost += P_avg_W * SECONDS_PER_WEEK * elec_usd_per_W_s

        R_f_end[:, t] = rf_next
        rf = rf_next

    total_cost = fuel_cost + co2_cost + pump_cost + clean_cost + downtime_fixed
    return ScheduleSimulation(
        name=name,
        clean_matrix=z.copy(),
        R_f_start=R_f_start,
        R_f_end=R_f_end,
        Q_furnace_MW=Q_furn_MW,
        Q_furnace_online_MW=Q_furn_online_MW,
        T_preheat_out_C=T_out_C,
        P_pump_kW=P_pump_kW,
        fuel_cost_usd=fuel_cost,
        co2_cost_usd=co2_cost,
        pumping_cost_usd=pump_cost,
        cleaning_cost_usd=clean_cost,
        downtime_fixed_usd=downtime_fixed,
        bypass_fuel_co2_usd=bypass_incremental_fuel_co2,
        total_co2_tonnes=total_co2_t,
        n_cleans=n_cleans,
        total_cost_usd=total_cost,
    )


def generate_synthetic_log(
    config: TrainConfig,
    clean_matrix: np.ndarray | None = None,
    n_days: int | None = None,
    sigma_T_K: float = 0.5,
    seed: int = 42,
    fouling_scale: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate daily synthetic-disturbance operating log with true hidden ``R_f``.

    Returns ``(df_log, true_R_f)`` where ``df_log.attrs['provenance']`` is explicitly
    tagged ``'synthetic-disturbance'`` and ``true_R_f`` has shape ``(N, n_days)``.
    """
    n = len(config.exchangers)
    T_weeks = config.economics.horizon_weeks
    total_days = T_weeks * 7 if n_days is None else n_days
    rng = np.random.default_rng(seed)

    if clean_matrix is None:
        z = np.zeros((n, T_weeks), dtype=int)
    else:
        z = np.asarray(clean_matrix, dtype=int)

    rf = np.array([e.fouling.R_f_resid for e in config.exchangers], dtype=float)
    true_rf = np.zeros((n, total_days), dtype=float)
    rows: list[dict[str, object]] = []

    for day in range(total_days):
        week = day // 7
        is_week_start = (day % 7) == 0
        if is_week_start and week < z.shape[1]:
            for i in range(n):
                if z[i, week] == 1:
                    rf[i] = config.exchangers[i].fouling.R_f_resid

        true_rf[:, day] = rf
        st = solve_network(config, rf, fouling_scale=fouling_scale)
        for i, spec in enumerate(config.exchangers):
            u = st.units[i]
            noise = rng.normal(0.0, sigma_T_K, size=4)
            rows.append(
                {
                    "day": day,
                    "hex_id": spec.hex_id,
                    "m_hot": spec.m_hot,
                    "m_cold": config.crude.mass_flow,
                    "T_h_in": u.T_h_in_C + float(noise[0]),
                    "T_h_out": u.T_h_out_C + float(noise[1]),
                    "T_c_in": u.T_c_in_C + float(noise[2]),
                    "T_c_out": u.T_c_out_C + float(noise[3]),
                    "cleaned": int(is_week_start and week < z.shape[1] and z[i, week] == 1),
                    "R_f_true": float(rf[i]),
                }
            )
        rf = integrate_fouling(
            config, rf, SECONDS_PER_DAY, fouling_scale=fouling_scale, n_substeps=2
        )

    df = pd.DataFrame(rows)
    df.attrs["provenance"] = "synthetic-disturbance"
    df.attrs["seed"] = seed
    df.attrs["sigma_T_K"] = sigma_T_K
    return df, true_rf


def load_operating_log_csv(path: str | Path) -> pd.DataFrame:
    """Load an external Kaggle-style 5-HEX operating log CSV and validate its schema."""
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_LOG_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Operating log CSV {csv_path} missing required columns: {missing}")
    df = df.sort_values(["hex_id", "day"]).reset_index(drop=True)
    if "cleaned" not in df.columns:
        df["cleaned"] = 0
    df.attrs["provenance"] = "public-external-data"
    df.attrs["source_path"] = str(csv_path)
    return df
