"""Typed SI dataclasses and YAML loader for the 5-HEX crude-preheat train."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

R_GAS: float = 8.314462618  # J / (mol * K), CODATA 2018 exact


@dataclass(frozen=True)
class CrudeProperties:
    """Bulk thermophysical properties for the cold crude-oil stream (SI units)."""

    mass_flow: float  # kg/s
    cp: float  # J/(kg*K)
    density: float  # kg/m^3
    thermal_conductivity: float  # W/(m*K)
    mu_ref: float  # Pa*s at T_mu_ref
    T_mu_ref_K: float  # K
    B_mu_K: float  # Andrade viscosity activation constant, K
    T_in_C: float  # degC, crude inlet to E1
    T_target_C: float  # degC, furnace coil outlet target

    def __post_init__(self) -> None:
        if self.mass_flow <= 0 or self.cp <= 0 or self.density <= 0:
            raise ValueError("Crude mass_flow, cp, and density must be positive.")
        if self.thermal_conductivity <= 0 or self.mu_ref <= 0:
            raise ValueError("Crude conductivity and reference viscosity must be positive.")
        if self.T_target_C <= self.T_in_C:
            raise ValueError("T_target_C must exceed T_in_C.")

    @property
    def C_cold(self) -> float:
        """Cold stream heat-capacity rate, W/K."""
        return self.mass_flow * self.cp

    def viscosity(self, T_K: float) -> float:
        """Andrade correlation mu(T) = mu_ref * exp(B_mu * (1/T - 1/T_ref)), Pa*s."""
        import math

        T_clamped = max(250.0, min(800.0, float(T_K)))
        return self.mu_ref * math.exp(self.B_mu_K * (1.0 / T_clamped - 1.0 / self.T_mu_ref_K))


@dataclass(frozen=True)
class FoulingParams:
    """Ebert-Panchal (1995) threshold fouling and Kern-Seaton ceiling parameters."""

    alpha: float  # m^2*K / (W*s), pre-exponential deposition constant
    E_f: float  # J/mol, fouling activation energy
    gamma: float  # m^2*K / (W*s*Pa), shear removal coefficient
    R_f_resid: float  # m^2*K/W, residual fouling resistance after cleaning
    R_f_asym: float  # m^2*K/W, Kern-Seaton asymptotic ceiling
    tau_ks_weeks: float  # weeks, Kern-Seaton reference time constant
    k_foul: float  # W/(m*K), foulant layer thermal conductivity

    def __post_init__(self) -> None:
        if self.alpha < 0 or self.gamma < 0 or self.E_f < 0:
            raise ValueError("Fouling kinetic constants must be non-negative.")
        if not (0.0 <= self.R_f_resid < self.R_f_asym):
            raise ValueError("Require 0 <= R_f_resid < R_f_asym.")
        if self.k_foul <= 0 or self.tau_ks_weeks <= 0:
            raise ValueError("k_foul and tau_ks_weeks must be positive.")


@dataclass(frozen=True)
class ExchangerSpec:
    """Geometry, stream coupling, and clean thermal rating for one shell-and-tube unit."""

    hex_id: str
    service: str
    area_m2: float  # m^2, outer heat-transfer area
    U_clean: float  # W/(m^2*K), clean overall heat-transfer coefficient
    h_cold_clean: float  # W/(m^2*K), clean crude (tube-side) film coefficient
    m_hot: float  # kg/s
    cp_hot: float  # J/(kg*K)
    T_h_in_C: float | None  # degC, fixed feed temperature if hot_upstream_id is None
    hot_upstream_id: str | None  # upstream exchanger feeding this unit's hot inlet
    cold_upstream_id: str | None  # upstream exchanger feeding this unit's cold inlet
    n_shells: int  # TEMA E shell passes in series
    n_tubes: int  # total tubes across shell
    n_tube_passes: int  # tube passes per shell (even)
    d_inner_m: float  # m, clean tube inside diameter
    tube_length_m: float  # m, effective tube length per shell
    dP_clean_Pa: float  # Pa, clean tube-side pressure drop
    fouling: FoulingParams
    cleaning_cost_usd: float  # USD per cleaning event
    downtime_days: float  # days bypassed per cleaning event

    def __post_init__(self) -> None:
        if self.area_m2 <= 0 or self.U_clean <= 0 or self.h_cold_clean <= 0:
            raise ValueError(f"{self.hex_id}: area_m2, U_clean, h_cold_clean must be positive.")
        if self.m_hot <= 0 or self.cp_hot <= 0:
            raise ValueError(f"{self.hex_id}: m_hot and cp_hot must be positive.")
        if (self.T_h_in_C is None) == (self.hot_upstream_id is None):
            raise ValueError(
                f"{self.hex_id}: specify exactly one of T_h_in_C or hot_upstream_id."
            )
        if self.n_shells < 1 or self.n_tubes < 1 or self.n_tube_passes < 1:
            raise ValueError(f"{self.hex_id}: shell/tube counts must be >= 1.")
        if self.d_inner_m <= 0 or self.tube_length_m <= 0 or self.dP_clean_Pa < 0:
            raise ValueError(f"{self.hex_id}: invalid tube geometry or clean dP.")
        if self.cleaning_cost_usd < 0 or self.downtime_days < 0:
            raise ValueError(f"{self.hex_id}: cleaning cost and downtime must be non-negative.")

    @property
    def C_hot(self) -> float:
        """Hot stream heat-capacity rate, W/K."""
        return self.m_hot * self.cp_hot

    @property
    def flow_area_per_pass_m2(self) -> float:
        """Clean tube-side cross-sectional flow area per pass, m^2."""
        import math

        tubes_per_pass = self.n_tubes / self.n_tube_passes
        return tubes_per_pass * math.pi * (self.d_inner_m ** 2) / 4.0


@dataclass(frozen=True)
class EconomicsParams:
    """Fuel, carbon, pumping, downtime, and scheduling constraint parameters."""

    horizon_weeks: int
    furnace_efficiency: float  # LHV fraction
    fuel_price_usd_per_gj: float  # $/GJ fuel LHV
    co2_ef_t_per_gj: float  # t_CO2 / GJ fuel LHV
    carbon_price_usd_per_t: float  # $/t_CO2
    elec_price_usd_per_kwh: float  # $/kWh
    pump_efficiency: float  # fraction
    downtime_fixed_usd_per_event: float  # $/event transient/switching margin loss
    max_simultaneous_cleans: int  # crew limit per week
    min_cycle_gap_weeks: int  # minimum weeks between consecutive cleans of one HEX

    def __post_init__(self) -> None:
        if self.horizon_weeks < 1:
            raise ValueError("horizon_weeks must be >= 1.")
        if not (0.0 < self.furnace_efficiency <= 1.0):
            raise ValueError("furnace_efficiency must lie in (0, 1].")
        if not (0.0 < self.pump_efficiency <= 1.0):
            raise ValueError("pump_efficiency must lie in (0, 1].")
        if self.max_simultaneous_cleans < 1 or self.min_cycle_gap_weeks < 1:
            raise ValueError("Crew limit and minimum cycle gap must be >= 1.")


@dataclass(frozen=True)
class TrainConfig:
    """Full immutable configuration for a coupled crude-preheat exchanger network."""

    name: str
    provenance: str
    crude: CrudeProperties
    exchangers: tuple[ExchangerSpec, ...]
    economics: EconomicsParams

    def __post_init__(self) -> None:
        ids = [e.hex_id for e in self.exchangers]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate exchanger IDs in configuration.")
        id_set = set(ids)
        for ex in self.exchangers:
            if ex.hot_upstream_id is not None and ex.hot_upstream_id not in id_set:
                raise ValueError(f"{ex.hex_id}: unknown hot_upstream_id '{ex.hot_upstream_id}'.")
            if ex.cold_upstream_id is not None and ex.cold_upstream_id not in id_set:
                raise ValueError(f"{ex.hex_id}: unknown cold_upstream_id '{ex.cold_upstream_id}'.")

    @property
    def hex_ids(self) -> tuple[str, ...]:
        return tuple(ex.hex_id for ex in self.exchangers)

    def index_of(self, hex_id: str) -> int:
        for idx, ex in enumerate(self.exchangers):
            if ex.hex_id == hex_id:
                return idx
        raise KeyError(f"Unknown exchanger id: {hex_id}")


def load_train_config(path: str | Path) -> TrainConfig:
    """Load and validate a TrainConfig from a YAML file."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    crude = CrudeProperties(**raw["crude"])
    econ = EconomicsParams(**raw["economics"])
    exchangers = tuple(
        ExchangerSpec(
            fouling=FoulingParams(**item["fouling"]),
            **{k: v for k, v in item.items() if k != "fouling"},
        )
        for item in raw["exchangers"]
    )
    return TrainConfig(
        name=raw["name"],
        provenance=raw["provenance"],
        crude=crude,
        exchangers=exchangers,
        economics=econ,
    )
