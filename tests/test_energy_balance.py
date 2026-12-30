"""Energy-balance, thermodynamic, hydraulic, and bypass verification tests."""

from __future__ import annotations

from pathlib import Path

import ht
import ht.hx
import numpy as np
import pytest

from hen_fouling.hen_network import (
    SECONDS_PER_WEEK,
    generate_synthetic_log,
    integrate_fouling,
    kern_seaton_reference,
    load_operating_log_csv,
    solve_network,
)
from hen_fouling.params import load_train_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "crude_5hex_train.yaml"


def test_clean_and_fouled_energy_balances() -> None:
    """Every unit and the overall network must conserve energy to < 1e-10 relative error."""
    cfg = load_train_config(CONFIG_PATH)
    clean_rf = np.array([e.fouling.R_f_resid for e in cfg.exchangers])
    fouled_rf = np.array([0.6e-3, 1.4e-3, 2.0e-3, 2.7e-3, 3.2e-3])

    for rf in (clean_rf, fouled_rf):
        state = solve_network(cfg, rf)
        assert state.max_unit_eb_rel_err < 1e-10
        assert state.network_eb_rel_err < 1e-10

        # Furnace makeup duty equals cold-stream deficit to target coil outlet temperature
        q_expected = cfg.crude.C_cold * max(0.0, cfg.crude.T_target_C - state.T_preheat_out_C)
        assert state.Q_furnace_W == pytest.approx(q_expected, rel=1e-12)

        # Cross-check each exchanger duty against ht.LMTD * F_LMTD_Fakheri * U * A
        for spec, u in zip(cfg.exchangers, state.units, strict=True):
            lmtd = ht.LMTD(u.T_h_in_C, u.T_h_out_C, u.T_c_in_C, u.T_c_out_C, counterflow=True)
            f_corr = ht.hx.F_LMTD_Fakheri(
                u.T_h_in_C, u.T_h_out_C, u.T_c_in_C, u.T_c_out_C, shells=spec.n_shells
            )
            q_lmtd = u.U * spec.area_m2 * f_corr * lmtd
            assert u.Q_cold_W == pytest.approx(q_lmtd, rel=1e-3)
            assert u.Q_hot_W == pytest.approx(u.Q_cold_W, rel=1e-10)
            assert u.U == pytest.approx(1.0 / (1.0 / spec.U_clean + u.R_f), rel=1e-12)


def test_coupled_hot_recycle_and_bypass_zero_duty() -> None:
    """Bypassing any exchanger drops its duty strictly to zero and lifts furnace duty."""
    cfg = load_train_config(CONFIG_PATH)
    clean_rf = np.array([e.fouling.R_f_resid for e in cfg.exchangers])
    base = solve_network(cfg, clean_rf)

    # Hot-side recycle coupling: E4 hot outlet equals E2 hot inlet
    e4 = base.units[cfg.index_of("E4")]
    e2 = base.units[cfg.index_of("E2")]
    assert e2.T_h_in_C == pytest.approx(e4.T_h_out_C, abs=1e-12)

    for spec in cfg.exchangers:
        byp_state = solve_network(cfg, clean_rf, bypassed=frozenset([spec.hex_id]))
        assert byp_state.max_unit_eb_rel_err < 1e-10
        assert byp_state.network_eb_rel_err < 1e-10
        unit_byp = byp_state.units[cfg.index_of(spec.hex_id)]
        assert unit_byp.bypassed is True
        assert unit_byp.Q_hot_W == pytest.approx(0.0, abs=1e-6)
        assert unit_byp.Q_cold_W == pytest.approx(0.0, abs=1e-6)
        assert unit_byp.T_h_out_C == pytest.approx(unit_byp.T_h_in_C, abs=1e-12)
        assert unit_byp.T_c_out_C == pytest.approx(unit_byp.T_c_in_C, abs=1e-12)
        assert byp_state.Q_furnace_W > base.Q_furnace_W


def test_ebert_panchal_monotonicity_and_kern_seaton_ceiling() -> None:
    """Fouling rises faster on hotter units and never exceeds Kern-Seaton ceiling."""
    cfg = load_train_config(CONFIG_PATH)
    rf = np.array([e.fouling.R_f_resid for e in cfg.exchangers])
    clean_rates = [u.dRf_dt_s for u in solve_network(cfg, rf).units]
    assert clean_rates[0] < clean_rates[2] < clean_rates[4]

    for _ in range(120):
        rf = integrate_fouling(cfg, rf, SECONDS_PER_WEEK, n_substeps=4)

    for spec, rf_val in zip(cfg.exchangers, rf, strict=True):
        assert rf_val <= spec.fouling.R_f_asym + 1e-15
        assert rf_val >= spec.fouling.R_f_resid

    ks_vals = kern_seaton_reference(cfg.exchangers[4], np.array([0.0, 20.0, 200.0]))
    assert ks_vals[0] == pytest.approx(cfg.exchangers[4].fouling.R_f_resid)
    assert ks_vals[2] < cfg.exchangers[4].fouling.R_f_asym


def test_fouling_increases_tube_pressure_drop() -> None:
    """Deposit constriction raises tube-side pressure drop and pumping power."""
    cfg = load_train_config(CONFIG_PATH)
    clean = solve_network(cfg, [e.fouling.R_f_resid for e in cfg.exchangers])
    fouled = solve_network(cfg, [0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3])
    assert fouled.P_pump_total_W > clean.P_pump_total_W
    assert fouled.Q_furnace_W > clean.Q_furnace_W


def test_csv_loader_roundtrip_and_provenance(tmp_path: Path) -> None:
    """CSV loader validates Kaggle-style schema and tags loaded logs public-external-data."""
    cfg = load_train_config(CONFIG_PATH)
    df, _ = generate_synthetic_log(cfg, n_days=14, sigma_T_K=0.5, seed=7)
    assert df.attrs["provenance"] == "synthetic-disturbance"

    csv_path = tmp_path / "sample_log.csv"
    cols = ["day", "hex_id", "m_hot", "m_cold", "T_h_in", "T_h_out", "T_c_in", "T_c_out"]
    df[cols].to_csv(csv_path, index=False)

    loaded = load_operating_log_csv(csv_path)
    assert loaded.attrs["provenance"] == "public-external-data"
    assert len(loaded) == 14 * 5

    bad_path = tmp_path / "bad_log.csv"
    df[["day", "hex_id"]].to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_operating_log_csv(bad_path)
