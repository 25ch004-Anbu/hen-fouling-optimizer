"""Tests for R_f state recovery, forecasting, and Pyomo/HiGHS MILP scheduling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hen_fouling.hen_network import generate_synthetic_log, simulate_schedule
from hen_fouling.milp_scheduler import (
    make_calendar_schedule,
    make_noclean_schedule,
    optimize_cleaning_schedule,
)
from hen_fouling.params import load_train_config
from hen_fouling.rf_estimator import estimate_rf_series, forecast_rf_horizon

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "crude_5hex_train.yaml"


def test_rf_estimator_beats_naive_under_sensor_noise() -> None:
    """RTS smoother must achieve < 8% rel RMSE under sigma_T=0.5 K and beat naive inversion."""
    cfg = load_train_config(CONFIG_PATH)
    cal = make_calendar_schedule(cfg, interval_weeks=20)
    log_df, _ = generate_synthetic_log(cfg, clean_matrix=cal, sigma_T_K=0.5, seed=42)

    est = estimate_rf_series(cfg, log_df, sigma_T_K=0.5)
    assert est.provenance == "synthetic-disturbance"
    assert est.mean_naive_rel_rmse_pct is not None
    assert est.mean_ekf_rel_rmse_pct is not None
    assert est.mean_rts_rel_rmse_pct is not None

    assert est.mean_rts_rel_rmse_pct < 8.0
    assert est.mean_rts_rel_rmse_pct < 0.5 * est.mean_naive_rel_rmse_pct
    for spec in cfg.exchangers:
        u = est.units[spec.hex_id]
        assert u.rts_rel_rmse_pct is not None
        assert u.rts_rel_rmse_pct < 8.0
        # Monotonic terminal forecast respects Kern-Seaton asymptotic ceiling
        fc = forecast_rf_horizon(u, horizon_days=28, R_f_asym=spec.fouling.R_f_asym)
        assert fc.shape == (28,)
        assert np.all(np.diff(fc) >= -1e-15)
        assert np.all(fc <= spec.fouling.R_f_asym + 1e-15)


def test_highs_milp_optimal_feasible_and_beats_baselines() -> None:
    """appsi_highs MILP solves to optimal, obeys crew/gap limits, and wins nonlinearly."""
    cfg = load_train_config(CONFIG_PATH)
    noclean = simulate_schedule(cfg, make_noclean_schedule(cfg), name="No-Clean")
    cal_13 = simulate_schedule(cfg, make_calendar_schedule(cfg, interval_weeks=13), name="Cal-13w")
    cal_16 = simulate_schedule(cfg, make_calendar_schedule(cfg, interval_weeks=16), name="Cal-16w")

    opt = optimize_cleaning_schedule(cfg, n_passes=2, time_limit_s=30.0)
    assert "optimal" in opt.termination_condition.lower()
    assert opt.linearization_gap_pct < 3.0

    z = opt.exact_sim.clean_matrix
    assert z.shape == (len(cfg.exchangers), cfg.economics.horizon_weeks)
    # Crew limit: at most 1 exchanger offline in any single week
    assert int(np.max(z.sum(axis=0))) <= cfg.economics.max_simultaneous_cleans

    # Minimum cycle gap between consecutive cleanings of the same unit
    gap = cfg.economics.min_cycle_gap_weeks
    for i in range(z.shape[0]):
        clean_weeks = np.where(z[i] == 1)[0]
        if len(clean_weeks) >= 2:
            assert int(np.min(np.diff(clean_weeks))) >= gap

    # True nonlinear total cost must strictly beat No-Clean and both calendar baselines
    milp_cost = opt.exact_sim.total_cost_usd
    assert milp_cost < noclean.total_cost_usd
    assert milp_cost < cal_13.total_cost_usd
    assert milp_cost < cal_16.total_cost_usd
    assert opt.exact_sim.n_cleans >= 1

    # Verify cleaning resets R_f to R_f_resid at the start of each scheduled cleaning week
    for i, spec in enumerate(cfg.exchangers):
        for t in np.where(z[i] == 1)[0]:
            assert opt.exact_sim.R_f_start[i, t] == spec.fouling.R_f_resid


def test_milp_with_prefouled_initial_state() -> None:
    """Scheduler accepts arbitrary non-clean initial R_f (e.g., from EKF estimator)."""
    cfg = load_train_config(CONFIG_PATH)
    rf_init = np.array([0.4e-3, 0.9e-3, 1.3e-3, 1.9e-3, 2.6e-3])
    noclean = simulate_schedule(cfg, make_noclean_schedule(cfg), name="No-Clean", R_f_init=rf_init)
    opt = optimize_cleaning_schedule(cfg, R_f_init=rf_init, n_passes=1, time_limit_s=30.0)
    assert "optimal" in opt.termination_condition.lower()
    assert opt.exact_sim.total_cost_usd < noclean.total_cost_usd
    assert int(np.max(opt.exact_sim.clean_matrix.sum(axis=0))) <= 1
