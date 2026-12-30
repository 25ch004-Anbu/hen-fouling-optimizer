"""Command-line entry point for hen-fouling-optimizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hen_fouling.hen_network import (
    generate_synthetic_log,
    load_operating_log_csv,
    simulate_schedule,
    solve_network,
)
from hen_fouling.milp_scheduler import (
    make_calendar_schedule,
    make_noclean_schedule,
    optimize_cleaning_schedule,
)
from hen_fouling.params import load_train_config
from hen_fouling.rf_estimator import estimate_rf_series


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hen-fouling-opt",
        description="5-HEX crude-preheat fouling twin, R_f estimator, and Pyomo/HiGHS scheduler.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/crude_5hex_train.yaml"),
        help="Path to train YAML configuration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_est = sub.add_parser("estimate", help="Recover R_f(t) from CSV or synthetic-disturbance log.")
    p_est.add_argument("--csv", type=Path, default=None, help="External Kaggle-style CSV log.")
    p_est.add_argument("--sigma-T", type=float, default=0.5, help="Temperature sensor sigma (K).")
    p_est.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic logs.")

    p_opt = sub.add_parser("optimize", help="Compare No-Clean, Calendar, and HiGHS MILP schedules.")
    p_opt.add_argument("--calendar-weeks", type=int, default=16, help="Calendar cleaning interval.")
    p_opt.add_argument("--fouling-scale", type=float, default=1.0, help="Fouling rate multiplier.")
    p_opt.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_train_config(args.config)

    if args.command == "estimate":
        if args.csv is not None:
            df = load_operating_log_csv(args.csv)
        else:
            df, _ = generate_synthetic_log(config, sigma_T_K=args.sigma_T, seed=args.seed)
        res = estimate_rf_series(config, df, sigma_T_K=args.sigma_T)
        payload = {
            "provenance": res.provenance,
            "sigma_T_K": res.sigma_T_K,
            "mean_naive_rel_rmse_pct": res.mean_naive_rel_rmse_pct,
            "mean_ekf_rel_rmse_pct": res.mean_ekf_rel_rmse_pct,
            "mean_rts_rel_rmse_pct": res.mean_rts_rel_rmse_pct,
            "terminal_R_f_m2K_W": {
                hid: float(u.R_f_rts[-1]) for hid, u in res.units.items()
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    clean_state = solve_network(config, [e.fouling.R_f_resid for e in config.exchangers])
    noclean = simulate_schedule(
        config,
        make_noclean_schedule(config),
        name="No-Clean",
        fouling_scale=args.fouling_scale,
    )
    calendar = simulate_schedule(
        config,
        make_calendar_schedule(config, interval_weeks=args.calendar_weeks),
        name=f"Calendar-{args.calendar_weeks}w",
        fouling_scale=args.fouling_scale,
    )
    opt = optimize_cleaning_schedule(config, fouling_scale=args.fouling_scale)

    payload = {
        "provenance": config.provenance,
        "clean_preheat_out_C": clean_state.T_preheat_out_C,
        "clean_furnace_MW": clean_state.Q_furnace_W * 1e-6,
        "max_energy_balance_rel_err": max(
            clean_state.max_unit_eb_rel_err, clean_state.network_eb_rel_err
        ),
        "termination": opt.termination_condition,
        "solver_time_s": opt.solver_time_s,
        "linearization_gap_pct": opt.linearization_gap_pct,
        "schedules": {
            s.name: {
                "n_cleans": s.n_cleans,
                "total_cost_usd": round(s.total_cost_usd, 2),
                "fuel_cost_usd": round(s.fuel_cost_usd, 2),
                "co2_cost_usd": round(s.co2_cost_usd, 2),
                "pumping_cost_usd": round(s.pumping_cost_usd, 2),
                "cleaning_cost_usd": round(s.cleaning_cost_usd, 2),
                "downtime_fixed_usd": round(s.downtime_fixed_usd, 2),
                "total_co2_tonnes": round(s.total_co2_tonnes, 1),
            }
            for s in (noclean, calendar, opt.exact_sim)
        },
        "milp_savings_vs_noclean_usd": round(
            noclean.total_cost_usd - opt.exact_sim.total_cost_usd, 2
        ),
        "milp_savings_vs_calendar_usd": round(
            calendar.total_cost_usd - opt.exact_sim.total_cost_usd, 2
        ),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
