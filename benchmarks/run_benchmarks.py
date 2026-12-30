"""Reproducible benchmark suite and 300 DPI PNG + SVG figure generator for P02."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from hen_fouling.hen_network import (
    generate_synthetic_log,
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

# Okabe-Ito colorblind-safe palette
OI_BLACK = "#1A1A1A"
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#6C757D"

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "crude_5hex_train.yaml"
FIG_DIR = ROOT / "results" / "figures"
SUMMARY_PATH = ROOT / "results" / "benchmark_summary.json"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "text.parse_math": False,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.fontsize": 8.2,
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_rf_recovery(est, cfg) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, bottom=0.11)
    axes_flat = axes.ravel()

    for idx, spec in enumerate(cfg.exchangers):
        ax = axes_flat[idx]
        u = est.units[spec.hex_id]
        weeks = u.days / 7.0
        scale = 1e3  # display in 10^-3 m^2*K/W
        ax.scatter(
            weeks,
            u.R_f_naive * scale,
            s=8,
            alpha=0.45,
            color=OI_ORANGE,
            edgecolors="none",
            label="Naive LMTD",
            zorder=2,
        )
        if u.R_f_true is not None:
            ax.plot(
                weeks,
                u.R_f_true * scale,
                color=OI_BLACK,
                lw=1.6,
                label="True R_f",
                zorder=4,
            )
        ax.plot(
            weeks,
            u.R_f_rts * scale,
            color=OI_BLUE,
            lw=1.5,
            ls="--",
            label="RTS smoother",
            zorder=5,
        )
        ax.fill_between(
            weeks,
            np.maximum(0.0, (u.R_f_rts - 2.0 * u.R_f_std_rts) * scale),
            (u.R_f_rts + 2.0 * u.R_f_std_rts) * scale,
            color=OI_BLUE,
            alpha=0.14,
            zorder=1,
            label="±2σ band",
        )
        ax.set_title(f"{spec.hex_id}: {spec.service.split('(')[0].strip()}")
        ax.set_xlabel("Time (week)")
        ax.set_ylabel("R_f (×10⁻³ m²·K/W)")
        ax.set_xlim(0, cfg.economics.horizon_weeks)
        ymax = max(
            float(np.max(u.R_f_true)) if u.R_f_true is not None else 0.0,
            float(np.max(u.R_f_rts)),
        )
        ax.set_ylim(0, max(1.15 * ymax * scale, 0.35))
        ax.text(
            0.03,
            0.93,
            f"Naive: {u.naive_rel_rmse_pct:.1f}%\nRTS: {u.rts_rel_rmse_pct:.1f}%",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#D1D5DB",
                "alpha": 0.9,
            },
        )
        if idx == 0:
            ax.legend(loc="lower right", ncol=1, fontsize=7.6)

    # Panel 6: Summary relative RMSE bars
    ax_bar = axes_flat[5]
    ids = [e.hex_id for e in cfg.exchangers]
    x = np.arange(len(ids))
    w = 0.27
    naive_vals = [est.units[h].naive_rel_rmse_pct for h in ids]
    ekf_vals = [est.units[h].ekf_rel_rmse_pct for h in ids]
    rts_vals = [est.units[h].rts_rel_rmse_pct for h in ids]
    ax_bar.bar(x - w, naive_vals, width=w, color=OI_ORANGE, label="Naive LMTD")
    ax_bar.bar(x, ekf_vals, width=w, color=OI_SKY, label="EKF (causal)")
    ax_bar.bar(x + w, rts_vals, width=w, color=OI_BLUE, label="RTS smoother")
    ax_bar.axhline(8.0, color=OI_VERMILION, ls=":", lw=1.2, label="8% target")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(ids)
    ax_bar.set_ylabel("Relative RMSE (%)")
    ax_bar.set_title("Noise Suppression Summary (σ_T = 0.5 K)")
    ax_bar.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        "Hidden Fouling Resistance R_f(t) Recovery Under σ_T = 0.5 K Sensor Noise",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.025,
        "Provenance: synthetic-disturbance operating log (seed=42, σ_T=0.5 K) generated from "
        "mechanistic 5-HEX ε-NTU + Ebert–Panchal model [PARAMETER_ASSUMPTION].",
        ha="center",
        fontsize=8.2,
        color=OI_GRAY,
    )
    _save_both(fig, "fig1_rf_recovery")


def plot_fig2_gantt_and_duty(cfg, noclean, cal_13, milp_res) -> None:
    fig, (ax_gantt, ax_q) = plt.subplots(
        2, 1, figsize=(12.2, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.25]}
    )
    fig.subplots_adjust(hspace=0.14, bottom=0.11)

    n = len(cfg.exchangers)
    T = cfg.economics.horizon_weeks
    weeks = np.arange(1, T + 1)

    bar_h = 0.34
    for i, _spec in enumerate(cfg.exchangers):
        y_base = n - 1 - i
        cal_wks = np.where(cal_13.clean_matrix[i] == 1)[0] + 1
        milp_wks = np.where(milp_res.exact_sim.clean_matrix[i] == 1)[0] + 1
        for wk in cal_wks:
            ax_gantt.barh(
                y_base - 0.19,
                width=0.9,
                left=wk - 0.45,
                height=bar_h,
                color=OI_ORANGE,
                edgecolor="white",
                lw=0.6,
            )
        for wk in milp_wks:
            ax_gantt.barh(
                y_base + 0.19,
                width=0.9,
                left=wk - 0.45,
                height=bar_h,
                color=OI_GREEN,
                edgecolor="white",
                lw=0.6,
            )
        ax_gantt.text(
            T + 0.6,
            y_base,
            f"Cal: {len(cal_wks)}  |  MILP: {len(milp_wks)}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#333333",
        )

    ax_gantt.set_yticks(np.arange(n))
    ax_gantt.set_yticklabels([e.hex_id for e in reversed(cfg.exchangers)])
    ax_gantt.set_ylim(-0.6, n - 0.35)
    ax_gantt.set_xlim(0.3, T + 8.6)
    ax_gantt.set_title(
        "52-Week Staggered Cleaning Schedule (Crew Limit: ≤ 1 Exchanger/Week)", pad=22
    )
    ax_gantt.legend(
        handles=[
            Patch(facecolor=OI_ORANGE, label=f"Calendar-13w ({cal_13.n_cleans} cleans)"),
            Patch(facecolor=OI_GREEN, label=f"HiGHS MILP ({milp_res.exact_sim.n_cleans} cleans)"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=2,
        frameon=False,
    )
    ax_gantt.grid(axis="x", color="#E5E7EB", lw=0.7)
    ax_gantt.grid(axis="y", visible=False)

    ax_q.plot(weeks, noclean.Q_furnace_MW, color=OI_VERMILION, lw=1.9, label="No-Clean")
    ax_q.plot(weeks, cal_13.Q_furnace_MW, color=OI_ORANGE, lw=1.6, ls="--", label="Calendar-13w")
    ax_q.plot(
        weeks,
        milp_res.exact_sim.Q_furnace_MW,
        color=OI_GREEN,
        lw=1.9,
        label="HiGHS MILP (exact re-sim)",
    )
    ax_q.set_xlabel("Operating Week (week)")
    ax_q.set_ylabel("Fired Furnace Duty, Q_furnace (MW)")
    ax_q.set_title("Weekly Time-Weighted Furnace Makeup Duty (Includes 2-Day Bypass Spikes)")
    ax_q.set_xticks(np.arange(0, T + 1, 4))
    ax_q.legend(loc="upper left", ncol=3)
    q_max = max(float(np.max(noclean.Q_furnace_MW)), float(np.max(cal_13.Q_furnace_MW)))
    ax_q.set_ylim(3.0, q_max * 1.08)

    fig.text(
        0.5,
        0.025,
        "Provenance: mechanistic 5-HEX ε-NTU + Ebert–Panchal simulation with exact nonlinear "
        "post-solve evaluation (Pyomo + appsi_highs, optimal termination) [PARAMETER_ASSUMPTION].",
        ha="center",
        fontsize=8.2,
        color=OI_GRAY,
    )
    _save_both(fig, "fig2_gantt_cleaning_schedule")


def plot_fig3_cost_ablation(noclean, cal_20, cal_13, milp_res) -> None:
    fig, (ax_stack, ax_save) = plt.subplots(
        1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(wspace=0.28, bottom=0.16)

    cases = [noclean, cal_20, cal_13, milp_res.exact_sim]
    labels = [
        f"No-Clean\n({noclean.n_cleans})",
        f"Calendar-20w\n({cal_20.n_cleans})",
        f"Calendar-13w\n({cal_13.n_cleans})",
        f"HiGHS MILP\n({milp_res.exact_sim.n_cleans})",
    ]
    x = np.arange(len(cases))
    w = 0.56

    fuel = np.array([c.fuel_cost_usd for c in cases]) * 1e-6
    co2 = np.array([c.co2_cost_usd for c in cases]) * 1e-6
    pump = np.array([c.pumping_cost_usd for c in cases]) * 1e-6
    clean = np.array([c.cleaning_cost_usd for c in cases]) * 1e-6
    down = np.array([c.downtime_fixed_usd for c in cases]) * 1e-6
    totals = fuel + co2 + pump + clean + down

    b1 = ax_stack.bar(x, fuel, w, color=OI_BLUE, label="Fuel gas")
    b2 = ax_stack.bar(x, co2, w, bottom=fuel, color=OI_SKY, label="CO₂ penalty")
    b3 = ax_stack.bar(x, pump, w, bottom=fuel + co2, color=OI_PURPLE, label="Tube pumping")
    b4 = ax_stack.bar(x, clean, w, bottom=fuel + co2 + pump, color=OI_ORANGE, label="Cleaning cost")
    b5 = ax_stack.bar(
        x, down, w, bottom=fuel + co2 + pump + clean, color=OI_VERMILION, label="Downtime margin"
    )
    del b1, b2, b3, b4, b5

    for idx, tot in enumerate(totals):
        ax_stack.text(
            x[idx],
            tot + 0.08,
            f"${tot:.2f}M",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax_stack.set_xticks(x)
    ax_stack.set_xticklabels(labels)
    ax_stack.set_ylabel("Annual Total Cost ($M/yr)")
    ax_stack.set_ylim(0, float(np.max(totals)) * 1.15)
    ax_stack.set_title("Annual Cost Breakdown (Exact Nonlinear Re-Simulation)")
    ax_stack.legend(loc="upper right", ncol=2, fontsize=7.8)

    # Right panel: Savings vs No-Clean and CO2 avoided
    s_labels = ["Calendar-20w", "Calendar-13w", "HiGHS MILP"]
    s_cases = [cal_20, cal_13, milp_res.exact_sim]
    xs = np.arange(len(s_cases))
    savings_m = [(noclean.total_cost_usd - c.total_cost_usd) * 1e-6 for c in s_cases]
    co2_avoid_kt = [(noclean.total_co2_tonnes - c.total_co2_tonnes) * 1e-3 for c in s_cases]

    bars = ax_save.bar(xs, savings_m, width=0.52, color=[OI_SKY, OI_ORANGE, OI_GREEN])
    for idx, (bar, sav, dco2) in enumerate(zip(bars, savings_m, co2_avoid_kt, strict=True)):
        pct = 100.0 * sav / (noclean.total_cost_usd * 1e-6)
        ax_save.text(
            bar.get_x() + bar.get_width() / 2.0,
            sav + 0.03,
            f"${sav:.2f}M/yr\n({pct:.1f}% | −{dco2:.1f} kt CO₂)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold" if idx == 2 else "normal",
        )
    ax_save.set_xticks(xs)
    ax_save.set_xticklabels(s_labels)
    ax_save.set_ylabel("Net Annual Savings vs. No-Clean ($M/yr)")
    ax_save.set_ylim(0, max(savings_m) * 1.32)
    ax_save.set_title("Exact Nonlinear Savings & CO₂ Avoided")
    ax_save.text(
        0.5,
        0.955,
        f"MILP predicted: ${milp_res.milp_predicted_cost_usd*1e-6:.2f}M/yr  |  "
        f"Exact gap: {milp_res.linearization_gap_pct:.2f}%",
        transform=ax_save.transAxes,
        ha="center",
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FA", "edgecolor": "#D1D5DB"},
    )

    fig.text(
        0.5,
        0.03,
        "Provenance: mechanistic 5-HEX network cost ablation (fuel=$10.5/GJ, CO₂=$55/t, η=0.85, "
        "exact bypass fuel embedded inside fuel+CO₂ bars) [PARAMETER_ASSUMPTION].",
        ha="center",
        fontsize=8.2,
        color=OI_GRAY,
    )
    _save_both(fig, "fig3_cost_ablation")


def plot_fig4_sensitivity(cfg) -> dict[str, list[dict[str, float]]]:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.5))
    fig.subplots_adjust(wspace=0.28, bottom=0.19)

    z_nc = make_noclean_schedule(cfg)
    z_cal13 = make_calendar_schedule(cfg, interval_weeks=13)
    sweep_data: dict[str, list[dict[str, float]]] = {}

    # (a) Fouling rate multiplier
    f_mults = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    sav_nc_f, sav_cal_f, rec_f = [], [], []
    for fm in f_mults:
        nc = simulate_schedule(cfg, z_nc, fouling_scale=fm)
        c13 = simulate_schedule(cfg, z_cal13, fouling_scale=fm)
        opt = optimize_cleaning_schedule(cfg, n_passes=1, fouling_scale=fm)
        sn = (nc.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sc = (c13.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sav_nc_f.append(sn)
        sav_cal_f.append(sc)
        rec_f.append(
            {
                "fouling_scale": fm,
                "vs_noclean_kusd": sn,
                "vs_cal13_kusd": sc,
                "cleans": opt.exact_sim.n_cleans,
            }
        )
    sweep_data["fouling_scale"] = rec_f

    ax = axes[0]
    ax.plot(f_mults, sav_nc_f, marker="o", color=OI_BLUE, lw=1.8, label="vs. No-Clean")
    ax.plot(f_mults, sav_cal_f, marker="s", color=OI_GREEN, lw=1.8, label="vs. Calendar-13w")
    ax.set_xlabel("Fouling Rate Multiplier (×)")
    ax.set_ylabel("MILP Net Savings ($k/yr)")
    ax.set_title("(a) Ebert–Panchal Fouling Rate")
    ax.legend(loc="upper left")

    # (b) Fuel gas price
    fuels = [6.0, 8.0, 10.5, 13.0, 16.0]
    sav_nc_p, sav_cal_p, rec_p = [], [], []
    for fp in fuels:
        nc = simulate_schedule(cfg, z_nc, fuel_price_override=fp)
        c13 = simulate_schedule(cfg, z_cal13, fuel_price_override=fp)
        opt = optimize_cleaning_schedule(cfg, n_passes=1, fuel_price_override=fp)
        sn = (nc.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sc = (c13.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sav_nc_p.append(sn)
        sav_cal_p.append(sc)
        rec_p.append(
            {
                "fuel_price_usd_gj": fp,
                "vs_noclean_kusd": sn,
                "vs_cal13_kusd": sc,
                "cleans": opt.exact_sim.n_cleans,
            }
        )
    sweep_data["fuel_price"] = rec_p

    ax = axes[1]
    ax.plot(fuels, sav_nc_p, marker="o", color=OI_BLUE, lw=1.8, label="vs. No-Clean")
    ax.plot(fuels, sav_cal_p, marker="s", color=OI_GREEN, lw=1.8, label="vs. Calendar-13w")
    ax.set_xlabel("Fuel Gas Price ($/GJ LHV)")
    ax.set_ylabel("MILP Net Savings ($k/yr)")
    ax.set_title("(b) Fuel Gas Price Sensitivity")
    ax.legend(loc="upper left")

    # (c) Cleaning cost multiplier
    c_mults = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    sav_nc_c, sav_cal_c, rec_c = [], [], []
    for cm in c_mults:
        nc = simulate_schedule(cfg, z_nc, clean_cost_scale=cm)
        c13 = simulate_schedule(cfg, z_cal13, clean_cost_scale=cm)
        opt = optimize_cleaning_schedule(cfg, n_passes=1, clean_cost_scale=cm)
        sn = (nc.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sc = (c13.total_cost_usd - opt.exact_sim.total_cost_usd) * 1e-3
        sav_nc_c.append(sn)
        sav_cal_c.append(sc)
        rec_c.append(
            {
                "clean_cost_scale": cm,
                "vs_noclean_kusd": sn,
                "vs_cal13_kusd": sc,
                "cleans": opt.exact_sim.n_cleans,
            }
        )
    sweep_data["clean_cost_scale"] = rec_c

    ax = axes[2]
    ax.plot(c_mults, sav_nc_c, marker="o", color=OI_BLUE, lw=1.8, label="vs. No-Clean")
    ax.plot(c_mults, sav_cal_c, marker="s", color=OI_GREEN, lw=1.8, label="vs. Calendar-13w")
    ax.set_xlabel("Cleaning Cost Multiplier (×)")
    ax.set_ylabel("MILP Net Savings ($k/yr)")
    ax.set_title("(c) Cleaning Cost Sensitivity")
    ax.legend(loc="upper right")

    fig.suptitle(
        "Sensitivity of Exact Nonlinear MILP Net Annual Savings",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.025,
        "Provenance: mechanistic one-at-a-time parametric sweeps; each point solves "
        "Pyomo/HiGHS MILP and re-simulates the exact nonlinear 5-HEX network "
        "[PARAMETER_ASSUMPTION].",
        ha="center",
        fontsize=8.2,
        color=OI_GRAY,
    )
    _save_both(fig, "fig4_sensitivity_fouling")
    return sweep_data


def main() -> None:
    _apply_style()
    cfg = load_train_config(CONFIG_PATH)

    clean_state = solve_network(cfg, [e.fouling.R_f_resid for e in cfg.exchangers])
    noclean = simulate_schedule(cfg, make_noclean_schedule(cfg), name="No-Clean")
    cal_20 = simulate_schedule(cfg, make_calendar_schedule(cfg, 20), name="Calendar-20w")
    cal_13 = simulate_schedule(cfg, make_calendar_schedule(cfg, 13), name="Calendar-13w")
    milp_res = optimize_cleaning_schedule(cfg, n_passes=2, time_limit_s=30.0)

    log_df, _ = generate_synthetic_log(
        cfg, clean_matrix=make_calendar_schedule(cfg, 20), sigma_T_K=0.5, seed=42
    )
    est = estimate_rf_series(cfg, log_df, sigma_T_K=0.5)

    plot_fig1_rf_recovery(est, cfg)
    plot_fig2_gantt_and_duty(cfg, noclean, cal_13, milp_res)
    plot_fig3_cost_ablation(noclean, cal_20, cal_13, milp_res)
    sens = plot_fig4_sensitivity(cfg)

    summary = {
        "provenance": {
            "parameters": cfg.provenance,
            "estimation_log": est.provenance,
            "simulation": "mechanistic",
        },
        "clean_point": {
            "T_preheat_out_C": round(clean_state.T_preheat_out_C, 3),
            "Q_preheat_MW": round(clean_state.Q_preheat_total_W * 1e-6, 3),
            "Q_furnace_MW": round(clean_state.Q_furnace_W * 1e-6, 3),
            "max_unit_eb_rel_err": clean_state.max_unit_eb_rel_err,
            "network_eb_rel_err": clean_state.network_eb_rel_err,
        },
        "estimation": {
            "sigma_T_K": est.sigma_T_K,
            "mean_naive_rel_rmse_pct": round(est.mean_naive_rel_rmse_pct, 3),
            "mean_ekf_rel_rmse_pct": round(est.mean_ekf_rel_rmse_pct, 3),
            "mean_rts_rel_rmse_pct": round(est.mean_rts_rel_rmse_pct, 3),
            "per_unit_rel_rmse_pct": {
                hid: {
                    "naive": round(u.naive_rel_rmse_pct, 3),
                    "ekf": round(u.ekf_rel_rmse_pct, 3),
                    "rts": round(u.rts_rel_rmse_pct, 3),
                }
                for hid, u in est.units.items()
            },
        },
        "milp": {
            "termination": milp_res.termination_condition,
            "solver_time_s": round(milp_res.solver_time_s, 3),
            "n_passes": milp_res.n_passes,
            "predicted_cost_usd": round(milp_res.milp_predicted_cost_usd, 2),
            "linearization_gap_pct": round(milp_res.linearization_gap_pct, 3),
            "clean_weeks": {
                spec.hex_id: [
                    int(t + 1) for t in np.where(milp_res.exact_sim.clean_matrix[i] == 1)[0]
                ]
                for i, spec in enumerate(cfg.exchangers)
            },
        },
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
            for s in (noclean, cal_20, cal_13, milp_res.exact_sim)
        },
        "sensitivity": sens,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sensitivity"}, indent=2))


if __name__ == "__main__":
    main()
