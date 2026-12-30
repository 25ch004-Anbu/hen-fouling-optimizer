"""Hidden fouling resistance R_f(t) recovery from noisy temperature logs.

Compares naive instantaneous LMTD inversion against an errors-in-variables Extended
Kalman Filter (EKF) and Rauch-Tung-Striebel (RTS) local-linear trend smoother with
physical bounds and monotonic projection between cleaning resets.
"""

from __future__ import annotations

from dataclasses import dataclass

import ht
import ht.hx
import numpy as np
import pandas as pd

from hen_fouling.params import ExchangerSpec, TrainConfig


@dataclass(frozen=True)
class UnitEstimationResult:
    """Estimated and baseline R_f(t) trajectories for one heat exchanger."""

    hex_id: str
    days: np.ndarray
    R_f_naive: np.ndarray  # m^2*K/W, instantaneous LMTD inversion
    R_f_ekf: np.ndarray  # m^2*K/W, causal online EKF
    R_f_rts: np.ndarray  # m^2*K/W, batch RTS smoother + physical projection
    rate_rts_per_day: np.ndarray  # m^2*K/(W*day), smoothed fouling rate
    R_f_std_rts: np.ndarray  # m^2*K/W, 1-sigma posterior uncertainty
    cleaned: np.ndarray  # binary 0/1 cleaning flags
    R_f_true: np.ndarray | None  # present only for synthetic-disturbance benchmarks
    naive_rel_rmse_pct: float | None
    ekf_rel_rmse_pct: float | None
    rts_rel_rmse_pct: float | None
    naive_rmse: float | None
    rts_rmse: float | None


@dataclass(frozen=True)
class NetworkEstimationResult:
    """Collection of per-exchanger R_f estimation results and aggregate metrics."""

    provenance: str
    sigma_T_K: float
    units: dict[str, UnitEstimationResult]
    mean_naive_rel_rmse_pct: float | None
    mean_ekf_rel_rmse_pct: float | None
    mean_rts_rel_rmse_pct: float | None


def _thermal_drops(
    spec: ExchangerSpec,
    R_f: float,
    m_hot: float,
    m_cold: float,
    cp_cold: float,
    dT_in: float,
) -> tuple[float, float, float, float]:
    """Return predicted (dT_h, dT_c, a_h, a_c) for given fouling resistance R_f."""
    C_h = m_hot * spec.cp_hot
    C_c = m_cold * cp_cold
    C_min = float(ht.hx.calc_Cmin(m_hot, m_cold, spec.cp_hot, cp_cold))
    Cr = float(ht.hx.calc_Cr(m_hot, m_cold, spec.cp_hot, cp_cold))
    U = 1.0 / (1.0 / spec.U_clean + max(0.0, R_f))
    NTU = float(ht.hx.NTU_from_UA(U * spec.area_m2, C_min))
    eps = float(ht.hx.effectiveness_from_NTU(NTU, Cr, subtype="S&T", n_shell_tube=spec.n_shells))
    a_h = eps * C_min / C_h
    a_c = eps * C_min / C_c
    return a_h * dT_in, a_c * dT_in, a_h, a_c


def _naive_lmtd_rf(
    spec: ExchangerSpec,
    m_hot: float,
    m_cold: float,
    cp_cold: float,
    T_h_in: float,
    T_h_out: float,
    T_c_in: float,
    T_c_out: float,
) -> float:
    """Instantaneous LMTD inversion to recover R_f from a single noisy reading."""
    C_h = m_hot * spec.cp_hot
    C_c = m_cold * cp_cold
    Q_h = C_h * (T_h_in - T_h_out)
    Q_c = C_c * (T_c_out - T_c_in)
    Q_meas = 0.5 * (Q_h + Q_c)
    upper = spec.fouling.R_f_asym * 1.5

    dt1 = T_h_in - T_c_out
    dt2 = T_h_out - T_c_in
    if Q_meas <= 1e3 or dt1 <= 0.2 or dt2 <= 0.2:
        return upper

    try:
        lmtd = float(ht.LMTD(T_h_in, T_h_out, T_c_in, T_c_out, counterflow=True))
        f_corr = float(ht.hx.F_LMTD_Fakheri(T_h_in, T_h_out, T_c_in, T_c_out, shells=spec.n_shells))
    except (ValueError, ZeroDivisionError):
        return upper

    if not np.isfinite(lmtd) or not np.isfinite(f_corr) or lmtd <= 0.2 or f_corr <= 0.05:
        return upper

    U_meas = Q_meas / (spec.area_m2 * f_corr * lmtd)
    if U_meas <= 1.0:
        return upper
    rf = 1.0 / U_meas - 1.0 / spec.U_clean
    return float(np.clip(rf, 0.0, upper))


def _ekf_rts_segment(
    spec: ExchangerSpec,
    cp_cold: float,
    days: np.ndarray,
    m_hot: np.ndarray,
    m_cold: np.ndarray,
    T_h_in: np.ndarray,
    T_h_out: np.ndarray,
    T_c_in: np.ndarray,
    T_c_out: np.ndarray,
    sigma_T_K: float,
    rf_init: float,
    rate_init: float,
    q_rf_var: float,
    q_rate_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run EKF + RTS smoother on one continuous (no-cleaning) segment."""
    m = len(days)
    rf_min = spec.fouling.R_f_resid
    rf_max = spec.fouling.R_f_asym * 1.15
    h_eps = 1e-6

    x_filt = np.zeros((m, 2), dtype=float)
    P_filt = np.zeros((m, 2, 2), dtype=float)
    x_pred = np.zeros((m, 2), dtype=float)
    P_pred = np.zeros((m, 2, 2), dtype=float)
    F_list: list[np.ndarray] = []

    x_cur = np.array([rf_init, max(0.0, rate_init)], dtype=float)
    P_cur = np.diag([max((2e-4) ** 2, (0.25 * rf_init) ** 2), (2.5e-5) ** 2])
    sig2 = max(sigma_T_K ** 2, 1e-4)

    for k in range(m):
        if k == 0:
            xp = x_cur.copy()
            Pp = P_cur.copy()
        else:
            dt = max(1e-3, float(days[k] - days[k - 1]))
            F = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
            F_list.append(F)
            Q_proc = np.array([[q_rf_var * dt, 0.0], [0.0, q_rate_var * dt]], dtype=float)
            xp = F @ x_cur
            xp[0] = float(np.clip(xp[0], 0.0, rf_max))
            xp[1] = max(0.0, float(xp[1]))
            Pp = F @ P_cur @ F.T + Q_proc

        x_pred[k] = xp
        P_pred[k] = Pp

        dT_in = float(T_h_in[k] - T_c_in[k])
        y = np.array([float(T_h_in[k] - T_h_out[k]), float(T_c_out[k] - T_c_in[k])], dtype=float)

        if dT_in <= 1.0:
            x_cur = xp
            P_cur = Pp
        else:
            rf_eval = float(np.clip(xp[0], 0.0, rf_max))
            dh0, dc0, a_h, a_c = _thermal_drops(
                spec, rf_eval, float(m_hot[k]), float(m_cold[k]), cp_cold, dT_in
            )
            dhp, dcp, _, _ = _thermal_drops(
                spec, rf_eval + h_eps, float(m_hot[k]), float(m_cold[k]), cp_cold, dT_in
            )
            dhm, dcm, _, _ = _thermal_drops(
                spec, max(0.0, rf_eval - h_eps), float(m_hot[k]), float(m_cold[k]), cp_cold, dT_in
            )
            step = (rf_eval + h_eps) - max(0.0, rf_eval - h_eps)
            H = np.array([[(dhp - dhm) / step, 0.0], [(dcp - dcm) / step, 0.0]], dtype=float)

            # Exact errors-in-variables covariance for y = [T_h_in - T_h_out, T_c_out - T_c_in]
            R_mat = sig2 * np.array(
                [
                    [(1.0 - a_h) ** 2 + 1.0 + a_h ** 2, -(1.0 - a_h) * a_c - a_h * (1.0 - a_c)],
                    [-(1.0 - a_h) * a_c - a_h * (1.0 - a_c), a_c ** 2 + 1.0 + (1.0 - a_c) ** 2],
                ],
                dtype=float,
            )
            innov = y - np.array([dh0, dc0], dtype=float)
            S = H @ Pp @ H.T + R_mat
            K = Pp @ H.T @ np.linalg.inv(S)

            x_cur = xp + K @ innov
            x_cur[0] = float(np.clip(x_cur[0], 0.0, rf_max))
            x_cur[1] = max(0.0, float(x_cur[1]))
            I_KH = np.eye(2) - K @ H
            # Joseph form keeps covariance symmetric positive semidefinite
            P_cur = I_KH @ Pp @ I_KH.T + K @ R_mat @ K.T

        x_filt[k] = x_cur
        P_filt[k] = P_cur

    # Backward RTS smoother pass
    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for k in range(m - 2, -1, -1):
        F = F_list[k]
        G = P_filt[k] @ F.T @ np.linalg.pinv(P_pred[k + 1])
        x_sm[k] = x_filt[k] + G @ (x_sm[k + 1] - x_pred[k + 1])
        P_sm[k] = P_filt[k] + G @ (P_sm[k + 1] - P_pred[k + 1]) @ G.T

    # Monotonic non-decreasing projection (physical deposition constraint between cleans)
    rf_ekf = np.clip(x_filt[:, 0], rf_min, rf_max)
    rf_rts = np.clip(x_sm[:, 0], rf_min, rf_max)
    rf_rts = np.maximum.accumulate(rf_rts)
    rate_rts = np.maximum(0.0, x_sm[:, 1])
    std_rts = np.sqrt(np.maximum(0.0, P_sm[:, 0, 0]))
    return rf_ekf, rf_rts, rate_rts, std_rts


def _rel_rmse_pct(est: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Return ``(rmse, relative_rmse_pct)`` normalized by RMS of truth."""
    diff = est - truth
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rms_true = float(np.sqrt(np.mean(truth ** 2)))
    rel_pct = 100.0 * rmse / max(rms_true, 1e-12)
    return rmse, rel_pct


def estimate_rf_series(
    config: TrainConfig,
    log_df: pd.DataFrame,
    sigma_T_K: float = 0.5,
    detect_resets: bool = True,
) -> NetworkEstimationResult:
    """Recover R_f(t) for every exchanger from noisy operating logs.

    Accepts either synthetic logs (with ``R_f_true`` for scoring) or external CSV
    logs (without ``R_f_true``). Splits time series at cleaning events so the RTS
    smoother never smears across maintenance resets.
    """
    provenance = str(log_df.attrs.get("provenance", "unknown"))
    cp_cold = config.crude.cp
    units_out: dict[str, UnitEstimationResult] = {}

    naive_pcts: list[float] = []
    ekf_pcts: list[float] = []
    rts_pcts: list[float] = []

    for spec in config.exchangers:
        sub = log_df[log_df["hex_id"] == spec.hex_id].sort_values("day").reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Operating log contains no rows for exchanger {spec.hex_id}.")

        days = sub["day"].to_numpy(dtype=float)
        m_hot = sub["m_hot"].to_numpy(dtype=float)
        m_cold = sub["m_cold"].to_numpy(dtype=float)
        T_hi = sub["T_h_in"].to_numpy(dtype=float)
        T_ho = sub["T_h_out"].to_numpy(dtype=float)
        T_ci = sub["T_c_in"].to_numpy(dtype=float)
        T_co = sub["T_c_out"].to_numpy(dtype=float)
        cleaned = (
            sub["cleaned"].to_numpy(dtype=int).copy()
            if "cleaned" in sub.columns
            else np.zeros(len(sub), dtype=int)
        )

        # Baseline naive instantaneous LMTD inversion
        rf_naive = np.array(
            [
                _naive_lmtd_rf(
                    spec,
                    float(m_hot[k]),
                    float(m_cold[k]),
                    cp_cold,
                    float(T_hi[k]),
                    float(T_ho[k]),
                    float(T_ci[k]),
                    float(T_co[k]),
                )
                for k in range(len(sub))
            ],
            dtype=float,
        )

        # Optional automatic cleaning-jump detection when no explicit flags are supplied
        if detect_resets and int(cleaned.sum()) == 0 and len(sub) >= 14:
            for k in range(7, len(sub)):
                prev_med = float(np.median(rf_naive[k - 7 : k]))
                if prev_med > 3e-4 and rf_naive[k] < 0.4 * prev_med:
                    cleaned[k] = 1

        # Partition into continuous fouling segments separated by cleaning resets
        seg_starts = [0] + [k for k in range(1, len(sub)) if cleaned[k] == 1]
        seg_ends = seg_starts[1:] + [len(sub)]

        rf_ekf = np.zeros(len(sub), dtype=float)
        rf_rts = np.zeros(len(sub), dtype=float)
        rate_rts = np.zeros(len(sub), dtype=float)
        std_rts = np.zeros(len(sub), dtype=float)

        # Process noise scaled to typical daily fouling increment
        q_rf_var = (2.5e-6) ** 2
        q_rate_var = (6.0e-7) ** 2
        init_rate = (spec.fouling.R_f_asym - spec.fouling.R_f_resid) / (
            spec.fouling.tau_ks_weeks * 7.0
        )

        for idx_s, (s, e) in enumerate(zip(seg_starts, seg_ends, strict=True)):
            rf0 = (
                spec.fouling.R_f_resid
                if (idx_s > 0 or cleaned[s] == 1)
                else max(spec.fouling.R_f_resid, float(np.median(rf_naive[s : min(e, s + 3)])))
            )
            ekf_s, rts_s, rt_s, sd_s = _ekf_rts_segment(
                spec=spec,
                cp_cold=cp_cold,
                days=days[s:e],
                m_hot=m_hot[s:e],
                m_cold=m_cold[s:e],
                T_h_in=T_hi[s:e],
                T_h_out=T_ho[s:e],
                T_c_in=T_ci[s:e],
                T_c_out=T_co[s:e],
                sigma_T_K=sigma_T_K,
                rf_init=rf0,
                rate_init=init_rate,
                q_rf_var=q_rf_var,
                q_rate_var=q_rate_var,
            )
            rf_ekf[s:e] = ekf_s
            rf_rts[s:e] = rts_s
            rate_rts[s:e] = rt_s
            std_rts[s:e] = sd_s

        if "R_f_true" in sub.columns:
            truth = sub["R_f_true"].to_numpy(dtype=float)
            n_rmse, n_pct = _rel_rmse_pct(rf_naive, truth)
            _, e_pct = _rel_rmse_pct(rf_ekf, truth)
            r_rmse, r_pct = _rel_rmse_pct(rf_rts, truth)
            naive_pcts.append(n_pct)
            ekf_pcts.append(e_pct)
            rts_pcts.append(r_pct)
        else:
            truth = None
            n_rmse = n_pct = e_pct = r_rmse = r_pct = None

        units_out[spec.hex_id] = UnitEstimationResult(
            hex_id=spec.hex_id,
            days=days,
            R_f_naive=rf_naive,
            R_f_ekf=rf_ekf,
            R_f_rts=rf_rts,
            rate_rts_per_day=rate_rts,
            R_f_std_rts=std_rts,
            cleaned=cleaned,
            R_f_true=truth,
            naive_rel_rmse_pct=n_pct,
            ekf_rel_rmse_pct=e_pct,
            rts_rel_rmse_pct=r_pct,
            naive_rmse=n_rmse,
            rts_rmse=r_rmse,
        )

    return NetworkEstimationResult(
        provenance=provenance,
        sigma_T_K=sigma_T_K,
        units=units_out,
        mean_naive_rel_rmse_pct=float(np.mean(naive_pcts)) if naive_pcts else None,
        mean_ekf_rel_rmse_pct=float(np.mean(ekf_pcts)) if ekf_pcts else None,
        mean_rts_rel_rmse_pct=float(np.mean(rts_pcts)) if rts_pcts else None,
    )


def forecast_rf_horizon(
    unit_est: UnitEstimationResult,
    horizon_days: int,
    R_f_asym: float,
) -> np.ndarray:
    """Linearly extrapolate R_f over ``horizon_days`` from terminal smoothed state."""
    rf_end = float(unit_est.R_f_rts[-1])
    # Average final 7 days of smoothed fouling rate to damp endpoint noise
    rate_end = float(np.mean(unit_est.rate_rts_per_day[-min(7, len(unit_est.rate_rts_per_day)) :]))
    dt_vec = np.arange(1, horizon_days + 1, dtype=float)
    return np.minimum(R_f_asym, rf_end + rate_end * dt_vec)
