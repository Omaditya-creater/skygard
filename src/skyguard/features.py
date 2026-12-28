"""Physics-informed temporal, multivariate, and spatial feature engineering for SkyGuard AI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from skyguard.config import CORE_PARAMETERS, DetectorConfig, PhysicsBounds
from skyguard.preprocessing import DataPreprocessor

if TYPE_CHECKING:
    from skyguard.lstm_autoencoder import LSTMReconstructionResult


def compute_dew_point_c(temp_c: pd.Series, rhum_pct: pd.Series) -> pd.Series:
    """Compute dew point temperature (deg C) using Alduchov-Eskridge (1996) AEKR Magnus constants."""
    a = 17.625
    b = 243.04
    rh_clipped = rhum_pct.clip(lower=1.0, upper=100.0)
    gamma = np.log(rh_clipped / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def compute_vapor_pressure_hpa(
    temp_c: pd.Series,
    rhum_pct: pd.Series,
    pressure_hpa: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Compute moist-air saturation (es) and actual (ea) vapor pressure (hPa).

    Follows Alduchov & Eskridge (1996) AEKR over water (Eqs. 25-26) with
    pressure-dependent moist-air enhancement factor ``f_w(p) = 1.00071 * exp(4.5e-6 * p)``.
    """
    es_pure = 6.1094 * np.exp((17.625 * temp_c) / (temp_c + 243.04))
    p_series = pressure_hpa.clip(lower=500.0, upper=1100.0) if pressure_hpa is not None else 1013.25
    enhancement = 1.00071 * np.exp(4.5e-6 * p_series)
    es = es_pure * enhancement
    ea = es * (rhum_pct.clip(lower=0.0, upper=100.0) / 100.0)
    return es, ea


def _causal_ewma_and_cusum(
    residual: pd.Series,
    scale: pd.Series,
    alpha: float = 0.20,
    k: float = 0.65,
    decay: float = 0.93,
) -> tuple[pd.Series, pd.Series]:
    """Compute causal EWMA bias and forgetting two-sided CUSUM drift statistic."""
    ewma = residual.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)
    z_arr = np.clip((residual / scale.clip(lower=0.25)).to_numpy(dtype=float), -5.0, 5.0)
    s_pos = 0.0
    s_neg = 0.0
    out = np.zeros(len(z_arr), dtype=float)
    for i, z in enumerate(z_arr):
        if np.isnan(z):
            z = 0.0
        s_pos = max(0.0, decay * s_pos + z - k)
        s_neg = max(0.0, decay * s_neg - z - k)
        out[i] = max(s_pos, s_neg)
    return ewma, pd.Series(out, index=residual.index, dtype=float)


def _consecutive_equal_streak(series: pd.Series) -> pd.Series:
    """Count consecutive identical non-NaN values up to and including each row."""
    valid = series.notna()
    changed = (series != series.shift(1)) | (~valid) | (~valid.shift(1, fill_value=False))
    group_id = changed.cumsum()
    streak = series.groupby(group_id).cumcount() + 1
    return streak.where(valid, 0).astype(int)


def _kalman_filter_glr(
    series: pd.Series,
    q_pos: float = 0.08,
    q_vel: float = 0.04,
    r_obs: float = 0.35,
    glr_windows: tuple[int, ...] = (1, 2, 4, 8),
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """2D linear Kalman Filter with Joseph-form covariance update and two-sided GLR (Lu et al., IEEE ISSC 2026).

    Returns signed normalized innovation ``r_k``, multi-window two-sided GLR ``G_k``,
    and one-step predictive observation standard deviation ``sqrt(S_k)``.
    """
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    r_out = np.zeros(n, dtype=float)
    g_out = np.zeros(n, dtype=float)
    s_out = np.ones(n, dtype=float) * np.sqrt(max(1e-3, r_obs))
    if n == 0:
        idx = series.index
        return pd.Series(r_out, index=idx), pd.Series(g_out, index=idx), pd.Series(s_out, index=idx)

    # State x = [value, velocity]; F = [[1, 1], [0, 0.85]], H = [1, 0]
    x = np.array([float(vals[0]) if np.isfinite(vals[0]) else 0.0, 0.0], dtype=float)
    p = np.diag([max(r_obs, 0.5), 0.25])
    f_mat = np.array([[1.0, 1.0], [0.0, 0.85]], dtype=float)
    q_mat = np.diag([q_pos, q_vel])
    h_vec = np.array([[1.0, 0.0]], dtype=float)
    eye2 = np.eye(2, dtype=float)

    for i in range(n):
        x_pred = f_mat @ x
        p_pred = f_mat @ p @ f_mat.T + q_mat
        s_pred = float((h_vec @ p_pred @ h_vec.T)[0, 0] + r_obs)
        s_pred = max(1e-4, s_pred)
        s_out[i] = float(np.sqrt(s_pred))

        z = vals[i]
        if np.isfinite(z):
            nu = float(z - x_pred[0])
            rk = float(np.clip(nu / np.sqrt(s_pred), -10.0, 10.0))
            r_out[i] = rk
            # Down-weight outlier gain (robust Joseph Kalman gating per Wang et al., IEEE TITS 2020)
            if abs(rk) <= 4.5:
                k_gain = (p_pred @ h_vec.T) / s_pred  # shape (2, 1)
                x = x_pred + k_gain[:, 0] * nu
                ikh = eye2 - k_gain @ h_vec
                p = ikh @ p_pred @ ikh.T + (k_gain * r_obs) @ k_gain.T
            else:
                x = x_pred
                p = p_pred
        else:
            x = x_pred
            p = p_pred

        best_glr = 0.0
        for w in glr_windows:
            if i + 1 < w:
                continue
            win_sum = float(np.sum(r_out[i - w + 1 : i + 1]))
            g_w = (win_sum * win_sum) / (2.0 * w)
            best_glr = max(best_glr, g_w)
        g_out[i] = min(best_glr, 50.0)

    idx = series.index
    return (
        pd.Series(r_out, index=idx, dtype=float),
        pd.Series(g_out, index=idx, dtype=float),
        pd.Series(s_out, index=idx, dtype=float),
    )


BASE_FEATURE_COLUMNS: tuple[str, ...] = (
    # Core parameters
    "temp",
    "pres",
    "rhum",
    # Cyclic temporal encoding
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    # Temporal 1h and 3h rates of change
    "temp_roc_1h",
    "pres_roc_1h",
    "rhum_roc_1h",
    "temp_roc_3h",
    "pres_roc_3h",
    "rhum_roc_3h",
    # Local 24h rolling z-scores and volatility
    "temp_z_24h",
    "pres_z_24h",
    "rhum_z_24h",
    "temp_std_6h",
    "pres_std_6h",
    "rhum_std_6h",
    # Frozen sensor streaks
    "temp_frozen_streak",
    "pres_frozen_streak",
    "rhum_frozen_streak",
    # Multivariate atmospheric physics & thermodynamic consistency
    "dew_point_c",
    "dew_point_depression_c",
    "vapor_pressure_hpa",
    "dew_point_spatial_diff",
    "rhum_phys_residual",
    # Spatial consistency (station minus neighbor median)
    "temp_spatial_diff",
    "pres_spatial_diff",
    "rhum_spatial_diff",
    "temp_spatial_z",
    "pres_spatial_z",
    "rhum_spatial_z",
    # 24h & 48h rolling + causal EWMA / two-sided CUSUM calibration drift statistics
    "temp_drift_24h",
    "pres_drift_24h",
    "rhum_drift_24h",
    "temp_drift_48h",
    "pres_drift_48h",
    "rhum_drift_48h",
    "temp_ewma_diff",
    "pres_ewma_diff",
    "rhum_ewma_diff",
    "temp_cusum",
    "pres_cusum",
    "rhum_cusum",
    # Neighbor dynamics & local-to-peer variance ratios (Supriyatna flatline disambiguation)
    "nbr_temp_std_6h",
    "nbr_pres_std_6h",
    "nbr_rhum_std_6h",
    "temp_var_ratio_6h",
    "pres_var_ratio_6h",
    "rhum_var_ratio_6h",
    # IEEE state-space Kalman-GLR, causal 1D convolution & graph Laplacian smoothness features
    "temp_kf_innov_z",
    "pres_kf_innov_z",
    "rhum_kf_innov_z",
    "temp_glr_stat",
    "pres_glr_stat",
    "rhum_glr_stat",
    "temp_conv_hp",
    "pres_conv_hp",
    "graph_laplacian_temp_z",
    # Deterministic physics/communication guardrail flags
    "missing_flag",
    "sentinel_flag",
    "bounds_flag",
    "roc_flag",
    "dew_point_flag",
)

LSTM_FEATURE_COLUMNS: tuple[str, ...] = (
    "lstm_recon_mse",
    "lstm_temp_err",
    "lstm_pres_err",
    "lstm_rhum_err",
    "lstm_mahalanobis",
)

FEATURE_COLUMNS: tuple[str, ...] = (*BASE_FEATURE_COLUMNS, *LSTM_FEATURE_COLUMNS)


FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "temp": "Temperature (deg C)",
    "pres": "Atmospheric Pressure (hPa)",
    "rhum": "Relative Humidity (%)",
    "hour_sin": "Diurnal Cycle (sin)",
    "hour_cos": "Diurnal Cycle (cos)",
    "doy_sin": "Seasonal Cycle (sin)",
    "doy_cos": "Seasonal Cycle (cos)",
    "temp_roc_1h": "1h Temp Change (deg C/h)",
    "pres_roc_1h": "1h Pressure Change (hPa/h)",
    "rhum_roc_1h": "1h Humidity Change (%/h)",
    "temp_roc_3h": "3h Temp Change (deg C)",
    "pres_roc_3h": "3h Pressure Change (hPa)",
    "rhum_roc_3h": "3h Humidity Change (%)",
    "temp_z_24h": "24h Temp Z-Score",
    "pres_z_24h": "24h Pressure Z-Score",
    "rhum_z_24h": "24h Humidity Z-Score",
    "temp_std_6h": "6h Temp Volatility",
    "pres_std_6h": "6h Pressure Volatility",
    "rhum_std_6h": "6h Humidity Volatility",
    "temp_frozen_streak": "Temp Constant-Value Streak (h)",
    "pres_frozen_streak": "Pressure Constant-Value Streak (h)",
    "rhum_frozen_streak": "Humidity Constant-Value Streak (h)",
    "dew_point_c": "Magnus Dew Point (deg C)",
    "dew_point_depression_c": "Dew Point Depression (T - Td)",
    "vapor_pressure_hpa": "Actual Vapor Pressure (hPa)",
    "dew_point_spatial_diff": "Spatial Dew Point Divergence (deg C)",
    "rhum_phys_residual": "Clausius-Clapeyron RH Physics Residual (%)",
    "temp_spatial_diff": "Spatial Temp Divergence (deg C)",
    "pres_spatial_diff": "Spatial Pressure Divergence (hPa)",
    "rhum_spatial_diff": "Spatial Humidity Divergence (%)",
    "temp_spatial_z": "Spatial Temp Z-Score",
    "pres_spatial_z": "Spatial Pressure Z-Score",
    "rhum_spatial_z": "Spatial Humidity Z-Score",
    "temp_drift_24h": "24h Temp Calibration Drift Bias",
    "pres_drift_24h": "24h Pressure Calibration Drift Bias",
    "rhum_drift_24h": "24h Humidity Calibration Drift Bias",
    "temp_drift_48h": "48h Temp Calibration Drift Bias",
    "pres_drift_48h": "48h Pressure Calibration Drift Bias",
    "rhum_drift_48h": "48h Humidity Calibration Drift Bias",
    "temp_ewma_diff": "EWMA Temp Spatial Residual (deg C)",
    "pres_ewma_diff": "EWMA Pressure Spatial Residual (hPa)",
    "rhum_ewma_diff": "EWMA Humidity Spatial Residual (%)",
    "temp_cusum": "Temp CUSUM Drift Statistic",
    "pres_cusum": "Pressure CUSUM Drift Statistic",
    "rhum_cusum": "Humidity CUSUM Drift Statistic",
    "nbr_temp_std_6h": "Neighbor 6h Temp Volatility",
    "nbr_pres_std_6h": "Neighbor 6h Pressure Volatility",
    "nbr_rhum_std_6h": "Neighbor 6h Humidity Volatility",
    "temp_var_ratio_6h": "Temp Local-to-Neighbor Variance Ratio",
    "pres_var_ratio_6h": "Pressure Local-to-Neighbor Variance Ratio",
    "rhum_var_ratio_6h": "Humidity Local-to-Neighbor Variance Ratio",
    "temp_kf_innov_z": "Temp Kalman Signed Innovation (Z)",
    "pres_kf_innov_z": "Pressure Kalman Signed Innovation (Z)",
    "rhum_kf_innov_z": "Humidity Kalman Signed Innovation (Z)",
    "temp_glr_stat": "Temp Two-Sided GLR Statistic",
    "pres_glr_stat": "Pressure Two-Sided GLR Statistic",
    "rhum_glr_stat": "Humidity Two-Sided GLR Statistic",
    "temp_conv_hp": "Temp Causal 1D-Conv High-Pass Residual",
    "pres_conv_hp": "Pressure Causal 1D-Conv High-Pass Residual",
    "graph_laplacian_temp_z": "Spatial Graph Laplacian Temp Residual (Z)",
    "missing_flag": "Missing/NaN Telemetry Flag",
    "sentinel_flag": "Datalogger Sentinel Code Flag",
    "bounds_flag": "WMO Physical Bounds Violation",
    "roc_flag": "Physical Rate-of-Change Violation",
    "dew_point_flag": "Dew Point Physics Violation",
    "lstm_recon_mse": "LSTM Autoencoder Reconstruction MSE",
    "lstm_temp_err": "LSTM Temp Reconstruction Error",
    "lstm_pres_err": "LSTM Pressure Reconstruction Error",
    "lstm_rhum_err": "LSTM Humidity Reconstruction Error",
    "lstm_mahalanobis": "LSTM Multivariate Mahalanobis Distance",
}


def extract_features(
    df: pd.DataFrame,
    bounds: PhysicsBounds | None = None,
    config: DetectorConfig | None = None,
    lstm_recon: LSTMReconstructionResult | None = None,
    spatial_offsets: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute the full physics-informed feature matrix from an aligned AWS dataframe.

    Only uses ``time``, ``temp``, ``pres``, ``rhum``, and optional ``nbr_*`` spatial
    neighbor summary columns (plus optional ``LSTMReconstructionResult`` errors).
    """
    bounds = bounds or PhysicsBounds()
    config = config or DetectorConfig()

    work = df.copy()
    prep = DataPreprocessor(config).clean_and_encode_time(work)
    clean_num = prep.clean_sensors
    safe_num = prep.safe_sensors
    missing_mask = prep.missing_mask
    sentinel_mask = prep.sentinel_mask

    # Bounds check on raw values
    bounds_mask = (
        (clean_num["temp"] < bounds.temp_min_c)
        | (clean_num["temp"] > bounds.temp_max_c)
        | (clean_num["pres"] < bounds.pres_min_hpa)
        | (clean_num["pres"] > bounds.pres_max_hpa)
        | (clean_num["rhum"] < bounds.rhum_min_pct)
        | (clean_num["rhum"] > bounds.rhum_max_pct)
    )

    feats = pd.DataFrame(index=work.index)
    for col in CORE_PARAMETERS:
        feats[col] = safe_num[col].astype(float)

    for tcol in ("hour_sin", "hour_cos", "doy_sin", "doy_cos"):
        feats[tcol] = prep.time_features[tcol]

    # Temporal rates of change and rolling baselines
    for col in CORE_PARAMETERS:
        diff1 = safe_num[col].diff(1).fillna(0.0)
        diff3 = safe_num[col].diff(3).fillna(0.0)
        feats[f"{col}_roc_1h"] = diff1
        feats[f"{col}_roc_3h"] = diff3

        roll_mean = safe_num[col].rolling(24, min_periods=1).mean()
        roll_std = safe_num[col].rolling(24, min_periods=1).std().fillna(1.0).clip(lower=0.25)
        feats[f"{col}_z_24h"] = (safe_num[col] - roll_mean) / roll_std
        feats[f"{col}_std_6h"] = safe_num[col].rolling(6, min_periods=1).std().fillna(0.0)
        feats[f"{col}_frozen_streak"] = _consecutive_equal_streak(clean_num[col])

    # Rate-of-change physics flag
    roc_mask = (
        (feats["temp_roc_1h"].abs() > bounds.max_temp_roc_c_per_hr)
        | (feats["pres_roc_1h"].abs() > bounds.max_pres_roc_hpa_per_hr)
        | (feats["rhum_roc_1h"].abs() > bounds.max_rhum_roc_pct_per_hr)
    )

    # Multivariate thermodynamics (Alduchov-Eskridge 1996 Eq. 25-26)
    safe_temp_for_td = safe_num["temp"].clip(lower=-60.0, upper=65.0)
    dew_point = compute_dew_point_c(safe_temp_for_td, safe_num["rhum"])
    es_local, ea = compute_vapor_pressure_hpa(safe_temp_for_td, safe_num["rhum"], safe_num["pres"])
    feats["dew_point_c"] = dew_point
    feats["dew_point_depression_c"] = safe_num["temp"] - dew_point
    feats["vapor_pressure_hpa"] = ea

    dew_mask = (
        (dew_point > bounds.max_plausible_dew_point_c)
        | (dew_point < bounds.min_plausible_dew_point_c)
        | (feats["dew_point_depression_c"] < -0.5)
    )

    if {"nbr_temp_median", "nbr_rhum_median"}.issubset(work.columns):
        nbr_t = work["nbr_temp_median"].fillna(safe_num["temp"]).clip(lower=-60.0, upper=65.0)
        nbr_r = work["nbr_rhum_median"].fillna(safe_num["rhum"]).clip(lower=1.0, upper=100.0)
        nbr_p = work["nbr_pres_median"].fillna(safe_num["pres"]) if "nbr_pres_median" in work.columns else safe_num["pres"]
        nbr_td = compute_dew_point_c(nbr_t, nbr_r)
        _, nbr_ea = compute_vapor_pressure_hpa(nbr_t, nbr_r, nbr_p)
        expected_rhum = (100.0 * nbr_ea / es_local.clip(lower=0.1)).clip(lower=1.0, upper=100.0)
        feats["dew_point_spatial_diff"] = dew_point - nbr_td
        feats["rhum_phys_residual"] = safe_num["rhum"] - expected_rhum
    else:
        feats["dew_point_spatial_diff"] = 0.0
        feats["rhum_phys_residual"] = 0.0

    # Spatial consistency, causal EWMA/CUSUM drift bank & local-to-peer variance ratios
    var_eps = {"temp": 0.04, "pres": 0.02, "rhum": 0.50}
    cusum_scale = {"temp": 1.35, "pres": 1.40, "rhum": 6.50}
    for col in CORE_PARAMETERS:
        nbr_med_col = f"nbr_{col}_median"
        nbr_std_col = f"nbr_{col}_std"
        if nbr_med_col in work.columns:
            nbr_med = work[nbr_med_col].fillna(safe_num[col])
            nbr_std = (
                work[nbr_std_col].fillna(1.0).clip(lower=0.5)
                if nbr_std_col in work.columns
                else pd.Series(1.0, index=work.index)
            )
            spatial_diff = safe_num[col] - nbr_med
            feats[f"{col}_spatial_diff"] = spatial_diff
            feats[f"{col}_spatial_z"] = spatial_diff / nbr_std
            feats[f"{col}_drift_24h"] = spatial_diff.rolling(24, min_periods=4).mean().fillna(0.0)
            feats[f"{col}_drift_48h"] = spatial_diff.rolling(
                config.drift_window_hours, min_periods=6
            ).mean().fillna(0.0)
            offset = float(spatial_offsets.get(col, 0.0)) if spatial_offsets else 0.0
            ewma_d, cusum_s = _causal_ewma_and_cusum(
                spatial_diff - offset,
                nbr_std.clip(lower=cusum_scale[col]),
            )
            feats[f"{col}_ewma_diff"] = ewma_d
            feats[f"{col}_cusum"] = cusum_s
            nbr_vol_6h = nbr_med.rolling(6, min_periods=1).std().fillna(0.0)
            feats[f"nbr_{col}_std_6h"] = nbr_vol_6h
        else:
            self_med = safe_num[col].rolling(24, min_periods=1).median()
            self_std = safe_num[col].rolling(24, min_periods=1).std().fillna(1.0).clip(lower=0.5)
            feats[f"{col}_spatial_diff"] = 0.0
            feats[f"{col}_spatial_z"] = 0.0
            drift_self = safe_num[col] - self_med
            feats[f"{col}_drift_24h"] = drift_self.rolling(24, min_periods=4).mean().fillna(0.0)
            feats[f"{col}_drift_48h"] = drift_self.rolling(
                config.drift_window_hours, min_periods=6
            ).mean().fillna(0.0)
            ewma_d, cusum_s = _causal_ewma_and_cusum(drift_self, self_std.clip(lower=cusum_scale[col]))
            feats[f"{col}_ewma_diff"] = ewma_d
            feats[f"{col}_cusum"] = cusum_s
            nbr_vol_6h = self_std
            feats[f"nbr_{col}_std_6h"] = nbr_vol_6h

        local_var = feats[f"{col}_std_6h"] ** 2
        peer_var = nbr_vol_6h**2 + var_eps[col]
        feats[f"{col}_var_ratio_6h"] = (local_var / peer_var).clip(lower=0.0, upper=10.0)

    # State-space Joseph Kalman signed innovations & two-sided GLR (Lu et al., IEEE ISSC 2026)
    kf_params = {
        "temp": (0.12, 0.06, 0.45),
        "pres": (0.08, 0.04, 0.35),
        "rhum": (1.80, 0.80, 4.50),
    }
    for col, (qp, qv, ro) in kf_params.items():
        r_kf, g_kf, _ = _kalman_filter_glr(safe_num[col], q_pos=qp, q_vel=qv, r_obs=ro)
        feats[f"{col}_kf_innov_z"] = r_kf
        feats[f"{col}_glr_stat"] = g_kf

    # Causal 1D temporal high-pass convolution (Liu et al., IEEE IoT-J 2021)
    feats["temp_conv_hp"] = (
        safe_num["temp"] - 0.65 * safe_num["temp"].shift(1).fillna(safe_num["temp"]) - 0.35 * safe_num["temp"].shift(2).fillna(safe_num["temp"])
    )
    feats["pres_conv_hp"] = (
        safe_num["pres"] - 0.65 * safe_num["pres"].shift(1).fillna(safe_num["pres"]) - 0.35 * safe_num["pres"].shift(2).fillna(safe_num["pres"])
    )

    # Spatial-temporal Graph Laplacian residual combining direct thermal & dew-point edges (Jin et al., IEEE TPAMI 2024)
    if "nbr_temp_median" in work.columns:
        nbr_t_std = work["nbr_temp_std"].fillna(1.0).clip(lower=0.6) if "nbr_temp_std" in work.columns else pd.Series(1.0, index=work.index)
        feats["graph_laplacian_temp_z"] = (
            0.70 * (feats["temp_spatial_diff"] / nbr_t_std) + 0.30 * (feats["dew_point_spatial_diff"] / nbr_t_std)
        )
    else:
        feats["graph_laplacian_temp_z"] = 0.0

    feats["missing_flag"] = missing_mask.astype(float)
    feats["sentinel_flag"] = sentinel_mask.astype(float)
    feats["bounds_flag"] = bounds_mask.astype(float)
    feats["roc_flag"] = roc_mask.astype(float)
    feats["dew_point_flag"] = dew_mask.astype(float)

    if lstm_recon is not None:
        feats["lstm_recon_mse"] = lstm_recon.recon_mse
        feats["lstm_temp_err"] = lstm_recon.temp_err
        feats["lstm_pres_err"] = lstm_recon.pres_err
        feats["lstm_rhum_err"] = lstm_recon.rhum_err
        feats["lstm_mahalanobis"] = (
            lstm_recon.mahalanobis_score
            if lstm_recon.mahalanobis_score is not None
            else lstm_recon.recon_mse
        )
    else:
        for lcol in LSTM_FEATURE_COLUMNS:
            feats[lcol] = 0.0

    return feats[list(FEATURE_COLUMNS)].fillna(0.0)
