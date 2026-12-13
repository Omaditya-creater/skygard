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
    """Compute dew point temperature (deg C) using the August-Roche-Magnus formula."""
    a = 17.625
    b = 243.04
    rh_clipped = rhum_pct.clip(lower=1.0, upper=100.0)
    gamma = np.log(rh_clipped / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * gamma) / (a - gamma)


def compute_vapor_pressure_hpa(temp_c: pd.Series, rhum_pct: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Compute saturation (es) and actual (ea) water vapor pressure in hPa."""
    es = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    ea = es * (rhum_pct.clip(lower=0.0, upper=100.0) / 100.0)
    return es, ea


def _consecutive_equal_streak(series: pd.Series) -> pd.Series:
    """Count consecutive identical non-NaN values up to and including each row."""
    valid = series.notna()
    changed = (series != series.shift(1)) | (~valid) | (~valid.shift(1, fill_value=False))
    group_id = changed.cumsum()
    streak = series.groupby(group_id).cumcount() + 1
    return streak.where(valid, 0).astype(int)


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
    # Multivariate atmospheric physics
    "dew_point_c",
    "dew_point_depression_c",
    "vapor_pressure_hpa",
    # Spatial consistency (station minus neighbor median)
    "temp_spatial_diff",
    "pres_spatial_diff",
    "rhum_spatial_diff",
    "temp_spatial_z",
    "pres_spatial_z",
    "rhum_spatial_z",
    # 24h & 48h rolling spatial residual bias (calibration drift indicator)
    "temp_drift_24h",
    "pres_drift_24h",
    "rhum_drift_24h",
    "temp_drift_48h",
    "pres_drift_48h",
    "rhum_drift_48h",
    # Neighbor dynamics (to separate real fronts from frozen/faulty local sensor)
    "nbr_temp_std_6h",
    "nbr_pres_std_6h",
    "nbr_rhum_std_6h",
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
    "nbr_temp_std_6h": "Neighbor 6h Temp Volatility",
    "nbr_pres_std_6h": "Neighbor 6h Pressure Volatility",
    "nbr_rhum_std_6h": "Neighbor 6h Humidity Volatility",
    "missing_flag": "Missing/NaN Telemetry Flag",
    "sentinel_flag": "Datalogger Sentinel Code Flag",
    "bounds_flag": "WMO Physical Bounds Violation",
    "roc_flag": "Physical Rate-of-Change Violation",
    "dew_point_flag": "Dew Point Physics Violation",
    "lstm_recon_mse": "LSTM Autoencoder Reconstruction MSE",
    "lstm_temp_err": "LSTM Temp Reconstruction Error",
    "lstm_pres_err": "LSTM Pressure Reconstruction Error",
    "lstm_rhum_err": "LSTM Humidity Reconstruction Error",
}


def extract_features(
    df: pd.DataFrame,
    bounds: PhysicsBounds | None = None,
    config: DetectorConfig | None = None,
    lstm_recon: LSTMReconstructionResult | None = None,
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

    # Multivariate thermodynamics
    safe_temp_for_td = safe_num["temp"].clip(lower=-60.0, upper=65.0)
    dew_point = compute_dew_point_c(safe_temp_for_td, safe_num["rhum"])
    _, ea = compute_vapor_pressure_hpa(safe_temp_for_td, safe_num["rhum"])
    feats["dew_point_c"] = dew_point
    feats["dew_point_depression_c"] = safe_num["temp"] - dew_point
    feats["vapor_pressure_hpa"] = ea

    dew_mask = (
        (dew_point > bounds.max_plausible_dew_point_c)
        | (dew_point < bounds.min_plausible_dew_point_c)
        | (feats["dew_point_depression_c"] < -0.5)
    )

    # Spatial consistency against neighbor consensus (falls back to 24h rolling self-reference)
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
            feats[f"nbr_{col}_std_6h"] = nbr_med.rolling(6, min_periods=1).std().fillna(0.0)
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
            feats[f"nbr_{col}_std_6h"] = self_std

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
    else:
        for lcol in LSTM_FEATURE_COLUMNS:
            feats[lcol] = 0.0

    return feats[list(FEATURE_COLUMNS)].fillna(0.0)
