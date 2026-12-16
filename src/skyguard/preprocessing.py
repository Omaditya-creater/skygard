"""Stage 2: Data Preprocessing (Missing values, Scaling, Time features) for SkyGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from skyguard.config import CORE_PARAMETERS, DetectorConfig


def parse_utc_timestamps(values: Any, *, errors: Literal["raise", "coerce"] = "raise") -> Any:
    """Parse scalar or series timestamps in UTC handling mixed ISO8601 precisions."""
    return pd.to_datetime(values, utc=True, format="mixed", errors=errors)


@dataclass(frozen=True)
class PreprocessedFrame:
    """Clean numeric sensor channels, missingness masks, and cyclic time features."""

    clean_sensors: pd.DataFrame
    safe_sensors: pd.DataFrame
    time_features: pd.DataFrame
    missing_mask: pd.Series
    sentinel_mask: pd.Series


def sanitize_sensor_frame(
    df: pd.DataFrame,
    sentinel_values: tuple[float, ...] = (-999.0, -999.9, -99.9, 9999.0),
    fallbacks: tuple[tuple[str, float], ...] = (("temp", 15.0), ("pres", 1013.25), ("rhum", 70.0)),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Coerce sensors to numeric, mask NaNs and sentinels cleanly, and gap-fill short outages."""
    numeric_raw = df[list(CORE_PARAMETERS)].apply(pd.to_numeric, errors="coerce")
    missing_mask = numeric_raw.isna().any(axis=1)

    sentinel_mask = pd.Series(False, index=df.index)
    for col in CORE_PARAMETERS:
        for sv in sentinel_values:
            sentinel_mask = sentinel_mask | numeric_raw[col].eq(sv).fillna(False)

    clean_num = numeric_raw.copy()
    for col in CORE_PARAMETERS:
        for sv in sentinel_values:
            clean_num.loc[clean_num[col] == sv, col] = np.nan

    safe_num = clean_num.ffill(limit=2).bfill(limit=2)
    for col, fallback in fallbacks:
        safe_num[col] = safe_num[col].fillna(fallback)
    return clean_num, safe_num, missing_mask, sentinel_mask


class DataPreprocessor:
    """Encapsulates AWS missing-value handling, time feature encoding, and feature scaling."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.scaler = StandardScaler()
        self.is_fitted: bool = False

    def clean_and_encode_time(self, df: pd.DataFrame) -> PreprocessedFrame:
        """Flag missing/sentinel telemetry, safely fill short gaps, and encode cyclic time."""
        work = df.copy()
        time_col = parse_utc_timestamps(work["time"])
        clean_num, safe_num, missing_mask, sentinel_mask = sanitize_sensor_frame(
            work,
            sentinel_values=self.config.sentinel_values,
        )

        hour = time_col.dt.hour + time_col.dt.minute / 60.0
        doy = time_col.dt.day_of_year.astype(float)
        time_feats = pd.DataFrame(
            {
                "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
                "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
                "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
            },
            index=work.index,
        )

        return PreprocessedFrame(
            clean_sensors=clean_num,
            safe_sensors=safe_num,
            time_features=time_feats,
            missing_mask=missing_mask,
            sentinel_mask=sentinel_mask,
        )

    def fit_scaler(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Fit StandardScaler on clean engineered features and return scaled matrix."""
        scaled = self.scaler.fit_transform(feature_df)
        self.is_fitted = True
        return np.asarray(scaled, dtype=float)

    def transform_scaler(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Apply fitted StandardScaler to engineered features."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor scaler must be fitted before transform_scaler().")
        return np.asarray(self.scaler.transform(feature_df), dtype=float)
