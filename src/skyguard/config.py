"""Configuration, physical constants, and root-cause definitions for SkyGuard AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

MODEL_VERSION: str = "skyguard-hybrid-1.1.0"


class RootCause(str, Enum):
    """Classified root cause for an AWS observation."""

    NORMAL = "NORMAL"
    GENUINE_WEATHER_EVENT = "GENUINE_WEATHER_EVENT"
    SENSOR_SPIKE = "SENSOR_SPIKE"
    FROZEN_SENSOR = "FROZEN_SENSOR"
    CALIBRATION_DRIFT = "CALIBRATION_DRIFT"
    COMMUNICATION_ERROR = "COMMUNICATION_ERROR"
    MULTIVARIATE_FAULT = "MULTIVARIATE_FAULT"


class CanonicalCategory(str, Enum):
    """FSD/TAD canonical probable-fault categories."""

    NORMAL = "normal"
    GENUINE_WEATHER_EVENT = "genuine_weather_event"
    SPIKE = "spike"
    FROZEN_VALUE = "frozen_value"
    DRIFT = "drift"
    MISSING_OR_GAP = "missing_or_gap"
    INVALID_RANGE = "invalid_range"
    MULTIVARIATE_INCONSISTENCY = "multivariate_inconsistency"
    UNKNOWN_ANOMALY = "unknown_anomaly"


class AlertStatus(str, Enum):
    """Operator alert lifecycle statuses (FSD section 4.5)."""

    NEW = "new"
    ACKNOWLEDGED = "acknowledged"
    INVESTIGATING = "investigating"
    RESOLVED = "resolved"


VALID_ALERT_TRANSITIONS: dict[AlertStatus, tuple[AlertStatus, ...]] = {
    AlertStatus.NEW: (AlertStatus.ACKNOWLEDGED, AlertStatus.INVESTIGATING, AlertStatus.RESOLVED),
    AlertStatus.ACKNOWLEDGED: (AlertStatus.INVESTIGATING, AlertStatus.RESOLVED),
    AlertStatus.INVESTIGATING: (AlertStatus.RESOLVED, AlertStatus.ACKNOWLEDGED),
    AlertStatus.RESOLVED: (AlertStatus.INVESTIGATING,),
}


def to_canonical_category(
    cause: RootCause | str,
    bounds_violated: bool = False,
) -> CanonicalCategory:
    """Map internal RootCause enum to FSD/TAD canonical category label."""
    val = cause.value if isinstance(cause, RootCause) else str(cause)
    if bounds_violated and val == RootCause.SENSOR_SPIKE.value:
        return CanonicalCategory.INVALID_RANGE
    mapping = {
        RootCause.NORMAL.value: CanonicalCategory.NORMAL,
        RootCause.GENUINE_WEATHER_EVENT.value: CanonicalCategory.GENUINE_WEATHER_EVENT,
        RootCause.SENSOR_SPIKE.value: CanonicalCategory.SPIKE,
        RootCause.FROZEN_SENSOR.value: CanonicalCategory.FROZEN_VALUE,
        RootCause.CALIBRATION_DRIFT.value: CanonicalCategory.DRIFT,
        RootCause.COMMUNICATION_ERROR.value: CanonicalCategory.MISSING_OR_GAP,
        RootCause.MULTIVARIATE_FAULT.value: CanonicalCategory.MULTIVARIATE_INCONSISTENCY,
    }
    return mapping.get(val, CanonicalCategory.UNKNOWN_ANOMALY)


class Severity(str, Enum):
    """Alert severity levels."""

    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class HealthStatus(str, Enum):
    """Sensor health classification."""

    HEALTHY = "HEALTHY"
    DEGRADING = "DEGRADING"
    MAINTENANCE_REQUIRED = "MAINTENANCE_REQUIRED"
    CRITICAL_FAULT = "CRITICAL_FAULT"


CORE_PARAMETERS: tuple[str, ...] = ("temp", "pres", "rhum")


@dataclass(frozen=True)
class PhysicsBounds:
    """WMO-inspired physical range and hourly rate-of-change limits for AWS sensors."""

    temp_min_c: float = -60.0
    temp_max_c: float = 54.0
    pres_min_hpa: float = 870.0
    pres_max_hpa: float = 1085.0
    rhum_min_pct: float = 1.0
    rhum_max_pct: float = 100.0

    # Maximum physically plausible 1-hour step changes for surface synoptic stations
    max_temp_roc_c_per_hr: float = 12.0
    max_pres_roc_hpa_per_hr: float = 10.0
    max_rhum_roc_pct_per_hr: float = 45.0

    # Ambient Earth surface dew point rarely exceeds ~35 C even in extreme tropical heat
    max_plausible_dew_point_c: float = 36.0
    min_plausible_dew_point_c: float = -65.0


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds and hyperparameters for the hybrid SkyGuard detector."""

    frozen_min_streak: int = 5
    drift_window_hours: int = 48
    drift_temp_bias_c: float = 2.8
    drift_pres_bias_hpa: float = 4.0
    drift_rhum_bias_pct: float = 12.0

    spatial_temp_diff_c: float = 6.0
    spatial_pres_diff_hpa: float = 5.0
    spatial_rhum_diff_pct: float = 25.0

    isolation_contamination: float = 0.035
    random_state: int = 42
    anomaly_prob_threshold: float = 0.50

    # Sentinel values commonly emitted by faulty AWS dataloggers (999.0 omitted as valid hPa pressure)
    sentinel_values: tuple[float, ...] = (-999.0, -999.9, -99.9, 9999.0)


DEFAULT_STATION_IDS: tuple[str, ...] = ("10637", "10640", "D1424", "D4090", "10641")
DEFAULT_TARGET_STATION: str = "10637"

CANONICAL_PARAMETER_NAMES: dict[str, str] = {
    "temp": "temperature_c",
    "pres": "pressure_hpa",
    "rhum": "relative_humidity_pct",
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime settings configurable via environment variables (TAD section 11)."""

    db_path: Path = Path("outputs/skyguard.db")
    model_version: str = MODEL_VERSION
    expected_interval_minutes: int = 60
    max_upload_mb: int = 25
    anomaly_prob_threshold: float = 0.50
    temp_min_c: float = -60.0
    temp_max_c: float = 54.0
    pres_min_hpa: float = 870.0
    pres_max_hpa: float = 1085.0

    @classmethod
    def from_env(cls, root: Path | None = None) -> RuntimeConfig:
        base = root or Path(".")
        db_raw = os.getenv("SKYGUARD_DB_PATH", "outputs/skyguard.db")
        db_path = Path(db_raw) if Path(db_raw).is_absolute() else base / db_raw
        return cls(
            db_path=db_path,
            model_version=os.getenv("SKYGUARD_MODEL_VERSION", MODEL_VERSION),
            expected_interval_minutes=int(os.getenv("SKYGUARD_INTERVAL_MINUTES", "60")),
            max_upload_mb=int(os.getenv("SKYGUARD_MAX_UPLOAD_MB", "25")),
            anomaly_prob_threshold=float(os.getenv("SKYGUARD_ANOMALY_THRESHOLD", "0.50")),
            temp_min_c=float(os.getenv("SKYGUARD_TEMP_MIN_C", "-60.0")),
            temp_max_c=float(os.getenv("SKYGUARD_TEMP_MAX_C", "54.0")),
            pres_min_hpa=float(os.getenv("SKYGUARD_PRES_MIN_HPA", "870.0")),
            pres_max_hpa=float(os.getenv("SKYGUARD_PRES_MAX_HPA", "1085.0")),
        )
