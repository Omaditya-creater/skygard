"""Schema validation, CSV/JSON ingestion, duplicate & time-gap detection, and multi-station alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from skyguard.config import CORE_PARAMETERS
from skyguard.preprocessing import parse_utc_timestamps

CANONICAL_TO_INTERNAL: dict[str, str] = {
    "timestamp": "time",
    "station_id": "station",
    "temperature_c": "temp",
    "pressure_hpa": "pres",
    "relative_humidity_pct": "rhum",
}

INTERNAL_TO_CANONICAL: dict[str, str] = {v: k for k, v in CANONICAL_TO_INTERNAL.items()}
REQUIRED_CANONICAL_FIELDS: tuple[str, ...] = tuple(CANONICAL_TO_INTERNAL.keys())
REQUIRED_INTERNAL_FIELDS: tuple[str, ...] = ("time", "station", *CORE_PARAMETERS)


class SchemaValidationError(ValueError):
    """Raised when an input CSV or JSON observation violates the SkyGuard data contract."""

    def __init__(self, message: str, missing_columns: list[str] | None = None, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.missing_columns = missing_columns or []
        self.errors = errors or [message]


@dataclass(frozen=True)
class IngestionReport:
    """Summary of validated CSV or batch ingestion."""

    source_name: str
    total_raw_rows: int
    valid_rows: int
    duplicate_rows: int
    time_gap_rows: int
    invalid_timestamp_rows: int
    stations: tuple[str, ...]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize PRD/TAD canonical columns or internal aliases into internal schema."""
    if df.empty:
        raise SchemaValidationError("Input dataset is empty; cannot run ingestion.")

    cols = set(df.columns)
    # Detect whether input uses canonical names (or partial canonical names) vs internal names
    uses_canonical = any(c in cols for c in ("timestamp", "station_id", "temperature_c", "pressure_hpa", "relative_humidity_pct"))

    if uses_canonical:
        missing = [c for c in REQUIRED_CANONICAL_FIELDS if c not in cols]
        if missing:
            raise SchemaValidationError(
                f"Missing required column(s): {', '.join(missing)}",
                missing_columns=missing,
            )
        out = df.rename(columns=CANONICAL_TO_INTERNAL).copy()
    else:
        missing_int = [c for c in REQUIRED_INTERNAL_FIELDS if c not in cols]
        if missing_int:
            # Report canonical aliases when both conventions are missing for clarity
            friendly = [INTERNAL_TO_CANONICAL.get(c, c) for c in missing_int]
            raise SchemaValidationError(
                f"Missing required column(s): {', '.join(friendly)}",
                missing_columns=friendly,
            )
        out = df.copy()

    return out


def validate_and_prepare_dataframe(
    raw_df: pd.DataFrame,
    source_name: str = "upload.csv",
    expected_interval_minutes: int = 60,
    duplicate_policy: str = "flag_keep_first",
) -> tuple[pd.DataFrame, pd.DataFrame, IngestionReport]:
    """Validate schema/types, preserve raw dataframe unchanged, and attach quality indicators.

    Returns ``(immutable_raw_df, validated_df, IngestionReport)``.
    """
    immutable_raw = raw_df.copy(deep=True)
    work = normalize_columns(raw_df)

    # Validate station_id non-empty
    work["station"] = work["station"].astype(str).str.strip()
    if (work["station"] == "").any() or (work["station"] == "nan").any():
        raise SchemaValidationError("station_id must not be empty or null.")

    # Parse timestamps in UTC
    parsed_time = parse_utc_timestamps(work["time"], errors="coerce")
    invalid_ts_mask = parsed_time.isna()
    invalid_ts_count = int(invalid_ts_mask.sum())
    if invalid_ts_count == len(work):
        raise SchemaValidationError("All timestamp values are invalid and could not be parsed.")

    work["time"] = parsed_time
    work["invalid_timestamp_flag"] = invalid_ts_mask

    # Validate numeric types for meteorological columns (non-numeric non-null values raise SchemaValidationError)
    for col in CORE_PARAMETERS:
        raw_series = work[col]
        coerced = pd.to_numeric(raw_series, errors="coerce")
        bad_non_null = raw_series.notna() & coerced.isna()
        if bad_non_null.any():
            canon = INTERNAL_TO_CANONICAL[col]
            sample_bad = raw_series[bad_non_null].iloc[0]
            raise SchemaValidationError(
                f"Non-numeric value '{sample_bad}' encountered in required numeric column '{canon}'."
            )
        work[col] = coerced.astype(float)

    # Keep valid timestamp rows sorted per station for gap and duplicate checks
    valid_df = work[~invalid_ts_mask].sort_values(["station", "time"]).reset_index(drop=True)

    dup_mask = valid_df.duplicated(subset=["station", "time"], keep="first")
    dup_count = int(dup_mask.sum())
    valid_df["is_duplicate"] = dup_mask
    if duplicate_policy == "flag_keep_first" and dup_count > 0:
        valid_df = valid_df[~dup_mask].reset_index(drop=True)

    # Compute per-station time gaps (unexpected missing intervals)
    time_diffs = valid_df.groupby("station")["time"].diff().dt.total_seconds().div(60.0)
    valid_df["time_gap_minutes"] = time_diffs.fillna(float(expected_interval_minutes))
    valid_df["is_time_gap"] = valid_df["time_gap_minutes"] > (1.5 * expected_interval_minutes)
    gap_count = int(valid_df["is_time_gap"].sum())

    stations = tuple(sorted(valid_df["station"].unique().tolist()))
    report = IngestionReport(
        source_name=source_name,
        total_raw_rows=len(immutable_raw),
        valid_rows=len(valid_df),
        duplicate_rows=dup_count,
        time_gap_rows=gap_count,
        invalid_timestamp_rows=invalid_ts_count,
        stations=stations,
    )
    return immutable_raw, valid_df, report


def load_and_validate_csv(
    csv_path: Path,
    expected_interval_minutes: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, IngestionReport]:
    """Read a CSV file from disk and validate it against the SkyGuard data contract."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    try:
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        raise SchemaValidationError(f"Unable to read CSV '{csv_path.name}': {exc}") from exc
    return validate_and_prepare_dataframe(
        raw_df,
        source_name=csv_path.name,
        expected_interval_minutes=expected_interval_minutes,
    )


def validate_observation_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single JSON observation payload (TAD section 3)."""
    if not isinstance(payload, dict):
        raise SchemaValidationError("Observation payload must be a JSON object.")

    # Support either canonical keys or internal aliases
    ts_raw = payload.get("timestamp", payload.get("time"))
    sid_raw = payload.get("station_id", payload.get("station"))
    t_raw = payload.get("temperature_c", payload.get("temp"))
    p_raw = payload.get("pressure_hpa", payload.get("pres"))
    rh_raw = payload.get("relative_humidity_pct", payload.get("rhum"))

    missing: list[str] = []
    if ts_raw is None:
        missing.append("timestamp")
    if sid_raw is None or str(sid_raw).strip() == "":
        missing.append("station_id")
    if "temperature_c" not in payload and "temp" not in payload:
        missing.append("temperature_c")
    if "pressure_hpa" not in payload and "pres" not in payload:
        missing.append("pressure_hpa")
    if "relative_humidity_pct" not in payload and "rhum" not in payload:
        missing.append("relative_humidity_pct")

    if missing:
        raise SchemaValidationError(
            f"Missing required field(s): {', '.join(missing)}",
            missing_columns=missing,
        )

    parsed_ts = parse_utc_timestamps(ts_raw, errors="coerce")
    if pd.isna(parsed_ts):
        raise SchemaValidationError(f"Invalid timestamp '{ts_raw}'.")

    def _to_opt_float(val: Any, name: str) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return float("nan")
        try:
            return float(val)
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError(f"Field '{name}' must be numeric, got '{val}'.") from exc

    normalized: dict[str, Any] = {
        "time": parsed_ts,
        "station": str(sid_raw).strip(),
        "temp": _to_opt_float(t_raw, "temperature_c"),
        "pres": _to_opt_float(p_raw, "pressure_hpa"),
        "rhum": _to_opt_float(rh_raw, "relative_humidity_pct"),
    }
    for extra in ("nbr_temp_median", "nbr_pres_median", "nbr_rhum_median", "nbr_temp_std", "nbr_pres_std", "nbr_rhum_std"):
        if extra in payload and payload[extra] is not None:
            normalized[extra] = float(payload[extra])
    return normalized


def build_multi_station_frames(validated_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Group a multi-station dataset by station_id and attach peer neighbor consensus if >=2 stations exist."""
    df = validated_df.copy()
    df["station"] = df["station"].astype(str)
    df["time"] = parse_utc_timestamps(df["time"])

    stations = sorted(df["station"].unique().tolist())
    frames: dict[str, pd.DataFrame] = {}

    for sid in stations:
        st_df = df[df["station"] == sid].sort_values("time").reset_index(drop=True)
        if len(stations) >= 2:
            peers = df[df["station"] != sid]
            st_times = pd.DatetimeIndex(st_df["time"])
            for param in CORE_PARAMETERS:
                piv = peers.pivot_table(index="time", columns="station", values=param, aggfunc="mean")
                piv = piv.reindex(st_times).interpolate(method="linear", limit=2)
                st_df[f"nbr_{param}_median"] = piv.median(axis=1).to_numpy()
                st_df[f"nbr_{param}_std"] = piv.std(axis=1).fillna(0.5).to_numpy()
                st_df[f"nbr_{param}_count"] = piv.notna().sum(axis=1).to_numpy()
        frames[sid] = st_df

    return frames
