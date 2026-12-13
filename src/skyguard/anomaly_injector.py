"""Realistic AWS anomaly & genuine weather event injection for evaluation and training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from skyguard.config import RootCause


@dataclass(frozen=True)
class InjectionSummary:
    """Summary counts of injected episodes and hours."""

    total_rows: int
    anomalous_rows: int
    genuine_event_rows: int
    counts_by_root_cause: dict[str, int]


def inject_benchmark_anomalies(
    clean_df: pd.DataFrame,
    seed: int = 42,
    include_prompt_use_case: bool = True,
) -> tuple[pd.DataFrame, InjectionSummary]:
    """Inject labeled sensor faults and genuine weather events into a clean AWS dataframe.

    Note: ``GENUINE_WEATHER_EVENT`` episodes have ``is_anomaly = 0`` because they represent
    real atmospheric phenomena synchronized across neighboring stations rather than sensor faults.
    """
    rng = np.random.default_rng(seed)
    df = clean_df.copy().reset_index(drop=True)
    n = len(df)
    if n < 2000:
        raise ValueError("Expected at least 2000 hourly rows to inject non-overlapping episodes.")

    for col in ("temp", "pres", "rhum"):
        df[col] = df[col].astype(float)
        df[f"clean_{col}"] = df[col].astype(float)
        nbr_col = f"nbr_{col}_median"
        if nbr_col in df.columns:
            df[nbr_col] = df[nbr_col].astype(float)

    df["is_anomaly"] = 0
    df["true_root_cause"] = RootCause.NORMAL.value
    df["episode_id"] = ""

    occupied = np.zeros(n, dtype=bool)
    # Keep first 120 hours untouched as clean warm-up window
    occupied[:120] = True

    def _claim_slot(length: int, preferred_idx: int | None = None) -> int:
        if preferred_idx is not None:
            end = preferred_idx + length
            if end + 24 < n and not occupied[max(0, preferred_idx - 12) : end + 12].any():
                occupied[preferred_idx:end] = True
                return preferred_idx
        for _ in range(500):
            start = int(rng.integers(140, n - length - 48))
            if not occupied[start - 12 : start + length + 12].any():
                occupied[start : start + length] = True
                return start
        raise RuntimeError("Could not allocate non-overlapping injection slot.")

    ep_counter = 0

    # 1. Exact prompt example use case (mid-summer afternoon, e.g. around index 4500)
    if include_prompt_use_case:
        idx = _claim_slot(2, preferred_idx=min(4502, n - 100))
        ep_counter += 1
        df.loc[idx, "temp"] = 55.0
        df.loc[idx, "rhum"] = 96.0
        df.loc[idx, "pres"] = float(df.loc[idx, "clean_pres"]) - 18.5
        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "true_root_cause"] = RootCause.SENSOR_SPIKE.value
        df.loc[idx, "episode_id"] = f"EP_{ep_counter:03d}_PROMPT_SPIKE"

    # 2. Sensor spikes (temp, pres, rhum) - 14 episodes of 1-2 hours
    for i in range(14):
        dur = 1 if i % 3 != 0 else 2
        idx = _claim_slot(dur)
        ep_counter += 1
        param = ("temp", "pres", "rhum")[i % 3]
        for offset in range(dur):
            row_i = idx + offset
            if param == "temp":
                delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(16.0, 26.0))
                df.loc[row_i, "temp"] = round(float(df.loc[row_i, "clean_temp"]) + delta, 1)
            elif param == "pres":
                delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 24.0))
                df.loc[row_i, "pres"] = round(float(df.loc[row_i, "clean_pres"]) + delta, 1)
            else:
                base = float(df.loc[row_i, "clean_rhum"])
                df.loc[row_i, "rhum"] = 5.0 if base > 55.0 else 100.0
            df.loc[row_i, "is_anomaly"] = 1
            df.loc[row_i, "true_root_cause"] = RootCause.SENSOR_SPIKE.value
            df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_SPIKE_{param.upper()}"

    # 3. Frozen sensor episodes - 6 episodes of 10-16 hours
    for i in range(6):
        dur = int(rng.integers(10, 17))
        idx = _claim_slot(dur)
        ep_counter += 1
        mode = i % 3
        stuck_temp = float(df.loc[idx, "clean_temp"])
        stuck_pres = float(df.loc[idx, "clean_pres"])
        stuck_rhum = float(df.loc[idx, "clean_rhum"])
        for offset in range(dur):
            row_i = idx + offset
            if mode in (0, 2):
                df.loc[row_i, "temp"] = stuck_temp
            if mode in (1, 2):
                df.loc[row_i, "pres"] = stuck_pres
            if mode == 2:
                df.loc[row_i, "rhum"] = stuck_rhum
            # First 4 hours of constant reading are indistinguishable from steady state;
            # mark the whole fault episode from offset >= 4 as anomalous or whole episode?
            # Mark offset >= 4 so evaluation reflects physically detectable frozen duration,
            # while keeping offset 0..3 as transition. Wait: mark all offset >= 4 as anomaly.
            if offset >= 4:
                df.loc[row_i, "is_anomaly"] = 1
                df.loc[row_i, "true_root_cause"] = RootCause.FROZEN_SENSOR.value
                df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_FROZEN"

    # 4. Calibration drift episodes - 4 episodes of 60-72 hours (progressive ramp)
    for i in range(4):
        dur = int(rng.integers(60, 73))
        idx = _claim_slot(dur)
        ep_counter += 1
        param = ("temp", "pres", "rhum")[i % 3]
        max_bias = {"temp": 5.5, "pres": -8.5, "rhum": 22.0}[param]
        for offset in range(dur):
            row_i = idx + offset
            frac = (offset + 1) / dur
            bias = max_bias * frac
            val = float(df.loc[row_i, f"clean_{param}"]) + bias
            if param == "rhum":
                val = float(np.clip(val, 1.0, 100.0))
            df.loc[row_i, param] = round(val, 1)
            # Mark once drift exceeds noticeable calibration threshold (~50% of ramp)
            if frac >= 0.45:
                df.loc[row_i, "is_anomaly"] = 1
                df.loc[row_i, "true_root_cause"] = RootCause.CALIBRATION_DRIFT.value
                df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_DRIFT_{param.upper()}"

    # 5. Communication errors (NaNs and sentinel codes) - 10 episodes of 1-4 hours
    sentinels = (-999.9, 9999.0, -99.9)
    for i in range(10):
        dur = int(rng.integers(1, 5))
        idx = _claim_slot(dur)
        ep_counter += 1
        use_nan = i % 2 == 0
        for offset in range(dur):
            row_i = idx + offset
            if use_nan:
                col = ("temp", "pres", "rhum")[i % 3]
                df.loc[row_i, col] = np.nan
            else:
                sv = float(sentinels[i % len(sentinels)])
                df.loc[row_i, "temp"] = sv
                df.loc[row_i, "rhum"] = sv
            df.loc[row_i, "is_anomaly"] = 1
            df.loc[row_i, "true_root_cause"] = RootCause.COMMUNICATION_ERROR.value
            df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_COMM"

    # 6. Multivariate thermodynamic faults - 8 episodes of 2-3 hours
    for i in range(8):
        dur = int(rng.integers(2, 4))
        idx = _claim_slot(dur)
        ep_counter += 1
        for offset in range(dur):
            row_i = idx + offset
            if i % 2 == 0:
                # Impossible high dew point (> 36 C): hot + saturated simultaneously
                df.loc[row_i, "temp"] = 39.5
                df.loc[row_i, "rhum"] = 96.0
            else:
                # Unphysical simultaneous jump: T +8.5C and RH +32% while pres drops -6 hPa
                # and neighbors remain normal
                df.loc[row_i, "temp"] = round(float(df.loc[row_i, "clean_temp"]) + 8.5, 1)
                df.loc[row_i, "rhum"] = round(min(99.0, float(df.loc[row_i, "clean_rhum"]) + 32.0), 1)
                df.loc[row_i, "pres"] = round(float(df.loc[row_i, "clean_pres"]) - 6.0, 1)
            df.loc[row_i, "is_anomaly"] = 1
            df.loc[row_i, "true_root_cause"] = RootCause.MULTIVARIATE_FAULT.value
            df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_MULTIVAR"

    # 7. Genuine Weather Events (negative control: NOT anomalies!) - 4 intense frontal/storm events
    for i in range(4):
        dur = 8
        idx = _claim_slot(dur)
        ep_counter += 1
        # Simulate a sharp convective cold front / storm passing across the entire network
        profile_t = [-1.5, -4.5, -7.0, -7.5, -6.5, -5.0, -3.5, -2.5]
        profile_p = [-2.5, -6.0, -9.5, -10.0, -7.5, -4.5, -2.0, -0.5]
        profile_rh = [6.0, 14.0, 22.0, 24.0, 18.0, 12.0, 7.0, 4.0]
        for offset in range(dur):
            row_i = idx + offset
            new_t = round(float(df.loc[row_i, "clean_temp"]) + profile_t[offset], 1)
            new_p = round(float(df.loc[row_i, "clean_pres"]) + profile_p[offset], 1)
            new_rh = round(float(np.clip(df.loc[row_i, "clean_rhum"] + profile_rh[offset], 5.0, 100.0)), 1)

            df.loc[row_i, "temp"] = new_t
            df.loc[row_i, "pres"] = new_p
            df.loc[row_i, "rhum"] = new_rh
            df.loc[row_i, "clean_temp"] = new_t
            df.loc[row_i, "clean_pres"] = new_p
            df.loc[row_i, "clean_rhum"] = new_rh

            # Neighbors observe the same regional weather front (within realistic ~0.4C/0.3hPa/2% spread)
            if "nbr_temp_median" in df.columns:
                df.loc[row_i, "nbr_temp_median"] = round(new_t + float(rng.normal(0.0, 0.35)), 2)
                df.loc[row_i, "nbr_pres_median"] = round(new_p + float(rng.normal(0.0, 0.25)), 2)
                df.loc[row_i, "nbr_rhum_median"] = round(float(np.clip(new_rh + rng.normal(0.0, 2.0), 5.0, 100.0)), 2)

            df.loc[row_i, "is_anomaly"] = 0
            df.loc[row_i, "true_root_cause"] = RootCause.GENUINE_WEATHER_EVENT.value
            df.loc[row_i, "episode_id"] = f"EP_{ep_counter:03d}_WEATHER_EVENT"

    counts = df["true_root_cause"].value_counts().to_dict()
    summary = InjectionSummary(
        total_rows=len(df),
        anomalous_rows=int(df["is_anomaly"].sum()),
        genuine_event_rows=int((df["true_root_cause"] == RootCause.GENUINE_WEATHER_EVENT.value).sum()),
        counts_by_root_cause={str(k): int(v) for k, v in counts.items()},
    )
    return df, summary
