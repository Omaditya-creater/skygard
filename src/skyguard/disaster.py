"""MoES / IMD Disaster Management & Data Assimilation Intelligence for SkyGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from skyguard.config import RootCause
from skyguard.features import compute_dew_point_c


class IMDAlertColor(str, Enum):
    """India Meteorological Department (IMD) four-tier color-coded warning levels."""

    GREEN = "green"
    YELLOW = "yellow"
    ORANGE = "orange"
    RED = "red"


class HazardType(str, Enum):
    """Meteorological hazard or sensor-disaster protection outcome."""

    NONE = "NONE"
    CYCLONE_PRESSURE_DROP = "CYCLONE_PRESSURE_DROP"
    HEATWAVE_HAZARD = "HEATWAVE_HAZARD"
    CONVECTIVE_STORM_RISK = "CONVECTIVE_STORM_RISK"
    FALSE_DISASTER_PREVENTED = "FALSE_DISASTER_PREVENTED"
    SENSOR_BLIND_SPOT_MITIGATED = "SENSOR_BLIND_SPOT_MITIGATED"


class AssimilationAction(str, Enum):
    """NWP / Early-Warning data assimilation decision."""

    TRUST_RAW = "TRUST_RAW"
    TRUST_EMERGENCY = "TRUST_EMERGENCY"
    QUARANTINE_USE_IMPUTED = "QUARANTINE_USE_IMPUTED"


@dataclass(frozen=True)
class DisasterAssessment:
    """Real-time IMD disaster advisory and data-assimilation decision for one reading."""

    station_id: str
    imd_alert_color: IMDAlertColor
    hazard_type: HazardType
    assimilation_action: AssimilationAction
    heat_index_c: float
    wet_bulb_c: float
    dew_point_c: float
    trust_score: float
    advisory_message: str


def compute_heat_index_c(temp_c: float, rhum_pct: float) -> float:
    """Compute NOAA/Steadman Heat Index in deg C from air temperature and relative humidity."""
    rh = float(np.clip(rhum_pct, 1.0, 100.0))
    t_f = temp_c * 9.0 / 5.0 + 32.0
    if t_f < 80.0:
        hi_f = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + rh * 0.094)
    else:
        hi_f = (
            -42.379
            + 2.04901523 * t_f
            + 10.14333127 * rh
            - 0.22475541 * t_f * rh
            - 0.00683783 * t_f * t_f
            - 0.05481717 * rh * rh
            + 0.00122874 * t_f * t_f * rh
            + 0.00085282 * t_f * rh * rh
            - 0.00000199 * t_f * t_f * rh * rh
        )
        if rh < 13.0 and 80.0 <= t_f <= 112.0:
            hi_f -= ((13.0 - rh) / 4.0) * np.sqrt((17.0 - abs(t_f - 95.0)) / 17.0)
        elif rh > 85.0 and 80.0 <= t_f <= 87.0:
            hi_f += ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
    return round(float((hi_f - 32.0) * 5.0 / 9.0), 2)


def compute_wet_bulb_c(temp_c: float, rhum_pct: float) -> float:
    """Compute Stull (2011) empirical Wet-Bulb Temperature (deg C) for heat-stress monitoring."""
    t = float(temp_c)
    rh = float(np.clip(rhum_pct, 1.0, 100.0))
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh**1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return round(float(tw), 2)


def assess_disaster_readiness(
    station_id: str,
    temp_c: float | None,
    pres_hpa: float | None,
    rhum_pct: float | None,
    imputed_temp_c: float,
    imputed_pres_hpa: float,
    imputed_rhum_pct: float,
    is_anomaly: bool,
    root_cause: RootCause | str,
    confidence: float,
    pres_roc_3h: float = 0.0,
    temp_roc_1h: float = 0.0,
) -> DisasterAssessment:
    """Evaluate IMD hazard level and NWP assimilation gate without ingesting faulty sensor readings."""
    cause_str = root_cause.value if isinstance(root_cause, RootCause) else str(root_cause)

    # Use imputed values for thermodynamic indices whenever raw sensor is faulty/missing
    safe_t = imputed_temp_c if (is_anomaly or temp_c is None or np.isnan(temp_c)) else float(temp_c)
    safe_p = imputed_pres_hpa if (is_anomaly or pres_hpa is None or np.isnan(pres_hpa)) else float(pres_hpa)
    safe_rh = imputed_rhum_pct if (is_anomaly or rhum_pct is None or np.isnan(rhum_pct)) else float(rhum_pct)

    td = float(compute_dew_point_c(pd.Series([safe_t]), pd.Series([safe_rh])).iloc[0])
    hi = compute_heat_index_c(safe_t, safe_rh)
    tw = compute_wet_bulb_c(safe_t, safe_rh)

    if is_anomaly:
        raw_t = np.nan if temp_c is None else float(temp_c)
        raw_p = np.nan if pres_hpa is None else float(pres_hpa)
        would_trigger_false_alarm = (
            (not np.isnan(raw_t) and raw_t >= 40.0 and raw_t < 900.0)
            or (not np.isnan(raw_p) and 850.0 <= raw_p <= 996.0)
            or pres_roc_3h <= -4.5
        )
        if would_trigger_false_alarm:
            hazard = HazardType.FALSE_DISASTER_PREVENTED
            msg = (
                f"QUARANTINED {cause_str}: Blocked false disaster spike (raw T={raw_t:.1f} C, P={raw_p:.1f} hPa). "
                f"Routing self-healed estimate (T={imputed_temp_c:.1f} C, P={imputed_pres_hpa:.1f} hPa, RH={imputed_rhum_pct:.0f}%) to IMD feed."
            )
        else:
            hazard = HazardType.SENSOR_BLIND_SPOT_MITIGATED
            msg = (
                f"MITIGATED {cause_str}: Raw sensor quarantined; maintaining coastal/regional situational awareness "
                f"via neighbor-reconstructed estimate (T={imputed_temp_c:.1f} C, P={imputed_pres_hpa:.1f} hPa)."
            )
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.YELLOW,
            hazard_type=hazard,
            assimilation_action=AssimilationAction.QUARANTINE_USE_IMPUTED,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(max(0.05, 1.0 - confidence), 3),
            advisory_message=msg,
        )

    # Trusted observation (normal or verified multi-station weather event)
    # 1. Cyclone / Deep Depression Pressure Drop
    if safe_p <= 992.0 or pres_roc_3h <= -7.0:
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.RED,
            hazard_type=HazardType.CYCLONE_PRESSURE_DROP,
            assimilation_action=AssimilationAction.TRUST_EMERGENCY,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(confidence, 3),
            advisory_message=(
                f"IMD RED WARNING (Cyclonic/Deep Depression): Verified pressure={safe_p:.1f} hPa "
                f"(3h tendency {pres_roc_3h:+.1f} hPa), RH={safe_rh:.0f}%. Activate coastal response."
            ),
        )
    if safe_p <= 998.0 or pres_roc_3h <= -4.5:
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.ORANGE,
            hazard_type=HazardType.CYCLONE_PRESSURE_DROP,
            assimilation_action=AssimilationAction.TRUST_EMERGENCY,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(confidence, 3),
            advisory_message=(
                f"IMD ORANGE ALERT (Depression Watch): Rapid barometric fall ({pres_roc_3h:+.1f} hPa/3h, "
                f"P={safe_p:.1f} hPa) confirmed across stations."
            ),
        )

    # 2. Heatwave & Wet-Bulb Thermal Stress
    if safe_t >= 45.0 or hi >= 48.0 or tw >= 32.0:
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.RED,
            hazard_type=HazardType.HEATWAVE_HAZARD,
            assimilation_action=AssimilationAction.TRUST_EMERGENCY,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(confidence, 3),
            advisory_message=(
                f"IMD RED HEATWAVE WARNING: Verified T={safe_t:.1f} C, Heat Index={hi:.1f} C, "
                f"Wet-Bulb={tw:.1f} C. Issue severe heat emergency & outdoor-work halt."
            ),
        )
    if safe_t >= 40.0 or hi >= 41.0 or tw >= 29.5:
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.ORANGE,
            hazard_type=HazardType.HEATWAVE_HAZARD,
            assimilation_action=AssimilationAction.TRUST_EMERGENCY,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(confidence, 3),
            advisory_message=(
                f"IMD ORANGE HEAT ALERT: Verified T={safe_t:.1f} C, Heat Index={hi:.1f} C, "
                f"Wet-Bulb={tw:.1f} C. Advise heat-mitigation measures."
            ),
        )

    # 3. Severe Convective Storm / Cloudburst Precursor
    depression = safe_t - td
    if (pres_roc_3h <= -2.5 and safe_rh >= 82.0 and depression <= 3.5) or (temp_roc_1h <= -4.5 and safe_rh >= 78.0):
        return DisasterAssessment(
            station_id=station_id,
            imd_alert_color=IMDAlertColor.ORANGE,
            hazard_type=HazardType.CONVECTIVE_STORM_RISK,
            assimilation_action=AssimilationAction.TRUST_EMERGENCY,
            heat_index_c=hi,
            wet_bulb_c=tw,
            dew_point_c=round(td, 2),
            trust_score=round(confidence, 3),
            advisory_message=(
                f"IMD ORANGE SQUALL/STORM ALERT: Verified convective shift (dT_1h={temp_roc_1h:+.1f} C, "
                f"dP_3h={pres_roc_3h:+.1f} hPa, RH={safe_rh:.0f}%, Td={td:.1f} C)."
            ),
        )

    return DisasterAssessment(
        station_id=station_id,
        imd_alert_color=IMDAlertColor.GREEN,
        hazard_type=HazardType.NONE,
        assimilation_action=AssimilationAction.TRUST_RAW,
        heat_index_c=hi,
        wet_bulb_c=tw,
        dew_point_c=round(td, 2),
        trust_score=round(confidence, 3),
        advisory_message="IMD GREEN (No Warning): Verified sensor telemetry assimilated cleanly into forecast pipeline.",
    )


def build_disaster_scenario(
    scenario: str,
    station_id: str = "10637",
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Generate realistic multi-station disaster vs sensor-fault payloads for simulation."""
    ts = timestamp or pd.Timestamp.now("UTC").isoformat()
    key = scenario.strip().lower()
    if key == "cyclone_landfall":
        # Genuine cyclone pressure drop synchronized across all nearby stations!
        return {
            "timestamp": ts,
            "station_id": station_id,
            "temperature_c": 26.8,
            "pressure_hpa": 989.5,
            "relative_humidity_pct": 94.0,
            "nbr_temp_median": 26.5,
            "nbr_pres_median": 990.1,
            "nbr_rhum_median": 93.0,
            "nbr_temp_std": 0.6,
            "nbr_pres_std": 0.9,
            "nbr_rhum_std": 2.0,
            "pres_roc_3h_hint": -9.5,
        }
    if key == "severe_heatwave":
        # Genuine regional heatwave confirmed by neighboring stations
        return {
            "timestamp": ts,
            "station_id": station_id,
            "temperature_c": 44.5,
            "pressure_hpa": 1006.5,
            "relative_humidity_pct": 42.0,
            "nbr_temp_median": 44.1,
            "nbr_pres_median": 1006.8,
            "nbr_rhum_median": 43.0,
            "nbr_temp_std": 0.7,
            "nbr_pres_std": 0.4,
            "nbr_rhum_std": 2.5,
            "pres_roc_3h_hint": -0.5,
        }
    if key == "fake_heatwave_spike":
        # Prompt case: localized sensor malfunction reporting 55 C + 96% RH + abnormal pressure
        return {
            "timestamp": ts,
            "station_id": station_id,
            "temperature_c": 55.0,
            "pressure_hpa": 985.7,
            "relative_humidity_pct": 96.0,
            "nbr_temp_median": 20.2,
            "nbr_pres_median": 1014.0,
            "nbr_rhum_median": 63.0,
            "nbr_temp_std": 0.5,
            "nbr_pres_std": 0.4,
            "nbr_rhum_std": 2.2,
            "pres_roc_3h_hint": -28.0,
        }
    if key == "comm_blackout":
        return {
            "timestamp": ts,
            "station_id": station_id,
            "temperature_c": -999.9,
            "pressure_hpa": 1011.0,
            "relative_humidity_pct": -999.9,
            "nbr_temp_median": 21.0,
            "nbr_pres_median": 1013.8,
            "nbr_rhum_median": 61.0,
            "nbr_temp_std": 0.5,
            "nbr_pres_std": 0.4,
            "nbr_rhum_std": 2.0,
            "pres_roc_3h_hint": 0.0,
        }
    return {
        "timestamp": ts,
        "station_id": station_id,
        "temperature_c": 20.4,
        "pressure_hpa": 1014.2,
        "relative_humidity_pct": 62.0,
        "nbr_temp_median": 20.2,
        "nbr_pres_median": 1014.1,
        "nbr_rhum_median": 63.0,
        "nbr_temp_std": 0.5,
        "nbr_pres_std": 0.4,
        "nbr_rhum_std": 2.0,
        "pres_roc_3h_hint": 0.0,
    }
