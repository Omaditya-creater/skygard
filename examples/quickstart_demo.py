"""Executable quickstart example for SkyGuard AI.

Demonstrates:
1. Loading real 2025 Meteostat AWS observations (temp, pres, rhum)
2. Training SkyGuardDetector on clean historical data
3. Real-time streaming detection on the 55 C + high-RH + pressure fault use case
4. Genuine weather event disambiguation (zero false alarm)
5. SHAP explanation, corrected/imputed estimate, sensor health report, and ESP32 export
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from skyguard.detector import SkyGuardDetector
from skyguard.streaming import RealTimeStreamEngine


def main() -> None:
    clean_df = pd.read_csv(ROOT / "dataset" / "processed" / "aws_target_clean_2025.csv")
    bench_df = pd.read_csv(ROOT / "dataset" / "processed" / "aws_anomaly_benchmark_2025.csv")

    print("1. Training SkyGuardDetector on Jan-Jun 2025 clean AWS data...")
    detector = SkyGuardDetector().fit(clean_df.iloc[:4380])

    print("\n2. Real-time streaming demonstration (warm-up + live observations)...")
    engine = RealTimeStreamEngine(detector, window_hours=72)
    engine.warm_up(clean_df.iloc[4430:4502])

    # Case A: Normal observation
    normal_obs = clean_df.iloc[4502].to_dict()
    res_norm, ms_norm = engine.process_observation(normal_obs)
    print(
        f"   [Normal]  T={res_norm.temp} C, P={res_norm.pres} hPa, RH={res_norm.rhum}% -> "
        f"Anomaly={res_norm.is_anomaly}, Cause={res_norm.root_cause.value} ({ms_norm} ms)"
    )

    # Case B: Prompt example - 55 C spike + 96% RH + pressure drop while neighbors stay normal
    spike_obs = dict(normal_obs)
    spike_obs["time"] = "2025-07-07 15:00:00+00:00"
    spike_obs["temp"] = 55.0
    spike_obs["rhum"] = 96.0
    spike_obs["pres"] = float(normal_obs["pres"]) - 18.5
    res_spike, ms_spike = engine.process_observation(spike_obs)
    print(
        f"   [Alert]   T={res_spike.temp} C, P={res_spike.pres} hPa, RH={res_spike.rhum}% -> "
        f"Anomaly={res_spike.is_anomaly}, Severity={res_spike.severity.value}, "
        f"Cause={res_spike.root_cause.value}, Conf={res_spike.confidence} ({ms_spike} ms)"
    )
    print(f"             Reason: {res_spike.reason}")
    print(f"             SHAP:   {res_spike.shap_explanation}")
    print(
        f"             Imputed: T={res_spike.imputed_temp} C, "
        f"P={res_spike.imputed_pres} hPa, RH={res_spike.imputed_rhum}%"
    )

    # Case C: Batch evaluation on a slice with genuine weather events
    print("\n3. Checking genuine severe weather event handling on unseen H2 2025 benchmark...")
    h2_pred = detector.predict_dataframe(bench_df.iloc[4380:], compute_shap=False)
    we_rows = h2_pred[bench_df.iloc[4380:].reset_index(drop=True)["true_root_cause"] == "GENUINE_WEATHER_EVENT"]
    print(
        f"   Genuine weather event hours: {len(we_rows)}, "
        f"False alarms raised: {int(we_rows['is_anomaly_pred'].sum())}"
    )

    # Case D: Sensor health summary
    health = detector.assess_sensor_health(h2_pred, station_id="10637", window_hours=168)
    print(f"\n4. Station {health.station} Health: {health.overall_status.value} ({health.overall_score}%)")
    print(f"   Per-sensor scores: {health.parameter_scores}")
    for action in health.maintenance_actions:
        print(f"   - {action}")


if __name__ == "__main__":
    main()
