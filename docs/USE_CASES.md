# SkyGuard AI: Operational Use Cases & Failure Mode Guide

SkyGuard AI is designed for real-time quality control, self-healing imputation, and predictive maintenance across Automatic Weather Station (AWS) networks using strictly three core atmospheric parameters:

- **Temperature (`temp`)** in `°C`
- **Atmospheric Pressure (`pres`)** in `hPa`
- **Relative Humidity (`rhum`)** in `%`

Below are the primary meteorological and hardware scenarios handled by SkyGuard AI, grounded in the 2025 Frankfurt-area Meteostat AWS cluster (`10637` target + 4 regional stations within 14 km).

---

## Use Case 1: Extreme Sensor Spike & Multivariate Outlier (Prompt Benchmark Case)

- **Scenario**: Target AWS `10637` (Frankfurt Airport) suddenly reports `temp = 55.0 °C`, `rhum = 96.0 %`, and `pres = 985.7 hPa` (a sudden `-18.5 hPa` drop), while neighboring stations within 14 km report normal summer conditions (`~19.8 °C`, `~1004.2 hPa`, `~65 %`).
- **How SkyGuard AI Handles It**:
  1. **Physics Guardrail**: Immediately flags WMO surface temperature bound violation (`> 54.0 °C`) and impossible Magnus dew point (`> 36.0 °C`).
  2. **Spatial Cross-Validation**: Computes `temp_spatial_diff (+35.9 °C)` and `pres_spatial_diff (-18.5 hPa)` against the 4-station neighbor consensus.
  3. **SHAP Explainability**: `shap.TreeExplainer` highlights `temp_spatial_z`, `temp_spatial_diff`, and `pres_spatial_z` as top positive drivers.
  4. **Self-Healing Imputation**: Estimates corrected values (`~21.2 °C`, `~1004.9 hPa`, `~76.6 %`) from the spatial-temporal `HistGradientBoostingRegressor` so downstream weather forecasting pipelines never ingest corrupted data.
- **Expected Output**: `is_anomaly = True`, `severity = CRITICAL`, `root_cause = SENSOR_SPIKE`, `confidence >= 0.97`.

---

## Use Case 2: Genuine Severe Weather Event vs. Sensor Malfunction (False-Alarm Prevention)

- **Scenario**: A fast-moving convective cold front sweeps across the region. Within 3 hours, temperature drops `-7.5 °C`, atmospheric pressure falls `-10.0 hPa`, and relative humidity rises `+24 %`.
- **Traditional Threshold Risk**: Naive single-station rate-of-change or z-score detectors falsely alarm on real storms—precisely when meteorological agencies need trustworthy observations most.
- **How SkyGuard AI Handles It**:
  1. Verifies that all three parameters obey thermodynamic consistency (Magnus dew point depression remains physically valid).
  2. Confirms that neighboring stations (`10640`, `10641`, `D1424`, `D4090`) exhibit synchronized temporal shifts (`|spatial_diff|` remains small).
  3. Classifies the episode as `GENUINE_WEATHER_EVENT` with `is_anomaly = False` (0 false alarms across all 24 severe weather hours in H2 2025 evaluation).

---

## Use Case 3: Frozen / Stuck Sensor Detection

- **Scenario**: An anemometer-adjacent thermistor or capacitive humidity element freezes due to icing, condensation, or an ADC latch-up, transmitting the exact same value (`e.g., 12.4 °C`) for 6–16 consecutive hours.
- **Challenge**: Calm overcast nights or 100% RH fog can naturally hold a parameter steady for several hours without being a fault.
- **How SkyGuard AI Handles It**:
  1. Tracks per-parameter consecutive identical-value streaks (`temp_frozen_streak`, `pres_frozen_streak`, `rhum_frozen_streak`).
  2. Compares against neighbor 6-hour rolling volatility (`nbr_*_std_6h`) and spatial divergence.
  3. Flags `FROZEN_SENSOR` only when the local reading stays locked while neighboring stations actively evolve (or all 3 channels freeze simultaneously for `>= 5` hours), preventing false alarms during genuine fog/calm nights.

---

## Use Case 4: Gradual Calibration Drift & Predictive Maintenance

- **Scenario**: Over 48–72 hours, aging electronics or solar radiation shield contamination introduces a progressive `+3 °C` to `+5.5 °C` warm bias (or `-8.5 hPa` pressure drift / `+20 %` humidity drift).
- **Challenge**: Hour-to-hour changes (`roc_1h`) are tiny and every individual reading stays inside WMO physical bounds.
- **How SkyGuard AI Handles It**:
  1. Learns the station's normal microclimate offset relative to neighbors during clean training (`_spatial_baseline_offset`).
  2. Tracks baseline-corrected 24-hour and 48-hour rolling spatial residual averages (`*_drift_24h`, `*_drift_48h`).
  3. Classifies persistent directional divergence as `CALIBRATION_DRIFT`, lowers the corresponding parameter's `SensorHealthReport` score (`DEGRADING` -> `MAINTENANCE_REQUIRED`), and outputs an actionable recommendation (e.g., *"Recalibrate temp sensor"*).

---

## Use Case 5: Communication Dropouts & Datalogger Sentinel Codes

- **Scenario**: RS-485/LoRaWAN packet loss produces `NaN` values, or a faulty microcontroller emits sentinel error codes (`-999.9`, `-99.9`, `9999.0`). Note that `999.0` is intentionally **excluded** from global pressure sentinels because `999.0 hPa` is a valid cyclonic sea-level pressure.
- **How SkyGuard AI Handles It**:
  1. Deterministic pre-processing flags `missing_flag` and `sentinel_flag` before rolling statistics are computed (preventing `NaN` or `-999.9` from poisoning 24h windows).
  2. Immediately raises `CRITICAL` `COMMUNICATION_ERROR` alerts and substitutes spatial-temporal imputed estimates.

---

## Use Case 6: Multivariate Thermodynamic Contradiction

- **Scenario**: Temperature reports `39.5 °C` while relative humidity simultaneously reports `96.0 %` (giving a surface dew point of `~38.7 °C`, exceeding Earth's ambient surface limit), or temperature and humidity jump sharply in the same positive direction contrary to diurnal physics.
- **How SkyGuard AI Handles It**:
  1. Computes August-Roche-Magnus dew point (`dew_point_c`), dew point depression, and actual vapor pressure (`vapor_pressure_hpa`).
  2. Flags `MULTIVARIATE_FAULT` when thermodynamic consistency is violated even if each scalar reading falls inside univariate min/max thresholds.

---

## Use Case 7: Ultra-Low-Power ESP32 Edge Deployment

- **Scenario**: Remote solar/battery AWS nodes running on an ESP32 microcontroller with a BME280/SHT31 sensor need on-device anomaly screening without continuous LTE/satellite bandwidth.
- **How SkyGuard AI Handles It**:
  1. `skyguard.edge_export.export_esp32_edge_model()` compiles a depth-7 local-feature Decision Tree + O(1) physics guardrails into zero-allocation C++ (`outputs/esp32/skyguard_esp32_model.h`) and an Arduino/ESP32 deep-sleep sketch (`firmware/esp32_skyguard/esp32_skyguard.ino`).
  2. Requires only `~1 KB` Flash and `~488 B` RAM, enabling local fault screening before waking the radio or logging deep-sleep telemetry.

---

## Use Case 8: MoES / IMD Real-Time Disaster Management & NWP Assimilation Gate

- **Theme**: Ministry of Earth Sciences (MoES) · India Meteorological Department (IMD) — Disaster Management.
- **Scenario A (Genuine Cyclone / Deep Depression)**: Multiple nearby AWS stations simultaneously record pressure dropping below `992 hPa` (or `<= -7 hPa/3h`). SkyGuard AI verifies spatial consistency, marks `assimilation_action = TRUST_EMERGENCY`, raises an **IMD RED WARNING (`CYCLONE_PRESSURE_DROP`)**, and pulses the 3D station network in emergency amber with intact spatial links.
- **Scenario B (False Disaster Prevention)**: A faulty sensor spikes to `55 °C` (`fake_heatwave_spike`) while regional stations read `20.2 °C`. SkyGuard AI blocks the spurious reading (`assimilation_action = QUARANTINE_USE_IMPUTED`, `hazard_type = FALSE_DISASTER_PREVENTED`), triggers a 3D fault shockwave, and feeds the self-healed atmospheric estimate to disaster command.
- **Scenario C (Heatwave & Wet-Bulb Thermal Advisory)**: Verified `>= 40 °C` / `>= 45 °C` events across stations compute NOAA Heat Index and Stull Wet-Bulb Temperature purely from `temp` and `rhum`, issuing `ORANGE` / `RED` heat warnings.
